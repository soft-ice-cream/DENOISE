"""Frozen BASE20 marginal transport, with true P_sigma starts and no likelihood."""
from __future__ import annotations
import importlib.util,json,math,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'cross_scale_martingale_pilot_v1'))
import mart_common as C
_spec=importlib.util.spec_from_file_location('cross_scale_seal_for_segmented',D.parent/'cross_scale_martingale_pilot_v1/seal.py')
_seal=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_seal)
clean=_seal.clean

ROOT=731269201
KNOTS=(1.,.3,.1,.05,.01,.003)
START_INDICES=(0,1,2,3)
N=64
NREF=128

def rng(p,*other):return np.random.default_rng(np.random.SeedSequence([ROOT,p,*other]))
def steps():
    span=math.log(KNOTS[0]/KNOTS[-1])
    counts=[2*round(1024*math.log(hi/lo)/span/2) for hi,lo in zip(KNOTS[:-1],KNOTS[1:])]
    counts[-1]+=1024-sum(counts)
    assert sum(counts)==1024 and all(v>0 and v%2==0 for v in counts)
    return tuple(counts)
def grid(j,n):return np.geomspace(KNOTS[j]**2,KNOTS[j+1]**2,n+1)
def write(name,obj):C.M.write(D/name,obj)
def save(name,**a):C.M.save(D/name,**a)
def read(name):return C.M.read(D/name)
def label(s):return f'{s:.3f}'.replace('.','p')

def seal():
    assert not (D/'PROTOCOL.json').exists(), 'already sealed'
    C.seal_check();z=C.source()
    assert C.M.B.B.L.R.parameter_hash(z['ema'])==C.EMA_SHA
    x,b,t=clean(N,101);xref,bref,tref=clean(NREF,102)
    ep=rng(103).standard_normal((N,C.N),dtype=np.float32)
    eref=rng(104).standard_normal((NREF,C.N),dtype=np.float32)
    assert np.all(x[:,0]==0) and np.all(xref[:,0]==0)
    save('START_CLEAN_AND_NOISE.npz',x=x,epsilon=ep,branch=b,truth_json=t,
      sample_id=np.array([f'start_{i:03d}' for i in range(N)]))
    save('REFERENCE_CLEAN_AND_NOISE.npz',x=xref,epsilon=eref,branch=bref,truth_json=tref,
      sample_id=np.array([f'ref_{i:03d}' for i in range(NREF)]))
    protocol={'state':'sealed','source_model':'BASE20 EMA at step 20000','source_checkpoint_sha256':C.SHA,
      'ema_parameter_sha256':C.EMA_SHA,'start_sigmas':[KNOTS[i] for i in START_INDICES],
      'target_sigmas':list(KNOTS[1:]),'steps_per_interval':steps(),
      'algorithm':'original VE reverse Euler SDE; x_next=x+delta_v*q(x,sigma)/sigma+sqrt(delta_v)*xi',
      'no_likelihood':True,'no_training':True,'no_terminal_D_in_saved_states':True,
      'n_paths_per_start':N,'n_reference':NREF,'generator_seed_root':C.SEED,'sampler_seed_root':ROOT,
      'seed_purposes':{'101':'start clean theta and QR under generator root',
        '102':'reference clean theta and QR under generator root',
        '103':'start Gaussian noise under sampler root','104':'reference Gaussian noise under sampler root',
        '203':'formal Brownian increments per interval and chunk','204':'numerical pilot Brownian increments'},
      'local_global_weight':'32/32 starts, 64/64 reference; no per-record renormalization',
      'start_asset_sha256':C.sha(D/'START_CLEAN_AND_NOISE.npz'),
      'reference_asset_sha256':C.sha(D/'REFERENCE_CLEAN_AND_NOISE.npz'),
      'grid_pilot':'coupled half/full steps for all 5 intervals on 8 local+8 global, overall RMS difference / direct-target spread <=.1, each interval <=.2',
      'comparison':'distributions at matched sigma, not paired recovery of the clean used for initial state'}
    write('PROTOCOL.json',protocol)
    print(json.dumps({'sealed':True,'steps':steps()}),flush=True)

def model():
    C.M.backend();z=C.source();net=C.model(z['ema'],device='cuda').eval().requires_grad_(False)
    assert C.M.B.B.L.R.parameter_hash(net.state_dict())==C.EMA_SHA
    return net

@torch.no_grad()
def integrate(net,state,increment,j,n):
    v=grid(j,n)
    x=torch.as_tensor(state,device='cuda',dtype=torch.float32).clone()
    with sdpa_kernel(SDPBackend.MATH):
      for k in range(n):
        s=math.sqrt(float(v[k]));dv=float(v[k]-v[k+1])
        q=C.P.scaled_score_torch(net,x,sigma=s)
        x=x+np.float32(dv/s)*q+torch.as_tensor(increment[k],device='cuda')
        if not bool(torch.isfinite(x).all()):raise FloatingPointError(f'nonfinite at interval {j}, step {k}')
    return x.cpu().numpy()

def increments(j,chunk,n=None,purpose=203):
    if n is None:n=steps()[j]
    v=grid(j,n)
    z=rng(purpose,j,chunk).standard_normal((n,16,C.N),dtype=np.float32)
    return z*np.sqrt((v[:-1]-v[1:]).astype(np.float32))[:,None,None]

def pilot():
    p=read('PROTOCOL.json');assert C.sha(D/'START_CLEAN_AND_NOISE.npz')==p['start_asset_sha256']
    net=model();rows=[];ix=np.r_[np.arange(8),32+np.arange(8)]
    with np.load(D/'START_CLEAN_AND_NOISE.npz',allow_pickle=False) as a, np.load(D/'REFERENCE_CLEAN_AND_NOISE.npz',allow_pickle=False) as ref:
      for j,n in enumerate(steps()):
        input_state=(a['x'][ix]+np.float32(KNOTS[j])*a['epsilon'][ix]).astype(np.float32)
        fine=increments(j,0,n,purpose=204)
        coarse=fine.reshape(n//2,2,16,C.N).sum(1)
        y1=integrate(net,input_state,coarse,j,n//2)
        y2=integrate(net,input_state,fine,j,n)
        direct=(ref['x']+np.float32(KNOTS[j+1])*ref['epsilon']).astype(np.float64)
        diff=float(np.sqrt(np.mean((y1.astype(np.float64)-y2.astype(np.float64))**2)))
        spread=float(np.sqrt(np.mean(np.var(direct,axis=0,ddof=1))))
        rows.append({'from_sigma':KNOTS[j],'to_sigma':KNOTS[j+1],'coarse_steps':n//2,
          'fine_steps':n,'RMS_difference':diff,'direct_target_spread_RMS':spread,'ratio':diff/spread})
    overall=math.sqrt(np.mean([r['RMS_difference']**2 for r in rows]))/math.sqrt(np.mean([r['direct_target_spread_RMS']**2 for r in rows]))
    passed=overall<=.1 and max(r['ratio'] for r in rows)<=.2
    write('GRID_CHECK.json',{'passed':passed,'overall_ratio':overall,'intervals':rows,'same_Brownian_coupled':True})
    print(json.dumps({'pilot_passed':passed,'overall_ratio':overall,'max_interval_ratio':max(r['ratio'] for r in rows)}),flush=True)
    if not passed:raise RuntimeError('numerical grid check failed; formal transport not launched')

def formal():
    p=read('PROTOCOL.json');assert read('GRID_CHECK.json')['passed']
    assert C.sha(D/'START_CLEAN_AND_NOISE.npz')==p['start_asset_sha256']
    assert C.sha(D/'REFERENCE_CLEAN_AND_NOISE.npz')==p['reference_asset_sha256']
    net=model();out=D/'STATES';out.mkdir(exist_ok=True)
    with np.load(D/'START_CLEAN_AND_NOISE.npz',allow_pickle=False) as a:
      x=a['x'].copy();epsilon=a['epsilon'].copy()
    for chunk in range(N//16):
      for start in START_INDICES:
        state=(x[16*chunk:16*(chunk+1)]+np.float32(KNOTS[start])*epsilon[16*chunk:16*(chunk+1)]).astype(np.float32)
        for j in range(start,len(KNOTS)-1):
          stem=f'from_{label(KNOTS[start])}__to_{label(KNOTS[j+1])}__chunk{chunk:02d}'
          file=out/(stem+'.npz');meta=out/(stem+'.json')
          if meta.exists():
            assert C.sha(file)==C.M.read(meta)['sha256']
            with np.load(file,allow_pickle=False) as a:state=a['state'].copy()
            continue
          inc=increments(j,chunk)
          before=C.M.B.B.L.R.parameter_hash(net.state_dict())
          state=integrate(net,state,inc,j,steps()[j])
          assert before==C.M.B.B.L.R.parameter_hash(net.state_dict())
          C.M.save(file,state=state,sample_id=np.array([f'start_{i:03d}' for i in range(16*chunk,16*(chunk+1))]))
          C.M.write(meta,{'sha256':C.sha(file),'start_sigma':KNOTS[start],'target_sigma':KNOTS[j+1],
            'interval_index':j,'chunk':chunk,'steps':steps()[j],
            'Brownian_seed':[ROOT,203,j,chunk],'no_terminal_D':True,
            'ema_parameter_sha256':C.EMA_SHA})
      print(json.dumps({'chunks_completed':chunk+1,'of':N//16}),flush=True)
    write('STATUS.json',{'state':'completed','source_checkpoint_sha256':C.SHA,
      'effective_paths_per_start':N,'saved_start_target_pairs':sum(len(KNOTS)-1-i for i in START_INDICES),
      'steps_full_path':sum(steps()),'no_training':True,'no_likelihood':True})

if __name__=='__main__':
    import argparse
    q=argparse.ArgumentParser();q.add_argument('phase',choices=('seal','pilot','formal'))
    {'seal':seal,'pilot':pilot,'formal':formal}[q.parse_args().phase]()
