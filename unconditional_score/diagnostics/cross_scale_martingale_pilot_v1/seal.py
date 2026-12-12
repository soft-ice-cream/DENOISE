"""Seal development, calibration, prior confirmation and application panels."""
from __future__ import annotations
import json,shutil
import numpy as np
import mart_common as C
def clean(n,p):
    r=C.rng(p);law=C.M.B.P.Law();theta=law.theta(r,n);h,detail=law.h(theta,r)
    x=(C.JREF*h/C.M.SCALE).astype(np.float32)
    b=np.array([v['source'] for v in theta]);assert np.all(b[:n//2]=='local') and np.all(b[n//2:]=='global') and np.all(x[:,0]==0)
    truth=np.array([json.dumps({'f':v['f'].tolist(),'zeta':v['zeta'].tolist(),'m':len(v['f'])}) for v in detail])
    return x,b,truth
def main():
    C.D.mkdir(exist_ok=True);assert not (C.D/'SEALED_DATA_AND_RNG_MANIFEST.json').exists()
    z=C.source();raw=C.M.B.B.L.R.parameter_hash(z['model'])
    f=C.D/'FROZEN_GENERATOR_ASSETS';f.mkdir(exist_ok=False)
    old=C.O.D/'FROZEN_GENERATOR_ASSETS';assets={}
    for p in old.iterdir():
      if p.is_file():shutil.copy2(p,f/p.name);assets[p.name]=C.sha(f/p.name)
    x,b,t=clean(64,10);e=C.rng(12).standard_normal((64,C.N)).astype(np.float32)
    C.save('DEVELOPMENT.npz',x=x,epsilon=e,branch=b,truth_json=t,sample_id=np.array([f'dev_{i:03d}' for i in range(64)]))
    x,b,t=clean(256,30);e=C.rng(32).standard_normal((256,2,C.N)).astype(np.float32)
    C.save('PRIOR_CONFIRMATION.npz',x=x,epsilon=e,branch=b,truth_json=t,sample_id=np.array([f'prior_{i:03d}' for i in range(256)]))
    x,b,t=clean(32,40);noise=C.rng(42).standard_normal((32,4,4,C.N)).astype(np.float32)
    y=(C.J[None,None,:,None]*(x[:,None,None,:].astype(np.float64)/C.JREF)+.1*noise.astype(np.float64)).astype(np.float32)
    z64=np.empty((32,4,2,C.N),np.float64);z64[:,:,0]=C.JREF/C.J[2]*y[:,:,2].astype(np.float64)
    z64[:,:,1]=C.JREF/float(C.J@C.J)*np.sum(C.J[None,None,:,None]*y.astype(np.float64),axis=2)
    zz=z64.astype(np.float32);tau=np.array([C.TAU,.05],np.float64);bridge=np.empty((32,2,C.N),np.float32)
    for i in range(32):
      T=tau[0]**2;v=np.square(C.RHO);cov=np.minimum(v[:,None],v[None,:])-v[:,None]*v[None,:]/T
      xi=C.rng(51,i).standard_normal((2,C.N));a=v/T
      bridge[i]=((1-a[:,None])*x[i]+a[:,None]*zz[i,0,0]+np.linalg.cholesky(cov)@xi).astype(np.float32)
    C.save('MEASUREMENTS_AND_BRIDGE_TRUTH.npz',x=x,y=y,z=zz,z64=z64,noise=noise,tau=tau,
      bridge_truth=bridge,branch=b,truth_json=t,sample_id=np.array([f'app_{i:03d}' for i in range(32)]))
    # 32 independent calibration batches, 8 clean each, detached from training and validation.
    cal=[]
    for k in range(32):
      xx,_,_=clean(8,200+k);cal.append(xx)
    C.save('CALIBRATION.npz',x=np.stack(cal),sample_id=np.array([f'cal_{k:02d}' for k in range(32)]))
    files={p.name:C.sha(p) for p in (C.D/'DEVELOPMENT.npz',C.D/'PRIOR_CONFIRMATION.npz',C.D/'MEASUREMENTS_AND_BRIDGE_TRUTH.npz',C.D/'CALIBRATION.npz')}
    C.write('SEALED_DATA_AND_RNG_MANIFEST.json',{'root_seed':C.SEED,'files':files,'generator_assets':assets,
      'purposes':{'10':'development theta','12':'development epsilon','200..231':'calibration theta batches','22':'calibration DSM noise','23':'calibration CP noise and Brownian','30':'prior theta','32':'prior epsilon','40':'application theta','42':'sensor epsilon','51':'application joint bridge truth','50':'SDE Brownian','60':'bootstrap','70':'CP sigma and epsilon','71':'CP independent Brownian paths'},
      'counts':{'development':64,'calibration_batches':32,'prior':256,'application':32},
      'z_quantization_RMS':float(np.sqrt(np.mean((z64-zz.astype(np.float64))**2)))})
    C.write('SOURCE_AND_RESUME_IDENTITIES.json',{'checkpoint':str(C.CK),'checkpoint_sha256':C.SHA,
      'raw_parameter_sha256':raw,'ema_parameter_sha256':C.EMA_SHA,
      'source_step':20000,'source_optimizer_states':134,'source_stream_updates':8000,'assets':assets})
    C.write('PROTOCOL.json',{'source_step':20000,'target_step':22000,'branches':['CTRL_DSM','CP_DSM'],
      'effective_updates_per_branch':2000,'main_batch':8,'CP_start_count':2,'CP_paths':2,'CP_short_steps':8,
      'CP_variance_ratio':.8,'primary_rho':.003,'paths_per_observation_model':64,
      'training_forward_cap':130000,'ordinary_forward_cap':40000,'posterior_forward_cap':3500000,
      'modal_fit_cap':10000,'recovery_extra_pair_cap':25,'no_quality_auto_acceptance':True})
    C.write('COMPUTE_ACCOUNTING.json',{'phase':'sealed','training':0,'training_cap':130000,
      'ordinary':0,'ordinary_cap':40000,'posterior':0,'posterior_cap':3500000,
      'modal':0,'modal_cap':10000,'effective_pair_updates':0,'attempted_pair_updates':0})
    contract=(C.O.D/'SIMULATION_CONTRACT_COMPLETE.md').read_text(encoding='utf8')
    (C.D/'SIMULATION_CONTRACT.md').write_text(contract+'\n本轮生成器按SHA复制，面板独立封存。\n',encoding='utf8')
    print(json.dumps({'sealed':files,'raw_sha256':raw}),flush=True)
if __name__=='__main__':main()
