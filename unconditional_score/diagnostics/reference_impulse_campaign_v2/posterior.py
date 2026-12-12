"""Positive-noise reverse-SDE checks for the frozen simulation campaign."""
from __future__ import annotations
import hashlib,json,math,os,sys,time,uuid
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
import campaign as C
import importlib.util
_spec=importlib.util.spec_from_file_location('campaign_evaluate',C.D/'evaluate.py');E=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(E)
D=C.D;R=C.R;P=C.P;ROOT=C.ROOT;VT=.05**2
def grid(level):
 assert level in (256,512,1024)
 half=level//2
 return np.r_[np.geomspace(VT,.01**2,half+1),np.geomspace(.01**2,.003**2,half+1)[1:]]
def gaussian_control():
 lam=np.r_[1.,.1,.01,np.zeros(29)];r=np.random.default_rng(np.random.SeedSequence([C.SEED,52]));ys=r.standard_normal((2,32))*np.sqrt(lam+VT)
 record=[];worst=0.
 for level in (256,512,1024):
  v=grid(level);m=ys.copy();var=np.zeros(32)
  for i in range(level):
   h=v[i]-v[i+1];fac=1-h/(lam+v[i]);m=m*fac;var=var*fac**2+h
   if i in (level//2-1,level-1):
    vr=v[i+1];analytic_m=(lam+vr)/(lam+VT)*ys;analytic_v=(VT-vr)*(lam+vr)/(lam+VT)
    rel=abs(var-analytic_v)/analytic_v;mx=float(np.max(rel));worst=max(worst,mx)
    record.append({'steps':level,'rho':float(np.sqrt(vr)),'max_mean_abs':float(np.max(abs(m-analytic_m))),'max_cov_relative':mx,'per_direction_cov_relative':rel.tolist()})
 passed=all(x['max_cov_relative']<=.03 and x['max_mean_abs']<=1e-12 for x in record if x['steps']==512)
 C.put(D/'GAUSSIAN_REVERSE_NUMERICAL_CONTROL.json',{'passed':passed,'C_diagonal':lam.tolist(),'observations':ys.tolist(),'records':record,'max_relative_bias':worst,'no_clean_jitter':True})
 return passed
def score(n,x,rho):
 with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
  out=[]
  for j in range(0,len(x),16):
   part=x[j:j+16];s=torch.full((len(part),),float(rho),device='cuda');f=n.raw(part[:,None],s);a=s[:,None,None].square()+1.;q=-s[:,None,None]*part[:,None]/a+f/a.sqrt();out.append(q[:,0]/s[:,None])
  result=torch.cat(out);assert torch.isfinite(result).all();return result
def fine_increments(obs,paths):
 v=grid(1024);r=np.random.default_rng(np.random.SeedSequence([C.SEED,50,obs]));h=v[:-1]-v[1:]
 # Allocate for one observation, never all observations simultaneously.
 a=r.standard_normal((1024,paths,2048)).astype(np.float32);a*=np.sqrt(h).astype(np.float32)[:,None,None]
 return a
def rollout(n,z,level,increment,ledger_key):
 v=grid(level);stride=1024//level;inc=increment.reshape(level,stride,*increment.shape[1:]).sum(axis=1)
 x=torch.as_tensor(np.broadcast_to(z,(increment.shape[1],2048)).copy(),device='cuda',dtype=torch.float32);at={};
 for i in range(level):
  rho=math.sqrt(float(v[i]));h=float(v[i]-v[i+1]);s=score(n,x,rho);x=x+h*s+torch.as_tensor(inc[i],device='cuda')
  if i in (level//2-1,level-1):at['0.01' if i==level//2-1 else '0.003']=x.detach().cpu().numpy()
 led=C.read(D/'GLOBAL_RESOURCE_LEDGER.json');led[ledger_key]+=level*len(x);assert led[ledger_key]<=led['pilot_cap' if ledger_key=='pilot_score_forwards' else 'formal_SDE_cap'];C.put(D/'GLOBAL_RESOURCE_LEDGER.json',led)
 return at
def pilot():
 numeric=C.read(D/'GAUSSIAN_REVERSE_NUMERICAL_CONTROL.json')['passed'] if (D/'GAUSSIAN_REVERSE_NUMERICAL_CONTROL.json').exists() else gaussian_control()
 if not numeric:
  C.put(D/'POSTERIOR_MODULE_ELIGIBILITY.json',{'state':'posterior_grid_resolution_unestablished','reason':'Gaussian 512-step numerical gate failed'});return
 E.identity();nets=E.models();z=np.load(D/'P_REF_TEST.npz',allow_pickle=False);x=z['x'][:4];eps=z['epsilon'][:4];obs=(x+np.float32(.05)*eps).astype(np.float32)
 results=[];start=time.perf_counter()
 for oi in range(4):
  inc=fine_increments(oi,16);ih=hashlib.sha256(inc.tobytes()).hexdigest()
  for label in ('R0_CONT_10000','R0_REF_10000'):
   outputs={level:rollout(nets[label],obs[oi],level,inc,'pilot_score_forwards') for level in (256,512,1024)}
   for layer in ('0.01','0.003'):
    ref=outputs[1024][layer];spread=float(np.sqrt(np.mean((ref-ref.mean(axis=0))**2)))
    for level in (256,512):
     delta=float(np.sqrt(np.mean((outputs[level][layer]-ref)**2)));ratio=delta/spread if spread>0 else None
     results.append({'observation':oi,'model':label,'rho':float(layer),'grid':level,'reference_grid':1024,'path_RMS_difference':delta,'reference_spread_RMS':spread,'normalized_path_RMS_difference':ratio,'increment_sha256':ih})
   C.save(D/'POSITIVE_LAYER_SAMPLES'/f'pilot__{oi}__{label}.npz',z=obs[oi],**{'rho_'+layer.replace('.','_'):arr for layer,arr in outputs[512].items()})
 overall={}
 for label in ('R0_CONT_10000','R0_REF_10000'):
  for layer in ('0.01','0.003'):
   v=[r['normalized_path_RMS_difference'] for r in results if r['model']==label and r['rho']==float(layer) and r['grid']==512]
   overall[label+'_'+layer]=float(np.sqrt(np.mean(np.square(v))))
 passed=all(r['normalized_path_RMS_difference'] is not None and r['normalized_path_RMS_difference']<=.20 for r in results if r['grid']==512) and all(x<=.10 for x in overall.values())
 elapsed=time.perf_counter()-start
 C.put(D/'NEURAL_NESTED_GRID_PILOT.json',{'passed':passed,'results':results,'overall_512_vs_1024':overall,'wall_seconds':elapsed,'score_forwards':C.read(D/'GLOBAL_RESOURCE_LEDGER.json')['pilot_score_forwards'],'nested_increment_identity':True})
 ledger=C.read(D/'GLOBAL_RESOURCE_LEDGER.json');remaining=ledger['start_time']+27000-time.time();projected=elapsed*4194304/229376
 eligible=passed and projected<=min(remaining,ledger['SDE_wall_cap_seconds'])
 C.put(D/'POSTERIOR_MODULE_ELIGIBILITY.json',{'state':'eligible' if eligible else ('posterior_grid_resolution_unestablished' if not passed else 'resource_not_authorized_by_cap'),'gaussian_control_passed':True,'pilot_passed':passed,'pilot_wall_seconds':elapsed,'projected_formal_wall_seconds_from_actual_throughput':projected,'remaining_global_compute_seconds':remaining,'formal_full_32_only':True})
 print(json.dumps({'stage':'pilot','passed':passed,'formal_eligible':eligible,'wall':elapsed,'score_forwards':ledger['pilot_score_forwards']}),flush=True)
def bridge_truth():
 z=np.load(D/'P_REF_TEST.npz',allow_pickle=False);x=z['x'][:32];obs=(x+np.float32(.05)*z['epsilon'][:32]).astype(np.float32);gen=np.random.default_rng(np.random.SeedSequence([C.SEED,51]));out={'x_clean':x,'z':obs}
 for rho in (.01,.003):
  vr=rho*rho;xi=gen.standard_normal((32,2048)).astype(np.float32)
  out['rho_'+str(rho).replace('.','_')]=(x+(vr/VT)*(obs-x)+math.sqrt(vr*(1-vr/VT))*xi).astype(np.float32)
 C.save(D/'BROWNIAN_BRIDGE_TRUTHS.npz',**out)
def formal():
 gate=C.read(D/'POSTERIOR_MODULE_ELIGIBILITY.json');assert gate['state']=='eligible'
 E.identity();nets=E.models();labels=('R0_CONT_10000','R0_REF_10000','R1_CONT_10000','R1_REF_10000');bridge_truth()
 truths=np.load(D/'BROWNIAN_BRIDGE_TRUTHS.npz',allow_pickle=False);obs=truths['z'];started=time.perf_counter()
 for oi in range(32):
  inc=fine_increments(100+oi,64);ih=hashlib.sha256(inc.tobytes()).hexdigest()
  for label in labels:
   path=D/'POSITIVE_LAYER_SAMPLES'/f'formal__{oi:02d}__{label}.npz'
   if path.exists():continue
   progress=D/'POSITIVE_LAYER_SAMPLES'/f'progress__{oi:02d}__{label}.npz';v=grid(512);inc512=inc.reshape(512,2,64,2048).sum(axis=1)
   if progress.exists():
    with np.load(progress,allow_pickle=False) as p:
     assert str(p['increment_sha256'])==ih and str(p['model'])==label and int(p['observation'])==oi
     start_step=int(p['next_step']);x=torch.as_tensor(p['x'].copy(),device='cuda');at01=p['rho_0_01'].copy()
   else:start_step=0;x=torch.as_tensor(np.broadcast_to(obs[oi],(64,2048)).copy(),device='cuda');at01=np.empty((0,2048),np.float32)
   for k in range(start_step,512,32):
    inflight=D/'POSITIVE_LAYER_SAMPLES'/f'inflight__{oi:02d}__{label}.json'
    if inflight.exists():raise RuntimeError('unknown attempted SDE work in previous in-flight block: '+str(inflight))
    C.put(inflight,{'observation':oi,'model':label,'start_step':k,'end_step':k+32,'increment_sha256':ih,'state':'in_flight'})
    for i in range(k,k+32):
     rho=math.sqrt(float(v[i]));h=float(v[i]-v[i+1]);s=score(nets[label],x,rho);x=x+h*s+torch.as_tensor(inc512[i],device='cuda')
     if i==255:at01=x.detach().cpu().numpy()
    led=C.read(D/'GLOBAL_RESOURCE_LEDGER.json');led['formal_SDE_score_forwards']+=32*64;assert led['formal_SDE_score_forwards']<=led['formal_SDE_cap'];C.put(D/'GLOBAL_RESOURCE_LEDGER.json',led)
    C.save(progress,x=x.detach().cpu().numpy(),rho_0_01=at01,next_step=np.array(k+32),increment_sha256=np.array(ih),model=np.array(label),observation=np.array(oi))
    inflight.unlink()
   C.save(path,z=obs[oi],rho_0_01=at01,rho_0_003=x.detach().cpu().numpy(),increment_sha256=np.array(ih),model=np.array(label),observation=np.array(oi))
  led=C.read(D/'GLOBAL_RESOURCE_LEDGER.json');led['SDE_wall_seconds']+=time.perf_counter()-started;C.put(D/'GLOBAL_RESOURCE_LEDGER.json',led);started=time.perf_counter()
  if led['SDE_wall_seconds']>=led['SDE_wall_cap_seconds'] or time.time()>=led['start_time']+27000:
   C.put(D/'POSTERIOR_MODULE_ELIGIBILITY.json',{'state':'resource_limited','completed_observations':oi+1,'required':32});break
  print(json.dumps({'stage':'formal','completed_observations':oi+1,'score_forwards':led['formal_SDE_score_forwards']}),flush=True)
 else:C.put(D/'POSTERIOR_MODULE_ELIGIBILITY.json',{'state':'formal_complete','completed_observations':32,'required':32,'positive_layer_only':True})
if __name__=='__main__':
 cmd=sys.argv[1]
 try:{'gaussian':gaussian_control,'pilot':pilot,'formal':formal}[cmd]()
 except Exception as exc:
  with (D/'ERRORS.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps({'stage':'posterior_'+cmd,'type':type(exc).__name__,'message':str(exc),'time':time.time()})+'\n')
  raise
