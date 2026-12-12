"""Sealed source, fixed RNGs, and atomic outputs for the EDM-F vs clean-X pair."""
from __future__ import annotations
import copy,hashlib,json,math,os,sys,time,uuid
from pathlib import Path
import numpy as np
import torch

D=Path(__file__).resolve().parent;ROOT=D.parents[1];SEED=731262505;N=2048;FS=512;TAU=.05;J=np.array([.7,-.9,1.1,-1.3]);JREF=math.sqrt(1.05)
sys.path.insert(0,str(ROOT/'diagnostics/low_noise_score_moments_v1'))
import common as L
P=L.C.P;CORE=P.core;OLD=L.OLD
SIGMAS=np.array([math.exp(math.log(.003)+j/3*math.log(.01/.003)) for j in range(4)]+[.03,.05,.1,.3,1.],np.float64)
DEV_SIG=np.array([.003,.01,.03,.05,.1,.3,1.],np.float64)
LABELS=('EDM_F','CLEAN_X')
def rng(purpose,*keys):return np.random.default_rng(np.random.SeedSequence([SEED,purpose,*keys]))
def sha(p):return L.sha(p)
def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def write(p,x):L.write(p,x)
def save(p,**x):L.save(p,**x)
def csv(p,rows):L.csv(p,rows)
def read(p):return L.C.read(p)
def backend():return P.backend()
def source():
 L.check();a=read(L.D/'SOURCE_AND_CACHE_IDENTITIES.json');old=read(OLD/'CHECKPOINT_MANIFEST.json')['groups']['ALIGN_R0']['REFERENCE_J'];assert old['step']==10000 and sha(old['path'])==old['sha256']
 scale=read(ROOT/'diagnostics/pure_v2_4s_pilot/SCALE_V2_CALIBRATION.json')['scale_v2'];assert scale==L.SCALE and JREF==L.JREF
 return {'scale_v2':scale,'G':P.G,'J_ref':JREF,'sigma_data':1.,'old_REF_R0_checkpoint_sha256':old['sha256'],'old_REF_R0_ema_sha256':old['ema_sha256'],'old_REF_R0_path':old['path'],'old_REF_R0_step':10000,'structure_law_export_sha256':sha(ROOT/'diagnostics/pure_v2_4s_pilot/STRUCTURE_LAW_EXPORT.json'),'training_generator_export_sha256':sha(OLD/'TRAINING_GENERATOR_EXPORT.json'),'generator_source_sha256':sha(ROOT/'diagnostics/pure_v2_4s_pilot/pilot.py'),'model_source_sha256':sha(ROOT/'train_score.py'),'modal_evaluator_sha256':sha(ROOT/'diagnostics/pure_v2_modal_identification/modal.py'),'low_noise_report_sha256':sha(L.D/'LOW_NOISE_SCORE_AND_POSTERIOR_MOMENT_REPORT.md'),'corrector_report_sha256':sha(ROOT/'diagnostics/frozen_prior_conditional_corrector_v1/FROZEN_PRIOR_CONDITIONAL_CORRECTOR_REPORT.md')}
def state():return {'numpy_global':np.random.get_state(),'torch_cpu':torch.get_rng_state(),'torch_cuda':torch.cuda.get_rng_state_all()}
def restore(z):np.random.set_state(z['numpy_global']);torch.set_rng_state(z['torch_cpu']);torch.cuda.set_rng_state_all(z['torch_cuda'])
def net():return CORE.PreconditionedScore(P.MODELCFG,1.)
def net_hash(n):return P.model_hash(n)
def inference(n,u,sigma,variant,batch=16):
 """Returns raw, q and D; score math in FP64 for clean-X subtraction."""
 from torch.nn.attention import sdpa_kernel,SDPBackend
 out=[]
 with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
  for k in range(0,len(u),batch):
   uu=torch.as_tensor(u[k:k+batch,None],device='cuda',dtype=torch.float32);ss=torch.full((len(uu),),float(sigma),device='cuda');raw=n.raw(uu,ss)[:,0]
   assert torch.isfinite(raw).all()
   u64=uu[:,0].cpu().numpy().astype(np.float64);r64=raw.cpu().numpy().astype(np.float64);s=float(sigma)
   if variant=='EDM_F':
    a=s*s+1.;q=-s*u64/a+r64/math.sqrt(a);d=u64+s*q
   elif variant=='CLEAN_X':d=r64;q=(d-u64)/s
   else:raise ValueError(variant)
   assert np.isfinite(q).all() and np.isfinite(d).all();out.append((r64,q,d))
 return tuple(np.concatenate([a[j] for a in out],axis=0) for j in range(3))
class Stream:
 def __init__(self,scale):self.law=P.Law();self.scale=scale;self.clean=rng(20);self.sigma=rng(21);self.epsilon=rng(22);self.updates=0
 def draw(self):
  theta=self.law.theta(self.clean,8);h,_=self.law.h(theta,self.clean);x=(JREF*h/self.scale).astype(np.float32);s=np.exp(self.sigma.uniform(math.log(.003),math.log(1.),8)).astype(np.float32);e=self.epsilon.standard_normal((8,N)).astype(np.float32);u=(x+s[:,None]*e).astype(np.float32);self.updates+=1
  assert np.all(x[:,0]==0) and np.isfinite(u).all();return x,s,e,u
 def state_dict(self):return {'clean':copy.deepcopy(self.clean.bit_generator.state),'sigma':copy.deepcopy(self.sigma.bit_generator.state),'epsilon':copy.deepcopy(self.epsilon.bit_generator.state),'updates':self.updates}
 def load(self,z):
  for k in ('clean','sigma','epsilon'):getattr(self,k).bit_generator.state=copy.deepcopy(z[k])
  self.updates=int(z['updates'])
def fixed_clean(count,purpose):
 assert count%2==0;law=P.Law();r=rng(purpose);theta=law.theta(r,count);h,details=law.h(theta,r);x=(JREF*h/L.SCALE).astype(np.float32);branch=np.array([t['source'] for t in theta]);assert sum(branch=='local')==sum(branch=='global')==count//2 and np.all(x[:,0]==0)
 return x,branch,theta,details
def atomic_torch(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
 try:
  torch.save(obj,tmp)
  for j in range(5):
   try:os.replace(tmp,path);return sha(path)
   except OSError as exc:
    if os.name!='nt' or getattr(exc,'winerror',None) not in (5,32,33) or j==4:raise
    time.sleep(.05*2**j)
 finally:
  if tmp.exists():tmp.unlink()
