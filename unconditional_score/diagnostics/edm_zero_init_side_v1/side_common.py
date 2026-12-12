"""Frozen source, paired streams, zero-output EDM side branch and atomic I/O."""
from __future__ import annotations
import copy,hashlib,json,math,sys,uuid,os,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'low_noise_parameterization_v1'))
import pair_common as B
ROOT=B.ROOT;P=B.P;N=2048;SEED=731263109;SIGMAS=B.SIGMAS;DEV_SIG=B.DEV_SIG
J=B.J;JREF=B.JREF;LABELS=('CTRL_EDM','SIDE_EDM')
def rng(purpose,*keys):return np.random.default_rng(np.random.SeedSequence([SEED,purpose,*keys]))
def sha(path):return B.sha(path)
def write(path,obj):return B.write(path,obj)
def read(path):return B.read(path)
def save(path,**kwargs):return B.save(path,**kwargs)
def csv(path,rows):return B.csv(path,rows)
def arrsha(a):return B.array_sha(a)
def backend():return B.backend()
def source():
 m=read(ROOT/'diagnostics/reference_impulse_campaign_v2/CHECKPOINT_MANIFEST.json')['groups']['ALIGN_R0']['REFERENCE_J'];p=Path(m['path'])
 assert m['state']=='completed_training' and m['step']==10000 and sha(p)==m['sha256']
 z=torch.load(p,map_location='cpu',weights_only=False)
 assert z['group']=='ALIGN_R0' and z['branch']=='REFERENCE_J' and z['step']==10000 and z['state']=='completed_training' and z['scale_v2']==B.L.SCALE
 assert B.L.R.parameter_hash(z['model'])==m['raw_sha256'] and B.L.R.parameter_hash(z['ema'])==m['ema_sha256']
 assert len(z['optimizer']['state'])==134 and all(int(v['step'])==10000 for v in z['optimizer']['state'].values())
 assert len(z['optimizer']['param_groups'])==1 and z['optimizer']['param_groups'][0]['lr']==1e-4
 assert all(torch.isfinite(v).all() for kind in ('model','ema') for v in z[kind].values())
 return z,m
class SideBranch(nn.Module):
 def __init__(self):
  super().__init__();self.fc1=nn.Linear(1,8);self.fc2=nn.Linear(8,16)
  self.conv1=nn.Conv1d(1,8,5,padding=2);self.conv2=nn.Conv1d(8,8,5,padding=2);self.final=nn.Conv1d(8,1,1)
  for layer in (self.fc1,self.fc2,self.conv1,self.conv2):
   nn.init.kaiming_uniform_(layer.weight,a=math.sqrt(5));nn.init.zeros_(layer.bias)
  nn.init.zeros_(self.final.weight);nn.init.zeros_(self.final.bias)
 def forward(self,v,sigma):
  ell=2*(torch.log(sigma.float())-math.log(.003))/(math.log(1.)-math.log(.003))-1
  gamma,beta=self.fc2(F.silu(self.fc1(ell[:,None]))).chunk(2,dim=1)
  h=F.silu((1+gamma[:,:,None])*self.conv1(v)+beta[:,:,None])
  return self.final(F.silu(self.conv2(h)))
class SideNet(P.core.PreconditionedScore):
 def __init__(self):
  super().__init__(P.MODELCFG,1.);self.side=SideBranch()
 def components(self,u,sigma):
  raw=super().raw(u,sigma)
  v=u.float()/(sigma.float().square()+self.sigma_data**2).sqrt()[:,None,None]
  b=self.side(v,sigma)
  return raw,b
 def raw(self,u,sigma):
  f,b=self.components(u,sigma);return f+b
def net(label,init_side=False):
 if label=='CTRL_EDM':return P.core.PreconditionedScore(P.MODELCFG,1.)
 if label=='SIDE_EDM':
  if init_side:
   with torch.random.fork_rng(devices=[]):
    torch.manual_seed(int(np.random.SeedSequence([SEED,10]).generate_state(1)[0]));return SideNet()
  return SideNet()
 raise ValueError(label)
def parameter_hash(n):return P.model_hash(n)
class Stream:
 def __init__(self,scale):
  self.scale=scale;self.law=P.Law();self.r=rng(20);self.s=rng(21);self.e=rng(22);self.updates=0
 def draw(self):
  theta=self.law.theta(self.r,8);h,_=self.law.h(theta,self.r);x=(JREF*h/self.scale).astype(np.float32)
  s=np.exp(self.s.uniform(math.log(.003),0,8)).astype(np.float32);e=self.e.standard_normal((8,N)).astype(np.float32);u=(x+s[:,None]*e).astype(np.float32);self.updates+=1
  assert np.all(x[:,0]==0) and np.isfinite(u).all()
  return x,s,e,u,theta
 def state_dict(self):return {'r':copy.deepcopy(self.r.bit_generator.state),'s':copy.deepcopy(self.s.bit_generator.state),'e':copy.deepcopy(self.e.bit_generator.state),'updates':self.updates}
 def load(self,z):
  for k in ('r','s','e'):getattr(self,k).bit_generator.state=copy.deepcopy(z[k])
  self.updates=int(z['updates'])
def fixed_clean(count,purpose):
 assert count%2==0;r=rng(purpose);law=P.Law();theta=law.theta(r,count);h,details=law.h(theta,r);x=(JREF*h/B.L.SCALE).astype(np.float32)
 branch=np.array([t['source'] for t in theta]);assert np.all(x[:,0]==0) and sum(branch=='local')==count//2
 return x,branch,theta,details
def inference(n,u,sigma,batch=16,components=False):
 from torch.nn.attention import sdpa_kernel,SDPBackend
 out=[]
 with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
  for k in range(0,len(u),batch):
   uu=torch.as_tensor(u[k:k+batch,None],device='cuda',dtype=torch.float32);ss=torch.full((len(uu),),float(sigma),device='cuda')
   if components and isinstance(n,SideNet):raw,b=n.components(uu,ss);raw=raw+b
   else:raw=n.raw(uu,ss);b=torch.zeros_like(raw)
   f=raw[:,0].cpu().numpy().astype(np.float64);bb=b[:,0].cpu().numpy().astype(np.float64);u64=uu[:,0].cpu().numpy().astype(np.float64)
   a=1+sigma*sigma;q=-sigma*u64/a+f/math.sqrt(a);d=u64+sigma*q
   assert np.isfinite(q).all() and np.isfinite(d).all();out.append((f,q,d,bb))
 return tuple(np.concatenate([row[j] for row in out]) for j in range(4))
def atomic_torch(path,obj):return B.atomic_torch(path,obj)
