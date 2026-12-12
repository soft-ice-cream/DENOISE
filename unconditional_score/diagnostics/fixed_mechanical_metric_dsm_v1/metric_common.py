"""Frozen source and independent data streams for the fixed-metric DSM pair."""
from __future__ import annotations
import copy,hashlib,json,math,sys
from pathlib import Path
import numpy as np
import torch

D=Path(__file__).resolve().parent;ROOT=D.parents[1]
sys.path.insert(0,str(D.parent/'edm_zero_init_side_v1'))
import side_common as B
N=2048;FS=512;ROOT_SEED=731264103;SCALE=B.B.L.SCALE
SOURCE=D.parent/'edm_zero_init_side_v1/CHECKPOINTS/pair_12000.pt'
SOURCE_SHA='dcbae9eef598e845410f692c393fcfd6dbe4d56b57ce393b94e3b6ef181112ba'
LABELS=('EUCLID','MECH_W')
SIGMAS=np.array([math.exp(math.log(.003)+j/3*math.log(.01/.003)) for j in range(4)]+[.03,.05,.1,.3,1.],np.float64)
DEV_SIG=np.array([.003,.01,.03,.05,.1,.3,1.],np.float64)
def rng(purpose):return np.random.default_rng(np.random.SeedSequence([ROOT_SEED,purpose]))
def read(p):return B.read(p)
def write(p,x):return B.write(p,x)
def save(p,**x):return B.save(p,**x)
def csv(p,rows):return B.csv(p,rows)
def sha(p):return B.sha(p)
def arrsha(x):return B.arrsha(np.asarray(x))
def source():
 assert sha(SOURCE)==SOURCE_SHA
 old=read(D.parent/'edm_zero_init_side_v1/STATUS.json')
 assert old['state']=='completed_training' and old['step']==12000 and old['latest_checkpoint_sha256']==SOURCE_SHA
 z=torch.load(SOURCE,map_location='cpu',weights_only=False)
 assert z['step']==12000 and z['new_step']==z['stream']['updates']==2000 and z['state']=='completed_training'
 assert B.B.L.R.parameter_hash(z['ema']['CTRL_EDM'])=='9b94ffc464b72ed651955c149ad8d740bf94ca657fa070b262f34457d598f534'
 assert len(z['optimizer']['CTRL_EDM']['state'])==134
 assert all(int(v['step'])==12000 for v in z['optimizer']['CTRL_EDM']['state'].values())
 assert all(torch.isfinite(v).all() for kind in ('model','ema') for v in z[kind]['CTRL_EDM'].values() if torch.is_tensor(v))
 return z
def clean(count,purpose):
 assert count%2==0
 r=rng(purpose);law=B.P.Law();theta=law.theta(r,count);h,detail=law.h(theta,r)
 x=(B.JREF*h/SCALE).astype(np.float32)
 branch=np.array([q['source'] for q in theta]);assert np.all(branch[:count//2]=='local') and np.all(branch[count//2:]=='global')
 assert np.all(x[:,0]==0) and np.isfinite(x).all()
 return x,branch,theta,detail
class Stream:
 def __init__(self):
  self.law=B.P.Law();self.r=rng(20);self.s=rng(21);self.e=rng(22);self.updates=0
 def draw(self):
  theta=self.law.theta(self.r,8);h,_=self.law.h(theta,self.r)
  x=(B.JREF*h/SCALE).astype(np.float32)
  s=np.exp(self.s.uniform(math.log(.003),0,8)).astype(np.float32)
  e=self.e.standard_normal((8,N)).astype(np.float32)
  u=(x+s[:,None]*e).astype(np.float32);self.updates+=1
  assert np.isfinite(u).all()
  return x,s,e,u,theta
 def state_dict(self):return {'r':copy.deepcopy(self.r.bit_generator.state),'s':copy.deepcopy(self.s.bit_generator.state),'e':copy.deepcopy(self.e.bit_generator.state),'updates':self.updates}
 def load(self,z):
  for k in ('r','s','e'):getattr(self,k).bit_generator.state=copy.deepcopy(z[k])
  self.updates=int(z['updates'])
def model():return B.net('CTRL_EDM')
def backend():return B.backend()
