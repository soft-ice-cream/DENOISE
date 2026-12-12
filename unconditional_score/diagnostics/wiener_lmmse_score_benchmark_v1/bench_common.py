"""Frozen identity, original mechanical generator, and atomic artifact helpers."""
from __future__ import annotations
import math,sys,time
from pathlib import Path
import numpy as np
import torch

D=Path(__file__).resolve().parent; ROOT=D.parents[1]
sys.path.insert(0,str(D.parent/'fixed_mechanical_metric_dsm_v1'))
import metric_common as O
N=2048;FS=512;TAU=.05;ROOT_SEED=731265107
SOURCE=D.parent/'fixed_mechanical_metric_dsm_v1/CHECKPOINTS/pair_14000.pt'
SOURCE_SHA='0eecb653ab26c762b813ef6d025e8cfa9ccde34bb19a33e5c158f21a91455192'
MODEL='EUCLID_14000_EMA'
J=O.B.J;JREF=O.B.JREF;SCALE=O.SCALE
def rng(purpose):return np.random.default_rng(np.random.SeedSequence([ROOT_SEED,purpose]))
def read(p):return O.read(p)
def write(p,v):return O.write(p,v)
def save(p,**v):return O.save(p,**v)
def csv(p,rows):return O.csv(p,rows)
def sha(p):return O.sha(p)
def arrsha(a):return O.arrsha(np.asarray(a))
def source():
 assert sha(SOURCE)==SOURCE_SHA
 z=torch.load(SOURCE,map_location='cpu',weights_only=False)
 assert z['step']==14000 and z['new_step']==z['stream']['updates']==2000 and z['state']=='completed_training'
 assert z['source_sha256']==O.SOURCE_SHA and z['metric_file_sha256']==sha(D.parent/'fixed_mechanical_metric_dsm_v1/FIXED_MECHANICAL_METRIC.npz')
 assert len(z['optimizer']['EUCLID']['state'])==134 and all(int(v['step'])==14000 for v in z['optimizer']['EUCLID']['state'].values())
 assert all(torch.isfinite(v).all() for v in z['ema']['EUCLID'].values() if torch.is_tensor(v))
 return z
def clean(count,purpose):
 assert count%2==0
 r=rng(purpose);law=O.B.P.Law();theta=law.theta(r,count);h,detail=law.h(theta,r)
 x=(JREF*h/SCALE).astype(np.float32)
 branch=np.array([v['source'] for v in theta]);assert np.all(branch[:count//2]=='local') and np.all(branch[count//2:]=='global')
 assert np.all(x[:,0]==0) and np.isfinite(x).all()
 return x,branch,theta,detail
def fused(x,purpose,blocks):
 e=rng(purpose).standard_normal((len(x),blocks,4,N)).astype(np.float32)
 h=x.astype(np.float64)/JREF
 y=(J[None,None,:,None]*h[:,None,None,:]+.1*e).astype(np.float32)
 z=(JREF/float(J@J)*np.sum(J[None,None,:,None]*y.astype(np.float64),axis=2)).astype(np.float32)
 return y,z
def accounting(key,value):
 a=read(D/'COMPUTE_ACCOUNTING.json');a[key]=value;write(D/'COMPUTE_ACCOUNTING.json',a)
