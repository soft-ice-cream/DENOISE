"""Frozen positive-noise reverse SDE with one explicit sigma entry point."""
from __future__ import annotations
import hashlib,json,math,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend

D=Path(__file__).resolve().parent
ROOT=D.parents[1]
OLD=ROOT/'diagnostics/single_impact_multiscale_continuation_v1'
sys.path.insert(0,str(OLD))
import audit as A
import frozen_application as FA
B=A.B;N=2048;FS=512;J=np.asarray(FA.J,np.float64);JREF=FA.JREF
SEED=731266511;RHO_HI=.01;RHO_LO=.003
SOURCE_SHA=A.SOURCE_SHA;EMA_SHA=A.EMA_SHA;MODAL_SHA=A.MODAL_SHA

def rng(purpose,*extra):return np.random.default_rng(np.random.SeedSequence([SEED,purpose,*extra]))
def sha(path):return A.sha(path)
def save(name,obj):B.write(D/name,obj)
def npz(path,**arrays):B.save(path,**arrays)
def read(name):return B.read(D/name)
def load_model():
    net=A.S.load();assert B.O.B.parameter_hash(net)==EMA_SHA
    return net.eval().requires_grad_(False)

def _sigma_vector(sigma,count):
    s=np.asarray(sigma,dtype=np.float64)
    if s.ndim==0:s=np.full(count,float(s),np.float64)
    if s.shape!=(count,) or not np.isfinite(s).all() or not np.all(s>0):
        raise ValueError('sigma must be a positive finite standard deviation: scalar or one per record')
    return s

@torch.no_grad()
def _eval(net,u,*,sigma,batch=16):
    x=np.asarray(u,np.float32)
    if x.ndim!=2 or x.shape[1]!=N or not np.isfinite(x).all():
        raise ValueError('u must be finite normalized FP32 records [B,2048]')
    sig=_sigma_vector(sigma,len(x));qq=[];dd=[];ff=[]
    with sdpa_kernel(SDPBackend.MATH):
        for k in range(0,len(x),batch):
            v=torch.as_tensor(x[k:k+batch,None],device='cuda',dtype=torch.float32)
            s=torch.as_tensor(sig[k:k+batch],device='cuda',dtype=torch.float32)
            f=net.raw(v,s)[:,0]
            a=s[:,None].square()+net.sigma_data**2
            q=-s[:,None]*v[:,0]/a+(net.sigma_data/a.sqrt())*f
            d=v[:,0]+s[:,None]*q
            if not torch.isfinite(q).all() or not torch.isfinite(d).all():raise FloatingPointError('nonfinite F/q/D')
            ff.append(f.cpu().numpy());qq.append(q.cpu().numpy());dd.append(d.cpu().numpy())
    return np.concatenate(ff),np.concatenate(qq),np.concatenate(dd)

def scaled_score_with_sigma(net,u,*,sigma,batch=16):return _eval(net,u,sigma=sigma,batch=batch)[1]
def denoise_with_sigma(net,u,*,sigma,batch=16):return _eval(net,u,sigma=sigma,batch=batch)[2]

@torch.no_grad()
def scaled_score_torch(net,u,*,sigma):
    """Tensor interface used inside the SDE; u is [B,N], sigma is SD."""
    if u.ndim!=2 or u.shape[1]!=N:raise ValueError('u shape')
    s=torch.as_tensor(sigma,device=u.device,dtype=torch.float32)
    if s.ndim==0:s=s.expand(len(u))
    if s.shape!=(len(u),) or not torch.isfinite(s).all() or not bool(torch.all(s>0)):
        raise ValueError('sigma must be finite positive SD')
    a=s[:,None].square()+net.sigma_data**2
    with sdpa_kernel(SDPBackend.MATH):f=net.raw(u[:,None],s)[:,0]
    q=-s[:,None]*u/a+(net.sigma_data/a.sqrt())*f
    if not torch.isfinite(q).all():raise FloatingPointError('nonfinite q')
    return q

def grid(tau,steps):
    if steps not in (256,512,1024):raise ValueError('predeclared grid only')
    half=steps//2;T=float(tau)**2
    if not T>RHO_HI**2:raise ValueError('tau must exceed first positive layer')
    v=np.r_[np.geomspace(T,RHO_HI**2,half+1),np.geomspace(RHO_HI**2,RHO_LO**2,half+1)[1:]]
    assert len(v)==steps+1 and np.all(np.diff(v)<0)
    assert abs(v[half]-RHO_HI**2)<1e-18 and abs(v[-1]-RHO_LO**2)<1e-18
    return v

def array_hash(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()
