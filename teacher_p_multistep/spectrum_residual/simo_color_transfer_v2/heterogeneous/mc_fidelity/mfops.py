"""Real-linear fixed-pole reader, differentiable only in the response."""
import numpy as np
import torch
from numpy.linalg import norm
from polefit import roots
from cross_validation import solve
from mfdata import BINS,p,tx
def mode_response(R,ls,at):
    v=roots(ls);s=2j*np.pi*np.asarray(at)
    return R/(s-v)[:,None,None]+R.conj()/(s-v.conj())[:,None,None]
def factors(F,ref):
    f=4.*BINS;v=roots(ref);m=len(v);s=2j*np.pi*f[:,None]
    a=1/(s-v);b=1/(s-v.conj())
    X=np.c_[a+b,1j*(a-b),np.ones(len(f)),(s/abs(s).max())**2]
    B=np.r_[X.real,X.imag];d=norm(B,axis=0)
    u,sval,vh=np.linalg.svd(B/d,full_matrices=False)
    assert sval[-1]>sval[0]*1e-10
    pinv=((vh.T/sval)@u.T)/d[:,None]
    t0=1/(1j*v.imag-v);t1=1/(1j*v.imag-v.conj())
    U=np.c_[np.diag(t0+t1),np.diag(1j*(t0-t1)),np.zeros((m,2))]
    w=tx(F,BINS);w=w.conj()/np.sum(abs(w)**2,axis=1,keepdims=True)
    return dict(t=w,K=U@pinv,cond=sval[0]/sval[-1])
def linear(x,t,K):
    y=torch.fft.rfft(x,dim=-1)[...,40:301]
    H=(y*t[...,None,:]).sum(-3)
    # [...,drive,channel,frequency] -> [...,mode,channel,drive]
    out=torch.cat((H.real,H.imag),dim=-1).to(torch.complex128)@K.T
    return out.transpose(-3,-1)
def adjoint(v,t,K):
    r=np.real(v.transpose(2,1,0)@K.conj())
    h=r[...,:261]+1j*r[...,261:]
    q=np.zeros((*t.shape[:2],v.shape[1],1025),complex)
    q[...,BINS]=h[:,None,:,:]*t.conj()[:,:,None,:]
    return 1024*np.fft.irfft(q,n=2048)
def mechanics(x,t,K,ref,c):
    g=linear(x,t,K)
    d=((g-ref)*ref.conj()).real.sum((-1,-2))/(ref.abs().square().sum((-1,-2))+c)
    return d.mean(0).square().mean()
def prepare(x,F,ref):
    a=factors(F,ref)
    g=linear(*[torch.tensor(q) for q in (x,a['t'],a['K'])])
    a['ref']=g.numpy()
    return a
def controls(x,F,ls):
    a=prepare(x,F,ls)
    t,K,g0=(torch.tensor(a[k]) for k in ('t','K','ref'))
    H=p.weighted(tx(x,BINS),tx(F,BINS),range(F.shape[1]))
    _,R,d=solve(H,4.*BINS,ls);assert d==0
    gt=mode_response(R,ls,[l['f'] for l in ls])
    rng=np.random.default_rng(294004)
    v=rng.normal(size=gt.shape)+1j*rng.normal(size=gt.shape)
    h=rng.normal(size=x.shape)*x.std()
    z=torch.tensor(x,requires_grad=True)
    s=(linear(z,t,K)*torch.tensor(v.conj())).real.sum()
    ag=torch.autograd.grad(s,z)[0].numpy();ad=adjoint(v,a['t'],a['K'])
    delta=np.dot(ad.ravel(),h.ravel())
    vv=lambda q:np.vdot(v,linear(torch.tensor(q),t,K).numpy()).real
    e=1e-4;fd=(vv(x+e*h)-vv(x-e*h))/(2*e)
    y=torch.tensor(np.stack([x+h,x+.5*h]),requires_grad=True)
    fn=lambda q:mechanics(q,t,K,g0,1e-3)
    grad=torch.autograd.grad(fn(y),y)[0]
    u=torch.tensor(rng.normal(size=y.shape)*x.std())
    fd2=((fn(y+e*u)-fn(y-e*u))/(2*e)).item()
    dc=(grad*u).sum().item()
    out=dict(cond=a['cond'],shots=F.shape[1],m=len(gt),solver=norm(gt-a['ref'])/norm(gt),
       adjoint=norm(ag-ad)/norm(ag),fd=abs(fd-delta)/abs(delta),paired_fd=abs(fd2-dc)/abs(dc))
    assert max(out[k] for k in ('solver','adjoint','fd','paired_fd'))<1e-6,out
    return out
