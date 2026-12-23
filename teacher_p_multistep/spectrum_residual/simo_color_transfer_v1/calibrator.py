"""Common on-grid P1 residuals. No structure descriptors, force, geometry or SNR features."""
import math,numpy as np,torch
from torch import nn
from functools import lru_cache
import train
from methods import avg
N=2048
ARMS=['R','S','J','JW','J0']
@lru_cache(None)
def kappa():
    _,D,L=train.shapes()
    return float(np.arctanh(.98)/np.mean([np.sqrt(avg(np.log(v)**2)) for v in (D,L)]))
def gate(d):
    h=torch.log(d)**2
    a=(2*h.sum(-1)-h[...,0]-h[...,-1])/N
    return (kappa()*a.clamp_min(0).sqrt()).tanh()
def stack(ni,no):
    head=nn.Sequential(nn.Conv1d(ni,32,5,padding=2),nn.SiLU(),
           nn.Conv1d(32,32,5,dilation=2,padding=4),nn.SiLU(),
           nn.Conv1d(32,24,3,dilation=4,padding=4),nn.SiLU(),
           nn.Conv1d(24,16,3,padding=1),nn.SiLU(),nn.Conv1d(16,no,1))
    nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)
    return head
def context(u,mask,joint):
    if not joint:return torch.zeros_like(u.real)
    w=mask[...,None]
    sq=(u.abs()**2*w).sum(1,keepdim=True)/w.sum(1,keepdim=True)
    return torch.log1p(sq).expand_as(u.real)*.5
def position(u):
    return torch.linspace(-1,1,u.shape[-1],device=u.device).expand_as(u.real)
class Calibrator(nn.Module):
    def __init__(self,arm):
        super().__init__()
        assert arm in ARMS
        self.arm=arm
        self.joint=arm not in ['S','R']
        if arm=='R':self.head=train.Head()
        else:self.band=stack(18,3);self.temporal=stack(13,1)
    def forward(self,y,p,s,d,mask):
        # p is Wiener only for J0. All tensors in the same units.
        b,m,n=y.shape
        assert n==N and p.shape==y.shape and mask.shape==(b,m)
        sd=s[:,None,None].expand(-1,m,-1)
        g=gate(d)[...,None] # [b,m,1] when all d are explicit sensor spectra
        if self.arm=='R':
            return self.head(y.flatten(0,1),p.flatten(0,1),sd.reshape(-1),d.flatten(0,1),g.reshape(-1)).reshape_as(y)*mask[...,None]
        u=y/sd;v=p/sd
        U=torch.fft.rfft(u,norm='ortho');V=torch.fft.rfft(v,norm='ortho')
        R=U-V
        ft=[a.asinh() for z in (U,V,R) for a in (z.real,z.imag)]
        ft+= [z.abs().log1p() for z in (U,V,R)]
        ft+=[d.log(),position(U),sd.log().expand_as(d),g.expand_as(d)]
        ft+=[torch.log1p(U.abs()/d.sqrt()),torch.log1p(R.abs()/d.sqrt())]
        ft+=[context(z/d.sqrt(),mask,self.joint) for z in (U,V,R)]
        a=self.band(torch.stack(ft,2).flatten(0,1)).reshape(b,m,3,-1)
        corr=torch.fft.irfft(a[:,:,0]*R+torch.complex(a[:,:,1],a[:,:,2]),n=N,norm='ortho')
        # Last branch operates on time samples with the original shared onset.
        t=position(u)
        un=torch.fft.irfft(R/d.sqrt(),n=N,norm='ortho')
        tt=[z.asinh() for z in (u,v,u-v,corr,un,v+corr)]
        tt+=[t,torch.log1p(1024*(t+1))*.25,sd.log().expand_as(u),g.expand_as(u)]
        tt+=[context(z,mask,self.joint) for z in (u,v,u-v)]
        dt=self.temporal(torch.stack(tt,2).flatten(0,1)).reshape_as(y)
        return (p+g*sd*(corr+dt))*mask[...,None]
def criterion(pred,x,s,d,mask,weight):
    e=(pred-x)/s[:,None,None]
    if weight:
        w=.5+.5/(d+.02)
        r=torch.fft.rfft(e,norm='ortho').abs().square()*w
        loss=(2*r.sum(-1)-r[...,0]-r[...,-1])/N
    else:loss=e.square().mean(-1)
    per=(loss*mask).sum(1)/mask.sum(1)
    return per.mean()

def expand_d(d,m):
    return d[:,None,:].expand(-1,m,-1) if d.ndim==2 else d

@torch.inference_mode()
def check(model,y,p,s,d,mask):
    flat=torch.ones_like(d)
    assert torch.equal(model(y,p,s,flat,mask),p*mask[...,None])
    q=model(y,p,s,d,mask)
    flip=model(y.flip(1),p.flip(1),s,d.flip(1),mask.flip(1)).flip(1)
    gap=(q-flip).abs().max().item()
    assert torch.isfinite(q).all() and torch.allclose(q,flip,atol=1e-5,rtol=1e-5),gap
    rand=torch.Generator().manual_seed(73819)
    h=(~mask)[...,None]
    q2=model(y+h*torch.randn(y.shape,generator=rand),p+h*torch.randn(p.shape,generator=rand),s,d,mask)
    assert torch.allclose(q2,q,atol=1e-6,rtol=1e-6)
    sens=0.
    if not model.joint:
        changed=y.clone();changed[:,1:]=0.
        q3=model(changed,p,s,d,mask)
        sens=float((q[:,0]-q3[:,0]).abs().max())
        assert sens<1.e-6
    return dict(white_identity=True,permutation_error=gap,padding_error=(q-q2).abs().max().item(),solo_leak=sens)
