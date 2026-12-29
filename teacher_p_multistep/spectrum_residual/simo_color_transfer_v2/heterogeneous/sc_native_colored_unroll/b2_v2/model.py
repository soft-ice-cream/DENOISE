"""B2-v2 full-window strictly single-channel model."""
import torch
from torch import nn
from torch.nn import functional as F

def spectrum(x): return torch.fft.rfft(x, norm="ortho")
def wave(x): return torch.fft.irfft(x, n=2048, norm="ortho")
def scale(psd): return (psd.median(dim=-1,keepdim=True).values+1e-30).sqrt()
class Block(nn.Module):
    def __init__(self,width,dilation):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(width,width,7,padding=3*dilation,dilation=dilation,groups=width),nn.GroupNorm(8,width),nn.Conv1d(width,2*width,1),nn.GELU(),nn.Conv1d(2*width,width,1))
    def forward(self,x): return x+self.conv(x)
class Prior(nn.Module):
    def __init__(self,width=48):
        super().__init__()
        self.time=nn.Sequential(nn.Conv1d(3,width,7,padding=3),*(Block(width,d) for d in (1,4,16,64,256)))
        self.readout=nn.Conv1d(width,1,5,padding=2,bias=False)
    def forward(self,zf,yf,noise):
        z=wave(zf)
        denom=(noise+1e-4).sqrt()
        state=torch.stack((z,wave((yf-zf)/denom),wave(yf/denom)),1)
        plus,minus=self.time(torch.cat([state,-state])).chunk(2)
        return z+.5*self.readout(plus-minus).squeeze(1)
class B2v2Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.priors=nn.ModuleList(Prior() for _ in range(4))
        self.alpha=nn.Parameter(torch.tensor([0.,-1.,-2.,-3.]))
    def forward(self,y,psd,*,endpoint="outZ"):
        if y.ndim!=2 or y.shape[-1]!=2048 or psd.shape!=(len(y),1025): raise ValueError("Expected independent [batch,2048] and [batch,1025] records")
        if endpoint not in ("outZ","outX"): raise ValueError(endpoint)
        bypass=psd.amax(dim=-1)<=0
        if bypass.any():
            if bypass.all(): return y
            out=y.clone(); active=~bypass; out[active]=self._active(y[active],psd[active],endpoint); return out
        return self._active(y,psd,endpoint)
    def _active(self,y,psd,endpoint):
        sigma=scale(psd)
        yf,noise=spectrum(y/sigma),psd/sigma.square()
        power=yf.abs().square()
        p_smooth=F.avg_pool1d(power[:,None],5,stride=1,padding=2)[:,0]
        gain0=((p_smooth-noise).clamp_min(0)/(p_smooth+1e-8)).clamp_min(.05)
        zf=yf*gain0
        for block,weight in zip(self.priors,.20+F.softplus(self.alpha),strict=True):
            x=block(zf,yf,noise)
            zf=(weight*yf+noise*spectrum(x))/(weight+noise+1e-8)
        return sigma*(wave(zf) if endpoint=="outZ" else x)
# aliases used by evaluation and audit
NativeColoredUnrollNet=B2v2Net
