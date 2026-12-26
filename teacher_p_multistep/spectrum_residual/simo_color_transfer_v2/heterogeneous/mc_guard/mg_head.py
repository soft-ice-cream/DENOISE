"""Same 5707 parameters. Limit X,P,E in the frequency features, preserve the physical MC skip."""
import torch
import numpy as np
from mfdata import tr
from qe_core import mm,odd_teacher
from mg_gate import blend
from mg_local import combination,stack

class Calibrated(tr.Head):
    def forward(self,y,p1,s,d,g):
        # Only the head sees these dimensionless features. No change to the teacher or the spectrum.
        level=s[:,None]
        X=torch.fft.rfft(y/level,norm='ortho')
        P=torch.fft.rfft(p1/level,norm='ortho')
        s2=(X.abs().square()+P.abs().square())*.5
        # Reflected smooth power, five bins; sqrt(64)=8 noise units.
        local=torch.nn.functional.avg_pool1d(torch.nn.functional.pad(s2[:,None,:],(2,2),mode='reflect'),5,stride=1)[:,0,:]
        c=(1.+(local/64.).square()).pow(-.25)
        H=X*c;J=P*c;E=(X-P)*c
        extra=[torch.asinh(v) for a in (H,J,E) for v in (a.real,a.imag)]
        extra.extend([torch.log1p(abs(a)) for a in (H,J,E)])
        extra += [d.log(),torch.linspace(-1,1,X.shape[-1],device=y.device).expand_as(d),level.log().expand_as(d),g[:,None].expand_as(d)]
        q=self.net(torch.stack(extra,dim=1))
        res=q[:,0]*E+torch.complex(q[:,1],q[:,2])
        return p1+level*g[:,None]*torch.fft.irfft(res,n=y.shape[-1],norm='ortho')
