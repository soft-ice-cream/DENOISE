"""Three cumulative ablations. The inherited public forward handles row-wise bypass."""
import torch
from torch import nn
from torch.nn import functional as F
from model import NativeColoredUnrollNet, Block, scale, spectrum, wave

ARMS = ("B2-SmoothInit", "B2-MMSE-TopK", "B2-TimeOnly")
ENDS = ("outZ", "outX")


class Prior(nn.Module):
    def __init__(self, time_only, width=48):
        super().__init__()
        self.time = nn.Sequential(
            nn.Conv1d(3 if time_only else 2, width, 7, padding=3),
            *(Block(width, d) for d in (1, 4, 16, 64)))
        if not time_only:
            self.film = nn.Sequential(nn.Conv1d(1, 24, 5, padding=2), nn.SiLU(),
                                      nn.Conv1d(24, width, 5, padding=2), nn.Tanh())
        self.readout = nn.Conv1d(width, 1, 5, padding=2, bias=False)
        self.time_only = time_only

    def forward(self, zf, yf, noise):
        z = wave(zf)
        denom = (noise+1e-4).sqrt()
        residual = wave((yf-zf)/denom)
        if self.time_only:
            state = torch.stack([z, residual, wave(yf/denom)], 1)
        else:
            state = torch.stack([z, residual], 1)
        plus, minus = self.time(torch.cat([state,-state])).chunk(2)
        odd = plus-minus
        if not self.time_only:
            gain = 1+.5*self.film((noise+1e-6).log()[:,None])
            odd = wave(spectrum(odd)*gain)
        return z+.5*self.readout(odd).squeeze(1)


class AblationNet(NativeColoredUnrollNet):
    def __init__(self, arm):
        nn.Module.__init__(self)
        if arm not in ARMS:
            raise ValueError(arm)
        self.priors = nn.ModuleList(Prior(arm==ARMS[2]) for _ in range(4))
        self.alpha = nn.Parameter(torch.tensor([0.,-1.,-2.,-3.]))

    def _active(self, y, psd, endpoint):
        sigma = scale(psd)
        yf, noise = spectrum(y/sigma), psd/sigma.square()
        power = yf.abs().square()
        p_smooth = F.avg_pool1d(power[:,None],5,stride=1,padding=2)[:,0]
        gain0 = ((p_smooth-noise).clamp_min(0)/(p_smooth+1e-8)).clamp_min(.05)
        zf = yf*gain0
        for block, weight in zip(self.priors,.15+F.softplus(self.alpha),strict=True):
            x = block(zf,yf,noise)
            zf = (weight*yf + noise*spectrum(x))/(weight+noise+1e-8)
        return sigma*(wave(zf) if endpoint=="outZ" else x)
