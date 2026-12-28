"""Four independent, single-record prior/DC steps. No batch statistics."""
import torch
from torch import nn
from torch.nn import functional as F


def spectrum(x):
    return torch.fft.rfft(x, norm="ortho")


def wave(x):
    return torch.fft.irfft(x, n=2048, norm="ortho")


def scale(psd):
    return (psd.median(dim=-1, keepdim=True).values + 1e-30).sqrt()


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(width, width, 7, padding=3*dilation, dilation=dilation, groups=width),
            nn.GroupNorm(8, width), nn.Conv1d(width, 2*width, 1), nn.GELU(),
            nn.Conv1d(2*width, width, 1))

    def forward(self, x):
        return x + self.conv(x)


class Prior(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.time = nn.Sequential(nn.Conv1d(2, width, 7, padding=3),
                                  *(Block(width, d) for d in (1, 4, 16, 64)))
        self.film = nn.Sequential(nn.Conv1d(2, 24, 5, padding=2), nn.SiLU(),
                                  nn.Conv1d(24, width, 5, padding=2), nn.Tanh())
        self.readout = nn.Conv1d(width, 1, 5, padding=2, bias=False)

    def forward(self, zf, yf, noise):
        z = wave(zf)
        residual = wave((yf-zf) / (noise+1e-4).sqrt())
        state = torch.stack((z, residual), 1)
        condition = torch.stack(((noise+1e-6).log(),
                                 (zf.abs().square()/(noise+1e-6)).log1p()), 1)
        gain = 1 + .5*self.film(condition)
        # Both signs have identical (even) conditioning. No statistics across rows.
        features = self.time(torch.cat([state, -state]))
        plus, minus = features.chunk(2)
        odd = wave(spectrum(plus-minus)*gain)
        return z + .5*self.readout(odd).squeeze(1)


class NativeColoredUnrollNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.priors = nn.ModuleList(Prior() for _ in range(4))
        self.alpha = nn.Parameter(torch.tensor([0., -1., -2., -3.]))

    def forward(self, y, psd, *, endpoint="outZ"):
        if y.ndim != 2 or y.shape[-1] != 2048 or psd.shape != (len(y), 1025):
            raise ValueError("Expected independent [batch,2048] and [batch,1025] records")
        if endpoint not in ("outZ", "outX"):
            raise ValueError(endpoint)
        bypass = psd.amax(dim=-1) <= 0
        if bypass.any():
            if bypass.all():
                return y
            result = y.clone()
            active = ~bypass
            result[active] = self._active(y[active], psd[active], endpoint)
            return result
        return self._active(y, psd, endpoint)

    def _active(self, y, psd, endpoint):
        sigma = scale(psd)
        yf, noise = spectrum(y/sigma), psd/sigma.square()
        power = yf.abs().square()
        zf = yf * ((power-noise).relu()/(power+1e-8))
        for block, weight in zip(self.priors, F.softplus(self.alpha), strict=True):
            x = block(zf, yf, noise)
            zf = (weight*yf + noise*spectrum(x))/(weight + noise + 1e-8)
        return sigma * (wave(zf) if endpoint == "outZ" else x)
