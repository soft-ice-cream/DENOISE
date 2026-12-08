"""Apply a single fixed-noise scalar potential on native acquisition grids."""

from copy import deepcopy
from functools import lru_cache
import math

from v14_acquisition import dictionary
from v14_grid_common import check, np, support
from v5_model import coefficients
import torch
from torch import nn
from torch.nn.functional import pad

SIGMA_MIN, SIGMA_MAX = .003, 1.


@lru_cache(maxsize=24)
def spectral_bank(fs, n, device, dtype):
    region, atoms = dictionary(fs, n)
    return region, torch.as_tensor(atoms, device=device, dtype=dtype)


def packed_to_time(packed, region, n):
    bins = region.stop-region.start
    band = torch.complex(packed[:, :bins], packed[:, bins:])/math.sqrt(2.)
    full = pad(band, (region.start, n//2+1-region.stop))
    return torch.fft.irfft(full, n=n, norm="ortho")


class NativePotential(nn.Module):
    """Preserve the v13 parameter names and differentiate through the valid record."""

    def __init__(self, legacy):
        super().__init__()
        self.base = deepcopy(legacy.base)
        self.head = nn.Module()
        self.head.net = deepcopy(legacy.head.net)

    def psi(self, u, sigma, a, b, q, fs):
        n = u.shape[-1]
        extension = (-n) % 4
        # Keep the reflection inside the potential so its adjoint is included.
        padded = torch.cat((u, u[:, -extension-1:-1].flip((-1,))), dim=1) if extension else u
        guide = self.base.features(padded, sigma)[:, :n]
        wave = u*q
        provisional = a*wave+b*guide
        region, bank = spectral_bank(fs, n, wave.device, wave.dtype)
        scale = sigma[:, None]
        raw = torch.fft.rfft(wave, norm="ortho")[:, region]/scale
        pred = torch.fft.rfft(provisional, norm="ortho")[:, region]/scale
        channels = [v.asinh() for z in (raw, pred, raw-pred) for v in (z.real, z.imag)]
        position = torch.linspace(-1., 1., raw.shape[-1], device=u.device, dtype=u.dtype).expand(len(u), -1)
        features = torch.stack((*channels, position, scale.log().expand_as(position)), dim=1)
        correction = scale * packed_to_time(self.head.net(features).flatten(1) @ bank, region, n)
        corrected = guide + correction/b
        return (u*corrected-.5*corrected.square()).sum(1)

    def potential(self, y, sigma, fs, scale=1.):
        normalized = y / scale
        normalized_sigma = sigma / scale
        valid = (normalized_sigma >= SIGMA_MIN) & (normalized_sigma <= SIGMA_MAX)
        stable_sigma = torch.where(valid, normalized_sigma, .1)
        u, a, b, q = coefficients(normalized, stable_sigma)
        identity = .5*normalized.square().sum(1)
        learned = a[:, 0]*identity + (b*q)[:, 0]*self.psi(u, stable_sigma, a, b, q, fs)
        return scale**2 * torch.where(valid, learned, identity)

    def forward(self, y, sigma, fs, scale=1., *, create_graph=False):
        with torch.enable_grad():
            wave = y if y.requires_grad else y.detach().requires_grad_(True)
            normalized = wave / scale
            normalized_sigma = sigma / scale
            valid = (normalized_sigma >= SIGMA_MIN) & (normalized_sigma <= SIGMA_MAX)
            stable_sigma = torch.where(valid, normalized_sigma, .1)
            u, a, b, q = coefficients(normalized, stable_sigma)
            grad, = torch.autograd.grad(self.psi(u, stable_sigma, a, b, q, fs).sum(), u,
                                        create_graph=create_graph)
            return torch.where(valid[:, None], scale*(a*normalized + b*grad), wave)


def predict(model, raw, sigma, fs, *, scale=1., batch=32):
    """Observation-only inference with the original domain fallback."""
    check(raw.ndim == 2 and raw.shape[:1] == sigma.shape and raw.shape[1] >= 8 and
          np.isfinite(raw).all() and np.isfinite(sigma).all() and (sigma > 0).all() and
          np.isfinite(scale) and scale > 0 and batch > 0, "Invalid acceleration or noise input")
    output = raw.astype(np.float32, copy=True)
    valid = np.flatnonzero(support(sigma/scale))
    parameter = next(model.parameters())
    with torch.no_grad():
        for start in range(0, len(valid), batch):
            rows = valid[start:start+batch]
            y = torch.as_tensor(raw[rows], dtype=parameter.dtype, device=parameter.device)
            sd = torch.as_tensor(sigma[rows], dtype=parameter.dtype, device=parameter.device)
            output[rows] = model(y, sd, fs, scale).detach().cpu().numpy()
    check(np.isfinite(output).all(), "Nonfinite native denoising output")
    return output
