"""Exact-gradient Conv-CP inference for the uploaded v13 and v14 weights."""

from functools import lru_cache
from hashlib import sha256
import json
from math import sqrt

import numpy as np
import torch
from torch import nn
from torch.nn.functional import pad

from .acquisition import ANCHOR, ASSETS, DECAYS, RATES, dictionary
from .backbone import Backbone

SIGMA_MIN, SIGMA_MAX = .003, 1.


def coefficients(y, sigma):
    variance = 1. + sigma[:, None].square()
    q = variance.sqrt()
    return y/q, variance.reciprocal(), sigma[:, None]/q, q


@lru_cache(maxsize=12)
def spectral_bank(fs, n, device, dtype):
    region, atoms = dictionary(fs, n)
    return region, torch.as_tensor(atoms, device=device, dtype=dtype)


def packed_to_time(packed, region, n):
    bins = region.stop-region.start
    band = torch.complex(packed[:, :bins], packed[:, bins:])/sqrt(2.)
    full = pad(band, (region.start, n//2+1-region.stop))
    return torch.fft.irfft(full, n=n, norm="ortho")


class Guide(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = Backbone()

    def features(self, u, sigma):
        return self.network(u[:, None, :], sigma)[:, 0, :]


class SpectralHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(8, 24, 5, padding=2), nn.SiLU(),
            nn.Conv1d(24, 24, 5, dilation=2, padding=4), nn.SiLU(),
            nn.Conv1d(24, 16, 3, padding=1), nn.SiLU(),
            nn.Conv1d(16, len(DECAYS), 1),
        )


class ConvCPPotential(nn.Module):
    """Differentiate over the original samples, including the adjoint of padding."""

    def __init__(self, native_grid):
        super().__init__()
        self.native_grid = native_grid
        self.base = Guide()
        self.head = SpectralHead()

    def check_grid(self, fs, n):
        if not self.native_grid and (fs, n) != ANCHOR:
            raise ValueError("v13 Hot uses 512 Hz and 2,048 samples")
        if fs not in RATES or n < 8:
            raise ValueError("Unsupported sampling rate or record length")

    def psi(self, u, sigma, a, b, q, fs):
        n = u.shape[-1]
        extension = (-n) % 4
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

    def potential(self, y, sigma, fs=512, scale=1.):
        self.check_grid(fs, y.shape[-1])
        normalized, normalized_sigma = y/scale, sigma/scale
        valid = (normalized_sigma >= SIGMA_MIN) & (normalized_sigma <= SIGMA_MAX)
        stable_sigma = torch.where(valid, normalized_sigma, .1)
        u, a, b, q = coefficients(normalized, stable_sigma)
        identity = .5*normalized.square().sum(1)
        learned = a[:, 0]*identity + (b*q)[:, 0]*self.psi(u, stable_sigma, a, b, q, fs)
        return scale**2*torch.where(valid, learned, identity)

    def forward(self, y, sigma, fs=512, scale=1., *, create_graph=False):
        self.check_grid(fs, y.shape[-1])
        with torch.enable_grad():
            wave = y if y.requires_grad else y.detach().requires_grad_(True)
            normalized, normalized_sigma = wave/scale, sigma/scale
            valid = (normalized_sigma >= SIGMA_MIN) & (normalized_sigma <= SIGMA_MAX)
            stable_sigma = torch.where(valid, normalized_sigma, .1)
            u, a, b, q = coefficients(normalized, stable_sigma)
            grad, = torch.autograd.grad(self.psi(u, stable_sigma, a, b, q, fs).sum(), u,
                                        create_graph=create_graph)
            return torch.where(valid[:, None], scale*(a*normalized + b*grad), wave)


def load_model(revision="v13-hot", seed=17, *, device="cpu", dtype=torch.float32):
    """Load one published state dict and check the stored parameter names and shapes."""
    manifest = json.loads((ASSETS/"manifest.json").read_text(encoding="utf-8"))
    try:
        entry = manifest["models"][revision][str(seed)]
    except KeyError as error:
        raise ValueError(f"Unknown checkpoint {revision}, seed {seed}") from error
    path = ASSETS/entry["file"]
    if sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch: {path.name}")
    model = ConvCPPotential(native_grid=(revision != "v13-hot"))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.to(device=device, dtype=dtype).eval().requires_grad_(False)


def predict(model, raw, sigma, fs=512, *, scale=1., batch=1):
    """Denoise one waveform or a batch with known Gaussian noise scales."""
    raw = np.asarray(raw)
    single = raw.ndim == 1
    if single:
        raw = raw[None, :]
    if raw.ndim != 2 or not np.isfinite(raw).all() or not np.isfinite(scale) or scale <= 0 or batch < 1:
        raise ValueError("Invalid acceleration, amplitude scale, or batch size")
    model.check_grid(fs, raw.shape[-1])
    sigma = np.asarray(sigma, dtype=np.float32)
    if sigma.ndim == 0:
        sigma = np.full(len(raw), sigma, dtype=np.float32)
    if sigma.shape != (len(raw),) or not np.isfinite(sigma).all() or not (sigma > 0).all():
        raise ValueError("Provide one positive finite noise sigma per waveform")
    output = raw.astype(np.float32, copy=True)
    normalized_sigma = sigma/scale
    active = np.flatnonzero((normalized_sigma >= np.float32(SIGMA_MIN)) & (normalized_sigma <= 1.))
    parameter = next(model.parameters())
    with torch.no_grad():
        for start in range(0, len(active), batch):
            rows = active[start:start+batch]
            y = torch.as_tensor(raw[rows], dtype=parameter.dtype, device=parameter.device)
            sd = torch.as_tensor(sigma[rows], dtype=parameter.dtype, device=parameter.device)
            output[rows] = model(y, sd, fs, scale).detach().cpu().numpy()
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite denoising result")
    return output[0] if single else output
