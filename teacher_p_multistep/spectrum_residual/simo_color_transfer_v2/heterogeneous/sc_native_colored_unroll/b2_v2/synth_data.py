"""Vectorized B2-v2 dimensionless training stream with fixed 24/4/4 strata."""
import math
import torch
from single import scalar


def _rand(rng, size, *shape, device):
    return torch.rand((size, *shape), generator=rng, device=device)


def _normal(rng, size, *shape, device):
    return torch.randn((size, *shape), generator=rng, device=device)


@torch.no_grad()
def batch(size, rng):
    if size != 32:
        raise ValueError("B2-v2 requires batch size 32")
    device = rng.device
    def rand(*shape):
        return _rand(rng, size, *shape, device=device)
    def normal(*shape):
        return _normal(rng, size, *shape, device=device)

    t = torch.arange(2048, device=device, dtype=torch.float32)
    nm = 16
    u = rand(nm)
    logf = torch.exp(math.log(.002) + (math.log(.46) - math.log(.002)) * u)
    linf = .002 + .458 * u
    freq = torch.where(rand(nm) < .5, logf, linf)
    dense = rand(1) < .5
    d1 = (1 + 5 * rand(1)) / 2048
    d2 = (1 + 5 * rand(1)) / 2048
    pair2 = rand(1) < .5
    freq[:, 1] = torch.where(dense[:, 0], (freq[:, 0] + d1[:, 0]).clamp_max(.46), freq[:, 1])
    freq[:, 3] = torch.where(dense[:, 0] & pair2[:, 0], (freq[:, 2] + d2[:, 0]).clamp_max(.46), freq[:, 3])
    omega = 2 * math.pi * freq
    active = torch.arange(nm, device=device)[None, :] < (1 + (nm * rand(1)).floor())
    amp = normal(nm) * active
    damp = .0004 + .07 * rand(nm)
    phase = omega[..., None] * t
    phi = 2 * math.pi * rand(nm)
    modes = (amp[..., None] * (-damp[..., None] * phase).exp() *
             (phase * (1 - damp.square())[..., None].sqrt() + phi[..., None]).cos()).sum(1)
    onset = torch.where(rand(1) < .5, 2 * rand(1), 2 + 18 * rand(1))
    width = 2 + 10 * rand(1)
    pulse = (math.pi * ((t - onset) / width).clamp(0, 1)).sin().relu()
    impulse = (t == onset.round()).float()
    drive = torch.where(rand(1) < .5, pulse, impulse)
    clean = math.sqrt(4096) * torch.fft.irfft(
        torch.fft.rfft(modes, n=4096, norm="ortho") *
        torch.fft.rfft(drive, n=4096, norm="ortho"), n=4096, norm="ortho")[:, :2048]
    clean = clean / clean.square().mean(1, keepdim=True).sqrt().clamp_min(1e-12)

    grid = torch.linspace(0, 1, 1025, device=device)
    slope = -(3 * rand(1) - 1.5) * grid.clamp_min(1 / 1024).log()
    basis = (math.pi * torch.arange(1, 7, device=device)[:, None] * grid).cos()
    smooth = normal(6) @ basis
    smooth = (smooth - smooth.mean(1, True)) / (smooth.amax(1, True) - smooth.amin(1, True)).clamp_min(1e-12)
    smooth = smooth * (10 + 20 * rand(1)) * math.log(10) / 10
    count = 1 + (3 * rand(1)).floor()
    bumps = torch.arange(3, device=device)[None, :] < count
    offset = (grid - rand(3, 1)) / (.003 + .12 * rand(3, 1))
    band = ((bumps * (2 * rand(3) - 1) * 4)[..., None] * (-.5 * offset.square()).exp()).sum(1)
    flags = (1 + 7 * rand(1)).floor().int()
    log_power = slope * (flags & 1) + smooth * ((flags >> 1) & 1) + band * ((flags >> 2) & 1)
    log_power = log_power - log_power.median(dim=1, keepdim=True).values
    white = rand(1) < .25
    shape = torch.where(white, torch.zeros_like(log_power), log_power.clamp(-4.5, 4.5)).exp()
    energy = (2 * shape.sum(1, True) - shape[:, :1] - shape[:, -1:]) / 2048

    snr = torch.where(rand(1) < .5, 2 + 6 * rand(1), -2 + 37 * rand(1))
    truth = shape / energy * 10 ** (-snr / 10)
    draws = torch.fft.irfft(torch.fft.rfft(normal(5, 2048), norm="ortho") * truth[:, None].sqrt(), n=2048, norm="ortho")
    quiet = draws[:, 1:].transpose(0, 1).double().cpu().numpy()
    estimate = torch.as_tensor(scalar(quiet), device=device, dtype=clean.dtype)

    jitter_mask = rand(1) < .25
    jitter_db = -3 + 6 * rand(1)
    jitter = torch.where(jitter_mask[:24], 10 ** (jitter_db[:24] / 10), torch.ones_like(jitter_db[:24]))
    estimate[:24] = estimate[:24] * jitter
    y = clean + draws[:, 0]
    target = clean.clone()
    target[24:28] = 0
    y[24:28] = draws[24:28, 0]

    probe_snr = 20 + 15 * rand(1)
    probe_truth = shape / energy * 10 ** (-probe_snr / 10)
    probe_noise = torch.randn((4, 5, 2048), generator=rng, device=device)
    probe_draws = torch.fft.irfft(
        torch.fft.rfft(probe_noise, norm="ortho") * probe_truth[28:, None].sqrt(), n=2048, norm="ortho")
    probe_quiet = probe_draws[:, 1:].transpose(0, 1).double().cpu().numpy()
    probe_est = torch.as_tensor(scalar(probe_quiet), device=device, dtype=clean.dtype)
    y[28:] = clean[28:]
    estimate[28:] = probe_est
    truth[28:] = probe_truth[28:]
    return y, estimate, target, truth


@torch.no_grad()
def paired_batch(generator, rng):
    return generator.batch(32, rng)
