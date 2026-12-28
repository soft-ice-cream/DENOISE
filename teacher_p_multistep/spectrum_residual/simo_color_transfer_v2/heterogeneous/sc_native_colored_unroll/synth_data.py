"""Vectorized dimensionless damped modes, independent analytic spectra and quiet draws."""
import math
import torch
from single import scalar


@torch.no_grad()
def batch(size, rng):
    if size % 4:
        raise ValueError("Use multiples of four for stratification")
    device = rng.device

    def rand(*shape):
        return torch.rand(size, *shape, generator=rng, device=device)

    def normal(*shape):
        return torch.randn(size, *shape, generator=rng, device=device)

    def permutation():
        return torch.randperm(size, generator=rng, device=device)[:, None]

    time = torch.arange(2048, device=device)
    active = torch.arange(12, device=device) < 1 + (12*rand(1)).floor()
    freq = .015 + .445*rand(12)
    close = rand(1) < .35
    freq[:, 1:2] = torch.where(close, (freq[:, :1]+(.5+4*rand(1))/2048).clamp_max(.46),
                               freq[:, 1:2])
    omega = 2*math.pi*freq
    fast = permutation() < size//2
    damping = torch.where(fast, .01+.07*rand(12), .0004+.008*rand(12))
    phase = omega[..., None]*time
    phi = 2 * math.pi * rand(12)
    modes = ((normal(12)*active)[..., None] * (-damping[..., None]*phase).exp()
             * (phase*(1-damping.square()).sqrt()[..., None] + phi[..., None]).cos()).sum(1)
    onset = torch.where(permutation() < size//2, 2*rand(1), 2+18*rand(1))
    width = 2 + 10*rand(1)
    pulse = (math.pi*((time-onset)/width).clamp(0, 1)).sin().relu()
    impulse = (time == onset.round()).float()
    drive = torch.where(rand(1) < .5, pulse, impulse)
    # Linear convolution, including the normalization of the orthonormal transform.
    clean = math.sqrt(4096)*torch.fft.irfft(
        torch.fft.rfft(modes, n=4096, norm="ortho") *
        torch.fft.rfft(drive, n=4096, norm="ortho"), n=4096, norm="ortho")[:, :2048]
    clean = clean / clean.square().mean(1, keepdim=True).sqrt().clamp_min(1e-12)
    grid = torch.linspace(0, 1, 1025, device=device)
    slope = -(3*rand(1)-1.5)*grid.clamp_min(1/1024).log()
    basis = (math.pi*torch.arange(1, 7, device=device)[:, None]*grid).cos()
    smooth = normal(6) @ basis
    smooth = (smooth-smooth.mean(1, True))/(smooth.amax(1, True)-smooth.amin(1, True))
    smooth = smooth*(10+20*rand(1))*math.log(10)/10
    count = 1 + (3*rand(1)).floor()
    bumps = torch.arange(3, device=device) < count
    offset = (grid-rand(3, 1))/(.003+.12*rand(3, 1))
    band = ((bumps*(2*rand(3)-1)*4)[..., None]*(-.5*offset.square()).exp()).sum(1)
    flags = (1+7*rand(1)).floor().int()
    log_power = slope*(flags & 1) + smooth*((flags >> 1) & 1) + band*((flags >> 2) & 1)
    log_power = log_power - log_power.median(dim=1, keepdim=True).values
    white = permutation() < size//4
    shape = torch.where(white, 0., log_power.clamp(-4.5, 4.5)).exp()
    energy = (2*shape.sum(1, True)-shape[:, :1]-shape[:, -1:])/2048
    snr = torch.where(permutation() < size//2, 2+6*rand(1), -2+30*rand(1))
    truth = shape/energy * 10**(-snr/10)
    draws = torch.fft.irfft(torch.fft.rfft(normal(5, 2048), norm="ortho") *
                            truth[:, None].sqrt(), n=2048, norm="ortho")
    # The frozen scalar API accepts (windows, independent rows, time).
    quiet = draws[:, 1:].transpose(0, 1).double().cpu().numpy()
    estimate = torch.as_tensor(scalar(quiet), device=device, dtype=clean.dtype)
    return clean + draws[:, 0], estimate, clean, truth
