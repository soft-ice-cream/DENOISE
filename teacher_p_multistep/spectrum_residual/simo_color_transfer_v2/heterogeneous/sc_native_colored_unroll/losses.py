"""Dimensionless waveform, multiresolution complex STFT and anti-ripple losses."""
import torch
from model import scale, spectrum


def components(pred, target, estimate, truth):
    unit = scale(estimate)
    pair = torch.cat([pred, target])/unit.repeat(2, 1)
    err = (pred-target)/unit
    wave = err.abs().mean() + err.square().mean()
    terms = []
    for length in (128, 512, 2048):
        windows = pair.unfold(-1, length, length//4)
        taper = torch.hann_window(length, device=pred.device)
        # Keep full-record coverage at the coarsest resolution.
        a, b = spectrum(windows if length == 2048 else windows*taper).chunk(2)
        terms.append(torch.view_as_real(a-b).abs().mean()
                     + (a.abs().log1p()-b.abs().log1p()).abs().mean())
    mask = spectrum(target).abs().square() < .05*truth
    amp = torch.sqrt(spectrum(err).abs().square() + 1e-8)
    interior = mask[:, :-2] & mask[:, 1:-1] & mask[:, 2:]
    curvature = amp.diff(n=2, dim=-1).abs()
    ripple = ((mask*amp).sum()/mask.sum().clamp_min(1)
              + (interior*curvature).sum()/interior.sum().clamp_min(1))
    return dict(L_wave=wave, L_stft=torch.stack(terms).mean(), L_ripple=ripple)
