"""Paired batch adapter. The original generator owns all noise and quiet-window draws."""
import torch


@torch.no_grad()
def paired_batch(generator, rng, negative_rng):
    y, psd, clean, truth = generator.batch(32, rng)
    indices = torch.randperm(32, generator=negative_rng, device="cpu")[:4].to(y.device)
    target = clean.clone()
    target[indices] = 0
    observation = y.clone()
    observation[indices] = y[indices]-clean[indices]
    return (y,psd,clean,truth), (observation,psd,target,truth), indices
