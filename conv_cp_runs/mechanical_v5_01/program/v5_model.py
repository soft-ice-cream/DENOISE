"""Matched direct and exact-gradient outputs, with the original T0 inference adapter."""

from functools import lru_cache
from pathlib import Path
import sys

from v5_common import ACC, ARMS, N, SEAL, VARIANTS, check, np, read_json, support, verify_file
from v4_model import Backbone
import torch
from torch import nn


def coefficients(y, sigma):
    variance = 1. + sigma[:, None].square()
    q = variance.sqrt()
    return y/q, variance.reciprocal(), sigma[:, None]/q, q


class Student(nn.Module):
    def __init__(self, arm, variant):
        super().__init__()
        self.arm = arm
        self.variant = variant
        self.network = Backbone()
        nn.init.zeros_(self.network.final.weight)
        nn.init.zeros_(self.network.final.bias)

    def features(self, u, sigma):
        return self.network(u[:, None, :], sigma)[:, 0, :]

    def psi(self, u, f):
        overlap = (u*f).sum(1)
        return overlap if self.variant == "alt" else overlap-.5*f.square().sum(1)

    def potential(self, y, sigma):
        u, a, b, q = coefficients(y, sigma)
        return .5*a[:, 0]*y.square().sum(1) + (b*q)[:, 0]*self.psi(u, self.features(u, sigma))

    def gradient_parts(self, y, sigma, create_graph=False):
        with torch.enable_grad():
            wave = y if y.requires_grad else y.detach().requires_grad_(True)
            u, a, b, _ = coefficients(wave, sigma)
            f = self.features(u, sigma)
            grad, = torch.autograd.grad(self.psi(u, f).sum(), u, create_graph=create_graph)
            return a*wave, b, f, grad

    def forward(self, y, sigma, *, create_graph=False):
        if self.arm == "U":
            u, a, b, _ = coefficients(y, sigma)
            return a*y+b*self.features(u, sigma)
        skip, b, _, gradient = self.gradient_parts(y, sigma, create_graph)
        return skip+b*gradient


def make_model(arm, seed, variant="base", device="cpu", dtype=torch.float32):
    check(arm in ARMS and variant in VARIANTS and (variant != "alt" or arm == "G"), "Invalid student")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Student(arm, variant)
    return model.to(device=device, dtype=dtype)


def load_model(path, device="cuda", dtype=torch.float32):
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    check(snapshot["format"] == "v5", "Unexpected student checkpoint")
    model = make_model(snapshot["arm"], snapshot["seed"], snapshot["variant"], device, dtype)
    model.load_state_dict(snapshot["state"], strict=True)
    return model.eval().requires_grad_(False), snapshot


@lru_cache(maxsize=2)
def teacher_parts(method):
    entry = read_json(SEAL)["baselines"][method]
    verify_file(entry["file"], entry["sha256"])
    paths = sys.path.copy()
    try:
        sys.path.insert(0, str(ACC))
        import network

        check(Path(network.__file__).resolve() == ACC / "network.py", "Wrong historical inference adapter")
        net = network.build(network.origin("T0" if method == "T0" else "B0")).eval().requires_grad_(False)
        return net, network.infer_net, network.valid_noise
    finally:
        # The historical loader prepends directories containing unqualified modules
        # also used by the scoring workers when they spawn on Windows.
        sys.path[:] = paths


def teacher_prediction(raw, sigma, method="T0"):
    net, infer, valid_noise = teacher_parts(method)
    mask = support(sigma)
    check(np.array_equal(mask, valid_noise(sigma)), "Teacher support adapter mismatch")
    if mask.all():
        return infer(net, raw, sigma)[1]
    output = np.asarray(raw, dtype=np.float32).copy()
    if mask.any():
        output[mask] = infer(net, raw[mask], sigma[mask])[1]
    return output


def student_prediction(model, obs, batch=32):
    raw, sigma = obs["raw"], obs["sigma"]
    check(raw.shape == (len(sigma), N) and np.isfinite(raw).all()
          and np.isfinite(sigma).all() and (sigma > 0).all(), "Invalid student observations")
    output = raw.astype(np.float32, copy=True)
    parameter = next(model.parameters())
    index = np.flatnonzero(support(sigma))
    with torch.no_grad():
        for start in range(0, len(index), batch):
            part = index[start:start+batch]
            y = torch.as_tensor(raw[part], device=parameter.device, dtype=parameter.dtype)
            sd = torch.as_tensor(sigma[part], device=parameter.device, dtype=parameter.dtype)
            output[part] = model(y, sd).detach().cpu().numpy()
    check(np.isfinite(output).all(), "Nonfinite student output")
    return output
