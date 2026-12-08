"""Load a v14b checkpoint for inference with the published Conv-CP release."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

ANCHOR = (512, 2048)
RANK = 4


class LowRankConv(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.down = nn.Conv1d(original.in_channels, RANK, original.kernel_size, padding=original.padding,
                              dilation=original.dilation, bias=False)
        self.up = nn.Conv1d(RANK, original.out_channels, 1, bias=False)
        nn.init.zeros_(self.up.weight)
        for layer in self.down, self.up:
            layer.to(original.weight)

    def forward(self, features):
        return self.original(features)+self.up(self.down(features))


class GatedPotential(nn.Module):
    """Select a scalar potential by external grid metadata before differentiation."""

    def __init__(self, native, seed):
        super().__init__()
        self.hot = native.requires_grad_(False).eval()
        self.adapted = deepcopy(native)
        # On a non-anchor grid, Phi_hot + (Phi_adapted - Phi_hot) reduces to Phi_adapted.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            for index in 0, 2, 4:
                self.adapted.head.net[index] = LowRankConv(self.adapted.head.net[index])

    def check_grid(self, fs, n):
        self.hot.check_grid(fs, n)

    def potential(self, y, sigma, fs, scale=1.):
        branch = self.hot if (fs, y.shape[-1]) == ANCHOR else self.adapted
        return branch.potential(y, sigma, fs, scale)

    def forward(self, y, sigma, fs, scale=1., *, create_graph=False):
        branch = self.hot if (fs, y.shape[-1]) == ANCHOR else self.adapted
        return branch(y, sigma, fs, scale, create_graph=create_graph)


def load_checkpoint(path, arm, *, device="cpu"):
    """Restore a single arm using the same parameter names as the original experiment."""
    from conv_cp_release.model import ConvCPPotential

    snapshot = torch.load(path, weights_only=True, map_location="cpu")
    if arm not in snapshot["models"]:
        raise ValueError(f"Available arms in {path}: {', '.join(snapshot['models'])}")
    model = ConvCPPotential(native_grid=True)
    if arm == "residual":
        model = GatedPotential(model, snapshot["config"]["seed"])
    model.load_state_dict(snapshot["models"][arm], strict=True)
    return model.to(device).eval().requires_grad_(False)


if __name__ == "__main__":
    import argparse
    from conv_cp_release import predict

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("observed", type=Path, help="NPZ with raw, sigma and optional id")
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--fs", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--scale", type=float, default=1.)
    args = parser.parse_args()
    net = load_checkpoint(args.checkpoint, args.arm, device=args.device)
    with np.load(args.observed, allow_pickle=False) as data:
        wave = predict(net, data["raw"], data["sigma"], fs=args.fs, scale=args.scale)
        output = dict(prediction=wave, sigma=data["sigma"])
        if "id" in data:
            output["id"] = data["id"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as file:
        np.savez_compressed(file, **output)
