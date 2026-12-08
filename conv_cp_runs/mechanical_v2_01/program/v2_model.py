"""Analytic prefix protection used when development front fidelity fails."""

import torch

from conv_cp_1d import ConvCP1D, ModelConfig, load_checkpoint
from conv_cp_1d.model import analyze, potential_curvature


class PrefixProtected(ConvCP1D):
    """Gradient of F(Sy) + yᵀ(I-S²)y/2 with a fixed diagonal S."""

    def __init__(self, config, *, prefix, ramp, **options):
        super().__init__(config, **options)
        if prefix < 1 or ramp < 0:
            raise ValueError("Expected a positive prefix and nonnegative ramp")
        self.prefix = prefix
        self.ramp = ramp

    def taper(self, y):
        indices = torch.arange(y.shape[-1], dtype=y.dtype, device=y.device)
        if self.ramp:
            phase = ((indices - self.prefix + 1) / self.ramp).clamp(0, 1)
            return torch.sin(0.5 * torch.pi * phase).square()
        return (indices >= self.prefix).to(y.dtype)

    def forward(self, y, sigma):
        gate = self.taper(y)
        return (1-gate.square())*y + gate*super().forward(gate*y, sigma)

    def energy(self, y, sigma):
        gate = self.taper(y)
        return 0.5 * ((1-gate.square()) * y.square()).sum(dim=-1) + super().energy(gate*y, sigma)

    def forward_with_divergence(self, y, sigma):
        gate = self.taper(y)
        square = gate.square()
        batch, sd = self._inputs(gate*y, sigma)
        div = ((1-square) + self.a0*square).sum().expand(batch.shape[0])
        for kernel, u, tau, gain in self._responses(batch, sd):
            row_weight = analyze(square.reshape(1, 1, -1), kernel.square(), self.config.boundary)
            curvature = potential_curvature(u, tau, self.config.potential)
            div = div + (gain * curvature * row_weight).sum(dim=(1,2))
        return self.forward(y, sigma), div.reshape(y.shape[:-1])


def create(config, options, **kwargs):
    if options.get("protect_prefix", 0):
        return PrefixProtected(config, prefix=options["protect_prefix"], ramp=options["ramp"], **kwargs)
    return ConvCP1D(config, **kwargs)


def load(path, device="cpu"):
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record["format_version"] == 1:
        return load_checkpoint(path, device)
    if record["format_version"] != 2 or not record["training"].get("protect_prefix", 0):
        raise ValueError("Unsupported experimental checkpoint")
    if record["dtype"] != "float32" or any(
        p.dtype != torch.float32 or not torch.isfinite(p).all() for p in record["state_dict"].values()
    ):
        raise ValueError("Invalid protected checkpoint")
    model = create(ModelConfig(**record["model"]), record["training"], device=device, dtype=torch.float32)
    model.load_state_dict(record["state_dict"], strict=True)
    return model.eval().requires_grad_(False), {k: v for k, v in record.items() if k != "state_dict"}
