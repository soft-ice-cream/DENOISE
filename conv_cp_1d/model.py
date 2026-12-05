"""Convolutional convex potentials and their fixed-parameter divergence."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


BOUNDARIES = ("valid", "same", "circular")
POTENTIALS = ("tanh", "debias")
MIN_THRESHOLD_MULTIPLIER = 1e-4


@dataclass(frozen=True)
class ModelConfig:
    kernel_groups: tuple[tuple[int, int], ...] = ((16, 16), (48, 16), (128, 16))
    boundary: str = "same"
    potential: str = "tanh"
    reference_length: int = 256

    def __post_init__(self):
        if self.boundary not in BOUNDARIES:
            raise ValueError(f"invalid boundary {self.boundary!r}; expected {BOUNDARIES}")
        if self.potential not in POTENTIALS:
            raise ValueError(f"invalid potential {self.potential!r}; expected {POTENTIALS}")
        if type(self.reference_length) is not int or self.reference_length < 1:
            raise ValueError(f"reference_length must be positive, got {self.reference_length!r}")
        groups = tuple(tuple(group) for group in self.kernel_groups)
        if not groups or any(
            len(group) != 2 or any(type(v) is not int or v < 1 for v in group)
            for group in groups
        ):
            raise ValueError(f"kernel_groups must contain positive (length, channels), got {groups!r}")
        # A single convolution handles all the channels at each length.
        merged: dict[int, int] = {}
        for length, channels in groups:
            merged[length] = merged.get(length, 0) + channels
        object.__setattr__(self, "kernel_groups", tuple(merged.items()))

    def validate_length(self, n: int) -> None:
        for length, _ in self.kernel_groups:
            if length > n:
                raise ValueError(f"kernel length {length} exceeds signal length {n}")


def _padding(length: int, boundary: str) -> tuple[int, int]:
    if boundary == "valid":
        return 0, 0
    left = (length - 1) // 2
    return left, length - 1 - left


def analyze(y: Tensor, kernel: Tensor, boundary: str) -> Tensor:
    """Apply stride-one cross-correlation to [B, 1, N]."""
    left, right = _padding(kernel.shape[-1], boundary)
    if left or right:
        if boundary == "circular":
            n = y.shape[-1]
            y = torch.cat((y[..., n - left :], y, y[..., :right]), dim=-1)
        else:
            y = F.pad(y, (left, right))
    return F.conv1d(y, kernel)


def adjoint(z: Tensor, kernel: Tensor, boundary: str, n: int) -> Tensor:
    """Apply the Euclidean transpose, including the transpose of padding."""
    lifted = F.conv_transpose1d(z, kernel)
    left, right = _padding(kernel.shape[-1], boundary)
    result = lifted[..., left : left + n]
    if boundary == "circular":
        if left:
            result = result + F.pad(lifted[..., :left], (n - left, 0))
        if right:
            result = result + F.pad(lifted[..., left + n :], (0, n - right))
    return result


def row_norms_squared(kernel: Tensor, boundary: str, n: int) -> Tensor:
    """Return squared row norms with shape [1, channels, 1 or N]."""
    squared = kernel.square()
    if boundary == "same":
        return analyze(kernel.new_ones((1, 1, n)), squared, boundary)
    return squared.sum(dim=-1).reshape(1, -1, 1)


def _bounded_ratio(u: Tensor, tau: Tensor, limit: float) -> Tensor:
    # At the limit tanh has rounded to +/-1 and exp(-s**2/2) to zero.
    # Bound the numerator before division to keep the backward pass finite.
    cap = limit * tau
    return u.clamp(min=-cap, max=cap) / tau


def potential_gradient(u: Tensor, tau: Tensor, kind: str) -> Tensor:
    """Derivative of a unit-weight scalar potential."""
    if kind == "debias":
        t = 0.5 * _bounded_ratio(u, tau, 40.0).square()
        return u * (-torch.expm1(-t))
    s = _bounded_ratio(u, tau, 24.0)
    small = s.clamp(-0.01, 0.01)
    q = small.square()
    # Use the derivative of the energy series to avoid cancellation near zero.
    series = u * q * (1 / 3 + q * (-2 / 15 + q * (17 / 315 - q * 62 / 2835)))
    return torch.where(s.abs() < 0.01, series, u - tau * s.tanh())


def potential_curvature(u: Tensor, tau: Tensor, kind: str) -> Tensor:
    """Second derivative of a unit-weight scalar potential."""
    if kind == "debias":
        t = 0.5 * _bounded_ratio(u, tau, 40.0).square()
        return -torch.expm1(-t) + 2 * t * torch.exp(-t)
    return _bounded_ratio(u, tau, 24.0).tanh().square()


def potential_energy(u: Tensor, tau: Tensor, kind: str) -> Tensor:
    if kind == "debias":
        t = 0.5 * _bounded_ratio(u, tau, 40.0).square()
        small = t.clamp(max=0.001)
        series = 0.5 * u.square() * small * (
            1 / 2 + small * (-1 / 6 + small * (1 / 24 + small * (-1 / 120 + small / 720)))
        )
        regular = 0.5 * u.square() + tau * (tau * torch.expm1(-t))
        return torch.where(t < 0.001, series, regular)
    s = _bounded_ratio(u, tau, 24.0)
    q = s.clamp(-0.01, 0.01).square()
    series = u.square() * q * (1 / 12 + q * (-1 / 45 + q * (17 / 2520 - q * 62 / 28350)))
    log_cosh = u.abs() + tau * (torch.log1p(torch.exp(-2 * s.abs())) - math.log(2))
    regular = 0.5 * u.square() - tau * log_cosh
    return torch.where(s.abs() < 0.01, series, regular)


def _inverse_softplus(value: float) -> float:
    return value + math.log(-math.expm1(-value))


def _dct_kernels(length: int, channels: int, generator: torch.Generator) -> Tensor:
    count = min(length, channels)
    bins = [round(j * (length - 1) / (count - 1)) for j in range(count)] if count > 1 else [0]
    positions = torch.arange(length, dtype=torch.float64) + 0.5
    frequencies = torch.tensor(bins, dtype=torch.float64)
    bank = math.sqrt(2 / length) * torch.cos((math.pi / length) * frequencies[:, None] * positions)
    bank[0].fill_(1 / math.sqrt(length))
    if channels > count:
        extra = torch.randn(channels - count, length, dtype=torch.float64, generator=generator)
        bank = torch.cat((bank, F.normalize(extra, dim=-1)), dim=0)
    return bank[:, None, :]


def _signal_batch(y: Tensor) -> Tensor:
    if not isinstance(y, Tensor) or y.ndim not in (1, 2) or not y.is_floating_point():
        raise ValueError(f"y must be a floating-point Tensor of shape [N] or [B,N], got {getattr(y, 'shape', type(y))}")
    if not y.numel() or not torch.isfinite(y).all():
        raise ValueError(f"y must be nonempty and finite, got shape {tuple(y.shape)}")
    return y.reshape(-1, y.shape[-1])


def _sigma_batch(sigma, y: Tensor) -> Tensor:
    probe = torch.as_tensor(sigma)
    if probe.is_complex() or probe.dtype == torch.bool:
        raise ValueError(f"sigma must be a positive real standard deviation, got {sigma!r}")
    value = torch.as_tensor(sigma, dtype=y.dtype, device=y.device).detach()
    if value.ndim == 0:
        value = value.expand(y.shape[0])
    if value.shape != (y.shape[0],) or not (torch.isfinite(value) & (value > 0)).all():
        raise ValueError(f"sigma must be positive and finite with shape [] or [{y.shape[0]}], got {sigma!r}")
    return value


class ConvCP1D(nn.Module):
    def __init__(self, config: ModelConfig = ModelConfig(), *, seed: int = 0, device=None, dtype=None):
        super().__init__()
        self.config = config
        generator = torch.Generator(device="cpu").manual_seed(seed)
        count = sum(channels for _, channels in config.kernel_groups)
        b = math.sqrt(2 * math.log(max(2, config.reference_length)))
        options = {"dtype": torch.get_default_dtype() if dtype is None else dtype, "device": device}
        self.raw_a0 = nn.Parameter(torch.tensor(_inverse_softplus(0.05), **options))
        self.raw_alpha = nn.Parameter(torch.full((count,), _inverse_softplus(1 / count), **options))
        self.raw_b = nn.Parameter(torch.full((count,), _inverse_softplus(b - MIN_THRESHOLD_MULTIPLIER), **options))
        self.kernels = nn.ParameterList(
            nn.Parameter(_dct_kernels(length, channels, generator).to(**options))
            for length, channels in config.kernel_groups
        )

    @property
    def a0(self) -> Tensor:
        return F.softplus(self.raw_a0)

    def _responses(self, y: Tensor, sigma: Tensor):
        b = MIN_THRESHOLD_MULTIPLIER + F.softplus(self.raw_b)
        alpha = F.softplus(self.raw_alpha)
        offset = 0
        for kernel in self.kernels:
            end = offset + kernel.shape[0]
            tau = sigma[:, None, None] * b[None, offset:end, None]
            gain = alpha[None, offset:end, None]
            yield kernel, analyze(y, kernel, self.config.boundary), tau, gain
            offset = end

    def _inputs(self, y: Tensor, sigma) -> tuple[Tensor, Tensor]:
        batch = _signal_batch(y)
        self.config.validate_length(batch.shape[-1])
        if y.dtype != self.raw_a0.dtype or y.device != self.raw_a0.device:
            raise ValueError(
                f"y has dtype/device {y.dtype}/{y.device}, "
                f"model has {self.raw_a0.dtype}/{self.raw_a0.device}"
            )
        return batch[:, None, :], _sigma_batch(sigma, batch)

    def _estimate(self, y: Tensor, sigma, divergence: bool) -> tuple[Tensor, Tensor | None]:
        batch, sd = self._inputs(y, sigma)
        n = y.shape[-1]
        boundary = self.config.boundary
        kind = self.config.potential
        a0 = self.a0
        prediction = a0 * batch
        div = (n * a0).expand(batch.shape[0]) if divergence else None
        for kernel, u, tau, gain in self._responses(batch, sd):
            prediction = prediction + adjoint(gain * potential_gradient(u, tau, kind), kernel, boundary, n)
            if div is not None:
                curvature = gain * potential_curvature(u, tau, kind)
                div = div + (curvature * row_norms_squared(kernel, boundary, n)).sum(dim=(1, 2))
        return prediction.reshape_as(y), None if div is None else div.reshape(y.shape[:-1])

    def forward(self, y: Tensor, sigma) -> Tensor:
        return self._estimate(y, sigma, divergence=False)[0]

    def forward_with_divergence(self, y: Tensor, sigma) -> tuple[Tensor, Tensor]:
        prediction, div = self._estimate(y, sigma, divergence=True)
        assert div is not None
        return prediction, div

    def energy(self, y: Tensor, sigma) -> Tensor:
        batch, sd = self._inputs(y, sigma)
        value = 0.5 * self.a0 * batch.square().sum(dim=(1, 2))
        for _, u, tau, gain in self._responses(batch, sd):
            value = value + (gain * potential_energy(u, tau, self.config.potential)).sum(dim=(1, 2))
        return value.reshape(y.shape[:-1])


def sure_per_record(prediction: Tensor, y: Tensor, div: Tensor, sigma) -> Tensor:
    """Estimate the total squared error for each record at fixed parameters."""
    batch = _signal_batch(y)
    if prediction.shape != y.shape or div.shape != y.shape[:-1]:
        raise ValueError(f"prediction/divergence shapes {prediction.shape}/{div.shape} do not match y {y.shape}")
    variance = _sigma_batch(sigma, batch).square().reshape(y.shape[:-1])
    return (prediction - y).square().sum(dim=-1) + variance * (2 * div - y.shape[-1])
