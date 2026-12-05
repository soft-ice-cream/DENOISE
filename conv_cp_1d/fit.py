"""Independent per-record SURE fitting and paired-data supervised training."""

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path

import numpy as np
import torch

from .data import Observations, Truth, check_splits
from .model import ConvCP1D, ModelConfig, sure_per_record


DTYPES = {"float32": torch.float32, "float64": torch.float64}
CHECKPOINT_VERSION = 1


def _check_optimizer_settings(config) -> None:
    if type(config.lr) not in (int, float) or not math.isfinite(config.lr) or config.lr <= 0:
        raise ValueError(f"lr must be finite and positive, got {config.lr!r}")
    if type(config.seed) is not int or not 0 <= config.seed < 2**64:
        raise ValueError(f"seed must be an unsigned 64-bit integer, got {config.seed!r}")
    if config.dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {tuple(DTYPES)}, got {config.dtype!r}")
    torch.device(config.device)


@dataclass(frozen=True)
class FitConfig:
    steps: int = 100
    lr: float = 0.003
    seed: int = 0
    dtype: str = "float64"
    device: str = "cpu"

    def __post_init__(self):
        _check_optimizer_settings(self)
        if type(self.steps) is not int or self.steps < 0:
            raise ValueError(f"steps must be a nonnegative integer, got {self.steps!r}")


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 20
    batch_size: int = 16
    lr: float = 0.001
    seed: int = 0
    dtype: str = "float64"
    device: str = "cpu"

    def __post_init__(self):
        _check_optimizer_settings(self)
        for name in ("epochs", "batch_size"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _parameters_finite(model: ConvCP1D) -> bool:
    return all(torch.isfinite(p).all() for p in model.parameters())


def _gradients_finite(model: ConvCP1D) -> bool:
    return all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@torch.inference_mode(False)
@torch.enable_grad()
def denoise_sure(
    y: np.ndarray,
    sigma: float,
    config: ModelConfig = ModelConfig(),
    fit_config: FitConfig = FitConfig(),
) -> tuple[np.ndarray, dict]:
    """Fit a fresh model using only the observation and its known noise scale."""
    wave = np.asarray(y)
    scale = np.asarray(sigma)
    if wave.ndim != 1 or not wave.size or wave.dtype.kind not in "fiu" or not np.isfinite(wave).all():
        raise ValueError(f"y must be a finite, nonempty real waveform, got {wave.shape}/{wave.dtype}")
    if scale.ndim != 0 or scale.dtype.kind not in "fiu" or not (np.isfinite(scale) and scale > 0):
        raise ValueError(f"sigma must be a finite positive real scalar, got {sigma!r}")
    n = len(wave)
    config.validate_length(n)
    # With tau = sigma * b, working in noise units minimizes SURE/(N*sigma**2).
    # This change of units uses the known sigma throughout the optimization.
    sd = float(scale)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        normalized = wave.astype(np.float64) / sd
    data = torch.tensor(normalized, dtype=DTYPES[fit_config.dtype], device=fit_config.device)
    model = ConvCP1D(
        replace(config, reference_length=n), seed=fit_config.seed, device=data.device, dtype=data.dtype
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=fit_config.lr)
    best_value = math.inf
    best_state = None
    initial_value = math.nan
    best_step = 0
    executed = 0
    status = "ok"
    failed_step = None
    for step in range(fit_config.steps + 1):
        if not _parameters_finite(model):
            status, failed_step = "nonfinite_parameter", step
            break
        prediction, div = model.forward_with_divergence(data, 1.0)
        fixed_sure = sure_per_record(prediction, data, div, 1.0)
        objective = fixed_sure / n
        current = objective.item()
        if not math.isfinite(current) or not torch.isfinite(prediction).all() or not torch.isfinite(div):
            status, failed_step = "nonfinite_sure", step
            break
        if step == 0:
            initial_value = fixed_sure.item()
        if current < best_value:
            best_state, best_value, best_step = deepcopy(model.state_dict()), current, step
        if step == fit_config.steps:
            break
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        if not _gradients_finite(model):
            status, failed_step = "nonfinite_gradient", step + 1
            break
        optimizer.step()
        executed += 1

    if best_state is None:
        raise FloatingPointError(f"initial SURE state failed: {status}")
    model.load_state_dict(best_state)
    with torch.no_grad():
        prediction, div = model.forward_with_divergence(data, 1.0)
        result = prediction.cpu().numpy().astype(np.float64) * sd
        sure = sure_per_record(prediction, data, div, 1.0).item() * sd * sd
    initial_sure = initial_value * sd * sd
    if not np.isfinite(result).all() or not (math.isfinite(sure) and math.isfinite(initial_sure)):
        raise FloatingPointError("prediction or SURE overflows in the input units")
    return result, {
        "status": status,
        "failed_step": failed_step,
        "best_step": best_step,
        "steps_executed": executed,
        "initial_sure_total": initial_sure,
        "sure_total": sure,
        "sure_per_point": sure / n,
        "div_frozen": div.item(),
    }


def _paired_batch(obs: Observations, truth: Truth, indices, model: ConvCP1D):
    options = {"dtype": model.raw_a0.dtype, "device": model.raw_a0.device}
    return (
        torch.as_tensor(obs.raw[indices], **options),
        torch.as_tensor(obs.sigma[indices], **options),
        torch.as_tensor(truth.clean[indices], **options),
    )


@torch.inference_mode()
def _validation_mse(model, obs, truth, batch_size) -> float:
    total = 0.0
    for start in range(0, len(obs.ids), batch_size):
        y, sigma, x = _paired_batch(obs, truth, slice(start, start + batch_size), model)
        total += (model(y, sigma) - x).square().sum(dtype=torch.float64).item()
    return total / obs.raw.size


def train_supervised(
    train: Observations,
    training_truth: Truth,
    validation: Observations,
    validation_truth: Truth,
    config: ModelConfig = ModelConfig(),
    settings: TrainConfig = TrainConfig(),
) -> tuple[dict, list[dict]]:
    for obs, truth in ((train, training_truth), (validation, validation_truth)):
        if not np.array_equal(obs.ids, truth.ids) or obs.raw.shape != truth.clean.shape:
            raise ValueError("paired observations and clean truth must be aligned")
        config.validate_length(obs.raw.shape[1])
    check_splits(training_truth, validation_truth)
    model = ConvCP1D(config, dtype=DTYPES[settings.dtype], device=settings.device, seed=settings.seed)
    generator = torch.Generator(device="cpu").manual_seed(settings.seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.lr)
    history = []
    best_mse = math.inf
    best_epoch = 0
    best_state = None
    for epoch in range(1, settings.epochs + 1):
        model.train()
        indices = torch.randperm(len(train.ids), generator=generator).numpy()
        train_error = 0.0
        for start in range(0, len(indices), settings.batch_size):
            subset = indices[start : start + settings.batch_size]
            y, sigma, x = _paired_batch(train, training_truth, subset, model)
            loss = (model(y, sigma) - x).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite training loss at epoch {epoch}, batch start {start}")
            train_error += loss.item() * x.numel()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not _gradients_finite(model):
                raise FloatingPointError(f"nonfinite training gradient at epoch {epoch}, batch start {start}")
            optimizer.step()
            if not _parameters_finite(model):
                raise FloatingPointError(f"nonfinite parameter at epoch {epoch}, batch start {start}")
        model.eval()
        mse = _validation_mse(model, validation, validation_truth, settings.batch_size)
        if not math.isfinite(mse):
            raise FloatingPointError(f"nonfinite validation MSE at epoch {epoch}")
        history.append({"epoch": epoch, "train_mse": train_error / train.raw.size, "validation_mse": mse})
        if mse < best_mse:
            best_mse, best_epoch = mse, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    return {
        "format_version": CHECKPOINT_VERSION,
        "model": asdict(config),
        "training": asdict(settings),
        "dtype": settings.dtype,
        "best_epoch": best_epoch,
        "validation_mse": best_mse,
        "state_dict": best_state,
    }, history


def load_checkpoint(path: Path, device: str = "cpu") -> tuple[ConvCP1D, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != CHECKPOINT_VERSION:
        raise ValueError(f"unsupported checkpoint format in {path}")
    config = ModelConfig(**checkpoint["model"])
    dtype = DTYPES.get(checkpoint["dtype"])
    if dtype is None:
        raise ValueError(f"unsupported checkpoint dtype {checkpoint['dtype']!r}")
    weights = checkpoint["state_dict"]
    if not isinstance(weights, dict) or any(
        not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype or not torch.isfinite(tensor).all()
        for tensor in weights.values()
    ):
        raise ValueError(f"invalid checkpoint weights in {path}")
    model = ConvCP1D(config, dtype=dtype, device=device)
    model.load_state_dict(weights, strict=True)
    model.eval().requires_grad_(False)
    return model, {key: value for key, value in checkpoint.items() if key != "state_dict"}
