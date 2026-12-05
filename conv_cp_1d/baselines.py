"""Classical reference baselines and the original Route 3 adapter."""

from hashlib import sha256
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np


_ROOT_TWO = math.sqrt(2)
_LSE_PATH = (
    Path("unconditional_score/experiments/mechanical_score_tail_coverage_dsm/acceleration_transfer")
    / "route3_lse_sub_evaluation/source/lse_sub_cyclic4.py"
)


def haar_analysis(y: np.ndarray) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    levels = []
    while len(y) >= 2:
        paired = len(y) // 2 * 2
        even, odd = y[:paired:2], y[1:paired:2]
        levels.append(((even - odd) / _ROOT_TWO, y[paired:]))
        y = (even + odd) / _ROOT_TWO
    return y, levels


def haar_synthesis(low: np.ndarray, levels: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    for detail, tail in reversed(levels):
        restored = np.empty(2 * len(detail) + len(tail), dtype=low.dtype)
        restored[: 2 * len(detail) : 2] = (low + detail) / _ROOT_TWO
        restored[1 : 2 * len(detail) : 2] = (low - detail) / _ROOT_TWO
        restored[2 * len(detail) :] = tail
        low = restored
    return low


def haar_sure_threshold(detail: np.ndarray, sigma: float) -> float:
    # At a tied breakpoint all coefficients of that magnitude count as <= t.
    magnitude = np.sort(np.abs(detail))
    n = len(magnitude)
    last = np.flatnonzero(np.r_[magnitude[1:] != magnitude[:-1], True])
    k = last + 1
    threshold = magnitude[last]
    errors = np.cumsum(magnitude**2)[last] + (n - k) * threshold**2 + sigma**2 * (n - 2 * k)
    at_zero = sigma**2 * (n - 2 * np.count_nonzero(magnitude == 0))
    index = int(np.argmin(errors))
    return float(threshold[index]) if errors[index] < at_zero else 0.0


def haar_sure(y: np.ndarray, sigma: float) -> tuple[np.ndarray, dict]:
    low, levels = haar_analysis(y)
    shrunk = []
    for detail, tail in levels:
        threshold = haar_sure_threshold(detail, sigma)
        shrunk.append((np.sign(detail) * np.maximum(np.abs(detail) - threshold, 0), tail))
    return haar_synthesis(low, shrunk), {}


def fft_wiener(y: np.ndarray, sigma: float) -> tuple[np.ndarray, dict]:
    spectrum = np.fft.fft(y, norm="ortho")
    power = np.abs(spectrum)**2
    smooth = sum(np.roll(power, shift) for shift in range(-4, 5)) / 9
    gains = np.divide(np.maximum(smooth - sigma**2, 0), smooth, out=np.zeros_like(smooth), where=smooth > 0)
    return np.fft.ifft(spectrum * gains, norm="ortho").real, {}


def load_lse(route3_root: Path):
    source = route3_root / _LSE_PATH
    if not source.is_file():
        raise FileNotFoundError(f"LSE source {source} is missing; supply the original package with --route3-root")
    digest = sha256(source.read_bytes()).hexdigest()
    name = f"_conv_cp_route3_lse_{digest}"
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, source)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot import the LSE source at {source}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            del sys.modules[name]
            raise

    def estimate(y: np.ndarray, sigma: float) -> tuple[np.ndarray, dict]:
        prediction, diagnostic = module.denoise_lse_sub_cyclic4(y, sigma, return_info=True)
        renamed = {
            f"window_{key}" if "sure" in key else key: value for key, value in diagnostic.items()
        }
        return prediction, renamed

    return estimate, {"source": str(source.resolve()), "sha256": digest}
