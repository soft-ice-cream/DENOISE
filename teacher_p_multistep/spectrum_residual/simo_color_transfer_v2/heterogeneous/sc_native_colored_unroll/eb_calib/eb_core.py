"""Strict row-wise empirical-Bayes noise-floor calibration.

The calibration is deliberately independent of labels, panels, or other rows.
It only consumes one waveform and its 1025-bin PSD at a time.  The network and
Protect are called only for rows whose calibrated gamma is positive.
"""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
H = HERE.parent.parent
JOINT = H / "sc_joint_ema"
sys.path.insert(0, str(JOINT))

RAYLEIGH_VAR = 0.2146018366


def gamma_calib(y, psd):
    """Return one gamma per row using the frozen EB-Calib definition."""
    y = np.asarray(y, dtype=np.float64)
    psd = np.asarray(psd, dtype=np.float64)
    if y.ndim != 2 or psd.ndim != 2 or y.shape[0] != psd.shape[0]:
        raise ValueError("EB-Calib expects [batch,2048] and [batch,1025]")
    if y.shape[1] != 2048 or psd.shape[1] != 1025:
        raise ValueError("EB-Calib expects 2048 samples and 1025 PSD bins")

    ym = np.abs(np.fft.rfft(y, n=2048, axis=-1, norm="ortho"))[:, 1:-1]
    sc = psd[:, 2:-2]
    pc = (ym[:, :-2] ** 2 + ym[:, 1:-1] ** 2 + ym[:, 2:] ** 2) / 3.0
    valid = sc > 0
    rho = np.zeros_like(pc)
    np.divide(pc, sc, out=rho, where=valid)
    rho = np.maximum(rho - 1.0, 0.0)
    v = RAYLEIGH_VAR + (0.5 - RAYLEIGH_VAR) * (rho / (rho + 2.0))
    d2 = (ym[:, 2:] - 2.0 * ym[:, 1:-1] + ym[:, :-2]) ** 2
    denom = 6.0 * sc * v
    np.divide(d2, denom, out=d2, where=valid)
    d2[~valid] = np.nan

    has = valid.any(axis=1)
    raw = np.zeros(len(y), dtype=np.float64)
    if has.any():
        raw[has] = np.nanmedian(d2[has], axis=1) / 0.40

    gamma = np.zeros(len(y), dtype=np.float64)
    active = (psd.max(axis=1) > 0) & has & (raw > 0.02)
    mid = active & (raw < 0.10)
    u = np.zeros(len(y), dtype=np.float64)
    u[mid] = (raw[mid] - 0.02) / 0.08
    gamma[mid] = 0.10 * (u[mid] * u[mid] * (3.0 - 2.0 * u[mid]))
    high = active & (raw >= 0.10)
    gamma[high] = np.minimum(1.0, raw[high])
    return gamma


def forward(net, y, psd):
    """Run the frozen outZ network row-wise in deterministic FP32 mode.

    Mode A is deliberate.  Every caller, including the shard evaluator and
    invariant preflight, uses this same public path.  Row-wise execution keeps
    strict single-channel isolation independent of CPU batch reduction order.
    """
    import torch
    y = np.asarray(y, dtype=np.float64)
    psd = np.asarray(psd, dtype=np.float64)
    vals = []
    with torch.inference_mode():
        for row_y, row_psd in zip(y, psd, strict=True):
            out = net(torch.as_tensor(row_y[None, :], dtype=torch.float32),
                       torch.as_tensor(row_psd[None, :], dtype=torch.float32),
                       endpoint="outZ")
            vals.append(out.detach().double().cpu().numpy())
    return np.concatenate(vals, axis=0)


def apply(net, y, psd, counts=None):
    """Apply EB-Calib, frozen B2 outZ, and single.protect row-wise."""
    from single import protect
    y = np.asarray(y, dtype=np.float64)
    psd = np.asarray(psd, dtype=np.float64)
    gamma = gamma_calib(y, psd)
    out = y.copy()
    active = gamma > 0.0
    if counts is not None:
        counts["eb_rows"] += len(y)
        counts["gamma_zero"] += int((~active).sum())
        counts["gamma_active"] += int(active.sum())
    if active.any():
        se = psd[active] * gamma[active, None]
        x = forward(net, y[active], se)
        out[active] = protect(y[active], se, x)
        if counts is not None:
            counts["eb_network_rows"] += int(active.sum())
    assert out.shape == y.shape and np.isfinite(out).all()
    return out, gamma

