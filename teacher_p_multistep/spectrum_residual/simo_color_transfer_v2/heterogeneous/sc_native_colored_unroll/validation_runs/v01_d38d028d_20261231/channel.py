"""Read-only V1 single-channel adapter. No FFT window, force or labels enter outputs."""
from __future__ import annotations

from vcommon import PLAN, read, require
import numpy as np
import torch
import eth_models as old
from ablation3k import model as arm

ARMS = tuple(read(PLAN / 'protocol.json')['planned']['contrasts']['full_arms'])
require(len(ARMS) == len(set(ARMS)) == 14, ARMS)
SEEDS = (0, 1)
EB_ARMS = ('B10.s0', 'B10.s1', 'B11.s0', 'B11.s1', 'Init-EBP', 'W-EBP')


def validate(y, s):
    """Validate single-record rows. The EB-only path also permits masked PSD bins."""
    y, s = np.asarray(y), np.asarray(s)
    if y.ndim != 2 or y.shape[1] != 2048 or len(y) == 0:
        raise ValueError('Expected nonempty [row,2048] response')
    if s.shape != (len(y), 1025):
        raise ValueError('Expected aligned [row,1025] PSD')
    for name, x in (('response', y), ('PSD', s)):
        if x.dtype.kind != 'f' or not np.isfinite(x).all():
            raise ValueError('Expected finite real floating ' + name)
    if np.any(s < 0):
        raise ValueError('Negative PSD')
    return y, s


def validate_force_time(force, time):
    """For the scoring boundary only. Neither argument is passed to a model."""
    f, t = np.asarray(force), np.asarray(time)
    if f.ndim not in (1, 2) or f.size == 0 or f.shape[-1] != 2048 or t.shape != (2048,):
        raise ValueError('Expected 2048 synchronous force and time samples')
    if not np.isrealobj(f) or not np.isfinite(f).all() or not np.all(np.any(f != 0, axis=-1)):
        raise ValueError('Nonfinite, complex or silent force')
    if not np.isrealobj(t) or not np.isfinite(t).all() or not np.all(np.diff(t) > 0):
        raise ValueError('Time must be finite and strictly increasing')
    if not np.allclose(np.diff(t), 1. / old.ref.FS, rtol=0, atol=1e-10):
        raise ValueError('Time step differs from 100 Hz ETH acquisition')


def _initial(y, s):
    """The FP32 tensor directly before the first prior in AblationNet._active."""
    v, psd = (torch.as_tensor(a, dtype=torch.float32) for a in (y, s))
    sigma = arm.scale(psd)
    yf, noise = arm.spectrum(v / sigma), psd / sigma.square()
    avg = arm.F.avg_pool1d(yf.abs().square()[:, None], 5, stride=1, padding=2)[:, 0]
    gain = ((avg - noise).clamp_min(0) / (avg + 1e-8)).clamp_min(.05)
    return (sigma * arm.wave(yf * gain)).double().numpy()


def _wiener(y, s):
    # Match the scale and exactly-flat branch in frozen Models.outputs.
    scale = np.sqrt((2*s.sum(1) - s[:, 0] - s[:, -1]) / 2048)
    d = s / scale[:, None]**2
    d[np.max(abs(d-1), axis=1) < 1e-12] = 1.
    return old.single.wiener(y, scale, d)


def _observer(buffer):
    def record(_module, args, output):
        # No return value: record the pre-Protect FP32 output without replacing it.
        require(output.shape == (1, 2048) and output.dtype == torch.float32,
                'Unexpected network width or precision')
        buffer.append(output.detach().double().numpy())
    return record


@torch.inference_mode()
def outputs(models, y, s):
    """Return protocol-ordered outputs and one gamma per independent observation.

    Frozen ETH positive-row inference is used intact. Observe its two outZ passes
    before Protect instead of running either network twice for the same branch.
    Never attach persistent hooks, mutate a checkpoint, or mix rows.
    """
    y, s = validate(y, s)
    active = np.any(s > 0, axis=1)
    if np.any(s[active] <= 0):
        raise ValueError('Full panel requires strictly positive PSD or all-zero rows')
    out = {k: y.copy() for k in ARMS}
    g = np.zeros(len(y), dtype=np.float64)
    n = int(active.sum())
    models.count.update(dict(panel_rows=len(y), zero_psd_rows=len(y)-n))
    for k in ARMS:
        models.count['logical_' + k] += len(y)
    if not n:
        models.count['gamma_zero_rows'] += len(y)
        return out, g

    # The wrappers also fix the legacy Tune/C batch width to one for new comparisons.
    trace = [[], []]
    handles = []
    try:
        for i in SEEDS:
            handles.append(models.b[i].register_forward_hook(_observer(trace[i])))
        for r in np.flatnonzero(active):
            u = np.ascontiguousarray(y[r:r+1], dtype=np.float64)
            v = np.ascontiguousarray(s[r:r+1], dtype=np.float64)
            for items in trace:
                items.clear()
            frozen, gamma = models.outputs(u, v)
            g[r] = gamma.item()
            on = bool(g[r] > 0)
            out['Wsingle'][r] = frozen['Wsingle'][0]
            for i in SEEDS:
                require(len(trace[i]) == 1 + int(on), ('pre-Protect calls', r, i, g[r]))
                out[f'SC-Tune.s{i}'][r] = frozen[f'{old.ST}-s{i}'][0]
                out[f'B00.s{i}'][r] = trace[i][0][0]
                out[f'B01.s{i}'][r] = frozen[f'{old.P}-s{i}'][0]
                if on:
                    out[f'B10.s{i}'][r] = trace[i][1][0]
                out[f'B11.s{i}'][r] = frozen[f'{old.EB}-s{i}'][0]
            if on:
                se = g[r] * v
                for key, op in (('Init-EBP', _initial), ('W-EBP', _wiener)):
                    out[key][r] = old.single.protect(u, se, op(u, se))[0]
    finally:
        for handle in handles:
            handle.remove()
    m = int((g > 0).sum())
    models.count.update(dict(gamma_one_rows=int((g == 1).sum()), gamma_zero_rows=len(g)-m,
                             gamma_interior_rows=int(((g > 0) & (g < 1)).sum()),
                             B00_B01_network_rows=2*n, B10_B11_network_rows=2*m,
                             B00_B10_reused_rows=2*(n+m), protect_Tune_rows=2*n,
                             protect_EB_network_rows=2*m, protect_EB_analytic_rows=2*m,
                             Init_EBP_rows=m, W_EBP_rows=m))
    require(np.all((g >= 0) & (g <= 1)), 'Invalid gamma')
    for k, x in out.items():
        require(x.shape == y.shape and np.isfinite(x).all(), ('output', k))
    return out, g
