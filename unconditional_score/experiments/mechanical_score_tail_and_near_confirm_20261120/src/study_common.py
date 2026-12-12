"""Shared, read-only interfaces for the mechanical tail and near-frequency study."""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT.parent
PILOT_STUDY = EX / "mechanical_score_t0_lmmse_paired"
OLD = PILOT_STUDY / "run01"
CONTRACT = EX / ("eps_next_integrated_damping_and_query_adaptation/RESULTS/"
                 "机械振动Score新结构配对比较_本轮分析与下一步详细方案.md")
sys.path.insert(0, str(PILOT_STUDY))

from experiment_data import (
    CK, EMA_SHA, FS, N, PILOT, PROJECT, SCALE, SIGMAS, archive, digest, identity,
    inspect_history, linear_residual, linear_scores, load_arrays, make_panel,
    read, require, rows, save, sha, stamp, table, verified, write,
)
from mechanical_attribution import BAND, FREQ, LOCK, end_energy, fit_local, peak_result, truth
from paired_results import ARMS, md_table, number

ALPHA, DRAW_COUNT = .05, 24000
AMP_RMS_QUANTILES = [.01, .05, .5, .9, .95, .99, .999]
FREQ_CUT = 30.
GAIN_NAMES = ("regular", "raised", "extreme")
GAIN_WEIGHT = (7/8, 1/12, 1/24)
RARE_WEIGHT = .5 * .1875 * (FREQ_CUT - 10) / (220 - 10)
STRUCTURES = ("local", "global_other", "global_low_single")
STRUCTURE_WEIGHT = (.5, .5 - RARE_WEIGHT, RARE_WEIGHT)
NEAR_SCALES = (.7, 1.)


def load_generator():
    if str(PILOT) not in sys.path:
        sys.path.append(str(PILOT))
    import build_data
    require(float(build_data.SCALE) == SCALE, "Generator normalization differs")
    return build_data.SOURCE


def structure_group(branch, f):
    if branch == "local":
        return "local"
    return "global_low_single" if len(f) == 1 and f[0] < FREQ_CUT else "global_other"


def gain_group(g):
    return GAIN_NAMES[0] if g <= 1 else (GAIN_NAMES[1] if g <= 4 else GAIN_NAMES[2])


def frf(x, impulse):
    return SCALE * np.fft.rfft(x, axis=-1)[..., BAND] / (FS * np.asarray(impulse)[..., None])


def reread_frozen_study():
    """The prior runner checks its repaired verifier against the original locked source."""
    from run_comparison import verify_delivery
    state = read(OLD / "audit/RUN_STATUS.json")
    lock = read(OLD / "audit/PROTOCOL_LOCK.json")
    evidence = verify_delivery(OLD, state, lock, state["network_samples"])
    require(state["state"] == "COMPLETE" and state["ema_unchanged_verified"], "Earlier result was not verified")
    require(state["optimizer_updates"] == state["posterior_paths"] == 0, "Unexpected earlier activity")
    return evidence, state


def values(points, func):
    return np.asarray([func(p) for p in points], dtype=np.float64)


def quantiles(x, probabilities=(.05, .5, .95)):
    a = np.asarray(x, dtype=np.float64)
    return [float(v) for v in np.quantile(a, probabilities)] if len(a) else [None] * len(probabilities)


def strongest_two(w, tx):
    """Recover the same two truth windows as peak_result and choose maxima by height."""
    from scipy.signal import find_peaks
    if len(tx["fd"]) < 2:
        return [None, None], None, None
    j = int(np.argmin(np.diff(tx["fd"])))
    gap = float(np.diff(tx["fd"])[j])
    if gap > LOCK["near_gap_hz"]:
        return [None, None], None, None
    spectrum = np.abs(np.fft.rfft(w))
    indices, _ = find_peaks(spectrum)
    indices = indices[BAND[indices]]
    match = []
    for f in tx["fd"][j:j+2]:
        candidates = indices[abs(FREQ[indices] - f) <= min(1., .49 * gap)]
        p = candidates[np.argmax(spectrum[candidates])] if len(candidates) else None
        match.append((float(FREQ[p]), float(spectrum[p])) if p is not None else None)
    return match, j, gap


def waveform_metrics(w, x):
    en = float(x @ x)
    g = float((w @ x) / en)
    shape = float((w - g*x) @ (w - g*x) / en)
    wmse = float(np.mean((w-x)**2))
    t = end_energy(w)
    tx = end_energy(x)
    return dict(g=g, projected_clean_rms=g * math.sqrt(en / N), amplitude_error=abs(g-1),
        shape_error=math.sqrt(shape), amplitude_fraction=(g-1)**2,
        shape_fraction=shape, norm_ratio=float(np.linalg.norm(w) / math.sqrt(en)),
        clean_pearson=float(np.corrcoef(w, x)[0, 1]), waveform_mse=wmse,
        waveform_relative_mse=wmse*N/en, energy_ratio=float(w@w/en),
        peak_ratio=float(np.max(np.abs(w))/np.max(np.abs(x))),
        t90_abs_error_s=abs(t-tx))


def frf_metrics(a, b, ref):
    power = abs(b)**2
    total = float(power.sum())
    abs_err = float(np.sum(abs(a-b)**2))
    amp = float(np.sum((abs(a)-abs(b))**2))
    live = (abs(b) > 1e-6*np.max(abs(b))) & (abs(a) > 1e-6*np.max(abs(b)))
    phase_energy = float(power[live].sum())
    phase_err = (
        float(np.sqrt(np.sum(power[live]*np.angle(a[live]*b[live].conj())**2)/phase_energy))
        if phase_energy else None
    )
    return dict(clean_band_energy=total, complex_absolute=abs_err, complex_fixed=abs_err/ref,
        complex_relative=abs_err/total, log1p_relative=float(np.log1p(abs_err/total)),
        amplitude_absolute=amp, amplitude_relative=amp/total,
        phase_weighted_rms=phase_err, phase_coverage=phase_energy/total)


def view_metric(value):
    return number(value, 6)


def sources_sha():
    return {f.relative_to(ROOT).as_posix(): sha(f) for d in ("src", "tests") for f in (ROOT/d).glob("*.py")}
