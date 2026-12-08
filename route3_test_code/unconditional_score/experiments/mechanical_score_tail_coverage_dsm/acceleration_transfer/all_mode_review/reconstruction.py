"""Waveform and force-driven physical reconstruction scoring for acceleration.

Only blind pole locations, the known fixed force acquisition and a method's
own waveform enter its residue/phasor fits. Truth defines scoring masks and
reference parameter errors after fitting. All inputs use the original
simulator's dimensional acceleration and signed effective impulse units.
"""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import lstsq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from signals import PhysicalResponse


FS, N, START = 512, 2048, 38
FREE_AGE = np.arange(N - START) / FS
FREQ = np.fft.rfftfreq(N, 1 / FS)


@lru_cache(maxsize=1)
def apparatus():
    result = PhysicalResponse()
    if result.first_free != START:
        raise ValueError("Free interval does not match the pole reader")
    return result


@lru_cache(maxsize=192)
def designs(frequencies, decays):
    fd, alpha = np.array(frequencies), np.array(decays)
    if len(fd) != len(alpha) or not np.all(np.isfinite(fd)) or not np.all(np.isfinite(alpha)):
        raise ValueError("Invalid pole arrays")
    if not len(fd):
        return np.empty((N, 0)), np.empty((N-START, 0))
    if np.any(fd <= 0) or np.any(alpha < 0):
        raise ValueError("Invalid stable mechanical pole")
    omega = np.hypot(2 * np.pi * fd, alpha)
    _, full = apparatus().unit_modes(omega / (2 * np.pi), alpha / omega)
    phase = 2 * np.pi * FREE_AGE[:, None] * fd
    envelope = np.exp(-FREE_AGE[:, None] * alpha)
    free = np.column_stack((envelope * np.cos(phase), envelope * np.sin(phase)))
    if not np.all(np.isfinite(full)):
        raise ArithmeticError("Nonfinite mechanical template")
    return np.ascontiguousarray(full.T), free


def coefficients(design, y):
    """Scale individual columns for the common GELSD rank criterion."""
    if design.shape[1] == 0:
        return np.empty(0), 0
    scales = np.linalg.norm(design, axis=0)
    if not np.all(scales > 0):
        raise ArithmeticError("Zero modal template")
    z, _, rank, _ = lstsq(design / scales, y, cond=1e-10, lapack_driver="gelsd")
    return z / scales, int(rank)


def relative(delta, reference):
    norm = np.linalg.norm(reference)
    return float(np.linalg.norm(delta) / norm) if norm else None


def mode_parameters(residues, coefficients):
    c, s = np.split(coefficients, 2)
    return [dict(residue=float(r), amp=float(np.hypot(x, y)), phase=float(np.arctan2(-y, x)))
            for r, x, y in zip(residues, c, s, strict=True)]


def prepare(record):
    """Prepare the clean references once per single-record observation."""
    clean = np.asarray(record["clean"], dtype=float)
    fd = tuple(map(float, record["fd"]))
    alpha = tuple(map(float, record["alpha"]))
    impulse = float(record["impulse"])
    if clean.shape != (N,) or not np.isfinite(clean).all() or not np.isfinite(impulse) or not impulse:
        raise ValueError("Invalid physical waveform or impulse")
    mask = apparatus().force_mask
    transfer = 1 / (FS * impulse * apparatus().force_spectrum[mask])
    bins = FREQ[mask]
    zones = [abs(bins-f) <= 3 for f in fd]
    near = np.any(zones, axis=0) if zones else np.zeros(len(bins), bool)
    full, free = designs(fd, alpha)
    truth_residues = record.get("residues")
    if truth_residues is None:
        truth_residues, rank = coefficients(full, clean)
        if rank != len(fd):
            raise ValueError("Clean truth modal basis not identifiable")
        truth_residues /= impulse
    else:
        truth_residues = np.asarray(truth_residues, dtype=float)
    truth_mismatch = relative(full @ (truth_residues * impulse) - clean, clean)
    if truth_mismatch is not None and truth_mismatch > 5e-5:
        raise ValueError(f"Physical truth does not close for {record['parent']}: {truth_mismatch}")
    truth_coef, truth_rank = coefficients(free, clean[START:])
    if truth_rank != 2 * len(fd):
        raise ValueError("Reference free-decay phasors not unique")
    return dict(clean=clean, clean_frf=np.fft.rfft(clean)[mask] * transfer, mask=mask,
                bins=bins, zones=zones, near=near, transfer=transfer, impulse=impulse,
                truth_modes=mode_parameters(truth_residues, truth_coef), truth_relative_closure=truth_mismatch)


def spectrum_metrics(prefix, estimate, prep, result):
    truth, peaks = prep["clean_frf"], prep["near"]
    delta = np.fft.rfft(estimate)[prep["mask"]] * prep["transfer"] - truth
    result[prefix+"_frf_rel"] = relative(delta, truth)
    result[prefix+"_frf_l2"] = float(np.linalg.norm(delta))
    for name, band in (("peak", peaks), ("off", ~peaks)):
        result[f"{prefix}_{name}_frf_rel"] = relative(delta[band], truth[band])
        # Common clean denominator: squared contributions add to total relative squared error.
        result[f"{prefix}_{name}_frf_energy_share"] = (
            float(np.vdot(delta[band], delta[band]).real / np.vdot(truth, truth).real)
            if np.vdot(truth, truth).real else None)
    return delta


def evaluate(prepared, wave, fd_hat, alpha_hat):
    """Return record metrics, recovered mode rows, and aligned true mode rows.

    phase is radians in the cosine convention at sample 38. residue includes
    the force-to-accelerometer output gain but excludes the known impulse.
    truth rows additionally contain local complex FRF errors for each true mode.
    """
    prep = prepared
    wave = np.asarray(wave, dtype=float)
    clean = prep["clean"]
    impulse = prep["impulse"]
    if wave.shape != clean.shape or not np.isfinite(wave).all():
        raise ValueError("Invalid evaluation waveform")
    full, free = designs(tuple(map(float, fd_hat)), tuple(map(float, alpha_hat)))
    beta, rank = coefficients(full, wave)
    prediction = full @ beta
    c, free_rank = coefficients(free, wave[START:])
    error = prediction-clean
    delta = wave-clean
    free_error = free @ c - clean[START:]
    row = dict(wave_mse=float(np.mean(delta**2)), wave_nrmse=relative(delta, clean),
               recon_mse=float(np.mean(error**2)), recon_nrmse=relative(error, clean),
               recon_free_mse=float(np.mean(error[START:]**2)),
               recon_free_nrmse=relative(error[START:], clean[START:]),
               recon_onset_mse=float(np.mean(error[:START]**2)),
               free_phasor_mse=float(np.mean(free_error**2)),
               free_phasor_nrmse=relative(free_error, clean[START:]),
               residue_rank=rank, phasor_rank=free_rank)
    dw = spectrum_metrics("wave", wave, prep, row)
    dr = spectrum_metrics("recon", prediction, prep, row)
    truth = [dict(mode, wave_local_frf_rel=relative(dw[zone], prep["clean_frf"][zone]),
                  recon_local_frf_rel=relative(dr[zone], prep["clean_frf"][zone]))
             for mode, zone in zip(prep["truth_modes"], prep["zones"], strict=True)]
    return row, mode_parameters(beta / impulse, c), truth
