"""Blind stable-pole extraction and signed residue regression on complex accelerance.

Input is the native 10–220 Hz grid and a single measured complex FRF.
No data-dependent order limits, true modal frequencies or time-domain poles
are supplied.  The finite-record basis FFTs represent the known acquisition.
"""
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import lstsq


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[3] / "diagnostics" / "pure_v2_modal_identification" / "modal.py"
spec = importlib.util.spec_from_file_location("archived_mechanical_frf_modal", ARCHIVE)
archived = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archived)
sys.path.insert(0, str(HERE.parent / "all_mode_review"))
import reconstruction as acquisition


def validate_grid(freq, h):
    freq = np.asarray(freq, dtype=np.float64)
    h = np.asarray(h, dtype=np.complex128)
    expected = archived.FREQ[archived.MASK]
    if not np.array_equal(freq, expected) or h.shape != expected.shape:
        raise ValueError("Expected 841 measured FRF bins at 10 to 220 Hz inclusive, spacing 0.25 Hz")
    if not np.all(np.isfinite(h)):
        raise ValueError("Nonfinite complex FRF input")
    return h


@lru_cache(maxsize=1)
def unit_force_scale():
    apparatus = acquisition.apparatus()
    if not np.array_equal(apparatus.force_mask, archived.MASK):
        raise ValueError("The acquisition force mask differs from the frozen FRF analysis band")
    return 1. / (archived.FS * apparatus.force_spectrum[archived.MASK])


def residue_fit(h, fd, alpha):
    if len(fd) == 0:
        return np.empty(0), np.zeros_like(h), 0
    # Unit effective impulse, signed physical residue. These are forward model
    # templates of the recorded acceleration including the contact and FIR.
    full, _ = acquisition.designs(tuple(fd), tuple(alpha))
    basis = np.fft.rfft(full, axis=0)[archived.MASK] * unit_force_scale()[:, None]
    matrix = np.concatenate((basis.real, basis.imag))
    observation = np.concatenate((h.real, h.imag))
    scales = np.linalg.norm(matrix, axis=0)
    if np.any(scales == 0) or not np.all(np.isfinite(scales)):
        raise ArithmeticError("Degenerate unit residue response")
    weighted_coef, _, rank, _ = lstsq(matrix / scales, observation, cond=1e-10, lapack_driver="gelsd")
    residues = weighted_coef / scales
    return residues, basis @ residues, int(rank)


def fit_frf(freq, h):
    """Fit one native-band complex acceleration/force ratio (per unit applied force).

    Returns arrays in fd_hz order. The median frequency and damping in each
    frozen chain define fn_hz and zeta; alpha and fd_hz follow from them.
    The finite-record physical fit supplies a separate signed real residue.
    """
    h = validate_grid(freq, h)
    if np.any(h):
        complete = np.zeros(archived.FREQ.shape, dtype=np.complex128)
        complete[archived.MASK] = h
        # The archival fit reads only MASK. Ignored bins never enter an objective.
        candidates, fits = archived.fit_curve(complete, "")
        chains = archived.stable_chains(candidates, "")
        chains.sort(key=lambda v: v["frequency_Hz"] * np.sqrt(1 - v["damping"]**2))
    else:
        chains, fits = [], []
    fn = np.array([c["frequency_Hz"] for c in chains])
    zeta = np.array([c["damping"] for c in chains])
    fd = fn * np.sqrt(1 - zeta**2)
    alpha = 2 * np.pi * fn * zeta
    residue, reconstructed, rank = residue_fit(h, fd, alpha)
    return dict(fd_hz=fd, alpha=alpha, fn_hz=fn, zeta=zeta, residue=residue,
                h_reconstructed=reconstructed, residue_rank=rank, chains=chains, fits=fits)
