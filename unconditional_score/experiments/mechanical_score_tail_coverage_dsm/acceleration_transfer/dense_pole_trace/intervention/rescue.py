"""One extra damped pole proposed from C's short tracks and the measured normalized acceleration.

The white time-domain sensor noise is isotropic in the real embedding of the interior
positive FFT bins. Applying the complex measured-force spectrum to the accelerance
before whitening yields exactly this representation (up to common record scalars).
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import svd

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "dense_pole_preservation"
sys.path.insert(0, str(SOURCE))
import readers

REFERENCE = readers.reference
APP = REFERENCE.acquisition.apparatus()
FS = int(REFERENCE.archived.FS)
N = int(REFERENCE.archived.N)
GRID = REFERENCE.archived.FREQ[APP.force_mask]
DECAYS = np.array([.5, 1., 2., 4., 8., 16., 32., 64.])
FD_STEP = 0.001
LOG_ALPHA_STEP = 0.001
SVD_RELATIVE = 1e-10
MIN_PROJECTED_NORM_FRACTION = 1e-6


def embed(wave):
    fft = np.fft.rfft(np.asarray(wave, dtype=float), axis=-1, norm="ortho")[..., APP.force_mask]
    return np.sqrt(2.) * np.concatenate((fft.real, fft.imag), axis=-1)


def unit_wave(frequency, alpha):
    omega = np.hypot(2 * np.pi * frequency, alpha)
    return APP.unit_modes(omega / (2*np.pi), alpha / omega)[1]


def nuisance_basis(frequencies, alphas):
    """Span columns for signed amplitude and both location/width shifts of existing poles."""
    if not len(frequencies):
        return np.empty((2 * len(GRID), 0))
    f, a = np.asarray(frequencies), np.asarray(alphas)
    if np.any(f <= FD_STEP) or np.any(a <= 0) or not np.all(np.isfinite(np.r_[f,a])):
        raise ValueError("Invalid retained pole")
    responses = unit_wave(np.tile(f, 5) + np.repeat([0., FD_STEP, -FD_STEP, 0., 0.], len(f)),
                          np.tile(a, 5) * np.repeat(np.exp([0., 0., 0., LOG_ALPHA_STEP, -LOG_ALPHA_STEP]), len(a)))
    amp, f1, f0, a1, a0 = np.split(responses, 5)
    J = embed(np.vstack((amp, (f1-f0)/(2*FD_STEP), (a1-a0)/(2*LOG_ALPHA_STEP)))).T
    J /= np.linalg.norm(J, axis=0)
    U, singular, _ = svd(J, full_matrices=False, check_finite=False)
    return U[:, singular > SVD_RELATIVE * singular[0]]


@lru_cache(maxsize=1)
def dictionary():
    freq = np.repeat(GRID, len(DECAYS))
    decay = np.tile(DECAYS, len(GRID))
    matrix = np.empty((len(freq), 2*len(GRID)))
    norms = np.empty(len(freq))
    for start in range(0, len(freq), 48):
        block = slice(start, start+48)
        raw = embed(unit_wave(freq[block], decay[block]))
        norms[block] = np.linalg.norm(raw, axis=1)
        matrix[block] = raw / norms[block,None]
    return matrix, norms


def centers(roots, retained):
    """All midpoint proposals from adjacent evaluated orders passing the 1 Hz location gate."""
    accepted = {}
    for r in roots:
        if r["reason"] != "accepted":
            continue
        order = int(r["order"])
        f = (float(r["fd_hz"]) if "fd_hz" in r else
             float(r["frequency_Hz"]) * np.sqrt(1-float(r["damping"])**2))
        accepted.setdefault(order, []).append(f)
    windows = []
    for order in sorted(accepted):
        for f1 in accepted[order]:
            for f2 in accepted.get(order+2, []):
                if abs(f1-f2) > 1.:
                    continue
                center = (f1+f2)/2
                if not np.any(np.abs(retained-center) <= 1.):
                    windows.append((center, order))
    return windows


def propose(freq_hz, h_control, raw_normalized_2048, sigma, retained_fd, retained_alpha, *, roots=None):
    """Return a single maximal |z| hypothesis, or None. Do not apply a threshold here.

    roots can be the archived fit_curve root records, or the per-order trace CSV rows
    for this exact parent and C arm. With cached roots h_control is only validated.
    The signed coefficient multiplies a unit-impulse physical response to reconstruct
    a normalized waveform. It therefore already includes the signed impulse and scale.
    """
    h_control = REFERENCE.validate_grid(freq_hz, h_control)
    y = np.asarray(raw_normalized_2048, dtype=float)
    retained = np.asarray(retained_fd, dtype=float)
    alphas = np.asarray(retained_alpha, dtype=float)
    if y.shape != (N,) or not np.isfinite(y).all() or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Expected one finite normalized observation and positive normalized noise SD")
    if retained.shape != alphas.shape or retained.ndim != 1:
        raise ValueError("Mismatching retained modes")
    if roots is None:
        if not np.any(h_control):
            return None
        ext = readers.extended_reader().archived
        full = np.zeros_like(ext.FREQ, dtype=complex)
        full[ext.MASK] = h_control
        roots, _ = ext.fit_curve(full, "")
    windows = centers(roots, retained)
    if not windows:
        return None
    locations = np.array([w[0] for w in windows])
    bins = (np.min(abs(GRID[:,None] - locations), axis=1) <= 1.)
    if len(retained):
        bins &= np.min(abs(GRID[:,None] - retained), axis=1) > 1.
    cols = np.flatnonzero(np.repeat(bins, len(DECAYS)))
    if not len(cols):
        return None
    U = nuisance_basis(retained, alphas)
    measurement = embed(y)
    residual = measurement - U @ (U.T @ measurement)
    bank, lengths = dictionary()
    candidates = bank[cols]
    # Explicit orthogonalization avoids cancellation of nearly unit squared norms.
    candidates -= (candidates @ U) @ U.T
    projected = np.linalg.norm(candidates, axis=1)
    accepted = projected > MIN_PROJECTED_NORM_FRACTION
    if not np.any(accepted):
        return None
    z = np.full(len(cols), np.nan)
    z[accepted] = (candidates[accepted] @ residual) / (float(sigma) * projected[accepted])
    best = int(np.nanargmax(np.abs(z)))
    col = cols[best]
    fi, ai = divmod(col, len(DECAYS))
    fd = GRID[fi]
    seed, order = min(windows, key=lambda w: (abs(fd-w[0]), w[1], w[0]))
    return dict(fd=float(fd), alpha=float(DECAYS[ai]), score=float(abs(z[best])), signed_z=float(z[best]),
                signed_coefficient=float(z[best]*sigma / (projected[best]*lengths[col])),
                projected_fraction=float(projected[best]), n_centres=len(windows),
                n_templates=int(np.count_nonzero(accepted)), nuisance_rank=int(U.shape[1]),
                source_center=float(seed), source_order=int(order), next_order=int(order+2))
