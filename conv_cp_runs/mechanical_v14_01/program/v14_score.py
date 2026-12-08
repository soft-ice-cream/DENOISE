"""Route 3 stable-pole fitting on the measured FFT lines of each acquisition."""

from functools import lru_cache

from scipy.linalg import lstsq
from scipy.optimize import linear_sum_assignment

from v14_grid_common import FULL_BAND, check, np
from v14_acquisition import acquisition
from v2_score import solver


@lru_cache(maxsize=1)
def rules():
    return solver()[0].__globals__["archived"]


def pole_fits(freq, frf, clock, band):
    """Use the frozen real coefficient LS orders with a configurable pole clock."""
    archived = rules()
    rms = float(np.sqrt(np.mean(abs(frf)**2)))
    check(rms > 0. and np.isfinite(rms), "FRF is degenerate")
    normalized = frf/rms
    w = np.exp(-2j*np.pi*freq/clock)
    peak = float(np.max(abs(frf)))
    poles, diagnostics = [], []
    observations = np.concatenate((-normalized.real, -normalized.imag))
    for p in archived.ORDERS:
        powers = np.stack([w**k for k in range(p+1)], axis=1)
        complex_design = np.concatenate((normalized[:, None]*powers[:, 1:], -powers), axis=1)
        design = np.concatenate((complex_design.real, complex_design.imag), axis=0)
        scale = np.linalg.norm(design, axis=0)
        check((scale > 0).all(), "Zero design column")
        balanced = design/scale
        rcond = max(balanced.shape)*archived.EPS
        solution, _, rank, singular = lstsq(balanced, observations, cond=rcond, lapack_driver="gelsd")
        x = solution/scale
        a, b = np.r_[1., x[:p]], x[p:]*rms
        derivative = np.polyder(a)
        condition = float(singular[0]/singular[-1]) if singular[-1] > 0 else None
        diagnostics.append(dict(order=p, rank=int(rank), columns=2*p+1, condition=condition))
        for k, root in enumerate(np.roots(a)):
            if not np.isfinite(root) or root.imag <= 0 or not 0 < abs(root) < 1:
                continue
            s = clock*np.log(root)
            fn = float(abs(s)/(2*np.pi))
            damping = float(-s.real/abs(s))
            if not (band[0] <= fn <= band[1] and 0 < damping < 1):
                continue
            denom = np.polyval(derivative, root)
            if abs(denom) <= 1e-14:
                continue
            residue = np.polyval(b, root)/denom
            if abs(residue/root) < 1e-8*peak:
                continue
            poles.append(dict(curve="", pole_index=k, order=p, reason="accepted",
                              frequency_Hz=fn, damping=damping, residue_real=float(residue.real),
                              residue_imag=float(residue.imag)))
    chains = archived.stable_chains(poles, "")
    chains.sort(key=lambda c: c["frequency_Hz"]*np.sqrt(1-c["damping"]**2))
    return chains, diagnostics


def fit(mask, h, native, *, band=FULL_BAND, onset=0., clock=None):
    """Estimate poles and fit signed residues without the modal truth."""
    effective_band = band[0], min(band[1], native.pass_edge_hz)
    clock = native.fs if clock is None else clock
    check(h.shape == (int(mask.sum()),) and np.isfinite(h).all() and mask.sum() >= 25
          and native.freq[mask][-1] < clock/2, "Invalid native-band FRF or pole clock")
    chains, diagnostics = pole_fits(native.freq[mask], h, clock, effective_band) if np.any(h) else ([], [])
    fn = np.asarray([c["frequency_Hz"] for c in chains])
    zeta = np.asarray([c["damping"] for c in chains])
    fd = fn*np.sqrt(1-zeta*zeta)
    alpha = 2*np.pi*fn*zeta
    if len(fd):
        unit = native.modal_waveforms(fd, alpha, onset)
        force = native.nominal_force if onset == 0. else native.force_spectrum(onset)
        basis = np.fft.rfft(unit, axis=-1)[:, mask].T * (1. / (native.fs*force[mask]))[:, None]
        design = np.concatenate((basis.real, basis.imag))
        values = np.concatenate((h.real, h.imag))
        scales = np.linalg.norm(design, axis=0)
        check((scales > 0.).all(), "Degenerate physical residue fit")
        y, _, rank, _ = lstsq(design/scales, values, cond=1e-10, lapack_driver="gelsd")
        residues = y/scales
        reconstruction = basis@residues
    else:
        residues, reconstruction, rank = np.empty(0), np.zeros_like(h), 0
    return dict(fd=fd, alpha=alpha, fn=fn, zeta=zeta, residues=residues, reconstruction=reconstruction,
                rank=int(rank), diagnostics=diagnostics, chains=chains)


def scores(estimated, true_fd, true_alpha):
    est = estimated["fd"]
    cost = abs(np.asarray(true_fd)[:, None]-est)
    i, j = linear_sum_assignment(np.where(cost <= 1., cost, 1e6))
    matched = [(t, e) for t, e in zip(i, j, strict=True) if cost[t, e] <= 1.]
    n_truth, n_est, hit = len(true_fd), len(est), len(matched)
    return dict(n_truth=n_truth, n_est=n_est, hit=hit, miss=n_truth-hit, extra=n_est-hit,
                any_extra=int(n_est > hit), complete=int(n_est == n_truth == hit), zero_poles=int(n_est == 0),
                max_fd_error_Hz=max((float(cost[t, e]) for t, e in matched), default=None),
                max_alpha_error_per_s=max((abs(float(true_alpha[t]-estimated["alpha"][e]))
                                           for t, e in matched), default=None))


def modal_job(job):
    fs, n, band, clock, onset, mask, h, row = job
    estimate = fit(mask, h, acquisition(fs, n), band=band, onset=onset, clock=clock)
    score = scores(estimate, row["fd"], row["alpha"])
    return dict(id=row["id"], **score)
