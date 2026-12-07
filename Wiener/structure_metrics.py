"""Global errors plus class-specific structure metrics and the frozen modal readout."""

import numpy as np
from scipy import linalg, optimize
from numpy.lib.stride_tricks import sliding_window_view

from generate_benchmark import FS, N, TIME

FREQ = np.fft.rfftfreq(N, 1 / FS)
FRONT_SAMPLES = 38
MODAL_CONFIG = {
    "fit_start": 48, "fit_stop": 1584, "hankel_rows": 64, "max_rank": 8,
    "singular_ratio": 0.055, "band_hz": [10, 220], "decay_per_s": [0.15, 25.0],
    "min_amplitude_ratio": 0.10, "match_hz": 0.40,
}
STRUCTURE_METRICS = {
    "S1": {"tone_amplitude_error_pct": -1, "out_of_band_error_pct": -1},
    "S2": {"overshoot_rmse": -1, "edge_slope_error_pct": -1},
    "S3": {"impact_peak_error_pct": -1, "quiet_residual_pct": -1},
    "S4": {"front_snr_change_db": 1, "off_peak_frf_relative_l2": -1,
           "close_pair_strict": 1, "weak_mode_strict": 1},
}


def energy(x):
    return np.sum(x**2, axis=-1)


def snr(reference, estimate):
    tiny = np.finfo(float).tiny
    return 10 * (np.log10(np.maximum(energy(reference), tiny))
                 - np.log10(np.maximum(energy(estimate - reference), tiny)))


def global_metrics(s, x, estimate):
    snr_in, snr_out = snr(s, x), snr(s, estimate)
    return {"input_snr_db": snr_in, "output_snr_db": snr_out, "delta_snr_db": snr_out - snr_in,
            "nrmse": np.sqrt(energy(estimate - s) / energy(s))}


def frf(response, onset):
    """Complex response / known unit impulse at onset. Retain full-record artifacts."""
    return np.fft.rfft(response) * np.exp(2j * np.pi * FREQ * onset / FS)


def identify_modes(response):
    """Fixed Hankel subspace/shift-invariance readout, using only the response."""
    c = MODAL_CONFIG
    y = response[c["fit_start"]:c["fit_stop"]]
    rows = c["hankel_rows"]
    h = np.ascontiguousarray(sliding_window_view(y, rows).T)
    squared, u = linalg.eigh(h @ h.T, subset_by_index=(rows - c["max_rank"], rows - 1))
    strongest = squared[-1]
    if strongest <= 0:
        return []
    rank = int(np.sum(squared > strongest * c["singular_ratio"]**2))
    rank -= rank % 2
    if rank < 2:
        return []
    u = u[:, -rank:]
    poles = linalg.eigvals(linalg.lstsq(u[:-1], u[1:])[0])
    positive = poles[poles.imag > 0]
    freq = np.angle(positive) * FS / (2 * np.pi)
    decay = -FS * np.log(np.abs(positive))
    in_range = ((freq >= c["band_hz"][0]) & (freq <= c["band_hz"][1])
                & (decay >= c["decay_per_s"][0]) & (decay <= c["decay_per_s"][1]))
    freq, decay = freq[in_range], decay[in_range]
    if not freq.size:
        return []
    t = np.arange(len(y))[:, None] / FS
    basis = np.exp(t * (-decay + 2j * np.pi * freq))
    fit = linalg.lstsq(np.column_stack((basis.real, basis.imag)), y)[0]
    amplitude = np.hypot(*np.split(fit, 2))
    retained = amplitude >= amplitude.max() * c["min_amplitude_ratio"]
    return sorted(freq[retained].tolist())


def modal_metrics(truth, found, pair, weak):
    tolerance = MODAL_CONFIG["match_hz"]
    distances = abs(np.asarray(truth)[:, None] - np.asarray(found)[None, :])
    # A dummy assignment costs more than any valid match; invalid edges cost more still.
    dummy_cost = len(truth) + 1.0
    costs = np.where(distances <= tolerance, distances / tolerance, 2 * dummy_cost)
    row, col = optimize.linear_sum_assignment(
        np.column_stack((costs, np.full((len(truth), len(truth)), dummy_cost))))
    hits = {i for i, j in zip(row, col) if j < len(found) and distances[i, j] <= tolerance}
    pair_hit = set(pair) <= hits
    weak_hit = weak in hits
    extras = len(found) - len(hits)
    complete = len(hits) == len(truth) and extras == 0
    return {"close_pair_hit": int(pair_hit), "weak_mode_hit": int(weak_hit),
            "all_modes_exact": int(complete), "close_pair_strict": int(pair_hit and complete),
            "weak_mode_strict": int(weak_hit and complete), "modal_false_positives": extras,
            "modal_misses": len(truth) - len(hits), "modal_estimates": len(found)}


def evaluate_structure(category, s, x, estimate, metadata):
    residual = estimate - s
    if category == "S1":
        frequencies = np.asarray(metadata["frequencies_hz"])
        phase = 2 * np.pi * TIME[:, None] * frequencies
        design = np.column_stack((np.cos(phase), np.sin(phase)))
        coefficients = linalg.lstsq(design, np.column_stack((s, estimate)))[0]
        amplitudes = np.hypot(*np.split(coefficients, 2, axis=0))
        outside = np.min(abs(FREQ[:, None] - frequencies), axis=1) > 2
        power = abs(np.fft.rfft(residual, norm="ortho"))**2
        power[1:-1] *= 2
        return {"tone_amplitude_error_pct": 100 * np.mean(abs(amplitudes[:, 1] / amplitudes[:, 0] - 1)),
                "out_of_band_error_pct": 100 * sum(power[outside]) / energy(s)}
    if category == "S2":
        jumps = np.asarray(metadata["jump_samples"])
        windows = jumps[:, None] + np.arange(-8, 9)
        local_true = s[windows]
        local_fit = estimate[windows]
        overshoot = local_fit - np.clip(local_fit, local_true.min(axis=1)[:, None], local_true.max(axis=1)[:, None])
        ratios = (estimate[jumps] - estimate[jumps - 1]) / (s[jumps] - s[jumps - 1])
        return {"overshoot_rmse": np.sqrt(np.mean(overshoot**2)), "edge_slope_pct": 100 * np.mean(ratios),
                "edge_slope_error_pct": 100 * np.mean(abs(ratios - 1))}
    if category == "S3":
        quiet = np.ones(N, dtype=bool)
        ratios = []
        for start, tau in zip(metadata["impact_samples"], metadata["tau_s"]):
            peak = slice(start, start + 10)
            ratios.append(np.max(abs(estimate[peak])) / np.max(abs(s[peak])))
            quiet[start:min(N, start + int(np.ceil(6 * tau * FS)))] = False
        return {"impact_peak_pct": 100 * np.mean(ratios),
                "impact_peak_error_pct": 100 * np.mean(abs(np.asarray(ratios) - 1)),
                "quiet_residual_pct": 100 * energy(residual[quiet]) / energy(x[quiet] - s[quiet])}
    truth = metadata["frequencies_hz"]
    onset = metadata["onset_sample"]
    outside = ((FREQ >= 10) & (FREQ <= 220)
               & (np.min(abs(FREQ[:, None] - truth), axis=1) > 2))
    true_frf, estimated_frf = frf(s, onset), frf(estimate, onset)
    front = slice(FRONT_SAMPLES)
    front_snr = snr(s[front], estimate[front])
    return {"front_snr_db": front_snr, "front_snr_change_db": front_snr - snr(s[front], x[front]),
            "off_peak_frf_relative_l2": np.linalg.norm((estimated_frf - true_frf)[outside])
            / np.linalg.norm(true_frf[outside]),
            **modal_metrics(truth, identify_modes(estimate), metadata["close_pair_indices"], metadata["weak_index"])}
