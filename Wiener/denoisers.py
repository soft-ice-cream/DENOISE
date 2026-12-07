"""Traditional denoisers and their deterministic parameter grids."""

from itertools import product

import numpy as np
import pywt
from numba import njit
from scipy import signal

from generate_benchmark import FS, N

GRID = {
    "wiener_welch": [dict(nperseg=n, floor=c) for n, c in product((128, 256, 512, 1024), (0., .05, .1))],
    "wavelet": [dict(wavelet=w, level=k, mode=m, rule=r, alpha=a)
                for w, k, m, r, a in product(("db4", "sym8", "coif3"), (4, 5, 6, 7),
                                              ("soft", "hard"), ("visu", "sure", "bayes"),
                                              (.5, .75, 1., 1.25, 1.5))],
    "tv": [dict(c=c) for c in (.1, .25, .5, .75, 1., 1.5, 2., 3.)],
    "nlm": [dict(width=w, radius=r, beta=b) for w, r, b in product(
        (8, 16, 32), (64, 128), (.4, .6, .8, 1., 1.2, 1.5))],
}
METHODS = ("noisy", *GRID, "wiener_oracle")


def wiener_candidates(x, sigma, params, clean=None):
    x_fft = np.fft.rfft(x)
    if clean is not None:
        # A two-sided power per DFT bin in sample-variance units, E|FFT(n)|²/N = sigma².
        power = abs(np.fft.rfft(clean)) ** 2 / N
        yield np.fft.irfft(x_fft * power / (power + sigma**2), n=N)
        return
    bins = np.fft.rfftfreq(N, d=1 / FS)
    power_by_length = {}
    for p in params:
        length = p["nperseg"]
        if length not in power_by_length:
            f, psd = signal.welch(x, fs=FS, nperseg=length, detrend=False, return_onesided=True)
            psd[:, 1:-1] *= .5
            power_by_length[length] = np.stack([np.interp(bins, f, row) for row in psd]) * FS
        power = np.maximum(power_by_length[length] - sigma**2, p["floor"] * sigma**2)
        yield np.fft.irfft(x_fft * power / (power + sigma**2), n=N)


def threshold_by_band(detail, sigma, rule):
    length = detail.shape[-1]
    universal = sigma * np.sqrt(2 * np.log(length))
    if rule == "visu":
        return universal
    if rule == "bayes":
        variance = np.maximum(np.mean(detail**2, axis=-1, keepdims=True) - sigma**2, 0)
        return np.divide(sigma**2, np.sqrt(variance), out=np.full_like(variance, np.inf), where=variance > 0)
    square = np.sort((detail / sigma)**2, axis=-1)
    rank = np.arange(1, length + 1)
    risk = length - 2 * rank + np.cumsum(square, axis=-1) + (length - rank) * square
    threshold = sigma * np.sqrt(np.take_along_axis(square, np.argmin(risk, axis=-1)[:, None], axis=-1))
    return np.minimum(threshold, universal)


def wavelet_candidates(x, sigma, params):
    previous = None
    for p in params:
        key = p["wavelet"], p["level"]
        if key != previous:
            # Periodization permits a full level 7 on 2048 samples. pywt's symmetric-mode
            # maximum-level heuristic warns for long filters even with periodic extension.
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=r"Level value of .* is too high.*", category=UserWarning)
                approximation, *details = pywt.wavedec(x, key[0], mode="periodization", level=key[1])
            thresholds = {}
            previous = key
        rule = p["rule"]
        if rule not in thresholds:
            thresholds[rule] = [threshold_by_band(d, sigma, rule) for d in details]
        filtered = []
        for d, base in zip(details, thresholds[rule]):
            t = p["alpha"] * base
            if p["mode"] == "hard":
                filtered.append(np.where(abs(d) >= t, d, 0))
            else:
                filtered.append(np.sign(d) * np.maximum(abs(d) - t, 0))
        yield pywt.waverec([approximation, *filtered], key[0], mode="periodization")[:, :N]


@njit
def tv1d(x, weight):
    """Condat's direct TV algorithm (IEEE SPL 20(11), 1054–1057, 2013)."""
    result = np.empty_like(x)
    n = len(x)
    start = end = last_low = last_high = 0
    low, high = x[0] - weight, x[0] + weight
    lower_sum, upper_sum = weight, -weight
    while True:
        if end == n - 1:
            if lower_sum < 0:
                result[start:last_low + 1] = low
                start = last_low + 1
                low, high = x[start], x[start] + 2 * weight
            elif upper_sum > 0:
                result[start:last_high + 1] = high
                start = last_high + 1
                low, high = x[start] - 2 * weight, x[start]
            else:
                result[start:] = low + lower_sum / (end - start + 1)
                return result
        elif lower_sum + x[end + 1] - low < -weight:
            result[start:last_low + 1] = low
            start = last_low + 1
            low, high = x[start], x[start] + 2 * weight
        elif upper_sum + x[end + 1] - high > weight:
            result[start:last_high + 1] = high
            start = last_high + 1
            low, high = x[start] - 2 * weight, x[start]
        else:
            end += 1
            lower_sum += x[end] - low
            upper_sum += x[end] - high
            length = end - start + 1
            if lower_sum >= weight:
                low += (lower_sum - weight) / length
                lower_sum, last_low = weight, end
            if upper_sum <= -weight:
                high += (upper_sum + weight) / length
                upper_sum, last_high = -weight, end
            continue
        end = last_low = last_high = start
        lower_sum, upper_sum = weight, -weight


@njit
def nlm_rows(x, padded, width, radii, betas, sigma):
    """Mean squared patch distances via sliding sums, with symmetric pair weights."""
    result = np.empty((len(radii), len(betas), x.size))
    inv_bandwidth = 1. / (sigma * betas)**2
    numer = np.empty((len(betas), x.size))
    denom = np.ones_like(numer)
    for b in range(len(betas)):
        numer[b] = x
    radius_idx = 0
    for shift in range(1, radii[-1] + 1):
        distance = 0.
        for k in range(width):
            distance += (padded[k] - padded[k + shift])**2
        for i in range(x.size - shift):
            j = i + shift
            # Subtract the known expected white-noise patch distance.
            corrected = max(distance / width - 2 * sigma**2, 0.)
            for b in range(len(betas)):
                weight = np.exp(-corrected * inv_bandwidth[b])
                numer[b, i] += weight * x[j]
                numer[b, j] += weight * x[i]
                denom[b, i] += weight
                denom[b, j] += weight
            if j + 1 < x.size:
                distance += (padded[i + width] - padded[j + width])**2
                distance -= (padded[i] - padded[j])**2
        if shift == radii[radius_idx]:
            result[radius_idx] = numer / denom
            radius_idx += 1
    return result


def nlm_candidates(x, sigma, params):
    for width in sorted({p["width"] for p in params}):
        selected = [p for p in params if p["width"] == width]
        radii = np.asarray(sorted({p["radius"] for p in selected}))
        betas = np.asarray(sorted({p["beta"] for p in selected}))
        pooled = np.empty((len(radii), len(betas), *x.shape))
        for i, row in enumerate(x):
            padded = np.pad(row, (width // 2, width - 1 - width // 2), mode="reflect")
            pooled[:, :, i] = nlm_rows(row, padded, width, radii, betas, sigma)
        for p in selected:
            yield pooled[np.searchsorted(radii, p["radius"]), np.searchsorted(betas, p["beta"])]


def candidates(method, x, sigma, params):
    if method == "wiener_welch":
        yield from wiener_candidates(x, sigma, params)
    elif method == "wavelet":
        yield from wavelet_candidates(x, sigma, params)
    elif method == "tv":
        for p in params:
            yield np.stack([tv1d(row, p["c"] * sigma) for row in x])
    elif method == "nlm":
        yield from nlm_candidates(x, sigma, params)
    else:
        raise ValueError(f"Unexpected method {method}")
