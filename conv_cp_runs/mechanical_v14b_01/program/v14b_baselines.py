"""Observation-only classical and fixed-grid baselines for confirmation."""

from functools import lru_cache
from math import gcd

from v14b_common import ANCHOR, check, np
from v14_model import predict
from conv_cp_1d.baselines import haar_analysis, haar_sure_threshold, haar_synthesis
from scipy.linalg import solve_banded
from scipy.ndimage import uniform_filter1d
from scipy.signal import firwin, resample_poly

CLASSICAL = ("Wiener", "Wavelet", "TV", "NLM")
CONTROLS = {
    "Wiener": (1., 2., 4.),
    "Wavelet": (.7, 1., 1.3),
    "TV": (.5, 1., 2.),
    "NLM": (.6, .9, 1.2),
}


def wiener(y, sigma, fs, width):
    spectrum = np.fft.rfft(y, axis=-1, norm="ortho")
    # Estimate local spectral power with a constant width in hertz.
    bins = 2*round(width*y.shape[1]/(2*fs))+1
    power = uniform_filter1d(abs(spectrum)**2, size=bins, axis=-1, mode="nearest")
    signal = np.maximum(power-sigma[:, None]**2, 0.)
    gain = np.divide(signal, power, out=np.zeros_like(power), where=power > 0.)
    return np.fft.irfft(gain*spectrum, n=y.shape[1], norm="ortho")


def wavelet(y, sigma, fs, weight):
    result = []
    levels = max(1, round(np.log2(.0625*fs)))
    for trace, sd in zip(y, sigma, strict=True):
        low, bands = haar_analysis(trace)
        tail = list(bands)
        for i, (detail, odd) in enumerate(bands[:levels]):
            cut = weight*haar_sure_threshold(detail, sd)
            tail[i] = np.sign(detail)*np.maximum(abs(detail)-cut, 0.), odd
        result.append(haar_synthesis(low, tail))
    return np.stack(result)


def total_variation(y, sigma, fs, strength):
    # Fixed-iteration ADMM for squared error plus a first-difference L1 penalty.
    n = y.shape[1]
    bands = np.ones((3, n))
    bands[0, 1:] = bands[2, :-1] = -1.
    bands[1] = 3.
    bands[1, (0, -1)] = 2.
    z = np.diff(y, axis=1)
    u = np.zeros_like(z)
    threshold = (strength*512/fs)*sigma[:, None]
    for _ in range(40):
        r = z-u
        rhs = y.copy()
        rhs[:, :-1] -= r
        rhs[:, 1:] += r
        x = solve_banded((1, 1), bands, rhs.T, check_finite=False).T
        dx = np.diff(x, axis=1)
        v = dx+u
        z = np.sign(v)*np.maximum(abs(v)-threshold, 0.)
        u += dx-z
    return x


def nonlocal_means(y, sigma, fs, degree):
    search = max(1, round(.04*fs))
    patch = 2*max(1, round(.006*fs))+1
    padded = np.pad(y, ((0, 0), (search, search)), mode="reflect")
    numer, denom = y.copy(), np.ones_like(y)
    bias = 2*sigma[:, None]**2
    for offset in range(-search, search+1):
        if offset == 0:
            continue
        moved = padded[:, search+offset:search+offset+y.shape[1]]
        distance = uniform_filter1d((y-moved)**2, size=patch, axis=1, mode="reflect")
        weight = np.exp(-np.maximum(distance-bias, 0.)/(degree*sigma[:, None])**2)
        numer += moved*weight
        denom += weight
    return numer/denom


METHODS = dict(Wiener=wiener, Wavelet=wavelet, TV=total_variation, NLM=nonlocal_means)


def classical(method, raw, sigma, fs, weight):
    output = METHODS[method](raw.astype(np.float64), sigma.astype(np.float64), fs, weight)
    check(output.shape == raw.shape and np.isfinite(output).all(), f"Invalid classical output for {method}")
    return output.astype(np.float32)


@lru_cache(maxsize=4)
def resampling(fs):
    step = gcd(fs, ANCHOR[0])
    up, down = ANCHOR[0]//step, fs//step
    order = max(up, down)
    if order == 1:
        return up, down, 1.
    taps = up*firwin(20*order+1, 1./order, window=("kaiser", 5.))
    gain = np.sqrt(np.sum(taps*taps)/up)
    return up, down, float(gain)


def fixed_grid(raw, sigma, fs, model=None):
    up, down, gain = resampling(fs)
    source = resample_poly(raw, up, down, axis=1)
    sigma = (gain*sigma).astype(np.float32)
    n = source.shape[1]
    length = ANCHOR[1]
    if n <= length:
        padded = np.pad(source, ((0, 0), (0, length-n)), mode="reflect")
        altered = padded if model is None else predict(model, padded, sigma, ANCHOR[0])
        result = altered[:, :n]
    else:
        starts = sorted(set(range(0, n-length+1, length//2)) | {n-length})
        envelope = np.hanning(length+2)[1:-1]
        total, weights = np.zeros_like(source, dtype=float), np.zeros(n)
        for beg in starts:
            cut = slice(beg, beg+length)
            wave = source[:, cut]
            adjusted = wave if model is None else predict(model, wave, sigma, ANCHOR[0])
            total[:, cut] += adjusted*envelope
            weights[cut] += envelope
        result = (total/weights).astype(np.float32)
    return resample_poly(result, down, up, axis=1)[:, :raw.shape[1]]
