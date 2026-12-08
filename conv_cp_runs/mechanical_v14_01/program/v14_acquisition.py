"""Native-rate samples and physical templates for the v13 single-contact acquisition."""

from copy import deepcopy
from functools import lru_cache
from math import ceil
import sys

from scipy.signal import fftconvolve
from numpy.lib.stride_tricks import sliding_window_view

from v14_grid_common import ACC, ANCHOR, FULL_BAND, SCALE, check, np

_previous_path = sys.path.copy()
try:
    sys.path.insert(0, str(ACC))
    from experiment import ACQ
    from force_forward import Acquisition
    from signals import DURATION, PhysicalResponse
finally:
    sys.path[:] = _previous_path

RATES = (256, 512, 1024, 2048)
DECAYS = (.5, 2., 8., 32.)
MIN_RESPONSE_GAIN = 10**(-.5/20.)
MIN_FORCE_FRACTION = .1


class NativeAcquisition:
    def __init__(self, fs, n):
        check(fs in RATES and type(n) is int and n >= 8, f"Unsupported sampling grid: {fs}/{n}")
        configuration = deepcopy(ACQ)
        configuration.update(response_hz=fs, length=n)
        for key in ("pass_edge_hz", "stop_edge_hz", "kernel_center_cutoff_hz"):
            configuration["response_antialias"][key] *= fs / ANCHOR[0]
        self.fs, self.n = fs, n
        self.seconds = n/fs
        self.calibration = Acquisition(configuration)
        self.fir = self.calibration.fir
        self.high, self.stride = self.calibration.high, self.calibration.step
        self.lags = np.arange(-self.calibration.delay, self.calibration.delay+1)/self.high
        self.freq = self.calibration.freqs
        self.response_gain = abs(np.fft.rfft(self.fir, n*self.stride)[:len(self.freq)])
        self.pass_edge_hz = configuration["response_antialias"]["pass_edge_hz"]
        self.nominal_force = self.force_spectrum(0.)

    @lru_cache(maxsize=512)
    def force_spectrum(self, onset):
        """Integrate measured unit impulse, including the FIR's pre-trigger part."""
        impulse = self.calibration.actual_force(1., DURATION, onset)
        measured = np.convolve(impulse.areas, self.fir)
        time = (impulse.first-self.calibration.delay+np.arange(len(measured)))/self.high
        return np.exp(-2j*np.pi*self.freq[:, None]*time) @ measured

    def usable_bins(self, band=FULL_BAND, force=None):
        force = self.nominal_force if force is None else force
        maximum = min(band[1], self.pass_edge_hz)
        window = ((self.freq >= band[0]) & (self.freq <= maximum) & (self.freq < self.fs/2)
                  & (self.response_gain >= MIN_RESPONSE_GAIN))
        check(window.any(), f"No usable {band} range on {self.fs}/{self.n}")
        magnitude = abs(force)
        strongest = magnitude[window].max()
        check(strongest > 0., "Zero measured force spectrum")
        return window & (magnitude >= MIN_FORCE_FRACTION * strongest)

    def modal_waveforms(self, damped_hz, alpha, onset=0.):
        """Unit-residue accelerance after a filtered unit-area half-sine contact."""
        damped_hz, alpha = np.asarray(damped_hz), np.asarray(alpha)
        check(damped_hz.shape == alpha.shape and (damped_hz > 0.).all() and (alpha >= 0.).all(),
              "Invalid damped frequency or decay")
        if not len(damped_hz):
            return np.empty((0, self.n))
        a = self.calibration
        check(np.isfinite(onset) and 0. <= onset < self.seconds, "Impact must be within the record")
        natural = np.hypot(2*np.pi*damped_hz, alpha)
        f = natural / (2*np.pi)
        zeta = alpha / natural
        omega = 2*np.pi*f
        wd = omega*np.sqrt(1-zeta*zeta)
        poles = -omega*zeta + 1j*wd
        start = max(0, ceil(self.fs * (onset - a.half)))
        free = min(self.n, ceil(self.fs * (onset + DURATION + a.half)))
        ticks = np.arange(start*self.stride-a.delay, (free-1)*self.stride+a.delay+1)
        t = ticks/self.high - onset
        head = fftconvolve(PhysicalResponse.state(poles, t), self.fir[None, :], mode="valid", axes=-1)
        early_force = a.ideal_sampled_pulse(t, 1., DURATION, 0.)
        early_force = sliding_window_view(early_force, len(self.fir))[::self.stride] @ self.fir
        early = (poles[:, None]**2 * head[:, ::self.stride]).imag/wd[:, None] + early_force
        tail_transfer = np.exp(poles[:, None]*self.lags) @ self.fir
        tail = PhysicalResponse.state(poles, np.arange(free, self.n)/self.fs-onset)*tail_transfer[:, None]
        late = (poles[:, None]**2 * tail).imag/wd[:, None]
        signal = np.concatenate((np.zeros((len(wd), start)), early, late), axis=1)
        check(signal.shape == (len(wd), self.n) and np.isfinite(signal).all(), "Finite-record template failed")
        return signal

    def frf(self, normalized_y, impulse, band=FULL_BAND, onset=0.):
        check(np.isfinite(impulse) and impulse != 0., "Nonzero signed impulse is required")
        force = self.nominal_force if onset == 0. else self.force_spectrum(onset)
        mask = self.usable_bins(band, force)
        transfer = 1. / (self.fs*force[mask])
        h = np.fft.rfft(np.asarray(normalized_y, dtype=float), axis=-1)[..., mask] * (transfer * (SCALE/impulse))
        return mask, h


@lru_cache(maxsize=20)
def acquisition(fs, n):
    return NativeAcquisition(fs, n)


def pack(spectrum):
    return np.sqrt(2.)*np.concatenate((spectrum.real, spectrum.imag), axis=-1)


@lru_cache(maxsize=16)
def dictionary(fs, n):
    native = acquisition(fs, n)
    bins = np.flatnonzero(native.usable_bins())
    check(len(bins) >= 5 and np.all(np.diff(bins) == 1), "The standard contact dictionary needs contiguous lines")
    size = len(bins)
    bank = np.empty((len(DECAYS)*size, 2*size), dtype=np.float32)
    spectrum_slice = slice(int(bins[0]), int(bins[-1]+1))
    check(bins[0] > 0 and (n % 2 or bins[-1] < n//2), "Dictionary selected a real-only FFT line")
    for d, decay in enumerate(DECAYS):
        for indices in np.array_split(np.arange(size), min(54, size)):
            freq = native.freq[bins[indices]]
            wave = native.modal_waveforms(freq, np.full(len(freq), decay))
            z = np.fft.rfft(wave, norm="ortho")[:, spectrum_slice]
            norm = np.linalg.norm(pack(z), axis=-1, keepdims=True)
            check((norm > 0.).all() and np.isfinite(norm).all(), "A physical atom has zero or nonfinite norm")
            bank[d*size+indices] = pack(z/norm)
    return spectrum_slice, bank
