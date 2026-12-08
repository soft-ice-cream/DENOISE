"""Build the v14 physical dictionary from a filtered half-sine impact."""

from functools import lru_cache
from math import ceil, floor
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import fftconvolve, firwin, kaiserord

ANCHOR = (512, 2048)
RATES = (256, 512, 1024, 2048)
DECAYS = (.5, 2., 8., 32.)
CONTACT_SECONDS = .004
GENERATOR_RATE = 32768
DATA_SCALE = 69332.40595134764
ASSETS = Path(__file__).resolve().parent / "weights"


def modal_state(poles, times):
    phases = np.clip(times, 0., CONTACT_SECONDS)
    rate = np.pi / CONTACT_SECONDS
    plus, minus = 1j*rate-poles, -1j*rate-poles
    plus_area = np.expm1(plus[:, None]*phases) / plus[:, None]
    minus_area = np.expm1(minus[:, None]*phases) / minus[:, None]
    return (rate/(4j))*np.exp(poles[:, None]*times)*(plus_area-minus_area)


class NativeAcquisition:
    def __init__(self, fs, n):
        high = GENERATOR_RATE
        ratio = fs / ANCHOR[0]
        size, beta = kaiserord(80, (256-220)*ratio/(high/2))
        self.fir = firwin(size | 1, 238*ratio, window=("kaiser", beta), fs=high)
        self.delay = len(self.fir)//2
        self.fs, self.n, self.stride = fs, n, high//fs
        self.freq = np.fft.rfftfreq(n, 1/fs)
        self.lags = np.arange(-self.delay, self.delay+1)/high
        self.free = min(n, ceil(fs*(CONTACT_SECONDS+self.delay/high)))
        ticks = np.arange(-self.delay, (self.free-1)*self.stride+self.delay+1)
        self.early = ticks/high
        phase = self.early / CONTACT_SECONDS
        sampled = ((np.pi/(2*CONTACT_SECONDS))*np.sin(np.pi*np.clip(phase, 0., 1.))
                   * ((phase >= 0.) & (phase <= 1.)))
        self.early_force = sliding_window_view(sampled, len(self.fir))[::self.stride] @ self.fir
        first, last = floor(-.5), ceil(CONTACT_SECONDS*high+.5)
        edges = (np.arange(first, last+2)-.5)/high
        cumulative = .5*(1-np.cos(np.pi*np.clip(edges/CONTACT_SECONDS, 0., 1.)))
        measured = np.convolve(np.diff(cumulative), self.fir)
        time = (first-self.delay+np.arange(len(measured)))/high
        spectrum = np.exp(-2j*np.pi*self.freq[:, None]*time) @ measured
        gain = abs(np.fft.rfft(self.fir, n*self.stride)[:len(self.freq)])
        window = ((self.freq >= 10.) & (self.freq <= min(220., 220*ratio)) & (self.freq < fs/2)
                  & (gain >= 10**(-.5/20.)))
        if not window.any():
            raise ValueError("No usable physical frequency band")
        self.bins = np.flatnonzero(window & (abs(spectrum) >= .1*abs(spectrum[window]).max()))

    def modal_waveforms(self, damped_hz, alpha):
        natural = np.hypot(2*np.pi*damped_hz, alpha)
        omega = 2*np.pi*(natural/(2*np.pi))
        zeta = alpha/natural
        wd = omega*np.sqrt(1-zeta*zeta)
        poles = -omega*zeta+1j*wd
        head = fftconvolve(modal_state(poles, self.early), self.fir[None, :], mode="valid", axes=-1)
        early = (poles[:, None]**2*head[:, ::self.stride]).imag/wd[:, None] + self.early_force
        transfer = np.exp(poles[:, None]*self.lags) @ self.fir
        tail = modal_state(poles, np.arange(self.free, self.n)/self.fs)*transfer[:, None]
        late = (poles[:, None]**2*tail).imag/wd[:, None]
        return np.concatenate((early, late), axis=1)


def pack(spectrum):
    return np.sqrt(2.)*np.concatenate((spectrum.real, spectrum.imag), axis=-1)


@lru_cache(maxsize=8)
def dictionary(fs, n):
    if (fs, n) == ANCHOR:
        with np.load(ASSETS/"dictionary_512_2048.npz", allow_pickle=False) as source:
            return slice(40, 881), source["physical"]
    native = NativeAcquisition(fs, n)
    bins = native.bins
    if len(bins) < 5 or not np.all(np.diff(bins) == 1):
        raise ValueError("The physical dictionary requires at least five contiguous frequency lines")
    size = len(bins)
    bank = np.empty((len(DECAYS)*size, 2*size), dtype=np.float32)
    region = slice(int(bins[0]), int(bins[-1]+1))
    for i, decay in enumerate(DECAYS):
        for indices in np.array_split(np.arange(size), min(54, size)):
            f = native.freq[bins[indices]]
            waveform = native.modal_waveforms(f, np.full(len(f), decay))
            spectrum = np.fft.rfft(waveform, norm="ortho")[:, region]
            norms = np.linalg.norm(pack(spectrum), axis=1, keepdims=True)
            if not np.all(np.isfinite(norms) & (norms > 0.)):
                raise ValueError("Invalid physical dictionary atom")
            bank[i*size+indices] = pack(spectrum/norms)
    return region, bank
