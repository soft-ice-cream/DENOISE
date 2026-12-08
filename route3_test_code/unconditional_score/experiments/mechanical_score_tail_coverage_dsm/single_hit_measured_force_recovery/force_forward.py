"""Apply the same force-to-displacement acquisition operator to each hypothesis."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.fft import rfft
from scipy.integrate import solve_ivp
from scipy.signal import butter, fftconvolve, firwin, kaiserord, sosfilt, upfirdn


class Acquisition:
    def __init__(self, protocol, high_hz=None):
        self.high = high_hz or protocol["generator_hz"]
        self.low = protocol["response_hz"]
        self.n = protocol["length"]
        self.scale = protocol["scale"]
        self.force_hz = protocol["force_hz"]
        self.step = self.high // self.low
        self.force_step = self.high // self.force_hz
        assert self.step*self.low == self.high and self.force_step*self.force_hz == self.high
        taps = protocol["response_antialias"]
        width = (taps["stop_edge_hz"] - taps["pass_edge_hz"])/(self.high/2)
        size, beta = kaiserord(taps["criterion_db"], width)
        self.fir = firwin(size | 1, taps["kernel_center_cutoff_hz"],
                          window=("kaiser", beta), fs=self.high)
        self.delay = len(self.fir)//2
        self.half = self.delay/self.high
        self.pre_count = round(protocol["pretrigger_ms"]*self.low/1000)
        self.force_ids = np.arange(-round(protocol["pretrigger_ms"]*self.force_hz/1000),
                                   math.ceil(protocol["force_window_ms"][1]*self.force_hz/1000)+1)
        self.force_time = self.force_ids/self.force_hz
        self.force_crop = (self.force_time >= protocol["force_window_ms"][0]/1000
                           ) & (self.force_time <= protocol["force_window_ms"][1]/1000)
        self.force_baseline = self.force_time < protocol["force_window_ms"][0]/1000
        frontend = protocol["force_frontend"]
        self.sos = butter(frontend["order"], frontend["cutoff_hz"], fs=self.high, output="sos")
        self.force_std = frontend["noise_fraction"]*np.pi/(2*frontend["reference_pulse_ms"]*1e-3)
        self.frontend = frontend
        self.n_force_fft = self.force_hz*self.n//self.low
        self.freqs = np.fft.rfftfreq(self.n, 1/self.low)
        self.band = (self.freqs >= 10) & (self.freqs <= 220)
        self.force_phase = np.exp(-2j*np.pi*self.freqs*self.force_time[0])
        self.terms = protocol["implementation"]["exponential_moment_terms"]
        degree = np.arange(self.terms)
        ages = np.arange(self.step)/self.step - .5
        self.age_basis = ages[:, None]**degree / np.array([math.factorial(int(k)) for k in degree])
        self.degree = degree

    def acquisition_record(self):
        return dict(response_fir=self.fir.tolist(), high_hz=self.high, response_hz=self.low,
                    fir_delay_samples=self.delay, force_hz=self.force_hz, force_sos=self.sos.tolist(),
                    force_response_fixed_delay_s=0., response_pre_samples=self.pre_count,
                    force_pre_samples=int(-self.force_ids[0]), force_noise_rms=self.force_std,
                    force_model="causal Butterworth at 32768 Hz on time-shifted force, then point-sample and add noise",
                    force_end="last grid sample at or just after the 12 ms crop limit",
                    response_projection="centered FIR with generated boundary values, sample at n/512, then divide by scale",
                    taper="rectangular 4 s response, fixed force crop and absolute time origin")

    def actual_force(self, impulse, duration, onset):
        """Place exact continuous cell areas at their nearest high-rate times."""
        first = math.floor(onset*self.high-.5)
        last = math.ceil((onset+duration)*self.high+.5)
        ends = (np.arange(first, last+2)-.5)/self.high
        phase = np.clip((ends-onset)/duration, 0., 1.)
        cumulative = impulse*.5*(1-np.cos(np.pi*phase))
        return Force(first, np.diff(cumulative))

    def ideal_sampled_pulse(self, t, impulse, duration, onset):
        q = (t-onset)/duration
        return (impulse*np.pi/(2*duration))*np.sin(np.pi*np.clip(q, 0., 1.))*((q >= 0.) & (q <= 1.))

    def sample_sensor(self, impulse, duration, onset, gain, delay, noise):
        hi = np.arange(self.force_ids[0]*self.force_step,
                       self.force_ids[-1]*self.force_step+1)
        shifted = self.ideal_sampled_pulse(hi/self.high, impulse, duration, onset+delay)
        clean_sensor = gain*sosfilt(self.sos, shifted)[::self.force_step]
        return clean_sensor + noise, clean_sensor

    def preprocess_force(self, values):
        x = np.asarray(values, dtype=np.float64)
        offset = np.mean(x[..., self.force_baseline], axis=-1, keepdims=True)
        return np.where(self.force_crop, x-offset, 0.)

    def force_spectrum(self, values):
        return (rfft(values, n=self.n_force_fft, axis=-1)[..., :len(self.freqs)]
                * self.force_phase/self.force_hz)

    def measured_force(self, proc):
        idx, amplitudes = self.force_ids[self.force_crop], proc[self.force_crop]
        weights = np.zeros((len(idx)-1)*self.force_step+1)
        weights[::self.force_step] = amplitudes/self.force_hz
        return Force(int(idx[0])*self.force_step, weights)

    def impulse(self, area, time=0.):
        index = int(np.floor(time*self.high))
        fraction = time*self.high-index
        return Force(index, area*np.array([1.-fraction, fraction]))

    def force_summary(self, proc):
        area = float(proc.sum()/self.force_hz)
        positive = np.maximum(0., np.sign(area)*proc)
        valid_centroid = bool(positive.sum() > 0.)
        center = float(positive@self.force_time/positive.sum()) if valid_centroid else 0.
        return area, center, valid_centroid

    def compress(self, force):
        """Exact FIR convolution followed by local polynomial moments of the input."""
        q = fftconvolve(force.areas, self.fir) if len(force.areas) > 4 else np.convolve(force.areas, self.fir)
        start = force.first-self.delay
        stop = start + len(q)-1
        left, right = -(-start//self.step), -(-stop//self.step)
        packed = np.zeros((right-left+1, self.step))
        # An interval ends at its current low-rate sample, including that point.
        hi = start + np.arange(len(q))
        lo = -np.floor_divide(-hi, self.step)
        packed[lo-left, lo*self.step-hi] = q
        return PiecewiseInput(np.arange(left, right+1), packed@self.age_basis)

    def independent_state(self, poles, residues, impulse, duration, onset, pre=False):
        """Independent continuous ODE for a diagonal set of physical modes."""
        poles = np.asarray(poles, dtype=float)
        frequency, damping = poles.T
        omega = 2*np.pi*frequency
        wn2 = omega**2+damping**2
        m = len(poles)
        start = -self.pre_count if pre else 0
        hi_first = start*self.step - math.ceil(self.delay/self.step)*self.step
        hi_last = (self.n-1)*self.step + self.delay
        hi = np.arange(hi_first, hi_last+1)
        t = hi/self.high
        wave = np.zeros(len(t), dtype=float)
        if duration == 0.:
            age = t-onset
            mask = age >= 0.
            a = age[mask, None]
            wave[mask] = ((np.exp(-a*damping)*np.sin(a*omega)/omega)@(residues*impulse))
        else:
            end = onset+duration

            def dynamics(s, v):
                x, speed = v.reshape(2, m)
                force = impulse*np.pi/(2*duration)*np.sin(np.pi*(s-onset)/duration)
                return np.r_[speed, force-2*damping*speed-wn2*x]

            solved = solve_ivp(dynamics, (onset, end), np.zeros(2*m), method="DOP853",
                               rtol=1e-11, atol=1e-13, max_step=min(duration/16, 8/self.high),
                               dense_output=True)
            if not solved.success:
                raise RuntimeError(solved.message)
            mid = (t >= onset) & (t <= end)
            wave[mid] = residues@solved.sol(t[mid])[:m]
            end_x, end_v = solved.y[:, -1].reshape(2, m)
            tail = t > end
            age = (t[tail]-end)[:, None]
            waveform = np.exp(-age*damping)*(np.cos(age*omega)*end_x
                        + np.sin(age*omega)*(end_v+damping*end_x)/omega)
            wave[tail] = waveform@residues
        # Align the polyphase output with the center of the FIR on each low-rate timestamp.
        pad = (-self.delay) % self.step
        result = upfirdn(np.pad(self.fir, (pad, 0)), wave, down=self.step)
        first = (start*self.step-hi_first+self.delay+pad)//self.step
        return result[first:first+self.n-start]/self.scale


@dataclass(frozen=True)
class Force:
    first: int
    areas: np.ndarray


@dataclass(frozen=True)
class PiecewiseInput:
    cells: np.ndarray
    moments: np.ndarray


def increments(input_moments, u, derivative=False):
    """Local transform at a dimensionless complex pole u = (-alpha+i*omega)/fs."""
    degree = np.arange(input_moments.shape[1])
    powers = u[..., None]**degree
    fac = np.exp(.5*u)[..., None]
    value = fac*(powers@input_moments.T)
    if not derivative:
        return value
    slope = fac*((powers[..., :-1]*degree[1:])@input_moments[:, 1:].T)
    return value, .5*value+slope


def forced_coefficients(source, u, derivative=False):
    cells = source.cells
    inverse = np.exp(-u[..., None]*cells)
    if derivative:
        value, slope = increments(source.moments, u, derivative=True)
        slope = inverse*(slope-cells*value)
    else:
        value = increments(source.moments, u)
    accum = np.cumsum(value*inverse, axis=-1)
    if derivative:
        return accum, np.cumsum(slope, axis=-1)
    return accum


def basis(acq, source, poles, derivative=False, start=0):
    """Causal sampled displacement. Analytical derivatives for f and log(alpha)."""
    frequency, alpha = np.asarray(poles).reshape(-1, 2).T
    u = (-alpha + 2j*np.pi*frequency)/acq.low
    times = np.arange(start, acq.n)
    lookup = np.searchsorted(source.cells, times, side="right")-1
    active = lookup >= 0
    lookup = lookup.clip(min=0)
    state = forced_coefficients(source, u, derivative=derivative)
    e = np.exp(u[:, None]*times)
    coeff = (state[0] if derivative else state)[:, lookup]
    # For many fully post-contact samples only the constant terminal coefficient is used.
    e[:, ~active] = 0
    z = e*coeff
    factor = 1/(2*np.pi*frequency*acq.scale)
    wave = z.imag*factor[:, None]
    if not derivative:
        return wave.T
    zp = e*(state[1][:, lookup]+times*coeff)
    df = (zp.real*(2*np.pi/acq.low)*factor[:, None]-wave/frequency[:, None]).T
    dlog = (zp.imag*(-alpha/acq.low*factor)[:, None]).T
    return wave.T, df, dlog


def structure_frf(freq, poles, residues):
    omega = 2*np.pi*np.asarray(poles)[:, 0]
    a = np.asarray(poles)[:, 1]
    return np.sum(residues/((a[None, :]+2j*np.pi*freq[:, None])**2+omega**2), axis=1)
