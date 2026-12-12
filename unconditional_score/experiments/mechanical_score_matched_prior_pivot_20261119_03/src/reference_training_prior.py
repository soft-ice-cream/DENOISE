"""Discrete prior in binary64. Kernels use the squared physical residual."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.distance import cdist

EPS = np.finfo(np.float64).eps


@dataclass
class Answer:
    q: np.ndarray
    mean: np.ndarray
    log_evidence: np.ndarray
    modal_mass: np.ndarray
    max_mass: np.ndarray
    map_index: np.ndarray
    eta_q_l2: np.ndarray
    eta_log_evidence: np.ndarray
    eta_mass_l1: np.ndarray


def exponential_enclosure(z, dz):
    """Approximate exp of max-shifted logs with conservative absolute errors.

    Evaluate exp(-z/128) by a positive 24-term series, square seven times,
    then reciprocate. Values whose upper log bound is <= -64 are enclosed
    by [0, 2**-64]. The returned radii include input log uncertainty.
    """
    active = z + dz > -64
    local = z[active]
    delta = dz[active]
    assert np.all(local <= 0) and np.all(local >= -65) and np.all(delta < .5)
    t = -local / 128
    poly = np.ones_like(t)
    term = poly.copy()
    for k in range(1, 25):
        term = term * t / k
        poly += term
    for _ in range(7):
        poly *= poly
    v = 1 / poly
    w = np.zeros_like(z)
    radius = np.full_like(z, 2.0**-64)
    w[active] = v
    radius[active] = v * (3 * delta + 65536 * EPS)
    return w, radius


class TrainingPrior:
    def __init__(self, x):
        self.x = np.ascontiguousarray(x, dtype=np.float64)
        assert self.x.ndim == 2 and self.x.shape[0] > 0 and np.isfinite(self.x).all()
        self.k, self.d = self.x.shape
        self.max_norm = float(np.max(np.linalg.norm(self.x, axis=1))) * (1 + 8 * self.d * EPS)

    def distance(self, u, *, independent=False):
        if independent:
            return np.stack([np.einsum('ij,ij->i', self.x - row, self.x - row) for row in u])
        return cdist(u, self.x, 'sqeuclidean')

    def answer(self, u, sigma, y=None, tau=None, *, independent=False):
        u = np.ascontiguousarray(np.atleast_2d(u), dtype=np.float64)
        assert u.shape[1] == self.d and np.isfinite(u).all() and sigma > 0
        logw = -self.distance(u, independent=independent) / (2 * sigma * sigma)
        if y is not None:
            assert tau > 0 and y.shape == u.shape and np.isfinite(y).all()
            logw -= self.distance(y, independent=independent) / (2 * tau * tau)
        return self.moments(u, sigma, logw)

    def moments(self, u, sigma, logs):
        indices = np.argmax(logs, axis=1)
        offsets = logs[np.arange(len(u)), indices]
        shift = logs - offsets[:, None]
        # Bound rounded residual, squaring, positive sum, variance division,
        # optional sum of two distances, and the max-shift subtraction.
        rate = 16 * (self.d + 20) * EPS
        delta = rate * (1 + np.abs(logs) + np.abs(offsets[:, None]))
        weights, dw = exponential_enclosure(shift, delta)
        outputs = [[] for _ in range(8)]
        for z, w, dw_i, index, row in zip(offsets, weights, dw, indices, u, strict=True):
            active = w > 0
            a = self.x[index]
            displacement = self.x[active] - a
            W = float(w.sum())
            Werr = float(dw_i.sum()) * (1 + 16 * self.k * EPS) + 8 * self.k * EPS * W
            low = W - Werr
            assert low > 0
            corr = (w[active] @ displacement) / W
            mean = a + corr
            q = ((a - row) + corr) / sigma
            norm = np.linalg.norm(displacement, axis=1)
            moment_err = (dw_i[active] @ norm + dw_i[~active].sum() * (2 * self.max_norm))
            moment_err *= 1 + 16 * (self.k + self.d) * EPS
            corr_err = (moment_err + np.linalg.norm(corr) * Werr) / low
            arithmetic = (16 * (self.k + self.d) * EPS *
                          (self.max_norm + np.linalg.norm(row) + np.linalg.norm(corr)))
            eta = float((corr_err + arithmetic) / sigma)
            log_z = float(z + math.log(W) - math.log(self.k))
            log_eta = float(rate * (1 + abs(z)) + 2 * Werr / low + EPS * (8 + abs(z)) * 16)
            mass_eta = float(4 * Werr / low)
            mass = w / W
            for output, value in zip(outputs, (q, mean, log_z, mass, mass[index], index,
                                                (eta, log_eta), mass_eta), strict=True):
                output.append(value)
        q, mean, log, mass, mx, ix, e, mw = map(np.asarray, outputs)
        assert all(np.isfinite(v).all() for v in (q, mean, log, mass, mx, e, mw))
        return Answer(q, mean, log, mass, mx, ix, e[:, 0], e[:, 1], mw)
