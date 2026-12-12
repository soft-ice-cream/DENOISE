import numpy as np


def pivot(u, y, sigma, tau):
    if sigma <= 0 or tau <= 0 or u.shape != y.shape:
        raise ValueError('positive standard deviations and paired shapes required')
    total = sigma * sigma + tau * tau
    mu = u + (sigma * sigma / total) * (y - u)
    rho = sigma * tau / np.sqrt(total)
    return mu, float(rho)


def readout(u, sigma, mu, rho, q):
    return (mu - u) / sigma + (rho / sigma) * q


def coverage(sigma, tau, low=.003, high=1.):
    rho = sigma * tau / np.sqrt(sigma * sigma + tau * tau)
    near = float(np.clip(rho, low, high))
    label = 'in_support' if low <= rho <= high else 'below_support' if rho < low else 'above_support'
    return dict(sigma=sigma, tau=tau, rho=float(rho), coverage=label,
                nearest_support_scale=near, distance_to_continuous_support=float(abs(rho - near)))
