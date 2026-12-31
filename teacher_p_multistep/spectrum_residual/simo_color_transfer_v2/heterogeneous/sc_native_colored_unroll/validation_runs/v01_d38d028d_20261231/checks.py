"""V0b. Independent single-channel, calibration, bypass and input checks only."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import sys
from vcommon import BOUNDARY, PIN, PLAN, RES, RUN, gate, read, require, require_pass, save
import numpy as np
import torch
import channel as ch
import eth_invariants

old = ch.old
LIMIT = read(PLAN / 'protocol.json')['locked']['invariants']


def maximum(x):
    return float(np.max(np.abs(x)))


def relative(x, expected):
    err = np.linalg.norm(x-expected, axis=-1)
    den = np.linalg.norm(expected, axis=-1)
    require(np.all((den > 0) | (err == 0)), 'Nonzero output on a null row')
    return float(np.max(err / np.where(den > 0, den, 1.)))


def same_bytes(x, y):
    return x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()


@contextmanager
def observe(models):
    """Only read function entry and input width. Never replace an inference function."""
    counts = Counter()
    names = {models.b[0].forward.__code__: 'B2', old.single.protect.__code__: 'protect',
             old.single.odd_teacher.__code__: 'C', old.eb_core.forward.__code__: 'Mode_A'}
    prior = sys.getprofile()

    def record(frame, event, arg):
        if event == 'call' and frame.f_code in names:
            key = names[frame.f_code]
            counts[key + '_calls'] += 1
            counts[key + '_rows'] += len(frame.f_locals['y'])

    sys.setprofile(record)
    try:
        yield counts
    finally:
        sys.setprofile(prior)


def invalid_inputs(y, s, force, t):
    ch.validate(y, s)
    ch.validate_force_time(force, t)
    tests = {'extra_channel_axis': (y[:, None, :], s), 'short_y': (y[:, :-1], s),
             'short_psd': (y, s[:, :-1]), 'misaligned': (y, s[:-1]),
             'empty': (y[:0], s[:0]), 'negative_psd': (y, -s)}
    for what, value in (('NaN', np.nan), ('Inf', np.inf)):
        a, b = y.copy(), s.copy()
        a[0, 1], b[0, 1] = value, value
        tests['y_' + what] = a, s
        tests['psd_' + what] = y, b
    bad = t.copy()
    bad[2:4] = bad[2:4][::-1]
    h = {'silent_force': (np.zeros_like(force), t), 'unsorted_time': (force, bad),
         'wrong_rate': (force, t*2)}
    reasons = {}
    for op, cases in ((ch.validate, tests), (ch.validate_force_time, h)):
        for name, values in cases.items():
            try:
                op(*values)
            except ValueError as exc:
                reasons[name] = str(exc)
            else:
                raise RuntimeError('Accepted invalid ' + name)
    return reasons


def gamma_boundaries():
    """Analytic sparse-bin fixture. Three isolated peaks with rho=0.

    With unit PSD at a peak and zero neighbors, d2/.40 = 4*A^2/(6*v*.40).
    DC/Nyquist magnitudes and the PSD in the four excluded bins are decoys.
    """
    rows = []
    centers = [2, 513, 1022]
    for edge in (.02, .10, 1.0):
        for offset in (-1e-5, 0., 1e-5):
            b = edge + offset
            z = np.zeros((1, 1025), dtype=complex)
            z[0, [0, -1]] = (3., -2.)
            z[0, centers] = np.sqrt(1.5*.4*.2146018366*b*np.array([.4, 1.6, 1.]))
            s = np.zeros((1, 1025))
            s[0, [0, 1, -2, -1]] = 1.e-3
            s[0, centers] = 1.
            y = np.fft.irfft(z, n=2048, norm='ortho')
            u = (b - .02) / .08
            expected = 0. if b <= .02 else .1*u*u*(3-2*u) if b < .10 else min(1., b)
            actual = old.eb_core.gamma_calib(y, s).item()
            row = dict(edge=edge, raw_target=b, expected=expected, observed=actual,
                       abs_error=abs(actual-expected))
            require(row['abs_error'] < 1.e-12, row)
            rows.append(row)
    return rows


def probes():
    y = np.zeros((2, 2048))
    y[0] = np.sin(np.linspace(0., np.pi, 2048))
    y[1, 900:1100] = np.sin(np.linspace(0., np.pi, 200))
    return y, np.ones((2, 1025))


def gradient(net, y, s):
    """Input Jacobian only. No parameter requires a gradient and no optimizer exists."""
    require(not net.training and not any(p.requires_grad for p in net.parameters()),
            'B2 must be frozen')
    u, v = (torch.tensor(a[:3], dtype=torch.float32, requires_grad=True) for a in (y, s))
    z = net(u, v, endpoint='outZ')
    dy, ds = torch.autograd.grad((z[0]*torch.linspace(-1, 1, 2048)).sum(), (u, v))
    require(all(torch.isfinite(a).all().item() for a in (dy, ds)), 'Invalid input Jacobian')
    require(dy[0].abs().max().item() > 0, 'Trivial Jacobian probe')
    require(all(p.grad is None for p in net.parameters()), 'Unexpected weight gradients')
    return max(a[1:].abs().max().item() for a in (dy, ds))


def candidate(models, seed, real_y, real_s):
    """Same probes and random stream as the EB seal, plus gradients and mixed rows."""
    rng = np.random.default_rng(298021 + seed)
    y = rng.normal(size=(8, 2048))
    s = np.exp(rng.normal(size=(8, 1025))*.6 - 2.)

    def run(a, b):
        return models.eb(seed, *ch.validate(a, b))[0]

    base, gamma = models.eb(seed, y, s)
    require((gamma > 0).all(), 'Active fixture expected')
    perm = np.array([5, 0, 7, 6, 1, 4, 2, 3])
    alter = run(y*np.array([1]+[-19]*7)[:, None], s*np.array([1]+[7]*7)[:, None])
    isolated = run(np.vstack([y[:1], np.zeros_like(y[1:])]), s)
    checks = dict(neighbor_change=maximum(alter[0]-base[0]),
                  isolated_same_width=maximum(isolated[0]-base[0]),
                  unpadded_single_vs_batch=relative(run(y[:1], s[:1]), base[:1]),
                  permutation_error=maximum(run(y[perm], s[perm])[np.argsort(perm)]-base),
                  odd_max=maximum(run(-y, s)+base),
                  off_row_gradient_b2=gradient(models.b[seed], y, s))
    checks['relative_scale'] = {
        str(k): relative(run(y*k, s*k*k), base*k) for k in LIMIT['scale_factors']}
    p, q = probes()
    masked = np.zeros_like(s[:1])
    masked[:, [0, 1, -2, -1]] = 1.
    null_y = np.vstack((y, p, y[:1]))
    null_s = np.vstack((np.zeros_like(s), q, masked))
    with observe(models) as counts:
        clean, g = models.eb(seed, null_y, null_s)
    require(not counts and same_bytes(clean, null_y) and not np.any(g), ('dead zone', counts, g))
    checks.update(zero_psd_error=maximum(clean[:8]-y), probe_gamma=g[8:10].tolist(),
                  probe_error=maximum(clean[8:10]-p), empty_interior_gamma=g[-1],
                  inactive_network_calls=counts['B2_calls'], inactive_protect_calls=counts['protect_calls'],
                  inactive_rows=len(g), inactive_bytes_equal=True)
    mixed = s.copy()
    mixed[1::2] = 0.
    with observe(models) as calls:
        result = run(y, mixed)
    require(calls['B2_rows'] == calls['protect_rows'] == 4, ('mixed', calls))
    require(same_bytes(result[1::2], y[1::2]), 'Mixed passthrough changed input bytes')
    checks.update(mixed_zero_max=maximum(result[1::2]-y[1::2]),
                  mixed_positive_max=maximum(result[::2]-base[::2]), mixed_calls=dict(calls))
    for name in ('neighbor_change', 'isolated_same_width', 'permutation_error', 'odd_max',
                 'off_row_gradient_b2', 'zero_psd_error', 'mixed_zero_max', 'probe_error'):
        require(checks[name] == LIMIT[name], (seed, name, checks))
    require(checks['mixed_positive_max'] == 0, (seed, checks))
    require(checks['unpadded_single_vs_batch'] < LIMIT['unpadded_single_vs_batch_exclusive'],
            (seed, checks))
    require(max(checks['relative_scale'].values()) < LIMIT['relative_scale_exclusive'],
            (seed, checks))
    real = eth_invariants.check(models, seed, real_y, real_s)
    require(real['passed'], ('ETH Test 1', seed, real))
    return dict(synthetic=checks, real_Test1_event1=real, passed=True)


def dispatch(models):
    """Check the actual V1 adapter with active, Probe, and zero rows in one call."""
    rng = np.random.default_rng(298021)
    p, q = probes()
    y = np.vstack([rng.normal(size=(2, 2048)), p, rng.normal(size=(2, 2048))])
    s = np.vstack([np.full((1, 1025), .01), np.full((1, 1025), 4.), q,
                   np.zeros((2, 1025))])
    y[-1, 0] = -0.
    with observe(models) as zero:
        passthrough, no_g = ch.outputs(models, y, np.zeros_like(s))
    require(not zero and not np.any(no_g) and all(same_bytes(a, y) for a in passthrough.values()),
            ('Zero spectrum', zero))
    with observe(models) as calls:
        batch, g = ch.outputs(models, y, s)
    require(g[0] == 1. and 0 < g[1] < 1. and not np.any(g[2:]), ('Mixed gamma', g))
    require(calls['B2_rows'] == 2*(4+2) and calls['protect_rows'] == 4*4+4*2,
            ('V1 branch counts', calls))
    for k, x in batch.items():
        idx = g == 0 if k in ch.EB_ARMS else np.max(s, axis=1) == 0
        require(same_bytes(x[idx], y[idx]), ('Bypass', k))
    for i in ch.SEEDS:
        for low, high in (('00', '10'), ('01', '11')):
            require(same_bytes(batch[f'B{low}.s{i}'][:1], batch[f'B{high}.s{i}'][:1]),
                    ('unit gamma', i, low, high))
        for prefix, psd in (('00', s[:2]), ('10', s[:2]*g[:2, None])):
            expected = old.eb_core.forward(models.b[i], y[:2], psd)
            require(same_bytes(batch[f'B{prefix}.s{i}'][:2], expected), ('capture', prefix, i))
    single, _ = ch.outputs(models, y[:1], s[:1])
    flipped = np.array([2, 4, 1, 3, 5, 0])
    other_y, other_s = y.copy(), s.copy()
    other_y[1:] *= -5.
    other_s[1:] *= 11.
    altered, _ = ch.outputs(models, other_y, other_s)
    reordered, rg = ch.outputs(models, y[flipped], s[flipped])
    require(same_bytes(rg[np.argsort(flipped)], g), 'Gamma permutation')
    for k, x in batch.items():
        require(same_bytes(x[:1], single[k]) and same_bytes(x[:1], altered[k][:1]) and
                same_bytes(x, reordered[k][np.argsort(flipped)]), ('V1 row isolation', k))
    return dict(arms=list(batch), all_zero_calls=dict(zero), mixed_calls=dict(calls),
                gamma=g.tolist(), gamma_one_identity=True, all_bypass_bytes_equal=True,
                captures_exact=True, neighbor_change=0, permutation_error=0, single_vs_batch=0)


def historical(models, x, psd):
    """Measure any CPU-width difference separately. Old table replay stays width 48."""
    y = x[:8, :6, :2048].reshape(48, 2048)
    s = np.tile(psd, (8, 1))
    legacy, g = models.outputs(y, s)
    panel, h = ch.outputs(models, y, s)
    names = {'Raw': 'Raw', 'Wsingle': 'Wsingle'}
    for i in ch.SEEDS:
        for label, key in (('SC-Tune', old.ST), ('B01', old.P), ('B11', old.EB)):
            names[f'{label}.s{i}'] = f'{key}-s{i}'
    diff = {}
    for name, key in names.items():
        a, b = panel[name], legacy[key]
        diff[name] = dict(max_abs=maximum(a-b), max_rel=relative(a, b))
        if not name.startswith('SC-Tune'):
            require(diff[name]['max_rel'] < LIMIT['unpadded_single_vs_batch_exclusive'],
                    ('historical ETH width', name, diff[name]))
    require(maximum(g-h) < LIMIT['unpadded_single_vs_batch_exclusive'], 'Gamma parity')
    return dict(test=1, events=8, legacy_input_rows=48, historical_C_chunk=16,
                B2_width_both=1, V1_input_rows=1, gamma_max_abs=maximum(g-h), differences=diff)


def main():
    require_pass(RUN / 'run_manifest.json')
    x, q, _, _ = old.ref.group(1)
    y, s = x[0, :6, :2048], old.ref.ambient(q)
    rejected = invalid_inputs(y, s, x[0, 6, :2048], np.arange(2048)/old.ref.FS)
    boundaries = gamma_boundaries()
    print('V0b input guards and EB boundary vectors passed', flush=True)
    models = old.Models()
    seeds = {}
    for i in ch.SEEDS:
        seeds[str(i)] = candidate(models, i, y, s)
        print(f'V0b candidate seed={i} passed', flush=True)
    adapter = dispatch(models)
    width = historical(models, x, s)
    details = dict(**BOUNDARY, passed=True, plan=PIN, mode='A', endpoint='outZ', device='cpu',
                   seed_checks=seeds, rejected_inputs=rejected, gamma_boundaries=boundaries,
                   adapter=adapter, legacy_width=width, frozen_and_adapter_counts=models.count,
                   gradient_input_probes=2, direct_capture_comparison_rows=8)
    save(RES / 'channel.json', details)
    print('V0b channel audit passed', width, flush=True)


if __name__ == '__main__':
    gate('V0b.channel', main)
