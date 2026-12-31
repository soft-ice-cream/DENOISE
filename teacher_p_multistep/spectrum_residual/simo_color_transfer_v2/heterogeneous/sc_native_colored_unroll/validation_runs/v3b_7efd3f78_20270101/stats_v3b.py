"""V3b paired layout statistics. No fits, inference or data loading."""
from __future__ import annotations

import hashlib
import numpy as np

SEED = 298021
REPS = 4000
N_LAYOUTS = 16
DRAWS = np.random.default_rng(SEED).integers(
    0, N_LAYOUTS, size=(REPS, N_LAYOUTS), dtype=np.int64)
INDEX_HASH = hashlib.sha256(DRAWS.astype('<i8', copy=False).tobytes()).hexdigest()
AXES = ('all', '+x', '+y')
FAMILY = tuple((v, m) for v in ('A', 'B') for m in ('f1', 'loh'))


def scalar(v):
    return float(v) if np.isfinite(v) else None


def avg(a, axis=0):
    """Average the available values only. An empty support stays missing."""
    n = np.isfinite(a).sum(axis=axis)
    return np.divide(np.nansum(a, axis=axis), n,
                     out=np.full(np.shape(n), np.nan), where=n > 0)


def layouts(by_test):
    """Adjacent Tests are the two axes of one layout, verified on ingestion."""
    return avg(by_test.reshape((16, 2) + by_test.shape[1:]), 1)


class Group:
    """A mask on the full 32 x 8 event grid. The counts describe actual support."""
    def __init__(self, metadata, population, stratum, axis):
        self.population, self.stratum, self.axis = population, stratum, axis
        self.idx = np.array([
            (population == 'H1-8' or r['event'] > 1)
            and (axis == 'all' or r['axis'] == axis)
            and (stratum == 'all' or r['stratum'] == stratum)
            for r in metadata], dtype=bool)
        tests = self.idx.reshape(32, 8).any(1).reshape(16, 2)
        self.complete = int(tests.sum()) == (32 if axis == 'all' else 16)
        self.n = int(self.idx.sum())
        self.info = dict(population=population, stratum=stratum, axis=axis,
                         n_events=self.n, n_tests=int(tests.sum()),
                         n_layouts=int(tests.any(1).sum()),
                         n_both=int(tests.all(1).sum()), n_roles=105*self.n)

    def tests(self, a):
        selected = np.full_like(a, np.nan, dtype=float)
        selected[self.idx] = a[self.idx]
        return avg(selected.reshape((32, 8) + a.shape[1:]), 1)

    def means(self, a):
        return avg(layouts(self.tests(a)))


def groups(metadata):
    return {(pop, stratum, axis): Group(metadata, pop, stratum, axis)
            for pop in ('H2-8', 'H1-8')
            for stratum in (('all', 'low', 'mid', 'high') if pop == 'H2-8' else ('all',))
            for axis in AXES}


def interval(group, diff, label):
    """A shared layout bootstrap. No imputation or extrapolation from partial strata."""
    test = group.tests(diff)
    v = layouts(test)
    ok = np.isfinite(v)
    n = int(ok.sum())
    n_events = int(np.isfinite(diff[group.idx]).sum())
    out = dict(delta=scalar(avg(v)), lo=None, hi=None, draws=0, bootstrap_sd=None,
               n_valid_events=n_events, n_valid_tests=int(np.isfinite(test).sum()),
               n_valid_layouts=n, status='incomplete_stratum', worst_layout=None,
               worst_delta=None, loo_min=None, loo_max=None)
    if n:
        worst = np.nanargmin(v) if label in ('f1', 'J', 'mac') else np.nanargmax(v)
        out.update(worst_layout=f'L{worst+1:02}', worst_delta=float(v[worst]))
    if n > 1:
        loo = (v[ok].sum() - v[ok]) / (n-1)
        out.update(loo_min=float(loo.min()), loo_max=float(loo.max()))
    if not group.complete:
        return out, None
    if n_events != group.n or n != N_LAYOUTS:
        out.update(status='incomplete_metric')
        return out, None
    sample = v[DRAWS].mean(1)
    lo, hi = np.quantile(sample, [.025, .975])
    out.update(lo=float(lo), hi=float(hi), draws=REPS, status='ok',
               bootstrap_sd=float(sample.std(ddof=1)))
    return out, sample


def simultaneous(cells):
    """The sole prespecified family, using review.py's fixed-SD max statistic."""
    if set(cells) != set(FAMILY):
        raise ValueError('The registered four-column family must be present')
    ordered = [cells[k] for k in FAMILY]
    for row, _ in ordered:
        row['sim_status'] = 'not_estimable'
    invalid = [f'{v}:{m}' for (v, m), (r, boot) in zip(FAMILY, ordered)
               if boot is None or not r['bootstrap_sd'] or r['bootstrap_sd'] <= 0]
    result = dict(order=[f'{v}:{m}' for v, m in FAMILY], invalid=invalid,
                  cutoff=None, joint_improvement=None)
    if not invalid:
        pt = np.array([r['delta'] for r, _ in ordered])
        sd = np.array([r['bootstrap_sd'] for r, _ in ordered])
        samples = np.column_stack([b for _, b in ordered])
        cutoff = float(np.quantile(np.max(np.abs((samples - pt) / sd), axis=1), .95))
        for row, _ in ordered:
            width = cutoff * row['bootstrap_sd']
            row.update(sim_status='ok', sim_lo=row['delta']-width,
                       sim_hi=row['delta']+width, sim_cutoff=cutoff)
        result.update(cutoff=cutoff,
                      joint_improvement=all(r['sim_lo'] > 0 if r['metric'] == 'f1'
                                            else r['sim_hi'] < 0 for r, _ in ordered))
    return result
