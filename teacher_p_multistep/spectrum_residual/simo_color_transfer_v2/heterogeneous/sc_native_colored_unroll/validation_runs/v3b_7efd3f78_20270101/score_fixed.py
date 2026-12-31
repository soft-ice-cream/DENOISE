"""R4_short LSFD. Only the approved changed B11 rows enter the solver."""
from __future__ import annotations

from boundary import BOTH, OLD, require
import numpy as np
import d431 as d
from edge_stats import mean, number
from fixed_poles import norm
from geometry import ratio, phys
import eth_ref_check as ref


def prepare(i, records, refs):
    """Reuse V1 fitted controls and the exact (unsorted) LSFD input order."""
    path = OLD/'fixed'/f'T{i:02}_native_R4_short.npz'
    take = ('root_fit', 'valid', 'fit_ids', 'fit_err', 'native_err', 'loh',
            'phase', 'amp', 'mac', 'angle')
    with np.load(path, allow_pickle=False) as f:
        previous = {k: f[k] for k in take}
    width = max(map(len, refs))
    require(previous['valid'].shape == (70, width), ('fixed reference shape', i))
    root_args = []
    for a, (rec, r) in enumerate(zip(records, refs, strict=True)):
        n = len(r)
        order = np.asarray(rec['root_input_index'], int)
        v = np.array(rec['v_real']) + 1j*np.array(rec['v_imag'])
        require(n > 0 and sorted(order) == list(range(n)), ('fixed solver order', i, a))
        require(np.array_equal(previous['valid'][a], np.arange(width) < n) and
                np.array_equal(previous['root_fit'][a, :n], v), ('short roots', i, a))
        require(np.max(abs(v+d.ALPHA-phys(r))) < 1e-10 and
                (v.real+d.ALPHA < 0).all(), ('short root inverse bias', i, a))
        root_args.append((v[np.argsort(order)], order))
    return previous, root_args


def fit_changed(rows, ref_ids, held_ids, freq, observed, held, previous, root_args, shapes):
    """fit_changed uses one LSFD per changed B11 and disjoint A, never per holdout."""
    indices = np.array([j for j, row in enumerate(rows) if row['method'] in BOTH])
    require(len(indices) == 47, 'fixed-lane inventory')
    picks, held_index = ref_ids[indices], held_ids[indices]
    size = picks.shape
    nref = previous['valid'].shape[1]
    z = np.full((*size, nref, 6), np.nan + 0j)
    fit_err, native_err = [np.empty(size) for _ in range(2)]
    loh = np.empty((*size, 3))
    before = ref.CALLS.copy()
    for x, j in enumerate(indices):
        h = observed[j]
        event = rows[j]['event']-1
        for t, a in enumerate(picks[x]):
            v, order = root_args[a]
            fitted, residue = ref.lsfd(h, freq, v)
            require(np.isfinite(fitted).all() and np.isfinite(residue).all(),
                    ('nonfinite fixed fit', j, a))
            z[x, t, :len(order)] = residue[order]
            fit_err[x, t] = norm(fitted, h)
            native_err[x, t] = norm(fitted, held[event])
            for l, u in enumerate(held_index[x, t]):
                loh[x, t, l] = norm(fitted, held[u])
    require(ref.CALLS['pLSCF'] == before['pLSCF'] and
            ref.CALLS['LSFD']-before['LSFD'] == 1645, 'fixed-only call count')
    require(all(np.isfinite(v).all() for v in (fit_err, native_err, loh)),
            'zero or nonfinite fixed denominator')
    valid = previous['valid'][picks]
    a, b = shapes[picks][valid], z[valid]
    phase, amp = [np.full((*valid.shape, 4), np.nan) for _ in range(2)]
    phase[valid], amp[valid], _ = ratio(a, b)
    mac = np.full(valid.shape, np.nan)
    mac[valid] = np.minimum(1., abs((a.conj()*b).sum(1))**2 /
                            ((abs(a)**2).sum(1)*(abs(b)**2).sum(1)))
    require(np.isfinite(mac[valid]).all(), 'fixed MAC')
    return dict(row_index=indices, residue_unit=z, fit_err=fit_err, native_err=native_err,
                loh=loh, mac=mac, angle=np.degrees(np.arccos(np.sqrt(mac))), phase=phase, amp=amp)


def summarize(i, rows, ref_ids, held_ids, previous, fixed):
    """Use the same ratio and physical mode on both sides, then average over roles."""
    result = []
    for j, row_idx in enumerate(fixed['row_index']):
        row = rows[row_idx]
        a = ref_ids[row_idx]
        held = held_ids[row_idx]
        for base, name in (('S', row['method']), ('Raw', 'Raw')):
            target = d.fit_id(name, (row['event']-1,))
            lane = previous['fit_ids'][a] == target
            require((lane.sum(1) == 1).all(), ('fixed control', i, row_idx, target))
            loc = lane.argmax(1)
            out = dict(test=i, event=row['event'], variant=row['variant'], method=row['method'],
                       base=base, n_roles=105)
            for k in ('fit_err', 'native_err', 'loh', 'mac', 'angle', 'phase', 'amp'):
                x = fixed[k][j]
                if k == 'loh':
                    y = previous[k][a[:, None], loc[:, None], held]
                else:
                    y = previous[k][a, loc]
                require(x.shape == y.shape, ('fixed comparison shape', k))
                if k in ('phase', 'amp'):
                    valid = np.isfinite(x) & np.isfinite(y)
                    num = 3*int(valid.sum())
                    if k == 'phase':
                        out['common_ratios'] = num
                        out['x_ratios'] = 3*int(np.isfinite(x).sum())
                        out['y_ratios'] = 3*int(np.isfinite(y).sum())
                    require(num == out['common_ratios'], 'fixed complex support')
                    x, y = (mean(np.where(valid, z, np.nan), (-1, -2)) for z in (x, y))
                elif k in ('mac', 'angle'):
                    x, y = mean(x), mean(y)
                xv, yv = x.ravel(), y.ravel()
                ok = np.isfinite(xv) & np.isfinite(yv)
                out[k+'_n'] = int(ok.sum())*(1 if k == 'loh' else 3)
                if k not in ('phase', 'amp'):
                    require(out[k+'_n'] == 105, ('missing fixed metric', i, k))
                for tag, val in (('_x', xv), ('_y', yv), ('_delta', xv-yv)):
                    out[k+tag] = number(mean(val[ok]))
            result.append(out)
    return result
