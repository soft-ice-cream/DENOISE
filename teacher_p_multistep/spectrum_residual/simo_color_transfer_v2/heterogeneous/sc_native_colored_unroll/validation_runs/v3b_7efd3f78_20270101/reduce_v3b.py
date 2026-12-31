"""Read only short-reference V3b event summaries. Never open weights or raw signals."""
from __future__ import annotations

from collections import Counter, defaultdict
import math

from boundary import AB, BOTH, VARIANTS, PLAN, RUN, CACHE, read, rows, require, table, sha
import numpy as np
from stats_v3b import (AXES, SEED, REPS, INDEX_HASH, avg, groups, interval, layouts,
                       scalar, simultaneous)

PRIMARY = 'B11.s0'
CENTERS = ('all', '1.70', '2.58', '4.17', '6.30')
BASES = (('S', 's_'), ('Raw', 'raw_'))
METRICS = ('f1', 'loh', 'J', 'U', 'rejected', 'n_ref', 'n_pred', 'mac', 'phase', 'amp')
OPTIONAL = ('mac', 'phase', 'amp')
COMMON = ('mac_Cpair_delta', 'mac_Chit_delta', 'phase_common_delta',
          'amp_common_delta', 'phase_Chit_delta', 'amp_Chit_delta')
SUPPORT = ('Cpair', 'Chit', 'common_ratios', 'x_ratios', 'y_ratios')
TRANS = tuple(f't{i}{j}' for i in range(3) for j in range(3))
TRANS_FIELDS = ('ref_instances', *TRANS, 'raw_to_s_misses', 'rescued',
                'lost_from_s', 'unmatched_outside', 'unmatched_competition', 'mac_rejected')
FIXED = ('fit_err', 'native_err', 'loh', 'mac', 'angle', 'phase', 'amp')
OUTPUTS = ('psd_tail', 'psd_flat', 'psd_stress', 'fixed_poles', 'intervals',
           'mode_transitions', 'dose_pairs', 'test_pairs')


def positions(r):
    return (r['test'] - 1)*8 + r['event'] - 1


def metadata():
    layouts_plan = {int(r['test']): (r['layout'], r['axis'])
                    for r in rows(PLAN/'design'/'eth_layouts.csv')}
    data = []
    for r in rows(CACHE/'inputs'/'events.csv'):
        i, h = int(r['test']), int(r['event'])
        k = (r['layout'], r['axis'])
        require(k == layouts_plan[i] == (f'L{(i+1)//2:02}', ('+x', '+y')[(i-1) % 2]),
                ('layout', i, k))
        if h == 1:
            tail = 'first'
        else:
            z = float(r['tail_db'])
            require(math.isfinite(z), ('tail_db', i, h))
            tail = 'low' if z < -3 else 'high' if z > 3 else 'mid'
        require(tail == r['stratum'], ('pre-registered tail stratum', i, h))
        data.append(dict(test=i, layout=k[0], axis=k[1], event=h, stratum=tail))
    data.sort(key=positions)
    require([(r['test'], r['event']) for r in data] ==
            [(i, h) for i in range(1, 33) for h in range(1, 9)], 'event grid')
    require(Counter(r['stratum'] for r in data) ==
            dict(first=32, low=79, mid=57, high=88), 'tail stratum denominators')
    return data


def gamma_records(i):
    out = {}
    for r in rows(CACHE/'fits'/f'T{i:02}.telemetry.csv'):
        if r['method'] not in (*BOTH, 'W-EBP'):
            continue
        key = (r['variant'], r['method'], int(r['event']))
        require(int(r['test']) == i and key not in out, ('gamma identity', i, key))
        out[key] = float(r['gamma'])
        require(0 <= out[key] <= 1, ('gamma range', i, key))
    return out


def event_tables():
    """Assemble exact event keys and role counts, retaining both gate partitions."""
    free, trans, fixed = (defaultdict(list) for _ in range(3))
    expected = {(v, m, h) for v, methods in VARIANTS.items()
                for m in methods for h in range(2 if v == 'A' else 1, 9)}
    expected_free = {(*k, g) for k in expected for g in (3, 4)}
    expected_trans = {(*k, b, c) for k in expected_free for b, _ in BASES for c in CENTERS}
    expected_fixed = {(*k, b) for k in expected if k[1] in BOTH for b, _ in BASES}
    require((len(expected), len(expected_fixed)) == (107, 94), 'event whitelist')
    for i in range(1, 33):
        shard = read(CACHE/'scores'/f'T{i:02}.json')
        gamma = gamma_records(i)
        for label, tail, keys, dest in (
            ('free', ('gate',), expected_free, free),
            ('transitions', ('gate', 'base', 'center'), expected_trans, trans),
            ('fixed', ('base',), expected_fixed, fixed)):
            seen = set()
            for r in shard[label]:
                v, m, h = (r[k] for k in ('variant', 'method', 'event'))
                suffix = tuple(r[k] for k in tail)
                key = (v, m, h, *suffix)
                require(r['test'] == i and key in keys and key not in seen,
                        ('summary key', i, label, key))
                seen.add(key)
                if label != 'transitions':
                    require(r['n_roles'] == 105, ('roles', i, key))
                if label == 'free':
                    eb = m in (*BOTH, 'W-EBP')
                    r.update(gamma=gamma[v, m, h] if eb else None,
                             s_gamma=gamma['S', m, h] if eb else None, raw_gamma=None)
                dest[(v, m, *suffix)].append(r)
            require(seen == keys, ('missing events', i, label, len(keys-seen)))
    return free, trans, fixed


def aliases(free):
    """Raw, zero, and unperturbed controls are aliases of sealed V1 scores."""
    for v, m, g in list(free):
        if v in ('A', 'B') and m == 'Wsingle':
            targets = [(v, 'Raw', 'raw_')]
        elif v == 'half':
            targets = [('zero', m, 'raw_'), ('S', m, 's_')]
        else:
            continue
        for dest, name, source in targets:
            items = []
            for row in free[v, m, g]:
                item = dict(test=row['test'], event=row['event'], variant=dest,
                            method=name, gate=g, n_roles=105)
                for f in (*METRICS, 'gamma', *(t+'_n' for t in OPTIONAL)):
                    item[f] = row[source+f]
                    item['s_'+f] = row[('raw_' if name == 'Raw' else 's_')+f]
                    item['raw_'+f] = row['raw_'+f]
                if dest == 'zero':
                    item['gamma'] = 0.0
                items.append(item)
            free[dest, name, g] = items


def grid(items, fields):
    """Every row remains at the same Test / event position for every comparison."""
    ix = np.array([positions(r) for r in items])
    a = np.full((256, len(fields)), np.nan)
    a[ix] = [[r[k] for k in fields] for r in items]
    require(not np.isinf(a).any(), ('nonfinite event', items[0]['variant']))
    return a


def masks_for(v, masks):
    for (population, _, _), group in masks.items():
        if v == 'B' or (v == 'A') == (population == 'H2-8'):
            yield group


def comparison_data(items, alias):
    values = [p+k for p in ('', 's_', 'raw_') for k in (*METRICS, 'gamma')]
    support = [p+k+'_n' for p in ('', 's_', 'raw_') for k in OPTIONAL]
    common = [p+k for _, p in BASES for k in COMMON]
    counts = [p+k for _, p in BASES for k in SUPPORT]
    counts += [k+'_n' for k in common]
    x = grid(items, values + support + ([] if alias else common + counts))
    idx = {name: j for j, name in enumerate(values+support+common+counts)}
    if alias:
        # Only the scores are aliases. Do not manufacture joint-root statistics.
        x = np.pad(x, ((0, 0), (0, len(common)+len(counts))), constant_values=np.nan)
    mandatory = [idx[p+k] for p in ('', 's_', 'raw_') for k in METRICS if k not in OPTIONAL]
    used = [positions(r) for r in items]
    require(np.isfinite(x[used][:, mandatory]).all(), 'absent primary event score')
    for p in ('', 's_', 'raw_'):
        total = sum(x[used, idx[p+k]] for k in ('J', 'U', 'rejected'))
        require(np.max(np.abs(total - x[used, idx[p+'n_pred']])) < 1e-10,
                'event prediction decomposition')
    return x, idx, values+common, support+counts


def dose(rows_out, masks, labels, arr, idx):
    """Descriptive low vs high within the same Test. No new hypothesis family."""
    paired = np.column_stack([arr[:, idx[k]] - arr[:, idx['s_'+k]] for k in ('f1', 'loh')])
    for axis in AXES:
        gs = [masks['H2-8', st, axis] for st in ('low', 'high')]
        a, b = (m.tests(paired) for m in gs)
        overlap = np.isfinite(a).all(1) & np.isfinite(b).all(1)
        both = overlap.reshape(16, 2)
        a[~overlap], b[~overlap] = np.nan, np.nan
        row = dict(**labels, axis=axis, n_tests=int(overlap.sum()),
                   n_layouts=int(both.any(1).sum()), n_both=int(both.all(1).sum()))
        for k, mask in zip(('n_low', 'n_high'), gs):
            row[k] = int((mask.idx.reshape(32, 8)[overlap]).sum())
        for name, z in [('low', a), ('high', b), ('low_minus_high', a-b)]:
            means = avg(layouts(z))
            for k, t in zip(('f1', 'loh'), means):
                row[name+'_'+k] = scalar(t)
        rows_out.append(row)


def summarize_scores(free, meta, masks, output, family):
    aliases(free)
    for (v, m, g), items in sorted(free.items()):
        alias = v in ('zero', 'S') or m == 'Raw'
        label = dict(variant=v, gate=g, method=m)
        arr, idx, values, counts = comparison_data(items, alias)
        if v in ('A', 'B'):
            dose(output['dose_pairs'], masks, label, arr, idx)
        if v not in ('zero', 'S'):
            for r in sorted(items, key=positions):
                row = dict(**meta[positions(r)], **label)
                for k in ('f1', 'loh', 'mac', 'gamma'):
                    for prefix in ('', 's_', 'raw_'):
                        if not (k == 'gamma' and prefix == 'raw_'):
                            row[prefix+k] = r[prefix+k]
                output['test_pairs'].append(row)
        summary = output[{'A':'psd_tail', 'B':'psd_flat'}.get(v, 'psd_stress')]
        diffs = {'d_'+p+k: arr[:, idx[k]] - arr[:, idx[p+k]]
                 for _, p in BASES for k in (*METRICS, 'gamma')}
        for group in masks_for(v, masks):
            labels = dict(**label, **group.info)
            row = dict(**labels, source='V1_reuse' if alias else 'changed_PSD')
            stats = group.means(arr)
            for k in values:
                row[k] = scalar(stats[idx[k]])
            for k in counts:
                r = arr[group.idx, idx[k]]
                row[k] = int(r.sum()) if np.isfinite(r).all() else None
            row.update({k:scalar(x) for k, x in
                        zip(diffs, group.means(np.column_stack(list(diffs.values()))))})
            summary.append(row)
            ci_metrics = ['f1', 'loh']
            if group.stratum == 'all' and group.axis == 'all':
                ci_metrics.extend(['mac', 'J', 'U', 'rejected', 'phase', 'amp'])
            for base, p in BASES:
                for k in ci_metrics:
                    d = diffs['d_'+p+k]
                    ci, sample = interval(group, d, k)
                    mask = np.isfinite(d)
                    matched = group.means(np.where(mask[:, None], arr[:, [idx[k], idx[p+k]]], np.nan))
                    rec = dict(**labels, base=base, metric=k, candidate=scalar(matched[0]),
                               baseline=scalar(matched[1]), **ci,
                               sim_status='outside_family', sim_lo=None, sim_hi=None, sim_cutoff=None)
                    output['intervals'].append(rec)
                    if (v in ('A', 'B') and g == 3 and m == PRIMARY and base == 'S' and
                            k in ('f1', 'loh') and group.population == 'H2-8' and
                            group.stratum == 'all' and group.axis == 'all'):
                        require((v, k) not in family, ('duplicate contrast', v, k))
                        family[v, k] = rec, sample


def summarize_transitions(trans, masks, output):
    for (v, m, g, base, center), items in sorted(trans.items()):
        # These are role counts, not independent observations or bootstrap rows.
        a = grid(items, TRANS_FIELDS)
        valid = [positions(r) for r in items]
        require(np.isfinite(a[valid]).all() and (a[valid] >= 0).all(), 'transition counts')
        a = np.nan_to_num(a, nan=0).astype(np.int64)
        ix = {f:a[:, j] for j, f in enumerate(TRANS_FIELDS)}
        denom = ix['ref_instances']
        hit = ix['t20'] + ix['t21'] + ix['t22']
        old = ix['t02'] + ix['t12'] + ix['t22']
        require(np.array_equal(sum(ix[x] for x in TRANS), denom), 'transition sum')
        require(np.array_equal(hit+ix['unmatched_outside']+ix['unmatched_competition']+
                               ix['mac_rejected'], denom), 'unmatched root accounting')
        require((ix['rescued'] <= ix['raw_to_s_misses']).all(), 'restored opportunity count')
        rates = np.divide(np.column_stack((hit, old, hit-old))*100., denom[:, None],
                          out=np.full((256, 3), np.nan), where=denom[:, None] > 0)
        for group in masks_for(v, masks):
            desc = dict(variant=v, gate=g, method=m, **group.info, base=base, center=center)
            rec = dict(zip(TRANS_FIELDS, map(int, a[group.idx].sum(0))))
            n = rec['ref_instances']
            good = rec['t20'] + rec['t21'] + rec['t22']
            baseline = rec['t02'] + rec['t12'] + rec['t22']
            equal = group.means(rates)
            output['mode_transitions'].append(dict(
                **desc, **rec, pooled_hit_pct=100*good/n if n else None,
                pooled_base_hit_pct=100*baseline/n if n else None,
                pooled_delta_pp=100*(good-baseline)/n if n else None,
                valid_events=int((denom[group.idx] > 0).sum()),
                hit_pct=scalar(equal[0]), base_hit_pct=scalar(equal[1]), delta_pp=scalar(equal[2])))


def summarize_fixed(fixed, masks, output):
    fields = [k+'_'+s for k in FIXED for s in ('x', 'y', 'delta', 'n')]
    counts = ['common_ratios', 'x_ratios', 'y_ratios']
    idx = {f:i for i, f in enumerate(fields+counts)}
    for (v, m, base), items in sorted(fixed.items()):
        arr = grid(items, fields+counts)
        for group in masks_for(v, masks):
            rec = dict(variant=v, method=m, **group.info, base=base)
            point = group.means(arr)
            for k in FIXED:
                a = k+'_'
                rec[a+'x'] = scalar(point[idx[a+'x']])
                rec[a+'y'] = scalar(point[idx[a+'y']])
                ci, _ = interval(group, arr[:, idx[a+'delta']], k)
                for z in ('delta', 'lo', 'hi', 'draws', 'n_valid_events'):
                    rec[a+z] = ci[z]
                rec[a+'n'] = int(arr[group.idx, idx[a+'n']].sum())
            for name in counts:
                rec[name] = int(arr[group.idx, idx[name]].sum())
            output['fixed_poles'].append(rec)


def run():
    meta = metadata()
    masks = groups(meta)
    tables = {name:[] for name in OUTPUTS}
    force, transitions, fixed = event_tables()
    family = {}
    summarize_scores(force, meta, masks, tables, family)
    joint = simultaneous(family)
    summarize_transitions(transitions, masks, tables)
    summarize_fixed(fixed, masks, tables)
    counts = {name:len(vals) for name, vals in tables.items()}
    expected = dict(psd_tail=144, psd_flat=180, psd_stress=48, fixed_poles=78,
                    intervals=2112, mode_transitions=2940, dose_pairs=72, test_pairs=7808)
    require(counts == expected, ('reduction census', counts, expected))
    for name, data in tables.items():
        for row in data:
            require(all(not isinstance(v, (float, np.floating)) or math.isfinite(v)
                        for v in row.values()), ('nonfinite output',name))
        table(RUN/(name+'.csv'), data)
    return dict(rows=counts, sha256={name+'.csv':sha(RUN/(name+'.csv')) for name in tables},
                seed=SEED, draws=REPS, index_sha256=INDEX_HASH,
                index='default_rng integers(0,16,size=(4000,16),dtype=int64) row-major <i8',
                simultaneous=joint, partial_strata='descriptive only',
                aggregation='105 roles per event, then Test, available axes within layout, layouts')
