"""V1d historical phase attribution on V0c identities. No new fit or inference.

The historical unit is one Test, pooling all its valid single-hit ratios. Join
by event, fixed eight-hit reference index, and physical ratio. Decompose each
seed separately before averaging. These shared-reference results are distinct
from D431 and cannot decide the disjoint experiment.
"""
from __future__ import annotations
from collections import defaultdict
import gzip
import hashlib
import json
from itertools import product

from vcommon import (BOUNDARY, ETH, PIN, PLAN, RES, REVIEW, gate, read, require,
                     require_pass, rows, save, sha, table, work, write)
import numpy as np

EB = 'B2-TimeOnly+EB+Protect'
PAIRED = ('SC-Tune', 'B2-TimeOnly+Protect', EB)
METHODS = ('Wsingle', *(f'{m}-s{s}' for m in PAIRED for s in (0, 1)))
RATIOS = ('C/A', 'D/B', 'E/A', 'F/B')
STATES = ('absent', 'reject', 'hit')  # reference opportunity, not prediction
KEY = ('test', 'layout', 'spectrum', 'method')
SPECTRA = ('native', 'HetColor')
EPS = 1.e-8


def mean(values):
    seq = list(values)
    return float(np.mean(seq)) if seq else None


def minus(x, y):
    return None if x is None or y is None else x-y


def shape(z):
    return np.asarray(z['shape']) @ np.array([1., 1j])


def unpack(records, r, frozen, root):
    """One opportunity per reference and hit, and one row per valid ratio."""
    key = root
    by_ref, by_ratio, extra = {}, {}, []
    rejected_ratios = 0
    count = dict(J=0, U=0, rejected=0)
    for event in range(1, 9):
        rec = records[event]
        p = rec['pred']
        links = {lk['i']: lk for lk in rec['links']}
        used = {lk['k'] for lk in rec['links']}
        require(rec['reference_count'] == len(r) and len(links) == len(used)
                == len(rec['links']), (key, event, 'identity'))
        count['U'] += len(p)-len(used)
        for i, v in enumerate(r):
            lk = links.get(i)
            pid = lk['k'] if lk else None
            state = 'absent' if lk is None else 'hit' if lk['mac'] >= .8 else 'reject'
            alternatives = [j for j in sorted(range(len(p)), key=lambda j: abs(v['f']-p[j]['f']))
                            if j != pid and abs(v['f']-p[j]['f']) <= 2*100/2048]
            atom = dict(state=state, pred_id=pid, others=alternatives)
            by_ref[event, i] = atom
            if lk is None:
                continue
            if state == 'hit':
                count['J'] += 1
            else:
                count['rejected'] += 1
            w = p[pid]
            mac = lk['mac']
            angle = float(np.degrees(np.arccos(np.sqrt(np.clip(mac, 0., 1.)))))
            atom.update(mac=mac, angle=angle, df_pct=lk['df_pct'], dz_pct=lk['dz_pct'],
                        df_hz=abs(w['f']-v['f']), dz_pp=100*abs(w['z']-v['z']))
            a, b = shape(v), shape(w)
            for j in range(2, 6):
                q = j % 2
                if min(abs(a[j]), abs(a[q]), abs(b[j]), abs(b[q])) == 0:
                    rejected_ratios += 1
                    continue
                d = (b[j]/b[q]) / (a[j]/a[q])
                by_ratio[event, i, RATIOS[j-2]] = dict(
                    phase=float(abs(np.angle(d, deg=True))),
                    amp=float(abs(20*np.log10(abs(d)))),
                    strength=float(min(abs(a[j]), abs(a[q])) / np.max(abs(a))))
        for k in range(len(p)):
            if k not in used:
                extra.append((event, k))
    for name, total in count.items():
        require(total / 8 == float(frozen[name]), (key, name, total, frozen[name]))
    require(len(by_ratio) + rejected_ratios == 4*(count['J']+count['rejected']),
            (key, 'invalid ratios'))
    for name, data, field in (('phase_deg', by_ratio, 'phase'), ('amp_db', by_ratio, 'amp'),
                              ('mac', by_ref, 'mac')):
        avg = mean(v[field] for v in data.values() if field in v)
        require(avg is not None and abs(avg-float(frozen[name])) < EPS, (key, name, avg, frozen[name]))
    return by_ref, by_ratio, extra, rejected_ratios


def decomposition(row, candidate, raw, field, strength=0., ratio=None):
    label = field + (f'_ref{int(100*strength):02}' if strength else '')
    if ratio is not None:
        label += '_' + ratio[0]
    keys = lambda d: {k for k, item in d.items()
                      if item['strength'] >= strength and (ratio is None or k[2] == ratio)}
    x, y = keys(candidate), keys(raw)
    c = x & y
    avg = lambda d, inds: mean(d[k][field] for k in sorted(inds))
    xx, yy = avg(candidate, x), avg(raw, y)
    xc, yc = avg(candidate, c), avg(raw, c)
    total = minus(xx, yy)
    aligned = minus(xc, yc)
    comp_x = minus(xx, xc)
    comp_y = minus(yy, yc)
    mix = minus(comp_x, comp_y)
    residual = minus(minus(total, aligned), mix)
    require(residual is None or abs(residual) < EPS, (label, 'closure', residual))
    if field == 'phase':
        row.update({label+'_n_X': len(x), label+'_n_Y': len(y), label+'_n_Cpair': len(c)})
    row[label+'_X'] = xx
    row[label+'_Y'] = yy
    row[label+'_delta'] = total
    row[label+'_common_delta'] = aligned
    row[label+'_composition'] = mix
    if strength == 0 and ratio is None:
        row.update({label+'_X_C': xc, label+'_Y_C': yc, label+'_X_shift': comp_x,
                    label+'_Y_shift': comp_y, label+'_closure': residual,
                    label+'_delta_if_C': total if c else None,
                    label+'_X_only': avg(candidate, x-c), label+'_Y_only': avg(raw, y-c)})


def paired(candidate, raw):
    xc, xr, xu, xinvalid = candidate
    yc, yr, yu, yinvalid = raw
    require(set(xc) == set(yc), 'inconsistent historical references')
    all_refs = sorted(xc)
    row = dict(refs=len(xc), unpaired_pred_X=len(xu), unpaired_pred_Y=len(yu),
               invalid_ratio_X=xinvalid, invalid_ratio_Y=yinvalid)
    for y, x in product(STATES, repeat=2):
        row[f'raw_{y}_to_{x}'] = sum(yc[k]['state'] == y and xc[k]['state'] == x for k in all_refs)
    require(sum(v for k,v in row.items() if k.startswith('raw_')) == len(xc), 'transition count')
    pairs = [k for k in all_refs if 'mac' in yc[k] and 'mac' in xc[k]]
    hits = [k for k in pairs if xc[k]['state'] == yc[k]['state'] == 'hit']
    row.update(Cpair_modes=len(pairs), Chit_modes=len(hits),
               raw_hit_modes=sum(yc[k]['state']=='hit' for k in all_refs),
               competing_X=sum(bool(xc[k]['others']) for k in all_refs),
               competing_Y=sum(bool(yc[k]['others']) for k in all_refs))
    row['Chit_support'] = len(hits)/row['raw_hit_modes'] if row['raw_hit_modes'] else None
    for field in ('mac', 'angle', 'df_pct', 'df_hz', 'dz_pct', 'dz_pp'):
        for name, subset in [('Cpair', pairs), ('Chit', hits)]:
            row[name+'_'+field+'_delta'] = mean(xc[k][field] - yc[k][field] for k in subset)
    intersection = sorted(set(xr) & set(yr))
    row['Cpair_ratio_support'] = len(intersection) / len(yr) if yr else None
    for field in ('phase', 'amp'):
        for t in (0., .01, .05):
            decomposition(row, xr, yr, field, t)
        for ratio in RATIOS:
            decomposition(row, xr, yr, field, ratio=ratio)
        for x,y in product(('hit', 'reject'), repeat=2):
            selected = [k for k in intersection if
                        xc[k[:2]]['state'] == x and yc[k[:2]]['state'] == y]
            label = f'{field}_raw_{y}_to_{x}'
            row[label+'_ratio_count'] = len(selected)
            row[label+'_delta'] = mean(xr[k][field]-yr[k][field] for k in selected)
    return row


def recover(folder, name, expected, spec, test):
    path = folder / name
    require(sha(path) == expected, ('historical ledger', name))
    pool = defaultdict(dict)
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        for line in stream:
            v = json.loads(line)
            require(v['test'] == test, 'ledger test mismatch')
            if v['gate'] != 3 or v['offset'] or v['K'] != 1 or v['spectrum'] != spec:
                continue
            if v['db'] != (0 if spec == 'native' else 5):
                continue
            event, = v['hits']
            m = pool[v['method']]
            require(event not in m, ('duplicate event', event, v['method']))
            m[event] = v
    require(set(pool) == {'Raw', *METHODS} and all(set(u) == set(range(1, 9))
            for u in pool.values()), (test, spec, 'incomplete historical panel'))
    return pool


def emit_atoms(folder, test, batch):
    # The referenced predictions include all unmatched roots in V0c's ledger.
    name = f'legacy_phase_{test}.jsonl.gz'
    data = (''.join(json.dumps(x, allow_nan=False, separators=(',', ':')) + '\n'
                    for x in batch)).encode()
    write(folder / name, gzip.compress(data, compresslevel=3, mtime=0))
    return dict(file=name, rows=len(batch), sha256=sha(folder / name))


def compact(grouped, cols):
    idx = np.random.default_rng(298021).integers(16, size=(4000, 16))
    output = []
    for (spec, method), records in sorted(grouped.items()):
        layout = defaultdict(list)
        for r in records:
            layout[r['layout']].append(r)
        require(len(records) == 32 and len(layout) == 16 and
                all(len(u) == 2 for u in layout.values()), 'layout')
        for k in cols:
            sample = [v[k] for v in records if v[k] is not None]
            values = [mean(r[k] for r in layout[l]) for l in sorted(layout)
                      if all(r[k] is not None for r in layout[l])]
            point = mean(sample)
            lo = hi = None
            if len(values) == 16:
                arr = np.array(values)
                lo, hi = np.quantile(arr[idx].mean(axis=1), [.025, .975])
            output.append(dict(spectrum=spec, method=method, statistic=k, eligible_tests=len(sample),
                               complete_layouts=len(values), observed_mean=point, lo=lo, hi=hi))
    return output, hashlib.sha256(idx.astype('<i8').tobytes()).hexdigest()


def main():
    cert = require_pass(RES / 'eth_v0c.json')
    require_pass(RES / 'gate_V1_0.json')
    folder = work() / 'replay'
    require(sha(folder/'index.json') == cert['archive']['sha256'], 'replay index')
    index = read(folder/'index.json')
    digest = {v['name']: v['sha256'] for v in index['files']}
    r8 = read(ETH/'results'/'ref_modal_audit.json')['groups']
    layouts = {int(g['test']):g['layout'] for g in rows(PLAN/'design'/'eth_layouts.csv')}
    frozen = {(int(x['test']), x['spectrum'], x['method']): x
              for x in rows(REVIEW/'results'/'eth_gate3_tests.csv')
              if x['K']=='1' and (x['spectrum'],x['db']) in {('native','0'),('HetColor','5')}}
    merged = []
    atomic = []
    grouped = defaultdict(list)
    folder_out = work() / 'legacy_phase'
    for test in range(1, 33):
        r = r8[str(test)]['reference']
        batch = []
        for spec, stage in zip(SPECTRA, ('native','stress')):
            name = f'{stage}_{test}.modes.jsonl.gz'
            saved = recover(folder, name, digest[name], spec, test)
            sample = {}
            for method, rec in sorted(saved.items()):
                key = (test, spec, method)
                data = unpack(rec, r, frozen[key], key)
                refs, ratios, extra, invalid = data
                batch.append(dict(test=test, spectrum=spec, method=method,
                    refs=[dict(event=e, ref_id=i, **z) for (e, i), z in refs.items()],
                    ratios=[dict(event=e, ref_id=i, channel_ratio=j, **z)
                            for (e,i,j), z in ratios.items()],
                    unpaired_predictions=extra, invalid_ratios=invalid))
                sample[method] = data
            values = {m: paired(sample[m], sample['Raw']) for m in METHODS}
            for name in PAIRED:
                a, b = values[name+'-s0'], values[name+'-s1']
                values[name] = {k: None if a[k] is None or b[k] is None else (a[k]+b[k])/2
                                for k in a}
            for m, stats in values.items():
                out = dict(test=test, layout=layouts[test], spectrum=spec, method=m, **stats)
                merged.append(out)
                grouped[spec,m].append(out)
        atomic.append(emit_atoms(folder_out, test, batch))
    require(len(merged) == 640 and len(grouped) == 20, 'historical panel size')
    summary, idx_hash = compact(grouped, [k for k in merged[0] if k not in KEY])
    overview = {}
    for spec in SPECTRA:
        subset = [r for r in summary if r['spectrum'] == spec and r['method'] == EB]
        overview[spec] = {r['statistic']: r['observed_mean'] for r in subset}
    table(RES/'legacy_phase.csv', merged)
    table(RES/'legacy_phase_summary.csv', summary)
    save(RES/'legacy_phase.json', dict(**BOUNDARY, plan=PIN, passed=True,
         baseline='Raw', candidate=EB, reference='Stage B overlapping original 8 hits',
         gate=3, K=1, noise_seed=20261230, db={'native':0,'HetColor':5},
         mean_of_two_separate_seed_decompositions=overview,
         method='Within Test, pool (event, ref_id, channel_ratio) before each mean. '
                'X is candidate, Y is Raw. Composition = X_shift - Y_shift. '
                'Reported deltas are X-Y. All ratios include MAC rejections. '
                'Lengths and transitions in averaged rows are means per seed. '
                'Empty sets stay missing. No new inference, fitting or tuning.',
         seed_mean_requires_both=True, complete_test_pairs_per_layout=2,
         bootstrap=dict(seed=298021, draws=4000, clusters=16, indices_le_i64=idx_hash,
                        rule='2.5% / 97.5% only with both axes in all layouts'),
         means='At most 32 Test means. Missing counts and 16-layout CIs in legacy_phase_summary.csv.',
         external=dict(directory='legacy_phase', test_ledgers=atomic,
                       schema='Per test, exposure and method. event is one-based. ref_id and '
                              'pred_id are zero-based. others lists competing predictions in '
                              'the frequency tolerance. Entries in unpaired_predictions are '
                              '[event, pred_id]. Predicted shapes are in replay/.')))
    view = overview['HetColor']
    print('Old 5 dB HetColor pooled within Test', {k:view[k] for k in
          ('phase_Y','phase_X','phase_delta','phase_common_delta','phase_composition','phase_closure')})


if __name__ == '__main__':
    gate('V1d legacy phase', main)
