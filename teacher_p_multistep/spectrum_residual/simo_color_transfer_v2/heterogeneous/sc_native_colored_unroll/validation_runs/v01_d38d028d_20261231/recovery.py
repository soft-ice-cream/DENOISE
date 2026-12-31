"""V1e. Same-hit changes/reconstruction and repeatability from sealed fits only.

python -B recovery.py 6
No network, data loader, root search, LSFD, or fit selection is invoked.
"""
from __future__ import annotations

from itertools import combinations
import sys
from vcommon import (BOUNDARY, PIN, RES, gate, read, require, require_pass,
                     save, sha, table, work)
from d431 import (A4, ARMS, FIT, FIT_ARMS, IA, IS, IT, INPUTS, LAYOUTS, NONOVERLAP,
                  PAIR, R4, REST, SEEDS, TESTS, assemble, event_key, fit_id, packed,
                  pool_map, seal_shard, stamp, verified)
import numpy as np
import eth_ref_check as ref
from geometry import modes
import references

CHANNELS = tuple('ABCDEF')
MASKS = ('band', 'peak', 'bg', 'band01', 'peak01', 'bg01')
GATES = (3, 4)
FIELDS = ('h1', 'fit3', 'fit4')
A, F = np.nonzero(NONOVERLAP)
POSITION = np.full((len(A4), len(FIT)), -1, dtype=int)
POSITION[A, F] = np.arange(len(A))
RAW = np.array([fit_id('Raw', hits) for _, hits in FIT])
PAIRS4 = tuple(combinations(range(4), 2))
SOURCES = ('recovery.py', 'geometry.py', 'references.py')


def design_indices():
    # Reuse the actual D431 edges. The score is held-hit invariant; a missing
    # denominator still has to propagate through the six-edge fold means.
    ids = [[fit_id(m, (s,)) for s in IS] for m in ARMS]
    ids.append([fit_id('Raw', PAIR[t]) for t in IT])
    edges = POSITION[IA, np.array(ids)].reshape(len(FIT_ARMS), 280, 6)
    require((edges >= 0).all() and len(np.unique(edges)) == len(A) == 4340,
            'reference and fit share an event')
    # Each R4 has four singletons/arm, plus exactly three complementary
    # partitions of the remaining four events for Raw. Pad the two-hit slots.
    groups, method_id = [], []
    for a, rest in enumerate(REST):
        seen = []
        for m, name in enumerate(ARMS):
            singles = [POSITION[a, fit_id(name, (j,))] for j in rest]
            groups.append(singles)
            method_id.append(m)
            seen.extend(singles)
        for j in rest[1:]:
            left = (rest[0], j)
            right = tuple(h for h in rest if h not in left)
            twins = [POSITION[a, fit_id('Raw', t)] for t in (left, right)]
            groups.append(twins + [-1, -1])
            method_id.append(len(ARMS))
            seen.extend(twins)
        require(sorted(seen) == list(np.flatnonzero(A == a)), ('partition', a))
    return edges, np.array(groups), np.array(method_id)


EDGES, GROUP, METHOD = design_indices()
GROUP_A = A[GROUP[:, 0]]


def finite_mean(x, axis=None):
    """An empty support is a missing value; NaN is internal to numeric arrays."""
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    n = ok.sum(axis=axis)
    return np.divide(np.where(ok, x, 0.).sum(axis=axis), n,
                     out=np.full(np.shape(n), np.nan), where=n > 0)


def number(x):
    require(not np.isinf(x), 'infinite statistic')
    return float(x) if np.isfinite(x) else None


def folded(x):
    """Input [disjoint fit, ...] to [arm, ...]. Also return valid folds."""
    result, count = [], []
    for idx in EDGES:
        per_fold = finite_mean(x[idx], 1)
        result.append(finite_mean(per_fold, 0))
        count.append(np.isfinite(per_fold).sum(0))
    return np.array(result), np.array(count)


def labels(test, s, m):
    return dict(test=test, layout=LAYOUTS[test]['layout'], exposure=INPUTS[s],
                method=FIT_ARMS[m] if m < len(ARMS) else 'Raw',
                K=1 if m < len(ARMS) else 2)


def check_fit(z, preds):
    freq = np.fft.rfftfreq(2048, 1./ref.FS)
    freq = freq[(freq >= .8) & (freq <= 20.)]
    nf = len(freq)
    shapes = dict(H=(140,6,nf), native=(140,6,nf), fit=(2,140,6,nf),
                  power=(140,nf), wave=(140,6), front=(140,6))
    require(np.array_equal(z['f'], freq), 'f is not the frozen short-window grid')
    for name, size in shapes.items():
        arr = z[name]
        require(arr.shape == size and not np.isinf(arr).any(), (name, size, arr.shape))
        if name not in ('wave', 'front'):
            require(np.isfinite(arr).all(), ('nonfinite', name))
    require(np.min(z['power']) >= 0 and np.min(z['power'].max(1)) > 0,
            'zero force spectrum')
    require(len(preds) == 2 and all(len(p) == 140 for p in preds), 'fit inventory')
    require(np.array_equal(z['power'][RAW], z['power']) and
            np.array_equal(z['native'][RAW], z['native']), 'same-hit input mismatch')


def spectral_errors(z, refs, native):
    """Relative norms first (six channels and Frobenius), pooling afterwards."""
    f, power = z['f'], z['power']
    near = np.array([np.any(abs(f[None, :]-np.array([m['f'] for m in r])[:, None])
                            <= 2*ref.DF, axis=0) for r in refs])
    mask = np.stack([np.ones_like(near), near, ~near]).astype(float)
    all_bins = np.ones_like(power, dtype=bool)
    strong = power >= .01*power.max(1, keepdims=True)
    x = np.concatenate([z['H'][None], z['fit']])
    if native:
        # Native changes are relative to the same measured record. Even the
        # fitted change is against Raw's fitted FRF, never treated as truth.
        y = np.concatenate([z['native'][None], z['fit'][:, RAW]])
    else:
        y = np.broadcast_to(z['native'], x.shape)

    def project(energy, support):
        # [field, fit, channel, bin] -> [disjoint pair, region, field, channel]
        t = (energy * support[None, :, None, :]).reshape(-1, f.size) @ mask.reshape(-1, f.size).T
        t = t.reshape(len(FIELDS), len(FIT), 6, 3, len(A4))
        u = t.transpose(4, 1, 3, 0, 2)[A, F]
        return np.concatenate([u, u.sum(-1, keepdims=True)], axis=-1)

    num, den = abs(x-y)**2, abs(y)**2
    ratios, sizes = [], []
    for support in (all_bins, strong):
        n, d = project(num, support), project(den, support)
        require(np.isfinite(n).all() and np.isfinite(d).all(), 'nonfinite band energy')
        ratios.append(np.sqrt(np.divide(n, d, out=np.full_like(n, np.nan), where=d > 0)))
        sizes.append((support.astype(float) @ mask.reshape(-1, f.size).T)
                     .reshape(len(FIT), 3, len(A4)).transpose(2, 0, 1)[A, F])
    bins = np.concatenate(sizes, 1).astype(np.int16)
    require(np.array_equal(bins[:, 0::3], bins[:, 1::3]+bins[:, 2::3]) and
            (bins[:, 0] == f.size).all() and (bins[:, 3] > 0).all(), 'mask coverage')
    return np.concatenate(ratios, 1), bins, near, strong


def reconstruction(test, s, z, refs):
    err, bins, near, strong = spectral_errors(z, refs, s == 0)
    # Per-channel ratios averaged after each normalization, never after
    # combining powers. Index 6 is the matrix Frobenius relative error.
    vals = np.stack([err[..., 6], finite_mean(err[..., :6], -1)], axis=-1)
    summary, count = folded(vals)
    wave, counts = folded(np.stack([z['wave'][F], z['front'][F]], 1))
    support = np.column_stack([bins, (z['power'][F] > 0).sum(-1),
                               ((z['power'] * strong).sum(-1)/z['power'].sum(-1))[F]])
    sizes, _ = folded(support)
    rec = {k: [] for k in ('reconstruction', 'reconstruction_gate4', 'reconstruction_channels')}
    for m in range(len(FIT_ARMS)):
        head = labels(test, s, m)
        head['target'] = 'native_change' if s == 0 else 'same_hit_recovery'
        channel = dict(head, **{f'bins_{key}': float(sizes[m, j])
                                for j, key in enumerate(MASKS)})
        channel.update(positive_force_bins=float(sizes[m, -2]), force01_power=float(sizes[m, -1]))
        for j, tag in enumerate(('wave', 'front')):
            for c, key in enumerate(CHANNELS):
                channel[f'{tag}_{key}'] = number(wave[m, j, c])
        rec['reconstruction_channels'].append(channel)
        for g, title in enumerate(('reconstruction', 'reconstruction_gate4')):
            row = dict(head, gate=GATES[g])
            fields = ((0, 'h1'), (1, 'fit')) if g == 0 else ((2, 'fit'),)
            if g == 0:
                row.update(wave=number(finite_mean(wave[m, 0])), front=number(finite_mean(wave[m, 1])))
            for field, tag in fields:
                for j, region in enumerate(MASKS):
                    for u, stat in enumerate(('fro', 'ch')):
                        row[f'{tag}_{region}_{stat}'] = number(summary[m, j, field, u])
            row['min_valid_folds'] = int(min(count[m, :, field].min() for field, _ in fields))
            rec[title].append(row)
    data = dict(spectral=err, bin_counts=bins, peak_mask=near, force01=strong,
                valid_folds=count, wave=z['wave'], front=z['front'], waveform_folds=counts)
    return rec, data


def q10(matrix):
    """Group-wise P10, same linear interpolation as numpy.quantile."""
    x = np.sort(matrix.reshape(len(matrix), -1), axis=1)
    n = np.isfinite(x).sum(1)
    pos = .1*np.maximum(n-1, 0)
    lo, hi = np.floor(pos).astype(int), np.ceil(pos).astype(int)
    row = np.arange(len(x))
    return x[row, lo] + (x[row, hi] - x[row, lo])*(pos-lo)


def dispersion(values, hit, hits):
    mu = np.where(hit, values, 0.).sum(1)/np.maximum(hits, 1)
    ss = np.where(hit, values - mu[:, None, :], 0.)**2
    return np.where(hits >= 2, np.sqrt(ss.sum(1)/np.maximum(hits-1, 1)), np.nan)


def one_gate(refs, p):
    """Compare, but never refit, each allowed disjoint pair once per gate."""
    counts = np.array(list(map(len, refs)))
    nr = int(counts.max())
    require(nr > 0, 'all R4 references empty')
    width = max(map(len, p)) + 1     # 0 sentinel, looked up as pred_id + 1
    f = np.zeros((len(p), width))
    z = np.zeros_like(f)
    phi = np.zeros(f.shape+(6,), dtype=complex)
    for t, arr in enumerate(p):
        for k,u in enumerate(arr,1):
            f[t,k], z[t,k], phi[t,k] = u['f'], u['z'], u['shape']
    require(all(np.isfinite(x).all() for x in (f, z, phi)), 'invalid candidate modes')
    pid = np.full((len(A), nr), -1, dtype=np.int16)
    mac = np.full(pid.shape, np.nan)
    for j,(a,t) in enumerate(zip(A,F)):
        for v in ref.compare(refs[a], p[t]):
            pid[j, v['i']] = v['k']
            mac[j, v['i']] = v['mac']
    require(np.array_equal(np.isfinite(mac), pid >= 0), 'nonfinite paired MAC')
    ix = np.maximum(GROUP, 0)
    valid = GROUP >= 0
    group_mac = np.where(valid[...,None], mac[ix], np.nan)
    hit = group_mac >= .8
    hits = hit.sum(axis=1)
    usable = np.arange(nr)[None,:] < counts[GROUP_A,None]
    n = valid.sum(1, keepdims=True)
    require((hits <= n).all() and not hits[~usable].any(), 'invalid repeated match count')
    lookup = (F[:,None], pid + 1)
    sd_f = dispersion(f[lookup][ix], hit, hits)
    sd_z = dispersion(z[lookup][ix], hit, hits)*100.
    anchor = np.zeros((2,len(refs),nr))
    for a, group in enumerate(refs):
        for j, mode in enumerate(group):
            anchor[:,a,j] = (mode['f'],mode['z'])
    f0, z0 = anchor[:,GROUP_A,:]
    rel_f = np.divide(100.*sd_f, f0, out=np.full_like(sd_f,np.nan), where=f0>0)
    rel_z = np.divide(sd_z, z0, out=np.full_like(sd_z,np.nan), where=z0>0)
    # Same formula as ref.mac applied to the two prediction shapes. Eligibility
    # itself always uses frozen ref.compare, including its original MAC.
    shapes = phi[lookup]
    cross = np.full((len(GROUP), len(PAIRS4), nr), np.nan)
    for k,(a,b) in enumerate(PAIRS4):
        u,v = shapes[ix[:,a]], shapes[ix[:,b]]
        dot = (u.conj()*v).sum(-1)
        norm = (u.conj()*u).real.sum(-1)*(v.conj()*v).real.sum(-1)
        score = np.minimum(1., abs(dot)**2/np.maximum(1.e-30, norm))
        cross[:,k] = np.where(hit[:,a] & hit[:,b], score, np.nan)
    twins = hits * (hits-1) // 2
    require(np.array_equal(np.isfinite(cross).sum(1), twins) and
            np.array_equal(np.isfinite(sd_z), hits >= 2) and
            np.array_equal(np.isfinite(sd_f), hits >= 2), 'repeat support')
    eligible = usable.sum(1)
    both = twins.sum(1)
    def pct(a,b):
        return np.divide(100.*a, b, out=np.full(len(a), np.nan), where=b>0)
    metrics = dict(
        hit_pct=pct(hits.sum(1), eligible*n[:,0]),
        repeat_ge2_pct=pct((hits>=2).sum(1), eligible),
        pair_repeat_pct=pct(both, eligible*n[:,0]*(n[:,0]-1)//2),
        repeat_given_hit_pct=pct(2*both, hits.sum(1)*(n[:,0]-1)),
        freq_sd_hz=finite_mean(sd_f, 1), freq_sd_bins=finite_mean(sd_f/ref.DF, 1),
        freq_sd_pct=finite_mean(rel_f, 1), zeta_sd_pp=finite_mean(sd_z, 1),
        zeta_sd_pct=finite_mean(rel_z, 1),
        ref_mac_p10=q10(group_mac), repeat_mac_p10=q10(cross))
    tab = []
    for m in range(len(FIT_ARMS)):
        chosen = METHOD == m
        d = dict(partitions_per_A=3 if m == len(ARMS) else 1,
                 fits_per_partition=2 if m == len(ARMS) else 4,
                 mode_groups=int(eligible[chosen].sum()),
                 mode_groups_ge2=int((hits[chosen]>=2).sum()),
                 mode_groups_lt2=int(((hits[chosen]<2)&usable[chosen]).sum()),
                 matched_hit_pairs=int(both[chosen].sum()),
                 paired_modes=int(np.isfinite(group_mac[chosen]).sum()),
                 hit_modes=int(hits[chosen].sum()),
                 groups_with_repeats=int((both[chosen]>0).sum()))
        require(d['mode_groups'] == d['mode_groups_ge2'] + d['mode_groups_lt2'],
                'missing repeat denominator')
        for key, v in metrics.items():
            per_A = finite_mean(v[chosen].reshape(len(A4), -1), 1)
            d[key] = number(finite_mean(per_A))
            if key in ('repeat_ge2_pct','repeat_given_hit_pct','ref_mac_p10','repeat_mac_p10'):
                d['n_A_'+key] = int(np.isfinite(per_A).sum())
        tab.append(d)
    return tab, dict(pred_id=pid, ref_mac=mac, n_hits=hits.astype(np.int8),
                     freq_sd_hz=sd_f, zeta_sd_pp=sd_z, pair_mac=cross)


def stability(test, s, refs, preds):
    tables, data = {}, []
    for g, title in enumerate(('stability', 'stability_gate4')):
        stats, records = one_gate(refs, [modes(q) for q in preds[g]])
        tables[title] = [dict(**labels(test,s,m), gate=GATES[g], **d)
                         for m,d in enumerate(stats)]
        data.append(records)
    return tables, {k:np.stack([v[k] for v in data]) for k in data[0]}


def folder():
    return work()/'recovery'


def key_for(i,s):
    return f'T{i:02}_{INPUTS[s]}'


def worker(job):
    i, s, version, inp, fits_version, ref_rec, ref_version = job
    key = key_for(i,s)
    cache = work()/'fits'
    ref_key = references.rkey(i,0)
    require(sha(cache/(key+'.index.json')) == inp, (key, 'fit index changed'))
    verified(cache, key, fits_version)
    require(verified(references.folder(), ref_key, ref_version) == ref_rec,
            (key, 'reference index changed'))
    if (folder()/(key+'.index.json')).is_file():
        return verified(folder(), key, version)
    ref.CALLS.clear()
    source = references.load(i,0)
    require([r['A'] for r in source] == list(map(event_key,A4)), 'reference order')
    refs = [modes(r['modes']) for r in source]
    preds = read(cache/(key+'.json'))
    with np.load(cache/(key+'.npz'), allow_pickle=False) as data:
        z = {k:data[k] for k in ('f','H','native','fit','power','wave','front')}
    check_fit(z, preds)
    rec, detail = reconstruction(i,s,z,refs)
    repeat, more = stability(i,s,refs,preds)
    require(not ref.CALLS, 'unexpected extra fit')
    tally = dict(mode_links=int(np.isfinite(more['ref_mac']).sum()),
                 missing_spectral_cells=int(np.isnan(detail['spectral']).sum()),
                 missing_waveform_cells=int(sum(np.isnan(z[k]).sum() for k in ('wave','front'))),
                 missing_folds=int((280-detail['valid_folds']).sum()),
                 missing_repeats=int(np.isnan(more['freq_sd_hz']).sum()))
    # Padded reference IDs are not missed opportunities.
    size = np.array(list(map(len, refs)), dtype=np.int16)
    tally['missing_repeats'] -= 2*int((size.max()-size[GROUP_A]).sum())
    p = folder()/(key+'.npz')
    r = folder()/(key+'.json')
    packed(p, reference_count=size, **detail, **more)
    save(r, {**rec, **repeat})
    return seal_shard(folder(), key, version, [p, r], tally)


def summaries(tables):
    """Descriptive paired changes against the same-K Raw, never a V1 decision."""
    layouts = sorted({LAYOUTS[i]['layout'] for i in TESTS})
    bank = np.array([[i-1 for i in TESTS if LAYOUTS[i]['layout'] == key]
                     for key in layouts])
    require(bank.shape == (16,2), 'layout counts')
    draws = np.random.default_rng(298021).integers(16, size=(4000,16))
    weights = np.stack([np.bincount(d, minlength=16) for d in draws])/16.
    stability_fields = ['hit_pct','repeat_ge2_pct','pair_repeat_pct','repeat_given_hit_pct',
                        'freq_sd_hz','freq_sd_bins','freq_sd_pct','zeta_sd_pp','zeta_sd_pct',
                        'ref_mac_p10','repeat_mac_p10']
    output = []
    for name, data in tables.items():
        if name == 'reconstruction_channels':
            continue
        fields = (stability_fields if name.startswith('stability') else
                  [k for k in data[0] if k.startswith(('h1_', 'fit_')) or k in ('wave', 'front')])
        vals = np.array([[r[k] for k in fields] for r in data], float)
        vals = vals.reshape(len(TESTS), len(INPUTS), len(FIT_ARMS), len(fields))
        gate_number = 4 if name.endswith('_gate4') else 3
        for case, ids in [('native',[0]), ('history',[1]), ('fresh4_mean',[2,3,4,5])]:
            # Propagate a missing seed or exposure. Never replace it by another.
            x = vals[:,ids].mean(1)
            by_name = {k:x[:,m] for m,k in enumerate(FIT_ARMS)}
            for k in ('SC-Tune','B00','B01','B10','B11'):
                by_name[k+'.mean'] = (by_name[k+'.s0'] + by_name[k+'.s1'])/2
            for arm, score in by_name.items():
                baseline = by_name['Raw2' if arm=='Raw2' else 'Raw']
                gap = score - baseline
                ok = np.isfinite(gap)
                layout = gap[bank].mean(1)
                boot = weights @ layout
                for c,key in enumerate(fields):
                    good = ok[:,c]
                    all_valid = bool(good.all())
                    low, high = np.quantile(boot[:,c], [.025,.975]) if all_valid else (None,None)
                    output.append(dict(exposure=case, method='Raw' if arm=='Raw2' else arm,
                        K=2 if arm=='Raw2' else 1, gate=gate_number, metric=key,
                        valid_tests=int(good.sum()), layouts=int(np.isfinite(layout[:,c]).sum()),
                        candidate=number(finite_mean(score[good,c])),
                        raw_same_K=number(finite_mean(baseline[good,c])),
                        delta=number(finite_mean(gap[good,c])), lo=low, hi=high))
    return output


def main():
    check = require_pass(RES/'gate_V1_0.json')
    fit = require_pass(RES/'fits.json')
    require(len(sys.argv) <= 2, 'recovery.py [workers]')
    workers = int(sys.argv[1]) if len(sys.argv)==2 else 6
    require(1 <= workers <= 16, ('workers',workers))
    h = references.folder()/'manifest.json'
    require(sha(h) == check['manifest'], 'reference manifest')
    ref_all = read(h)
    by_ref = {r['key']:r for r in ref_all}
    require(len(by_ref)==len(ref_all)==64, 'duplicate or missing reference shard')
    sources = {name:sha(RES/name) for name in ('fits.json','gate_V1_0.json')}
    require(fit['prerequisites']['gate_V1_0'] == sources['gate_V1_0.json'] and
            fit['order'] == [[name,[j+1 for j in ids]] for name,ids in FIT] and
            tuple(fit['gates']) == GATES and tuple(fit['streams']) == SEEDS and
            tuple(fit['exposure_order']) == INPUTS and fit['pLSCF'] == 26880 and
            fit['LSFD'] == 53760, 'candidate/reference provenance or fit order')
    version = stamp('V1e-recovery', sources, SOURCES)
    cases = [(i,s) for i in TESTS for s in range(len(INPUTS))]
    keys = [key_for(i,s) for i,s in cases]
    require(len(keys) == 192 and set(keys) == set(fit['manifest']), 'fit manifest keys')
    have = {p.name.removesuffix('.index.json') for p in folder().glob('*.index.json')}
    require(have.issubset(keys), ('unexpected recovery keys', sorted(have-set(keys))))
    jobs = [(i,s,version,fit['manifest'][key_for(i,s)],fit['version'],
             by_ref[references.rkey(i,0)], check['version']) for i,s in cases]
    records = assemble(pool_map(worker, jobs, workers, 'V1e', progress=8), keys, version)
    names = ('reconstruction','reconstruction_channels','reconstruction_gate4',
             'stability','stability_gate4')
    tables = {name:[] for name in names}
    for (i,s), key, rec in zip(cases,keys,records,strict=True):
        require(rec == verified(folder(),key,version), ('corrupt V1e output', key))
        results = read(folder()/(key+'.json'))
        require(set(results) == set(names), 'statistic inventory')
        for name, group in results.items():
            require(len(group)==len(FIT_ARMS), (name,key))
            for m,r in enumerate(group):
                require(all(r[k] == v for k,v in labels(i,s,m).items()), ('row key',name,key,m))
            tables[name].extend(group)
    tables['recovery_summary'] = summaries(tables)
    tables_info = {}
    for name,data in tables.items():
        dest = RES/(name+'.csv')
        table(dest, data)
        tables_info[dest.name] = dict(rows=len(data), sha256=sha(dest))
    packed(folder()/'design.npz', reference=A, fit_id=F, folds=EDGES,
           groups=GROUP, group_method=METHOD, group_ref=GROUP_A,
           hit_pairs=np.array(PAIRS4), fit_names=np.array([m for m,_ in FIT]),
           fit_hits=np.array([event_key(h) for _,h in FIT]),
           reference_hits=np.array(list(map(event_key,A4))))
    save(folder()/'manifest.json', records)
    sums = {name:sum(rec['details'][name] for rec in records) for name in records[0]['details']}
    doc = dict(**BOUNDARY, passed=True, plan=PIN, version=version, sources=sources, tables=tables_info,
        model_calls=0, pLSCF=0, LSFD=0, reference=R4[0], gates=GATES,
        input_seeds=dict(zip(INPUTS,SEEDS)), pairs_per_shard=len(A), shards=len(records),
        n_disjoint_scores=len(keys)*len(A)*len(GATES), counts=sums,
        primary_key='test, exposure, method, K; gate=3 and gate=4 stored separately',
        native='Changes only. Same native hit versus Raw. For fit compare to Raw fitted FRF of '
               'same gate and same hit set. No native clean target. LOH kept in main scoring.',
        added='All relative errors against the pre-addition record for the candidate hit set. '
              'H1 and both fits are compared to the same native H1 (not to a modal fit).',
        units=dict(wave='relative L2, 2048 samples', front='relative L2, first 50 samples',
            fro='relative complex matrix Frobenius norm', ch='mean of individual channel '
            'relative L2 ratios', freq_sd_hz='sample SD Hz', zeta_sd_pp='sample SD x 100',
            bins='mean number of RFFT bins', force01_power='fraction of band force power retained',
            mac='0 to 1', pct='percentage, paired differences in pp',
            sd_pct='100 x sample SD divided by the frequency or damping of the same R4 mode',
            freq_sd_bins='sample SD divided by the 100/2048 Hz short-bin spacing'),
        masks='band uses 0.8-20 Hz; peak is union |f-f_ref| <= 2*100/2048 Hz; bg is its '
              'complement; suffix 01 additionally requires subset force power >= 1% of its '
              'band maximum. Raw and candidate use the identical same-hit force.',
        weights='Same-hit reconstruction averages six nested edges within each of 280 D431 '
                'folds, then folds. Channels and hits equally weighted. Gate-independent '
                'wave, front and H1 occur once in reconstruction.csv. Stability averages '
                'eligible modes within each repeat set, then partitions within A, then 70 A.',
        repeat='A mode opportunity is one reference ID within a fixed A and partition. Each '
               'method has four singleton fits. Only Raw also has three distinct partitions '
               'of the remaining four hits into two disjoint pairs. repeat_ge2_pct counts '
               'opportunities hit at least twice. pair_repeat_pct counts distinct fit pairs '
               'both hitting the same reference, divided by all possible mode/fit pairs. '
               'repeat_given_hit_pct conditions on the first hit over ordered fit pairs. '
               'Frequency and damping sample SD and inter-fit repeat_mac_p10 require two hits. '
               'ref_mac_p10 is the separate P10 against R4 including MAC rejects. P10 pooled '
               'within one partition. No replacement of missing modes.',
        missing='Empty CSV fields are NA. Empty masks and zero denominators stay NA. '
                'NPZ uses NaN on missing channels or metrics and -1 on absent IDs. '
                'Shards record valid fold counts, raw supports and per-mode sample sizes.',
        summary='Descriptive candidate minus Raw of the same K. Test means require all '
                 'four fresh inputs and, on .mean rows, both seeds. Stability seed means '
                 'average two descriptive Test summaries and do not imply identical hit sets. 16 paired layout '
                'clusters, seed 298021, 4000 draws. 95% CIs require both axes everywhere. '
                'No cross-K or non-inferiority claim from this table.',
        external=dict(directory='recovery', retention='retain for audit in external cache',
            manifest=sha(folder()/'manifest.json'), design=sha(folder()/'design.npz'),
            design_schema='Indices zero-based, hit strings one-based. A row in (reference, '
                          'fit_id) maps a disjoint fit to its R4. folds[arm,280,6] and '
                          'groups[1190,4] index these rows. -1 pads Raw K2 repeat slots.',
            shard_schema='Txx_exposure.json stores Test results. NPZ spectral[disjoint, '
                         'mask, field, ABCDEF+Fro], bin_counts[disjoint,mask], peak_mask[A,f], '
                         'force01[fit,f], valid_folds[arm,mask,field,Fro+channel_mean], '
                         'wave/front[fit,channel], waveform_folds[arm,wave+front,channel], '
                         'pred_id/ref_mac[gate,disjoint,reference_mode], n_hits/freq_sd_hz/'
                         'zeta_sd_pp[gate,group,reference_mode], pair_mac[gate,group,'
                         'hit_pair,reference_mode]. Use reference_count[A] to ignore padding.',
            masks=MASKS, fields=FIELDS, arm_order=FIT_ARMS))
    save(RES/'recovery.json', doc)
    print('V1e verified',len(records),'shards',sums,flush=True)


if __name__ == '__main__':
    gate('V1e recovery', main)
