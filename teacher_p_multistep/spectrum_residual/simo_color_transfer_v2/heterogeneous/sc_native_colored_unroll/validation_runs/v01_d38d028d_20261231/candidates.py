"""V1a. Fit each authorized observation once, with the gate-3 and gate-4 LSFDs.

Usage: python -B candidates.py 6. Requires the completed two-window R4 gate.
The external shard key is T<test>_<exposure>. Indices follow d431.FIT exactly.
"""
from __future__ import annotations

from collections import Counter
import sys

from vcommon import (BOUNDARY, PIN, RES, RUN, gate, require, require_pass,
                     rows, save, sha, table, work)
import d431 as d
import exposures
import eth_ref_check as ref
import numpy as np

GATES = (3, 4)
SOURCES = ('candidates.py', 'channel.py', 'exposures.py')
MODEL = None
PREREQ = RES / 'gate_V1_0.json'
REPLAY = RES / 'noise_replay.json'
ARMS = d.ARMS
N, NC = 2048, 6
NROW = 8*NC


def key_of(i, s):
    require(i in d.TESTS and s in range(6), ('unauthorized input', i, s))
    return f'T{i:02}_{d.INPUTS[s]}'


def whitelist():
    require(len(set(ARMS)) == 14 and d.ALPHA == ref.WINDOWS['exp20'] and ref.N == N,
            'Frozen method / window mismatch')
    expected = [(m, (j,)) for m in ARMS for j in range(8)]
    expected.extend(('Raw', (j, k)) for j in range(8) for k in range(j+1, 8))
    require(d.FIT == expected and len(expected) == 140, 'Invalid fit list')
    require(d.SEEDS == (None, 20261230, 2026123101, 2026123102, 2026123103, 2026123104),
            'Exposure stream mismatch')


def inputs(i, s, check):
    raw, x, p, log = exposures.data(i, s)
    require(raw.shape == x.shape == (8, 7, N) and p.shape == (8, NC, 1025),
            ('ETH record shape', i, s, raw.shape, x.shape, p.shape))
    require(np.isfinite(raw).all() and np.isfinite(x).all() and
            np.isfinite(p).all() and (p > 0).all(), ('Nonfinite data / invalid PSD', i, s))
    hammer = d.fingerprint(x[:, 6])
    require(hammer == check['hammer_hash'] and np.array_equal(raw[:, 6], x[:, 6]),
            ('Force changed', i, s))
    obs_hash = d.fingerprint(x, p)
    if s == 0:
        require(np.array_equal(x, raw) and np.all(p == p[0]) and
                d.fingerprint(raw, p[0]) == check['native_hash'], ('Native replay', i))
    else:
        require((log['test'], log['offset'], log['spectrum'], log['db']) == (i, 0, 'HetColor', 5)
                and sum(log['counts'].values()) == NROW and log['max_db_error'] < 1e-10,
                ('Exposure', i, s, log))
        if s == 1:
            require(obs_hash == check['both_hash'], ('Historical input replay', i))
    keys = np.array([[d.fingerprint(d.SEEDS[s], i, h+1, j, x[h, j], p[h, j])
                      for j in range(NC)] for h in d.EVENTS])
    require(np.unique(keys).size == NROW, ('Repeated row', i, s))
    layout = d.LAYOUTS[i]
    audit = dict(key=key_of(i, s), test=i, layout=layout['layout'], axis=layout['axis'],
                 exposure=d.INPUTS[s], spectrum='HetColor' if s else 'native',
                 noise_seed=d.SEEDS[s], db=5 if s else None, psd='L4' if s else 'Welch',
                 events='1 2 3 4 5 6 7 8', rows=NROW, max_abs_db_error=log['max_db_error'],
                 offset1_overlap_checked=check['offset1_overlap'] if s else 0,
                 replay_matches=True if s in (0, 1) else None, hammer_unchanged=True,
                 hammer_hash=hammer, native_data_hash=d.fingerprint(raw),
                 observed_and_psd_hash=obs_hash, response_row_keys_hash=d.fingerprint(keys))
    return raw, x, p, keys, audit


def apply_panel(y, psd):
    """The sole inference boundary. Only unwindowed y and same-row PSD enter."""
    import channel as ch
    global MODEL
    if MODEL is None:
        class Observed(ch.old.Models):
            def eb(self, i, y, s):
                result, gamma = super().eb(i, y, s)
                self.seen[i].append(gamma.copy())
                return result, gamma

        MODEL = Observed()
        require(ch.ARMS == ARMS and MODEL.audit['alpha'] == d.ALPHA, 'Unfrozen configuration')
        for net in (*MODEL.b, MODEL.c, *MODEL.tune):
            require(not net.training and all(not p.requires_grad and p.device.type == 'cpu'
                                             for p in net.parameters()), 'Expected frozen CPU')
    MODEL.count.clear()
    MODEL.seen = [[], []]
    u, v = y.reshape(NROW, N), psd.reshape(NROW, 1025)
    out, g = ch.outputs(MODEL, u, v)
    require(all(len(t) == NROW for t in MODEL.seen), 'Both seed traces required')
    for trace in MODEL.seen:
        require(np.array_equal(np.concatenate(trace).reshape(-1), g), 'Seed gamma disagreement')
    counts = MODEL.count.copy()
    counts['gamma_cross_seed_equal_rows'] = NROW
    require(tuple(out) == ARMS and np.array_equal(out['Raw'], u), 'Adapter order / Raw')
    require(np.array_equal(g, np.array([ch.old.eb_core.gamma_calib(a[None], b[None]).item()
                                       for a, b in zip(u, v, strict=True)])), 'Gamma replay')
    active = int((g > 0).sum())
    expected = dict(panel_rows=NROW, C_rows=2*NROW, Tune_rows=4*NROW, Wsingle_rows=NROW,
                    B00_B01_network_rows=2*NROW, B10_B11_network_rows=2*active,
                    eb_network_rows=2*active, eb_rows=2*NROW, gamma_active=2*active,
                    gamma_zero=2*(NROW-active), gamma_zero_rows=NROW-active,
                    Init_EBP_rows=active, W_EBP_rows=active)
    expected.update({'logical_'+k: NROW for k in ARMS})
    require(all(counts[k] == n for k, n in expected.items()), ('Call counts', counts, expected))
    for k in ch.EB_ARMS:
        require(out[k][g == 0].tobytes() == u[g == 0].tobytes(), ('Bypass', k))
    for seed in ch.SEEDS:
        for a, b in (('00', '10'), ('01', '11')):
            require(np.array_equal(out[f'B{a}.s{seed}'][g == 1], out[f'B{b}.s{seed}'][g == 1]),
                    ('Unit gamma', seed, a, b))
    return {m: a.reshape(y.shape) for m, a in out.items()}, g.reshape(8, NC), counts


def divide(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def time_error(pred, target):
    # First compute the relative error per hammer and sensor. Equal valid hammer weights.
    z = divide(np.linalg.norm(pred-target, axis=-1), np.linalg.norm(target, axis=-1))
    return divide(np.nansum(z, axis=0), np.isfinite(z).sum(axis=0))


def identify(raw, out, gamma, key):
    """Identification has no reference or held-out labels. Native is scoring-only."""
    ref.CALLS.clear()
    f, native_fft = ref.fft(raw, d.ALPHA)
    F = native_fft[:, 6]
    freq = len(f)
    held = np.stack([ref.h1(u[None, :6], u[None, 6]) for u in native_fft])
    fft = {}
    for method in ARMS:
        band, fft[method] = ref.fft(out[method], d.ALPHA)
        require(np.array_equal(f, band), ('FFT grid', key, method))
    record = dict(f=f, H=np.empty((140, NC, freq), complex),
                  fit=np.empty((2, 140, NC, freq), complex),
                  native=np.empty((140, NC, freq), complex),
                  power=np.empty((140, freq)), held=held, wave=np.empty((140, NC)),
                  front=np.empty((140, NC)), gamma=gamma)
    modes = [[], []]
    calls = Counter()
    for n, (method, ids) in enumerate(d.FIT):
        require(d.fit_id(method, ids) == n and (len(ids) == 1 or
                (len(ids) == 2 and method == 'Raw')), ('Unauthorized fit', key, method, ids))
        ix = list(ids)
        force = F[ix]
        h = ref.h1(fft[method][ix], force)
        solved = ref.identify(h, f, d.ALPHA, gates=GATES)
        calls[f'K{len(ids)}'] += 1
        for j, g in enumerate(GATES):
            roots, fit = solved[g]
            require(all(t['orders'] >= g and np.isfinite(t['shape']).all() for t in roots),
                    ('Invalid root', key, method, ids, g))
            record['fit'][j, n] = fit
            modes[j].append(ref.serial(roots))
            calls[f'gate{g}_modes'] += len(roots)
            calls[f'gate{g}_empty'] += int(not roots)
        record['H'][n] = h
        record['power'][n] = (abs(force)**2).sum(axis=0)
        record['native'][n] = held[ix[0]] if len(ix) == 1 else ref.h1(native_fft[ix, :6], force)
        pred, target = out[method][ix], raw[ix, :6]
        record['wave'][n] = time_error(pred, target)
        record['front'][n] = time_error(pred[..., :50], target[..., :50])
    calls.update(ref.CALLS)
    require((calls['K1'], calls['K2'], calls['pLSCF'], calls['LSFD']) == (112, 28, 140, 280)
            and all(len(block) == 140 for block in modes), ('Identification count', key, calls))
    for k, a in record.items():
        if k in ('wave', 'front'):
            calls[k+'_missing'] = int(np.isnan(a).sum())
            require(not np.isinf(a).any(), ('Invalid time error', key, k))
        else:
            require(np.isfinite(a).all(), ('Nonfinite fit', key, k))
    return record, modes, calls


def summary(prefix, values):
    a = np.asarray(values).ravel()
    require(not np.isinf(a).any(), ('Infinite telemetry', prefix))
    v = a[np.isfinite(a)]
    q = np.quantile(v, [.05, .5, .95]).tolist() if len(v) else [None]*3
    return {prefix+'_'+k: z for k, z in zip(('n', 'mean', 'p05', 'p50', 'p95'),
            [len(v), float(v.mean()) if len(v) else None, *q], strict=True)}


def telemetry(y, psd, out, g, audit):
    """Post-fit, unwindowed diagnostics. No score, label or reference enters inference."""
    import channel as ch
    S, Se = psd, psd*g[..., None]
    beta = np.full(S.shape, np.nan)
    effective = np.full(S.shape, np.nan)
    for h, j in np.ndindex(g.shape):
        a = y[h, j][None]
        for source, dest in ((S, beta), (Se, effective)):
            if source[h, j].max() > 0:
                b = ch.old.single.trust(ch.old.single.local(a, source[h, j, :, None, None]))
                require(((b >= 0) & (b <= 1)).all(), ('Invalid beta', h, j))
                dest[h, j] = b
    grid = np.fft.rfftfreq(N, 1/ref.FS)
    band = (grid >= .8) & (grid <= 20.)
    near = (abs(grid[:, None]-ref.CENTERS) <= 2*ref.DF).any(axis=1)
    back = band & ~near
    require(near.any() and back.any() and np.all(band[near]), 'Telemetry frequency mask')
    base = np.sum(y**2, axis=-1)
    p0 = abs(np.fft.rfft(y, norm='ortho'))**2
    delta = np.stack([out[k]-y for k in ARMS])
    dp = abs(np.fft.rfft(delta, norm='ortho'))**2
    energy = divide((delta**2).sum(-1), base)
    peak = divide(dp[..., near].sum(-1), p0[..., near].sum(-1))
    background = divide(dp[..., back].sum(-1), p0[..., back].sum(-1))
    data = dict(beta_S=beta, beta_Seff=effective, gamma=g, delta_energy=energy,
                delta_peak=peak, delta_background=background,
                observation_band_power=p0[..., band], change_band_power=dp[..., band])
    audit.update(**summary('gamma', g), gamma_zero=int((g == 0).sum()), gamma_one=int((g == 1).sum()),
                 **summary('beta_Seff_band', effective[..., band]))
    for seed in (0, 1):
        audit.update(summary('B11_s'+str(seed)+'_energy', energy[ARMS.index(f'B11.s{seed}')]))
    native = []
    if audit['exposure'] == 'native':
        for j, k in enumerate(ARMS):
            eb = k in ch.EB_ARMS
            group = ('S' if k.startswith(('SC-Tune', 'B01')) else
                     'Seff' if k.startswith('B11') or k in ('Init-EBP', 'W-EBP') else None)
            b = {'S': beta, 'Seff': effective, None: None}[group]
            row = dict(test=audit['test'], layout=audit['layout'], axis=audit['axis'], method=k,
                       K=1, rows=NROW, beta_source=group or 'NA',
                       gamma_frac_zero=float((g == 0).mean()) if eb else None,
                       gamma_frac_one=float((g == 1).mean()) if eb else None,
                       beta_bypass_rows=int((g == 0).sum()) if group == 'Seff' else 0,
                       energy_zero=int((energy[j] == 0).sum()),
                       energy_roundoff=int(((energy[j] > 0) &
                                            (energy[j] <= np.finfo(float).eps)).sum()),
                       energy_zero_den=int((base == 0).sum()))
            row.update(summary('gamma', g if eb else []))
            for label, mask in (('band', band), ('peak', near), ('background', back)):
                row.update(summary('beta_'+label, b[..., mask] if b is not None else []))
            for name, arr in (('energy', energy), ('energy_peak', peak), ('energy_background', background)):
                row.update(summary(name, arr[j]))
            native.append(row)
    return data, native


def worker(job):
    i, s, version, check = job
    key = key_of(i, s)
    folder = work() / 'fits'
    if (folder / (key+'.index.json')).is_file():
        d.verified(folder, key, version)
        return dict(key=key, version=version, resumed=True)
    require_pass(PREREQ)
    import channel as ch
    raw, x, p, keys, audit = inputs(i, s, check)
    ch.validate_force_time(x[:, 6], np.arange(N)/ref.FS)
    y = x[:, :6]
    out, gamma, calls = apply_panel(y, p)
    require(d.fingerprint(x, p) == audit['observed_and_psd_hash'] and
            d.fingerprint(raw) == audit['native_data_hash'], ('Input mutated', key))
    record, modes, fits = identify(raw, out, gamma, key)
    detail, native = telemetry(y, p, out, gamma, audit)
    detail['observation_key'] = keys
    detail['effective_psd_hash'] = np.array([[d.fingerprint(p[h,j]*gamma[h,j])
                                               for j in range(NC)] for h in range(8)])
    detail['response_hash'] = np.array([[d.fingerprint(out[k][h]) for h in range(8)] for k in ARMS])
    audit.update(effective_psd_hash=d.fingerprint(p*gamma[..., None]),
                 outputs_hash=d.fingerprint(ARMS, detail['response_hash']),
                 fit_hash=d.fingerprint(record['H'], record['fit']),
                 pLSCF=fits['pLSCF'], LSFD=fits['LSFD'])
    arrays, roots, atomic = (folder / (key+ext) for ext in ('.npz', '.json', '.rows.npz'))
    d.packed(arrays, **record)
    save(roots, modes)
    d.packed(atomic, **detail)
    d.seal_shard(folder, key, version, [arrays, roots, atomic],
                 dict(audit=audit, native=native, network=dict(calls), fits=dict(fits)))
    return dict(key=key, version=version, resumed=False)


def verify(folder, keys, version):
    found = {p.name.removesuffix('.index.json') for p in folder.glob('*.index.json')}
    require(found == set(keys), ('Shard set', sorted(found ^ set(keys))))
    manifest, audit, native = {}, [], []
    network, calls = Counter(), Counter()
    for k in keys:
        entry = d.verified(folder, k, version)
        require(set(entry['files']) == {k+ext for ext in ('.npz', '.json', '.rows.npz')},
                ('Expected fit, mode and row shards', k))
        manifest[k] = sha(folder / (k+'.index.json'))
        z = entry['details']
        a = z['audit']
        require(a['key'] == k == key_of(a['test'], d.INPUTS.index(a['exposure']))
                and a['hammer_unchanged'] and a['rows'] == NROW, ('Identity', k))
        audit.append(a)
        native.extend(z['native'])
        calls.update(z['fits'])
        network.update(z['network'])
    require(len(audit) == len({a['observed_and_psd_hash'] for a in audit}) == 192,
            'Missing or repeated exposure')
    require(len(native) == 448 and {(r['test'], r['method']) for r in native} ==
            {(i, m) for i in d.TESTS for m in ARMS}, 'Native quantity table')
    for i in d.TESTS:
        a = [row for row in audit if row['test'] == i]
        require(len({v['native_data_hash'] for v in a}) == len({v['hammer_hash'] for v in a}) == 1
                and sum(v['replay_matches'] is True for v in a) == 2, ('Shared input', i))
    require((calls['K1'], calls['K2'], calls['pLSCF'], calls['LSFD'], network['panel_rows'],
             network['gamma_cross_seed_equal_rows']) ==
            (21504, 5376, 26880, 53760, 9216, 9216), ('V1a budget', calls, network))
    return manifest, audit, native, calls, network


def main():
    from references import check_snapshot
    reference = require_pass(PREREQ)
    v0 = check_snapshot()
    require(v0['snapshot'] == sha(RUN/'snapshot.json'), 'Plan snapshot mismatch')
    require(reference['pLSCF'] == reference['LSFD'] == 4480 and
            all(reference['windows'][r]['subsets'] == 2240 for r in d.R4) and
            reference['quality'] == sha(RES/'reference_quality.csv') and
            reference['stability'] == sha(RES/'reference_stability.csv') and
            reference['manifest'] == sha(work()/'references'/'manifest.json'),
            'Incomplete or altered R4 audit')
    source = require_pass(REPLAY)
    whitelist()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    require(workers >= 1, workers)
    checks = {a['test']: a for a in source['checks']}
    require(len(source['checks']) == 32 and set(checks) == set(d.TESTS)
            and source['stream'] == d.SEEDS[1] and source['events'] == sha(RES/'events.csv')
            and all(c['events'] == 8 and c['original_equals_replica'] for c in checks.values()),
            'V0 input ledger')
    events = rows(RES/'events.csv')
    require([(int(a['test']), int(a['event'])) for a in events] ==
            [(i, h+1) for i in d.TESTS for h in d.EVENTS], 'Event order')
    prerequisites = dict(gate_V1_0=sha(PREREQ), noise_replay=sha(REPLAY),
                         events=source['events'], snapshot=v0['snapshot'])
    version = d.stamp('V1a', [prerequisites, d.INPUTS, d.SEEDS, d.FIT, d.ALPHA, GATES], SOURCES)
    folder = work() / 'fits'
    folder.mkdir(parents=True, exist_ok=True)
    keys = [key_of(i, s) for i in d.TESTS for s in range(6)]
    receipt = RES/'fits.json'
    if receipt.is_file():
        old = require_pass(receipt)
        manifest, *_ = verify(folder, keys, version)
        require(old['version'] == version and old['manifest'] == manifest and all(
            sha(RES/k) == v for k, v in old['tables'].items()), 'Completed fit seal mismatch')
        print('V1a verified 192 sealed shards. No new inference or identification.', flush=True)
        return
    complete = {p.name.removesuffix('.index.json') for p in folder.glob('*.index.json')}
    require(complete.issubset(keys), ('Undeclared checkpoints', sorted(complete-set(keys))))
    for key in sorted(complete):
        d.verified(folder, key, version)
    # An interrupted shard without a completed index is never reused.
    partial = [k for k in keys if k not in complete and any(folder.glob(k+'.*'))]
    # Finish historical and native identity checks before processing fresh streams.
    records = []
    for label, exposures_to_run in (('replay', range(2)), ('fresh', range(2, 6))):
        jobs = [(i, s, version, checks[i]) for i in d.TESTS for s in exposures_to_run]
        records.extend(d.pool_map(worker, jobs, workers, 'V1a '+label))
    results = d.assemble(records, keys, version)
    manifest, audit, native, calls, network = verify(folder, keys, version)
    table(RES/'input_audit.csv', audit)
    table(RES/'native_telemetry.csv', native)
    checkpoint_hits = sum(o['resumed'] for o in results)
    require(len(complete) == checkpoint_hits and calls['pLSCF']+reference['pLSCF'] == 31360,
            'Cache or pLSCF accounting')
    save(receipt, dict(**BOUNDARY, plan=PIN, passed=True, version=version, stage='V1a',
         prerequisites=prerequisites, manifest=manifest, files_per_shard=3,
         tables={k:sha(RES/k) for k in ('input_audit.csv', 'native_telemetry.csv')},
         keys=keys, gates=GATES, methods=ARMS, exposure_order=d.INPUTS, streams=d.SEEDS,
         order=[[m, [j+1 for j in hits]] for m, hits in d.FIT],
         workers=workers, shards=192, resumed_shards=checkpoint_hits,
         new_shard_calls=192-checkpoint_hits, failures=0, retries=len(partial),
         restarted_without_index=partial, endpoint='outZ',
         inference_width=1, device='cpu', pLSCF=calls['pLSCF'], LSFD=calls['LSFD'],
         counts=dict(calls), network=dict(network), pLSCF_including_both_R4=calls['pLSCF']+reference['pLSCF'],
         LSFD_including_both_R4_before_fixed=calls['LSFD']+reference['LSFD'],
         reference_reuse='Candidate fits do not depend on R4, holdout or rotation.',
         schema=dict(index='fits/<key>.index.json with SHA-256 of three files, relative to V01_CACHE',
             modes='<key>.json [gate,fit,root] via eth_ref_check.serial. IDs in original sorted order.',
             fit='<key>.npz H/native[140,6,F] fit[2,140,6,F] power[140,F] held[8,6,F] f[F]',
             wave='wave/front[140,6] full/first 50 samples. Relative L2 before valid-hit mean. Zero denominator NA.',
             individual='<key>.rows.npz gamma[8,6] beta_S,beta_Seff[8,6,1025]. Inactive EB beta NA.',
             rows='Observation keys use seed, test, 1-based event, 0-based channel, y, PSD. No method or K.',
             energy='delta_energy, delta_peak, delta_background[14,8,6] relative squared change vs input. Zero denominator NA.',
             bins='Unwindowed post-fit telemetry. 0.8-20 Hz. Peak union within 2 bins of four protocol centers.',
             beta='Pooled row-frequency bins. Native table has NA for inapplicable beta/gamma. Energy roundoff in (0,float64 eps].',
             power='observation_band_power[8,6,F], change_band_power[14,8,6,F]. No response labels used at inference.')))
    print('V1a sealed', calls, 'resumed', checkpoint_hits, flush=True)


if __name__ == '__main__':
    gate('V1a.candidates', main)
