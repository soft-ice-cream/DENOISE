"""V0c only. Rebuild the archived Q/T/F baseline and inspect the Protect batch width.

No release function from the old projects is called. The old worker takes its
original inputs, 5 dB W/Mx/X plus the ten frozen Q guard cells. Width 1 and 8
share the unmodified score chain, labels and whole observations. No R or new
interventions. This entry point requires genuine GitHub-hosted Actions.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys
import time
import traceback

from vcommon import (B, EB, PIN, PLAN, RES, ROOT, RUN, BOUNDARY, require, require_pass,
                     read, save, sha, table, work)

STAGES = ['base', 'align', 'width', 'reduce']
SHARDS = ['T', 'F', *(f'Q{i:02}' for i in range(12))]
A0, A1, AM = 'Protect-row-s0', 'Protect-row-s1', 'Protect-row'
COND = ['panel', 'spectrum', 'kind', 'db', 'cal', 'gate']
REPORTS = ['qtf_alignment.csv', 'qtf_width.csv', 'qtf_flips.csv']
WAVE = ['output_max_abs', 'max_relative_l2', 'different_waveforms']
PAIR = ['ref_count', 'pair_id_changes', 'pair_membership_changes', 'hit_changes',
        'changed_folds', 'changed_f1_folds', 'changed_hit_folds']


def check():
    require(__debug__ and os.getenv('GITHUB_ACTIONS') == 'true' and
            os.getenv('RUNNER_OS') == 'Linux' and sys.platform == 'linux' and
            os.getenv('GITHUB_REPOSITORY') == 'soft-ice-cream/DENOISE' and
            os.getenv('GITHUB_REF') == 'refs/heads/main' and
            os.getenv('GITHUB_EVENT_NAME') == 'push', 'Actions V0c only')
    require(not (RES/'qtf_status.json').exists(), 'Single-use V0c receipt already exists')
    proof = require_pass(RUN/'run_manifest.json')
    for path in (RUN/'flightcheck.json', RES/'eth_v0c.json'):
        require_pass(path)
    for path in (B/'FULL25K_SEAL.json', EB/'EB_CALIB_SEAL.json', ROOT/'teacher_p/manifest.json'):
        require(sha(path) == proof['seals_sha256'][path.relative_to(ROOT).as_posix()], path.name)
    require(sha(PLAN/'protocol.json') == proof['protocol_sha256'], 'protocol identity')
    for rel, value in read(EB/'EB_CALIB_SEAL.json')['sha256'].items():
        require(sha(ROOT/rel) == value, ('frozen input', rel))
    require(work().is_relative_to(Path(os.environ['RUNNER_TEMP']).resolve()), 'outside RUNNER_TEMP')


def identity():
    return dict(source=os.environ['GITHUB_SHA'], run=os.environ['GITHUB_RUN_ID'])


def software():
    from threadpoolctl import threadpool_info
    cpu = next((s.split(':', 1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                if s.startswith('model name')), 'unreported')
    return dict(os=os.getenv('ImageOS'), cpu=cpu, python=platform.python_version(),
                versions={k: version(k) for k in ('numpy', 'pandas', 'scipy', 'torch')},
                blas=[{k: p.get(k) for k in ('internal_api', 'version', 'num_threads',
                                              'architecture')} for p in threadpool_info()])


def modules():
    # Loading eb_eval first preserves the original import order in each fresh process.
    global ev, vr, fp, eb_core, np, pd, torch
    sys.path.insert(0, str(EB))
    import eb_eval as ev
    import eb_verify as vr
    import full25k as fp
    import eb_core
    import numpy as np
    import pandas as pd
    import torch
    require(not torch.cuda.is_available() and fp.SHARDS == SHARDS, 'CPU shard lock')
    torch.set_num_threads(1)


def base_shard(shard, dest):
    ev.run('base', shard, dest)
    save(dest/f'base-{shard}-environment.json', software())


def align(dest):
    frames, counts, hashes, machines = [], Counter(), {}, {}
    for part in SHARDS:
        filename = dest/f'base-{part}.csv.gz'
        meta = read(dest/f'base-{part}.json')
        require(all(meta[k] == v for k, v in identity().items()) and meta['stage'] == 'base'
                and meta['shard'] == part and meta['sha256'] == sha(filename)
                and meta['training'] == sha(fp.D/'training.json'), ('base source', part))
        df = vr.csv(filename)
        require(len(df) == meta['rows'] and df.panel.eq(part[0]).all()
                and set(df.uid) == {uid for _, uid in fp.parts(part)}
                and set(df.spectrum) == set(fp.PRIMARY) and set(df.batch) == {'O','V'}
                and set(df.method) == set(fp.REFS[:2]) and set(df.gate) == {3, 4}, part)
        counts.update(meta['counts'])
        frames.append(df)
        hashes[filename.name] = meta['sha256']
        machines[part] = read(dest/f'base-{part}-environment.json')
    scores = pd.concat(frames, ignore_index=True)
    require(not scores.duplicated(fp.OBS + ['method','gate','holdout']).any()
            and len(scores) == 3888 and counts['plscf'] == counts['h1'] == 1944
            and counts['lsfd'] == 3888, ('baseline counts', len(scores), counts))
    errors = vr.baseline(dest)  # full25k.align, strict gate-3 comparison
    require(len(errors) == 18 and max(errors.values()) < .05, errors)
    ledger = fp.csv(fp.BASELINE).set_index(fp.KEY)
    old = read(EB/'EB_CALIB_SEAL.json')['baseline_errors_pp']
    rows = []
    for r in fp.summarize(scores[scores.gate == 3]).itertuples():
        target = ledger.loc[(r.panel, r.spectrum, 3, r.method)]
        key = '/'.join([r.panel, r.spectrum, r.method])
        require(abs(r.f1-target.f1) == errors[key], key)
        rows.append(dict(panel=r.panel, spectrum=r.spectrum, gate=r.gate, method=r.method,
                         db=5, cal='L4', n=r.n, f1_replay_pct=r.f1, f1_ledger_pct=target.f1,
                         abs_diff_pp=errors[key], old_abs_diff_pp=old[key], limit_exclusive_pp=.05))
    table(dest/REPORTS[0], rows)
    save(dest/'alignment.json', dict(**identity(), training=0, plan=PIN, errors_pp=errors,
         counts=dict(counts), folds=hashes, environments=machines, ledger=sha(fp.BASELINE),
         table=sha(dest/REPORTS[0])))


def attach(b, inputs, nets, original, signals, data, baseline, counts, rows):
    """Capture the unmodified grade outputs, including rejected pairs, by reference ID."""
    tag, y, psd, _, _ = inputs
    require(not baseline and inputs is data and tag['spectrum'] in fp.PRIMARY, 'wrong exposure')
    expected = set(ev.LIVE) | ({'raw'} if tag['db'] >= 20 else set())
    require(set(signals) == expected, ('unexpected archive methods', list(signals)))
    diff = {}
    for net, block, row in [(ev.S0, ev.P0, A0), (ev.S1, ev.P1, A1)]:
        signals[row] = ev.protect_active(y, psd, eb_core.forward(nets[net], y, psd))
        counts['row_network_waveforms'] += len(y)
        d = signals[row] - signals[block]
        den = np.linalg.norm(signals[block], axis=1)
        require((den > 0).all(), ('undefined relative waveform error', tag['uid'], tag['case']))
        diff[row] = dict(output_max_abs=float(np.abs(d).max()),
                         max_relative_l2=float((np.linalg.norm(d, axis=1)/den).max()),
                         different_waveforms=int(np.any(d != 0, axis=1).sum()))
    records, start = [], len(rows)
    old_grade = b.grade

    def capture(ref, pred, tol):
        answer = old_grade(ref, pred, tol)
        score, ix, _, yes = answer
        require(len(yes) == score['J'] and len(ix) == score['paired']
                and len(set(ix.values())) == len(ix), 'non-bijective grade')
        records.append((len(ref), ix, yes))
        return answer

    try:
        b.grade = capture
        original(b, signals, data, baseline, counts, rows)
    finally:
        b.grade = old_grade
    seen = {}
    for result, record in zip(rows[start:], records, strict=True):
        seen[result['method'], result['holdout'], result['gate']] = result, record
    require(len(seen) == len(records) and len(records) == (2 if tag['panel']=='Q' else 6)*len(signals),
            'grade coverage')
    for (method, held, gate), (result, (n, ix, hits)) in seen.items():
        if method not in diff:
            continue
        block = ev.P0 if method == A0 else ev.P1
        other, (m, links, good) = seen[block, held, gate]
        require(m == n and result['Y'] == other['Y'] and result['S'] == other['S'],
                'width inputs or reference count changed')
        changes = sum(ix.get(i) != links.get(i) for i in (set(ix) | set(links)))
        result.update(diff[method], ref_count=n, pair_id_changes=changes,
                      pair_membership_changes=len(set(ix) ^ set(links)),
                      hit_changes=len(hits ^ good), changed_folds=int(changes > 0),
                      changed_f1_folds=int(result['f1'] != other['f1']),
                      changed_hit_folds=int(hits != good), f1_width8=other['f1'],
                      f1_abs_diff_pp=abs(result['f1'] - other['f1']))


def width_worker(items):
    check()
    modules()
    score = ev.score_live

    def audit(b, nets, inputs, noise, counts, rows, gammas):
        original = ev.e.evaluate
        try:
            def observe(backend, signals, data, baseline, counts, rows):
                require(backend is b, 'backend identity')
                return attach(b, inputs, nets, original, signals, data, baseline, counts, rows)
            ev.e.evaluate = observe
            score(b, nets, inputs, noise, counts, rows, gammas)
        finally:
            ev.e.evaluate = original

    # ev.worker still generates all old data, signals, energies and scores.
    # Scope the in-memory observer and the exclusion of the R appendix to this process.
    spectra = ev.SPECTRA
    try:
        ev.score_live = audit
        ev.SPECTRA = list(fp.PRIMARY)
        return ev.worker(items)
    finally:
        ev.score_live = score
        ev.SPECTRA = spectra


def width_shard(shard, dest):
    fuse = read(dest/'alignment.json')
    require(all(fuse[k] == v for k, v in identity().items()) and fuse['plan'] == PIN and
            len(fuse['errors_pp']) == 18 and max(fuse['errors_pp'].values()) < .05, 'baseline gate')
    if shard.startswith('Q'):
        items = [(shard, i) for i in range(8)]
    else:
        b = ev.e.runtime.backend()
        b.ps.cases = lru_cache(maxsize=2)(b.ps.cases)
        items = [(p, item) for p in sorted({r[0] for r in fp.parts(shard)}) for item in b.preparation(p)]
        require(sorted((p, item[1]) for p, item in items) == fp.parts(shard), shard)
    n = min(4, len(items))
    rows, gammas, counts = [], [], Counter()
    with ProcessPoolExecutor(n, mp_context=mp.get_context('spawn')) as pool:
        for chunk, g, c in pool.map(width_worker, [items[i::n] for i in range(n)]):
            rows.extend(chunk)
            gammas.extend(g)
            counts.update(c)
    hashes = {}
    for key, frame in [('scores', rows), ('gammas', gammas)]:
        f = dest/f'width-{shard}-{key}.csv.gz'
        pd.DataFrame(frame).to_csv(f, index=False, lineterminator='\n',
                                    compression={'method': 'gzip', 'mtime': 0})
        hashes[f.name] = sha(f)
    save(dest/f'width-{shard}.json', dict(**identity(), shard=shard, rows=len(rows), n_gamma=len(gammas),
         counts=dict(counts), sha256=hashes, alignment=sha(dest/'alignment.json'),
         environment=software(), weights={m: ev.ck.identity(m) for m in (ev.S0, ev.S1)}))


def width_table(scores):
    paired = scores[scores.method.isin([A0,A1])].copy()
    require(np.isfinite(paired[PAIR+WAVE+['f1_width8','f1_abs_diff_pp']]).all().all(), 'pair fields')
    rows = []
    for key, block in paired.groupby(COND + ['method'], sort=True):
        # The F/T waveform from a given observation feeds three hold-outs.
        unique = block.drop_duplicates(fp.OBS)
        require(len(block) == len(unique)*(1 if key[0] == 'Q' else 3), ('holdouts', key))
        info = {k: int(block[k].sum()) for k in PAIR}
        worst = block.loc[block.f1_abs_diff_pp.idxmax()]
        rows.append(dict(zip(COND+['method'], key), n=len(block), waveforms=int(unique.waveforms.sum()),
                         different_waveforms=int(unique.different_waveforms.sum()),
                         output_max_abs=unique.output_max_abs.max(), max_relative_l2=unique.max_relative_l2.max(),
                         f1_width8=block.f1_width8.mean(), f1_width1=block.f1.mean(),
                         delta_pp=block.f1.mean()-block.f1_width8.mean(),
                         max_fold_diff_pp=worst.f1_abs_diff_pp, worst_uid=worst.uid,
                         worst_case=worst['case'], worst_holdout=worst.holdout, **info))
    require(len(rows) == 76, 'missing Protect width cell')
    return rows


def flips(scores, guards):
    q = scores[(scores.panel == 'Q') & (scores.db >= 20) & (scores.gate == 3)]
    paired = q[q.method.isin([A0,A1])]
    q = pd.concat([q[q.method.eq('raw')], paired, paired.assign(method=AM)], ignore_index=True)
    one = fp.intervals(q, True, [A0,A1,AM])
    one['method'] = one.method.map({A0:ev.P0,A1:ev.P1,AM:vr.PROTECTED})
    eight = guards[guards.method.isin([ev.P0, ev.P1, vr.PROTECTED])]
    key = COND+['method','metric']
    columns = ['delta', 'lo', 'hi', 'pass']
    out = eight[key + ['limit','bound'] + columns].merge(one[key + columns], on=key,
                                                suffixes=('_width8','_width1'), validate='1:1')
    require(len(out) == 120, 'guard width count')
    out['flip'] = out.pass_width8.ne(out.pass_width1).astype(int)
    return out.sort_values(key)


# Applies only to audited cross-CPU replay, not to signal processing or ETH.
CPU_LIMITS = {'5dB': {'loh_err': 1e-5}, 'guard': {'energy': 1e-6, 'forecast': 1e-3}}
EXACT = ['f1', 'matched', 'unmatched', 'weak_pct', 'n', 'pass', 'valid',
         'gamma', 'width_guard_flips', 'pair_id_changes', 'pair_membership_changes', 'hit_changes']


def compare(label, archived, replay, keys, metrics):
    a, b = [x.set_index(keys, verify_integrity=True).sort_index() for x in (archived, replay)]
    require(a.index.equals(b.index), (label, 'cell mismatch', len(a), len(b)))
    check, failures = {}, []
    for col in metrics:
        require(a[col].isna().equals(b[col].isna()), (label, col, 'missing value mismatch'))
        d = (a[col] - b[col]).abs().dropna()
        require(len(d) and np.isfinite(d).all(), (label, col, 'non-finite'))
        def detail(values, limit):
            pos = values.idxmax()
            bad = values.ne(0) if not limit else values.ge(limit)
            report = dict(max_abs=float(values.loc[pos]), worst=[str(v) for v in pos],
                          archive=float(a.loc[pos,col]), replay=float(b.loc[pos,col]),
                          tolerance=limit, rule='equal' if not limit else 'strict_lt',
                          checked=len(values), failures=int(bad.sum()))
            if bad.any():
                failures.append((label, col, report))
            return report
        if label == 'guard' and col in ('delta','lo','hi'):
            family = d.index.get_level_values('metric')
            require(set(family) == {'energy','forecast','weak','f1'}, ('guard metrics', col))
            by_metric = {m:detail(d[family == m], CPU_LIMITS['guard'].get(m,0))
                         for m in sorted(set(family))}
            check[col] = dict(by_metric=by_metric, max_abs=float(d.max()))
        else:
            # All unspecified metrics, counts, gamma summaries and decisions are exact.
            check[col] = detail(d, CPU_LIMITS.get(label,{}).get(col,0) if label!='guard' else 0)
    require(not failures, ('cross-CPU replay exceeded approved limits', failures))
    return dict(cells=len(a), fields=check)


def cross_cpu_maxima(history, width, flips):
    def values(block):
        return {k: ({m:t['max_abs'] for m,t in v['by_metric'].items()}
                    if 'by_metric' in v else v['max_abs']) for k,v in history[block]['fields'].items()}
    changes = {k:sum(int(row[k]) for row in width) for k in PAIR[1:]}
    require(len(flips)==120 and int(flips.flip.sum())==0 and not any(changes.values()),
            ('width agreement', changes, int(flips.flip.sum())))
    return {'5dB':values('main'), 'guard':values('guard'),
            'gamma':values('gamma'), 'width_guard_flips':int(flips.flip.sum()),
            'width_pair_checks':changes}


def reduce(dest, *, verified_origin=None):
    # In offline closure the IDs come from the SHA-verified historical manifest.
    origin = identity() if verified_origin is None else verified_origin
    require(set(origin) == {'source','run'}, 'origin')
    fuse = read(dest/'alignment.json')
    require(all(fuse[k] == v for k,v in origin.items()) and fuse['table'] == sha(dest/REPORTS[0]),
            'alignment identity')
    scores, gammas, counts = [], [], Counter()
    shards = {}
    for part in SHARDS:
        meta = read(dest/f'width-{part}.json')
        require(all(meta[k] == v for k,v in origin.items()) and meta['shard'] == part
                and meta['alignment'] == sha(dest/'alignment.json')
                and meta['weights'] == {m:ev.ck.identity(m) for m in (ev.S0, ev.S1)}, part)
        x = dest/f'width-{part}-scores.csv.gz'
        g = dest/f'width-{part}-gammas.csv.gz'
        require({p.name: sha(p) for p in (x,g)} == meta['sha256'], ('artifact digest', part))
        x, g = vr.csv(x), vr.csv(g)
        methods = {*ev.LIVE,A0,A1} | ({'raw'} if part[0] == 'Q' else set())
        require(len(x) == meta['rows'] and len(g) == meta['n_gamma'] and set(x.method) == methods
                and set(x.uid) == {uid for _,uid in fp.parts(part)} and set(x.batch) == {'O','V'}
                and set(x.spectrum) == set(fp.PRIMARY) and x.panel.eq(part[0]).all() and
                x.gate.isin([3,4]).all() and x.f1.between(0,100).all() and
                np.isfinite(x[fp.METRICS]).all().all() and g.gamma.between(0,1).all(), part)
        shards[part] = dict(files=meta['sha256'], environment=meta['environment'])
        counts.update(meta['counts'])
        scores.append(x)
        gammas.append(g)
    scores, gammas = [pd.concat(v, ignore_index=True) for v in (scores,gammas)]
    require(not scores.duplicated(fp.OBS+['method','gate','holdout']).any(), 'duplicate score')
    require(counts['h1'] == counts['plscf'] == 19272 and counts['lsfd'] == len(scores) == 38544
            and counts['row_network_waveforms'] == counts['b2_waveforms'] == counts['eb_rows']
            == len(gammas) == 129312 and counts['raw_waveforms'] == 46080,
            ('live counts', counts, len(scores), len(gammas)))
    widths = width_table(scores)
    table(dest/REPORTS[1], widths)
    archived = scores[scores.method.isin([*ev.LIVE, 'raw'])].copy()
    guards, old_guard_diag = vr.guard_table(archived)
    f = flips(scores, guards)
    table(dest/REPORTS[2], f.to_dict('records'))
    main, old_main_diag = vr.main_table(archived)
    previous = EB/'results'
    old_guard = vr.csv(previous/'eb_guard.csv')
    old_main = vr.csv(previous/'eb_5db.csv')
    old_g = pd.DataFrame(read(previous/'gamma_stats.json')['groups'])
    cur_g = pd.DataFrame(vr.gamma_table(gammas))
    require(len(main) == 180 and len(guards) == 240 and len(cur_g) == 19, 'historical cells')
    history = dict(
        main=compare('5dB',old_main,main,fp.KEY,fp.METRICS+['weak_pct','n']),
        guard=compare('guard',old_guard,guards,COND+['method','metric'],['delta','lo','hi','valid','pass']),
        gamma=compare('gamma',old_g[old_g.spectrum.isin(fp.PRIMARY)],cur_g,COND[:-1],
                      ['n','p05','p50','p95','min','max','frac_one','frac_zero']))
    max_diff = cross_cpu_maxima(history, widths, f)
    result = dict(**BOUNDARY, plan=PIN, **origin, cross_cpu_max_abs=max_diff,
       continuous_limits_strict=CPU_LIMITS, exact_fields=EXACT, passed=True, gate='V0c/QTF',
       qtf_only=True, endpoint='outZ', baseline_errors_pp=fuse['errors_pp'],
       baseline_count=18, baseline_counts=fuse['counts'], baseline_hashes=fuse['folds'],
       baseline_environments=fuse['environments'], ledger_sha256=fuse['ledger'],
       calls=dict(counts), scored_rows=len(scores), weights={m:ev.ck.identity(m) for m in (ev.S0, ev.S1)},
       width_order=['row-1 minus block-8'], bootstrap=fp.CONFIG,
       width_methods=[A0,A1], frozen_methods=[*ev.LIVE,'raw'],
       pair_id='index in the resolved list of the same fold and gate',
       width_guard_flips=int(f.flip.sum()), width_guard_rows=len(f),
       historical_replay=history, archived_guard_vs_diag=old_guard_diag,
       archived_main_vs_diag=old_main_diag, mode_a_observations_exclude_R=True,
       shards=shards, sha256={n:sha(dest/n) for n in REPORTS})
    save(dest/'qtf_status.json', result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=STAGES)
    p.add_argument('shard', choices=SHARDS, nargs='?')
    args = p.parse_args()
    started = time.monotonic()
    dest = work()
    try:
        check()
        modules()
        require((args.stage in ('base','width')) == bool(args.shard), 'shard argument')
        if args.stage == 'base':
            base_shard(args.shard, dest)
        elif args.stage == 'align':
            align(dest)
        elif args.stage == 'width':
            width_shard(args.shard, dest)
        else:
            reduce(dest)
        print('V0c PASS', args.stage, args.shard, round(time.monotonic()-started, 2), flush=True)
    except Exception as exc:
        # Record only typed exceptions, relative code coordinates and compact numerical context.
        frames = [f'{Path(f.filename).name}:{f.lineno} {f.name}' for f in traceback.extract_tb(exc.__traceback__)]
        text = str(exc).replace(str(ROOT),'<repo>').replace(str(Path.home()),'<home>')[:1400]
        save(dest/f"failure-{args.stage}-{args.shard or 'all'}.json", dict(**identity(), gate='V0c/QTF',
             stage=args.stage, shard=args.shard, kind=type(exc).__name__, detail=text, frames=frames[-8:]))
        raise


if __name__ == '__main__':
    main()
