"""V0c only. Read-only Stage B replay with passive pole identities.

Run after V0a/b: python -B legacy.py [workers]. All large files go outside Git.
The original 8-hit references are replayed to check identity, never re-selected.
Only the historical contiguous K schedule is used in this audit.
"""
from __future__ import annotations
import gzip
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys
import time
from types import FunctionType, SimpleNamespace

from vcommon import (ETH, PIN, REVIEW, ROOT, RUN, RES, BOUNDARY, gate, read,
                     require, require_pass, save, sha, table, work, write)

import numpy as np

EPS = 1.e-8
PILOT = (1, 2, 26, 4)
STAGES = ('native', 'stress')
CACHED = ROOT.parent / 'ethB_4aec98f_exp20'  # optional, read-only secondary check
ID = ('test', 'offset', 'spectrum', 'db', 'method', 'K')
COUNTS = ('J', 'U', 'rejected')
OLD = ETH / 'results'


def encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False,
                      default=lambda v: v.item()).encode()


class Audit:
    """Match structures exactly, discrete values exactly, floats with strict EPS."""
    def __init__(self, key):
        self.key = key
        self.worst = None
        self.maximum = 0.
        self.n = self.bad = 0
        self.first = None

    def visit(self, actual, expected, path='root', exact=False):
        if isinstance(actual, np.generic):
            actual = actual.item()
        if isinstance(expected, np.generic):
            expected = expected.item()
        if isinstance(expected, dict):
            require(isinstance(actual, dict) and actual.keys() == expected.keys(),
                    (self.key, path, 'mapping keys', list(expected),
                     list(actual) if isinstance(actual, dict) else type(actual)))
            for name, v in expected.items():
                self.visit(actual[name], v, f'{path}/{name}', exact or name in COUNTS)
            return
        if isinstance(expected, (list, tuple)):
            require(isinstance(actual, (list, tuple)) and len(actual) == len(expected),
                    (self.key, path, 'sequence length', len(expected)))
            for j, v in enumerate(expected):
                self.visit(actual[j], v, f'{path}/{j}', exact)
            return
        if isinstance(expected, float):
            require(isinstance(actual, (float, int)) and
                    np.isfinite(expected) and np.isfinite(actual),
                    (self.key, path, 'nonfinite', actual, expected))
            diff = abs(actual - expected)
            self.n += 1
            if self.worst is None or diff > self.maximum:
                self.worst, self.maximum = path, diff
            if diff >= EPS or (exact and diff != 0):
                self.bad += 1
                if self.first is None:
                    self.first = (path, actual, expected)
        else:
            require(actual == expected, (self.key, path, actual, expected))

    def result(self):
        require(not self.bad, (self.key, 'first', self.first, 'failed', self.bad,
                               'max', self.maximum, 'worst', self.worst))
        return dict(key=self.key, n=self.n, max_abs=self.maximum, worst=self.worst,
                    failed=self.bad)


class Ledger:
    """Replay a saved solve through the same frozen metric with logging off and on.

    No second model call, identification or LSFD. Logging off calls metric with
    its original globals. On uses the same bytecode and a local compare observer.
    The full set of pairs, including MAC rejections, is also recomputed directly
    without the observer. No alteration of the reference or of fitted modes.
    """
    def __init__(self, ref, original, test, stage):
        self.ref = ref
        self.off = original
        globs = dict(original.__globals__)
        globs['ref'] = SimpleNamespace(CENTERS=ref.CENTERS, compare=self.capture)
        self.on = FunctionType(original.__code__, globs, original.__name__)
        self.observed = None
        self.records = []
        self.key = (test, stage)

    def capture(self, r, p):
        require(self.observed is None, 'unexpected second compare call')
        self.observed = self.ref.compare(r, p)
        return self.observed

    def metric(self, r, p, fit, held):
        mark = (*self.key, 'metric', len(self.records))
        off = self.off(r, p, fit, held)
        links = self.ref.compare(r, p)
        self.observed = None
        on = self.on(r, p, fit, held)
        require(links == self.observed and on == off,
                (mark, 'instrumented vs original mismatch', links, self.observed))
        z = off[0]
        require(len({v['i'] for v in links}) == len(links) ==
                len({v['k'] for v in links}) == z['J'] + z['rejected']
                and len(p) == len(links) + z['U'], (mark, 'non-bijective ledger'))
        self.records.append(dict(reference_count=len(r), pred=self.ref.serial(p),
                                 links=links, metric=z.copy()))
        return off

    def finish(self, folder, lines):
        test, stage = self.key
        n = 0
        out = bytearray()
        pair_digest = hashlib.sha256()
        total = Counter()
        require(len(lines) % 2 == 0, self.key)
        for m in range(0, len(lines), 2):
            a, b = lines[m:m+2]
            key = {k: a[k] for k in ID}
            require(key == {k: b[k] for k in ID} and key['test'] == test and
                    (a['gate'], b['gate']) == (3, 4), (self.key, key))
            k = key['K']
            require(k in ((1,) if stage == 'native' else
                          (1, 2, 4, 8) if key['method'] == 'Raw' else (1, 2)),
                    ('historical K', key))
            # eth_score.score enumerates non-overlapping contiguous sets. For
            # K8 the extra eight CV7 fits have no metric/identity rows.
            grouped = {3: [], 4: []}
            for j in range(0, 8, k):
                hits = list(range(1+key['offset']+j, 1+key['offset']+j+k))
                for g in (3, 4):
                    current = self.records[n]
                    n += 1
                    ids = dict(**key, gate=g, hits=hits)
                    grouped[g].append(current['metric'])
                    pairs = [(t['i'], t['k'], int(t['mac'] >= .8)) for t in current['links']]
                    pair_digest.update(encoded([ids, pairs]) + b'\n')
                    total.update(dict(gate_folds=1, links=len(pairs), **{
                        label: current['metric'][label] for label in COUNTS}))
                    total['reference_modes'] += current['reference_count']
                    total['predicted_modes'] += len(current['pred'])
                    out.extend(encoded(dict(**ids, **current)) + b'\n')
            for row in (a, b):
                for field in ('f1', *COUNTS, *(['loh'] if k != 8 else [])):
                    reproduced = np.mean([z[field] for z in grouped[row['gate']]])
                    require(reproduced == row[field], (key, field, row['gate'], reproduced, row[field]))
        require(n == len(self.records), (self.key, n, len(self.records)))
        name = folder / f'{stage}_{test}.modes.jsonl.gz'
        write(name, gzip.compress(bytes(out), compresslevel=3, mtime=0))
        return dict(**total, identities_sha256=pair_digest.hexdigest(),
                    sha256=sha(name), file=name.name, raw_bytes=len(out))


def replay(test):
    import eth_run as er
    import eth_score as sc
    import eth_ref_check as ref
    started = time.perf_counter()
    folder = work() / 'replay'
    require(er.CACHE == folder and ref.OUT == ETH, ('worker root', test))
    er.preflight()
    testlog = dict(test=test, stages={}, align=[], counts={})
    audit = read(OLD / 'ref_modal_audit.json')
    require(audit['choice'] == 'exp20' and audit['alpha'] == ref.WINDOWS['exp20'],
            'historical lock changed')
    ref.CALLS.clear()
    trace = {} if test == 26 else None
    x, _, _, _ = ref.group(test)
    regenerated = ref.reference(x[:8], trace)
    regenerated['reference'] = regenerated['exp20']['modes']
    check = Audit(f'reference/{test}')
    check.visit(regenerated, audit['groups'][str(test)])
    if trace is not None:
        check.visit(trace, audit['test26_mode1_trace'], 'trace')
    testlog['align'].append(check.result())
    require(ref.CALLS == Counter(pLSCF=6, LSFD=6), ('reference count', test))
    testlog['counts']['reference'] = dict(ref.CALLS)
    for stage in STAGES:
        name = f'{stage}_{test}.json'
        previous = CACHED / name
        log = Ledger(ref, sc.metric, test, stage)
        try:
            sc.metric = log.metric
            er.task((stage, test))
        finally:
            sc.metric = log.off
        shard = read(folder / name)
        info = log.finish(folder, shard['rows'])
        info['scores_file'] = name
        info['scores_sha256'] = sha(folder / name)
        if CACHED.is_dir():
            require(previous.is_file(), ('incomplete old local shard cache', name))
            secondary = Audit(f'{stage}/{test}')
            secondary.visit(shard, read(previous))
            testlog['align'].append(secondary.result())
            info['secondary_cache_sha256'] = sha(previous)
        testlog['counts'][stage] = shard['counts']
        testlog['stages'][stage] = info
        print('V0c verified', test, stage, info['gate_folds'], 'score calls', flush=True)
    testlog['seconds'] = time.perf_counter() - started
    save(folder / f'checked_{test}.json', testlog)
    return testlog


def compare_frame(actual, expected, index, label, output):
    """Emit one compact row per key with its worst metric and actual values."""
    require(set(actual.columns) == set(expected.columns), (label, 'column mismatch'))
    a, b = (z.set_index(index).sort_index() for z in (actual, expected))
    require(a.index.is_unique and b.index.is_unique and a.index.equals(b.index),
            (label, 'row identities', len(a), len(b)))
    a = a[b.columns]
    x, y = (z.to_numpy(dtype=float) for z in (a, b))
    valid = np.isfinite(y)
    require(np.array_equal(np.isnan(x), np.isnan(y)) and np.isfinite(x[valid]).all() and
            not np.isinf(y).any(), (label, 'nonfinite or NA disagreement'))
    d = np.where(valid, np.abs(x-y), -1.)
    discrete = [k in COUNTS or k == 'n' or k.endswith('_n') for k in a.columns]
    bad = (d >= EPS) | ((d > 0) & np.array(discrete)[None, :])
    for t, key in enumerate(a.index):
        j = int(d[t].argmax())
        require(d[t, j] >= 0, ('empty alignment', label, key))
        output.append(dict(panel='ETH', scope=label, key='|'.join(map(str, key)),
                           values=int(valid[t].sum()), worst_metric=a.columns[j],
                           expected=y[t, j], observed=x[t, j], max_abs=d[t, j],
                           failures=int(bad[t].sum())))
    failed = [r for r in output if r['failures']]
    require(not failed, (label, 'first', failed[:1], 'worst',
                         max(failed, key=lambda z: z['max_abs'], default=None),
                         'failed rows', len(failed)))
    return float(d.max())


def summarize(folder, logs):
    import review as review
    import eth_tables as et
    import eth_curve as ec

    seal = read(ETH / 'ETH_MULTI_SENSOR_SEAL.json')
    require(sorted(z['test'] for z in logs) == list(range(1, 33)), 'missing/duplicate Test')
    counts = {}
    for stage in ('reference', *STAGES):
        total = sum((Counter(z['counts'][stage]) for z in logs), Counter())
        require(total == Counter(seal['counts'][stage]), ('counter', stage, total))
        counts[stage] = dict(total)
    total = sum(map(Counter, counts.values()), Counter())
    require((total['pLSCF'], total['LSFD']) == (23468, 46744), total)
    stored = []
    ids = Counter()
    for z in logs:
        for stage in STAGES:
            s = z['stages'][stage]
            for name, h in ((s['file'], s['sha256']), (s['scores_file'], s['scores_sha256'])):
                require(sha(folder / name) == h, ('shard changed', name))
                stored.append(dict(name=name, sha256=h))
            ids.update({k: s[k] for k in ('gate_folds', 'links', 'reference_modes', 'predicted_modes', *COUNTS)})
    require(ids['gate_folds'] == 43416 and ids['links'] == ids['J'] + ids['rejected']
            and ids['predicted_modes'] == ids['links'] + ids['U'], ids)
    alignment = []
    replayed = review.export(folder)
    workers = compare_frame(replayed, review.csv(REVIEW / 'results' / review.DATA),
                            review.KEY, 'gate3_tests', alignment)
    n, nt, _, _ = et.collect('native')
    s, _, _, noise = et.collect('stress')
    require(len(noise) == 196 and len(nt) == 1536, 'exposure inventory')
    keys = ['panel'] + et.CELL
    native = compare_frame(et.summarize(n), review.csv(OLD / 'eth_native.csv'),
                           keys, 'published_native_g3_g4', alignment)
    curve = compare_frame(ec.intervals(s, et.summarize(s)),
                          review.csv(OLD / 'eth_khit_curve.csv'), keys,
                          'published_stress_g3_g4', alignment)
    sens = Audit('ninth_hit')
    sens.visit(ec.sensitivity(n, s), read(OLD / 'eth_9hit_sensitivity.json'))
    gamma = Audit('gamma')
    gamma.visit(nt.to_dict('records'), read(OLD / 'eth_native_gamma.json')['records'])
    facets = {key: [[i] for i in val] for key, val in et.PANELS.items()}
    stats = review.validate(review.groups(replayed), facets)
    require((stats['eth_published_rows'], stats['interval_endpoint_vectors']) == (310, 1152), stats)
    check = [e for z in logs for e in z['align']] + [sens.result(), gamma.result()]
    table(RES / 'eth_alignment.csv', alignment)
    save(folder / 'index.json', dict(plan=PIN, logs=logs, files=stored))
    return dict(**BOUNDARY, plan=PIN, passed=True, historical_choice='exp20',
                logging_off_on='exact same solves, independent compare and original metric',
                identity_audit=dict(**ids, mismatches=0, indices='zero-based sorted mode IDs'),
                counts=counts, totals=dict(total), additional_CV7_fits_in_pLSCF=196*8,
                pLSCF_excludes_V1=True, inference_device='cpu', B2_rows_per_forward=1,
                seed=20261230, bootstrap=dict(seed=298021, repetitions=4000),
                **stats, test_rows=len(replayed), test_max_error=workers,
                all_gates_max_abs=dict(native=native, stress=curve),
                ninth_test_rows=280, ninth_mean_rows=70, gamma_rows=len(nt),
                auxiliary_checks=len(check), worst_auxiliary=max(check, key=lambda r: r['max_abs']),
                secondary_local_stageB_shards=64 if CACHED.is_dir() else 0,
                archive=dict(index='replay/index.json', sha256=sha(folder / 'index.json'),
                             files=len(stored), retention='external, retain for review',
                             schema='stage_Test.modes.jsonl.gz with test, offset, db, spectrum, '
                             'K, method, gate, hits, reference_count, pred, links, metric. '
                             'Each pred has f, z, orders, six [real,imag] pairs. '
                             'Raw K8 metric.loh in this log is pre-drop and not an endpoint. '
                             'The historical stage_Test.json scores use loo7 for K8.'))


def main():
    require_pass(RUN / 'run_manifest.json')
    require_pass(RUN / 'flightcheck.json')
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    require(len(sys.argv) <= 2 and 1 <= workers <= 12, 'legacy.py [workers:1-12]')
    folder = work() / 'replay'
    folder.mkdir(exist_ok=True)
    require(not (RES / 'eth_v0c.json').exists(), 'V0c already certified')
    os.environ['ETH_WORK'] = str(folder)
    result = []
    started = time.perf_counter()
    # Keep both L01 axes, critical Test 26, and first 9-hit Test 4 ahead of the rest.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for block in (PILOT, [i for i in range(1, 33) if i not in PILOT]):
            todo = iter(block)
            pending = set()
            for _ in range(min(workers, len(block))):
                pending.add(pool.submit(replay, next(todo)))
            while pending:
                done = next(as_completed(pending))
                pending.remove(done)
                result.append(done.result())
                print('V0c ETH', len(result), '/32', round(time.perf_counter()-started, 1),
                      's elapsed', flush=True)
                if (item := next(todo, None)) is not None:
                    pending.add(pool.submit(replay, item))
            if block == PILOT:
                pilot = time.perf_counter() - started
                print('V0c pilot passed', PILOT, 'seconds', round(pilot, 1), flush=True)
    result.sort(key=lambda z: z['test'])
    doc = summarize(folder, result)
    doc.update(workers=workers, pilot_tests=PILOT, pilot_seconds=pilot,
               elapsed_seconds=time.perf_counter() - started)
    save(RES / 'eth_v0c.json', doc)
    print('PASS V0c ETH', doc['totals'], doc['identity_audit'], flush=True)


if __name__ == '__main__':
    gate('V0c ETH', main)
