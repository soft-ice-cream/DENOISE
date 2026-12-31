"""V3b only. New rows and large audit data never share V1's write namespace."""
from __future__ import annotations
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import traceback

RUN = Path(__file__).resolve().parent
V1 = RUN.parent / 'v01_d38d028d_20261231'
BASE = RUN.parents[1]
ROOT = BASE.parents[4]
PLAN = BASE / 'validation_plan_20261231'
DESIGN = BASE / 'post_v1_roadmap_20261231'
ETH = BASE / 'eth_multi_sensor'
APPROVAL = '7efd3f7885cbd0e0fb459aa4b77d5fd414009846'
PIN = 'd38d028d46479fe63d2c90649469a1200508a432'
PREV = '04ac6dc7948c0581e8ce6133e0b5e46803c95521'
V1_SHA = '65fe58e760d4d2b72b85e53380403b45c50df460052aa850c5ad8d8222ad8456'
CACHE = Path(os.environ.get('V3B_CACHE', '.')).resolve()
OLD = Path(os.environ.get('V01_CACHE', '.')).resolve()
DATA = Path(os.environ.get('ETH_DATA_DIR', '.')).resolve()
LIMITS = dict(pLSCF=3424, regular_LSFD=6848, fixed_LSFD=52640)
AB = ('Wsingle', 'W-EBP', 'B01.s0', 'B11.s0', 'SC-Tune.s0')
BOTH = ('B11.s0', 'B11.s1')
VARIANTS = {'half': BOTH, 'double': BOTH, 'A': AB, 'B': AB}
SCOPE = dict(stage='V3b', training=0, strict_single_channel=True, third_specimen_sealed=True,
             third_specimen_accessed=False, model_updates=0, extra_arms=False,
             V5a_started=False, V3a_started=False, V3c_started=False, V4_started=False,
             V2_started=False, V5c_started=False, auto_advance=False, QTF_run=False,
             native_only=True, K=1, reference='R4_short', deployment_B=False)
for _key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
sys.dont_write_bytecode = True
sys.path[1:1] = [str(V1), str(ETH), str(PLAN), str(BASE/'research_review_20261231')]


def require(condition, reason):
    if not condition:
        raise RuntimeError(str(reason))


def external():
    for name, p in [('ETH_DATA_DIR', DATA), ('V01_CACHE', OLD), ('V3B_CACHE', CACHE)]:
        require(os.environ.get(name) and not p.is_relative_to(ROOT)
                and not any((q/'.git').exists() for q in (p, *p.parents)), name)
    require(all(not x.is_relative_to(y) for x in (DATA, OLD, CACHE)
                for y in (DATA, OLD, CACHE) if x != y) and len({DATA, OLD, CACHE})==3, 'cache isolation')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for buf in iter(lambda:f.read(1<<20), b''):
            h.update(buf)
    return h.hexdigest()


def match(p, expected):
    actual = sha(p)
    require(expected == actual, ('SHA-256', Path(p).name, expected, actual))


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, data):
    path = Path(path).resolve()
    if not path.is_relative_to(RUN):
        external()
        require(path.is_relative_to(CACHE), ('write scope', path.name))
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(path.name+'.part')
    tmp.write_bytes(data)
    tmp.replace(path)


def save(path, obj):
    blob = json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      indent=2, default=lambda x:x.item())+'\n'
    write(path, blob.encode())


def table(path, records):
    records = list(records)
    require(records, ('empty table',Path(path).name))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(records[0]), lineterminator='\n')
    w.writeheader()
    for r in records:
        require(r.keys()==records[0].keys(), ('columns',path,r.keys()))
        w.writerow(r)
    write(path,buf.getvalue().encode())


def packed(path, **arrays):
    import numpy as np
    buf=io.BytesIO()
    require(all(not np.asarray(x).dtype.hasobject for x in arrays.values()),'unsafe array')
    np.savez_compressed(buf,**arrays)
    write(path,buf.getvalue())


def verify_files(folder, files):
    path = Path(folder).resolve()
    for k, h in files.items():
        p = (path/k).resolve()
        require(p.is_relative_to(path), ('unexpected path',k))
        match(p, h)


def checkpoint(name):
    check = read(RUN/name)
    require(check['passed'] and check['stage']=='V3b' and check['approval']==APPROVAL, name)
    verify_files(RUN, check['sources'])
    return check


def snapshot(names):
    return {name:sha(RUN/name) for name in names}


def gate(name, fn):
    fail = RUN/'HOLD.json'
    require(not fail.exists(), 'An active HOLD prohibits further execution')
    try:
        require(__debug__, 'Assertions must be enabled')
        external()
        return fn()
    except BaseException as err:
        def scrub(s):
            for p, label in ((ROOT,'repo'),(CACHE,'new'),(OLD,'old'),(DATA,'ETH'),(Path.home(),'home')):
                s=s.replace(str(p),'<'+label+'>').replace(p.as_posix(),'<'+label+'>')
            return s
        save(fail,dict(**SCOPE, failed_stage=name, approval=APPROVAL, plan=PIN, error=scrub(str(err)),
                       kind=type(err).__name__, trace=scrub(traceback.format_exc())))
        raise


def pool(fn, n, label):
    import multiprocessing as mp
    start = time.monotonic()
    results = []
    with mp.get_context('spawn').Pool(n) as p:
        for rec in p.imap_unordered(fn, list(range(1,33)), chunksize=1):
            results.append(rec)
            print(label,len(results),'/32 T%02d'%rec['test'],round(time.monotonic()-start,2),'s',flush=True)
    results.sort(key=lambda r:r['test'])
    require([r['test'] for r in results]==list(range(1,33)),(label,'missing shard'))
    return results
