"""Run boundary, paths and deterministic records. This module never loads a model."""
from __future__ import annotations
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

RUN = Path(__file__).resolve().parent
B = RUN.parents[1]
ETH = B / 'eth_multi_sensor'
PLAN = B / 'validation_plan_20261231'
REVIEW = B / 'research_review_20261231'
EB = B / 'eb_calib'
H = B.parent
ROOT = B.parents[4]
RES = RUN / 'results'
PIN = 'd38d028d46479fe63d2c90649469a1200508a432'
BOUNDARY = dict(training=0, strict_single_channel=True, third_specimen_sealed=True,
                third_specimen_accessed=False, stages=['V0', 'V1'],
                V2_started=False, V3_started=False, V4_started=False, V5_started=False)
for key in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
sys.path[:0] = [str(x) for x in (ETH, PLAN, REVIEW)]
sys.dont_write_bytecode = True


def require(condition, reason):
    if not condition:
        raise RuntimeError(str(reason))


def work():
    dst = Path(os.environ['V01_CACHE']).resolve()
    require(not dst.is_relative_to(ROOT) and not any((p/'.git').exists()
            for p in (dst, *dst.parents)), 'An external cache outside Git is required')
    dst.mkdir(exist_ok=True, parents=True)
    return dst


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def raw(rel):
    p = ROOT / rel
    require(p.resolve().is_relative_to(ROOT) and not Path(rel).is_absolute(), rel)
    return p.read_bytes() if p.is_file() else git('cat-file','blob',PIN+':'+rel)


def read(path):
    return json.loads(Path(path).read_bytes())


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, data):
    path = Path(path)
    require(path.resolve().is_relative_to(RUN) or path.resolve().is_relative_to(work()), path)
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(path.suffix+'.partial')
    temp.write_bytes(data)
    temp.replace(path)


def save(path, obj):
    write(path,(json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True,
                           indent=2, default=lambda v: v.item())+'\n').encode())


def table(path, records):
    records = list(records)
    require(records, f'Empty table {path}')
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator='\n')
    writer.writeheader()
    for r in records:
        require(r.keys() == records[0].keys(), ('columns',path,list(r)))
        writer.writerow(r)
    write(path, out.getvalue().encode())


def gate(name, fn):
    """Record a hard failure once. Never advance to another stage on error."""
    hold = RUN / 'HOLD.json'
    require(not hold.exists(), 'HOLD already exists')
    require(__debug__, 'Do not disable assertions')
    try:
        return fn()
    except Exception as exc:
        import traceback
        save(hold, dict(**BOUNDARY, failed_gate=name, plan=PIN, error=str(exc),
                        kind=type(exc).__name__, trace=traceback.format_exc().replace(
                            str(ROOT), '<repo>').replace(str(Path.home()), '<home>')))
        raise


def require_pass(path):
    rec = read(path)
    require(rec['passed'] and rec['plan'] == PIN and not (RUN/'HOLD.json').exists(), path)
    return rec
