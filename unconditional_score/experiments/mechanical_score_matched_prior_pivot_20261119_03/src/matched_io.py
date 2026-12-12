import csv
import hashlib
import json
import os
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
EX = RUN.parent
PROJECT = EX.parent
PILOT = EX / 'mix26_training_repair'
LONG = EX / 'mix26_long_training'
PREVIOUS = EX / 'mechanical_score_reference_repair_20261118'
BANK = EX / 'next_stage_lineage_and_score_gap_diagnosis/WORK_PACKAGE_C'
CK = LONG / 'checkpoints/seed_7311/last.pt'
CK_SHA = '6c1413c3968ba411712caa400fce08e19141b66431ce5547fa055e10b007921c'
EMA_SHA = '8fa974870b024379a31a8180216b43e44eed792b9732d2c9bfbb44d9084fd798'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, value):
    path = RUN / path
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(value, encoding='utf-8')
    os.replace(tmp, path)


def save(path, value):
    write(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def table(path, rows):
    path = RUN / path
    tmp = path.with_suffix('.csv.tmp')
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
        return h.hexdigest()


def digest(a):
    return hashlib.sha256(a.tobytes(order='C')).hexdigest()


def archive(path, **arrays):
    path = RUN / path
    tmp = path.with_suffix('.tmp')
    import numpy as np
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)
