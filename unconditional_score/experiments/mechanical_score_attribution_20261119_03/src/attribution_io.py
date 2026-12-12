from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT.parent
PROJECT = EX.parent
PREV = EX / 'mechanical_score_matched_prior_pivot_20261119_03'
sys.path.append(str(PREV/'src'))
from matched_io import read,sha,digest,CK,CK_SHA,BANK,PILOT
import csv
import hashlib
import json
import os
import numpy as np


def put(path,value):
    path=ROOT/path
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(value,encoding='utf8')
    os.replace(tmp,path)


def save(path,value):
    put(path,json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def read_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def table(path,rows):
    path=ROOT/path
    tmp=path.with_suffix('.csv.tmp')
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with tmp.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp,path)


def archive(path,**arrays):
    p=ROOT/path
    t=p.with_suffix('.tmp')
    with t.open('wb') as f:
        np.savez_compressed(f,**arrays)
    os.replace(t,p)


def npz(path):
    with np.load(path,allow_pickle=False) as f:
        output={k:f[k] for k in f.files}
    for v in output.values():
        if v.dtype.kind in 'fc':
            assert np.isfinite(v).all(),path
    return output


def fnum(x):
    return None if x is None or not np.isfinite(x) else float(x)


def md_table(headers,rows):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join('---' for _ in headers)+'|',
        *['|'+'|'.join(str(v) for v in row)+'|' for row in rows]])


def printnum(x):
    return 'NA' if x is None else f'{x:.6g}'


def report_numbers(path):
    matches=re.findall(r'^\|([.0-9]+)\|([.0-9eE+\-]+)\|([.0-9eE+\-]+)\|([.0-9eE+\-]+)\|',path.read_text(encoding='utf8'),re.M)
    return {float(row[0]):row[1:] for row in matches}
