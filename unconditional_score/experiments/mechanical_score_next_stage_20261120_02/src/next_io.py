from pathlib import Path
import sys
import os

RUN=Path(__file__).resolve().parents[1]
EX=RUN.parent
PROJECT=EX.parent
ATTR=EX/'mechanical_score_attribution_20261119_03'
MATCH=EX/'mechanical_score_matched_prior_pivot_20261119_03'
sys.path.append(str(ATTR/'src'))
sys.path.append(str(MATCH/'src'))
from attribution_io import archive as unused_archive
from attribution_io import sha,digest,read,read_rows,npz,md_table,printnum,CK,CK_SHA,BANK,PILOT
import json
import csv
import numpy as np


def put(name,text):
    p=RUN/name
    t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(text,encoding='utf8')
    os.replace(t,p)


def save(name,z):
    put(name,json.dumps(z,ensure_ascii=False,allow_nan=False,indent=2)+'\n')


def table(name,rows):
    p=RUN/name
    tmp=p.with_suffix('.tmp')
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with tmp.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp,p)


def archive(name,**arrays):
    p=RUN/name
    tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**arrays)
    os.replace(tmp,p)


def inputs():
    s=read(ATTR/'logs/DELIVERY_VERIFICATION.json')
    assert s['state']=='PASS' and s['net_forwards']==s['updates']==0
    for name,h in read(ATTR/'logs/RUN_MANIFEST.json')['code'].items():
        assert sha(ATTR/'src'/name)==h,name
    f=[MATCH/f'results/{a}.npz' for a in ('QUERIES','FROZEN_T0_UNCONDITIONAL_ARRAYS','TRAINING_PRIOR_REFERENCE_CACHE')]
    f += [PILOT/'DATA/train.npz',PILOT/'DATA/train.jsonl',BANK/'mechanical_basis_and_templates.npz',CK,
          MATCH/'configs/CONFIRMATION_LOCK.json',MATCH/'results/MODEL_RELEASE.json',
          ATTR/'logs/DELIVERY_VERIFICATION.json',ATTR/'configs/PG_CONFIRMATION_LOCK.json',ATTR/'audit/PG_STRUCTURE_SPLIT.csv',
          ATTR/'results/PG_TEST_CLEAN.npz',ATTR/'reports/PG_CONFIRMATION_DESIGN.md',
          ATTR/'results/UNCONDITIONAL_DIRECTION_METRICS.csv',ATTR/'results/MECHANICAL_TASK_METRICS.csv',
          ATTR/'results/MECHANICAL_NEAR_AND_DECAY_SUMMARY.csv',ATTR/'results/ERROR_VS_POSTERIOR_GEOMETRY.csv']
    hashfile={p.relative_to(PROJECT).as_posix():sha(p) for p in f}
    old=read(ATTR/'audit/INPUT_HASHES.json')
    for p in f:
        k=p.relative_to(PROJECT).as_posix()
        if k in old: assert hashfile[k]==old[k],k
    save('audit/INPUT_HASHES.json',hashfile)
    assert sha(CK)==CK_SHA
    q,net,ref=map(npz,f[:3])
    assert np.array_equal(net['q']-ref['q'],net['error'])
    assert sha(f[0])==read(f[7])['queries_sha256']
    assert len(set(q['structure_sha256']))==32 and q['u'].shape==(11,64,2048)
    assert np.array_equal(q['u'],(q['clean'][None]+q['sigma'][:,None,None]*q['epsilon'][None]).astype(np.float32))
    assert np.array_equal(ref['basis'],npz(f[5])['basis'])
    return dict(q=q,net=net,ref=ref,templates=npz(f[5])['templates'],x=npz(f[3])['x'],hashes=hashfile)


def bins(ids):
    return [np.flatnonzero(ids==x) for x in np.unique(ids)]


def ci(values,groups,key,den=None):
    r=np.random.default_rng(key)
    n=len(groups)
    if n<2:
        return None,None
    idx=r.integers(0,n,size=(4000,n))
    x=np.array([values[g].sum() for g in groups])
    y=np.array([len(g) if den is None else den[g].sum() for g in groups])
    s=y[idx].sum(axis=1)
    vals=x[idx].sum(axis=1)[s>0]/s[s>0]
    return tuple(float(z) for z in np.quantile(vals,[.025,.975])) if len(vals) else (None,None)
