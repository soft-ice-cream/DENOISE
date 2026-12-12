"""Frozen 20k source, independent random purposes, bounded atomic artifacts."""
from __future__ import annotations
import csv,hashlib,json,math,sys
from pathlib import Path
import numpy as np
import torch
D=Path(__file__).resolve().parent;ROOT=D.parents[1]
sys.path.insert(0,str(ROOT/'diagnostics/standard_dsm_single_impact_posterior_progress_v1'))
import progress_common as O
P=O.P;M=O.M;N=2048;SEED=731268211
CK=O.D/'CHECKPOINTS/euclid_20000.pt';SHA='44c6f204afce1eff13d47df96be6abd530ddfbdfb92b04f567c76fc08e0d4ee7'
EMA_SHA='1e20e67913f6266ec8502f16070ee044950986cd4ea3e749c2f3ce735dabbe83'
J=O.J;JREF=O.JREF;TAU=float(.1*JREF/1.1);RHO=(.01,.003)
SIG=(.003,.005,.01,.025,.05,TAU,.1,.3,1.)
def sha(p):return O.sha(p)
def arrsha(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def rng(p,*extra):return np.random.default_rng(np.random.SeedSequence([SEED,p,*extra]))
def read(name):return M.read(D/name)
def write(name,obj):M.write(D/name,obj)
def save(name,**a):M.save(D/name,**a)
def csvout(name,rows):
    if not rows:return
    with (D/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def source():
    assert sha(CK)==SHA
    z=torch.load(CK,map_location='cpu',weights_only=False)
    assert z['step']==20000 and z['stream']['updates']==8000
    assert M.B.B.L.R.parameter_hash(z['ema'])==EMA_SHA
    assert len(z['optimizer']['state'])==134 and all(int(v['step'])==20000 for v in z['optimizer']['state'].values())
    return z
def model(state=None,device='cuda'):
    z=source() if state is None else None
    net=O.model((z['model'] if z is not None else state),device=device)
    return net
def seal_check():
    m=read('SEALED_DATA_AND_RNG_MANIFEST.json')
    for n,h in m['files'].items():assert sha(D/n)==h,n
    return m
def charge(kind,n):
    a=read('COMPUTE_ACCOUNTING.json');a[kind]+=int(n)
    if a[kind]>a[kind+'_cap']:raise RuntimeError(f'{kind} budget exceeded')
    write('COMPUTE_ACCOUNTING.json',a)
def grid(v_hi,n):return np.geomspace(v_hi,.8*v_hi,n+1)
def cp_sigma(r,n):return np.exp(r.uniform(math.log(.003/math.sqrt(.8)),math.log(.1),n)).astype(np.float32)
