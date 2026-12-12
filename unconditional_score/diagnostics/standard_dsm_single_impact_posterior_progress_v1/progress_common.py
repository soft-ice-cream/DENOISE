"""Frozen source identities and atomic I/O for the 14k->20k DSM continuation."""
from __future__ import annotations
import hashlib,json,math,sys
from pathlib import Path
import numpy as np
import torch
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
sys.path.insert(0,str(ROOT/'diagnostics/fixed_mechanical_metric_dsm_v1'))
import metric_common as M
sys.path.insert(0,str(ROOT/'diagnostics/corrected_sigma_single_impact_posterior_v1'))
import posterior_common as P
SOURCE=ROOT/'diagnostics/fixed_mechanical_metric_dsm_v1/CHECKPOINTS/pair_14000.pt'
SOURCE_SHA='0eecb653ab26c762b813ef6d025e8cfa9ccde34bb19a33e5c158f21a91455192'
EMA_SHA='73d304e3721d56f166ac27f6aa1f5f1aa51a6b98d99999a250d7319009dbb85e'
SEED=731267113;N=2048;FS=512.;J=np.array([.7,-.9,1.1,-1.3],np.float64);JREF=M.B.JREF
SIG=np.array(sorted(set([.003,.005,.01,.025,.05,.1*JREF/1.3,.1*JREF/1.1,.1,.1*JREF/.9,.1*JREF/.7,1.])),np.float64)
RHO=(.01,.003)
def sha(p):return M.sha(Path(p))
def arrsha(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()
def rng(purpose):return np.random.default_rng(np.random.SeedSequence([SEED,purpose]))
def save(name,obj):M.write(D/name,obj)
def read(name):return M.read(D/name)
def npz(name,**arr):return M.save(D/name,**arr)
def source():
    assert sha(SOURCE)==SOURCE_SHA
    z=torch.load(SOURCE,map_location='cpu',weights_only=False)
    assert z['step']==14000 and z['new_step']==2000 and z['state']=='completed_training'
    assert z['stream']['updates']==2000
    assert M.B.B.L.R.parameter_hash(z['ema']['EUCLID'])==EMA_SHA
    state=z['optimizer']['EUCLID']['state']
    assert len(state)==134 and all(int(v['step'])==14000 for v in state.values())
    assert all(torch.isfinite(v).all() for k in ('model','ema') for v in z[k]['EUCLID'].values() if torch.is_tensor(v))
    return z
def model(state=None,device='cuda'):
    net=M.model().to(device)
    if state is not None:net.load_state_dict(state,strict=True)
    return net
def seal_check():
    m=read('SEALED_DATA_AND_RNG_MANIFEST.json')
    for name,digest in m['files'].items():assert sha(D/name)==digest,(name,'identity')
    return m
