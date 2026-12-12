"""Verified BASE20 q bridge. No NumPy or no_grad in forward."""
from __future__ import annotations
import hashlib
import importlib.util
import sys
from pathlib import Path
import torch
from torch import nn
import numpy as np
import json

ROOT=Path(__file__).resolve().parents[2]
V8_PATH=ROOT/'experiments/hammer_highfreq_offpeak_v8/run.py'
EXPECTED='44c6f204afce1eff13d47df96be6abd530ddfbdfb92b04f567c76fc08e0d4ee7'

def _module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

V8=_module('v13_v8',V8_PATH)
P=V8.P
CK=Path(P.S.C.CK)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

class BaseQ(nn.Module):
    def __init__(self,device='cuda'):
        super().__init__()
        if sha(CK)!=EXPECTED:raise RuntimeError('BASE20 source SHA mismatch')
        self.net=P.net().to(device)
        self.sigma_data=float(self.net.sigma_data)
    def forward(self,u,sigma):
        if u.ndim!=3 or u.shape[1]!=1 or u.shape[-1]!=2048:
            raise ValueError('u must have shape [B,1,2048]')
        return P.q_tensor(self.net,u[:,0],sigma)[:,None,:]

def load_verified_base_q(device='cuda',trainable=False):
    b=BaseQ(device)
    b.requires_grad_(trainable)
    b.train(trainable)
    return b

def source_sigma_weight(sigma):
    # Source F objective is ((F-F_DSM)^2/a). For sigma_data=1 this is exactly
    # the unweighted (q+epsilon)^2 loss, because q residual=(F-F_DSM)/sqrt(a).
    return torch.ones_like(sigma)

def sample_original_clean(seed,count=8,impulse_seed=None):
    if count%2:raise ValueError('even count required for local/global pairing')
    # The BASE20 *training* law draws a separate signed impulse J for each
    # trace. P.S.clean is an older evaluation generator with fixed JREF.
    source=P.S.C.M.B.P
    r=np.random.default_rng(np.random.SeedSequence([seed]))
    rj=np.random.default_rng(np.random.SeedSequence([seed,7] if impulse_seed is None else [impulse_seed]))
    law=source.Law();theta=law.theta(r,count);h,detail=law.h(theta,r)
    j=source.drawJ(rj,count)
    x=(j[:,None]*h/float(P.S.C.M.SCALE)).astype(np.float32)
    branch=np.array([v['source'] for v in theta])
    truth=np.array([json.dumps({'f':v['f'].tolist(),'zeta':v['zeta'].tolist(),'m':len(v['f']),'J':float(j[k])},allow_nan=False) for k,v in enumerate(detail)])
    assert list(branch)==['local']*(count//2)+['global']*(count//2) and np.all(x[:,0]==0)
    return x,branch,truth

def run_verified_conditional_sampler(q_model,y,tau,rng_manifest,settings):
    raise NotImplementedError('V13 posterior stage not yet integrated')
