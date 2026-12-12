"""V16 fixed-source, counter-keyed mixture DSM utilities. No test data in training."""
from __future__ import annotations
import csv,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
H=Path(__file__).resolve().parent
ROOT=H.parents[1]
V14=ROOT/'experiments/v14r3_prospective_numeric_gate_20261114'
V15=ROOT/'experiments/v15_dual_prior_blend'
sys.path.insert(0,str(V14));sys.path.insert(0,str(V14.parent/'v14_prior_expansion_factorial_20261113'))
from v14_common import CK,EXPECTED,P,V8,record,rng,digest_array,source_check,backend,model,atomic_json,atomic_pt,append_jsonl,sha
SEEDS=(7311,9473)
PIS=(.25,.5,.75)
ARMS=('MIX25','MIX50','MIX75')
UPDATES=4000;BATCH=8;N=2048
STEPS=(0,500,1000,2000,3000,4000)
SOURCE_SHA={('FT_BASE',7311):'f111ebdbc8dc55efd7418b4eb453651fbd69b0bca0328660e2a0fea2c627dc7f',
            ('FT_BASE',9473):'61eb8ba15fdfae6d8c7b8ad281f8aa0083d638014b3cc497a588f4f15a25eb64',
            ('FT_GAIN',7311):'79122dd90af1da9094b87f311fdc514b376b3bdf2bdb7983679f1ddb78d99769',
            ('FT_GAIN',9473):'240cb8022c39d29fd95f5b7d629b222f78459745a78505ef980432288d2cc041'}
def arm_pi(arm):return {'MIX25':.25,'MIX50':.5,'MIX75':.75}[arm]
def writecsv(path,rows):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    if not rows:raise ValueError(f'empty CSV {p}')
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def readcsv(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def counter_state(seed,step):return {'seed':seed,'next_step':step+1,'namespace':'SeedSequence(seed,step,slot,0..12; mask namespace 40)','mask_rng_stateless':True}
def mixer_batch(seed,step,arm):
    pi=arm_pi(arm)
    order=rng(seed,step,0,40).permutation(BATCH)
    mask=np.zeros(BATCH,bool);mask[order[:int(BATCH*pi)]]=True
    xs=[];es=[];ss=[];metas=[];common=[]
    for slot in range(BATCH):
        x0,_,eps,sigma,m=record(seed,step,slot)
        a=np.float32(m['a_drawn'])
        clean=(a*x0).astype(np.float32) if mask[slot] else x0.copy()
        u=(clean+sigma*eps).astype(np.float32)
        if not np.isfinite(u).all() or not np.isfinite(clean).all():raise FloatingPointError('nonfinite mixer data')
        common.append(f'{m["x1_hash"]}:{m["epsilon_seed"]}:{m["sigma"]}:{m["a_drawn"]}:{slot}')
        mm={'seed':seed,'step':step,'slot':slot,'branch':m['branch1'],'x0_sha':digest_array(x0),
            'clean_sha':digest_array(clean),'input_sha':digest_array(u),'eps_sha':digest_array(eps),
            'sigma':float(sigma),'gain':float(a),'gain_mask':bool(mask[slot]),'mask_order':','.join(map(str,order)),
            'rms_x0':float(np.sqrt(np.mean(x0.astype(np.float64)**2))),
            'rms_gain':float(np.sqrt(np.mean((a*x0).astype(np.float64)**2))),
            'rms_clean':float(np.sqrt(np.mean(clean.astype(np.float64)**2)))}
        xs.append(u);es.append(eps);ss.append(sigma);metas.append(mm)
    digest=hashlib.sha256('|'.join(common).encode()).hexdigest()
    return np.stack(xs),np.stack(es),np.asarray(ss,np.float32),metas,digest
def optimizer_steps(opt):
    z=[int(v['step']) for v in opt.state.values() if 'step' in v]
    return sorted(set(z))
def state_digest(state):
    h=hashlib.sha256()
    for k in sorted(state):
        v=state[k]
        if torch.is_tensor(v):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def checkpoint_path(arm,seed,step=None):
    p=H/'TRAIN/checkpoints'/f'{arm}_{seed}'
    return p/('last.pt' if step is None else f'step_{step:04d}.pt')
