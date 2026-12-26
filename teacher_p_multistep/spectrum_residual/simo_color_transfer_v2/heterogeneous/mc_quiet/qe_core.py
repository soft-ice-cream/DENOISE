"""Frozen inference and separate noise source, estimator, error function. No training."""
import os, sys, time, hashlib, json
from pathlib import Path
import numpy as np
from numpy.linalg import norm
import pandas as pd
import torch
import mfbench as old
import mfmodel as mm
from mfdata import ps, sha, read, dump, tr, power, torch, SEEDS
from teacher_p.model import _inference_context
import marginal_noise as mn
from adapter import verify_net,smooth
from probe_wh import roll
HERE=Path(__file__).resolve().parent
PAST=HERE.parent/'mc_fidelity'
PATH=HERE/'artifacts'
PT=PAST/'artifacts'
PRE_SHA='222ef229f2960e016f3516ea540242b7c72a2bf4ea23e2973744db8d52c06e92'
BASE='be770015d46523c06bfae5be406521e58056c302'
SIZES=(1,4,16,64)
TAGS=['W','Mx','X','R']
PARTS=['T0','T1']+['F'+str(i) for i in range(4)]+['Q%02d'%i for i in range(12)]
DIMS=2048
CH=1025
def verify():
    assert sha(PAST/'MANIFEST.json')==PRE_SHA
    m=read(PAST/'MANIFEST.json')
    assert m['updates']==2048 and m['f1_cells']==95
    for k,h in m['sha256'].items():
        assert sha(PAST/k)==h,k
    assert ps.teacher==read(PT/'mftrain/OK.json')['teacher']
    assert sum(int(b['step'])==512 for b in m['checkpoints'])==4
    return m
def finish(dest,scripts,**other):
    import platform
    files={p.relative_to(dest).as_posix():sha(p) for p in sorted(dest.rglob('*')) if p.is_file() and p.name not in ('OK.json','console.log')}
    assert not (dest/'OK.json').exists()
    deps={p:sha(HERE/p) for p in ['PROTOCOL.md',*scripts]}
    dump(dest/'OK.json',dict(base=BASE,head=os.environ['GITHUB_SHA'],updates=0,part=dest.name,previous=PRE_SHA,
        machine=platform.machine(),files=files,code=deps,**other))
def check(name):
    d=PATH/name
    info=read(d/'OK.json')
    assert info['updates']==0 and info['previous']==PRE_SHA and info['part']==name
    for k,h in info['files'].items():assert sha(d/k)==h,k
    for k,h in info['code'].items():assert sha(HERE/k)==h,k
    return info
def models(include_b=False):
    mm.cpu()
    net,_=mm.frozen()
    variants={}
    for name in ['A0','A1']+(['B0','B1'] if include_b else []):
        path=PT/'mftrain'/name/'weights_0512.pt'
        m=torch.load(path,weights_only=True,map_location='cpu')
        assert m['seed']==SEEDS[int(name[-1])] and m['step']==512 and m['arm']==name[0]
        assert m['teacher']==ps.teacher and m['seen']==196608
        a=tr.Head()
        a.load_state_dict(m['state'],strict=True)
        assert tr.weight_hash(a)==m['model_hash']
        variants[name]=a.eval().requires_grad_(False)
    return net,variants
def modelcheck(net,variants):
    verify_net(net)
    ref=read(PT/'mftrain/OK.json')
    for n,x in variants.items():
        assert tr.weight_hash(x)==ref['results'][old.TESTS.index(n)]['events'][-1]['weights']
        assert not x.training and not any(p.requires_grad for p in x.parameters())
def odd_teacher(net,y):
    z=torch.from_numpy(np.ascontiguousarray(y,dtype=np.float32))
    s=torch.full((len(y),),.03,dtype=torch.float32)
    with _inference_context(net.templates.device):
        return torch.cat([net._control(a,b) for a,b in zip(z.split(16),s.split(16),strict=True)]).numpy()
@torch.inference_mode()
def infer(net,heads,jobs):
    raw=np.stack([y for y,k in jobs])
    if all(not np.any(k) for y,k in jobs):
        return {n:raw.copy() for n in ['raw','Wjoint','MC',*heads]},0
    assert np.isfinite(raw).all()
    z,d,views=mm.project(jobs)
    base=dict(raw=raw,Wjoint=np.stack([mn.joint(y,k) for y,k in jobs]))
    signs=[]
    for u in (z,-z):
        c=odd_teacher(net,u)
        args=[torch.from_numpy(q) for q in mm.input_args(u,c,d)]
        pred={'MC':c,**{n:mm.launch(h,args).numpy() for n,h in heads.items()}}
        if np.all(d==1):assert all(np.array_equal(c,b) for b in pred.values())
        signs.append(pred)
    for n in signs[0]:
        blocks=(.5*(signs[0][n].astype(float)-signs[1][n])).reshape(len(jobs),-1,2048)
        base[n]=np.stack([roll(v,w) for v,w in zip(blocks,views,strict=True)])
        assert base[n].shape==raw.shape and np.isfinite(base[n]).all()
    return base,2*len(z)

def herm(A):
    H=.5*(A+A.conj().transpose(0,2,1))
    H[[0,-1]]=H[[0,-1]].real
    return H
def regularized(S):
    z=herm(smooth(S,width=5))
    c=z.shape[1]
    u=np.eye(c)
    diag=z.real.diagonal(axis1=1,axis2=2)
    m=diag.mean(-1)
    assert m.min()>0
    return herm(.90*z+(.1*diag+1e-4*m[:,None])[:,:,None]*u)
def periodograms(quiet):
    # Frequency bins are two-sided variances of an orthonormal real-series FFT.
    q=np.asarray(quiet,dtype=float)
    assert q.ndim==3 and q.shape[-1]==2048 and np.isfinite(q).all()
    Y=mn.fft(q)
    return np.einsum('nif,njf->fij',Y,Y.conj(),optimize=True)/len(q)
def estimate(quiet,sizes=SIZES):
    # No signal, no true spectrum, no nominal SNR and no frequency masks.
    assert sorted(set(sizes))==list(sizes) and len(quiet)>=max(sizes)
    out={};last=0;total=0
    for n in sizes:
        total=total+periodograms(quiet[last:n])*(n-last)
        out['L'+str(n)]=regularized(total/n)
        last=n
    return out
def draw_quiet(K,seed,n):
    # Only the external noise generator sees K. Reconstruct real time series before estimation.
    H=np.linalg.cholesky(K)
    e=np.random.default_rng(seed).standard_normal((n,len(K[0]),2048))
    q=np.einsum('fij,njf->nif',H,mn.fft(e),optimize=True)
    return mn.inv(q)
def quiet_key(panel,uid,drive,hit,batch):
    return [295001,{'Q':1,'T':2,'F':3}[panel],int(uid),int(drive),int(hit),'OV'.index(batch)]
def quality(K,E,bins):
    mn.cov_check(E)
    vals=np.linalg.eigvalsh(K);v=np.linalg.eigvalsh(E)
    d=E-K;ab=np.max(abs(np.linalg.eigvalsh(d)),axis=1)
    # Generalised eigenvalues give the exact operator error for both whitenings.
    L=np.linalg.cholesky(K)
    y=np.linalg.solve(L,E)
    y=np.linalg.solve(L,y.conj().transpose(0,2,1))
    ev=np.linalg.eigvalsh(herm(y))
    assert ev.min()>0
    eps=abs(ev-1).max(1);white=abs(1./ev-1).max(1)
    out=dict(cov0=norm(mn.zero_lag(K)-mn.zero_lag(E))/norm(mn.zero_lag(K)))
    for pre,ix in [('all',np.arange(CH)),('band',bins)]:
        w=np.where((ix==0)|(ix==CH-1),1.,2.)
        def sq(a):return np.sum(w*(abs(a[ix])**2).sum((1,2)))
        delta=ab[ix].max();floor=vals[ix].min()
        rel=eps[ix];wh=white[ix]
        out.update({pre+'_'+k:z for k,z in dict(relF=np.sqrt(sq(d)/sq(K)),delta=delta,m=floor,ratio=delta/floor,
            small=int(delta<floor),cond=(v[ix,-1]/v[ix,0]).max(),epsilon50=np.median(rel),epsilon95=np.quantile(rel,.95),
            epsilonMax=rel.max(),white95=np.quantile(wh,.95),whiteMax=wh.max()).items()})
    return out
def dump_table(dest,key,data):
    df=data if isinstance(data,pd.DataFrame) else pd.DataFrame(data)
    assert len(df) and not np.isinf(df.select_dtypes(include='number').to_numpy()).any(),key
    df.to_csv(dest/(key+'.csv.gz'),index=False,float_format='%.12g',compression={'method':'gzip','mtime':0,'compresslevel':5})
