"""Read-only, outZ only. Instrument the frozen score chain after denoising."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import multiprocessing as mp
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import eval_full25k as replay
from full25k import (S0,S1,CTRL,HERE,H,JOINT,REPO,PRIMARY,SHARDS,check_training,parts,sha,read,save)
import diag25k_ckpt as ck
import diag25k_bias as bias
import diag25k_misses as misses
from model import spectrum,scale

e=replay.e
NAMES=(S0,S1)
ADD={S0:ck.P0,S1:ck.P1}


def models(panel):
    names=list(ck.SNAPSHOTS) if panel=="T" else list(NAMES)
    out={}
    for m in names:
        ck.identity(m)
        net=replay.AblationNet("B2-MMSE-TopK" if m in (CTRL,ck.SHORT_CTRL) else "B2-TimeOnly")
        net.load_state_dict(torch.load(ck.SNAPSHOTS[m],map_location="cpu",weights_only=True),strict=True)
        assert all(torch.isfinite(p).all() and p.dtype==torch.float32 for p in net.parameters())
        out[m]=net.eval().requires_grad_(False)
    return out


def post(y,s,x):
    from single import protect
    assert y.ndim==2 and y.shape==x.shape==(len(y),2048) and s.shape==(len(y),1025)
    assert np.isfinite(y).all() and np.isfinite(s).all() and (s>=0).all()
    z=y.copy()
    active=s.max(axis=1)>0
    if active.any():
        z[active]=protect(y[active],s[active],x[active])
    assert np.isfinite(z).all()
    return z


def preflight():
    torch.set_num_threads(1)
    check_training()
    e.runtime.backend()
    import single, mg_gate
    assert Path(single.__file__)==JOINT/"single.py"
    assert single.local is mg_gate.local and single.trust is mg_gate.trust
    assert Path(mg_gate.__file__)==H/"mc_guard/mg_gate.py"
    nets=models("Q")
    rng=np.random.default_rng(18447)
    y=rng.normal(size=(8,2048))
    s=np.exp(rng.normal(size=(8,1025))*.6-2)
    s[2::3]*=.01
    def trial(a,b):
        samples=replay.outputs(nets,a,b,Counter())
        return {m:post(a,b,x) for m,x in samples.items()}
    def rel(a,b):
        return float((np.linalg.norm(a-b,axis=-1)/np.linalg.norm(b,axis=-1)).max())
    def mx(a):
        return float(np.max(abs(a)))
    base=trial(y,s)
    odd=trial(-y,s)
    single_row=trial(y[:1],s[:1])
    zero=trial(y,0*s)
    sm=s.copy()
    sm[1::2]=0
    mixed=trial(y,sm)
    altered=trial(y*np.array([1]+[-19]*7)[:,None],s*np.array([1]+[7]*7)[:,None])
    solo=trial(np.vstack([y[:1],np.zeros_like(y[1:])]),s)
    factors={a:trial(y*a,s*a*a) for a in (.001,-3.7,1000.)}
    results={}
    for m in NAMES:
        u,k=[torch.tensor(x,dtype=torch.float32,requires_grad=True) for x in (y,s)]
        grads=torch.autograd.grad(nets[m](u,k,endpoint="outZ")[0].square().sum(),(u,k))
        assert all(g[0].norm()>0 and torch.isfinite(g).all() for g in grads)
        try:
            nets[m](u[:,None],k)
        except ValueError:
            pass
        else:
            raise AssertionError("Unexpected channel axis accepted")
        a=base[m]
        assert mx(a[0]-y[0])>1e-4
        fixed=dict(odd_max=mx(odd[m]+a),neighbor_change=mx(altered[m][0]-a[0]),
            isolated_same_width=mx(solo[m][0]-a[0]),zero_noise_max=mx(zero[m]-y),
            mixed_zero_max=mx(mixed[m][1::2]-y[1::2]),
            off_row_gradient_b2=max(float(g[1:].abs().max()) for g in grads))
        assert max(fixed.values())==0,fixed
        scales={str(f):rel(v[m],a*f) for f,v in factors.items()}
        one=rel(single_row[m],a[:1])
        active=rel(mixed[m][::2],a[::2])
        assert max(*scales.values(),one,active)<1e-4
        results[ADD[m]]=dict(fixed,relative_scale=scales,unpadded_single_vs_batch=one,
                             mixed_active_relative=active)
    print("Protect checks",results,flush=True)
    return results


def gains(y,k,item):
    # Mirror exactly the shared FP32 outZ initializer, including padded edge means.
    values=[]
    a,s=[torch.as_tensor(x,dtype=torch.float32) for x in (y,k)]
    for u,t in zip(a.split(8),s.split(8),strict=True):
        sig=scale(t)
        p=spectrum(u/sig).abs().square()
        smooth=torch.nn.functional.avg_pool1d(p[:,None],5,stride=1,padding=2)[:,0]
        values.append(((smooth-t/sig.square()).clamp_min(0)/(smooth+1e-8)).clamp_min(.05))
    x=item[3]
    shape=(x[:,:2] if item[0]=="Q" else x).shape
    return torch.cat(values).numpy().reshape(*shape[:-1],1025)


class Capture:
    """Transparent observer of frozen return values, including rejected pair indices."""
    def __init__(self,b):
        self.b=b
        self.observed=[]

    def __getattr__(self,k):
        return getattr(self.b,k)

    def estimate_modes(self,modes,freq,a):
        fit,res,found=self.b.estimate_modes(modes,freq,a)
        self.current=(a,fit)
        return fit,res,found

    def grade(self,ref,found,tol):
        result=self.b.grade(ref,found,tol)
        self.observed.append((*self.current,ref,found,result))
        return result


def ws(y,k):
    from adapter import wiener
    s=np.sqrt((2*k.sum(1)-k[:,0]-k[:,-1])/2048)
    d=k/s[:,None]**2
    d[np.max(abs(d-1),axis=1)<1e-12]=1.
    return wiener(y,s,d)


def measure(b,nets,data,noise,counts,rows,miss,peaks,bg):
    tag,y,k,item,_=data
    pn,_,_,x,force,modal,_=item
    assert tag["spectrum"] in PRIMARY
    low=tag["db"]==5
    q=pn=="Q"
    profile=q and tag["spectrum"]!="W" and (tag["db"],tag["cal"],tag["kind"]) in bias.CELLS
    detail=low and (pn=="F" or (q and tag["spectrum"]!="W"))
    signals=replay.outputs(nets,y,k,counts)
    for m in NAMES:
        signals[ADD[m]]=post(y,k,signals[m])
        counts["protected_waveforms"]+=len(y)
    if profile or not low:
        signals["raw"]=y
    if profile:
        signals["Wsingle"]=ws(y,k)
    if pn=="T":
        for m,v in ck.background(b,tag,item,signals,k).items():
            bg[m,tag["spectrum"]].append(v)
    observer=Capture(b)
    live=[]
    original=e.run_probe.denoise
    try:
        e.run_probe.denoise=lambda prepared,*unused:prepared
        e.evaluate(observer,signals,data,False,counts,live)
    finally:
        e.run_probe.denoise=original
    if detail:
        gain0=gains(y,k,item)
    if q:
        bins=b.ps.grid("Q")
        X,F=b.ps.tx(x,bins),b.ps.tx(force,bins)
        i,j,h=b.ps.p.folds[0]
        shape=x[:,:2].shape
        den=b.energy(b.ps.tx(noise.reshape(shape),bins)[:,[i,j]])
        assert den>0
        energy={m:b.energy(b.ps.tx(v.reshape(shape),bins)[:,[i,j]]-X[:,[i,j]])/den
                for m,v in signals.items()}
        if profile:
            h1={"truth":b.ps.p.weighted(X,F,[i,j])}
            counts["truth_h1"]+=1
            metrics={}
    for row,(a,fit,ref,resolved,graded) in zip(live,observer.observed,strict=True):
        m=row["method"]
        if q:
            row["energy"]=energy[m]
        if row["gate"]==3:
            if detail and m in NAMES:
                miss.extend(misses.extract(b,tag,row["holdout"],ref,resolved,graded[3],m,gain0,graded))
            if profile:
                assert b.ps.digest(a)==row["H1"] and row["holdout"]==h
                h1[m]=a
                metrics[m]=(b.err(a,h1["truth"]),b.err(fit,h1["truth"]),row["loh_err"])
        if low or row["gate"]==3:
            rows.append(row)
    if profile:
        extra=bias.extract(b,tag,x,force,modal[0],signals,metrics,h1=h1)
        counts["probe_refits"]+=sum(r["extra_calls"] for r in extra)
        peaks.extend(extra)


def worker(items):
    torch.set_num_threads(1)
    b=e.runtime.backend()
    nets=models(items[0][0][0])
    # Scope the unmodified full25k generator to the requested three spectra.
    replay.SPECTRA=PRIMARY
    counts=Counter()
    rows,miss,peaks,bg=[],[],[],defaultdict(list)
    for part,value in items:
        item=b.parent(80700+int(part[1:]),value) if part.startswith("Q") else value
        for data,noise in replay.observations(b,part,item,False):
            measure(b,nets,data,noise,counts,rows,miss,peaks,bg)
        print(part,item[1],counts,flush=True)
    return counts,rows,miss,peaks,bg


def run(shard,dest):
    assert __debug__ and os.environ.get("GITHUB_ACTIONS")=="true"
    assert os.environ["RUNNER_OS"]=="Linux" and not torch.cuda.is_available()
    assert shard in SHARDS
    checks=preflight()
    if shard.startswith("Q"):
        items=[(shard,i) for i in range(8)]
    else:
        b=e.runtime.backend()
        b.ps.cases=lru_cache(maxsize=2)(b.ps.cases)
        items=[(p,item) for p in sorted({r[0] for r in parts(shard)}) for item in b.preparation(p)]
        assert sorted((p,t[1]) for p,t in items)==parts(shard)
    n=min(4,len(items))
    counts=Counter()
    scores,misses_out,peak_out,bg=[],[],[],defaultdict(list)
    with ProcessPoolExecutor(n,mp_context=mp.get_context("spawn")) as pool:
        for c,r,m,p,groups in pool.map(worker,[items[j::n] for j in range(n)]):
            counts.update(c)
            scores.extend(r)
            misses_out.extend(m)
            peak_out.extend(p)
            for key,arr in groups.items():
                bg[key].extend(arr)
    dest.mkdir(exist_ok=True,parents=True)
    hashes={}
    for key,values in [("folds",scores),("ref",misses_out),("bias",peak_out)]:
        if values:
            path=dest/f"{shard}-{key}.csv.gz"
            pd.DataFrame(values).to_csv(path,index=False,lineterminator="\n",compression={"method":"gzip","mtime":0})
            hashes[path.name]=sha(path)
    extra=dict(params=ck.weights(),background=ck.finish(bg)) if shard=="T" else {}
    save(dest/f"{shard}.json",dict(training=0,endpoint="outZ",shard=shard,checks=checks,
        counts=dict(counts),files=hashes,source=os.environ["GITHUB_SHA"],run=os.environ["GITHUB_RUN_ID"],**extra))
    print(shard,counts,flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        preflight()
        ck.weights()
    else:
        run(sys.argv[1],Path(sys.argv[2]))
