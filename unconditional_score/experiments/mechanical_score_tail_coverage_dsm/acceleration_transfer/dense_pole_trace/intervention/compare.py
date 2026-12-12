"""Calibrate the baseline and short-chain proposal; apply both once to new parents."""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import argparse
import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/"dense_pole_preservation"
sys.path.insert(0,str(OLD))
import assess
from rescue import propose
from evaluate import GRID, read, sha, write
from solver import acquisition, residue_fit, unit_force_scale

METHODS=("frozen_reference","reference","anchors","rescue")
SCALE=read(OLD.parent/"run01/scale/SCALE.json")["a"]
OLD_THRESHOLD=read(OLD/"results/THRESHOLDS.json")["rules"]["R1"]["control"]["threshold"]


def csv_out(p,rows,fields=None):
    with p.open("w", encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def signature():
    paths=[HERE/n for n in ("rescue.py","compare.py","METHOD.md","build_panels.py","data/manifest.json")]
    paths += [OLD/"results/THRESHOLDS.json", OLD/"assess.py", OLD/"readers.py", assess.ARCHIVE,
              OLD.parent/"direct_frf_modal/solver.py",OLD.parent/"all_mode_review/reconstruction.py",
              OLD.parent/"signals.py", OLD.parent/"run01/scale/SCALE.json"]
    return {str(p.relative_to(OLD.parents[3])):sha(p) for p in paths}


def panel(split):
    data=HERE/"data"/(split+".npz")
    pred=HERE/"predictions"/(split+".npz")
    manifest=read(pred.with_suffix(".json"))
    assert (sha(data)==manifest["input_sha256"] and sha(pred)==manifest["output_sha256"] and
            manifest["checkpoint_sha256"]=="7c6da332386eb1d807f6c82bf6e216f85d9c0df040189d613e9976d0e9205961")
    with np.load(data) as d, np.load(pred) as z:
        assert np.array_equal(d["parent"],z["parent"]) and np.array_equal(d["noisy"],z["raw"])
        assert len(d["parent"])==len(set(d["parent"]))==240
        return {k:d[k] for k in d.files}|{"control":z["control"]}


def to_frf(wave,impulse):
    return np.fft.rfft(np.asarray(wave,dtype=float))[acquisition.apparatus().force_mask]*(
        SCALE*unit_force_scale()/impulse)


def extract(h):
    module=assess.local_readers.extended_reader().archived
    full=np.zeros(len(module.FREQ),complex)
    full[module.MASK]=h
    roots,_=module.fit_curve(full,"")
    chains=module.stable_chains(roots,"")
    chains.sort(key=lambda r:r["frequency_Hz"]*np.sqrt(1-r["damping"]**2))
    fn=np.array([r["frequency_Hz"] for r in chains])
    z=np.array([r["damping"] for r in chains])
    f=fn*np.sqrt(1-z*z)
    a=2*np.pi*fn*z
    res,_,_=residue_fit(h,f,a)
    conf=np.array([assess.local_readers.longest_consecutive(r["orders"]) for r in chains],float)
    if len(f):
        basis,_=acquisition.designs(tuple(f),tuple(a))
        K=np.fft.rfft(basis,axis=0)[module.MASK]*unit_force_scale()[:,None]
        conf+=(2/np.pi)*np.arctan(abs(res)*np.linalg.norm(K,axis=0)/np.linalg.norm(h))
    accepted=[dict(reason="accepted",order=int(r["order"]),fd_hz=r["frequency_Hz"]*np.sqrt(1-r["damping"]**2))
              for r in roots if r["reason"]=="accepted"]
    return f,a,conf,accepted


def match(truth,estimated):
    errors=abs(truth[:,None]-estimated)
    a,b=linear_sum_assignment(np.where(errors<=1.,errors,1e6))
    return {int(x):int(y) for x,y in zip(a,b) if errors[x,y]<=1.}


def cutoff(scores,allowance):
    """Exclude score ties conservatively; None means there was no false event at any score."""
    if len(scores)<=allowance:
        return 0.
    return float(np.nextafter(sorted(scores,reverse=True)[allowance],np.inf))


def initial_thresholds(data,fits):
    invalid=[]
    for i,(f,_,confidence,_) in enumerate(fits):
        if data["group"][i]=="guard":
            continue
        truth=data["fd"][i,:data["n_modes"][i]]
        for t in sorted(set(confidence),reverse=True):
            estimated=f[confidence>=t]
            if len(match(truth,estimated))<len(estimated):
                invalid.append(t)
                break
    return dict(reference=cutoff(invalid,28),anchors=cutoff(invalid,14),frozen_reference=OLD_THRESHOLD)


def proposal(args):
    f,a,c,roots,h,raw,sigma,threshold=args
    use=c>=threshold
    return propose(GRID,h,raw,sigma,f[use],a[use],roots=roots)


def rescue_threshold(data,fits,props,anchor):
    invalid=[]
    baseline_false=0
    for i,((f,_,confidence,_),prop) in enumerate(zip(fits,props)):
        if data["group"][i]=="guard":
            continue
        truth=data["fd"][i,:data["n_modes"][i]]
        kept=f[confidence>=anchor]
        if len(match(truth,kept))<len(kept):
            baseline_false+=1
        elif prop:
            proposed=np.r_[kept,prop["fd"]]
            if len(match(truth,proposed))<len(proposed):
                invalid.append(prop["score"])
    assert baseline_false<=14
    return cutoff(invalid,28-baseline_false)


def score(data,hs,fits,props,rules):
    rec=[];poles=[];modes=[];proposals=[]
    for i,(h,(f,a,c,_),prop) in enumerate(zip(hs,fits,props,strict=True)):
        parent,group=str(data["parent"][i]),str(data["group"][i])
        if prop:
            proposals.append(dict(parent=parent,group=group,passed=int(prop["score"]>=rules["rescue"]),**prop))
        n=int(data["n_modes"][i])
        fd,alpha,res,peak=(data[k][i,:n] for k in ("fd","alpha","residues","mode_peak"))
        closest=np.argsort(fd); closest=closest[np.argmin(np.diff(fd[closest])):][:2] if n>1 else []
        weak=int(np.argmin(peak))
        clean=to_frf(data["x"][i],data["impulse"][i])
        for method in METHODS:
            keep=c>=rules["anchors" if method=="rescue" else method]
            freq,decay=f[keep],a[keep]
            add=method=="rescue" and prop is not None and prop["score"]>=rules["rescue"]
            if add:
                freq=np.r_[freq,prop["fd"]];decay=np.r_[decay,prop["alpha"]]
            residue,recon,_=residue_fit(h,freq,decay)
            matched=match(fd,freq)
            inverse={j:k for k,j in matched.items()}
            hit=len(matched);extra=len(freq)-hit
            base=dict(parent=parent,group=group,n_modes=n,method=method)
            rec.append(dict(**base,hit=hit,extra=extra,complete=int(hit==len(freq)==n),recall=hit/n,
                            any_extra=int(extra>0),pair_both=int(all(t in matched for t in closest)) if n>1 else None,
                            weakest=int(weak in matched),recon_error=np.linalg.norm(recon-clean)/np.linalg.norm(clean),
                            proposed=int(prop is not None),added=int(add),added_assigned=int(add and len(freq)-1 in inverse)))
            for j in range(len(freq)):
                poles.append(dict(**base,est=j,fd=freq[j],alpha=decay[j],residue=residue[j],
                                  target=inverse.get(j),new_short_chain=int(add and j==len(freq)-1)))
            for t in range(n):
                j=matched.get(t)
                modes.append(dict(**base,t=t,fd=fd[t],alpha=alpha[t],hit=int(j is not None),est=j,
                                  fd_mae=abs(freq[j]-fd[t]) if j is not None else None,
                                  alpha_mae=abs(decay[j]-alpha[t]) if j is not None else None,
                                  residue_error_relative_parent=abs(residue[j]-res[t])/max(abs(res)) if j is not None else None))
    return rec,poles,modes,proposals


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=["calibration","confirm"])
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    split=args.split
    out=HERE/split
    out.mkdir(exist_ok=True)
    if (out/"VERIFY.json").exists(): raise FileExistsError(out)
    lockpath=HERE/"LOCK.json"
    if split=="calibration" and lockpath.exists(): raise FileExistsError(lockpath)
    frozen=signature()
    if split=="confirm":
        lock=read(lockpath)
        if lock["files"]!=frozen or sha(HERE/"calibration/VERIFY.json")!=lock["calibration_verify_sha256"]:
            raise ValueError("Frozen protocol or calibration changed")
    data=panel(split)
    hs=[to_frf(w,j) for w,j in zip(data["control"],data["impulse"],strict=True)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fits=list(pool.map(extract,hs,chunksize=3))
        rules=initial_thresholds(data,fits) if split=="calibration" else lock["rules"]
        print(split,"native reader complete",flush=True)
        packs=[(*v,h,raw,sd,rules["anchors"]) for v,h,raw,sd in zip(fits,hs,data["noisy"],data["sigma"],strict=True)]
        props=list(pool.map(proposal,packs,chunksize=4))
    if split=="calibration":
        rules["rescue"]=rescue_threshold(data,fits,props,rules["anchors"])
    rec,poles,modes,proposals=score(data,hs,fits,props,rules)
    for key,rows in (("records",rec),("poles",poles),("modes",modes),("proposals",proposals)):
        csv_out(out/(key+".csv"),rows)
    totals={}
    for method in METHODS:
        rs=[r for r in rec if r["group"]!="guard" and r["method"]==method]
        assert len(rs)==192
        totals[method]={k:sum(r[k] for r in rs) for k in ("n_modes","hit","complete","extra","any_extra","pair_both","weakest","added","added_assigned")}
    if split=="calibration":
        assert totals["anchors"]["any_extra"]<=14 and all(totals[m]["any_extra"]<=28 for m in ("reference","rescue"))
    write(out/"VERIFY.json",dict(split=split,dense_totals=totals,parents=len(data["parent"]),
                                 source_files=frozen,native_fits=len(fits),proposed=len(proposals),
                                 input_sha256=sha(HERE/"data"/(split+".npz")),pred_sha256=sha(HERE/"predictions"/(split+".npz")),
                                 threshold_sha256=sha(lockpath) if split=="confirm" else None,
                                 outputs={p.name:sha(p) for p in out.glob("*.csv")}))
    if split=="calibration":
        write(lockpath,dict(files=frozen,rules=rules,calibration_verify_sha256=sha(out/"VERIFY.json")))
    print(split,totals,flush=True)


if __name__=="__main__":
    main()
