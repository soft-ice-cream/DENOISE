"""Blind complex FRF evaluation of frozen one-step acceleration denoisers."""
import os
for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var] = "1"
import argparse
import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
ACC = HERE.parent
sys.path.insert(0, str(ACC/"direct_frf_modal"))
from solver import acquisition as acq, fit_frf, unit_force_scale, ARCHIVE

ARMS = ("clean","raw","frozen","control","candidate")
STRATA = ("dense5","dense8","guard")
MATCH = 1.
LOCAL = 3.
GRID = np.arange(10.,220.25,.25)
DRAWS = 2500
SEED = 2026120247
RECORD_METRICS = ("complete","recall","hit","miss","extra","any_extra","empty","pair_both",
                  "weakest_hit","clean_visible_recall",
                  "wave_mse","signal_frf_rel","recon_frf_rel","weak_signal_local","weak_recon_local")
CONTRASTS = (("frozen","candidate"),("control","candidate"),("frozen","control"),
             ("raw","frozen"),("raw","candidate"))
COMMON = ("fd_error_hz","alpha_error","zeta_error_pp","residue_error_norm")


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as s:
        for b in iter(lambda:s.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def write(p,value):
    p.write_text(json.dumps(value,indent=2,allow_nan=False,ensure_ascii=False),encoding="utf8")


def table(p,rows):
    with p.open("w",encoding="utf-8-sig",newline="") as s:
        w=csv.DictWriter(s,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rel(h,ref):
    return float(np.linalg.norm(h-ref)/np.linalg.norm(ref))


def blind(spectra):
    """The fit worker sees complex spectra only, identically for every arm."""
    return [fit_frf(GRID,h) for h in spectra]


def read_set(split):
    scale_p=ACC/"run01/scale/SCALE.json"
    scale=float(read(scale_p)["a"])
    dp=HERE/"data"/(split+".npz")
    pp=HERE/"predictions"/(split+".npz")
    with np.load(dp,allow_pickle=False) as z, np.load(pp,allow_pickle=False) as preds:
        parents=z["parent"].astype(str)
        if len(set(parents))!=len(parents) or not np.array_equal(preds["parent"].astype(str),parents):
            raise ValueError("Parent order and uniqueness")
        x=z["x"].reshape(len(parents),2048)
        y=z["noisy"].reshape(x.shape)
        predictions={a:preds[a].reshape(x.shape) for a in ARMS[1:]}
        if not np.array_equal(predictions["raw"],y):
            raise ValueError("Raw prediction used a different noise realization")
        if not all(np.isfinite(w).all() for w in [x,*predictions.values()]):
            raise ValueError("Non-finite acceleration")
        out=[]
        physical=acq.apparatus()
        factor=unit_force_scale()
        for i,parent in enumerate(parents):
            nm=int(z["n_modes"][i])
            group=str(z["group"][i]); branch=str(z["branch"][i])
            if group not in STRATA or not np.isfinite(z["impulse"][i]) or not z["impulse"][i]:
                raise ValueError((group,z["impulse"][i]))
            fd,alpha,res=[z[k][i,:nm].astype(float) for k in ("fd","alpha","residues")]
            if np.any(fd<=0) or np.any(alpha<=0) or not np.all(np.isfinite(res)):
                raise ValueError("Invalid physical reference")
            wave=np.stack([x[i],*(predictions[a][i] for a in ARMS[1:])]).astype(float)
            h=np.fft.rfft(wave,axis=1)[:,physical.force_mask] * (scale*factor/float(z["impulse"][i]))
            design,_=acq.designs(tuple(fd),tuple(alpha))
            parts=(np.fft.rfft(design,axis=0)[physical.force_mask]*factor[:,None]) * res[None,:]
            closure=rel(parts.sum(axis=1),h[0])
            if not closure<5e-5:
                raise ValueError((parent,"physical calibration mismatch",closure))
            ords=np.argsort(fd,kind="stable")
            if nm>=2:
                j=np.argmin(np.diff(fd[ords]))
                pair=tuple(map(int,ords[j:j+2]))
            else:
                pair=()
            weak=int(np.argmin(np.max(abs(parts),axis=0)))
            out.append((dict(parent=parent,group=group,branch=branch,n_modes=nm),
                        fd,alpha,res,closure,weak,pair,h,((wave-wave[0])**2).mean(axis=1)))
    return out,dict(data=sha(dp),predictions=sha(pp),normalization=sha(scale_p))


def score(obs,res_list):
    meta,fd,alpha,r,closure,weak,pair,hs,wave_mse=obs
    truth=hs[0]
    modes,poles,records=[],[],[]
    zeta=alpha/np.hypot(alpha,2*np.pi*fd)
    local=abs(GRID[:,None]-fd[None,:])<=LOCAL
    clean_seen=set()
    for arm,estimate,h,wm in zip(ARMS,res_list,hs,wave_mse,strict=True):
        est=estimate["fd_hz"]
        dst=abs(fd[:,None]-est[None,:])
        i,w=linear_sum_assignment(np.where(dst<=MATCH,dst,1e6))
        match={int(t):int(a) for t,a in zip(i,w) if dst[t,a]<=MATCH}
        # Independent maximum-cardinality check for the one-dimensional tolerance graph.
        ordered_fd,ordered_est=np.sort(fd),np.sort(est)
        left=right=count=0
        while left<len(ordered_fd) and right<len(ordered_est):
            gap=ordered_fd[left]-ordered_est[right]
            if abs(gap)<=MATCH:
                count+=1; left+=1; right+=1
            elif gap<0:
                left+=1
            else:
                right+=1
        if count!=len(match):
            raise ValueError("Matching did not attain maximum cardinality")
        if arm=="clean":
            clean_seen=set(match)
        inverse={a:t for t,a in match.items()}
        reco=estimate["h_reconstructed"]
        n=len(match); extra=len(est)-n
        m=dict(**meta,arm=arm)
        records.append(dict(**m,weak_index=weak,closest_indices=",".join(map(str,pair)),
            n_est=len(est),complete=int(len(est)==len(fd)==n),recall=n/len(fd),
            hit=n,miss=len(fd)-n,extra=extra,any_extra=int(extra>0),empty=int(len(est)==0),
            pair_both=int(all(t in match for t in pair)) if pair else None,
            weakest_hit=int(weak in match),
            clean_visible_recall=len(clean_seen.intersection(match))/len(clean_seen) if clean_seen else None,
            wave_mse=wm,signal_frf_rel=rel(h,truth),recon_frf_rel=rel(reco,truth),
            weak_signal_local=rel(h[local[:,weak]],truth[local[:,weak]]),
            weak_recon_local=rel(reco[local[:,weak]],truth[local[:,weak]])))
        for t in range(len(fd)):
            a=match.get(t)
            modes.append(dict(**m,t=t,fd=fd[t],alpha=alpha[t],residue=r[t],
                weak_min_peak=int(t==weak),nearest_pair=int(t in pair),hit=int(a is not None),est=a,
                fd_error_hz=abs(est[a]-fd[t]) if a is not None else None,
                alpha_error=abs(estimate["alpha"][a]-alpha[t]) if a is not None else None,
                zeta_error_pp=100*abs(estimate["zeta"][a]-zeta[t]) if a is not None else None,
                residue_error_norm=abs(estimate["residue"][a]-r[t])/max(abs(r)) if a is not None else None,
                signal_local_frf_rel=rel(h[local[:,t]],truth[local[:,t]]),
                recon_local_frf_rel=rel(reco[local[:,t]],truth[local[:,t]])))
        for a in range(len(est)):
            poles.append(dict(**m,est=a,fd_est=est[a],alpha_est=estimate["alpha"][a],
                zeta_est=estimate["zeta"][a],residue_est=estimate["residue"][a],target=inverse.get(a)))
    return records,modes,poles


def summaries(records,modes):
    parents=list(dict.fromkeys(v["parent"] for v in records))
    record={(v["parent"],v["arm"]):v for v in records}
    mode={(v["parent"],v["arm"],v["t"]):v for v in modes}
    sets={g:[p for p in parents if record[p,"clean"]["group"]==g] for g in STRATA}
    sets["dense_combined"]=sets["dense5"]+sets["dense8"]
    assert len(sets["dense5"])==len(sets["dense8"])
    # Secondary diagnostic: can noisy/denoised FRFs retain a list which was
    # completely recoverable from this same physical clean FRF?
    for group in ("dense5","dense8","guard"):
        kept=[p for p in sets[group] if record[p,"clean"]["complete"]]
        if kept:
            sets[group+"_clean_complete"]=kept
    desc=[]; contrast=[]
    for key,ids in sets.items():
        assert ids
        ns=np.array([record[p,"clean"]["n_modes"] for p in ids])
        for a in ARMS:
            rows=[record[p,a] for p in ids]
            values={m:np.mean(y) if (y:=[r[m] for r in rows if r[m] is not None]) else None for m in RECORD_METRICS}
            desc.append(dict(group=key,arm=a,parents=len(ids),true_modes=int(sum(ns)),
                complete_count=sum(r["complete"] for r in rows),hit_count=sum(r["hit"] for r in rows),
                extra_count=sum(r["extra"] for r in rows),any_extra_count=sum(r["any_extra"] for r in rows),
                **values))
        strata=[(record[p,"clean"]["group"],nn) for p,nn in zip(ids,ns)]
        rng=np.random.default_rng(SEED+list(sets).index(key))
        weights=np.zeros((DRAWS,len(ids)),int)
        for stratum in sorted(set(strata)):
            index=[i for i,v in enumerate(strata) if v==stratum]
            weights[:,index]=rng.multinomial(len(index),[1/len(index)]*len(index),size=DRAWS)
        for before,after in CONTRASTS:
            common=[[t for t in range(nm) if mode[p,before,t]["hit"] and mode[p,after,t]["hit"]]
                    for p,nm in zip(ids,ns)]
            for metric in (*RECORD_METRICS,*COMMON):
                if metric in COMMON:
                    matrix=[[np.mean([mode[p,a,t][metric] for t in chosen]) if chosen else np.nan
                             for a in (before,after)] for p,chosen in zip(ids,common)]
                    count=sum(map(len,common))
                else:
                    matrix=[[record[p,a][metric] for a in (before,after)] for p in ids]
                    count=None
                x=np.asarray(matrix,dtype=float)
                valid=np.isfinite(x).all(axis=1)
                if valid.any():
                    a,b=x[valid].T
                    w=weights[:,valid]
                    denominator=w.sum(axis=1)
                    boot=(w@(b-a))[denominator>0]/denominator[denominator>0]
                    ab=np.mean(a),np.mean(b)
                    delta=np.mean(b-a)
                    lo,hi=np.quantile(boot,[.025,.975]) if len(a)>=8 else (None,None)
                else:
                    ab=(None,None);delta=lo=hi=None
                contrast.append(dict(group=key,before=before,after=after,metric=metric,
                    paired_parents=int(sum(valid)),common_modes=count,old=ab[0],new=ab[1],difference=delta,
                    lo95=lo,hi95=hi))
    return desc,contrast


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("split",choices=("dev","confirm"))
    ap.add_argument("--workers",type=int,default=4)
    args=ap.parse_args()
    out=HERE/"results"/args.split
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    lock=HERE/"models/ENDPOINT_LOCK.json"
    if not lock.is_file():
        raise RuntimeError("Model endpoints must be frozen before scoring")
    if args.split=="confirm":
        dev=read(out.parent/"dev"/"verify.json")
        if dev["endpoint_lock_sha256"]!=sha(lock):
            raise ValueError("Endpoints changed after development scoring")
    rows,manifest=read_set(args.split)
    seal=read(HERE/"predictions"/(args.split+".json"))
    if (seal["input_sha256"]!=manifest["data"] or seal["output_sha256"]!=manifest["predictions"]
            or seal["endpoints_sha256"]!=sha(lock) or seal["rows"]!=len(rows)):
        raise ValueError("Prediction provenance mismatch")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fits=pool.map(blind,(e[-2] for e in rows),chunksize=2)
        records=[];modes=[];poles=[]
        for row,fitted in zip(rows,fits,strict=True):
            a,b,c=score(row,fitted);records.extend(a);modes.extend(b);poles.extend(c)
    counts={k:sum(row[0]["group"]==k for row in rows) for k in STRATA}
    assert list(counts.values())==([32,32,24] if args.split=="dev" else [80,80,48])
    assert len(set(r[0]["parent"] for r in rows))==len(rows)
    desc,contrasts=summaries(records,modes)
    out.mkdir(parents=True,exist_ok=True)
    for fn,items in (("records",records),("modes",modes),("poles",poles),("by_arm",desc),("paired_contrasts",contrasts)):
        table(out/(fn+".csv"),items)
    checks=dict(split=args.split,rows=len(rows),parent_counts=counts,arms=ARMS,
        truth_does_not_enter_fit=True,frf_grid_hz=[10,220,.25],match_hz=MATCH,
        weak="lowest isolated force-response modal peak magnitude; local +/-3Hz of true fd score only",
        pair="two true modes with smallest fd spacing; count both matched to distinct estimates",
        approximation="single-hit direct unwindowed complex spectral ratio with original acquisition",
        bootstrap="paired parents; within group and n_modes; dense_combined has equal dense cohort counts",
        bootstrap_draws=DRAWS,minimum_parents_for_ci=8,seed=SEED,
        endpoint_lock_sha256=sha(lock),solver_sha256=sha(ACC/"direct_frf_modal/solver.py"),source=manifest,
        archive_fitter_sha256=sha(ARCHIVE),script_sha256=sha(Path(__file__)),max_frf_closure=max(x[4] for x in rows),
        raw_equals_saved_noisy=True,unique_fits=len(rows)*len(ARMS),
        outputs={p.name:sha(p) for p in out.glob("*.csv")})
    write(out/"verify.json",checks)
    print(json.dumps(checks,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()

