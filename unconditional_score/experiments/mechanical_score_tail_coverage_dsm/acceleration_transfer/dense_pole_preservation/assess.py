"""Apply frozen direct complex FRF readers and a calibration-only false-report budget."""
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k]="1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE=Path(__file__).resolve().parent
ACC=HERE.parent
sys.path.insert(0,str(ACC/"dense_modal_pilot"))
import evaluate as old
from solver import acquisition, residue_fit, unit_force_scale, ARCHIVE
from evaluate import ARMS, GRID, sha, read, table, write

reader_spec=importlib.util.spec_from_file_location("dense_preservation_readers",HERE/"readers.py")
local_readers=importlib.util.module_from_spec(reader_spec)
reader_spec.loader.exec_module(local_readers)
fit=local_readers.fit

READERS=("R0","R1")
OUT=HERE/"results"


def inputs(split):
    path=HERE/"data"/(split+".npz")
    pred=HERE/"predictions"/(split+".npz")
    origin=read(pred.with_suffix(".json"))
    if (origin["output_sha256"]!=sha(pred) or origin["input_sha256"]!=sha(path)
        or origin["locks"]["T_endpoint_sha256"]!=sha(HERE/"model/ENDPOINT.json")
        or origin["input_sha256"]!=read(HERE/"data/manifest.json")["splits"][split]["npz_sha256"]):
        raise ValueError("Input and checkpoint provenance mismatch")
    if split=="confirm" and origin["locks"]["threshold_sha256"]!=sha(OUT/"THRESHOLDS.json"):
        raise ValueError("Confirmation predictions predate the threshold lock")
    d,p=({}, {})
    for source,target in ((path,d),(pred,p)):
        with np.load(source,allow_pickle=False) as z:
            target.update({k:z[k] for k in z.files})
    if not np.array_equal(d["parent"],p["parent"]) or not np.array_equal(d["noisy"],p["raw"]):
        raise ValueError("Prediction parent order or noisy input changed")
    unit=unit_force_scale()
    mask=acquisition.apparatus().force_mask
    scale=read(ACC/"run01/scale/SCALE.json")["a"]
    rows=[]
    for i,parent in enumerate(d["parent"]):
        n=int(d["n_modes"][i])
        fd,alpha,res=(d[k][i,:n].astype(float) for k in ("fd","alpha","residues"))
        wave=np.stack([d["x"][i]]+[p[a][i] for a in ARMS[1:]]).astype(float)
        h=np.fft.rfft(wave,axis=1)[:,mask]*(scale*unit/d["impulse"][i])
        full,_=acquisition.designs(tuple(fd),tuple(alpha))
        parts=(np.fft.rfft(full,axis=0)[mask]*unit[:,None])*res[None,:]
        closure=old.rel(parts.sum(axis=1),h[0])
        if closure>1e-6 or not np.isfinite(wave).all():
            raise ValueError((parent,"physical calibration",closure))
        ix=np.argsort(fd); pair=()
        if n>1:
            j=np.argmin(np.diff(fd[ix]))
            pair=tuple(ix[j:j+2])
        meta=dict(parent=str(parent),group=str(d["group"][i]),branch=str(d["branch"][i]),n_modes=n)
        rows.append((meta,fd,alpha,res,closure,int(np.argmin(abs(parts).max(axis=0))),pair,h,
                     ((wave-wave[0])**2).mean(axis=1)))
    if len(rows)!=240 or len(set(d["parent"]))!=240:
        raise ValueError("Panel population")
    return rows,dict(data=sha(path),prediction=sha(pred),parent_count=len(rows),max_force_closure=max(r[4] for r in rows))


def blind(pair):
    reader,hs=pair
    output=[]
    mask=acquisition.apparatus().force_mask
    for h in hs:
        r=fit(GRID,h,reader)
        fd,alpha=r["fd_hz"],r["alpha"]
        support=np.asarray(r["support"],dtype=int)
        if len(fd):
            basis,_=acquisition.designs(tuple(fd),tuple(alpha))
            norm=np.linalg.norm(np.fft.rfft(basis,axis=0)[mask]*unit_force_scale()[:,None],axis=0)
            confidence=support+2/np.pi*np.arctan(abs(r["residue"])*norm/np.linalg.norm(h))
        else:
            confidence=np.empty(0)
        output.append({k:r[k] for k in ("fd_hz","fn_hz","alpha","zeta","residue","h_reconstructed")} |
                      dict(support=support,confidence=confidence))
    return output


def has_extra(fd,est):
    """One-to-one matching, so adding poles cannot erase an existing extra count."""
    m=abs(fd[:,None]-est)
    i,j=linear_sum_assignment(np.where(m<=1,m,1e6))
    return len(est)>np.count_nonzero(m[i,j]<=1)


def freeze(rows,fits):
    model={}
    audit=[]
    for reader in READERS:
        model[reader]={}
        for ai,arm in enumerate(ARMS[1:],1):
            invalid=[]
            for row,all_results in zip(rows,fits[reader],strict=True):
                if row[0]["group"]=="guard":
                    continue
                r=all_results[ai]; first=None
                for conf in np.unique(r["confidence"])[::-1]:
                    if has_extra(row[1],r["fd_hz"][r["confidence"]>=conf]):
                        first=float(conf)
                        invalid.append(first)
                        break
                audit.append(dict(reader=reader,arm=arm,parent=row[0]["parent"],first_extra_confidence=first))
            allowed=28
            cutoff=float(np.nextafter(sorted(invalid,reverse=True)[allowed],np.inf)) if len(invalid)>allowed else 0.
            false_count=sum(x>=cutoff for x in invalid)
            model[reader][arm]=dict(threshold=cutoff,unfiltered_any_extra=len(invalid),after_any_extra=false_count,
                                    parents=192,allowed_any_extra=allowed)
            if false_count>allowed:
                raise ValueError("Calibrated false-report budget")
    return model,audit


def screened(h,r,cutoff):
    mask=r["confidence"]>=cutoff
    if mask.all():
        return r
    out={k:r[k][mask] for k in ("fd_hz","fn_hz","alpha","zeta","support","confidence")}
    out["residue"],out["h_reconstructed"],_=residue_fit(h,out["fd_hz"],out["alpha"])
    return out


def signature():
    paths=[Path(__file__),HERE/"readers.py",HERE/"PROTOCOL.md",HERE/"model/ENDPOINT.json",ARCHIVE,
           ACC/"dense_modal_pilot/evaluate.py",ACC/"direct_frf_modal/solver.py",
           ACC/"dense_modal_pilot/models/ENDPOINT_LOCK.json"]
    return {p.relative_to(ACC.parents[2]).as_posix():sha(p) for p in paths}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("split",choices=("calibration","confirm"))
    ap.add_argument("--workers",type=int,default=7)
    args=ap.parse_args()
    split=args.split
    lock=OUT/"THRESHOLDS.json"
    out=OUT/split
    if (out/"VERIFY.json").exists():
        raise FileExistsError(out)
    files=signature()
    if split=="confirm":
        frozen=read(lock)
        if frozen["frozen_files"]!=files or not (OUT/"calibration/VERIFY.json").is_file():
            raise ValueError("Completion of calibration and frozen model/reader contracts required")
    rows,identities=inputs(split)
    out.mkdir(parents=True,exist_ok=True)
    fits={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for reader in READERS:
            fits[reader]=list(pool.map(blind,((reader,o[-2]) for o in rows),chunksize=2))
            print(split,reader,"blind fits done",flush=True)
    if split=="calibration":
        if lock.exists():
            raise FileExistsError(lock)
        thresholds,audit=freeze(rows,fits)
        table(out/"calibration_scores.csv",audit)
        write(lock,dict(frozen_files=files,calibration=identities,rules=thresholds,
                        confidence="longest adjacent-order run + 2/pi atan(norm(fitted component)/norm(H))",
                        max_any_extra=28,calibration_dense_parents=192))
    else:
        thresholds=frozen["rules"]
    all_stats=[];all_paired=[];all_records=[];all_modes=[];all_poles=[]
    for reader in READERS:
        for policy in ("native","budget"):
            rec=[];modes=[];poles=[]
            for row,results in zip(rows,fits[reader],strict=True):
                chosen=results if policy=="native" else [results[0]]+[
                    screened(h,r,thresholds[reader][a]["threshold"]) for a,h,r in
                    zip(ARMS[1:],row[-2][1:],results[1:],strict=True)]
                rr,mm,pp=old.score(row,chosen)
                for item in pp:
                    estimate=chosen[ARMS.index(item["arm"])]
                    item["support"]=int(estimate["support"][item["est"]])
                    item["confidence_before_screen"]=float(estimate["confidence"][item["est"]])
                rec.extend(rr);modes.extend(mm);poles.extend(pp)
            stats,paired=old.summaries(rec,modes)
            for accum,items in ((all_records,rec),(all_modes,modes),(all_poles,poles),(all_stats,stats),(all_paired,paired)):
                accum.extend(dict(reader=reader,policy=policy,**x) for x in items)
    for name,items in (("records",all_records),("modes",all_modes),("poles",all_poles),("by_arm",all_stats),
                       ("paired_contrasts",all_paired)):
        table(out/(name+".csv"),items)
    if split=="calibration":
        for reader in READERS:
            for a in ARMS[1:]:
                count=sum(r["any_extra"] for r in all_records if r["reader"]==reader and r["arm"]==a and r["policy"]=="budget" and r["group"]!="guard")
                if count!=thresholds[reader][a]["after_any_extra"]:
                    raise ValueError("Actual screen differs from calibration formula")
    write(out/"VERIFY.json",dict(split=split,files=files,identities=identities,thresholds_sha256=sha(lock),
                                 blind_fits=len(rows)*len(ARMS)*len(READERS),score_rows=len(all_records),
                                 output_sha256={p.name:sha(p) for p in out.glob("*.csv")}))
    print("Verified",split,len(all_records),"paired scoring rows",flush=True)

if __name__=="__main__":
    main()

