"""Fixed R1 physical readout of original, denoised and noise-free complex FRFs."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ACC=HERE.parent.parent
sys.path.insert(0,str(ACC/"dense_pole_retention"))
import retention_reader as ret
from evaluate import sha,write,read
from solver import residue_fit

ARMS=("raw","C","clean")
METHOD="R1"
SEED=120264359


def fixed_poles(h,cut):
    result=ret.compare.assess.blind((METHOD,[h]))[0]
    return ret.compare.assess.screened(h,result,cut)


def protected_inputs(split):
    base=ACC/("dense_residual_nomination" if split=="historical" else "dense_local_pair")
    source=(base/"localization") if split=="historical" else base
    lock_path=source/"LOCK.json"
    lock=read(lock_path)
    assert lock["confirm_authorized"],"Frozen source has not authorized confirmation"
    dataset=base/"data/confirm.npz"; prediction=base/"predictions/confirm.npz"
    manifest=base/"data/manifest.json"; run_status=prediction.with_suffix(".json")
    ids=read(run_status); meta=read(manifest)["splits"]["confirm"]
    assert ids["input_sha256"]==sha(dataset)==meta["npz_sha256"] and sha(prediction)==ids["output_sha256"]
    assert ids["manifest_sha256"]==sha(manifest)
    assert ids["ema_sha256"]=="7631a7596da732c8ce922ac7d511f7d310b98b533a074a7cc95ee971586ad511"
    assert ids["checkpoint_sha256"]=="7c6da332386eb1d807f6c82bf6e216f85d9c0df040189d613e9976d0e9205961"
    with np.load(dataset) as d,np.load(prediction) as pp:
        assert np.array_equal(d["parent"],pp["parent"]) and np.array_equal(d["noisy"],pp["raw"])
        assert len(set(d["parent"]))==len(d["parent"])
        data={k:d[k] for k in d.files}|{"C":pp["control"]}
    return data,{"data":sha(dataset),"prediction":sha(prediction),"manifest":sha(manifest),
                 "source_lock":sha(lock_path),"source_status":sha(run_status),"C_EMA":ids["ema_sha256"]}


def one(job):
    p,group,truth,a,r,peak,j,x,y,den,cut=job
    clean=ret.compare.to_frf(x,j)
    fp=np.argsort(truth);k=int(np.argmin(np.diff(truth[fp]))) if len(fp)>1 else None
    pair=fp[k:k+2] if k is not None else []
    weak=np.argmin(peak); n=len(a)
    scores=[];poles=[];modes=[]
    for arm,wave in zip(ARMS,(y,den,x)):
        h=ret.compare.to_frf(wave,j)
        result=fixed_poles(h,cut)
        fd,alpha,est_zeta,est_res=[result[key] for key in ("fd_hz","alpha","zeta","residue")]
        found=ret.compare.match(truth,fd); rr=result["h_reconstructed"]-clean
        row=dict(parent=p,group=group,n_modes=n,arm=arm,true_matches=len(found),n_report=len(fd),
                 recall=len(found)/n,extra=len(fd)-len(found),any_extra=int(len(fd)>len(found)),
                 complete=int(len(fd)==n==len(found)),weakest=int(weak in found),
                 both_closest=int(all(t in found for t in pair)) if len(pair) else None,
                 waveform_mse=float(np.mean((np.asarray(wave,float)-x)**2)),
                 waveform_relative_rmse=np.linalg.norm(wave.astype(float)-x)/np.linalg.norm(x.astype(float)),
                 direct_frf_error=np.linalg.norm(h-clean)/np.linalg.norm(clean),
                 modal_frf_error=np.linalg.norm(rr)/np.linalg.norm(clean))
        scores.append(row)
        reverse={j:t for t,j in found.items()}
        for j0 in range(len(fd)):
            poles.append(dict(parent=p,group=group,n_modes=n,arm=arm,j=j0,matched_t=reverse.get(j0),
                              fd=fd[j0],alpha=alpha[j0],zeta=est_zeta[j0],residue=est_res[j0]))
        for t in range(n):
            est=found.get(t); zeta=a[t]/np.hypot(2*np.pi*truth[t],a[t]); window=abs(ret.GRID-truth[t])<=3
            modes.append(dict(parent=p,group=group,n_modes=n,arm=arm,t=t,fd=truth[t],alpha=a[t],zeta=zeta,
                              residue=r[t],weakest=int(t==weak),closest=int(t in pair),hit=int(est is not None),
                              freq_abs_error=abs(fd[est]-truth[t]) if est is not None else None,
                              alpha_abs_error=abs(alpha[est]-a[t]) if est is not None else None,
                              zeta_abs_error=abs(est_zeta[est]-zeta) if est is not None else None,
                              residue_abs_error_scaled=abs(est_res[est]-r[t])/max(abs(r)) if est is not None else None,
                              local_frf_error=np.linalg.norm(rr[window])/np.linalg.norm(clean[window])))
    return scores,poles,modes


def calculate(records,ms):
    metrics=("true_matches","n_report","recall","extra","any_extra","complete","weakest","both_closest",
             "waveform_mse","waveform_relative_rmse","direct_frf_error","modal_frf_error")
    groups=["all","dense"]+sorted(set(r["group"] for r in records))
    aggregate=[];intervals=[];params=[]
    lookup={(r["parent"],r["arm"]):r for r in records}
    ml=defaultdict(list)
    for r in ms:ml[r["parent"],r["arm"]].append(r)
    for group in groups:
        ps=[p for (p,arm),r in lookup.items() if arm=="raw" and (group=="all" or r["group"]==group
             or group=="dense" and r["group"] in ("dense5","dense8"))]
        if not ps:continue
        strata=defaultdict(list)
        for i,p in enumerate(ps):
            r=lookup[p,"raw"];strata[r["group"],r["n_modes"]].append(i)
        rng=np.random.default_rng(SEED)
        draws=np.concatenate([rng.choice(ix,(2500,len(ix))) for ix in strata.values()],axis=1)
        def paired(d):
            counts=np.isfinite(d)[draws].sum(1); vals=np.nansum(d[draws],axis=1)[counts>0]/counts[counts>0]
            return (float(np.nanmean(d)),*np.quantile(vals,[.025,.975])) if len(vals) else (None,None,None)
        def values(ps,arm,metric):
            return np.array([np.nan if lookup[p,arm][metric] is None else lookup[p,arm][metric] for p in ps])
        for arm in ARMS:
            row=dict(group=group,parents=len(ps),arm=arm,n_true=sum(lookup[p,arm]["n_modes"] for p in ps))
            for metric in metrics:
                ar=values(ps,arm,metric); other=values(ps,"raw",metric)
                row["mean_"+metric]=np.nanmean(ar) if np.any(np.isfinite(ar)) else None
                if metric in ("true_matches","n_report","extra","any_extra","complete","weakest","both_closest"):
                    row[metric]=int(np.nansum(ar));row["n_"+metric]=int(np.isfinite(ar).sum())
                if arm!="raw":
                    mean,lo,hi=paired(ar-other)
                    intervals.append(dict(group=group,arm=arm,relative_to="raw",metric=metric,
                                          n_parents=int(np.isfinite(ar).sum()),delta=mean,lo95=lo,hi95=hi))
            aggregate.append(row)
        for metric in ("freq_abs_error","alpha_abs_error","zeta_abs_error","residue_abs_error_scaled"):
            for arm in ("C","clean"):
                diff=[];raw_vals=[];arm_vals=[];count=0
                for p in ps:
                    ra,rb=ml[p,"raw"],ml[p,arm]
                    assert [r["t"] for r in ra]==[r["t"] for r in rb]
                    matches=[t for t in range(len(ra)) if ra[t]["hit"] and rb[t]["hit"]];count+=len(matches)
                    va=np.mean([ra[t][metric] for t in matches]) if matches else np.nan
                    vb=np.mean([rb[t][metric] for t in matches]) if matches else np.nan
                    raw_vals.append(va);arm_vals.append(vb);diff.append(vb-va)
                mean,lo,hi=paired(np.array(diff))
                params.append(dict(group=group,arm=arm,relative_to="raw",metric=metric,common_modes=count,
                                   parents=int(np.isfinite(diff).sum()),raw_mean=np.nanmean(raw_vals) if count else None,
                                   compared_mean=np.nanmean(arm_vals) if count else None,delta=mean,lo95=lo,hi95=hi))
    return aggregate,intervals,params


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=("historical","confirm"))
    args=parser.parse_args()
    dst=HERE/args.split
    if (dst/"VERIFY.json").exists():
        raise FileExistsError("Completed run exists")
    spec=read(HERE/"PROTOCOL.json")
    if args.split=="confirm":
        previous=read(HERE/"historical/VERIFY.json")
        assert sha(HERE/"PROTOCOL.json")==previous["protocol_sha"] and sha(Path(__file__))==previous["evaluator_sha"]
    cut=ret.previous.thresholds()[0]["reference"]
    assert cut==spec["cutoff"]
    d,ids=protected_inputs(args.split);jobs=[]
    for i,p in enumerate(d["parent"]):
        n=int(d["n_modes"][i])
        jobs.append((str(p),str(d["group"][i]),*(d[key][i,:n] for key in ("fd","alpha","residues","mode_peak")),
                     d["impulse"][i],d["x"][i],d["noisy"][i],d["C"][i],cut))
    scores=[];poles=[];modes=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for s,p,m in pool.map(one,jobs,chunksize=4):
            scores.extend(s);poles.extend(p);modes.extend(m)
    agg,ci,param=calculate(scores,modes)
    dst.mkdir(exist_ok=True)
    outputs=dict(scores=scores,poles=poles,modes=modes,summary=agg,intervals=ci,common_parameter_errors=param)
    for key,rows in outputs.items():ret.compare.csv_out(dst/(key+".csv"),rows)
    write(dst/"VERIFY.json",dict(inputs=ids,threshold=cut,rule="retention.previous.thresholds()[0]['reference']",
        scorer="dense_pole_preservation.assess.blind(R1) and assess.screened",signature=ret.compare.signature(),
        parents=len(jobs),evaluator_sha=sha(Path(__file__)),protocol_sha=sha(HERE/"PROTOCOL.json"),split=args.split,
        outputs={k:sha(dst/(k+".csv")) for k in outputs},network_forwards=0,training_updates=0))
    print(args.split,len(jobs),"completed",flush=True)


if __name__=="__main__":
    main()
