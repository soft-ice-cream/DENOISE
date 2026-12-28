"""Validate artifacts against the archive. Release and independent read-only verification."""
from collections import Counter
from pathlib import Path
import argparse
import os
import numpy as np
import pandas as pd
from full25k import (D,OUT,REPO,H,HERE,SHARDS,PRIMARY,BASELINE,JOINT,CONFIG,OBS,REFS,ARMS,
                     METRICS,align,archive,check_training,csv,historical_check,parts,read,
                     save,sha,sources,tables)
from report_full25k import render

SEAL=HERE/"FULL25K_SEAL.json"
REPORT=HERE/"FULL25K_REPORT.md"
TABLES=[OUT/f"full25k_{k}.csv" for k in ("summary","intervals","guard","appendix_R")]
FOLD=OBS+["holdout","gate"]


def crosscheck(shard,base,x):
    pn=shard[0]
    calls=pd.concat([csv(d/"calls.csv.gz")[OBS+["Y","S"]] for d in sources(shard,not base)])
    calls=calls[((calls.db==5)&(calls.cal=="L4"))|(calls.db>=20)]
    if base:
        calls=calls[calls.spectrum.isin(PRIMARY)&(calls.db==5)]
    n=6 if base else 38 if pn=="Q" else 8
    assert len(calls)==n*len(parts(shard))
    assert sorted(set(calls.uid))==[u for _,u in parts(shard)]
    assert not calls.duplicated(OBS).any()
    assert (calls.panel==pn).all()
    assert set(calls.batch)=={"O","V"}
    if not base and pn=="Q":
        assert calls.db.ge(20).sum()==240
    joined=x.merge(calls,on=OBS+["Y","S"],validate="m:1")
    assert len(x)==len(joined) and not x.duplicated(FOLD+["method"]).any()
    assert (x.panel==pn).all() and set(x.gate)=={3,4}
    assert set(x.holdout)==({2} if pn=="Q" else {0,1,2})
    expected=REFS[:2] if base else ARMS
    assert set(x.method)==set(expected+([] if base or pn!="Q" else ["raw"]))
    for name,v in x.groupby("method"):
        ref=calls
        if name=="raw":
            ref=calls[calls.db>=20]
            assert (v.db>=20).all()
        assert len(v)==len(ref)*2*(1 if pn=="Q" else 3)
    for name in ("raw","force","output","H1","Y","S"):
        assert x[name].str.fullmatch("[a-f0-9]{64}").all()
    assert x.groupby(["uid"])[["raw","force"]].nunique().eq(1).all().all()
    assert x.groupby(OBS+["method"]).output.nunique().eq(1).all()
    assert x.groupby(OBS+["method","holdout"]).H1.nunique().eq(1).all()
    assert np.isfinite(x[METRICS]).all().all() and (x[METRICS]>=0).all().all()
    assert (x.f1<=100).all() and (x.weak_hit<=x.weak).all() and (x.weak_hit<=x.matched).all()
    if not base and pn=="Q":
        assert np.isfinite(x.energy).all() and (x.energy>=0).all()
    k=24 if pn=="Q" else 36
    assert (x.waveforms==k).all()
    counts=dict(h1=len(x)//2,plscf=len(x)//2,lsfd=len(x),
                forward=2*k*len(calls) if base else 0,
                b2_batches=0 if base else 3*((k+7)//8)*len(calls),
                b2_waveforms=0 if base else 3*k*len(calls),
                raw_waveforms=int(k*calls.db.ge(20).sum()))
    return counts


def collect(dest,stage,run,source):
    frames=[]
    counts=Counter()
    hashes={}
    base=stage=="base"
    for shard in SHARDS:
        name=stage+"-"+shard
        p=dest/(name+".csv.gz")
        meta=dest/(name+".json")
        info=read(meta)
        assert (info["run"],info["source"],info["stage"],info["shard"])==(run,source,stage,shard)
        assert info["training"]==sha(D/"training.json")
        assert info["alignment"]==(None if base else sha(dest/"alignment.json"))
        assert sha(p)==info["sha256"]
        x=csv(p)
        assert len(x)==info["rows"]
        check=crosscheck(shard,base,x)
        assert check==info["counts"],(shard,check,info)
        counts.update(check)
        frames.append(x)
        hashes.update({p.name:sha(p),meta.name:sha(meta)})
    folds=pd.concat(frames,ignore_index=True)
    assert counts["h1"]==(1944 if base else 15408)
    if not base:
        raw=folds[folds.method=="raw"].set_index(FOLD).sort_index()
        hist=archive()
        ref=hist[(hist.method=="raw")&(hist.db>=20)].set_index(FOLD).sort_index()
        assert len(raw)==5760 and raw.index.equals(ref.index)
        for k in ["matched","unmatched","weak","weak_hit","f1","energy"]:
            np.testing.assert_allclose(raw[k],ref[k],atol=1e-9,rtol=1e-9)
    return folds,dict(counts),hashes


def files():
    paths=[*TABLES,REPORT,BASELINE,JOINT/"INPUTS.json",JOINT/"summary/guard.csv",
           HERE/"ABLATION3K_SEAL.json",HERE/"FULL25K_PLAN.md",*D.iterdir(),
           REPO/".github/workflows/b2-full25k.yml",REPO/"teacher_p/manifest.json",
           H/"mc_pole_support/MANIFEST.json",H/"mc_pole_support/sources.json",
           H.parent.parent/"templates.json",REPO/"outputs/mandi/inventory.csv",
           REPO/"outputs/mandi/pilot/source.json",REPO/"outputs/mandi/pilot/measurements.npz"]
    for shard in SHARDS:
        for path in sources(shard,True):
            paths.extend([path/"calls.csv.gz",path/"scores.csv.gz"])
    # Include every Python source distributed to the replay, also transitive imports.
    for name in ("teacher_p","scripts","teacher_p_multistep"):
        paths.extend((REPO/name).glob("**/*.py" if name=="teacher_p_multistep" else "*.py"))
    return {p.relative_to(REPO).as_posix():sha(p) for p in sorted(set(paths))}


def hash_only():
    seal=read(SEAL)
    assert seal["strict_single_channel"] and seal["endpoint"]=="outZ"
    assert seal["gate"]==3 and seal["diagnostic_gate"]==4 and seal["primary"]==PRIMARY
    assert seal["sha256"]==files()
    assert set(seal["errors_pp"])=={f"{p}/{w}/{m}" for p in "QTF" for w in PRIMARY for m in REFS[:2]}
    assert max(seal["errors_pp"].values())<.05
    summary,ci,guard,app=map(csv,TABLES)
    assert list(map(len,(summary,ci,guard,app)))==[144,540,160,308]
    assert set(app.spectrum)=={"R"} and set(summary.spectrum)==set(ci.spectrum)==set(PRIMARY)
    assert set(guard.spectrum)=={"Mx","X"} and set(guard.gate)=={3}
    assert set(summary.gate)==set(ci.gate)=={3,4}
    assert not summary.duplicated(["panel","spectrum","gate","method"]).any()
    assert (summary.role==np.where(summary.gate==3,"primary","diagnostic")).all()
    assert (summary.db==5).all() and (summary.cal=="L4").all()
    assert guard.groupby("method").size().eq(40).all()
    assert (guard.db>=20).all() and (guard.baseline=="raw").all()
    assert app.record_type.value_counts().to_dict()=={"interval":180,"guard":80,"5dB":48}
    passed=np.where(guard.bound=="lo",guard.lo>=guard.limit,guard.hi<=guard.limit)
    assert np.array_equal(passed.astype(int),guard["pass"])
    print("Verified",len(seal["sha256"]),"SHA-256 values and table boundaries")


def main(stage,dest):
    if not __debug__: raise RuntimeError("Assertions required")
    info=check_training()
    if stage=="hash":
        return hash_only()
    historical_check()
    if stage=="training":
        print("Three final EMAs, frozen sources, 96 ledger cells and 180 guard checks verified")
        return
    assert dest is not None
    if stage=="verify":
        seal=read(SEAL)
        run,source=seal["run"],seal["source"]
    else:
        run,source=os.environ["GITHUB_RUN_ID"],os.environ["GITHUB_SHA"]
    base,c0,h0=collect(dest,"base",run,source)
    errors=align(base)
    fuse=dict(run=run,source=source,errors_pp=errors,counts=c0,artifacts=h0)
    path=dest/"alignment.json"
    if stage=="align":
        save(path,fuse)
        print("18/18 baseline cells passed",max(errors.values()),c0)
        return
    assert read(path)==fuse
    live,c1,h1=collect(dest,"live",run,source)
    cols=OBS+["raw","force","Y","S","waveforms"]
    def identity(x):
        sel=(x.db==5)&x.spectrum.isin(PRIMARY)
        return x.loc[sel,cols].drop_duplicates().sort_values(OBS).reset_index(drop=True)
    pd.testing.assert_frame_equal(identity(live),identity(base),check_exact=True)
    data=tables(live)
    report=render(*data,info,errors,c0,c1,run,source)
    for p,t in zip(TABLES,data,strict=True):
        content=t.to_csv(index=False,lineterminator="\n").encode()
        if stage=="release": p.write_bytes(content)
        assert p.read_bytes()==content,p
    if stage=="release": REPORT.write_bytes(report.encode())
    assert REPORT.read_bytes()==report.encode()
    checks={name:dict(meta,odd_max=meta["final"]["relative_odd"]) for name,meta in info["arms"].items()}
    proof=dict(status="awaiting_user_review",run=run,source=source,endpoint="outZ",steps=25000,
               strict_single_channel=True,primary=PRIMARY,gate=3,diagnostic_gate=4,
               appendix_R=TABLES[3].name,third_specimen_accessed=False,
               bootstrap=CONFIG,errors_pp=errors,counts=dict(baselines=c0,final=c1),
               training=checks,artifacts={**h0,**h1,path.name:sha(path)},sha256=files())
    if stage=="release":
        save(SEAL,proof)
    assert read(SEAL)==proof
    hash_only()
    print(stage,run,source,c0,c1,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["training","align","release","verify","hash"])
    p.add_argument("dest",nargs="?",type=Path)
    args=p.parse_args()
    main(args.stage,args.dest)
