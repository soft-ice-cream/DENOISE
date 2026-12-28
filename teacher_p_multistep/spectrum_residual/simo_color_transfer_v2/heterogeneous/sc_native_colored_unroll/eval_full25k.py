"""Ubuntu shard worker. Only the denoiser is substituted in run_probe.evaluate."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import multiprocessing as mp
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import eval_ema as e
from ablation3k.model import AblationNet
from full25k import (ARMS,D,JOINT,PRIMARY,SHARDS,SPECTRA,check_training,parts,read,save,sha)


def observations(b,part,item,baseline):
    pn,uid,site,x,force,_,ck=item
    assert pn==part[0] and pn in ("Q","T","F")
    ps=b.ps
    block=b.OLD/"artifacts"/part
    assert sha(block/"OK.json")==read(b.OLD/"MANIFEST.json")["blocks"][part]
    files=read(block/"OK.json")["files"]
    old=block/str(uid)
    for name in ["ledger.json","calls.csv.gz"]+([] if pn=="Q" else ["complex.npz"]):
        assert sha(old/name)==files[f"{uid}/{name}"]
    ledger=read(old/"ledger.json")
    assert ps.digest(x)==ledger["raw"] and ps.digest(force)==ledger["force"]
    prev=[b.load(JOINT/"artifacts"/part/str(uid),"calls")]
    if pn=="Q":
        src=read(b.OLD/"sources.json")["parents"][uid-645600]
        assert all(src[k]==ck[k] for k in ("clean","force","eigen","shape"))
        if not baseline:
            prev.append(b.load(JOINT/"artifacts"/("S"+part[1:])/str(uid),"calls"))
    key=["spectrum","batch","db","cal","kind"]
    calls=b.load(old,"calls").set_index(key,verify_integrity=True)
    joint=pd.concat(prev).set_index(key,verify_integrity=True)
    base=x[:,:2] if pn=="Q" else x
    raw=base.reshape(-1,x.shape[-2],2048)
    for w in (PRIMARY if baseline else SPECTRA):
        for batch in "OV":
            jobs,log=b.shots(pn,uid,site,x,batch,5,w)
            y=np.stack([v for v,_ in jobs])
            sc=b.quiet(pn,uid,batch,jobs,log)
            sc["Hot"]=sc["L4"]*10.**.3
            for db,cal,kind in b.conditions(w):
                if not ((db==5 and cal=="L4") or (not baseline and pn=="Q" and db>=20)):
                    continue
                case=(w,batch,db,cal,kind)
                r,j=calls.loc[case],joint.loc[case]
                scale=10**((5-db)/20)
                noise=(y-raw)*scale
                obs=y if db==5 else raw if kind=="Probe" else raw+noise
                k=sc[cal]*scale*scale
                assert ps.digest(obs)==r.Y==j.Y and ps.digest(k)==j.S,(part,uid,case)
                assert r["case"]==j["case"] and k.shape==(*obs.shape[:-1],1025)
                assert np.isfinite(obs).all() and np.isfinite(k).all() and k.min()>0
                tag=dict(panel=pn,uid=uid,cluster=ck["group"],spectrum=w,batch=batch,
                         case=int(r["case"]),db=db,cal=cal,kind=kind,raw=ledger["raw"],
                         force=ledger["force"],Y=r.Y,S=j.S,waveforms=obs.size//2048)
                yield (tag,obs.reshape(-1,2048),k.reshape(-1,1025),item,old),noise


def final_models():
    models={}
    info=check_training()
    for name in ARMS:
        model=AblationNet(name.rsplit("-s",1)[0])
        path=D/info["arms"][name]["file"]
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
        assert all(p.dtype==torch.float32 and torch.isfinite(p).all() for p in model.parameters())
        models[name]=model.eval().requires_grad_(False)
    return models


@torch.inference_mode()
def outputs(models,u,k,counts):
    y,s=[torch.as_tensor(v,dtype=torch.float32) for v in (u,k)]
    assert y.shape==(len(u),2048) and s.shape==(len(u),1025)
    result={}
    for name,net in models.items():
        vals=[net(a,b,endpoint="outZ") for a,b in zip(y.split(8),s.split(8),strict=True)]
        result[name]=torch.cat(vals).double().numpy()
        assert result[name].shape==u.shape
        counts["b2_waveforms"]+=len(u)
        counts["b2_batches"]+=len(vals)
    return result


def score_live(b,models,data,noise,counts,rows):
    tag,u,k,item,_=data
    signals=outputs(models,u,k,counts)
    if tag["db"]>=20:
        assert tag["panel"]=="Q"
        signals["raw"]=u
        counts["raw_waveforms"]+=len(u)
    start=len(rows)
    original=e.run_probe.denoise
    try:
        e.run_probe.denoise=lambda prepared,*unused:prepared
        e.evaluate(b,signals,data,False,counts,rows)
    finally:
        e.run_probe.denoise=original
    if tag["panel"]=="Q":
        x=item[3]
        bins=b.ps.grid("Q")
        i,j,_=b.ps.p.folds[0]
        shape=x[:,:2].shape
        def pair(a):
            return b.ps.tx(a,bins)[:,[i,j]]
        den=b.energy(pair(noise.reshape(shape)))
        assert den>0
        truth=pair(x)
        ratios={m:b.energy(pair(v.reshape(shape))-truth)/den for m,v in signals.items()}
        if tag["kind"]=="Probe":
            assert ratios["raw"]==0
        for row in rows[start:]:
            row["energy"]=ratios[row["method"]]


def worker(arg):
    baseline,items=arg
    torch.set_num_threads(1)
    b=e.runtime.backend()
    net=e.runtime.frozen() if baseline else final_models()
    counts=dict(forward=0,h1=0,plscf=0,lsfd=0,b2_batches=0,b2_waveforms=0,raw_waveforms=0)
    rows=[]
    for part,value in items:
        item=b.parent(80700+int(part[1:]),value) if part.startswith("Q") else value
        for data,noise in observations(b,part,item,baseline):
            if baseline:
                e.evaluate(b,net,data,True,counts,rows)
            else:
                score_live(b,net,data,noise,counts,rows)
        print(part,item[1],counts,flush=True)
    return rows,counts


def run(stage,shard,dest):
    assert __debug__ and os.environ.get("GITHUB_ACTIONS")=="true"
    assert os.environ["RUNNER_OS"]=="Linux" and not torch.cuda.is_available()
    check_training()
    baseline=stage=="base"
    if not baseline:
        fuse=read(dest/"alignment.json")
        assert fuse["run"]==os.environ["GITHUB_RUN_ID"] and fuse["source"]==os.environ["GITHUB_SHA"]
        assert len(fuse["errors_pp"])==18 and max(fuse["errors_pp"].values())<.05
    if shard.startswith("Q"):
        items=[(shard,i) for i in range(8)]
    else:
        b=e.runtime.backend()
        b.ps.cases=lru_cache(maxsize=2)(b.ps.cases)
        items=[(p,item) for p in sorted({r[0] for r in parts(shard)}) for item in b.preparation(p)]
        assert sorted((p,item[1]) for p,item in items)==parts(shard)
    n=min(4,len(items))
    counts=Counter()
    rows=[]
    with ProcessPoolExecutor(n,mp_context=mp.get_context("spawn")) as pool:
        for batch,stats in pool.map(worker,[(baseline,items[i::n]) for i in range(n)]):
            rows.extend(batch)
            counts.update(stats)
    dest.mkdir(exist_ok=True,parents=True)
    name=stage+"-"+shard
    path=dest/(name+".csv.gz")
    pd.DataFrame(rows).to_csv(path,index=False,lineterminator="\n",compression={"method":"gzip","mtime":0})
    save(dest/(name+".json"),dict(run=os.environ["GITHUB_RUN_ID"],source=os.environ["GITHUB_SHA"],
         stage=stage,shard=shard,counts=dict(counts),rows=len(rows),sha256=sha(path),
         training=sha(D/"training.json"),alignment=None if baseline else sha(dest/"alignment.json")))
    print(name,len(rows),counts,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["base","live"])
    parser.add_argument("shard",choices=SHARDS)
    parser.add_argument("dest",type=Path)
    args=parser.parse_args()
    run(args.stage,args.shard,args.dest)
