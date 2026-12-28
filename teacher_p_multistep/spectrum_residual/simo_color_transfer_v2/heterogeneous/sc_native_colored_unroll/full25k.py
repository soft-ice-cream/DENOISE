"""Read-only reducers for the locked Q/T/F experiment. No torch or signal access."""
from functools import lru_cache
import math
import numpy as np
import pandas as pd
from probe3k import HERE, H, REPO, OUT, BASELINE, PRIMARY, csv, read, save, sha

D = OUT/"full25k"
JOINT = H/"sc_joint_ema"
SHARDS = ["T","F"] + [f"Q{i:02}" for i in range(12)]
S0,S1,CTRL = ARMS = ["B2-TimeOnly-s0","B2-TimeOnly-s1","B2-MMSE-TopK-s0"]
MEAN = "B2-TimeOnly"
MODELS = [*ARMS,MEAN]
REFS = ["Wsingle","SC-MC","SC-A","SC-Tune"]
ALIAS = dict(Ws=REFS[0], C=REFS[1], SA0=REFS[2], SA1=REFS[2], ST0=REFS[3], ST1=REFS[3],raw="raw")
KEY = ["panel","spectrum","gate","method"]
OBS = ["panel","uid","cluster","case","db","kind","cal","spectrum","batch"]
METRICS = ["f1","matched","unmatched","loh_err"]
LIMIT = dict(f1=-1,weak=-2,energy=1.05,forecast=5)
N = dict(T=36,F=96,Q=192)
SPECTRA = PRIMARY+["R"]
CONFIG = read(JOINT/"INPUTS.json")["bootstrap"]
assert CONFIG == [298021,4000]
WEIGHTS = np.random.default_rng(CONFIG[0]).multinomial(12,[1/12]*12,CONFIG[1])


def parts(shard):
    assert shard in SHARDS
    if shard.startswith("Q"):
        start = 645600+int(shard[1:])*8
        return [(shard,uid) for uid in range(start,start+8)]
    n = 3 if shard=="T" else 4
    return [(shard+str(uid//n), uid) for uid in range(6 if n==3 else 16)]


def sources(shard,high):
    for part,uid in parts(shard):
        yield JOINT/"artifacts"/part/str(uid)
        if high and part.startswith("Q"):
            yield JOINT/"artifacts"/("S"+part[1:])/str(uid)


def check_training():
    info=read(D/"training.json")
    frozen=read(HERE/"ABLATION3K_SEAL.json")["sha256"]
    for p in (HERE/"eval_ema.py",HERE/"audit.py",JOINT/"bench.py",
              H/"sc_sigma_decouple_probe/runtime.py",H/"sc_sigma_decouple_probe/run_probe.py",BASELINE):
        assert sha(p)==frozen[p.relative_to(REPO).as_posix()],p
    assert set(info["code"])=={"audit.py","train_ablation.py","train.py","model.py","synth_data.py",
        "losses.py","ablation3k/model.py","ablation3k/losses.py","ablation3k/synth_data.py","train_full25k.py"}
    for rel,digest in info["code"].items():
        p=HERE/rel
        assert sha(p)==digest
        if rel!="train_full25k.py":
            assert digest==frozen[p.relative_to(REPO).as_posix()]
    for k,p in [("single",JOINT/"single.py"),("core",H/"mc_quiet/qe_core.py")]:
        assert sha(p)==info["generator"][k+"_sha256"]==frozen[p.relative_to(REPO).as_posix()]
    assert info["generator"]["scalar_max_error"]==0
    assert "3070" in info["environment"]["device"] and info["environment"]["precision"]=="fp32"
    for k,v in dict(endpoint="outZ",strict_single_channel=True,steps=25000,batch_size=32,
                    negative_rows=4,warmup=500,lr_max=3e-4,lr_min=1e-5,optimizer="AdamW",
                    ema_decay=.999,grad_clip=1.).items():
        assert info[k]==v,k
    a,b=info["sampled_streams"]
    assert len(a)==len(b)==51 and len(set(a+b))==102
    for step,w in zip(range(500,25001,500),info["windows"],strict=True):
        assert w["step"]==step and w["seconds"]>0 and set(w["arms"])==set(ARMS)
        lr=1e-5+.5*(3e-4-1e-5)*(1+math.cos(math.pi*(step-500)/24500))
        assert abs(w["lr"]-lr)<1e-15
        for stats in w["arms"].values():
            assert all(0<v<math.inf for v in stats.values())
            assert abs(stats["loss"]-stats["wave"]-.5*stats["stft"]-.05*stats["topk"])<1e-5
    assert set(info["arms"])==set(ARMS)
    files={"training.json"}
    for name,meta in info["arms"].items():
        assert meta["seed"]==int(name[-1]) and meta["step"]==25000
        assert meta["parameters"]==(185092 if name==CTRL else 162628)
        assert meta["file"]==name+"-step25000-ema.pt"
        assert sha(D/meta["file"])==meta["sha256"]
        files.add(meta["file"])
        for key in ("initial","final"):
            r=meta[key]
            assert r["endpoint"]=="outZ"
            for k in ("neighbor_change","single_vs_batch","off_row_gradient","relative_odd",
                      "zero_noise_max","mixed_zero_max"):
                assert r[k]==0,(name,key,k)
            assert set(r["relative_scale"])=={"0.001","-3.7","1000.0"}
            assert all(0<=x<1e-4 for x in [*r["relative_scale"].values(),r["mixed_active_error"]])
    assert {p.name for p in D.iterdir()}==files
    return info


@lru_cache(None)
def archive():
    cols=OBS+["method","gate","holdout","J","P","R","unmatched","f1","weak","weak_joint",
              "forecast","err_energy","paired_energy"]
    x=pd.concat([pd.read_csv(d/"scores.csv.gz",usecols=cols)
                 for shard in SHARDS for d in sources(shard,True)],ignore_index=True)
    x=x[x.method.isin(ALIAS)&(((x.db==5)&(x.cal=="L4"))|(x.db>=20))].copy()
    assert not x.duplicated(OBS+["method","gate","holdout"]).any()
    assert np.allclose(x.f1,2*x.J/(x.P+x.R))
    x["f1"]*=100
    x["method"]=x.method.map(ALIAS)
    x["energy"]=x.err_energy/x.paired_energy
    return x.rename(columns=dict(J="matched",weak_joint="weak_hit",forecast="loh_err"))


def mean_rows(data):
    both=data[data.method.isin([S0,S1])].copy()
    assert len(both)*3==2*len(data[data.method.isin(ARMS)])
    both["method"]=MEAN
    return pd.concat([data,both],ignore_index=True)


def summarize(data):
    assert (data.db==5).all() and (data.cal=="L4").all() and (data.kind=="Added").all()
    g=data.groupby(KEY)
    out=g[METRICS].mean()
    out["n"]=g.size()
    out["weak_pct"]=100*g.weak_hit.sum()/g.weak.sum().replace(0,np.nan)
    out=out.reset_index()
    assert np.isfinite(out[METRICS]).all().all()
    assert out.loc[out.panel=="Q","weak_pct"].notna().all()
    for v in out.itertuples():
        assert v.n==N[v.panel]*(2 if v.method in [MEAN,"SC-A","SC-Tune"] else 1)
    return out


def align(data):
    base=summarize(data.query("gate==3"))
    ledger=csv(BASELINE).set_index(KEY)
    errors={}
    for r in base.itertuples():
        idx=(r.panel,r.spectrum,3,r.method)
        assert r.method in REFS[:2] and r.spectrum in PRIMARY
        ref=ledger.loc[idx]
        assert r.n==ref.n and ref.db==5 and ref.cal=="L4"
        error=abs(r.f1-ref.f1)
        assert error<.05,(idx,r.f1,ref.f1,error)
        errors["/".join([r.panel,r.spectrum,r.method])]=float(error)
    assert len(errors)==18
    return errors


def historical_check():
    hist=archive()
    scores=summarize(hist[(hist.db==5)&hist.method.isin(REFS)]).set_index(KEY)
    ledger=csv(BASELINE).set_index(KEY).loc[scores.index]
    assert len(scores)==96
    for col in ["n","f1","unmatched","loh_err","weak_pct"]:
        np.testing.assert_allclose(scores[col],ledger["forecast" if col=="loh_err" else col],
                                   atol=1e-9,rtol=1e-10,equal_nan=True)
    # Independently reproduce every archived gate decision before applying it to B2.
    prev=csv(JOINT/"summary/guard.csv")
    prev["method"]=prev.method.map({"SA":"SC-A","ST":"SC-Tune","C":"SC-MC"})
    guard=intervals(hist[(hist.db>=20)&(hist.gate==3)],True,REFS[1:])
    keys=["kind","db","cal","spectrum","method","baseline","metric"]
    cols=["delta","lo","hi","valid","pass"]
    assert len(prev)==len(guard)==180
    np.testing.assert_allclose(guard.sort_values(keys)[cols],prev.sort_values(keys)[cols],
                               atol=2e-9,rtol=1e-10,equal_nan=True)


def cluster(part):
    a=part.groupby("cluster")
    assert list(a.groups)==list(range(80700,80712)) and a.size().nunique()==1
    avg=a[METRICS+["energy"]].mean().rename(columns=dict(loh_err="forecast"))
    reps=pd.DataFrame(WEIGHTS@avg.to_numpy()/12,columns=avg.columns)
    point=avg.mean()
    num=WEIGHTS@a.weak_hit.sum().to_numpy()
    den=WEIGHTS@a.weak.sum().to_numpy()
    reps["weak"]=np.divide(100*num,den,out=np.full(len(num),np.nan),where=den>0)
    point["weak"]=100*part.weak_hit.sum()/part.weak.sum() if part.weak.sum() else np.nan
    return point,reps


def intervals(q,guard=False,methods=MODELS):
    assert (q.panel=="Q").all()
    keys=["kind","db","cal","spectrum","gate"]
    rows=[]
    for key,cell in q.groupby(keys):
        tag=dict(panel="Q",**dict(zip(keys,key)))
        stat={m:cluster(g) for m,g in cell.groupby("method")}
        for method in methods:
            refs=["raw"] if guard else REFS+([S1,CTRL] if method==S0 else [])
            for ref in refs:
                metrics=LIMIT if guard else ["f1","weak","matched","unmatched","forecast"]
                for metric in metrics:
                    def calc(x,y):
                        if metric=="energy": return x
                        if metric=="forecast": return (x/y-1)*100
                        return x-y
                    point,draws=[calc(u[metric],v[metric]) for u,v in zip(stat[method],stat[ref])]
                    t=draws.dropna()
                    assert np.isfinite(t).all() and np.isfinite(point) and len(t)>0
                    lo,hi=np.quantile(t,[.025,.975])
                    row=dict(tag,method=method,baseline=ref,metric=metric,
                             delta=point,lo=lo,hi=hi,valid=len(t))
                    if guard:
                        assert tag["db"]>=20 and tag["gate"]==3
                        lower=metric in ("f1","weak")
                        row.update(limit=LIMIT[metric],bound="lo" if lower else "hi")
                        row["pass"]=int(lo>=LIMIT[metric] if lower else hi<=LIMIT[metric])
                    rows.append(row)
    return pd.DataFrame(rows)


def tables(data):
    historical_check()
    low=data[data.db==5]
    high=data[data.db>=20]
    hist=archive()
    ref=hist[(hist.db==5)&hist.method.isin(REFS)]
    all_low=pd.concat([ref,mean_rows(low)],ignore_index=True)
    table=summarize(all_low)
    assert len(table)==192
    table["db"]=5
    table["cal"]="L4"
    table["role"]=np.where(table.gate==3,"primary","diagnostic")
    table.loc[table.spectrum=="R","role"]="appendix_R"
    for refname in REFS+[S1,CTRL]:
        keys=KEY[:3]
        v=table[table.method==refname].set_index(keys)
        for col in METRICS+["weak_pct"]:
            b=v[col].reindex(pd.MultiIndex.from_frame(table[keys])).to_numpy()
            unit="_pp" if col in ("f1","weak_pct") else ""
            table[f"d_{col}{unit}_vs_{refname}"]=table[col]-b
    ci=intervals(all_low[all_low.panel=="Q"])
    guard=intervals(mean_rows(high[high.gate==3]),True)
    assert len(ci)==720 and len(guard)==240
    main,extra=[],[]
    for kind,t in zip(["5dB","interval","guard"],[table,ci,guard]):
        main.append(t[t.spectrum!="R"].copy())
        extra.append(t[t.spectrum=="R"].assign(record_type=kind))
    assert list(map(len,main))==[144,540,160]
    appendix=pd.concat(extra,ignore_index=True)
    return (*main,appendix)
