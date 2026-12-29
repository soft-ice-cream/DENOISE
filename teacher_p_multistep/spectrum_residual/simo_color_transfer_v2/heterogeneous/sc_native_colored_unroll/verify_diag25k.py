"""Independent reduction of the zero-training replay. No network inference."""
from collections import Counter
from pathlib import Path
import json
import os
import sys
import numpy as np
import pandas as pd
from full25k import (REPO,HERE,H,OUT,JOINT,SHARDS,S0,S1,MEAN,OBS,PRIMARY,METRICS,CONFIG,
                     csv,read,save,sha,check_training,sources,archive,summarize,intervals)
import diag25k_ckpt as ck
import diag25k_bias as bias
import diag25k_misses as misses

ROOT=OUT/"diag25k"
SEAL=HERE/"DIAG25K_SEAL.json"
REPORT=HERE/"DIAG25K_REPORT.md"
NAMES=[S0,S1,ck.P0,ck.P1]
POOLS=[MEAN,ck.PROTECTED]
DIAG=["protect_guard.csv","protect_5db.csv","ckpt_3k_vs_25k.json","frame_f_misses.json","q_peak_bias.json"]
FILES=[ROOT/n for n in DIAG]+[REPORT]
CODE=[HERE/n for n in ("eval_diag25k.py","verify_diag25k.py","diag25k_ckpt.py",
                      "diag25k_misses.py","diag25k_bias.py","DIAG25K_PLAN.md")]
CODE+=[REPO/".github/workflows/b2-diag25k.yml",HERE/"ABLATION3K_SEAL.json",HERE/"FULL25K_SEAL.json"]


def authenticate():
    check_training()
    for name in ("FULL25K_SEAL.json","ABLATION3K_SEAL.json"):
        for path,h in read(HERE/name)["sha256"].items():
            if path.endswith(".py") or path.endswith("method_ledger.csv") or "results/full25k" in path:
                assert sha(REPO/path)==h,path
    for m in ck.SNAPSHOTS:
        ck.identity(m)


def validate(shard,x,counts):
    pn=shard[0]
    calls=pd.concat([csv(d/"calls.csv.gz")[OBS+["Y","S"]] for d in sources(shard,True)])
    calls=calls[calls.spectrum.isin(PRIMARY)&(((calls.db==5)&(calls.cal=="L4"))|(calls.db>=20))]
    assert len(calls)==dict(Q=208,T=36,F=96)[pn]
    key=OBS+["Y","S"]
    assert len(x)==len(x.merge(calls,on=key,validate="m:1"))
    assert not x.duplicated(OBS+["method","gate","holdout"]).any()
    assert x.panel.eq(pn).all() and x.waveforms.eq(24 if pn=="Q" else 36).all()
    assert x.gate.isin([3,4]).all() and x.holdout.isin([2] if pn=="Q" else [0,1,2]).all()
    assert x[x.db>=20].gate.eq(3).all()
    assert np.isfinite(x[METRICS]).all().all() and x.f1.between(0,100).all()
    assert x.groupby(OBS+["method"]).output.nunique().eq(1).all()
    assert x.groupby(OBS+["method","holdout"]).H1.nunique().eq(1).all()
    low=x[x.db==5]
    high=x[x.db>=20]
    if pn=="Q":
        assert x.energy.ge(0).all() and np.isfinite(x.energy).all()
        assert low[low.method.isin(["raw","Wsingle"])].spectrum.ne("W").all()
        assert high[high.method=="Wsingle"].cal.ne("L4").all()
        assert high.groupby("method").size().to_dict()=={**{m:160 for m in NAMES+["raw"]},"Wsingle":128}
        assert low.groupby("method").size().to_dict()=={**{m:96 for m in NAMES},"Wsingle":64,"raw":64}
    else:
        assert high.empty and low.groupby("method").size().to_dict()=={m:len(calls)*6 for m in (ck.MODELS if pn=="T" else NAMES)}
    h1=len(low)//2+len(high)
    assert h1==dict(Q=1184,F=1152,T=756)[pn]
    n=len(calls)
    assert counts["plscf"]==counts["h1"]==h1 and counts["lsfd"]==2*h1
    assert counts["b2_waveforms"]==n*(24 if pn=="Q" else 36)*(5 if pn=="T" else 2)
    assert counts["protected_waveforms"]==2*n*(24 if pn=="Q" else 36)
    assert counts.get("probe_refits",0)==(128 if pn=="Q" else 0)
    assert counts.get("truth_h1",0)==(160 if pn=="Q" else 0)


def collect(dest,run,source):
    frames={"folds":[],"bias":[],"ref":[]}
    hashes,checks,counts={},{},Counter()
    for shard in SHARDS:
        meta=dest/(shard+".json")
        info=read(meta)
        hashes[meta.name]=sha(meta)
        assert info["training"]==0 and info["shard"]==shard and info["endpoint"]=="outZ"
        assert info["source"]==source and info["run"]==run
        checks[shard]=info["checks"]
        assert set(info["checks"])=={ck.P0,ck.P1}
        for v in info["checks"].values():
            assert max(v[k] for k in ["odd_max","neighbor_change","isolated_same_width",
                "off_row_gradient_b2","zero_noise_max","mixed_zero_max"])==0
            assert set(v["relative_scale"])=={"0.001","-3.7","1000.0"}
            assert max(*v["relative_scale"].values(),v["unpadded_single_vs_batch"],v["mixed_active_relative"])<1e-4
        counts.update(info["counts"])
        kinds={"T":["folds"],"F":["folds","ref"],"Q":["folds","ref","bias"]}[shard[0]]
        assert len(info["files"])==len(kinds)
        for key in kinds:
            p=dest/f"{shard}-{key}.csv.gz"
            assert sha(p)==info["files"][p.name]
            hashes[p.name]=sha(p)
            v=csv(p)
            frames[key].append(v)
            if key=="folds":
                validate(shard,v,info["counts"])
        if shard=="T":
            t=info
    assert counts["h1"]==16116 and counts["probe_refits"]==1536
    x,r,q=[pd.concat(frames[k],ignore_index=True) for k in ("folds","ref","bias")]
    assert not x.duplicated(OBS+["holdout","gate","method"]).any()
    # All live reference hits and errors must agree with the scored folds.
    idx=["panel","uid","case","holdout","method"]
    m=x[(x.gate==3)&(x.db==5)&x.method.isin([S0,S1])&((x.panel=="F")|((x.panel=="Q")&(x.spectrum!="W")))]
    tally=r.assign(hit=r.status.eq("hit")).groupby(idx).hit.sum().sort_index()
    pd.testing.assert_series_equal(m.set_index(idx).matched.sort_index(),tally,check_dtype=False,check_names=False)
    b=q[q.method.isin(bias.LIVE)]
    j=b.merge(x[x.gate==3],on=["panel","uid","case","holdout","method","spectrum","batch","db","cal","kind"],
              validate="1:1")
    assert len(j)==len(b)
    np.testing.assert_array_equal(j.forecast,j.loh_err)
    return x,r,q,t,hashes,checks,dict(counts)


def pooled(x):
    return pd.concat([x]+[x[x.method.isin(v)].assign(method=k) for k,v in ck.POOLS.items()],ignore_index=True)


def compare(x):
    before=csv(OUT/"full25k_summary.csv")
    low=x[(x.db==5)&x.method.isin(NAMES)]
    original=summarize(pd.concat([low[low.method.isin([S0,S1])],
                                   low[low.method.isin([S0,S1])].assign(method=MEAN)]))
    aliases={ck.P0:S0,ck.P1:S1,ck.PROTECTED:MEAN}
    new=pooled(low[low.method.isin([ck.P0,ck.P1])])
    new=new[new.method!=MEAN].copy()
    new["method"]=new.method.map(aliases)
    protected=summarize(new)
    keys=["panel","spectrum","gate","method"]
    vals=METRICS+["weak_pct"]
    old=before[before.method.isin([S0,S1,MEAN])].set_index(keys)
    orig=original.set_index(keys).sort_index()
    err=abs(orig[vals]-old[vals]).max().to_dict()
    np.testing.assert_allclose(orig[vals],old.loc[orig.index,vals],atol=2e-7,rtol=0,equal_nan=True)
    assert len(orig)==54
    for v in (original,protected):
        for k in vals:
            v["d_"+k]=v[k].to_numpy()-orig.loc[pd.MultiIndex.from_frame(v[keys]),k].to_numpy()
        v["db"]=5
        v["cal"]="L4"
        v["role"]=np.where(v.gate==3,"primary","diagnostic")
        v["endpoint"]="outZ"
        v["training"]=0
    protected["method"]=protected.method.map({v:k for k,v in aliases.items()})
    table=pd.concat([original,protected],ignore_index=True).sort_values(keys)
    guard=intervals(pooled(x[(x.db>=20)&x.method.isin(NAMES+["raw"])]),True,NAMES+POOLS)
    gkey=["method","db","kind","cal","spectrum","metric"]
    oldg=csv(OUT/"full25k_guard.csv").set_index(gkey)
    cur=guard[guard.method.isin([S0,S1,MEAN])].set_index(gkey)
    assert len(guard)==240 and len(cur)==120
    cols=["delta","lo","hi","valid","pass"]
    np.testing.assert_allclose(cur[cols],oldg.loc[cur.index,cols],rtol=0,atol=2e-2)
    err["max_guard_difference"]=float(abs(cur[cols]-oldg.loc[cur.index,cols]).max().max())
    assert err["max_guard_difference"] <= .02
    guard["training"]=0
    guard["endpoint"]="outZ"
    guard["correction"]=guard.method.isin(aliases)
    src=archive()
    live=x[(x.panel=="Q")&(x.gate==3)&x.method.isin(["raw","Wsingle"])]
    original=src[src.gate==3].set_index(OBS+["method"])
    check=live.set_index(OBS+["method"])
    np.testing.assert_allclose(check[METRICS],original.loc[check.index,METRICS],atol=1e-7,rtol=0)
    return table,guard.sort_values(gkey),err


def render(table,g,t,m,q,checks,err,run):
    def passed(name,k=None):
        a=g[g.method==name]
        if k:a=a[a.metric==k]
        return int(a["pass"].sum())
    def rate(name):
        return f"{passed(name)}/40"
    def fmt(v):
        return "—" if pd.isna(v) else f"{v:+.2f}"
    tests=[v for a in checks.values() for v in a.values()]
    scale=max(max(v["relative_scale"].values()) for v in tests)
    one=max(v["unpadded_single_vs_batch"] for v in tests)
    lines=["# B2 末步 EMA 零训练诊断","",
           "仅分析既有 Q、T、F，训练更新为 0。所有网络取 outZ，第三件实物保持封存。"
           f"[Ubuntu 复算记录](https://github.com/soft-ice-cream/DENOISE/actions/runs/{run}) · [校验清单](DIAG25K_SEAL.json)","",
           "## 1. 信任门对照","",
           f"TimeOnly 双种子均值的 Q 高信噪比检查由 **{rate(MEAN)}** 变为 **{rate(ck.PROTECTED)}**。"
           f"其中 LOH 从 {passed(MEAN,'forecast')}/10 变为 {passed(ck.PROTECTED,'forecast')}/10。"
           "原始与加门结果按同一观测配对。种子均值按评分行等权合并。","",
           "| 模型 | F1 | 弱阶 | 能量 | LOH | 总计 |","|---|---:|---:|---:|---:|---:|"]
    for name in [MEAN,ck.PROTECTED,S0,ck.P0,S1,ck.P1]:
        counts=[str(passed(name,k))+"/10" for k in ["f1","weak","energy","forecast"]]
        lines.append("| "+name+" | "+" | ".join(counts+[rate(name)])+" |")
    lines.extend(["","相对 raw，12 簇配对抽样 4,000 次，沿用原 95% 区间边界。F1 与弱阶下界至少 −1 和 −2 pp，"
        "能量比与 LOH 增幅上界至多 1.05 和 5%。Probe 使用无加噪响应与正值 L16 估计。"
        "[逐项门禁](results/diag25k/protect_guard.csv)","",
        "双种子 5 dB L4 主表。F1 用百分数，差值为加门减原始，J 与未匹配为每折均数。"
        "[含独立 gate 4 诊断的完整评分](results/diag25k/protect_5db.csv)","",
        "| 板 / 谱 | F1 原始 → 加门 | ΔF1 pp | ΔJ | Δ未匹配 | ΔLOH | Δ弱阶 pp |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for pn in "QTF":
        for w in PRIMARY:
            d=table[(table.gate==3)&(table.panel==pn)&(table.spectrum==w)].set_index("method")
            a,b=d.loc[MEAN],d.loc[ck.PROTECTED]
            lines.append(f"| {pn} / {w} | {a.f1:.2f} → {b.f1:.2f} | {b.d_f1:+.2f} | {b.d_matched:+.2f} | "
                         f"{b.d_unmatched:+.2f} | {b.d_loh_err:+.5f} | {fmt(b.d_weak_pct)} |")
    lines.extend(["",f"两臂均直接调用 single.protect，每条波形独立处理。邻行替换、同批宽隔离、B2 跨行梯度、奇对称和零谱旁路误差均为 0。"
        f"跨六个数量级的最大相对尺度误差 {scale:.3g}。CPU 单条与八条批处理相对差最大 {one:.3g}。"
        f"未加门的 25k 主表与归档 F1 最大偏差 {err['f1']:.3g} pp。",""])
    lines.extend(ck.report_lines(t))
    lines.extend(["## 3. 参考模态分层","","[逐模态明细和分桶统计](results/diag25k/frame_f_misses.json)",""])
    lines.extend(misses.report_lines(m))
    lines.extend(bias.report_lines(q))
    lines.extend(["","[全部幅相、预测误差与区域回填对照](results/diag25k/q_peak_bias.json)","",
                  "本轮只做归因，停在人工审核点。"])
    return "\n".join(lines)+"\n"


def file_hashes():
    return {p.relative_to(REPO).as_posix():sha(p) for p in [*FILES,*CODE,*ck.SNAPSHOTS.values(),
        HERE/"eval_full25k.py",HERE/"full25k.py",HERE/"diagnose_zf0.py",HERE/"ablation3k/model.py",
        HERE/"model.py",JOINT/"single.py",JOINT/"bench.py",JOINT/"aggregate_sc.py",H/"mc_guard/mg_gate.py",
        H/"sc_sigma_decouple_probe/runtime.py",H/"sc_sigma_decouple_probe/run_probe.py",
        OUT/"full25k_guard.csv",OUT/"full25k_summary.csv",OUT/"ablation3k/folds.csv",OUT/"ablation3k/zf0_diag.json"]}


def main(stage,dest=None):
    assert __debug__ and stage in ("release","verify","hash","preflight")
    authenticate()
    if stage=="preflight":return
    if stage=="hash":
        prior=read(SEAL)
        assert prior["training"]==0 and prior["sha256"]==file_hashes()
        assert len(csv(ROOT/DIAG[0]))==240 and len(csv(ROOT/DIAG[1]))==108
        print("Verified",len(prior["sha256"]),"hashes")
        return
    if stage=="verify":
        doc=read(SEAL)
        run,source=doc["run"],doc["source"]
    else:
        run,source=os.environ["GITHUB_RUN_ID"],os.environ["GITHUB_SHA"]
    x,r,q,t,artifacts,checks,counts=collect(dest,run,source)
    table,guard,err=compare(x)
    print("Archive checks",err,flush=True)
    scores=ck.reduce(t["background"],x,t["params"])
    profile=misses.reduce(r)
    peaks=bias.reduce(q)
    text=render(table,guard,scores,profile,peaks,checks,err,run)
    if stage=="release":ROOT.mkdir(exist_ok=True)
    for p,obj in zip(FILES,[guard,table,scores,profile,peaks,text],strict=True):
        if isinstance(obj,pd.DataFrame):payload=obj.to_csv(index=False,lineterminator="\n")
        elif isinstance(obj,str):payload=obj
        else:payload=json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n"
        if stage=="release":p.write_bytes(payload.encode())
        assert p.read_bytes()==payload.encode(),p
    proof=dict(run=run,source=source,status="awaiting_user_review",training=0,endpoint="outZ",
        strict_single_channel=True,panels=["Q","T","F"],third_specimen_accessed=False,primary=PRIMARY,
        gate=3,diagnostic_gate=4,checks=checks,counts=counts,archive_check=err,bootstrap=CONFIG,
        checkpoints=t["params"],artifacts=artifacts,sha256=file_hashes(),
        joint_manifest=sha(JOINT/"MANIFEST.json"),passed=guard.groupby("method")["pass"].sum().to_dict())
    if stage=="release":save(SEAL,proof)
    assert read(SEAL)==proof
    print(stage,run,source,counts,proof["passed"],len(proof["sha256"]),"SHA-256 values verified")


if __name__=="__main__":
    main(sys.argv[1],Path(sys.argv[2]) if len(sys.argv)>2 else None)
