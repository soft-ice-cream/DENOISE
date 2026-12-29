"""T-only outZ attribution. Frozen snapshots, no optimizers or gradient updates."""
from zipfile import ZipFile

import numpy as np
import pandas as pd

from full25k import (HERE, REPO, OUT, D, S0, S1, MEAN, CTRL, PRIMARY, METRICS,
                     csv, read, sha)

SHORT = "B2-TimeOnly-3k-s0"
SHORT_CTRL = "B2-MMSE-TopK-3k-s0"
PROTECTED = MEAN+"+Protect"
P0, P1 = PROTECTED+"-s0", PROTECTED+"-s1"
SNAPSHOTS = {
    SHORT: OUT/"ablation3k/B2-TimeOnly-ema-s0-step3000.pt",
    S0: D/(S0+"-step25000-ema.pt"),
    S1: D/(S1+"-step25000-ema.pt"),
    SHORT_CTRL: OUT/"ablation3k/B2-MMSE-TopK-ema-s0-step3000.pt",
    CTRL: D/(CTRL+"-step25000-ema.pt"),
}
MODELS = [*SNAPSHOTS,P0,P1]
POOLS = {MEAN:[S0,S1], PROTECTED:[P0,P1]}
PAIRS = {"TimeOnly_25k_minus_3k_s0":(S0,SHORT),
         "MMSE_25k_minus_3k_s0":(CTRL,SHORT_CTRL),
         "TimeOnly_25k_s0_minus_s1":(S0,S1),
         "Protect_minus_unprotected_pooled":(PROTECTED,MEAN)}


def sealed(path,short):
    manifest = read(HERE/("ABLATION3K_SEAL.json" if short else "FULL25K_SEAL.json"))
    digest = sha(path)
    assert digest == manifest["sha256"][path.relative_to(REPO).as_posix()],path
    return digest


def identity(name):
    path = SNAPSHOTS[name]
    short = name in (SHORT,SHORT_CTRL)
    return dict(file=path.relative_to(HERE).as_posix(), sha256=sealed(path,short),
                step=3000 if short else 25000, seed=int(name[-1]))


def weights():
    import torch
    params = {}
    for name,path in SNAPSHOTS.items():
        meta = identity(name)
        state = torch.load(path, map_location="cpu", weights_only=True)
        alpha = state["alpha"]
        assert next(iter(state))=="alpha" and alpha.shape==(4,) and alpha.dtype==torch.float32
        assert torch.isfinite(alpha).all()
        w = .15+torch.nn.functional.softplus(alpha)
        params[name] = dict(meta, alpha=alpha.tolist(), w=w.tolist(),
                            last_margin_over_floor=float(w[-1])-.15)
        print(name,"alpha",alpha.tolist(),"w",w.tolist(),flush=True)
    return params


def background(b,tag,item,signals,k):
    """Collect once per O/V observation, before fold or gate replication."""
    assert tag["panel"]=="T" and tag["spectrum"] in PRIMARY
    assert tag["db"]==5 and tag["cal"]=="L4" and tag["kind"]=="Added"
    bins = b.ps.grid("T")
    np.testing.assert_array_equal(bins,np.arange(40,301))
    assert k.shape==(36,1025)
    reference = item[3].reshape(len(k),2048)
    clean = np.fft.rfft(reference,norm="ortho")[:,bins]
    power = k[:,bins]
    mask = abs(clean)**2 < .05*power
    out = {}
    for name in MODELS:
        signal = signals[name]
        assert signal.shape==reference.shape
        amp = abs(np.fft.rfft(signal,norm="ortho")[:,bins])[mask]
        out[name] = np.stack([amp,amp/np.sqrt(power[mask])])
    return out


def finish(samples):
    from diagnose_zf0 import describe
    rows = []
    for name in [*MODELS,*POOLS]:
        names = POOLS.get(name,[name])
        for w in [*PRIMARY,"pooled"]:
            keys = PRIMARY if w=="pooled" else [w]
            arrays = []
            for spec in keys:
                for m in names:
                    group = samples[m,spec]
                    assert len(group)==12
                    arrays.extend(group)
            rows.append(dict(method=name,spectrum=w,**describe(arrays)))
    return rows


def verify_artifact(params,stats):
    assert set(params)==set(SNAPSHOTS)
    for name,v in params.items():
        assert all(v[k]==x for k,x in identity(name).items())
        # All five sealed state dicts serialize alpha first. Check its 16 bytes
        # again in the independent reducer without importing torch or unpickling.
        path = SNAPSHOTS[name]
        with ZipFile(path) as z:
            a = np.frombuffer(z.read(path.stem+"/data/0"),dtype="<f4")
        assert a.shape==(4,) and np.isfinite(a).all()
        np.testing.assert_array_equal(v["alpha"],a)
        np.testing.assert_allclose(v["w"],.15+np.logaddexp(0.,a.astype(float)),rtol=2e-7,atol=1e-7)
        assert v["last_margin_over_floor"]==v["w"][-1]-.15
    anchor = OUT/"ablation3k/zf0_diag.json"
    sealed(anchor,True)
    ref = read(anchor)
    assert ref["grid"]==list(range(40,301))
    wanted = {(m,w) for m in [*MODELS,*POOLS] for w in [*PRIMARY,"pooled"]}
    assert len(stats)==len(wanted) and {(r["method"],r["spectrum"]) for r in stats}==wanted
    for r in stats:
        factor = 2 if r["method"] in POOLS else 1
        assert r["n"]==factor*ref["background"][r["spectrum"]]["Wsingle"]["n"]
        assert 0<=r["near_zero_fraction"]<=1 and 0<=r["p50"]<=r["p99"]<np.inf
        expected = r["p99"]/r["p50"] if r["p50"]>1e-6 else None
        assert r["p99_p50"]==expected


def summarize_t(folds):
    t = folds[(folds.panel=="T")&(folds.db==5)&(folds.cal=="L4")&
              folds.spectrum.isin(PRIMARY)&folds.method.isin(MODELS)].copy()
    keys = ["uid","spectrum","batch","holdout","gate"]
    wanted = pd.MultiIndex.from_product([range(6),PRIMARY,["O","V"],range(3),[3,4],MODELS])
    actual = pd.MultiIndex.from_frame(t[keys+["method"]])
    assert actual.is_unique and len(actual)==len(wanted) and actual.isin(wanted).all()
    assert np.isfinite(t[METRICS]).all().all()
    old = OUT/"ablation3k/folds.csv"
    full = OUT/"full25k_summary.csv"
    sealed(old,True)
    sealed(full,False)
    hist,final = csv(old),csv(full)
    evidence = {}
    for m,prior in [(SHORT,MEAN+"_outZ"),(SHORT_CTRL,"B2-MMSE-TopK_outZ")]:
        a = t[t.method==m].set_index(keys).sort_index()
        b = hist[hist.method==prior].set_index(keys).sort_index()
        assert a.index.equals(b.index)
        for col in ("case","Y","S","raw","force"):
            if col in a:
                assert (a[col]==b[col]).all()
        np.testing.assert_allclose(a[METRICS],b[METRICS],atol=1e-7,rtol=0)
        evidence[m] = (a[METRICS]-b[METRICS]).abs().max().to_dict()
    pools = [t[t.method.isin(names)].assign(method=name) for name,names in POOLS.items()]
    g = pd.concat([t,*pools]).groupby(["method","spectrum","gate"])
    scores = g[METRICS].mean()
    scores["n"] = g.size()
    for name in (S0,S1,CTRL,MEAN):
        a = scores.loc[name].sort_index()
        b = final[(final.panel=="T")&(final.method==name)].set_index(["spectrum","gate"]).sort_index()
        assert a.index.equals(b.index)
        np.testing.assert_allclose(a[METRICS],b[METRICS],atol=1e-7,rtol=0)
        evidence[name] = (a[METRICS]-b[METRICS]).abs().max().to_dict()
    return scores,evidence


def reduce(stats,folds,params):
    verify_artifact(params,stats)
    scores,evidence = summarize_t(folds)
    lookup = {(r["method"],r["spectrum"]):r for r in stats}
    changes = []
    for label,(m,ref) in PAIRS.items():
        for w in PRIMARY:
            record = dict(contrast=label,method=m,baseline=ref,spectrum=w)
            for gate in (3,4):
                a,b = (scores.loc[(name,w,gate)] for name in (m,ref))
                record[f"gate{gate}"] = (a[METRICS]-b[METRICS]).to_dict()
            record["extra_unmatched_gap"] = record["gate3"]["unmatched"]-record["gate4"]["unmatched"]
            delta = {}
            for k in ("p50","p99","p99_p50","near_zero_fraction"):
                u,v = lookup[m,w][k],lookup[ref,w][k]
                delta[k] = u-v if u is not None and v is not None else None
            record["background"] = delta
            changes.append(record)
    return dict(training=0,panel="T",db=5,cal="L4",endpoint="outZ",weights=params,
                scores=scores.reset_index().to_dict("records"),archive_max_abs_error=evidence,
                background=stats,changes=changes,
                rule="Bins 40..300 inclusive. Pre-addition power < 0.05 L4. Normalize amplitude by sqrt(L4). "
                     "Near zero <= 1e-6. Ratio null for p50 <= 1e-6. Pool bins once per record per seed. "
                     "Two-seed rows pool separate observations, never average signals.",
                units="Changes are method minus baseline. F1 in percentage points. "
                      "extra_unmatched_gap is the change in gate 3 minus gate 4 unmatched count. "
                      "Matching and fitting rerun at each gate, so this gap does not count individual order-3 poles.")


def report_lines(d):
    weights = d["weights"]
    labels = {SHORT:"TimeOnly 3k s0",S0:"TimeOnly 25k s0",S1:"TimeOnly 25k s1",
              SHORT_CTRL:"MMSE 3k s0",CTRL:"MMSE 25k s0"}
    c = {(r["method"],r["baseline"],r["spectrum"]):r for r in d["changes"]}
    lines = ["## 2. 桁架 T 的训练时长与种子差异","",
             "四层解析 DC 权重为 0.15 + softplus(α)。表中末列为第四层权重减去下限。","",
             "| 模型 | w₁ | w₂ | w₃ | w₄ | 距下限 |","|---|---:|---:|---:|---:|---:|"]
    for m,label in labels.items():
        v = weights[m]
        lines.append("| "+label+" | "+" | ".join(f"{x:.5f}" for x in [*v["w"],v["last_margin_over_floor"]])+" |")
    delta = weights[S0]["w"][-1]-weights[SHORT]["w"][-1]
    margin = weights[S0]["last_margin_over_floor"]
    lines.extend(["",f"TimeOnly s0 的末层权重从 3k 到 25k 变化 {delta:+.5f}，最终距下限 {margin:.5f}。"
                  "解析权重仅是更新式中的一项，实际观测占比还取决于各频点的噪声功率。","",
                  "TimeOnly s0 的 25k 减 3k。F1 单位为 pp，J 与未匹配数为每折平均变化。","",
                  "| 谱 | ΔF1 g3 | ΔJ g3 | Δ未匹配 g3 | ΔF1 g4 | ΔJ g4 | Δ未匹配 g4 |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for w in PRIMARY:
        v = c[S0,SHORT,w]
        cells = [v[g][k] for g in ("gate3","gate4") for k in ("f1","matched","unmatched")]
        lines.append("| "+w+" | "+" | ".join(f"{x:+.2f}" for x in cells)+" |")
    both = [w for w in PRIMARY if all(c[S0,SHORT,w][g]["f1"]<0 for g in ("gate3","gate4"))]
    finding = "、".join(both)+" 在两个 gate 上的 F1 均下降。" if both else "没有谱在两个 gate 上的 F1 同时下降。"
    spread = " / ".join(f"{c[S0,S1,w]['gate3']['f1']:+.2f}" for w in PRIMARY)
    lines.extend(["",finding+"两档分别重拟合与配对，未匹配差值不能直接计作三阶假极点数。",
                  f"25k 的 gate 3 种子差（s0 减 s1，W / Mx / X）为 {spread} pp。3k 只有 s0，两个训练日程分别退火，时长差异包含学习率路径的影响。","",
                  "沿用原弱响应掩码。下表为 TimeOnly s0，箭头从 3k 指向 25k。","",
                  "| 谱 | P50 | P99 | P99/P50 | 近零比例 |","|---|---:|---:|---:|---:|"])
    bg = {(r["method"],r["spectrum"]):r for r in d["background"]}
    sharper = []
    for w in PRIMARY:
        a,b = bg[SHORT,w],bg[S0,w]
        cells = []
        for k in ("p50","p99","p99_p50","near_zero_fraction"):
            fmt = ".3%" if k=="near_zero_fraction" else ".4g"
            cells.append(" → ".join(format(r[k],fmt) if r[k] is not None else "—" for r in (a,b)))
        lines.append("| "+w+" | "+" | ".join(cells)+" |")
        if b["p50"]<a["p50"] and (c[S0,SHORT,w]["background"]["p99_p50"] or 0)>0:
            sharper.append(w)
    result = "、".join(sharper)+" 同时呈现 P50 下降与尾中比上升。" if sharper else "没有谱同时呈现 P50 下降与尾中比上升。"
    lines.extend(["",result+"尾中比描述分布形状，不能单独证明孤立毛刺造成了假极点。",
                  "[逐层 α、双种子、MMSE 与 Protect 的全量对照](results/diag25k/ckpt_3k_vs_25k.json)",""])
    return lines
