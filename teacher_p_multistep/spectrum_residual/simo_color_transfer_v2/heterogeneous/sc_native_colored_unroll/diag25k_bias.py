"""Q peak/background errors and offline Probe restores. No model inputs use a truth mask."""
from functools import lru_cache
import numpy as np
import pandas as pd
from full25k import JOINT, S0, S1, MEAN, WEIGHTS, csv, read, sha

PROTECT=MEAN+"+Protect"
TUNE="SC-Tune"
PAIRS={MEAN:[S0,S1],PROTECT:[PROTECT+"-s0",PROTECT+"-s1"],TUNE:[TUNE+"-s0",TUNE+"-s1"]}
LIVE=["raw","Wsingle",*PAIRS[MEAN],*PAIRS[PROTECT]]
CELLS=[(5,"L4","Added"),(20,"L16","Added"),(30,"L16","Added"),(30,"Hot","Added"),(30,"L16","Probe")]
GROUP=["db","cal","kind","spectrum"]
METRICS=["direct","modal_frf","forecast","peak_bins","direct_sq"]
BANDS=["amp_rel","amp_bias","phase_deg","phase_valid_power","direct_sq","amp_sq","phase_sq"]
METRICS.extend(r+"_"+k for r in ("peak","bg") for k in BANDS)


@lru_cache(maxsize=8)
def _archive(part,uid):
    root=JOINT/"artifacts"/part
    assert sha(root/"OK.json")==read(JOINT/"MANIFEST.json")["blocks"][part]["sha256"]
    files=read(root/"OK.json")["files"]
    d=root/str(uid)
    for name in ["vectors.npz","scores.csv.gz"]:
        assert sha(d/name)==files[f"{uid}/{name}"]
    s=csv(d/"scores.csv.gz")
    s=s[(s.gate==3)&s.method.isin(["ST0","ST1","raw"])]
    return d,s.set_index(["case","holdout","method"],verify_integrity=True)


def _errors(est,truth,peak):
    """Exact partition of squared complex relative error into region and polar terms."""
    assert est.shape==truth.shape and np.isfinite(est).all()
    total=np.sum(abs(truth)**2)
    assert total>0
    v={"peak_bins":int(peak.sum()),"direct_sq":float(np.sum(abs(est-truth)**2)/total)}
    for name,mask in [("peak",peak),("bg",~peak)]:
        a,r=est[...,mask],truth[...,mask]
        ar,rr=abs(a),abs(r)
        power=rr**2
        den=power.sum()
        assert den>0
        # Zero-amplitude coefficients have no phase. Count their error as amplitude only.
        ok=(ar>0)&(rr>0)
        z=(a[ok]/ar[ok])*(r[ok]/rr[ok]).conj()
        good=power[ok].sum()
        amp=np.sum((ar-rr)**2)
        phase=np.sum(ar[ok]*rr[ok]*abs(z-1)**2)
        direct=np.sum(abs(a-r)**2)
        assert abs(amp+phase-direct)<=1e-12*(den+direct)
        stats=dict(amp_rel=np.sqrt(amp/den),amp_bias=np.sum(rr*(ar-rr))/den,
                   phase_deg=np.sum(power[ok]*abs(np.angle(z,deg=True)))/good if good else np.nan,
                   phase_valid_power=good/den,direct_sq=direct/total,amp_sq=amp/total,
                   phase_sq=phase/total)
        v.update({name+"_"+k:float(t) for k,t in stats.items()})
    return v


def extract(b,tag,x,force,ref,signals,results,h1=None):
    """One Q observation. results contains gate-3 (direct, modal_frf, forecast) tuples."""
    if (tag["panel"]!="Q" or tag["spectrum"] not in ("Mx","X")
            or tuple(tag[k] for k in GROUP[:3]) not in CELLS):
        return []
    ps=b.ps
    i,j,h=ps.p.folds[0]
    bins=ps.grid("Q")
    freq=bins*4.
    X,F=ps.tx(x,bins),ps.tx(force,bins)
    truth=h1['truth'] if h1 is not None else ps.p.weighted(X,F,[i,j])
    peak=np.min(abs(freq[:,None]-np.array([r["f"] for r in ref])),axis=1)<=8
    probe=tag["kind"]=="Probe"
    part=("Q" if tag["db"]==5 or probe else "S")+f"{int(tag['cluster'])-80700:02d}"
    d,scores=_archive(part,tag["uid"])
    case=tag["case"]
    key={"panel":tag["panel"], "holdout":h,
         **{k:tag[k] for k in [*GROUP,"uid","batch","case","cluster"]}}
    rows=[]
    def add(m,a,metrics):
        direct,modal,forecast=metrics
        assert np.isclose(b.err(a,truth),direct,rtol=1e-10,atol=1e-12),(key,m)
        rows.append(dict(key,method=m,direct=direct,modal_frf=modal,forecast=forecast,
                         **_errors(a,truth,peak),extra_calls=0,restore_peak=None,restore_bg=None))
    with np.load(d/"vectors.npz",allow_pickle=False) as archive:
        for seed in (0,1):
            m=f"ST{seed}"
            score=scores.loc[(case,h,m)]
            assert all(score[k]==tag[k] for k in [*GROUP,"uid","batch","cluster"])
            a=archive[f"{case}_{h}_{m}_H"]
            assert ps.digest(a)==score.Hhash
            add(PAIRS[TUNE][seed],a,(score.direct,score.modal_frf,score.forecast))
    measured={}
    for m in LIVE:
        if h1 is not None:
            a=h1[m]
        else:
            a=ps.p.weighted(ps.tx(signals[m].reshape(x[:,:2].shape),bins),F,[i,j])
        measured[m]=a
        add(m,a,results[m])
    if probe:
        raw=measured["raw"]
        assert ps.digest(raw)==scores.loc[(case,h,"raw"),"Hhash"] and np.array_equal(raw,truth)
        # Diagnostic only. These hybrids never enter method scores, guards or model inputs.
        for row in rows:
            if row["method"] not in (S0,S1):
                continue
            for region,mask in [("peak",peak),("bg",~peak)]:
                hybrid=measured[row["method"]].copy()
                hybrid[...,mask]=raw[...,mask]
                poles,_=b.trace(hybrid,freq,False)
                fit,_,_=b.estimate_modes(poles,freq,hybrid)
                row["restore_"+region]=b.err(fit*F[:,h,None,:],X[:,h])
                row["extra_calls"]+=1
    return rows


def _restores(q):
    """Two complementary interventions on the same Probe H1 and hold-out."""
    rows=[]
    for spectrum,cell in q[q.kind=="Probe"].groupby("spectrum"):
        pair=["cluster","uid","batch","case"]
        raw=cell[cell.method=="raw"][pair+["forecast"]].rename(columns={"forecast":"raw"})
        both=cell[cell.method.isin([S0,S1])].merge(raw,on=pair,validate="m:1")
        assert len(both)==384 and both.extra_calls.eq(2).all()
        assert np.isfinite(both[["restore_peak","restore_bg"]]).all().all()
        for method,seeds in [(MEAN,[S0,S1]),(S0,[S0]),(S1,[S1])]:
            v=both[both.method.isin(seeds)].copy()
            # Split the interaction equally by averaging both restoration orders.
            v["peak_contribution"]=.5*(v.forecast-v.restore_peak+v.restore_bg-v.raw)
            v["bg_contribution"]=.5*(v.forecast-v.restore_bg+v.restore_peak-v.raw)
            cols=["forecast","restore_peak","restore_bg","raw","peak_contribution","bg_contribution"]
            clusters=v.groupby("cluster")[cols].mean()
            assert list(clusters.index)==list(range(80700,80712))
            r=dict(method=method,spectrum=spectrum,n=len(v),**clusters.mean().to_dict())
            for k in ["peak_contribution","bg_contribution"]:
                draws=WEIGHTS@clusters[k].to_numpy()/12
                r[k+"_ci95"]=np.quantile(draws,[.025,.975]).tolist()
            rows.append(r)
    return rows


def reduce(rows):
    q=rows.copy()
    assert len(q)==15360 and int(q.extra_calls.sum())==1536
    assert not q.duplicated(["uid","case","method"]).any()
    assert set(q.method)==set(LIVE+PAIRS[TUNE])
    assert set(q.spectrum)=={"Mx","X"}
    assert set(map(tuple,q[GROUP[:3]].drop_duplicates().to_numpy()))==set(CELLS)
    assert q.groupby(GROUP+["method"]).size().eq(192).all()
    assert q.groupby(GROUP+["method","uid"]).batch.nunique().eq(2).all()
    assert set(q.uid)==set(range(645600,645696))
    assert set(q.batch)=={"O","V"}
    for k in ("peak","bg"):
        np.testing.assert_allclose(q[k+"_direct_sq"],q[k+"_amp_sq"]+q[k+"_phase_sq"],atol=1e-12)
    np.testing.assert_allclose(q.direct**2,q.direct_sq,atol=1e-12)
    np.testing.assert_allclose(q.direct_sq,q.peak_direct_sq+q.bg_direct_sq,atol=1e-12)
    assert np.isfinite(q[[k for k in METRICS if not k.endswith("phase_deg")]]).all().all()
    allrows=pd.concat([q]+[q[q.method.isin(seeds)].assign(method=m) for m,seeds in PAIRS.items()])
    groups=allrows.groupby(GROUP+["method"])
    t=groups[METRICS].mean()
    t["n"]=groups.size()
    t["peak_direct_share"]=t.peak_direct_sq/t.direct_sq.replace(0,np.nan)
    assert len(t)==110
    out=t.reset_index().astype(object)
    return dict(training=0,gate=3,panel="Q",summary=out.where(out.notna(),None).to_dict("records"),
                probe_restores=_restores(q),extra_calls=int(q.extra_calls.sum()),
                definitions={
                    "reference":"H1 of uncorrupted responses X and force on hits 0,1. Hit 2 held out.",
                    "peak":"Union of bins within 8 Hz (two Q bins) of any true mode. bg is its complement.",
                    "means":"Per record, then equal means over 96 parents and O/V. Two seeds pooled at score level.",
                    "amp_rel":"L2 magnitude difference divided by L2 truth magnitude within the region.",
                    "amp_bias":"Signed magnitude error projected onto true magnitude, divided by regional truth energy.",
                    "phase_deg":"Mean absolute wrapped angular error weighted by true power, valid nonzero pairs only.",
                    "phase_valid_power":"Fraction of truth energy where both phases are defined.",
                    "squared":"For each region, amp_sq + phase_sq = direct_sq of this region, normalized by full truth energy. The two regions sum to mean squared direct.",
                    "peak_direct_share":"Ratio of mean squared errors, null if direct is identically zero.",
                    "probe_restores":"Offline gate-3 forecast after exact matched raw H1 replaces just peak or just bg. Contributions average the two restoration orders, summing to original forecast minus raw. Paired 12-cluster percentile intervals use 4000 replicates, seed 298021. Excluded from guards."})


def report_lines(d):
    rows={(r["spectrum"],r["db"],r["cal"],r["kind"],r["method"]):r for r in d["summary"]}
    lines=["## 4. Q 共振峰顶与背景的幅相误差","",
           "gate 3，直接误差和模态拟合误差均以未加噪前两锤的 H1 为真值，LOH 用第三锤检验。"
           "距任一真模态不超过 8 Hz 的频点归为峰顶，其余为背景。"
           "幅值误差为区内幅值差的相对 L2 范数，偏置为幅值差在真值幅值上的相对投影，负号表示压低。"
           "相位取真值功率加权的最短绝对角差，排除任一幅值为零的位置。","",
           "下表选取无加噪 Probe，保留原 L16 谱。除相位外均以百分数显示。"
           "五种工况与各种子结果见 q_peak_bias.json。","",
           "| 谱 | 方法 | 直接 | 模态 | LOH | 峰顶幅误差 | 峰顶偏置 | 峰相位 ° | 背景幅误差 | 背景相位 ° |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def angle(a):
        return f"{a:.2f}" if a is not None else "—"
    for w in ("Mx","X"):
        for m in ("raw","Wsingle",TUNE,MEAN,PROTECT):
            r=rows[w,30,"L16","Probe",m]
            lines.append(f"| {w} | {m} | {100*r['direct']:.2f} | {100*r['modal_frf']:.2f} | "
                         f"{100*r['forecast']:.2f} | {100*r['peak_amp_rel']:.2f} | "
                         f"{100*r['peak_amp_bias']:+.2f} | {angle(r['peak_phase_deg'])} | "
                         f"{100*r['bg_amp_rel']:.2f} | {angle(r['bg_phase_deg'])} |")
    lines.extend(["","### Probe 区域回填对照","",
        "对两个 TimeOnly 种子分别用同条 Probe 的 raw H1 回填指定频区，再走冻结 pLSCF 和 LSFD。"
        "下表列出平均 LOH 误差和两种回填顺序下的平均误差贡献。两区贡献之和等于原模型与 raw 的 LOH 差，"
        "以百分点计，括号内为 12 簇配对 Bootstrap 的 95% 区间。","",
        "| 谱 | 原模型 % | 只回填峰顶 % | 只回填背景 % | raw % | 峰顶贡献 pp | 背景贡献 pp |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    def contribution(r,k):
        a,b=r[k+"_ci95"]
        return f"{100*r[k]:+.2f} [{100*a:+.2f}, {100*b:+.2f}]"
    for r in d["probe_restores"]:
        if r["method"]!=MEAN:
            continue
        lines.append(f"| {r['spectrum']} | {100*r['forecast']:.2f} | {100*r['restore_peak']:.2f} | "
                     f"{100*r['restore_bg']:.2f} | {100*r['raw']:.2f} | "
                     f"{contribution(r,'peak_contribution')} | {contribution(r,'bg_contribution')} |")
    lines.extend(["","回填仅用于离线归因，未参与评分或门禁。它同时改变该区域的幅值与相位，"
                  "可定位误差来自哪些频区，不能单独证明某一种幅相偏差或网络层是唯一原因。",""])
    return lines
