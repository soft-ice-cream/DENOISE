"""Post-score reference-level diagnosis, gate 3. No signal or truth fed to denoising."""
import numpy as np
import pandas as pd
from full25k import JOINT, SHARDS, S0, S1, PRIMARY, read, sha, sources

DF = {"F": .25, "Q": 4.}
SPEC = {"F": PRIMARY, "Q": ["Mx", "X"]}
COMP = {"F": ["Ws", "ST0", "ST1"], "Q": ["SA0", "SA1"]}
KEY = ["uid", "case", "holdout", "ref"]


def extract(b, tag, holdout, ref, resolved, hits, method, gain0, graded=None):
    """Called only after frozen detection and scoring of one fold."""
    pn = tag["panel"]
    if (pn not in SPEC or tag["spectrum"] not in SPEC[pn] or tag["db"] != 5
            or tag["cal"] != "L4" or method not in (S0, S1)):
        return []
    assert tag["kind"] == "Added"
    if graded is None:
        graded = b.grade(ref, resolved, .5 if pn == "F" else 8.)
    score, ix, mm, yes = graded
    assert yes == hits and len(yes) == score["J"] and len(ref) == score["R"]
    i, j, h = next(row for row in b.ps.p.folds if row[2] == holdout)
    g = np.asarray(gain0)
    assert g.ndim == 4 and g.shape[-1] == 1025
    # Each peak's gain is measured on the input records of this fold only.
    pair_gain = g[:, [i, j]].mean(axis=(0, 1, 2), dtype=np.float64)
    freq = np.array([r["f"] for r in ref], dtype=float)
    out = []
    for k, r in enumerate(ref):
        f = float(r["f"])
        pos = int(np.rint(f/DF[pn]))
        assert 0 <= pos <= 1024
        gap = np.min(abs(np.delete(freq, k)-f)) if len(freq) > 1 else None
        status = "hit" if k in hits else "rejected" if k in ix else "unpaired"
        out.append(dict(panel=pn, uid=tag["uid"], case=tag["case"], batch=tag["batch"],
                        spectrum=tag["spectrum"], holdout=h, ref=k, method=method,
                        hz=f, zeta=float(r["z"]), weak=int(bool(r.get("weak"))),
                        gap_hz=gap, peak_bin=pos, gain0=float(pair_gain[pos]),
                        status=status, mac=mm.get(k), pred=ix.get(k)))
    return out


def _references(pn):
    """Authenticate the archived reference IDs, hit bits and denominators."""
    manifest = read(JOINT/"MANIFEST.json")["blocks"]
    refs = []
    keys = ["case", "holdout", "method"]
    fields = keys + ["ref", "hz", "mac", "hit", "weak"]
    for shard in SHARDS:
        if shard[0] != pn:
            continue
        for d in sources(shard, False):
            ok = d.parent/"OK.json"
            assert sha(ok) == manifest[d.parent.name]["sha256"]
            files = read(ok)["files"]
            for name in ("scores.csv.gz", "reference.csv.gz"):
                assert sha(d/name) == files[d.name+"/"+name]
            s = pd.read_csv(d/"scores.csv.gz")
            s = s[(s.gate == 3) & (s.db == 5) & (s.cal == "L4") & (s.kind == "Added")
                  & s.spectrum.isin(SPEC[pn]) & s.method.isin(COMP[pn])]
            assert s.uid.eq(int(d.name)).all() and s.panel.eq(pn).all()
            assert len(s) == (54 if pn == "F" else 8)
            x = pd.read_csv(d/"reference.csv.gz", usecols=fields)
            x = x.merge(s[keys+["uid", "spectrum", "batch"]], on=keys, validate="m:1")
            assert not x.duplicated(keys+["ref"]).any()
            assert x.hit.eq(x.mac.ge(.8)).all()
            counts = x.groupby(keys).agg(R=("ref","size"), J=("hit","sum"))
            y = s.set_index(keys).loc[counts.index]
            assert len(counts) == len(s) and counts.eq(y[["R", "J"]]).all().all()
            if pn == "Q":
                assert x.weak.isin([True, False]).all()
                assert x.groupby(keys).weak.sum().eq(y.weak).all()
                assert (x.weak*x.hit).groupby([x[k] for k in keys]).sum().eq(y.weak_joint).all()
            else:
                x["weak"] = False
            refs.append(x)
    x = pd.concat(refs, ignore_index=True)
    hits = x.pivot(index=KEY, columns="method", values="hit")[COMP[pn]]
    assert hits.isin([0, 1]).all().all()
    identity = x[KEY+["spectrum", "batch", "weak", "hz"]].drop_duplicates()
    assert len(identity) == len(hits)
    return identity.merge(hits.reset_index(), on=KEY, validate="1:1")


def _stats(x):
    missed = x.status.ne("hit")
    n = len(x)
    m = int(missed.sum())
    u = int(x.status.eq("unpaired").sum())
    def gain(sel):
        return float(x.loc[sel, "gain0"].mean()) if sel.any() else None
    return dict(n=n, missed=m, unpaired=u, rejected=m-u, miss_pct=100*m/n if n else None,
                gain_miss=gain(missed), gain_hit=gain(~missed))


def _profile(x, pn):
    out = _stats(x)
    f, w = x.hz, x.bw_bins
    low = .015*2048*DF[pn]
    dense = x.gap_hz.le(1.5)
    groups = {
        "freq": [("<7.68 Hz", f.lt(7.68)), ("[7.68,20) Hz", f.ge(7.68)&f.lt(20)),
                 ("[20,60] Hz", f.between(20,60)), (">60 Hz", f.gt(60))],
        "bw": [("<1.5 bins", w.lt(1.5)), ("[1.5,3] bins", w.between(1.5,3)),
               (">3 bins", w.gt(3))],
        "dense": [("<=1.5 Hz", dense), (">1.5 Hz or isolated", ~dense)],
        "synth_floor": [(f"<{low:g} Hz", f.lt(low)), (f">={low:g} Hz", f.ge(low))],
    }
    for field, partitions in groups.items():
        rows = []
        for label, mask in partitions:
            r = _stats(x[mask])
            share = 100*r["missed"]/out["missed"] if out["missed"] else None
            rows.append(dict(bin=label, share_pct=share, **r))
        assert sum(r["n"] for r in rows) == out["n"]
        assert sum(r["missed"] for r in rows) == out["missed"]
        out[field] = rows
    return out


def _panel(x, pn):
    hist = _references(pn)
    pairs = KEY+["batch", "spectrum", "weak"]
    assert len(x) == 2*len(hist)
    assert x.status.isin(["hit", "unpaired", "rejected"]).all()
    assert x.status.eq("unpaired").eq(x.mac.isna()).all()
    assert x.status.eq("unpaired").eq(x.pred.isna()).all()
    assert x.status.eq("hit").eq(x.mac.ge(.8)).all()
    assert x.gain0.between(.05-1e-7, 1+1e-7).all()
    assert np.isfinite(x[["hz","zeta"]]).all().all()
    assert x.groupby(KEY).method.nunique().eq(2).all() and set(x.method) == {S0, S1}
    assert x.groupby(KEY)[["hz","zeta","gain0","peak_bin","gap_hz"]].nunique(dropna=False).eq(1).all().all()
    assert not x.duplicated(KEY+["method"]).any()
    hist["weak"] = hist.weak.astype(int)
    v = x.merge(hist, on=pairs, validate="m:1", suffixes=("", "_hist"))
    assert len(v) == len(x) and np.allclose(v.hz, v.hz_hist, rtol=1e-11, atol=1e-10)
    if pn == "Q":
        v = v[v.weak == 1].copy()
    v["bw_bins"] = 2*v.zeta*v.hz/DF[pn]
    v = v.sort_values(KEY+["method"]).reset_index(drop=True)
    # Archived seeds are boolean hit masks. Count each eligible reference once per B2 seed.
    union = v[COMP[pn]].eq(1).any(axis=1)
    mask = {"any": union}
    if pn == "F":
        mask.update(Wsingle=v.Ws.eq(1), SC_Tune=v[["ST0","ST1"]].eq(1).any(axis=1))
    stats = {}
    for seed, subset in [("s0", v.method.eq(S0)), ("s1", v.method.eq(S1)), ("pooled", v.method.notna())]:
        stats[seed] = {}
        for name, eligible in mask.items():
            sel = v[eligible & subset]
            stats[seed][name] = {"all": _profile(sel, pn)}
            for spec in SPEC[pn]:
                stats[seed][name][spec] = _stats(sel[sel.spectrum == spec])
    # One record for either or both B2 misses. Keep both outcomes to expose seed discordance.
    a, b = [v[union & v.method.eq(m)].reset_index(drop=True) for m in (S0, S1)]
    assert a[KEY].equals(b[KEY])
    cols = KEY+["spectrum", "batch", "hz", "zeta", "bw_bins", "gap_hz", "peak_bin", "gain0", *COMP[pn]]
    cases = a[cols].copy()
    for seed, d in [("s0", a), ("s1", b)]:
        for k in ("status", "mac", "pred"):
            cases[seed+"_"+k] = d[k]
    cases = cases[(a.status!="hit") | (b.status!="hit")]
    both = int(((a.status!="hit") & (b.status!="hit")).sum())
    assert len(cases)+both == stats["pooled"]["any"]["all"]["missed"]
    return dict(bin_hz=DF[pn], synthetic_floor_hz=.015*2048*DF[pn], weak_only=pn=="Q",
                total_refs=len(v)//2, any_archive_hit=len(a), missed_either=len(cases),
                missed_both=both, summary=stats, columns=list(cases.columns),
                cases=cases.astype(object).where(cases.notna(),None).values.tolist())


def reduce(rows):
    assert set(rows.panel) == {"F", "Q"}
    return dict(training=0, gate=3, db=5, cal="L4", endpoint="outZ",
                definitions=dict(
                    eligible="F: Ws or ST0 or ST1 hit. Q: weak and (SA0 or SA1 hit). No seed duplication on the archive side.",
                    unit="One UID, case, holdout, reference ID and B2 seed per opportunity. Pooled counts both B2 seeds.",
                    missed="Unpaired or paired but MAC < 0.8. miss_pct uses eligible references within bin. share_pct uses all misses in the comparison.",
                    cases="One row per eligible reference missed by either B2 seed. Both outcomes included. Archived method columns are binary hits.",
                    gain0="Mean amplitude multiplier at round(f/df), over both non-held strikes, drives and channels. No response-dependent peak search.",
                    bw_bins="2*zeta*hz/bin_hz. gap_hz is nearest other reference distance before any filtering.",
                    synthetic_floor_hz="0.015 cycles/sample times 2048 times native FFT resolution."),
                **{pn: _panel(rows[rows.panel == pn].copy(), pn) for pn in ("F", "Q")})


def report_lines(d):
    lines = ["### 框架 F 与 Q 弱阶漏检（5 dB，L4，gate 3）", "",
             "F 取 W、Mx、X，Q 只取 Mx、X 的弱阶。归档双种子任一命中即纳入，联合参照对同一模态去重。"
             "下表为折次内的参考模态出现次数，每个 B2 种子各计一次。不同参照行存在重叠。", "",
             "| 面板及参照 | 机会 | 未配对 | 配对但 MAC < 0.8 | 漏检率 | s0 / s1 漏检 | 两种子均漏检 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    def pct(x):
        return "—" if x is None else f"{x:.1f}%"
    def gain(x):
        return "—" if x is None else f"{x:.3f}"
    for pn, ref, label in [("F","Wsingle","F · Wsingle"), ("F","SC_Tune","F · SC-Tune"),
                           ("F","any","F · 二者并集"), ("Q","any","Q 弱阶 · SC-A")]:
        s = d[pn]["summary"]
        r = s["pooled"][ref]["all"]
        counts = " / ".join(str(s[k][ref]["all"]["missed"]) for k in ["s0", "s1"])
        both = d[pn]["missed_both"] if ref == "any" else "—"
        lines.append(f"| {label} | {r['n']} | {r['unpaired']} | {r['rejected']} | {pct(r['miss_pct'])} | {counts} | {both} |")
    lines.extend(["", "分桶取 F 联合参照与 Q 弱阶参照。漏检占比以该板全部漏检为分母，桶内漏检率以该桶归档命中机会为分母。"
                  "峰顶增益为参考频率最近 FFT 点的实际 gain0，按参与拟合的两锤、驱动和通道平均，越小表示入口衰减越强。", "",
                  "| 板 | 维度 | 桶 | 漏检 / 机会 | 漏检占比 | 桶内漏检率 | 漏检 / 保留峰顶增益 |",
                  "|---|---|---|---:|---:|---:|---:|"])
    for pn in ("F","Q"):
        s = d[pn]["summary"]["pooled"]["any"]["all"]
        for k, label in [("freq","频率"), ("bw","带宽"), ("dense","最近间距"), ("synth_floor","合成下限")]:
            if k=="synth_floor" and pn=="F":
                continue
            for r in s[k]:
                bucket = r["bin"].replace("or isolated","或孤立").replace("<=", "≤").replace(">=", "≥")
                lines.append(f"| {pn} | {label} | {bucket} | {r['missed']} / {r['n']} | {pct(r['share_pct'])} | "
                             f"{pct(r['miss_pct'])} | {gain(r['gain_miss'])} / {gain(r['gain_hit'])} |")
    lines.extend(["", "半功率带宽按 2ζf 除以原生分辨率，F 为 0.25 Hz，Q 为 4 Hz。"
                  "1.5 Hz 在 F 对应 6 个频点。合成频率下限 0.015 周期/采样对应 F 的 7.68 Hz、Q 的 122.88 Hz。"
                  "这些分层反映关联，单看入口增益无法判定漏检由平滑、后续迭代或时域感受野造成。", ""])
    return lines
