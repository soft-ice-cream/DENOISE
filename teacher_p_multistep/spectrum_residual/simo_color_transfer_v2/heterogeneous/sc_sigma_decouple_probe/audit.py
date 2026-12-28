"""Reduce only within a panel, spectrum, gate and method."""
import numpy as np
import pandas as pd
from runtime import BASELINE, PRIMARY, RESULTS, ROOT, VARIANTS, read, save

KEY = ["panel", "spectrum", "gate", "method"]
METRICS = ["f1", "matched", "unmatched", "loh_err"]
REFS = ["Wsingle", "SC-MC", "SC-A"]


def aggregate(rows):
    if rows.empty:
        return pd.DataFrame(columns=KEY+["n", *METRICS, "weak_pct"])
    group = rows.groupby(KEY, sort=True)
    scores = group[METRICS].mean()
    scores.insert(0, "n", group.size())
    scores["weak_pct"] = 100*group.weak_hit.sum()/group.weak.sum().replace(0, np.nan)
    return scores.reset_index()


def reference():
    df = pd.read_csv(BASELINE, float_precision="round_trip")
    assert df.db.eq(5).all() and df.cal.eq("L4").all() and not df.duplicated(KEY).any()
    return df.rename(columns={"forecast": "loh_err"})


def baseline_errors(scores):
    a = scores.query("panel == 'T' and gate == 3").merge(reference(), on=KEY,
                                                        suffixes=("", "_ref"), validate="1:1")
    errors = {}
    for m, name in zip(REFS[:2], ["wsingle", "scmc"]):
        sub = a[a.method == m]
        assert set(sub.spectrum) == set(PRIMARY) and sub.n.eq(36).all()
        diff = abs(sub.f1-sub.f1_ref)
        assert np.isfinite(diff).all()
        errors[name+"_repro_max_abs_diff"] = float(diff.max())
    return errors


def deltas(scores):
    variants = scores[scores.method.isin(VARIANTS)].copy()
    base = reference().set_index(KEY)
    for method in REFS:
        for metric in ["f1", "unmatched"]:
            variants[metric+"_vs_"+method] = [
                getattr(r, metric)-base.loc[(r.panel, r.spectrum, r.gate, method), metric]
                for r in variants.itertuples()]
    return variants


def stage_one(scores):
    d = deltas(scores)
    d = d[(d.panel == "T") & (d.gate == 3)]
    passed = []
    for m in VARIANTS:
        t = d[d.method == m].set_index("spectrum")
        color = t.loc[["Mx", "X"]].mean(numeric_only=True)
        if (color["f1_vs_SC-MC"] >= 5 and
                (color.f1_vs_Wsingle >= -2.5 or color["f1_vs_SC-A"] > 0) and
                t.loc["W", "f1_vs_Wsingle"] >= 0):
            passed.append(m)
    return passed


def decision(status, scores):
    result = dict(status=status, branch="unresolved", gate=3, spectra=PRIMARY)
    if status.startswith("blocked_"):
        return result
    passed = stage_one(scores)
    d = deltas(scores)
    d = d[(d.gate == 3) & d.spectrum.isin(PRIMARY)]
    t = d[(d.panel == "T") & (d.spectrum != "W")].groupby("method").f1.mean()
    best = max(VARIANTS, key=t.get)
    result.update(stage_one_passed=passed, best_T=best, branch="train_native_colored_base")
    if status == "completed_stage1_stop_b2":
        assert not passed
        return result
    assert status == "completed_full" and passed
    ws = d[d.method == best].set_index(["panel", "spectrum"]).f1_vs_Wsingle
    gaps = dict(Q_W=float(ws["Q", "W"]), Q_color=float(ws["Q"].loc[["Mx", "X"]].mean()),
                F_primary=float(ws["F"].loc[PRIMARY].mean()))
    result["additional_gaps_pp"] = gaps
    if best in passed and gaps["Q_W"] >= 0 and min(gaps["Q_color"], gaps["F_primary"]) >= -2:
        result["branch"] = "unroll_from_teacher_p"
    return result


def table(df):
    lines = ["|面板|谱|方法|gate|折数|F1 %|Δ Ws (pp)|Δ C (pp)|Δ A (pp)|matched|unmatched|Δ unmatched vs Ws|LOH|",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in df.sort_values(["panel", "spectrum", "method", "gate"]).to_dict("records"):
        values = [str(r[k]) for k in ("panel", "spectrum", "method", "gate", "n")]
        values += [f"{r[k]:.5f}" for k in ("f1", "f1_vs_Wsingle", "f1_vs_SC-MC", "f1_vs_SC-A",
                                           "matched", "unmatched", "unmatched_vs_Wsingle", "loh_err")]
        lines.append("|"+"|".join(values)+"|")
    return lines if len(df) else []


def audit():
    status = read(RESULTS/"probe_status.json")
    scores = pd.read_csv(RESULTS/"probe_scores.csv", float_precision="round_trip")
    ref = reference()[KEY+["n", "f1", "unmatched", "loh_err", "weak_pct"]].copy()
    ref["source"] = "sc_5db_mainline"
    v = scores[scores.method.isin(VARIANTS)].copy()
    v["source"] = "probe"
    ledger = pd.concat([ref, v], ignore_index=True) if len(v) else ref.assign(matched=np.nan)
    ledger["db"], ledger["cal"] = 5, "L4"
    delta = deltas(scores)
    for name, df in [("method_ledger", ledger), ("delta_summary", delta[delta.spectrum != "R"]),
                     ("appendix_R", delta[delta.spectrum == "R"])]:
        df.to_csv(RESULTS/(name+".csv"), index=False, lineterminator="\n")
    dec = decision(status["status"], scores)
    save(RESULTS/"decision.json", dec)
    manifest = read(RESULTS/"input_manifest.json")
    lines = [f"状态 `{dec['status']}`，路线 `{dec['branch']}`。",
             f"运行 {manifest['run']}，通道 `{manifest['channel']}`。严格单通道、零训练、零权重更新。",
             "仅 gate 3 的 W、Mx、X 参与判定。gate 4 单列诊断。Ws、C、A 分别为 Wsingle、SC-MC、SC-A。",
             "Δ 为实测值减同面板、同谱、同 gate 的归档值。unmatched 为每折未匹配极点数，越低越好。",
             "计数 " + "，".join(f"{k} {status[k]}" for k in ["forward", "h1", "plscf", "lsfd"])]
    if not len(scores):
        lines.append("未提供输入，未进行实测，不能选择研究路线。")
    else:
        lines += ["## T 双基线复现", "gate 3 最大绝对偏差 " +
                  "，".join(f"{k} {status[k+'_repro_max_abs_diff']:.9g} pp" for k in ["wsingle", "scmc"]),
                  "任一偏差达到 0.05 pp 即停止。"]
        replay = scores[scores.method.isin(REFS)].merge(ref, on=KEY, suffixes=("", "_old"))
        lines += ["|谱|方法|gate|实测 F1 %|归档 F1 %|实测 unmatched|归档 unmatched|",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for r in replay.itertuples():
            lines.append(f"|{r.spectrum}|{r.method}|{r.gate}|{r.f1:.6f}|{r.f1_old:.6f}|"
                         f"{r.unmatched:.5f}|{r.unmatched_old:.5f}|")
    if len(delta):
        lines += ["## 变体比较", f"裁剪比例 {status['clip_ratio']}。T 有色谱均值最高的是 `{dec['best_T']}`。",
                  "通过 Stage 1 的变体为 " + (", ".join(dec["stage_one_passed"]) or "无，按止损规则跳过 Q 和 F。")]
        if "additional_gaps_pp" in dec:
            lines.append("相对 Ws 的差值 " + "，".join(f"{k} {v:+.4f} pp" for k, v in dec["additional_gaps_pp"].items()))
        lines += table(delta[delta.spectrum != "R"])
    for filename, title in [("DECISION.md", "路线判定"), ("RESULTS_REPORT.md", "精确噪声谱解耦实测")]:
        body = ["# "+title, *lines]
        if filename == "RESULTS_REPORT.md" and (delta.spectrum == "R").any():
            body += ["## appendix_R", *table(delta[delta.spectrum == "R"])]
        (ROOT/filename).write_text("\n".join(x+("\n" if not x.startswith("|") else "") for x in body)+"\n",
                                  encoding="utf-8", newline="\n")
    print(dec, flush=True)


if __name__ == "__main__":
    audit()
