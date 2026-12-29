"""Deterministic renderer for the B2-v2 stage-one release report.

The renderer consumes only the reduced CSV tables and local metadata. It never
loads a waveform or invokes a scorer, keeping report generation reproducible
during the proof job.
"""
from pathlib import Path
import json
import math
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"


def _guard_counts(guard, method):
    a = guard[guard.method == method]
    result = []
    for metric in ("f1", "weak", "energy", "forecast"):
        q = a[a.metric == metric]
        col = "passed" if "passed" in q.columns else "pass"
        result.append(int(q[col].sum()))
    return result + [sum(result)]


def _mean(summary, panel, spectra, method, gate, metric):
    q = summary[(summary.panel == panel) & summary.spectrum.isin(spectra) &
                (summary.method == method) & (summary.gate == gate)]
    return float(q[metric].mean()) if len(q) else math.nan


def _minimum(summary, panel, spectra, method, gate, metric):
    q = summary[(summary.panel == panel) & summary.spectrum.isin(spectra) &
                (summary.method == method) & (summary.gate == gate)]
    return float(q[metric].min()) if len(q) else math.nan


def _fmt(x, digits=3):
    return "—" if pd.isna(x) else f"{x:.{digits}f}"


def render(summary, guard, baseline, training):
    lines = [
        "# B2-v2 阶段一结果", "",
        "本轮只使用 Seed 0 的 step 15,000 EMA，训练已停止。主端点是 "
        "B2-v2+Protect 的 outZ 是主端点，裸 B2-v2 只作单通道对照诊断。第三件实物继续封存。", "",
        "## 门控状态", "",
        "| 方法 | F1 | weak | energy | forecast | 合计 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in ("B2-v2+Protect", "B2-v2"):
        vals = _guard_counts(guard, method)
        lines.append(f"| {method} | {vals[0]}/10 | {vals[1]}/10 | "
                     f"{vals[2]}/10 | {vals[3]}/10 | {vals[4]}/40 |")

    lines += ["", "## 阶段一放行红线", "",
              "| 条件 | 实测 | 要求 | 状态 |", "|---|---:|---:|---|"]
    principal = "B2-v2+Protect"
    checks = [
        ("Q 有色 Mx/X gate=3 F1", _minimum(summary, "Q", ["Mx", "X"], principal, 3, "f1"), 85.5),
        ("T 有色 Mx/X gate=3 F1", _minimum(summary, "T", ["Mx", "X"], principal, 3, "f1"), 40.0),
        ("T W gate=3 F1", _minimum(summary, "T", ["W"], principal, 3, "f1"), 37.0),
        ("F 有色 Mx/X gate=3 F1", _minimum(summary, "F", ["Mx", "X"], principal, 3, "f1"), 56.5),
    ]
    for label, value, limit in checks:
        ok = bool(not pd.isna(value) and value >= limit)
        lines.append(f"| {label} | {_fmt(value)}% | >= {limit:.1f}% | "
                     f"{'PASS' if ok else 'FAIL'} |")
    loh = _mean(summary, "F", ["Mx", "X"], principal, 3, "loh_err")
    tune = _mean(summary, "F", ["Mx", "X"], "SC-Tune", 3, "loh_err")
    b2_loh = summary[(summary.panel == "F") & summary.spectrum.isin(["Mx", "X"]) &
                     (summary.method == principal) & (summary.gate == 3)].set_index("spectrum").loh_err
    tune_loh = summary[(summary.panel == "F") & summary.spectrum.isin(["Mx", "X"]) &
                       (summary.method == "SC-Tune") & (summary.gate == 3)].set_index("spectrum").loh_err
    ok = bool(len(b2_loh) == len(tune_loh) == 2 and (b2_loh <= tune_loh).all())
    lines.append(f"| F 有色 Mx/X LOH <= SC-Tune | {_fmt(loh, 6)} vs {_fmt(tune, 6)} | <= SC-Tune | "
                 f"{'PASS' if ok else 'FAIL'} |")

    lines += ["", "## 5 dB 主表", "",
              "gate=3 是主指标，gate=4 单独列为诊断。R 谱已移入 appendix_R。", "",
              "| 板 / 谱 | 方法 | gate | F1 | J | unmatched | LOH | weak % |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary.sort_values(["panel", "spectrum", "method", "gate"]).itertuples():
        weak = "—" if pd.isna(row.weak_pct) else f"{row.weak_pct:.2f}"
        lines.append(f"| {row.panel} / {row.spectrum} | {row.method} | {row.gate} | "
                     f"{row.f1:.3f} | {row.matched:.3f} | {row.unmatched:.3f} | "
                     f"{row.loh_err:.6f} | {weak} |")

    max_error = max(baseline.values()) if baseline else math.nan
    lines += ["", "## 基线熔断", "",
              f"Wsingle 与 SC-MC 的最大绝对偏差为 {_fmt(max_error, 9)} pp。门限为 0.05 pp。",
              "", "## 训练摘要", "",
              json.dumps(training, ensure_ascii=False, sort_keys=True, indent=2)]
    return "\n".join(lines)


def write(summary=None, guard=None, baseline=None, training=None, path=None):
    summary = pd.read_csv(OUT / "stage1_summary.csv") if summary is None else summary
    guard = pd.read_csv(OUT / "stage1_guard.csv") if guard is None else guard
    if baseline is None:
        seal = json.loads((HERE / "M0_SEAL.json").read_text(encoding="utf8"))
        baseline = seal.get("baseline_errors_pp", {})
    if training is None:
        p = OUT / "train_s0.json"
        training = json.loads(p.read_text(encoding="utf8")) if p.is_file() else {}
    path = OUT.parent / "B2V2_STAGE1_REPORT.md" if path is None else Path(path)
    path.write_text(render(summary, guard, baseline, training), encoding="utf8", newline="\n")
    return path


if __name__ == "__main__":
    print(write())

