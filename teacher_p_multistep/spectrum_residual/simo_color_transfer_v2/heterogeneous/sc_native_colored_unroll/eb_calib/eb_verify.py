"""Independent EB-Calib reducer and content-addressed release seal."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
REPO = HERE.parents[5]
sys.path.insert(0, str(PARENT)); sys.path.insert(0, str(PARENT.parent)); sys.path.insert(0, str(HERE))

import full25k as fp
import diag25k_ckpt as ck
S0, S1 = ck.S0, ck.S1
P0, P1 = "B2-TimeOnly+Protect-s0", "B2-TimeOnly+Protect-s1"
E0, E1 = "B2-TimeOnly+EB+Protect-s0", "B2-TimeOnly+EB+Protect-s1"
LIVE = [P0, P1, E0, E1]

PROTECTED = "B2-TimeOnly+Protect"
EB_PROTECTED = "B2-TimeOnly+EB+Protect"
POOLS = {PROTECTED: [P0, P1], EB_PROTECTED: [E0, E1]}
ROOT = HERE / "results"
FILES = [ROOT / "invariants.json", ROOT / "eb_guard.csv", ROOT / "eb_5db.csv",
         ROOT / "gamma_stats.json", HERE / "EB_CALIB_REPORT.md"]
SEAL = HERE / "EB_CALIB_SEAL.json"
METRICS = fp.METRICS
KEYS = ["panel", "spectrum", "gate", "method"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def save(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                    sort_keys=True, allow_nan=False) + "\n", encoding="utf8")


def baseline(dest):
    frames = [csv(dest / f"base-{s}.csv.gz") for s in fp.SHARDS]
    errors = fp.align(pd.concat(frames, ignore_index=True))
    assert max(errors.values()) < 0.05, errors
    return errors


def collect(dest, run, source):
    frames, gammas = [], []
    counts, hashes = {}, {}
    for shard in fp.SHARDS:
        meta = read(dest / f"live-{shard}.json")
        assert meta["training"] == 0 and meta["endpoint"] == "outZ"
        assert meta["run"] == run and meta["source"] == source and meta["shard"] == shard
        assert set(meta["weights"]) == {S0, S1}
        scores_path = dest / f"live-{shard}-scores.csv.gz"
        gamma_path = dest / f"live-{shard}-gamma.csv.gz"
        assert sha(scores_path) == meta["files"][scores_path.name]
        assert sha(gamma_path) == meta["files"][gamma_path.name]
        hashes[scores_path.name] = sha(scores_path)
        hashes[gamma_path.name] = sha(gamma_path)
        x, g = csv(scores_path), csv(gamma_path)
        assert len(x) == meta["rows"] and len(g) == meta["gamma_rows"]
        assert x.panel.eq(shard[0]).all() and x.gate.isin([3, 4]).all()
        assert set(x.method) == set(LIVE) | ({"raw"} if shard.startswith("Q") else set())
        assert np.isfinite(x[METRICS]).all().all() and x.f1.between(0, 100).all()
        assert np.isfinite(g.gamma).all() and g.gamma.between(0, 1).all()
        assert g.panel.eq(shard[0]).all()
        frames.append(x); gammas.append(g)
        for key, value in meta["counts"].items():
            counts[key] = counts.get(key, 0) + int(value)
    x = pd.concat(frames, ignore_index=True)
    g = pd.concat(gammas, ignore_index=True)
    assert not x.duplicated(fp.OBS + ["method", "gate", "holdout"]).any()
    return x, g, dict(counts), hashes


def pool(data):
    return pd.concat([data] + [data[data.method.isin(names)].assign(method=name)
                               for name, names in POOLS.items()], ignore_index=True)


def _diff_diagnostics(data, mask, fields, metrics):
    out = {}
    for field in fields:
        out[field] = {}
        column = f"diff_{field}_vs_diag"
        for metric in metrics:
            part = data[mask & data.metric.eq(metric)]
            if part.empty:
                out[field][metric] = {"max_abs": 0.0, "worst": None}
                continue
            values = part[column].astype(float)
            finite = values[np.isfinite(values)]
            if finite.empty:
                out[field][metric] = {"max_abs": None, "worst": None}
                continue
            idx = finite.abs().idxmax()
            row = part.loc[idx]
            worst = {key: (None if pd.isna(row[key]) else
                           (row[key].item() if isinstance(row[key], np.generic) else row[key]))
                     for key in ("panel", "kind", "db", "cal", "spectrum", "gate",
                                 "method", "metric") if key in row.index}
            worst["value"] = float(row[column])
            out[field][metric] = {"max_abs": float(abs(row[column])), "worst": worst}
    return out


def _check_diagnostics(name, diagnostics, limits):
    print(f"{name}={json.dumps(diagnostics, ensure_ascii=False, sort_keys=True)}", flush=True)
    failures = []
    for field, metric_limits in limits.items():
        for metric, limit in metric_limits.items():
            value = diagnostics[field][metric]["max_abs"]
            if value is None or value >= limit:
                failures.append({"field": field, "metric": metric,
                                 "max_abs": value, "limit": limit,
                                 "worst": diagnostics[field][metric]["worst"]})
    if failures:
        raise RuntimeError(f"{name} tolerance failure: " +
                           json.dumps(failures, ensure_ascii=False, sort_keys=True))


def summarize(data):
    g = data.groupby(KEYS, dropna=False)
    out = g[METRICS].mean()
    out["n"] = g.size()
    out["weak_pct"] = 100 * g.weak_hit.sum() / g.weak.sum().replace(0, np.nan)
    return out.reset_index()


def add_common(out):
    out = out.copy()
    out["db"] = 5; out["cal"] = "L4"
    out["role"] = np.where(out.gate == 3, "primary", "diagnostic")
    out["endpoint"] = "outZ"; out["training"] = 0
    return out


def guard_table(x):
    q = x[(x.panel == "Q") & (x.db >= 20) & (x.gate == 3) &
          x.spectrum.isin(fp.PRIMARY[1:]) &
          x.method.isin([P0, P1, E0, E1, "raw"])].copy()
    q = pool(q)
    out = fp.intervals(q, True, [P0, P1, PROTECTED, E0, E1, EB_PROTECTED])
    out["training"] = 0; out["endpoint"] = "outZ"
    out["paired_reference"] = "diag25k/B2-TimeOnly+Protect"
    diag = csv(PARENT / "results" / "diag25k" / "protect_guard.csv")
    diag = diag[diag.method == PROTECTED][["panel", "kind", "db", "cal", "spectrum",
        "gate", "metric", "delta", "lo", "hi", "pass"]]
    diag = diag.rename(columns={k: f"diag_{k}" for k in ("delta", "lo", "hi", "pass")})
    out = out.merge(diag, on=["panel", "kind", "db", "cal", "spectrum", "gate", "metric"],
                    how="left", validate="many_to_one")
    for k in ("delta", "lo", "hi"):
        out[f"diff_{k}_vs_diag"] = out[k] - out[f"diag_{k}"]
    diag_max = _diff_diagnostics(
        out, out.method.eq(PROTECTED), ["delta", "lo", "hi"],
        ["f1", "weak", "energy", "forecast"])
    _check_diagnostics("diag_guard_max_diff", diag_max, {
        "delta": {"f1": 0.05, "weak": 0.05, "energy": 1e-3, "forecast": 0.25},
        "lo": {"f1": 0.5, "weak": 0.5, "energy": 2e-3, "forecast": 1.0},
        "hi": {"f1": 0.5, "weak": 0.5, "energy": 2e-3, "forecast": 1.0},
    })
    return out.sort_values(["method", "kind", "db", "cal", "spectrum", "gate", "metric"]), diag_max


def gamma_table(g):
    keys = ["panel", "db", "cal", "kind", "spectrum"]
    rows = []
    for key, part in g.groupby(keys, dropna=False):
        a = part.gamma.to_numpy(float)
        values = {name: (None if pd.isna(value) else
                         (value.item() if isinstance(value, np.generic) else value))
                  for name, value in zip(keys, key)}
        rows.append(dict(values, n=int(len(a)), min=float(a.min()),
            p05=float(np.quantile(a, .05)), p50=float(np.quantile(a, .50)),
            p95=float(np.quantile(a, .95)), max=float(a.max()),
            frac_zero=float(np.mean(a == 0.0)), frac_one=float(np.mean(a == 1.0))))
    return sorted(rows, key=lambda r: tuple(str(r[k]) for k in keys))


def main_table(x):
    low = x[(x.db == 5) & x.method.isin(LIVE)]
    ref = fp.archive()
    ref = ref[(ref.db == 5) & ref.method.isin(fp.REFS) & ref.spectrum.isin(fp.PRIMARY)]
    live = pool(low)
    live = live[live.spectrum.isin(fp.PRIMARY)]
    out = add_common(summarize(pd.concat([ref, live], ignore_index=True)))
    diag = csv(PARENT / "results" / "diag25k" / "protect_5db.csv")
    diag_cols = ["panel", "spectrum", "gate"]
    diag = diag[(diag.method == PROTECTED) & diag.spectrum.isin(fp.PRIMARY)]
    diag = diag[diag_cols + METRICS + ["weak_pct"]]
    diag = diag.rename(columns={k: f"diag_{k}" for k in METRICS + ["weak_pct"]})
    out = out.merge(diag, on=diag_cols, how="left", validate="many_to_one")
    for k in METRICS + ["weak_pct"]:
        out[f"delta_vs_diag_protect_{k}"] = out[k] - out[f"diag_{k}"]
    paired = out[out.method == PROTECTED]
    diag_max = {}
    limits = {"f1": 0.05, "matched": 0.02, "unmatched": 0.02, "loh_err": 1e-3}
    for metric, limit in limits.items():
        values = paired[f"delta_vs_diag_protect_{metric}"].astype(float)
        finite = values[np.isfinite(values)]
        if finite.empty:
            entry = {"max_abs": None, "worst": None}
        else:
            idx = finite.abs().idxmax()
            row = paired.loc[idx]
            entry = {"max_abs": float(abs(row[f"delta_vs_diag_protect_{metric}"])),
                     "worst": {key: (None if pd.isna(row[key]) else
                                      (row[key].item() if isinstance(row[key], np.generic) else row[key]))
                               for key in ("panel", "spectrum", "gate", "method")}}
            entry["worst"]["value"] = float(row[f"delta_vs_diag_protect_{metric}"])
        diag_max[metric] = entry
        print(f"diag_5db_max_diff[{metric}]={json.dumps(entry, ensure_ascii=False, sort_keys=True)}",
              flush=True)
        if entry["max_abs"] is None or entry["max_abs"] >= limit:
            raise RuntimeError("diag_5db_max_diff tolerance failure: " +
                               json.dumps({metric: entry, "limit": limit},
                                          ensure_ascii=False, sort_keys=True))
    return out.sort_values(KEYS), diag_max


def render(table, guard, gamma, errors, counts, diag_guard_max_diff, diag_5db_max_diff):
    def rate(name):
        return f"{int(guard[guard.method == name]['pass'].sum())}/40"
    lines = ["# EB-Calib 零训练噪声底校准验证", "",
             "本轮 training=0，只读取封存的 B2-TimeOnly Seed 0/1 step 25,000 EMA。"
             "主端点为 outZ，第三件未见实物保持封存。", "",
             "## Q 高信噪比门禁", "",
             "| 方法 | F1 | weak | energy | forecast | 合计 |", "|---|---:|---:|---:|---:|---:|"]
    for name in (PROTECTED, EB_PROTECTED):
        lines.append(f"| {name} | " + " | ".join(
            f"{int(guard[(guard.method == name) & (guard.metric == k)]['pass'].sum())}/10"
            for k in ("f1", "weak", "energy", "forecast")) + f" | {rate(name)} |")
    lines.extend(["", "门禁按 diag25k 的 12 簇 Bootstrap seed=298021、4000 次抽样复用。"
                  "完整逐项结果见 [eb_guard.csv](results/eb_guard.csv)。", "",
                  "## 5 dB 主战场", "",
                  "下表只列 gate=3 的双种子均值。gate=4 与种子级明细位于 [eb_5db.csv](results/eb_5db.csv)。",
                  "", "| 板 / 谱 | Protect F1 | EB+Protect F1 | ΔF1 pp | ΔJ | Δunmatched | ΔLOH |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for panel in ("Q", "T", "F"):
        for spec in fp.PRIMARY:
            a = table[(table.panel == panel) & (table.spectrum == spec) &
                      (table.gate == 3) & (table.method == PROTECTED)].iloc[0]
            b = table[(table.panel == panel) & (table.spectrum == spec) &
                      (table.gate == 3) & (table.method == EB_PROTECTED)].iloc[0]
            lines.append(f"| {panel} / {spec} | {a.f1:.3f} | {b.f1:.3f} | "
                         f"{b.f1-a.f1:+.3f} | {b.matched-a.matched:+.3f} | "
                         f"{b.unmatched-a.unmatched:+.3f} | {b.loh_err-a.loh_err:+.6f} |")
    lines.extend(["", "## gamma 遥测", "", "`gamma=0` 表示严格旁路，`gamma=1` 表示完整使用原 PSD。",
                  "", "| 面板 | dB | 校准 | 工况 | 谱 | p50 | frac_zero | frac_one |",
                  "|---|---:|---|---|---|---:|---:|---:|"])
    for row in gamma:
        lines.append(f"| {row['panel']} | {row['db']} | {row['cal']} | {row['kind']} | "
                     f"{row['spectrum']} | {row['p50']:.6f} | {row['frac_zero']:.6f} | "
                     f"{row['frac_one']:.6f} |")
    lines.extend(["", "统计完整明细见 [gamma_stats.json](results/gamma_stats.json)。", "",
                  "## 跨模式一致性审计", "",
                  "以下最大绝对差记录 Mode A 与 diag25k 批处理之间的跨模式微扰。", "",
                  "```json", json.dumps({"diag_guard_max_diff": diag_guard_max_diff,
                                        "diag_5db_max_diff": diag_5db_max_diff},
                                       ensure_ascii=False, indent=2, sort_keys=True), "```", "",
                  f"Wsingle / SC-MC 基线最大复现偏差为 {max(errors.values()):.3g} pp。",
                  f"本轮处理波形 {counts.get('eb_rows', 0)} 条，其中 gamma=0 旁路 {counts.get('gamma_zero', 0)} 条。", "",
                  "## 结论", "", "EB-Calib 已完成零训练冻结验证，等待人工审核 Q guard 是否突破 38–40/40。", ""])
    return "\n".join(lines)


def file_hashes():
    paths = [*FILES, HERE / "eb_core.py", HERE / "eb_eval.py", HERE / "eb_invariants.py",
             HERE / "eb_verify.py", PARENT / "eval_full25k.py", PARENT / "full25k.py",
             PARENT / "diag25k_ckpt.py", PARENT / "eval_ema.py", PARENT / "DIAG25K_SEAL.json",
             PARENT / "FULL25K_SEAL.json", PARENT / "results" / "diag25k" / "protect_guard.csv",
             PARENT / "results" / "diag25k" / "protect_5db.csv", *ck.SNAPSHOTS.values(),
             PARENT.parent / "sc_joint_ema" / "single.py", PARENT.parent / "sc_joint_ema" / "bench.py",
             PARENT.parent / "sc_sigma_decouple_probe" / "runtime.py",
             REPO / ".github" / "workflows" / "eb-calib.yml"]
    sealed = {}
    for p in paths:
        assert p.is_file(), f"Missing sealed path: {p}"
        sealed[p.relative_to(REPO).as_posix()] = sha(p)
    return sealed


def run(stage, dest=None):
    assert stage in ("release", "verify", "hash")
    if stage == "hash":
        prior = read(SEAL)
        assert prior["training"] == 0 and prior["sha256"] == file_hashes()
        print("EB-Calib seal verified", flush=True)
        return
    if stage == "verify":
        prior = read(SEAL)
        run_id, source = prior["run"], prior["source"]
    else:
        run_id, source = os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_SHA"]
    errors = baseline(dest)
    x, g, counts, artifacts = collect(dest, run_id, source)
    inv_src = dest / "invariants.json"
    assert inv_src.is_file(), f"Missing proof invariant artifact: {inv_src}"
    inv_dst = ROOT / "invariants.json"
    if stage == "release":
        ROOT.mkdir(parents=True, exist_ok=True)
        inv_dst.write_bytes(inv_src.read_bytes())
    else:
        assert inv_dst.is_file(), f"Missing sealed invariants: {inv_dst}"
        assert inv_dst.read_bytes() == inv_src.read_bytes()
    inv = read(inv_dst)
    assert inv["training"] == 0 and inv["third_specimen_sealed"]
    guard, diag_guard_max_diff = guard_table(x)
    table, diag_5db_max_diff = main_table(x)
    gamma = gamma_table(g)
    report = render(table, guard, gamma, errors, counts, diag_guard_max_diff, diag_5db_max_diff)
    if stage == "release":
        ROOT.mkdir(parents=True, exist_ok=True)
        guard.to_csv(ROOT / "eb_guard.csv", index=False, lineterminator="\n")
        table.to_csv(ROOT / "eb_5db.csv", index=False, lineterminator="\n")
        save(ROOT / "gamma_stats.json", dict(training=0, endpoint="outZ", rows=len(g), groups=gamma))
        (HERE / "EB_CALIB_REPORT.md").write_text(report, encoding="utf8")
    assert (HERE / "EB_CALIB_REPORT.md").read_text(encoding="utf8") == report
    seal = dict(training=0, endpoint="outZ", strict_single_channel=True,
        third_specimen_sealed=True, third_specimen_accessed=False,
        paired_reference="diag25k/B2-TimeOnly+Protect",
        bootstrap=[298021, 4000], run=run_id, source=source,
        rows={"guard": len(guard), "eb_5db": len(table), "gamma": len(g)},
        baseline_errors_pp=errors,
        diag_guard_max_diff=diag_guard_max_diff, diag_5db_max_diff=diag_5db_max_diff,
        passed={str(k): int(v) for k, v in guard.groupby("method")["pass"].sum().items()},
        counts=counts, artifacts=artifacts, sha256=file_hashes())
    if stage == "release": save(SEAL, seal)
    assert read(SEAL) == seal
    print(stage, run_id, seal["passed"], seal["rows"], "SHA-256 values verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("release", "verify", "hash"))
    p.add_argument("dest", type=Path, nargs="?")
    a = p.parse_args()
    run(a.stage, a.dest)

