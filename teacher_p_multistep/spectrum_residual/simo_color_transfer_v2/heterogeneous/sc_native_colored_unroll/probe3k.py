"""Independent audit, report and release for the T-only, 3000-step experiment."""
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
H = HERE.parent
OUT = HERE/"results"
D = OUT/"probe3k"
sys.path.insert(0, str(H/"sc_sigma_decouple_probe"))
from runtime import REPO, BASELINE, PRIMARY, read, save, sha

ARMS = ("B2-Base", "B2-Full")
ENDS = ("outZ", "outX")
MODELS = [a+"_"+e for a in ARMS for e in ENDS]
REFS = ["Wsingle", "SC-MC", "SC-A"]
METRICS = ["f1", "matched", "unmatched", "loh_err"]
GROUP = ["method", "spectrum", "gate"]
KEYS = ["uid", "spectrum", "batch", "holdout"]
HIST = [H/f"sc_joint_ema/artifacts/T{i//3}/{i}/scores.csv.gz" for i in range(6)]
LOG = D/"B2-Base-B2-Full-losses.csv"
SUMMARY = OUT/"probe3k_summary.csv"
REPORT = HERE/"PROBE3K_REPORT.md"
SEAL = HERE/"PROBE3K_SEAL.json"


def csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def validate_symmetry(checks):
    assert set(checks) == set(ENDS)
    for key, v in checks.items():
        assert key == v["endpoint"]
        for k in ("neighbor_change", "off_row_gradient", "zero_noise_max", "mixed_zero_max"):
            assert v[k] == 0
        assert set(v["relative_scale"]) == {"0.001","-3.7","1000.0"}
        errors = [v["relative_odd"], v["single_vs_batch"], v["mixed_active_error"],
                  *v["relative_scale"].values()]
        assert all(0 <= x < 1e-4 for x in errors)


def training():
    info = read(D/"preflight.json")
    validate_symmetry(info["initial"])
    assert (info["seed"], info["steps"], info["batch"]) == (0, 3000, 32)
    assert info["generator"]["scalar_max_error"] == 0
    for filename in ("model.py","losses.py","train.py","synth_data.py","audit.py"):
        assert info["code"][filename] == sha(HERE/filename)
    assert info["generator"]["single_sha256"] == sha(H/"sc_joint_ema/single.py")
    assert info["generator"]["core_sha256"] == sha(H/"mc_quiet/qe_core.py")
    log = csv(LOG)
    assert len(log) == 6000 and set(log.arm) == set(ARMS)
    assert np.isfinite(log.drop(columns="arm")).all().all() and log.grad_norm.gt(0).all()
    weights, streams = {}, set()
    for name in ARMS:
        track = read(D/(name+".json"))
        assert (track["arm"], track["steps"], track["batch"], track["seed"]) == (name, 3000, 32, 0)
        assert (track["warmup"],track["grad_clip"],track["ema_decay"]) == (500, 1., .999)
        assert track["w_stft"] == .5 and track["w_ripple"] == (0. if name == ARMS[0] else .05)
        assert track["file"] == f"{name}-ema-s0-step3000.pt"
        assert track["log"] == LOG.name and track["log_sha256"] == sha(LOG)
        assert track["sha256"] == sha(D/track["file"])
        validate_symmetry(track["final"])
        streams.add(track["stream_sample_sha256"])
        weights[name] = track["sha256"]
        t = log[log.arm == name]
        np.testing.assert_array_equal(t.step, np.arange(1, 3001))
        lr = np.where(t.step <= 500, 3e-4*t.step/500,
                      1e-5+1.45e-4*(1+np.cos(np.pi*(t.step-500)/2500)))
        np.testing.assert_allclose(t.lr, lr, rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(t.loss, t.L_wave+.5*t.L_stft+track["w_ripple"]*t.L_ripple,
                                   rtol=1e-5)
    assert len(streams) == 1 and len(set(weights.values())) == 2
    return info, weights


def archived():
    # J is not P minus unmatched. Recover J from the original per-fold summaries.
    raw = pd.concat([csv(p) for p in HIST], ignore_index=True)
    aliases = {"Ws":"Wsingle", "C":"SC-MC", "SA0":"SC-A", "SA1":"SC-A"}
    raw = raw[(raw.panel=="T") & (raw.db==5) & (raw.cal=="L4") & (raw.kind=="Added")
              & raw.spectrum.isin(PRIMARY) & raw.method.isin(aliases)].copy()
    assert len(raw) == 864 and not raw.duplicated(KEYS+["gate","method"]).any()
    raw["method"] = raw.method.map(aliases)
    raw["f1"] *= 100
    raw = raw.rename(columns={"forecast":"loh_err","J":"matched"})
    ref = raw.groupby(GROUP)[METRICS].mean()
    ledger = csv(BASELINE)
    ledger = ledger[(ledger.panel=="T") & ledger.spectrum.isin(PRIMARY)
                    & ledger.method.isin(REFS)].set_index(GROUP).sort_index()
    assert ref.index.equals(ledger.index) and len(ref) == 18
    assert raw.groupby(GROUP).size().eq(ledger.n).all()
    for col in ["f1", "unmatched", "loh_err"]:
        values = ledger["forecast" if col=="loh_err" else col]
        np.testing.assert_allclose(ref[col], values, rtol=0, atol=1e-8)
        ref[col] = values
    ref["n"] = ledger.n
    return ref


def reduce_scores(folds, refs):
    assert folds.panel.eq("T").all() and np.isfinite(folds[METRICS]).all().all()
    assert folds.f1.between(0,100).all() and folds[METRICS[1:]].ge(0).all().all()
    expected = pd.MultiIndex.from_product([range(6), PRIMARY, ["O","V"], range(3),
                                           MODELS+REFS[:2], [3,4]])
    index = pd.MultiIndex.from_frame(folds[KEYS+["method","gate"]])
    assert len(index) == len(expected) and index.is_unique and index.isin(expected).all()
    fields = ["raw","force","Y","S","H1","output"]
    for col in fields:
        assert folds[col].str.fullmatch("[0-9a-f]{64}").all()
    assert folds.groupby(KEYS+["method"])[["H1","output"]].nunique().eq(1).all().all()
    assert folds.groupby(KEYS[:-1])[["case","raw","force","Y","S"]].nunique().eq(1).all().all()
    # Verify input fingerprints against the sealed M0 replay, independently of the new run.
    base = csv(OUT/"baseline_folds.csv")
    keys = KEYS+["method","gate"]
    live = folds[folds.method.isin(REFS[:2])]
    columns = ["case","raw","force","Y","S"]
    pd.testing.assert_frame_equal(live.set_index(keys)[columns].sort_index(),
                                  base.set_index(keys)[columns].sort_index())
    scores = folds.groupby(GROUP)[METRICS].mean()
    scores["n"] = folds.groupby(GROUP).size()
    errors = {}
    for ref in REFS[:2]:
        delta = scores.loc[ref].f1-refs.loc[ref].f1
        errors[ref] = float(delta.xs(3, level="gate").abs().max())
        assert errors[ref] < .05, errors
    out = []
    for g in (3, 4):
        for w in PRIMARY:
            for arm in ARMS:
                for end in ENDS:
                    value = scores.loc[(arm+"_"+end, w, g)]
                    row = dict(panel="T", gate=g, spectrum=w, arm=arm, endpoint=end,
                               db=5, cal="L4", n=int(value.n), **{k:value[k] for k in METRICS})
                    for ref in REFS:
                        v = refs.loc[(ref,w,g)]
                        for metric in METRICS:
                            suffix = "_pp" if metric=="f1" else ""
                            row[f"{metric}_vs_{ref}{suffix}"] = value[metric]-v[metric]
                    out.append(row)
    return pd.DataFrame(out), errors


def report(summary, refs, errors, replay, info, weights):
    lines = ["# B2 双臂 3,000 步探针 · 桁架 T", "",
             "**状态为等待审核。** 仅评测 T0、T1，未启动 25,000 步或 Q、F 评测。", "",
             "## 主结果", "",
             "按 gate 3 判断，outZ 为预登记主端点，outX 为诊断。Mx/X 对两谱等权平均。"
             "Δ 为实测减同 gate 同谱归档值，F1 差以百分点表示。未匹配极点和 LOH 误差越低越好。", "",
             "|模型|端点|Mx/X F1 %|Δ Wsingle|Δ SC-MC|Δ SC-A|W F1 %|W Δ Wsingle|三谱 unmatched|Δ unmatched vs Wsingle|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    core = summary[summary.gate==3]
    for arm in ARMS:
        for end in ENDS:
            arm_scores = core[(core.arm==arm)&(core.endpoint==end)].set_index("spectrum")
            color = arm_scores.loc[["Mx","X"]].mean(numeric_only=True)
            white = arm_scores.loc["W"]
            lines.append(f"|{arm}|{end}|{color.f1:.4f}|{color['f1_vs_Wsingle_pp']:+.4f}|"
                         f"{color['f1_vs_SC-MC_pp']:+.4f}|{color['f1_vs_SC-A_pp']:+.4f}|{white.f1:.4f}|"
                         f"{white.f1_vs_Wsingle_pp:+.4f}|{arm_scores.unmatched.mean():.4f}|"
                         f"{arm_scores.unmatched_vs_Wsingle.mean():+.4f}|")
    lines += ["", "## 复现与指标口径", "",
              f"5 dB、L4、O/V 两批。每谱每档 36 折。同期 gate 3 的最大 F1 绝对偏差为 "
              f"Wsingle {errors['Wsingle']:.3e} pp、SC-MC {errors['SC-MC']:.3e} pp。熔断阈值为 0.05 pp。",
              "", "matched 是通过频率与振型判据的 J 均值。unmatched 统计未配对极点。"
              "LOH 采用既有 forecast 相对范数误差。SC-A 按原归档合并 SA0、SA1 共 72 条，"
              "其余基准各 36 条。F1、unmatched 和 LOH 来自主线全精度表，J 从原始评分恢复。"]
    for gate, label in [(3,"主指标"),(4,"诊断")]:
        lines += ["",f"## gate {gate} · {label}", "",
                  "|谱|模型或基准|端点|F1 %|Δ Wsingle|Δ SC-MC|Δ SC-A|matched|unmatched|LOH|",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for w in PRIMARY:
            for ref in REFS:
                r = refs.loc[(ref,w,gate)]
                lines.append(f"|{w}|{ref}|归档|{r.f1:.4f}|—|—|—|{r.matched:.4f}|"
                             f"{r.unmatched:.4f}|{r.loh_err:.6f}|")
            for r in summary[(summary.gate==gate)&(summary.spectrum==w)].to_dict("records"):
                lines.append(f"|{w}|{r['arm']}|{r['endpoint']}|{r['f1']:.4f}|{r['f1_vs_Wsingle_pp']:+.4f}|"
                             f"{r['f1_vs_SC-MC_pp']:+.4f}|{r['f1_vs_SC-A_pp']:+.4f}|{r['matched']:.4f}|"
                             f"{r['unmatched']:.4f}|{r['loh_err']:.6f}|")
    lines += ["","## 训练与复核","",
              f"本机 {info['environment']['device']}，FP32，种子 0。两臂共享初始参数和每步 32 条合成样本。"
              "AdamW 预热 500 步至 0.0003，余弦退火至 0.00001。梯度裁剪 1.0，EMA 衰减 0.999。"
              "Base 和 Full 的幅值波纹权重分别为 0 和 0.05，复谱权重均为 0.5。",
              "", "仅使用第 3,000 步 EMA，不按实物选点。CPU 复用冻结评分链，对两臂两个端点分别推理。",
              "", "|模型|权重|SHA-256|","|---|---|---|"]
    for arm in ARMS:
        f = read(D/(arm+".json"))["file"]
        lines.append(f"|{arm}|[{f}](results/probe3k/{f})|`{weights[arm]}`|")
    lines += ["", f"[Actions 回放](https://github.com/soft-ice-cream/DENOISE/actions/runs/{replay['run']}) · "
              "[开跑前自检](results/probe3k/preflight.json) · [训练日志](results/probe3k/B2-Base-B2-Full-losses.csv) · "
              "[逐折实测](results/probe3k/folds.csv) · [对比表](results/probe3k_summary.csv) · "
              "[封存清单](PROBE3K_SEAL.json)"]
    return "\n".join(lines)+"\n"


def main(stage):
    if not __debug__ or stage not in {"training","check","release","verify"}:
        raise ValueError(stage)
    info, weights = training()
    print("Verified training", weights, flush=True)
    if stage == "training":
        return
    replay = read(D/"replay.json")
    assert replay["weights"] == weights and replay["baseline_sha256"] == sha(BASELINE)
    assert replay["counts"] == dict(forward=2592, b2_waveforms=5184, h1=648, plscf=648, lsfd=1296)
    if stage != "verify":
        assert replay["commit"] == os.environ["GITHUB_SHA"] and replay["run"] == os.environ["GITHUB_RUN_ID"]
    refs = archived()
    table, errors = reduce_scores(csv(D/"folds.csv"), refs)
    for ref, key in zip(REFS[:2], ["wsingle","scmc"], strict=True):
        assert abs(errors[ref]-replay[key+"_repro_max_abs_diff"]) < 1e-10
    text = report(table, refs, errors, replay, info, weights)
    print(table.iloc[:, :15].to_string(index=False), errors, flush=True)
    if stage == "check":
        return
    if stage == "release":
        table.to_csv(SUMMARY, index=False, lineterminator="\n")
        REPORT.write_text(text, encoding="utf-8", newline="\n")
    pd.testing.assert_frame_equal(csv(SUMMARY), table, check_exact=True)
    assert REPORT.read_text(encoding="utf-8") == text
    paths = [REPORT, SUMMARY, LOG, D/"preflight.json", D/"replay.json", D/"folds.csv",
             *[D/(a+".json") for a in ARMS], *[D/read(D/(a+".json"))["file"] for a in ARMS],
             *[HERE/f for f in ("model.py","losses.py","synth_data.py","audit.py","eval_ema.py",
                                 "train.py","probe3k.py","PROBE3K_PLAN.md")],
             *[H/"sc_sigma_decouple_probe"/n for n in ("runtime.py","run_probe.py","audit.py")],
             H/"sc_joint_ema/bench.py", H/"sc_joint_ema/single.py", H/"mc_quiet/qe_core.py",
             OUT/"baseline_folds.csv", BASELINE, *HIST, REPO/".github/workflows/b2-probe3k.yml"]
    seal = dict(scope="T only", status="awaiting_user_review", seed=0, updates_per_arm=3000,
                run=replay["run"], source=replay["commit"], counts=replay["counts"], errors_pp=errors,
                sha256={p.relative_to(REPO).as_posix():sha(p) for p in paths})
    if stage == "release":
        save(SEAL, seal)
    assert read(SEAL) == seal
    print(stage, "verified", len(paths), "hashes")


if __name__ == "__main__":
    main(sys.argv[1])
