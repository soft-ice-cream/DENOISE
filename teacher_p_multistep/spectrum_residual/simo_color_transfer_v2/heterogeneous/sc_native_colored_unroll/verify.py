"""M0 evidence only. No training dispatch or downstream model selection."""
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
H = HERE.parent
REPO = HERE.parents[4]
OUT = HERE/"results"
BASELINE = H/"sc_5db_mainline/results/method_ledger.csv"
SIGMA = H/"sc_sigma_decouple_probe"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def save(p, data):
    p.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n",
                 encoding="utf-8", newline="\n")


def smoke(recheck=False):
    train = read(OUT/"train_summary.json")
    leak = read(OUT/"zero_leak.json")
    assert train["scope"] == "M0" and train["batch"] == 16 and train["seed"] == 0
    assert leak["source_sha256"] == sha(HERE/"synth_data.py")
    assert leak["single_sha256"] == sha(H/"sc_joint_ema/single.py")
    assert leak["core_sha256"] == sha(H/"mc_quiet/qe_core.py") and leak["scalar_max_error"] == 0
    if recheck:
        import torch
        from model import NativeColoredUnrollNet
        from audit import audit_generator
        sys.path.insert(0, str(SIGMA))
        import runtime
        runtime.backend()
        import single, qe_core, synth_data
        again = audit_generator(synth_data, single, qe_core)
        assert all(again[k] == v for k,v in leak.items() if k != "calls")
        net = NativeColoredUnrollNet()
    assert set(train["arms"]) == {"B2-Base", "B2-Full"}
    tests = [train["initial"]]
    arms = {}
    for name, arm in train["arms"].items():
        assert 150000 <= arm["parameters"] <= 400000 and 0 < arm["update_norm"] < math.inf
        assert arm["w_stft"] == .5 and arm["w_ripple"] == (.05 if name == "B2-Full" else 0)
        assert arm["file"] == name+"-smoke-ema-s0-step10.pt"
        path = OUT/arm["file"]
        assert sha(path) == arm["sha256"]
        if recheck:
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
            assert sum(p.numel() for p in net.parameters()) == arm["parameters"]
            assert all(torch.isfinite(p).all() for p in net.parameters())
        tests.extend([arm["updated"], arm["ema"]])
        steps = arm["steps"]
        assert [row["step"] for row in steps] == list(range(1, 11))
        for row in steps:
            assert all(math.isfinite(value) for value in row.values())
            assert min(row["ms"], row["peak_MiB"], row["grad_norm"]) > 0
            assert math.isclose(row["loss"], row["L_wave"]+.5*row["L_stft"]+
                                arm["w_ripple"]*row["L_ripple"], rel_tol=1e-5)
        arms[name] = dict(parameters=arm["parameters"], updates=len(steps),
                          median_ms=median(row["ms"] for row in steps[1:]),
                          peak_MiB=max(row["peak_MiB"] for row in steps),
                          final={k: steps[-1][k] for k in ("L_wave", "L_stft", "L_ripple")})
    for t in tests:
        assert t["neighbor_change"] == t["off_row_gradient"] == 0
        assert set(t["relative_scale"]) == {"0.001", "-3.7", "1000.0"}
        assert all(0 <= v < 1e-4 for v in [t["single_vs_batch"],t["relative_odd"],*t["relative_scale"].values()])
    return dict(scale_max=max(max(t["relative_scale"].values()) for t in tests),
                odd_max=max(t["relative_odd"] for t in tests),
                coupling_max=max(t["neighbor_change"] for t in tests),
                cross_gradient_max=max(t["off_row_gradient"] for t in tests), arms=arms,
                scalar_max_error=leak["scalar_max_error"], synthesis_ms=median(train["synthesis_ms"]),
                device=train["environment"]["device"], seed=train["seed"])


def alignment():
    record = read(OUT/"alignment.json")
    assert record["baseline_sha256"] == sha(BASELINE)
    assert record["counts"] == dict(h1=216, plscf=216, lsfd=432, forward=2592)
    folds = pd.read_csv(OUT/"baseline_folds.csv", float_precision="round_trip")
    ledger = pd.read_csv(OUT/"method_ledger.csv", float_precision="round_trip")
    ref = pd.read_csv(BASELINE, float_precision="round_trip")
    keys = ["panel", "method", "spectrum", "gate"]
    expected = pd.MultiIndex.from_product([["T"], ["Wsingle","SC-MC"], ["W","Mx","X"],
                                           [3,4], range(6), ["O","V"], range(3)])
    actual = pd.MultiIndex.from_frame(folds[keys+["uid","batch","holdout"]])
    assert actual.is_unique and len(actual) == len(expected) and actual.isin(expected).all()
    for col in ("raw","force","Y","S","output","H1"):
        assert folds[col].str.fullmatch("[a-f0-9]{64}").all()
    assert folds.groupby(["uid","batch","spectrum"])[["Y","S"]].nunique().eq(1).all().all()
    metrics = ["f1","matched","unmatched","loh_err"]
    assert np.isfinite(folds[metrics]).all().all() and folds.f1.between(0,100).all()
    assert len(ledger) == 12 and ledger.n.eq(36).all()
    pd.testing.assert_frame_equal(ledger.set_index(keys)[metrics].sort_index(),
                                  folds.groupby(keys)[metrics].mean(), atol=1e-10, rtol=0)
    joined = ledger.merge(ref[keys+["f1"]], on=keys, suffixes=("", "_ref"), validate="1:1")
    assert len(joined) == 12
    gaps = []
    for r in joined[joined.method == "Wsingle"].itertuples():
        gaps.append(dict(spectrum=r.spectrum, gate=r.gate, f1=r.f1, reference=r.f1_ref,
                         delta_pp=r.f1-r.f1_ref, unmatched=r.unmatched))
    err = max(abs(v["delta_pp"]) for v in gaps if v["gate"] == 3)
    assert err < .05 and abs(err-record["wsingle_repro_max_abs_diff"]) < 1e-12
    return dict(wsingle=gaps, max_abs_pp=err, run=record["run"], commit=record["commit"])


def markdown(doc):
    lines = ["# B2 · M0 验收报告", "", "四项自检已通过，等待人工验收。未开始 3,000 或 25,000 步训练。",
             "", "## 单通道与尺度", "",
             f"最大相对缩放误差 {doc['scale_max']:.3e}，奇对称误差 {doc['odd_max']:.3g}，"
             f"邻行扰动 {doc['coupling_max']:.3g}，跨行梯度 {doc['cross_gradient_max']:.3g}。",
             "", "## 梯度烟测", "", f"{doc['device']}，FP32，种子 0，共享 10 批，每批 16 条。"
             f"合成耗时中位数 {doc['synthesis_ms']:.2f} ms。下表列出末步损失和第 2–10 步耗时中位数。"
             "显存是两臂同时驻留时的进程峰值。", "",
             "|配置|参数|更新|L_wave|L_stft|L_ripple|ms/步|MiB|","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, a in doc["arms"].items():
        f = a["final"]
        lines.append(f"|{name}|{a['parameters']}|{a['updates']}|{f['L_wave']:.6f}|{f['L_stft']:.6f}|"
                     f"{f['L_ripple']:.6f}|{a['median_ms']:.2f}|{a['peak_MiB']:.2f}|")
    lines += ["", "## 桁架 Wsingle 对齐", "",
              f"每谱每档 36 折，gate 3 最大绝对偏差 {doc['max_abs_pp']:.4e} pp。gate 4 仅供诊断。"
              "未在实物上评估烟测权重。", "", "|谱|gate|实测 F1 %|归档 F1 %|差值 pp|unmatched|",
              "|---|---:|---:|---:|---:|---:|"]
    for r in doc["wsingle"]:
        lines.append(f"|{r['spectrum']}|{r['gate']}|{r['f1']:.9f}|{r['reference']:.9f}|"
                     f"{r['delta_pp']:.3e}|{r['unmatched']:.6f}|")
    lines += ["", "## 合成数据隔离", "",
              "合成器只导入 math、torch 和原版 single.scalar。已检查源码依赖、固定谱名称与文件读取入口。"
              f"四窗批量估计与逐路原版 estimate 最大差值 {doc['scalar_max_error']}。"
              "训练输入使用独立安静窗估计，真谱仅用于合成和损失掩码。",
              "", "详细记录见 [烟测日志](results/train_summary.json)、[泄露检查](results/zero_leak.json)"
              "和[逐折回放](results/baseline_folds.csv)。"]
    return "\n".join(lines)+"\n"


def main(stage):
    if not __debug__ or stage not in ("smoke","check","release","verify"):
        raise ValueError(stage)
    doc = smoke(stage == "smoke")
    if stage == "smoke":
        print(doc)
        return
    doc.update(alignment(), scope="M0", status="awaiting_user_review")
    report = markdown(doc)
    if stage == "release":
        save(OUT/"M0.json", doc)
        (HERE/"M0_REPORT.md").write_text(report, encoding="utf-8", newline="\n")
    if stage in ("verify","release"):
        assert read(OUT/"M0.json") == doc and (HERE/"M0_REPORT.md").read_text(encoding="utf-8") == report
        paths = [*HERE.glob("*.py"), HERE/"PLAN.md", HERE/"M0_REPORT.md", *OUT.iterdir(),
                 BASELINE, SIGMA/"runtime.py", SIGMA/"run_probe.py", SIGMA/"audit.py",
                 H/"mc_quiet/qe_core.py", H/"sc_joint_ema/single.py", H/"sc_joint_ema/bench.py",
                 REPO/".github/workflows/b2-m0.yml"]
        seal = dict(scope="M0", run=doc["run"], commit=doc["commit"],
                    sha256={p.relative_to(REPO).as_posix(): sha(p) for p in paths})
        if stage == "release":
            save(HERE/"SEAL.json", seal)
        assert read(HERE/"SEAL.json") == seal
    print(stage, doc, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
