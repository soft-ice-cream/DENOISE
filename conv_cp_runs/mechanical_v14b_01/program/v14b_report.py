"""Audit completed v14b artifacts and render the experimental result."""

from v14b_common import (
    COMPARISON, PROGRAM, PROTOCOL, RUN, SEEDS, V14, check, read_json,
    sha_file, source_hashes, verify_sources, write_csv, write_json,
)
from v14b_train import label, old_path
from v2_score import load_csv
import torch


def audit_training():
    stages, snapshot, update_total, duration = {}, [], 0, 0.
    for folder in sorted((RUN/"training").glob("*/*")):
        paths = sorted(path for path in folder.glob("step_*.pt") if path.with_suffix(".json").exists())
        if not paths:
            continue
        last = None
        for path in paths:
            receipts = read_json(path.with_suffix(".json"))
            verify_sources(receipts["files"])
            state = torch.load(path, weights_only=True, map_location="cpu")
            cfg, step = state["config"], state["step"]
            phase, seed = cfg["phase"], cfg["seed"]
            check(path.parent.name == f"seed_{seed}" and step == receipts["step"]
                  and path.parent.parent.name == phase and path.name == f"step_{step:05d}.pt",
                  f"Checkpoint identity changed: {path}")
            check(set(state["models"]) == set(state["optimizers"]) == set(receipts["arms"]),
                  f"Model-optimizer pairing changed: {path}")
            for arm, weights in state["models"].items():
                check(all(torch.isfinite(tensor).all() for tensor in weights.values())
                      and {int(x["step"]) for x in state["optimizers"][arm]["state"].values()} == {step},
                      f"Invalid parameter or Adam step in {path}/{arm}")
            audit = state["audit"]
            check(all(len(rows) == step for rows in audit.values()), "Stored batch audit is incomplete")
            if last is not None:
                check(all(torch.equal(old, audit[k][:len(old)]) for k, old in last["audit"].items()),
                      f"Milestone input or target changed on resume: {path}")
            if "eligible" in audit:
                mask = audit["eligible"]
                expected = 32*step if phase == "indomain" else int(.225*32*step)
                check(int(mask.sum()) == expected, f"Teacher eligibility quota changed: {path}")
                if "P" in state["models"]:
                    same = (audit["target_p_sha"] == audit["target_clean_sha"]).all(1)
                    check(torch.equal(same, ~mask.any(1)), "A teacher target was changed on an ineligible step")
                if cfg["historical"]:
                    old = torch.load(old_path(seed, step), weights_only=True, map_location="cpu")["audit"]
                    check(torch.equal(old["digest"], audit["input_sha"])
                          and torch.equal(old["teacher_mask"], mask), "Final audit differs from frozen v14 batches")
            geo = RUN/"geometry"/path.relative_to(RUN/"training").with_suffix(".json")
            verified = read_json(geo)
            check(verified["checkpoint_sha256"] == sha_file(path)
                  and verified["details_sha256"] == sha_file(geo.with_suffix(".csv")), "Geometry evidence mismatch")
            snapshot.append(dict(path=path.relative_to(RUN).as_posix(), seed=seed, phase=phase, steps=step,
                                 arms=list(state["models"]), bytes=path.stat().st_size, sha256=sha_file(path),
                                 geometry=verified["arms"]))
            last = state
        steps = last["step"]
        elapsed = last["history"][-1]["seconds"]
        key = f"{last['config']['phase']}/{last['config']['seed']}"
        stages[key] = dict(steps=steps, seconds=elapsed, updates=steps*len(last["models"]),
                           arms=list(last["models"]),
                           teacher_seconds=sum(r.get("teacher_seconds", 0.) for r in last["history"]))
        update_total += stages[key]["updates"]
        duration += elapsed
    check(snapshot, "No trained endpoints were verified")
    for seed in SEEDS:
        for step in (4000, 8000):
            a = RUN / "training" / "mixed" / f"seed_{seed}" / f"step_{step:05d}.pt"
            b = RUN / "training" / "retry" / f"seed_{seed}" / f"step_{step:05d}.pt"
            if b.exists():
                states = [torch.load(path, weights_only=True, map_location="cpu")["audit"] for path in (a, b)]
                check(all(torch.equal(states[0][key], states[1][key]) for key in ("input_sha", "target_p_sha")),
                      "The change in schedule also changed the teacher or the input")
    return stages, snapshot, update_total, duration


def interval(row):
    return f"{100*row['mean']:+.2f} [{100*row['decision_lo']:+.2f}, {100*row['decision_hi']:+.2f}]"


def supervision_contrasts(endpoint):
    return [row for row in endpoint["pairs"] if row["metric"] == "complete"
            and "_P_" in row["method"] and ("_clean_" in row["reference"]
                                           or row["reference"].startswith("warmup_retry_warm_"))]


def interpretation(title, endpoint):
    pairs = sorted(supervision_contrasts(endpoint), key=lambda x: x["seed"])
    check([row["seed"] for row in pairs] == list(SEEDS), "Missing paired supervision contrast")
    if all(row["decision_lo"] > 0 for row in pairs):
        conclusion = "两个种子的区间下界均高于零，继续使用 P 在这套数据和训练设置下有收益。"
    elif all(row["decision_hi"] < 0 for row in pairs):
        conclusion = "两个种子的区间上界均低于零，这套设置下切换到 P 降低了恢复率。"
    elif all(row["decision_lo"] <= 0 <= row["decision_hi"] for row in pairs):
        conclusion = "两个种子的区间均跨零。"
    else:
        conclusion = "两种子的区间没有给出同方向的明确结果。"
    return f"{title}下，P 减 clean 的差分别为 {interval(pairs[0])} 和 {interval(pairs[1])} 个百分点。{conclusion}"


def compare_data_setting(reused):
    from v6_analysis import Bootstrap, paired
    from v7_evaluate import Ledger

    pairs, files = [], {}
    for seed in SEEDS:
        for arm in ("clean", "P"):
            i = label("indomain", arm, seed, 4000)
            files[i] = [RUN/"score"/"dev"/i]
            if arm == "clean" and reused:
                m = f"warmup_retry_warm_{seed}_04000"
                files[m] = [V14/"score"/"dev"/m]
            else:
                m = label("mixed", arm, seed, 4000)
                files[m] = [RUN/"score"/"dev"/m]
            pairs.append((seed, arm, i, m))
    ledger = Ledger("dev", files)
    boot = Bootstrap(ledger)
    rows = [dict(seed=seed, arm=arm, indomain=i, mixed=m, metric=metric,
                 **paired(ledger, boot, i, m, metric))
            for seed, arm, i, m in pairs
            for metric in ("complete", "zero_poles", "off_frf_relative_2hz")]
    write_csv(COMPARISON/"indomain_vs_mixed_04000.csv", rows)
    return rows


def print_results(development, data_contrasts, snapshot, updates, seconds, residual=None, confirmation=None):
    methods = [("纯原域", "indomain", development["indomain"], (4000,))]
    methods.append(("混合", "mixed", development["primary"], (4000, 8000)))
    if development.get("retry"):
        methods.append(("低学习率补救", "retry", development["retry"], (4000, 8000)))
    if confirmation:
        first = ("已经完成新父结构盲测。原域双种子通过。" if confirmation["preserve_original"] else
                 "已经完成新父结构盲测，原域未达到正式保留条件。")
    elif residual:
        first = ("冻结 Hot 的门控残差通过开发入围。" if residual["qualifies"] else
                 "门控残差逐点复现原域 Hot，开发板跨格指标未达到入围条件。"
                 "本轮在开发阶段结束，独立确认未触发。")
    elif development["action"] == "retain_frozen_hot":
        first = "冻结 Hot 保留为本轮模型。通过开发保护的训练配方未取得双种子平均跨格净收益。"
    elif development["action"] == "inspect_boundaries":
        first = "已有配方达到原域入围线，跨网格的前后窗或零极点保护未通过。"
    else:
        first = "v14b 已完成四臂开发实验。"
    lines = ["# Conv-CP-1D v14b 实验结果", "", first, "",
             "## 零训练基线", "",
             "原域回放含两种子共 6,144 条波形、4,096 条模态判定。"
             "历史板完整恢复分别为 136、124/384。",
             "共同频带开发板使用同一批 192 个新的近频父结构，每父两份噪声。"
             "以下为 10–100 Hz 下的 10 dB 完整恢复数，原域交点也使用该共同频带。", "",
             "| 网格 Hz/点 | 支持域 | raw | clean | Hot 17 | Hot 29 |",
             "|---|---:|---:|---:|---:|---:|"]
    zero_path = COMPARISON / "zero_shot"
    summary = load_csv(zero_path / "zero_shot_native_dev_summary.csv")
    for fs, n in dict.fromkeys((r["fs"], r["n"]) for r in summary):
        counts = {r["method"]: r["complete"] for r in summary if (r["fs"], r["n"]) == (fs, n)}
        records = next(r for r in summary if (r["fs"], r["n"]) == (fs, n))
        columns = " | ".join(counts[t] for t in ("raw", "clean", "Hot_17_s24000", "Hot_29_s24000"))
        lines.append(f"| {fs}/{n} | {records['supported']}/{records['records']} | {columns} |")
    lines.extend(["", "[共同带汇总](comparison/zero_shot/zero_shot_native_dev_summary.csv) · "
                  "[原域回放](comparison/zero_shot/anchor_replay.json)", "",
                  "## 原域近频恢复", "",
                  "原域 10 dB，192 个父结构，共 384 条观测。"
                  "差值和区间按父结构配对重抽 10,000 次，单位为百分点。", "",
                  "| 阶段 | 步数 | 种子 | clean | P | P 减 clean，95% 区间 | P 减 Hot，95% 区间 | 零极点 clean / P | 峰外误差 clean / P | 工程通过 clean / P |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for title, phase, endpoints, steps in methods:
        for step in steps:
            endpoint = endpoints[str(step)]
            for seed in SEEDS:
                p_name = label(phase, "P", seed, step)
                clean_name = (f"warmup_retry_warm_{seed}_{step:05d}" if phase == "mixed" and development["reused_clean"]
                              else label(phase, "clean", seed, step))
                p, c = (endpoint["points"][key] for key in (p_name, clean_name))
                contrast, = [row for row in endpoint["pairs"] if row["method"] == p_name
                             and row["reference"] == clean_name and row["metric"] == "complete"]
                lines.append(f"| {title} | {step:,} | {seed} | {c['near_complete']} | {p['near_complete']} | "
                             f"{interval(contrast)} | {interval(p['versus_hot'])} | "
                             f"{c['zero_stable_poles']} / {p['zero_stable_poles']} | "
                             f"{c['off_frf']:.4f} / {p['off_frf']:.4f} | "
                             f"{sum(c['gates'].values())}/5 · {sum(p['gates'].values())}/5 |")
    clean_original = [row for method, row in development["indomain"]["4000"]["points"].items()
                      if "_clean_" in method]
    lines.extend(["", interpretation("纯原域 4,000 步", development["indomain"]["4000"]),
                  interpretation("混合 8,000 步", development["primary"]["8000"])])
    if all(row["versus_hot"]["decision_hi"] < 0 for row in clean_original):
        lines.append("纯原域 clean 的恢复率在两个种子均低于冻结 Hot，"
                     "说明本轮纯原域采样与 clean 续训的组合也会产生退化。")
    elif all(row["versus_hot"]["mean"] >= -.03 for row in clean_original):
        clean_diff = [r for r in data_contrasts if r["arm"] == "clean" and r["metric"] == "complete"]
        lines.append(f"在相同起点、学习率、clean 目标和 4,000 步预算下，纯原域减混合的完整率差为 "
                     f"{interval(clean_diff[0])}、{interval(clean_diff[1])} 个百分点。"
                     "两组训练的网格及样本组合一起改变。 [同预算配对差](comparison/indomain_vs_mixed_04000.csv)")
    if development.get("retry"):
        lines.append(interpretation("低学习率补救 8,000 步", development["retry"]["8000"]))
    lines.extend(["", "[逐父差值与开发决策](development_decision.json)", "",
                  "## 决策", "",
                  "开发入围需要两个种子分别至少恢复 129、117/384，优于同种子 U，"
                  "且五项工程点估计过线。跨格入围还需要边界保护和相对原生冻结 Hot 的双种子平均正收益。"])
    for recipe in development["selections"]:
        for arm, entry in recipe["arms"].items():
            lines.append(f"- {recipe['phase']} / {arm} 的原域预热门槛{'通过' if entry['warm'] else '未过'}，"
                         f"原域开发筛选{'通过' if entry['anchor'] else '未过'}。")
    if residual:
        averages = {str(key): val for key, val in residual["net_gain"].items()}
        lines.extend(["", "残差对谱头的三个卷积使用秩 4 适配，只在非原域网格启用。"
                      "每种子训练 4,800 步，对齐混合流的非原域批次数。"
                      "两个种子的 6,144 条原域输出与 Hot 逐点一致。"
                      f"五个已见非原域网格的平均完整恢复差为种子 17 {100*averages['17']:+.2f}、"
                      f"种子 29 {100*averages['29']:+.2f} 个百分点。"
                      f"开发边界保护{'通过' if residual['protections'] else '未过'}。"
                      " [残差开发结果](comparison/residual/decision.json)"])
        if (RUN/"residual_scoring_correction.json").exists():
            lines.append("残差汇总曾在 clean、raw 条目上读取仅模型回放提供的波形字段。"
                         "修正字段检查后，从原断点重评，并核对了四个残差断点的哈希。"
                         " [评分修正回执](residual_scoring_correction.json)")
    if confirmation:
        lines.extend(["", "[独立原域、跨网格和形态外推决策](comparison/confirmation/decision.json)"])
    lines.extend(["", "## 核验", "",
                  f"新增 {updates:,} 次更新，训练累计 {seconds/3600:.2f} 小时。"
                  f"各端点共保存 {len(snapshot)} 个断点，包含权重、Adam 和逐批审计。"
                  f"FP64 势梯度最大差 {max(g['max_gradient_error'] for s in snapshot for g in s['geometry'].values()):.2e}。",
                  "整个阶段共用冻结的数据和评分器。纯原域和混合实验的教师标签覆盖率分别为 100% 和 22.5%。"
                  "两种对照从同一 Hot 出发，估计继续使用教师的效果。",
                  "", "[训练断点清单](MANIFEST.json) · [审计回执](verification.json)", ""])
    path = RUN/"RESULTS.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def verify_and_report():
    decision = read_json(RUN / "development_decision.json")
    residual, confirmation = None, None
    if decision["action"] == "residual_required":
        residual = read_json(COMPARISON / "residual" / "decision.json")
    if decision["action"] == "confirmation_required" or (residual and residual["qualifies"]):
        confirmation = read_json(COMPARISON / "confirmation" / "decision.json")
    stages, snapshot, updates, seconds = audit_training()
    data_contrasts = compare_data_setting(decision["reused_clean"])
    report = print_results(decision, data_contrasts, snapshot, updates, seconds, residual, confirmation)
    score_audits = list((RUN/"score").glob("*/*/audit.json"))
    scores = [read_json(path) for path in score_audits]
    failed = sum(len(row["failed"]) for row in scores)
    check(failed == 0, "Run has unresolved modal scores")
    for row in scores:
        verify_sources(row["files"])
    if confirmation:
        action = "confirmed_native_gain" if (confirmation["preserve_original"]
                                             and confirmation["native"]["confirmed_average"]) else "confirmation_complete"
    elif residual:
        action = "residual_development_stopped"
    else:
        action = decision["action"]
    receipt = dict(verified=True, action=action, development_action=decision["action"],
                   new_updates=updates, total_training_seconds=seconds,
                   stages=stages, checkpoint_count=len(snapshot), scored=sum(row["modal_completed"] for row in scores),
                   unresolved=failed, files=source_hashes([report, PROTOCOL, RUN/"development_decision.json",
                                                           *score_audits]))
    write_json(RUN/"verification.json", receipt)
    files = [*sorted(PROGRAM.glob("*.py")), report, RUN/"README.md", RUN/".gitattributes", RUN/"verification.json",
             RUN/"development_decision.json", RUN/"initial_decision.json", RUN/"teacher_replay.json", PROTOCOL,
             RUN/("historical_reuse.json" if decision["reused_clean"] else "historical_reuse_error.json")]
    files.extend(path for path in sorted(COMPARISON.rglob("*"))
                 if path.is_file() and "native_by_id" not in path.parts and path.stat().st_size < 30_000_000)
    files.extend(sorted((RUN/"geometry").rglob("*.csv")))
    files.extend(sorted((RUN/"geometry").rglob("*.json")))
    files.extend((RUN/row["path"]).with_suffix(".json") for row in snapshot)
    if residual:
        files.append(RUN/"residual_protocol.json")
        scoring_correction = RUN/"residual_scoring_correction.json"
        if scoring_correction.exists():
            files.append(scoring_correction)
    portable = RUN/"portable_inference_replay.json"
    if portable.exists():
        check(all(row["relative_l2"] <= 2e-6 and row["identity_fallback"]
                  for row in read_json(portable)["checks"]), "Portable inference did not reproduce the trained endpoint")
        files.append(portable)
    manifest = dict(checkpoints=snapshot, files=[
        dict(path=path.relative_to(RUN).as_posix(), bytes=path.stat().st_size, sha256=sha_file(path))
        for path in dict.fromkeys(files)],
        inherited_clean="conv_cp_runs/mechanical_v14_01/training/warmup_retry" if decision["reused_clean"] else None)
    write_json(RUN/"MANIFEST.json", manifest)
    return receipt


if __name__ == "__main__":
    verify_and_report()
