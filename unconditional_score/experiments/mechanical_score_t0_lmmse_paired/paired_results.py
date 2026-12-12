"""Evaluate the paired risk differences and fixed mechanical readouts."""

from collections import Counter

import numpy as np

from experiment_data import (
    BOOTSTRAP_DRAWS, FS, N, NEAR_MIN_PARENTS, NEAR_MIN_PER_BRANCH, PARENTS_PER_BRANCH,
    PRIMARY, PT_TOLERANCE, SCALE, SEEDS, SIGMAS, require, save, table, write,
)
from mechanical_attribution import fit_local, truth
from mechanical_metrics_confirmatory import metrics as mechanical_metrics

ARMS = ("T0", "LMMSE", "noisy")
METRICS = (
    "dsm_risk", "waveform_mse", "waveform_relative_mse", "complex_frf_relative_mse",
    "frf_amplitude_relative_mse", "frf_phase_weighted_rms_rad", "frf_phase_weight_coverage",
    "weak_coeff_relative_mse", "near_clean_mismatch", "fit_failure", "fit_frequency_mae_hz",
    "fit_damping_mae", "t90_abs_error_s",
)
NAMES = dict(
    dsm_risk="每维 DSM 风险", complex_frf_relative_mse="复 FRF 相对 MSE",
    near_clean_mismatch="近频双峰不一致率", fit_failure="极点拟合失败率",
)


def score_cases(panel, prediction, metadata):
    records, failures = [], []
    epsilon = panel["epsilon"]
    x = panel["clean"].astype(np.float64)
    clean_index, parent_index = panel["clean_index"], panel["parent_index"]
    truths = [truth(m) for m in metadata]
    recon = np.array([t["wave"] for t in truths])
    reconstruct_rms = np.linalg.norm(recon - x, axis=1) / np.linalg.norm(x, axis=1)
    require(reconstruct_rms.max() < 5e-8, "Physical metadata does not reconstruct the clean responses")
    clean_fits = [fit_local(w, t) for w, t in zip(x, truths, strict=True)]
    for i, (fit, row) in enumerate(zip(clean_fits, metadata, strict=True)):
        if not fit["valid"]:
            failures.append(dict(arm="clean", sigma=None, query_id=None, sample_id=row["sample_id"],
                parent_sha256=row["parent_sha256"], branch=row["branch"], m=row["m"],
                fit_status=fit["status"], bound_hit=fit["boundary"], nfev=fit["evals"],
                clean_rms=float(np.sqrt(np.mean(x[i]**2)))))
    closure = []
    for j, sigma in enumerate(SIGMAS):
        clean = x[clean_index]
        u = clean + sigma * epsilon
        require(np.array_equal(u.astype(np.float32), panel["input_fp32"][j]), "Bad white-noise query seal")
        scores = {
            "T0": prediction["q_t0"][j].astype(np.float64),
            "LMMSE": prediction["q_lmmse"][j],
            "noisy": np.zeros_like(u),
        }
        risks = {k: np.mean((q + epsilon)**2, axis=1) for k, q in scores.items()}
        denoised = {k: u + sigma * q for k, q in scores.items()}
        max_vector = max(float(np.max(np.abs((denoised[k] - clean) - sigma * (scores[k] + epsilon)))) for k in ARMS)
        max_risk = max(float(np.max(np.abs(np.mean((denoised[k] - clean)**2, axis=1) - sigma**2 * risks[k])))
                       for k in ARMS)
        require(max(max_vector, max_risk) <= PT_TOLERANCE, f"D/Tweedie risk closure at {sigma}")
        closure.append(dict(sigma=sigma, max_vector_residual=max_vector, max_mse_residual=max_risk,
            max_input_cast_abs=float(np.max(np.abs(u - panel["input_fp32"][j])))))
        for i, ci in enumerate(clean_index):
            meta, tx = metadata[ci], truths[ci]
            power = float(np.mean(x[ci]**2))
            weak_modes = int(np.sum(tx["weak"]))
            gap = float(np.diff(tx["fd"]).min()) if meta["m"] > 1 else None
            row = dict(sigma=sigma, query_id=str(panel["query_id"][i]), sample_id=meta["sample_id"],
                       parent_index=int(parent_index[i]), parent_id=meta["parent_id"],
                       parent_sha256=meta["parent_sha256"], branch=meta["branch"],
                       m=meta["m"], clean_sha256=meta["clean_sha256"], clean_rms=float(np.sqrt(power)),
                       input_snr_db=float(10 * np.log10(power / (sigma**2 * risks["noisy"][i]))),
                       weak_modes=weak_modes, min_damped_gap_hz=gap, impulse_area=tx["impulse"],
                       clean_fit_valid=clean_fits[ci]["valid"])
            mains = []
            for arm in ARMS:
                w = denoised[arm][i]
                a = mechanical_metrics(w, x[ci], tx)
                fit = fit_local(w, tx)
                mse = float(np.mean((w - x[ci])**2))
                fields = dict(a, dsm_risk=float(risks[arm][i]), waveform_mse=mse,
                    waveform_relative_mse=mse / power, fit_failure=int(not fit["valid"]),
                    fit_status=fit["status"], fit_bound_hit=fit["boundary"], fit_nfev=fit["evals"],
                    fit_frequency_mae_hz=float(np.mean(abs(fit["f"] - tx["f"]))) if fit["valid"] else None,
                    fit_damping_mae=float(np.mean(abs(fit["z"] - tx["z"]))) if fit["valid"] else None)
                require(all(v is None or np.isfinite(v) for v in fields.values()),
                        f"Nonfinite metric at sigma={sigma}, query={i}, arm={arm}")
                row.update({f"{arm}_{k}": v for k, v in fields.items()})
                mains.append((a["near_eligible"], a["clean_near_detects"]))
                if not fit["valid"]:
                    failures.append(dict(arm=arm, **{k: row[k] for k in
                        ("sigma", "query_id", "sample_id", "parent_sha256", "branch", "m", "clean_rms")},
                        fit_status=fit["status"], bound_hit=fit["boundary"], nfev=fit["evals"]))
            require(mains[0] == mains[1] == mains[2], "Comparators disagree on near-pair eligibility")
            row.update(near_eligible=mains[0][0], clean_near_detects=mains[0][1])
            for k in METRICS:
                a, b = row[f"T0_{k}"], row[f"LMMSE_{k}"]
                row[f"delta_{k}"] = a - b if a is not None and b is not None else None
            records.append(row)
        print(f"Mechanical readouts completed for sigma={sigma:g}", flush=True)
    return records, failures, dict(max_clean_reconstruction_relative_rms=float(reconstruct_rms.max()),
                                   per_scale_closure=closure)


def summary_rows(cases):
    output = []
    for arm in ARMS:
        item = dict(total_records=len(cases), total_parents=len({r["parent_sha256"] for r in cases}), arm=arm)
        for metric in METRICS:
            a = np.array([r[f"{arm}_{metric}"] for r in cases if r[f"{arm}_{metric}"] is not None], dtype=float)
            item[f"{metric}_n"] = len(a)
            item[f"{metric}_mean"] = float(a.mean()) if len(a) else None
            item[f"{metric}_p50"] = float(np.median(a)) if len(a) else None
            item[f"{metric}_p90"] = float(np.quantile(a, .9)) if len(a) else None
        for metric in ("fit_failure", "false_double_peak", "lost_clean_double_peak"):
            item[f"{metric}_count"] = sum(r[f"{arm}_{metric}"] == 1 for r in cases)
        item.update(near_eligible_parents=len({r["parent_sha256"] for r in cases if r["near_eligible"]}),
                    clean_near_double_peaks=sum(r["clean_near_detects"] is True for r in cases))
        output.append(item)
    return output


def paired_statistics(cases, panel):
    rng = np.random.default_rng(SEEDS["parent_bootstrap"])
    branches = panel["branch"]
    samples = np.concatenate(
        [g[rng.integers(0, len(g), (BOOTSTRAP_DRAWS, len(g)))]
         for g in (np.flatnonzero(branches == "local"), np.flatnonzero(branches == "global"))],
        axis=1,
    )
    by_scale, contrasts, per_parent, strata = [], [], [], []
    for sigma in SIGMAS:
        data = [r for r in cases if r["sigma"] == sigma]
        by_scale.extend(dict(sigma=sigma, **r) for r in summary_rows(data))
        for parent in np.unique(panel["parent_index"]):
            group = [r for r in data if r["parent_index"] == parent]
            per_parent.extend(dict(sigma=sigma, parent_id=group[0]["parent_id"],
                parent_sha256=group[0]["parent_sha256"], branch=group[0]["branch"],
                m=group[0]["m"], **r) for r in summary_rows(group))
        factors = {
            "branch": lambda r: r["branch"],
            "m": lambda r: str(r["m"]),
            "clean_rms": lambda r: "<0.3" if r["clean_rms"] < .3 else ">=0.3",
            "near_frequency": lambda r: "eligible" if r["near_eligible"] else "other",
        }
        for factor, f in factors.items():
            for value in sorted({f(r) for r in data}):
                group = [r for r in data if f(r) == value]
                strata.extend(dict(sigma=sigma, factor=factor, value=value, **r) for r in summary_rows(group))
        for metric in METRICS:
            paired = [r for r in data if r[f"delta_{metric}"] is not None]
            parent = np.array([r["parent_index"] for r in paired], dtype=int)
            aa, bb = (np.array([z[f"{k}_{metric}"] for z in paired], dtype=float) for k in ("T0", "LMMSE"))
            delta = aa - bb
            count = np.bincount(parent, minlength=len(branches))
            total = np.bincount(parent, weights=delta, minlength=len(branches))
            used = int(np.count_nonzero(count))
            strata_counts = {b: int(np.count_nonzero(count[branches == b])) for b in ("local", "global")}
            primary = (sigma, metric) in PRIMARY
            level = 1 - .05 / len(PRIMARY) if primary else .95
            alpha = 1 - level
            lower = upper = loo_low = loo_high = None
            status = "insufficient_parents"
            n_boot = 0
            if used >= 2 and (metric != "near_clean_mismatch" or not primary or (
                used >= NEAR_MIN_PARENTS and min(strata_counts.values()) >= NEAR_MIN_PER_BRANCH
            )):
                boot_weights = count[samples].sum(axis=1)
                valid = boot_weights > 0
                replicate = total[samples].sum(axis=1)[valid] / boot_weights[valid]
                n_boot = len(replicate)
                lower, upper = map(float, np.quantile(replicate, [alpha / 2, 1 - alpha / 2]))
                status = "favors_T0" if upper < 0 else ("favors_LMMSE" if lower > 0 else "unresolved")
                # Deleting one parent still assigns both source strata 1/2 total weight,
                # before normalizing over the potentially conditional denominator.
                leave = []
                for i in np.flatnonzero(count):
                    keep = np.arange(len(count)) != i
                    stratum = keep & (branches == branches[i])
                    other = keep & (branches != branches[i])
                    denom = count[stratum].mean() + count[other].mean()
                    if denom > 0:
                        leave.append((total[stratum].mean() + total[other].mean()) / denom)
                loo_low, loo_high = float(min(leave)), float(max(leave))
            contrasts.append(dict(sigma=sigma, metric=metric, primary=primary, parent_count=used,
                local_parents=strata_counts["local"], global_parents=strata_counts["global"],
                matched_records=len(paired), total_records=len(data),
                T0_mean=float(aa.mean()) if len(aa) else None, LMMSE_mean=float(bb.mean()) if len(bb) else None,
                T0_minus_LMMSE=float(delta.mean()) if len(delta) else None,
                ci_level=level, ci_low=lower, ci_high=upper, bootstrap_valid=n_boot,
                leave_one_parent_low=loo_low, leave_one_parent_high=loo_high,
                T0_lower_count=int(np.sum(delta < 0)), LMMSE_lower_count=int(np.sum(delta > 0)),
                ties=int(np.sum(delta == 0)), evidence=status))
    return by_scale, contrasts, per_parent, strata


def examples(cases):
    chosen = []
    data = [r for r in cases if r["sigma"] == .7]
    criteria = [
        ("T0 复 FRF 相对误差最大", lambda r: r["T0_complex_frf_relative_mse"]),
        ("LMMSE 复 FRF 相对误差最大", lambda r: r["LMMSE_complex_frf_relative_mse"]),
        ("T0 相对 LMMSE 的 FRF 差最大", lambda r: r["delta_complex_frf_relative_mse"]),
        ("LMMSE 相对 T0 的 FRF 差最大", lambda r: -r["delta_complex_frf_relative_mse"]),
    ]
    for reason, key in criteria:
        chosen.append(dict(selection=reason, **max(data, key=key)))
    for arm, other in (("T0", "LMMSE"), ("LMMSE", "T0")):
        disagree = [r for r in data if r[f"{arm}_near_clean_mismatch"] == 1
                    and r[f"{other}_near_clean_mismatch"] == 0]
        if disagree:
            chosen.append(dict(selection=f"{arm} 独有近频错误中两模态间距最小",
                               **min(disagree, key=lambda r: r["min_damped_gap_hz"])))
    return chosen


def verdict(contrasts):
    state = {(r["sigma"], r["metric"]): r["evidence"] for r in contrasts if r["primary"]}
    risk = [state[key] for key in PRIMARY[:2]]
    mech = [state[key] for key in PRIMARY[2:]]
    if risk + mech == ["favors_T0"] * 4:
        return "T0_SUPPORTED_ON_FROZEN_SYNTHETIC_TEST", "四项主要配对比较均支持 T0。下一步为独立锤击记录的有限机械验证。"
    if "favors_T0" in risk and "favors_LMMSE" in mech:
        return "MECHANICAL_TRADEOFF", "至少一个目标尺度的 Score 风险支持 T0，高噪声机械指标出现明确代价。下一步先按失效记录定位机械损害。"
    if "favors_LMMSE" in risk:
        return "LMMSE_FAVORED_ON_AT_LEAST_ONE_RISK_SCALE", (
            "至少一个主要尺度的 Score 风险支持线性基线。保留尺度依赖的实际结果。"
            "若要据此选择训练改动，先建立能覆盖未知结构的连续先验参考。")
    return "PRIMARY_COMPARISON_INCOMPLETE_EVIDENCE", (
        "四项主要比较尚未同时支持 T0。保留各项有方向的结果及未区分的区间，并按计划停止。")


def number(x, digits=6):
    return "NA" if x is None else f"{x:.{digits}g}"


def md_table(header, values):
    return "\n".join(["| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in values)])


def write_reports(out, by_scale, contrasts, selected, evaluation, design, counters, numerical):
    decision, interpretation = verdict(contrasts)
    by = {(r["sigma"], r["arm"]): r for r in by_scale}
    primary = [next(r for r in contrasts if (r["sigma"], r["metric"]) == key) for key in PRIMARY]
    direction = dict(favors_T0="支持 T0", favors_LMMSE="支持 LMMSE", unresolved="未区分",
                     insufficient_parents="适用父结构不足")
    main = md_table(["σ", "主要指标", "T0", "LMMSE", "T0−LMMSE", "98.75% 配对区间",
                    "父结构／配对记录", "判定"], [
        (r["sigma"], NAMES[r["metric"]], number(r["T0_mean"]), number(r["LMMSE_mean"]),
         number(r["T0_minus_LMMSE"]), f'[{number(r["ci_low"])}, {number(r["ci_high"])}]',
         f'{r["parent_count"]}/{r["matched_records"]}', direction[r["evidence"]]) for r in primary])
    secondary = md_table(["σ", "方法", "DSM 风险", "波形 MSE", "复 FRF 相对 MSE 均值／中位数",
        "弱系数相对 MSE 均值／中位数（记录）", "假双峰／漏双峰（适用）", "极点失败／全部"], [
        (r["sigma"], r["arm"], number(r["dsm_risk_mean"]), number(r["waveform_mse_mean"]),
         f'{number(r["complex_frf_relative_mse_mean"])} / {number(r["complex_frf_relative_mse_p50"])}',
         f'{number(r["weak_coeff_relative_mse_mean"])} / {number(r["weak_coeff_relative_mse_p50"])}'
         f' ({r["weak_coeff_relative_mse_n"]})',
         f'{r["false_double_peak_count"]}/{r["lost_clean_double_peak_count"]} ({r["near_clean_mismatch_n"]})',
         f'{r["fit_failure_count"]}/{r["total_records"]}') for r in by_scale])
    gap = primary[-1]
    settings = f"""# 冻结 T0 与 LMMSE 的新机械结构配对检验

{interpretation}

64 个父结构、128 条干净响应、256 条基础查询，四个尺度各使用同样的结构和白噪复本。T0 为 MIX26-LONG seed 7311 第 21,000 步 EMA。LMMSE 仅用原 2,048 条训练波形的均值和协方差。冻结 T0 前向 {counters['network_samples']:,} 个样本等价量，优化器更新和后验路径均为 0。[锁定协议](../audit/PROTOCOL_LOCK.json) · [模型与基线身份](../audit/FROZEN_ASSETS.json)

## 四项主要比较

{main}

差值为 T0 减 LMMSE，负值代表 T0 误差较低。近频主比较的 {gap['parent_count']} 个适用父结构来自 local {gap['local_parents']} 个、global {gap['global_parents']} 个。40,000 次 bootstrap 在两分支内按父结构成组重抽，保留父内冲量与噪声重复。四项区间使用 Bonferroni 调整，家族覆盖目标为 95%。FRF 和双峰的不同单位保留各自绝对差。双峰率如需换成百分点，将表中差值乘 100。[主要和次要配对区间](../results/PAIRED_CONTRASTS.csv)

## 四个尺度的波形及辨识读出

{secondary}

复 FRF 用同一记录的已知合成激励和矩形窗，在 10–220 Hz 用相对 clean 谱能量的复数平方误差评分。双峰适用性与判定沿用前轮的最近阻尼频率差不超过 4 Hz、两个互斥真值频率窗规则。假双峰与漏双峰相对于同一 clean 的谱判定。弱模态读出使用真值固定的正弦字典。极点拟合以真值阶数和频率初始化。表中失败率包含所有有限波形，频率和阻尼误差的有效分母以及双方均成功的配对差见附表。[分尺度完整汇总](../results/BY_SCALE.csv) · [逐结构汇总](../results/BY_PARENT.csv) · [按幅值、模态数、近频和来源分层](../results/BY_STRATUM.csv) · [极点失败明细](../results/FIT_FAILURES.csv)

## 数据与数学控制

数据从原 local/global 等权单冲量生成律一次抽取。统一标尺 {SCALE:.16g}，4 秒、{FS} Hz。每父两份独立有符号冲量和随机增益，每条响应两份白噪声。所有 {design['local_parents_sharing_train_template']} 个 local 父结构与训练库共享模板家族。所核对的 MIX26 各历史划分、前轮候选查询及三档参考池的精确父身份和 clean 哈希重合均为零。身份由实际 f、ζ、Q 和 FP32 波形字节计算。[逐条数据清单](../audit/PANEL_METADATA.json) · [排重记录](../audit/PANEL_DESIGN.json)

两个预测器接收同一份 FP32 观测。LMMSE 用 FP64 求解，T0 用 CUDA FP32，MATH attention，TF32 关闭。为保持生成方程和误差恒等式，机械评分中的 D 以共同的 FP64 生成坐标加上 σq。整面板输入转换的最大逐坐标差为 {number(max(r['max_input_cast_abs'] for r in evaluation['per_scale_closure']))}。D 残差恒等式的最大绝对差为 {number(max(r['max_vector_residual'] for r in evaluation['per_scale_closure']))}，每维 MSE 恒等式最大差为 {number(max(r['max_mse_residual'] for r in evaluation['per_scale_closure']))}。

已有 P_T 的 704 条精确评价完成复算，已发布指标最大绝对差 {number(numerical['published_max_abs'])}。全库条件标签枚举的风险差恒等式最大残差 {number(numerical['conditional_identity_max_abs'])}。逐条 DSM 标签存在随机项，配对风险差在总体期望中消去该项。新面板的结果可比较连续生成律上的相对 Score 风险。绝对 Score 误差、真实设备的迁移和后验覆盖仍待另行验证。[训练先验控制](PT_NUMERICAL_CONTROL.md)

## 典型失效记录

所有下列例子均从 σ=0.7 的逐例表按固定规则提取，含重合的选取结果。

{md_table(['选取规则', '查询', '父结构', 'SNR dB', 'T0 FRF 误差', 'LMMSE FRF 误差', 'T0／LMMSE 极点失败'], [
    (r['selection'], r['query_id'], r['parent_id'], number(r['input_snr_db'], 4),
     number(r['T0_complex_frf_relative_mse']), number(r['LMMSE_complex_frf_relative_mse']),
     f"{r['T0_fit_failure']}/{r['LMMSE_fit_failure']}") for r in selected])}

[逐查询配对数据](../results/PAIRED_CASES.csv) · [典型失效完整指标](../results/FAILURE_EXAMPLES.csv) · [满量纲输入归档](../results/PANEL.npz) · [两臂预测归档](../results/PREDICTIONS.npz) · [一页决策](DECISION.md)
"""
    write(out / "reports/RESULTS_REPORT.md", settings)
    baseline_frfs = by[(.7, "T0")], by[(.7, "LMMSE")]
    narrative = f"""# 本轮决策

**{decision}**。{interpretation}

{main}

σ=0.7 时 T0 与 LMMSE 的复 FRF 相对 MSE 中位数分别为 {number(baseline_frfs[0]['complex_frf_relative_mse_p50'])} 和 {number(baseline_frfs[1]['complex_frf_relative_mse_p50'])}。极点拟合失败分别为 {baseline_frfs[0]['fit_failure_count']}/256 和 {baseline_frfs[1]['fit_failure_count']}/256。主要 FRF 比较使用均值。逐结构表、尾部结果和其它尺度提供效应范围。[完整结果](RESULTS_REPORT.md)

判定范围为冻结模型、指定合成单冲量律与配对尺度。训练门维持 TRAINING_HOLD。连续参考的精度门仍为 PG_REFERENCE_INCONCLUSIVE。[计算账本](../audit/RUN_STATUS.json)
"""
    write(out / "reports/DECISION.md", narrative)
    return dict(decision=decision, interpretation=interpretation, primary=primary, by_scale=by_scale,
                checks=evaluation)


def analyse(out, panel, prediction, metadata, design, counters, numerical):
    cases, failures, evaluation = score_cases(panel, prediction, metadata)
    by_scale, contrasts, per_parent, strata = paired_statistics(cases, panel)
    selected = examples(cases)
    for name, records in (
        ("PAIRED_CASES", cases), ("FIT_FAILURES", failures), ("BY_SCALE", by_scale),
        ("PAIRED_CONTRASTS", contrasts), ("BY_PARENT", per_parent),
        ("BY_STRATUM", strata), ("FAILURE_EXAMPLES", selected),
    ):
        table(out / f"results/{name}.csv", records)
    result = write_reports(out, by_scale, contrasts, selected, evaluation, design, counters, numerical)
    save(out / "results/metrics.json", result)
    return result
