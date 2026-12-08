"""Render the paired waveform and frequency-response retest."""

import numpy as np

STYLES = {
    "raw": dict(color="#83919a", alpha=.60, linewidth=.75, label="Observed"),
    "P1": dict(color="#00666b", linewidth=1.25, label="Teacher P · one step"),
    "P4": dict(color="#ba4a20", linewidth=1.2, label="Teacher P · four-step API"),
    "clean": dict(color="#253040", linewidth=1.1, linestyle="--", label="Clean"),
}


def create_figures(out, cases, meta, waves, frfs, parents, levels, focus, arms):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from PIL import Image

    time, frequency = cases["time_s"], cases["frequency_hz"]
    early = time <= .25
    files = {}
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                         "axes.grid": True, "grid.alpha": .22, "axes.axisbelow": True}):
        for parent in parents:
            fig, axes = plt.subplots(4, 4, figsize=(15.8, 9.), layout="constrained")
            fig.suptitle(f"{parent}   |   Teacher P, matched archived observations", fontsize=14, x=.02, ha="left")
            center = focus[parent]
            zoom = abs(frequency-center) <= 4.
            modes = meta[parent]["fd_hz"]
            rows = np.flatnonzero(cases["parent"] == parent)
            clean_ix = arms.index("clean")
            amplitude = waves[rows]/float(cases["normalization_scale"])
            time_range = 1.05*abs(amplitude).max()
            all_mag = 20*np.log10(np.maximum(abs(frfs[rows]), 1e-12))
            full_range = float(all_mag.max())-60., float(all_mag.max())+2.
            for j, (row, level) in enumerate(zip(rows, levels, strict=True)):
                full, prefix, frf, peak = axes[j]
                all_clean = abs(frfs[row, clean_ix])
                scale = float(all_clean[abs(frequency-center) <= 1.].max())
                for k, label in enumerate(arms):
                    full.plot(time, amplitude[j, k], **STYLES[label])
                    prefix.plot(time[early], amplitude[j, k, early], **STYLES[label])
                    frf.plot(frequency, all_mag[j, k], **STYLES[label])
                    peak.plot(frequency[zoom], abs(frfs[row, k, zoom])/scale, **STYLES[label])
                for f in modes:
                    frf.axvline(f, color="#65717a", alpha=.4, lw=.7)
                    if abs(f-center) <= 4.:
                        peak.axvline(f, color="#65717a", alpha=.4, lw=.7)
                full.set(xlim=(0., 4.), ylim=(-time_range, time_range), ylabel=f"{level} dB\nNormalized accel.")
                prefix.set(xlim=(0., .25), ylim=(-time_range, time_range))
                frf.set(xlim=(10., 220.), ylim=full_range, ylabel="Magnitude (dB ref. 1)")
                peak.set(xlim=(center-4., center+4.), ylabel="Amplitude / clean peak")
            for ax, title in zip(axes[0], ("Full waveform", "First 250 ms", "10–220 Hz FRF",
                                          f"{center:g} Hz neighborhood"), strict=True):
                ax.set_title(title, loc="left", fontweight="medium")
            for ax, xlabel in zip(axes[-1], ("Time (s)", "Time (s)", "Frequency (Hz)", "Frequency (Hz)"), strict=True):
                ax.set_xlabel(xlabel)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
            path = out/f"{parent.replace(':','_')}.png"
            fig.savefig(path, dpi=155, facecolor="white")
            plt.close(fig)
            with Image.open(path) as image:
                assert image.width >= 2200 and image.height >= 1200
                image.verify()
            files[parent] = path
    return files


def create_report(out, metrics, focus, modal, settings, parents, levels, figures):
    active = [r for r in metrics if r["p4_nfe"] == 16]
    fallback = [r for r in metrics if r["p4_nfe"] == 1]
    mean = lambda rows, key: float(np.mean([r[key] for r in rows]))
    wins = lambda rows, key, direction: sum(direction*r[key] > 1e-10 for r in rows)
    complete = lambda rows, arm: sum(r[f"complete_{arm}"] for r in rows)
    hp = lambda r, arm: f"{r[f'hits_{arm}']}（+{r[f'extras_{arm}']}）"
    lines = [
        "# 教师 P 四步推理复测", "",
        f"复放五个指定结构原有的 0、5、10、15 dB 观测，共 20 条。"
        f"其中 {len(active)} 条走四步 × 四轨迹，{len(fallback)} 条按发布包门槛走单步。"
        "P1 和 P4 使用同一组冻结教师权重。P4 指提交 c9ec7ae 的四步 API 实际输出。",
        "", "[逐条数值](METRICS.csv) · [局部峰](LOCAL_PEAKS.csv) · [Route 3 模态读数](MODAL.csv)"
        " · [预测和复频响](PREDICTIONS.npz) · [核验回执](VERIFY.json)", "",
        f"在实际走四步的 {len(active)} 条记录上，平均输出 SNR "
        f"{mean(active, 'snr_P1_db'):.2f} → {mean(active, 'snr_P4_db'):.2f} dB，"
        f"平均复频响相对误差 {mean(active, 'relative_frf_P1'):.2%} → {mean(active, 'relative_frf_P4'):.2%}。"
        f"四步的时域 SNR 在 {wins(active, 'p4_minus_p1_snr_db', 1)} 条上更高，"
        f"复频响误差在 {wins(active, 'p4_minus_p1_frf_pp', -1)} 条上更低。"
        f"全部 20 条记录中，Route 3 完整恢复数为 {complete(metrics, 'P1')} → {complete(metrics, 'P4')}。"
        f"累计命中为 {sum(r['hits_P1'] for r in metrics)} → {sum(r['hits_P4'] for r in metrics)}，"
        f"累计多报为 {sum(r['extras_P1'] for r in metrics)} → {sum(r['extras_P4'] for r in metrics)}。",
        "", "## 按噪声档", "",
        "| 标称 SNR | 实际走四步 | 平均输出 SNR P1 → P4 | 平均复频响误差 P1 → P4 | 完整恢复 P1 → P4 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for level in levels:
        rows = [r for r in metrics if r["nominal_db"] == level]
        lines.append(f"| {level} dB | {sum(r['p4_nfe'] == 16 for r in rows)}/{len(rows)} | "
                     f"{mean(rows, 'snr_P1_db'):.2f} → {mean(rows, 'snr_P4_db'):.2f} dB | "
                     f"{mean(rows, 'relative_frf_P1'):.2%} → {mean(rows, 'relative_frf_P4'):.2%} | "
                     f"{complete(rows, 'P1')} → {complete(rows, 'P4')} / {len(rows)} |")
    if fallback:
        r, = fallback
        lines.extend(["", f"`{r['query_id']}` 的归一化 σ 为 {r['sigma_normalized']:.8f}。"
                      "发布包在此噪声尺度调用一次 P，P1 与 P4 的波形逐点相同。"])
    lines.extend(["", "## 按结构汇总", "",
                  "| 结构 | 四档平均输出 SNR 变化 | 四档平均复频响误差 P1 → P4 | 完整恢复 P1 → P4 |",
                  "|---|---:|---:|---:|"])
    for parent in parents:
        rows = [r for r in metrics if r["parent"] == parent]
        lines.append(f"| {parent} | {mean(rows, 'p4_minus_p1_snr_db'):+.2f} dB | "
                     f"{mean(rows, 'relative_frf_P1'):.2%} → {mean(rows, 'relative_frf_P4'):.2%} | "
                     f"{complete(rows, 'P1')} → {complete(rows, 'P4')} / {len(rows)} |")
    lines += ["", "## 逐条结果", "",
              "频响采用全长 2,048 点和原带符号力参考，报告 10–220 Hz 的 841 点复数相对误差。"
              "模态读数使用原 Route 3 的 2–24 偶数阶和 ±1 Hz 一对一配对。括号内为多报数。",
              "", "| 结构 | 标称 dB | 实测输入 SNR | 输出 SNR P1 → P4 | FRF 误差 P1 → P4 | "
              "真模态 | 命中 P1 → P4 | P4 NFE |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    truth_count = {r["query_id"]: r["n_truth"] for r in modal if r["arm"] == "clean"}
    for r in metrics:
        lines.append(f"| {r['parent']} | {r['nominal_db']} | {r['snr_raw_db']:.2f} dB | "
                     f"{r['snr_P1_db']:.2f} → {r['snr_P4_db']:.2f} dB | "
                     f"{r['relative_frf_P1']:.2%} → {r['relative_frf_P4']:.2%} | "
                     f"{truth_count[r['query_id']]} | {hp(r, 'P1')} → {hp(r, 'P4')} | {r['p4_nfe']} |")
    high = [r for r in metrics if r["parent"] == "test_highcount:00101"]
    clean_hits = sorted({r["hits_clean"] for r in high})
    lines.extend(["", f"`test_highcount:00101` 的干净参考在这套 Route 3 读出中命中 "
                  f"{'、'.join(map(str, clean_hits))}/9 个物理模态。", "",
                  "## 弱峰与尖峰", "",
                  "中心频点的幅值除以干净参考同频点的幅值。局部复误差使用中心 ±1 Hz 窗，"
                  "窗口最大幅值比一并保存在 CSV。", "",
                  "| 结构 | 标称 dB | 中心 Hz | 中心幅值比 P1 → P4 | 局部复误差 P1 → P4 |",
                  "|---|---:|---:|---:|---:|"])
    lookup = {(r["query_id"], r["arm"]): r for r in focus}
    for r in metrics:
        if r["parent"] not in parents[2:]:
            continue
        a, b = (lookup[r["query_id"], arm] for arm in ("P1", "P4"))
        lines.append(f"| {r['parent']} | {r['nominal_db']} | {a['center_hz']:.2f} | "
                     f"{a['center_height_ratio']:.2%} → {b['center_height_ratio']:.2%} | "
                     f"{a['relative_local_frf']:.2%} → {b['relative_local_frf']:.2%} |")
    lines.extend(["", "## 对照图", ""])
    for parent in parents:
        lines.append(f"- [{parent}]({figures[parent].name})")
    lines.extend(["", "## 复算设置", "",
                  "每个标称 SNR 批次按指定五例顺序推理，随机流索引依次为 0、1、2、3。"
                  "同一批次和随机流复跑后，四步预测逐点一致。"
                  f"单步输出相对历史存档的最大逐条 L2 偏差为 {settings['historical_p1_max_relative_l2']:.2e}。",
                  "", "预测文件中的波形采用原仿真加速度单位。复跑需要原五例波形档案。"
                  "以仓库检出为当前目录运行 `python "
                  "conv_cp_runs/teacher_p_multistep_five_cases_01/run.py --repo . "
                  "--archive-root <原 acceleration_transfer 目录> --out <新结果目录>`。"
                  "逐模态与稳定极点明细随报告交付。 [逐模态](BY_MODE.csv) · [稳定极点](POLES.csv)", ""])
    (out/"RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
