# V3b 复核说明

[报告](REPORT.md) · [裁决](decision.json) · [批准设计](../../post_v1_roadmap_20261231/V3B.md) · [调用及哈希清单](SEAL.json)

本目录只覆盖 ETH 健康态原生单锤。协议 `d38d028d`，前轮交付 `04ac6dc7`，本轮设计 `7efd3f78`。批准包含固定根上限与四列同时区间。V1 分数、S 输入和 Raw 控制仅复用。没有生成新的 S / Raw 辨识结果。

## 独立摘要核验

在同一提交的干净检出内，使用 Python 3.11 和 NumPy 2.2.6，从本目录运行 `python -B verify_delivery.py`。校验器只读轻量文件。检出须包含本目录、[原方案](../../validation_plan_20261231/)、[路线](../../post_v1_roadmap_20261231/)、[V1 清单](../v01_d38d028d_20261231/SEAL.json)、[原生锤号表](../../eth_multi_sensor/results/hit_segmentation.csv)和仓库根的 `.github/workflows/v3b-summary-7efd3f78.yml`。

- 先核验 SHA-256、工作流、历史引用、调用汇总与停机边界。SEAL 自身由提交固定。校验 V1 清单继承的权重与输入哈希，不在云端下载权重。
- 直接从上一锤的 `tail_db` 重建分层。从事件重新组成 Test，再在同布置内对可用方向等权，最后按布置等权。区间使用 16 个布置为抽样单位，每次 16 个有放回样本，共 4,000 次。四列同时区间用抽样标准差（ddof=1）归一化偏差，每次取四列绝对值的最大值，再取 95% 分位数。逐项区间取 2.5% 和 97.5% 分位数。
- 独立复算 372 行改谱主表、1,248 个逐项区间、864 个支持不完整的描述性比较、四列同时界、78 行固定根摘要及其中 294 个逐项区间。另核验转移、轨迹、γ 分母和裁决。摘要数值的复算误差须小于 10⁻¹⁰，计数与哈希完全相等。最后从结果表重建报告和裁决并比对。
- 云端不访问外部波形、权重文件或逐极点分片。云端成功仅代表摘要核验通过。技术故障写 `HOLD.json` 并停止。科学阴性保留全部记录。

## 表与键

自由根分组键按 `variant, method, gate, population, stratum, axis` 读取。固定根和遥测无 gate。按键联结，不依赖物理行号。`H2-8` 排除首锤，`H1-8` 保留首锤。`low / mid / high` 分别对应低于 −3、闭区间 [−3,+3] 和高于 +3 dB。`all` 表示按注册层次汇总。`n_both` 指该组同时覆盖两个方向的布置数。`n_roles` 是锤数 × 105，不能充当独立样本量。

| 文件 | 唯一键或分母 | 用途 |
|---|---|---|
| [psd_tail](psd_tail.csv) / [psd_flat](psd_flat.csv) / [psd_stress](psd_stress.csv) | 自由根分组键 | A、B、倍率。`s_` 为本法原谱，`raw_` 为同锤 Raw，`d_` 表示改谱减对照。Raw 行与 0× / 1× 均为复用，未虚构共同根交集 |
| [intervals](intervals.csv) | 自由根键加 `base, metric` | `lo,hi` 逐项，`sim_lo,sim_hi` 仅裁决四列。`draws=0` 的分层只有描述值。最差布置依指标方向选择 |
| [test_pairs](test_pairs.csv) / [extra_pairs](extra_pairs.csv) | `variant, method, gate, test, event` | 每锤在 35 个参考、3 个短留出内合并。主文件含 A、B 的 Raw 对照。补充表只含新拟合的 6,848 行，含 J、U、拒判及幅相。0× 取 half 的 Raw，1× 取 half 的 S |
| [dose_pairs](dose_pairs.csv) | `variant, method, gate, axis` | 同一 Test 内低层和高层的交集。支持为 0 时差值为空 |
| [fixed_poles](fixed_poles.csv) / [fixed_events](fixed_events.csv) | 分组键去 gate 加 `base` / `variant, method, base, test, event` | `x` 为干预，`y` 为同一参考根下对照。保留复比共同支持。每锤 35 次固定拟合，复用到 105 个角色。两对照未重复拟合 |
| [mode_transitions](mode_transitions.csv) | 自由根键加 `base, center` | `tij` 的 i 为新谱，j 为对照，0 未配频、1 MAC 拒判、2 命中。`pooled_` 是机会池比率，`hit_pct` 按布置等权。`all` 为全部根，不限四个频带 |
| [pole_tracks](pole_tracks.csv) / [mode_events](mode_events.csv) | 分组键去 gate 加 `band` / `variant, center, test, event` | 触带轨迹与最终带内根分列。事件表仅含 A/B、224 锤、B11.s0、gate=3 对 S、四个中心。退根与丢失同锤出现不保证轨迹一一对应 |
| [telemetry](telemetry.csv) | 分组键去 gate 加 `band` | H₁ 改变相对同锤 Raw，功率比相对未校准的 S。每锤六通道，`bypass_rows`、`unit_rows` 为通道数，`frac_zero`、`frac_one` 为分层均值。各频带重复的 γ 不能相加 |

F1 为百分数，ΔF1 为百分点，LOH 为相对误差，MAC 为比例。J 是配频且 MAC ≥ 0.8 的命中数，U 是预测中未配对的数量。J、U 与配频后 MAC 拒判数之和等于预测数。频率单位 Hz，幅值误差单位 dB，相位与夹角单位度。共同配频 Cpair 含 MAC 拒判，Chit 限双侧命中。分母随共同复比有效性计数。无对应模块、无有效样本或非注册同时区间时 CSV 留空，JSON 用 null。无指标与真实零值分开。

## 本地运行与库外证据

`prepare.py`、`preflight.py`、`fit_v3b.py`、`score_v3b.py`、`signals.py`、`summarize.py`、`pack_evidence.py`、`report_v3b.py`、`seal.py` 按顺序执行。前两步核验身份、分片与不变量。拟合和评分各用六个 CPU 工作者，每个工作者单线程。分析脚本只归并留存记录。已封存运行无需重新执行。

- [run_manifest.json](run_manifest.json) 记录输入、旧分片和版本，[snapshot.json](snapshot.json) 固定主流程开始时的代码与范围，[flightcheck.json](flightcheck.json) 留下前置检查。模型调用独立于正式辨识预算列账。
- [fits.json](fits.json)、[scores.json](scores.json)、[signals.json](signals.json)、[reduction.json](reduction.json)、[audit.json](audit.json) 分阶段登记计数与哈希。[external_index.json](external_index.json) 保存逐 Test 的索引。库外相对位置为 `V3B_CACHE/inputs`、`fits`、`scores`、`signals`。输入哈希另见 `run_manifest.json → inputs.files`。`signals` 索引已含相对目录。三个原始索引采用排序键、两格缩进、UTF-8、LF 结尾的 JSON 序列化计算哈希。
- 库外 `fits/Txx.trace.json.gz` 保存逐阶轨迹，`scores/Txx.npz` 保存不含控制复制的原子配对、留出、逐根状态与固定根结果。`seal.py` 从原子位置与 MAC 复核 J、U、F1 和短留出，核对固定根 LOH。原始数据、模型权重、逐极点轨迹和大型缓存均不在本轮提交内。

本轮止于诊断和交付。无后续自动执行。
