# D431 数据字典与复核说明

## 复核入口

在保留 LF 的同一版本检出中，进入本轮目录，使用 Python 3.10 或更新版与 NumPy 2.2.6 执行 `python -B verify_delivery.py`。该入口只检查发布文件与汇总口径。它读取历史 QTF 与本轮摘要两个工作流、[批准方案](../../validation_plan_20261231/PLAN.md)、本轮文件和组级统计，既不读取 ETH 原始波形，也不调用网络。Ubuntu 的复核范围相同。归档的 SHA-256 覆盖代码与表格，`SEAL.json` 自身由固定的 Git 提交标识。

本轮接续 [67e1a44b 的审计停机](evidence/67e1a44b/HOLD.json)。[checks.py](checks.py#L219) 只修正换邻居后首行的切片。[V0b](flightcheck.json) 同时检验输入合法性、串扰、几何、角色隔离、串并行一致性和故障注入。[V0](V0.json) 关联 [ETH](results/eth_v0c.json) 与 [Q/T/F](results/qtf_status.json) 两份历史回放。ETH 的历史多锤计数与本轮 D431 预算分开。

### V0c 解除停机的依据

[原始 HOLD](evidence/bc45da56/HOLD.json)、[未通过的回执](evidence/bc45da56/results/qtf_status.json)与[原封存](evidence/bc45da56/SEAL.json)保留旧提交的完整字节。旧清单中的路径仍相对 [bc45da56 版本的运行目录](https://github.com/soft-ice-cream/DENOISE/tree/bc45da56008d71150bb1435cbfcfb9148f8f5f14/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/validation_runs/v01_d38d028d_20261231) 解析。原始 Actions Run 52968759314 的 reduce 失败状态保留。

- 用户审阅 [ee0360bd 诊断](results/qtf_diag_fx.json) 后批准跨 CPU 连续量分层比较。[close_v0.py](close_v0.py) 读取本地保存的 14 份原 EB 对照、14 份 base、1 份 align 与 14 份 width 压缩包，对照原摘要逐份核验 SHA-256 和 128 个内部文件。分片生成入口仍限定在真实 Actions 环境。本轮仅在本地重做汇总，没有为旧作业签发新的云端通过证明。
- [qtf_v0.py](qtf_v0.py) 只对跨 CPU 同口径归档的三个连续量使用严格小于的门槛。5 dB LOH 为 1e−5，guard 能量为 1e−6，预测增幅为 1e−3 pp。离散量与逐行 γ 要求完全相等。完整实测偏差见 [V0 收口记录](V0.json) 的 `cross_cpu_max_abs` 和 [回执](results/qtf_status.json) 的 `historical_replay`。回执中的 `archived_guard_vs_diag` 和 `archived_main_vs_diag` 另指更早的 diag25k 跨模式对照。
- [18 项基线](results/qtf_alignment.csv)、[批宽比对](results/qtf_width.csv)与[批宽门禁](results/qtf_flips.csv)各自保留原键。批宽下的数值波形允许存在差别，配对索引、命中状态与门禁翻转须单独核对。

## 主表与配对

- [primary.csv](primary.csv) 四行均取 `B11.s0` 单锤减指定基线。第一行 `Raw2` 为包含该单锤的原始双锤。其余三行均用相同单锤。`W-EBP` 是使用同行 γ 和同一 Protect 的维纳方法。`SC-Tune.s0` 沿用归档编号。每个种子独立打分，`.mean` 表示两个种子指标等权平均。
- `B00`、`B01`、`B10`、`B11` 的两个数字依次表示是否启用 EB、Protect。前缀 `Init-EBP` 只保留平滑入口、EB 和保护。全表使用 `outZ`。严格单行仅约束去噪，多测点 SIMO 用于之后的辨识。
- `native` 为原生，`history` 为旧加噪实现 20261230，`fresh1` 至 `fresh4` 为 2026123101 至 2026123104。汇总行 `fresh4_mean` 是四个新实现的均值。按 Test 和实现保留 [gate=3](results/groups_gate3.csv) 与 [gate=4](results/groups_gate4.csv)，后者只作诊断。[paired_groups.csv](results/paired_groups.csv) 保存四行裁决的两侧共同项。
- 锤号从 1 开始。每组 70 个原生四锤参考集，每个参考有 4 个留出选择，每折对 3 个候选锤构成的 6 条嵌套边等权。每个单锤出现两次。先折内平均，再平均 Test 内 280 折，然后在同一 Test 内等权平均四个新实现。每布置的 +x 与 +y 等权，16 布置等权。抽样使用 `default_rng(298021).integers(16, size=(4000,16))`。所有方法共享抽样行，取逐项百分位区间。重复锤、极点和噪声实现都不增加独立结构数。
- F1 为百分数，差为 pp。LOH 为相对 FRF 预测误差，差为有符号算术差。相对变化按均值之比计算。J 是 MAC ≥ 0.8 的配频项，U 只计未配频提名，`rejected` 是已配频但 MAC 不合格，`bad` 为二者之和。`df_hz`、`df_bins`、`df_pct` 分别以 Hz、短窗 FFT 点和百分数为单位。`dz_pp` 为阻尼比绝对误差乘 100，`dz_pct` 为阻尼相对误差百分数。相位为度，幅值为 dB。
- 空单元格和 JSON 的 null 表示未定义。预测为空且参考非空时 F1 为 0。共同项或共同复比为空、分母为零、命中不足两次时相应指标缺失。先在有效比较中汇总，并保留有效边、轮换、布置和参考数。缺少完整的布置支持不给出全体区间。工程非劣界未获批准。

## 诊断表

| 文件 | 主键与读法 |
|---|---|
| [reference_quality.csv](results/reference_quality.csv) · [reference_stability.csv](results/reference_stability.csv) | Test、窗、四锤集合 A。四个覆盖位依次为 1.70、2.58、4.17、6.30 Hz。逐阶相对同 Test 八锤锚点，先全频配对。保留 MAC 拒判。互补四锤按两个方向分别记录 |
| [reference_sensitivity.csv](results/reference_sensitivity.csv) · [reference_change.csv](results/reference_change.csv) | `all`、`complete4`、`both4` 分别为全折、该窗完整折、两窗完整交集。短长窗物理根按原配频对齐。`root_switches` 为短长窗都配到同一个参考物理根、但选中了该次拟合中不同预测编号的平均次数。增减配对另计。`shared_*` 含交集上的短、长、长减短和有效数，阻尼与频率要求两法两窗都命中 |
| [common_modes.csv](results/common_modes.csv) · [transitions.csv](results/transitions.csv) | 候选 x 对基线 y。`Cpair` 数的是共同配频模态，含 MAC 拒判。`Chit` 要求双方均命中。`common_ratios` 数的是有效共同复比。`only_x/y` 在双方均可算复比的前提下，仅一方命中。幅相只比较同参考 ID 和同一 C/A、D/B、E/A、F/B。分解以共同支持非空的边为准。`tij` 的 i、j 分别为 x、y 状态，0 未配频，1 拒判，2 命中。中心频带内取最近参考，全频表独立计数 |
| [support_by_layout.csv](results/support_by_layout.csv) | gate、参考、输入、候选、基线、支持量与布置。ratio 是共同复比数对基线有效复比数，hit 是共同命中数对基线命中数。每 Test 先累计分子与分母再相除，最后双方向等权 |
| [fixed_poles.csv](results/fixed_poles.csv) | 固定参考根的 LSFD，仅为诊断。两窗都在短窗候选 H₁ 网格拟合。`paired_short`、`paired_long`、`paired_change` 对齐所有可配物理根并取四方有效复比交集。误差列仍来自每种参考的全根拟合。`fit_err` 对候选 H₁，`native_err` 对同锤原生 H₁，`loh` 对独立原生留出锤 |
| [legacy_phase.csv](results/legacy_phase.csv) · [legacy_phase_summary.csv](results/legacy_phase_summary.csv) | 用旧 8 锤共享参考，Test 内汇集各锤全部有效复比。两种子分别分解再等权。与 D431 的折内等权分开 |
| [overlap.csv](results/overlap.csv) · [timing.csv](results/timing.csv) | 在固定拟合及留出上替换参考锤。S、other 和 both 各有 4、4、6 种替换。`shift_delta` 为替换后方法差减无重叠方法差。时序分层使用原始锤序，Raw2 对照的相邻与先后取整个二锤集合 |
| [EBxP.csv](results/EBxP.csv) · [native.csv](results/native.csv) · [native_telemetry.csv](results/native_telemetry.csv) | B 分支配对差与交互，原生相对同锤 Raw 单列。γ 是同行噪声谱倍率，β 是保护权重。实际修改能量为输出与输入之差的平方和除以输入平方和。γ 为零时对应 EB 后续 β 不存在 |
| [reconstruction.csv](results/reconstruction.csv) · [stability.csv](results/stability.csv) · [recovery_summary.csv](results/recovery_summary.csv) | 加噪前同锤为恢复目标，原生只报改动。`01` 表示力功率至少为带内最大值 1%。重复性仅复用单锤和 Raw 双锤。完整字段、缺失和每级权重详见 [recovery.json](results/recovery.json) |
| [sensitivity.csv](results/sensitivity.csv) · [layouts.csv](results/layouts.csv) | 每实现、Test 抽样、样本选择、逐一去布置和时间分块。28、29 组按 Test 抽样，不按双向布置解释 |

## 外部审计分片

原始记录与缓存均留在 Git 工作树外。大分片保留至本轮审核及复核完成，未设自动清理。缓存根由环境变量 `V01_CACHE` 指向。不可用未完成的分片替换已核验分片。新脚本将失败写入当前目录的 `HOLD.json`，有活动停机标志时拒绝继续。

- `replay/` 和 `legacy_phase/` 保留 V0c 的旧流程评分、逐根身份与历史复比。索引见 [eth_v0c.json](results/eth_v0c.json) 与 [legacy_phase.json](results/legacy_phase.json)。
- `references/` 下每 Test 每窗一片，保存四锤集合、频率排序、求解器原始序号、复代表根和配对摘要。`fits/` 每 Test 每实现一片。候选顺序为 14 × 8 单锤后接 28 对 Raw。见 [fits.json](results/fits.json)。
- `free/`、`fixed/`、`recovery/` 以 Test 和输入为键。每个索引含文件 SHA-256。自由极点的 `root_pos`、`root_alt`、`root_competing` 保留原配对、可竞争根及冲突。无配对为 −1，填充或无资格为 −2。由候选清单和已配 ID 的差集得到全部 U。固定根另存归一化留数、复根和拟合键，避免把固定根拟合误计为新检出。
- 外部数组采用零基位置。`edge` 四列依次是 70 个 A 的字典序编号、单锤下标、28 个 Raw 对的字典序编号及留出锤下标。`reduction/` 的 `keys.json` 和 `groups.npz` 保留 Test × 实现的估计、有效边及折数。[独立抽查](results/atomic_audit.json) 从原始候选根、固定根和配对分片回查摘要，不重复辨识。

## 执行顺序与复核范围

依次为 `close_v0.py`、`references.py`、`candidates.py`、`free_scores.py`、`fixed_poles.py`、`recovery.py`、`legacy_phase.py`、`reduce_groups.py`、`audit_atoms.py`，完成报告后用 `release_v1.py` 封存。已签发回执和已有分片保留在原位置，摘要复核仅需 `verify_delivery.py`。本轮推理的输入为没有乘指数窗的单条时域信号与本行 PSD。两个种子的实际 γ 通过只读观察逐行比对，再对照解析公式复核。

[快照](snapshot.json) 固定所有运行脚本、方法、拟合键、角色与配对抽样摘要。参考由每 Test 的 70 个四锤集合构成。每窗每集合先形成一个参考，供 4 个留出选择共享。固定根每个非空参考只用互斥的 4 个候选锤，以及其 6 个原始双锤组合。位置 `root_fit` 对应施加短窗后的根，转回物理根时加回短窗衰减率。在任一参考下，固定根拟合没有重新估计候选的自由极点。
