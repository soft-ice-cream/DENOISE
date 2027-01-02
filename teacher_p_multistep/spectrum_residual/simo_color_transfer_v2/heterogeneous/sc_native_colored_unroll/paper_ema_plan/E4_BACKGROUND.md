# E4　实测背景回放与原生风险

**设计稿，待数据与独立授权。** [冻结 V5b](https://github.com/soft-ice-cream/DENOISE/blob/c93262d4043c42194875ba091adba1be5f1e5c1b/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/validation_plan_20261231/METHODS.md#L196-L198)要求在开发母体上检验独立背景。[原生 V3b](https://github.com/soft-ice-cream/DENOISE/blob/c93262d4043c42194875ba091adba1be5f1e5c1b/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/validation_runs/v3b_7efd3f78_20270101/REPORT.md)的 224 锤中，逐锤估谱 A 相对首锤前谱 S 的 F1 下降 2.786 pp，LOH 增加 0.045563。低频平铺 B 改善两项，仍落后同锤 Raw。A、B 不能给出无残振真值，B 禁止部署，保留原始记录及复测选项。

| 阶段 | 问题 | 当前状态 | 本轮调用 |
|---|---|---|---:|
| E4a | 在独立实测干扰下，弱阶检出与误报如何变化 | `WAIT_DATA` | 0 |
| E4b | 同硬件独立估谱能否减轻原生损伤，少锤收益能否跨日重复 | `PENDING_ACQUISITION` | 0 |

## 先查清册，再申请取数

只查授权目录的来源说明、通道表和哈希。下列记录均不足以放行，未检索私人磁盘或读取原始波形。

- [ETH 清单](https://github.com/soft-ice-cream/DENOISE/blob/c93262d4043c42194875ba091adba1be5f1e5c1b/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/eth_multi_sensor/results/data_manifest.json)与[准入审计](https://github.com/soft-ice-cream/DENOISE/blob/c93262d4043c42194875ba091adba1be5f1e5c1b/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/eth_multi_sensor/ETH_INTAKE_AUDIT.md)中的 32 组首锤前仅有 415–1,090 点，采样 100 Hz，192 条背景中 138 条有低频主峰。V3b A 每窗 512 点，35 窗还与前锤长段相交。不得拼接、轮播、上采样或充当独立静置测量。
- 核对 [Q/T/F 来源](https://github.com/soft-ice-cream/DENOISE/blob/c93262d4043c42194875ba091adba1be5f1e5c1b/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/mc_pole_support/sources.json)、[安静段生成器](https://github.com/soft-ice-cream/DENOISE/blob/c93262d4043c42194875ba091adba1be5f1e5c1b/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/mc_quiet/qe_core.py#L122-L129)和 [V5a 暴露](https://github.com/soft-ice-cream/DENOISE/blob/c93262d4043c42194875ba091adba1be5f1e5c1b/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/validation_runs/v5a_7efd3f78_20270101/v5a_panel.py#L20-L53)。由协方差与随机数生成的 quiet、历史加噪实现及谱表不能代替连续实测记录。已有实物响应、锤后尾段、未知采集状态的文件均不自动准入。
- 将另行授权的公开背景目录或新开发记录逐项登记到 `background_inventory.csv`。记录许可、来源和使用史、仪器、安装、物理量与标定、同步时钟、日期、会话、原采样率、有效频带、有效点数、无锤证明及文件 SHA-256。独立性要核对采集事件和时间范围，不能只比文件名或哈希。排除同段复制、重编码和既有训练、调参、确认数据的重叠。

## E4a　独立来源背景的离线回放

**对象与单位。** 仅复用 [V5a 名册](https://github.com/soft-ice-cream/DENOISE/blob/c93262d4043c42194875ba091adba1be5f1e5c1b/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/validation_runs/v5a_7efd3f78_20270101/parents.csv)的 16 激励簇 × 8 个解析开发母体，核验力、完整响应、移除响应、目标及无噪准入记录哈希。缺件停机。每簇预先配一个独立采集会话，须有 16 个可区分的背景采集单元。一次长采集切 16 段不能算 16 次。按清册排序，用固定种子 298021 置换会话，对应排序后的簇。簇内按母体、驱动、锤序顺排窗口。

**波形与隔离。** [解析系统](https://github.com/soft-ice-cream/DENOISE/blob/c93262d4043c42194875ba091adba1be5f1e5c1b/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/timing/known_system.py)每段 0.25 s，重采样后 2,048 点、8,192 Hz，评分 160–1,200 Hz。接收三路同步实测加速度，原采样率至少 8,192 Hz，核验传感器带宽。更高采样率先锁定抗混叠降采样器、时间戳和边缘裁切。三路共用时基与缩放，不做通道置换、白化或随机相位重建。

每母体四个驱动各两锤。每锤使用四个连续且互不重叠的估谱窗 E，再取一个独立注入窗 I。E 与 I 以及相邻锤块间至少留 0.25 s，必要时按滤波器支撑长度或采集残振延长。在原样点域登记含滤波边缘的半开区间，逐对查重。每会话 64 块共 320 窗，净 80 s，最少另留 127 个间隔。16 会话共 5,120 个三路窗，净 **1,280 s**，含最短隔离至少 **1,788 s**，另计边缘及静置。检查突发、谱漂移和持续周期相关，保留真实非平稳性。切窗无交集不保证统计独立。

**固定暴露。** 仅生成器看到完整干净响应。以评分带内三路功率和 P、四个 E 的平均功率为标尺，每锤固定一个倍率
`a = sqrt(P(完整响应) / (10^0.5 × mean P(E)))`。零功率或非有限值停机。用 `single.scalar(a × E)` 取得逐通道 L4，完整、移除、纯背景三态共享同一 `a × I` 和谱。I 不参与估谱或定标。5 dB 是名义值，另报实际全带和目标 ±8 Hz 的 SNR，纯背景记 NA。禁止按实得 SNR 筛选样本。此操作验证实测干扰的谱形、相关性与时变影响，不能证明现场噪声强度或一锤替代两锤。

**比较与计数。** 固定 Raw、Wsingle、W-EBP、SC-Tune.s0、B11.s0。处理端只读本行 y 和估计谱，复验冻结权重、旁路与通道不变量。沿用 V5a 的双锤加权 FRF 和识别器，每母体每态每法一次联合拟合。128 × 3 × 5 = **1,920 次 pLSCF**，两门共 **3,840 次评分 LSFD**，固定根 0。已有无噪准入仅查哈希。诊断 gate 4 与主门 3 分表。

沿用 [V5a 计分](https://github.com/soft-ice-cream/DENOISE/blob/c93262d4043c42194875ba091adba1be5f1e5c1b/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/validation_runs/v5a_7efd3f78_20270101/v5a_panel.py#L146-L166)。完整态报全带 F1、目标命中率和 MAC。移除态先分配剩余真阶，再计目标 ±8 Hz 内未分配根发生率及 MAC ≥ 0.8 误报。纯背景报根数与有根比例。B11.s0 对 Raw、W-EBP 为预定对比，另列其余方法及近频、孤立分层。每簇八个母体等权，再等权合并 16 个激励与背景配对簇，种子 298021，4,000 次配对重抽，报逐项 95% 区间和删一簇范围。结论限于这些配对，不能单独估计背景与激励主效应。

## E4b　同硬件另测与跨日复测

另案沿用[外场角色设计](https://github.com/soft-ice-cream/DENOISE/blob/c93262d4043c42194875ba091adba1be5f1e5c1b/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/validation_plan_20261231/FIELD_AND_FOLLOWUP.md)。仅限新获准开发结构，同一布置每一日期独立静置、测力与响应通道背景，保留安装、增益和边界条件。用采集日志及连续能量趋势排查上锤衰减，记录异常和补测原因。每候选锤除击前短窗外，另取 4 个独立 2,048 点静置窗，最低净时长 `8192/fs` 秒，8 个候选共 `65536/fs` 秒，另留静置与隔离时间。不得用事后片段估计现场因果输入。

一对二的最低角色数为 8 参考 + 2 候选 + 1 留出。建议每日期每组 8 + 8 + 4，三件新开发结构 × 四布置 × 两方向 × 20 锤 = 480 锤，两日期 960 锤。首日冻结采集规则，次日盲复测。比较 B11 独立谱与击前谱、同锤 Raw1 和 Raw2，报告 F1、LOH、低阶损失、阻尼、MAC、相位及全流程时间。按结构汇总，日期为结构内重复，三件只作试点。无预设非劣界不判无损。

## 停止与交付

背景不足保留待采状态，只引用 V3b、V5a 和既有受控实验，分表标注证据层级。通过审批后才建独立运行目录，保留清册、切窗索引、`ambient.csv`、簇表、区间、报告与哈希，原始记录留在库外。哈希或独立性校验失败写 `HOLD.json`。全程零训练，第三件未见实物继续封存。
