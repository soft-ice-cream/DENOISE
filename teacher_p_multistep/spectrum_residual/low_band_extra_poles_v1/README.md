# 10–20 Hz 多报复核与频段交换

[结果](RESULTS_REPORT.md) · [预先确定的方案](PROTOCOL.md) · [结论](DECISION.md) · [前序采样试验](../low_frequency_calibration_v1/RESULTS_REPORT.md)

## 固定来源与流程

- 数据来自 [833026b](https://github.com/soft-ice-cream/DENOISE/tree/833026b98070a443fbb0d164e542179a6af381ec/teacher_p_multistep/spectrum_residual/low_frequency_calibration_v1)。上轮用的是四层 128 个仿真父结构，覆盖 1–2 模态、3–6 分离、3–6 近频和 7–10 多模态。每父在水滴谱 D、大传感器谱 L 下各两份独立高斯噪声复本。模拟单通道加速度 512 Hz、2048 点，全局归一化与锤击力谱均沿用归档。此板已经用于提出问题，本轮是事后诊断。
- [replay.py](replay.py) 核验前序汇总清单、每组数据与评分清单及其文件 SHA-256，核对 FP32 干净输入、记录号、原四方法已报告极点和匹配、F1 及有效复 FRF 误差。网络前向、轨迹生成和训练更新均为零。
- [原 R00](../frozen_audit_v1/modal.py) 在有效复 FRF 上做单通道稳定极点辨识。沿用盲筛与固定触发线。先全频带 ±1 Hz 一对一匹配合格真模态，再按报告极点频率划分 [10,20) Hz 与其余有效线。弱模态指单个模态的孤立频响峰值不超过最大单模态峰值的 20%。真模态只进入评分与归因。
- P1 是单步输出，OO 是原采样，CC 是漂移与读出都校准的采样。上轮已证明只改读出不影响辨识频带，故重放 CC 用它原有的 R00 读出源 CO，先检查两者有效复 FRF 差值。此处不重放扩散路径。
- [aggregate.py](aggregate.py) 按每条观测的原始极点账本核算。层内按父结构配对重抽 10000 次，种子 271608。每父在指定谱上先平均两个复本，合并时 D、L 等权。95% 区间是逐项百分位区间，不含训练种子和测量谱估计的不确定性。

## F1 的精确分解

令 $T$ 为一条记录的合格真模态数，$H$ 为命中数，$E$ 为多报数，$D=T+H+E$。则 $F_1=2H/D$。前后方法用 0 和 1 标记，差取后减前。通分消去交叉项后有

$$
\Delta F_1 =
\frac{(2T+E_0+E_1)(\Delta H_{\rm weak}+\Delta H_{\rm strong})
-(H_0+H_1)(\Delta E_{10-20}+\Delta E_{\rm rest})}{D_0D_1}.
$$

该式使两个方向的替换对称。先在单条上算四项，再按父平均。总差包含低带与其余频带的相互抵消，不能用净新增多报占比估算 F1 损失占比。低阶结构的少数多报可以有较大影响。近频双命中与上述项重叠，不能再加一次。

保持匹配表不动时，单独移除所有低带多报对应 $2H/(D-E_{10-20})$，是借助真值且只允许去除该带多报的上限。若直接忽略该带全部报告，还要从分子扣除该带命中数的两倍并从分母扣除所有该带报告。两者均不重新配对，不代表有可用的盲筛规则。

## 极点事件

- 两种方法的已报告极点在全带内按 ±1 Hz 进行一对一关联，先最大化匹配数量，再最小化频差。未关联为出现或消失。关联中区分仍为多报、命中转多报、多报转命中、跨 20 Hz 迁移。仅是频率近邻诊断，同一物理模态可能换位。
- 每个多报寻找最近的真实阻尼频率。距所有真值超过 3 Hz 为孤立，最近真值不合格单列。±1 Hz 内已被其他极点匹配为重复。距离在 (1,3] Hz，最近真值另有命中为邻峰附加，未命中为疑似偏移。并列时选真值原始索引最小者，另标附近多个真值。3 Hz 取自上轮峰周定义。距离大不能排除宽峰泄漏或全带拟合间接影响。
- 同父同谱两份噪声复本在低带多报之间做 ±1 Hz 一对一匹配。另用同结构层其余 31 父各自的复本 1 替换原复本 1，计算配对数量均值，保留常见频率聚集的影响。这个参照没有匹配信号难度，不是概率或显著性检验。
- 复频响误差的局部比较使用已报告多报频率 ±1 Hz 内的有效复谱线。该窗口由输出事后确定，不能用作盲测收益。

## 双向交换

第一位代表 [10,20) Hz 的复频响来源，第二位代表其余有效频段。P 为 P1，C 为 CC。PP、CC 对应原始端点，CP、PC 交换完整复数谱线。另行使用余弦过渡，19 Hz 以下权重 1，21 Hz 以上权重 0，中间平滑变化。两种交换均在原有效力谱与相同辨识器下重新求极点。每条 6 次，共 3072 次辨识。

对任一输出指标 $M$，低带效应为 $[(M_{CP}-M_{PP})+(M_{CC}-M_{PC})]/2$，其余频带效应为 $[(M_{PC}-M_{PP})+(M_{CC}-M_{CP})]/2$。两项精确加回 $M_{CC}-M_{PP}$。另记交互 $M_{CC}-M_{CP}-M_{PC}+M_{PP}$。该分解评价更换输入频段后整个辨识器的响应，与固定命中表的 F1 分解回答不同问题。拼接频响未必满足同一物理系统的约束，不作为新去噪器。

## 复现与数据

在 GitHub Actions 的独立干净检出中运行 Python 3.11、NumPy 2.2.6、SciPy 1.15.3 与 Matplotlib 3.10.3。先执行[复频响重放](../../../.github/workflows/audit-spectrum-lb1-swap.yml)，再执行[汇总](../../../.github/workflows/audit-spectrum-lb1-summary.yml)。已交付目录拒绝覆盖。复现可从独立分支的无本轮输出检出开始，保留前序归档。源文件和输出校验见[清单](artifacts/summary/OK.json)。

- [记录](artifacts/summary/records.csv) · [多报逐极点](artifacts/summary/extras.csv) · [方法间关联](artifacts/summary/links.csv) · [复本比较](artifacts/summary/replicas.csv)
- [逐条分解](artifacts/summary/decomposition.csv) · [贡献与区间](artifacts/summary/contributions.csv) · [原始及辅助上限](artifacts/summary/means.csv) · [分层](artifacts/summary/strata.csv)
- [频率分布](artifacts/summary/hist.csv) · [多报附近的误差](artifacts/summary/local.csv) · [交换汇总](artifacts/summary/swaps.csv) · [两频段贡献](artifacts/summary/blocks.csv)
- 交换后的记录和极点见 [D0](artifacts/D0)、[D1](artifacts/D1)、[L0](artifacts/L0)、[L1](artifacts/L1)。[重放运行](https://github.com/soft-ice-cream/DENOISE/actions/runs/51285968657) · [汇总运行](https://github.com/soft-ice-cream/DENOISE/actions/runs/51286817688)

## 补充核算

[followup.py](followup.py) 在看到频率聚集后，复用已保存的真值配对事件，计算跨 20 Hz 的命中变化、PC 相对 PP 和 CC 的区间，并描述 12–14 Hz 的功率。功率按各频点复 FRF 误差乘锤击力谱，取模平方除以 2048，等于归一化响应的单位正交 DFT 误差功率。谱比以原协方差特征值为分母。新增辨识次数为零。原分片的事件与校验保持不变。

[运行](https://github.com/soft-ice-cream/DENOISE/actions/runs/51287467453) · [工作流](../../../.github/workflows/audit-spectrum-lb1-followup.yml) · [逐记录](artifacts/followup/metrics.csv) · [按谱汇总](artifacts/followup/stats.csv) · [配对差](artifacts/followup/pairs.csv) · [逐频点功率](artifacts/followup/spectrum.csv) · [探索分区](artifacts/followup/spectrum_summary.csv) · [校验](artifacts/followup/OK.json)
