# 白噪声模型向有色噪声迁移 · 多测点锤击

[高信噪比与背景漂移验证](heterogeneous/mc_guard/RESULTS_REPORT.md) · [决定](heterogeneous/mc_guard/DECISION.md) · [可复现数据](heterogeneous/mc_guard/README.md) · [训练及断点](heterogeneous/mc_guard/HEAD_TRAINING.md)

**本轮完成了对照、两套轻量有色修正头的微调和背景标定压力测试。** 30 dB 桁架的带内误差能量比由 2.337 降至 1.015，联合 F1 仍比原始记录低 2.35 个百分点。保留既有模型和研究权重，暂不默认启用。

## 以往阶段记录

[互谱盲估与高信噪比](heterogeneous/mc_quiet/RESULTS_REPORT.md) · [模态诊断](heterogeneous/mc_quiet/MODAL_AUDIT.md) · [决策](heterogeneous/mc_quiet/DECISION.md) · [公式](heterogeneous/mc_quiet/METHODS.md) · [数据、脚本和运行](heterogeneous/mc_quiet/README.md) · [清单](heterogeneous/mc_quiet/MANIFEST.json)

**第二阶段已完成，保留 A 为低信噪比候选。** 独立安静段四窗估谱，多测点联合 F1 在 5 dB 仿真、桁架、框架分别为 84.48%、35.16%、58.45%。A 在桁架和框架的 30 dB 带内误差大于直接使用原始记录，没有切换默认算法。

## 第一阶段历史记录

[第一阶段报告](heterogeneous/mc_fidelity/RESULTS_REPORT.md) · [同阶诊断](heterogeneous/mc_fidelity/MECHANISM.md) · [分谱及逐布置](heterogeneous/mc_fidelity/ENDPOINTS.md) · [理论](heterogeneous/mc_fidelity/THEORY.md) · [运行与断点](heterogeneous/mc_fidelity/README.md) · [判定](heterogeneous/mc_fidelity/DECISION.md)

**轻量有色修正头已完成双种子配对训练。** 5 dB 独立新仿真上，响应损失 A 的联合 F1 为 84.56%，联合维纳为 82.84%。保幅项 B 提高已知极点下的幅值投影，但盲 F1 为 80.91%。两臂在框架上超过联合维纳，在桁架上落后。没有切换默认模型。

## 上一阶段的固定极点诊断

[零训练诊断](heterogeneous/pole_isolation/RESULTS_REPORT.md) · [极点替换](heterogeneous/pole_isolation/SWAPS.md) · [阻尼和振型](heterogeneous/pole_isolation/NOMINATIONS.md) · [幅相保留](heterogeneous/pole_isolation/ALL_MODES.md) · [两次噪声](heterogeneous/pole_isolation/REPEATS.md) · [决定](heterogeneous/pole_isolation/DECISION.md) · [数据](heterogeneous/pole_isolation/README.md)

**已完成频率、衰减和有色修正的分离核查。** 5 dB 下只纠正目标衰减率，两次抽样都改善已找到弱阶的单阶复响应，但 CC 自身的留数幅差均值反而升高。固定全真极点时，旧有色修正使弱阶沿真响应方向的平均保留从 70.87% 降到 62.37%。值得继续验证 MC 专用轻量修正头能否同时保住幅相和降噪收益。未做训练或更换推理。

## 上轮 CC 提名与联合维纳读出

[上轮报告](heterogeneous/cc_readout/RESULTS_REPORT.md) · [阻尼和单阶响应](heterogeneous/cc_readout/POLE_WIDTH.md) · [极点与振型](heterogeneous/cc_readout/ATTRIBUTION.md) · [决定](heterogeneous/cc_readout/DECISION.md) · [数据与复现](heterogeneous/cc_readout/README.md)

在两件多测点实物与 48 个仿真结构上完成 CC 与联合维纳的交叉辨识。5 dB 下，固定 CC 极点、改用联合维纳读出能改善留出锤预测，却让两件实物的自由留数幅差都变大。仿真真弱阶没有新增命中，含漏配幅差增加 8.88 个百分点。已配频弱阶的估计阻尼普遍偏高，需分开看留数和单阶频响。暂不采用 CC_W 或重训修正头。

## 上轮白模型输入头取舍与有色谱迁移

[上轮报告](heterogeneous/headchoice/RESULTS_REPORT.md) · [极点诊断](heterogeneous/headchoice/POLES.md) · [有色迁移](heterogeneous/headchoice/TRANSFER.md) · [决策 B](heterogeneous/headchoice/DECISION.md) · [运行与数据](heterogeneous/headchoice/README.md)

本轮用两件实物和 48 个仿真父区分了输入支路的作用。旧物理输入头增量减半只通过了开发筛选，换噪声后在桁架低于直接辨识 2.73 个百分点。转向白主干 MC。保留现有有色修正直接作用在 MC 上的方案 CC 做下一轮复查。已知互谱 5 dB 下，CC 相对 MC 的联合 F1 在桁架和框架提高 5.29、4.38 个百分点，同时两件试件的固定极点幅差变大。尚未改变部署配置。

## 上轮窗效应与物理输入头

[上轮报告](heterogeneous/windowhead/RESULTS_REPORT.md) · [窗与物理头](heterogeneous/windowhead/BOUNDARY.md) · [留数与保护](heterogeneous/windowhead/READOUT.md) · [数值复核](heterogeneous/windowhead/NUMERICS.md) · [决策](heterogeneous/windowhead/DECISION.md) · [运行和数据](heterogeneous/windowhead/README.md)

在 0/5 dB 多测点锤击上，固定 M 的极点并用联合维纳频响重拟合留数，能更好地预测另一锤。新 48 个仿真父的有色模态预测误差由 0.2144 降到 0.1748，但真实弱阶联合命中从 28/48 变成 25/48。5 dB 桁架白谱仍比直接辨识低 4.57 个百分点。当前保留主干 MC 和联合维纳 Wjoint 双基准，停止跨锤 D 筛查，不改默认流程。

## 上轮跨锤与第二件实物验证

[上轮报告](heterogeneous/crosshammer/RESULTS_REPORT.md) · [决定](heterogeneous/crosshammer/DECISION.md) · [白谱](heterogeneous/crosshammer/WHITE_DIAGNOSIS.md) · [弱阶增量](heterogeneous/crosshammer/SPECTRUM_DIAGNOSIS.md) · [跨锤](heterogeneous/crosshammer/CROSS_HAMMER_RESULTS.md) · [第二件实物](heterogeneous/crosshammer/FRAME_RESULTS.md) · [全部派生数据和运行记录](heterogeneous/crosshammer/README.md)

同样的有色修正 M 在两件实物上结果不同。新噪声 5 dB 的[桁架](heterogeneous/crosshammer/CROSS_HAMMER_RESULTS.md)上，raw、联合经验维纳、MU、M 的有色联合 F1 分别为 34.56%、45.03%、33.62%、33.42%。跨锤判决 M+D 为 33.44%，白谱和有色组均未达到不低于 raw 的要求。[十二通道框架](heterogeneous/crosshammer/FRAME_RESULTS.md) 5 dB 有色组依次为 38.54%、49.71%、53.40%、57.09%，加 D 后为 56.21%。

白谱下逐通道主干加入物理输入头，在桁架旧三批降低 9.25 个百分点，在框架提高 4.27。固定真极点的仿真中，谱头使弱阶增量方向增益降低 11.54 个百分点，主要损失来自加性复谱项。暂不更换模型或以 D 删阶，优先核对有限窗边界影响。实物指标使用不同锤击的一致性，已知的是人工叠加噪声的互谱。没有继续训练。

## 更早的固定极点审计


[上轮结果](heterogeneous/residue/RESULTS_REPORT.md) · [上轮决策](heterogeneous/residue/DECISION.md) · [固定极点与振型](heterogeneous/residue/METHOD.md) · [同一原始响应与邻阶核验](heterogeneous/residue/REFERENCE_RESULTS.md) · [分组明细](heterogeneous/residue/DETAILS.md) · [代码及表格](heterogeneous/residue/README.md)

**冻结极点后的结果。** 谱修正 M 相对同一白模型 MU 的有色组联合 F1 在仿真提高 5.32 个百分点，在同一实测桁架加噪后下降 2.75 个百分点。将两张极点表交叉用于两组频响，单是换表就分别贡献 +5.34 和 −3.08 个百分点。固定真极点后，仿真弱模态幅值还存在额外损失。下文的三批自由选阶数值作为对照保留。

## 前轮三批验证


[前轮判断](heterogeneous/timing/DECISION.md) · [三批迁移分解](heterogeneous/timing/TRANSFER_AUDIT.md) · [跨批逐阶复核](heterogeneous/timing/REPEATABILITY.md) · [前置与后置](heterogeneous/timing/ORDER_RESULTS.md) · [跨锤位约束](heterogeneous/timing/DRIVE_RESULTS.md) · [短窗、真值与力峰对齐](heterogeneous/timing/RESULTS_REPORT.md) · [多测点幅相](heterogeneous/spatial/RESULTS_REPORT.md) · [辨识数值复核](heterogeneous/spatial/NUMERICAL_AUDIT.md) · [四参考频响分图](heterogeneous/timing/artifacts/clockclose/GALLERY.md)

**三批结果**　白模型加谱修正 M 在低信噪仿真中有用。实际桁架加噪时，白模型的起点和振型稳定性需要先核查。以下为三批同一方案、四锤位、三路同步加速度的联合 F1，0 和 5 dB 等权。四个方法都按两次锤击估计 H1，用相同的四参考 pLSCF 识别，再做频率与复振型匹配。

| 对照 | 直接辨识 | 联合经验维纳 | 白模型 MU | 谱修正 M |
|:--|--:|--:|--:|--:|
| 144 个仿真结构，白 | 68.96% | 82.44% | 86.27% | 86.27% |
| 144 个仿真结构，有色 | 65.73% | 80.47% | 76.47% | 81.79% |
| 同一实测桁架留锤，白 | 31.91% | 44.83% | 26.62% | 26.62% |
| 同一实测桁架留锤，有色 | 25.60% | 40.59% | 30.85% | 28.09% |

仿真按已知模态计分。桁架是同一副试件上有控制地叠加扰动，用第三次锤击的原记录作参照，只能量化重复性。已知的是新增噪声互谱。未更新网络，未修改历史阈值。

![实测力驱动仿真和实测桁架相对联合经验维纳的差距](heterogeneous/timing/artifacts/clockaudit/gap.png)

## 之前的多测点与少锤试验

[多测点 EMA 加测](heterogeneous/EMA_RESULTS.md) · [驱动点 128 张分图](heterogeneous/artifacts/emagallery/GALLERY.md) · [桁架少锤](heterogeneous/FEW_HIT_RESULTS.md) · [两锤合并](heterogeneous/GLS_RESULTS.md) · [白模型偏差与噪声波动](heterogeneous/ARRAY_RISK_RESULTS.md)

**前批验证。** 48 个低信噪比仿真梁板中，单锤联合 F1 从直接辨识的 43.38% 提高到白模型 MU 的 74.56%，加入频谱修正 M 后达到 79.79%。按结构配对，M 相对 MU 的差为 +5.24 个百分点，95% 区间为 +4.36 至 +6.12 个百分点。实测桁架加噪后，四参考联合辨识的单锤 M 为 30.52%，MU 为 30.83%，联合经验维纳为 36.76%。这项试验以另一锤为参照，未获得真实模态参数。

![有色噪声下的四阶梁和十一阶板](heterogeneous/artifacts/emaresults/array.png)

## 前期少通道验证

**要回答的问题**是同一锤击的多测点加速度加上 0、5 dB 的噪声后，把功率谱和互谱信息交给现有的白噪声模型，能否多保留真实的共同极点和振型。主指标用频率和振型同时匹配的 F1。识别器读取的是相应锤击力与多路去噪时程形成的复 FRF。仿真用机械模型的已知模态，实测看和其他锤击的一致性，两个口径不合并。

**当前保留的方案**是 [M](heterogeneous/README.md)。它复用冻结的白模型 P1 和已有 BS 谱修正头。先将测点按正交坐标重新组合，对每条组合波形计算它实际对应的噪声谱，在正负两种极性下分别恢复，再换回传感器坐标平均。每通道每窗使用 8 个白模型样本等价量。已知噪声互谱可直接调用。能另录底噪时也提供 eM 接口。若只做一次白模型前向，BS 是低计算量对照。

| 已冻结检验 | 等白模型计算对照 | 加谱修正 | 增量 |
|:---|---:|---:|---:|
| 同谱、768 个新结构 | 77.10% | 78.21% | +1.11 个百分点 |
| 各路异谱、另外 768 个新结构 | 76.30% | 79.07% | +2.77 个百分点 |
| 后一批，改用独立静段估谱 | 76.33% | 79.04% | +2.71 个百分点 |
| 各路异谱、另 512 个结构 | 76.56% | 78.95% | +2.38 个百分点 |
| 各路异谱、另 384 个结构 | 77.26% | 79.68% | +2.42 个百分点 |
| ETH 全长，三种附加有色噪声，16 锤 | 53.27% | 57.79% | +4.52 个百分点 |

对照已包含坐标平均和极性处理，比较中仅切换谱校正。实测的原始信号已有未知噪声，评价的是额外注入扰动后的复现性。不能把点估计当作跨所有结构的保证。在 IPPT 试件上，白模型本身有明显偏差，加入谱修正后仍出现比经验维纳多报极点的情况。

![低信噪比多测点，七组分别计算的对照](heterogeneous/artifacts/splitstats/replication.png)

[一页进展简报](PROGRESS.md) · [早期融合结果](heterogeneous/SPLIT_RESULTS.md) · [方法结论](DECISION.md)

**局限。** 白入口是含物理头的 P1，有色谱头此前已经用仿真有色噪声训练。本轮没有新增训练。联合 F1 的改进不意味着已得到精确有色 Score。低信噪比时，三个面板的弱模态配频召回仍只有约三分之一。IPPT 上自动融合有效果，未通过仿真中替换 M 的事前判据。

## 按问题查资料

| 需要了解的内容 | 直接入口 |
|:---|:---|
| 当前应保留哪些改进，哪几项仍不可靠 | [研究判定](DECISION.md) |
| 方法选择、同谱确认、误报与压力测试 | [主体结果](RESULTS_REPORT.md) |
| 通道异谱、共源、独立静段标定 | [异谱完整结果](heterogeneous/RESULTS_REPORT.md) · [使用示例](heterogeneous/README.md) |
| 使用白 Score 所需的假设、精确小分布对照、图像去噪方法的改造 | [数学与失败归因](EVIDENCE.md) |
| 白模型本身的偏差与每个弱模态受到的实际干扰 | [解析替换和信息分层](heterogeneous/MECHANISM.md) |
| 桁架复验和固定等权融合能否弥补差距 | [附加质量](heterogeneous/TRUSS_RESULTS.md) · [固定融合](heterogeneous/FUSION_RESULTS.md) |
| 幅度、频率、衰减局部信息相近的记录 | [弱模态剩余差距](heterogeneous/PRECISION_RESULTS.md) |
| 用单锤观测自动决定维纳权重 | [预登记与理论](heterogeneous/SPLIT.md) · [新 384 父与 IPPT](heterogeneous/SPLIT_RESULTS.md) · [随机性复核](heterogeneous/AUXILIARY_RESULTS.md) |
| ETH、IPPT 原桁架和 MANDI | [真实试件](FIELD.md) |
| 原始、各路去噪及参考复频响分图 | [各路异谱、含延迟共源](heterogeneous/artifacts/readable/GALLERY.md) · [同谱冻结案例](artifacts/gbfig/GALLERY.md) · [首轮案例](artifacts/gallery/GALLERY.md) |
| 复现目录、运行编号、权重身份 | [运行记录](RUNS.md) · [白模型文件清单](../../../teacher_p/manifest.json) |
| 全部同谱确认结构、估计差、噪声条件 | [结构](artifacts/gbstats/parents.json) · [统计](artifacts/gbstats/paired.csv) · [信噪比](artifacts/audit/noise.csv) |
| 全部异谱确认数据 | [逐父](heterogeneous/artifacts/mixstats/paired_parents.csv) · [组间对照](heterogeneous/artifacts/mixstats/contrasts.csv) · [逐组归档](heterogeneous/artifacts/) |

## 早期复现范围

[最终核验](heterogeneous/artifacts/releasecheck/audit.json) · [七组简表](heterogeneous/artifacts/releasecheck/scores.csv) · [七组差值](heterogeneous/artifacts/releasecheck/comparisons.csv) · [核算脚本](heterogeneous/release_check.py)

仿真开发 192 个机械父结构、首次检验 512 个、同谱再确认 768 个、异谱检验 768 个、固定融合另用 512 个、单锤自适应另用 384 个，早期共 3136 个。每阶段都固定了读出方法与允许的用途。额外同谱压力试验使用其中的 192 个父结构，不再计作新父。解析高斯混合控制、实测加噪和试件内重复均不计入该数。无训练更新，原有模型、权重和历史交付均保留。

[同谱设计](GB_CONFIRM.md) · [不同测点不同谱](heterogeneous/PROTOCOL.md) · [原生全长](heterogeneous/ETH.md) · [图像方法启发的测点变换](ORIENTATION.md)
