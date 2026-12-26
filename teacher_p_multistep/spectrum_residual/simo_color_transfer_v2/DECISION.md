# 研究判定 · 白噪声模型如何迁移到有色噪声下的多测点锤击

[高信噪比与背景漂移验证](heterogeneous/mc_guard/RESULTS_REPORT.md) · [决定](heterogeneous/mc_guard/DECISION.md) · [可复现数据](heterogeneous/mc_guard/README.md) · [训练及断点](heterogeneous/mc_guard/HEAD_TRAINING.md)

**本轮暂缓第三件实物和等价锤数验证。** 预先冻结的保护要求中，无训练 Guard 与微调 Tune 各通过 22/33 项，Tune 的背景压力通过 34/57 项。高估背景功率 3 dB 后，30 dB 桁架的能量比 1.194，联合 F1 低于原始记录 2.32 pp。下一项建议在新的开发样本上检查新增极点与振型拒绝是否有独立锤击支持。

## 以往阶段记录

[互谱盲估与高信噪比](heterogeneous/mc_quiet/RESULTS_REPORT.md) · [模态诊断](heterogeneous/mc_quiet/MODAL_AUDIT.md) · [决策](heterogeneous/mc_quiet/DECISION.md) · [公式](heterogeneous/mc_quiet/METHODS.md) · [数据、脚本和运行](heterogeneous/mc_quiet/README.md) · [清单](heterogeneous/mc_quiet/MANIFEST.json)

**本次按新的事先约定完成未知互谱评估。高信噪比保护未通过，第三试件保持封存。** 四窗标定未通过 1/19 项，高信噪比与原生未通过 10/24 组。没有达到谱扰动训练触发条件。下一步优先分离白模型与有色头在小噪声下的改动方向和幅度。

## 第一阶段历史记录

[第一阶段报告](heterogeneous/mc_fidelity/RESULTS_REPORT.md) · [同阶诊断](heterogeneous/mc_fidelity/MECHANISM.md) · [分谱及逐布置](heterogeneous/mc_fidelity/ENDPOINTS.md) · [理论](heterogeneous/mc_fidelity/THEORY.md) · [运行与断点](heterogeneous/mc_fidelity/README.md) · [判定](heterogeneous/mc_fidelity/DECISION.md)

**暂不进入未知互谱与第三试件阶段。** A 出现一项低于 raw，B 的仿真盲辨识与留锤预测均落后 A。两者都没有在桁架上超过联合维纳。A 的仿真优势使联合停止条件没有整体触发，但仍没有合格直读候选。下一项只建议查稳定链的中断位置和未配极点的跨锤证据。

## 上一阶段的固定极点诊断

[零训练诊断](heterogeneous/pole_isolation/RESULTS_REPORT.md) · [极点替换](heterogeneous/pole_isolation/SWAPS.md) · [阻尼和振型](heterogeneous/pole_isolation/NOMINATIONS.md) · [幅相保留](heterogeneous/pole_isolation/ALL_MODES.md) · [两次噪声](heterogeneous/pole_isolation/REPEATS.md) · [决定](heterogeneous/pole_isolation/DECISION.md) · [数据](heterogeneous/pole_isolation/README.md)

**建议下一轮仅做 MC 底座轻量有色修正头的等预算对照。** 原单改衰减的联合判据未过。补充核查发现，旧头让 48/48 个仿真父的全阶跨噪声离散减小，也让 48/48 父的两次误差内积升高。需把适配底座和保护机械幅相的效果分开验证。保留 Wjoint、盲模态辨识和留锤预测，暂不整网训练，不对所有极点统一调阻尼。

## 上轮 CC 提名与联合维纳读出

[上轮报告](heterogeneous/cc_readout/RESULTS_REPORT.md) · [阻尼和单阶响应](heterogeneous/cc_readout/POLE_WIDTH.md) · [极点与振型](heterogeneous/cc_readout/ATTRIBUTION.md) · [决定](heterogeneous/cc_readout/DECISION.md) · [数据与复现](heterogeneous/cc_readout/README.md)

CC_W 未通过预先登记的联合要求。保留用于预测对照，维持原推理和验收配置。下一步建议仅在现有仿真相同配频项上，分别控制中心频率和衰减率，量化留数与单阶频响误差来自目标极点还是其余清单。保持第三试件和互谱估计实验封存。

## 上轮白模型输入头取舍与有色谱迁移

[上轮报告](heterogeneous/headchoice/RESULTS_REPORT.md) · [极点诊断](heterogeneous/headchoice/POLES.md) · [有色迁移](heterogeneous/headchoice/TRANSFER.md) · [决策 B](heterogeneous/headchoice/DECISION.md) · [运行与数据](heterogeneous/headchoice/README.md)

按事前约定走 B。停止修剪或统一缩放旧物理输入头，使用 MC 开展白到有色的迁移研究。MI 保留作框架参照，Wjoint 继续参与每次比较。CC 只通过两件实物的相对 raw 平均分筛查。下一步固定 CC 的极点，成对验证用 CC 和 Wjoint 的复频响估计留数，先区分振型收益与幅值代价。暂不训练，不改 pLSCF，不使用第三试件。

## 上轮窗效应与物理输入头

[上轮报告](heterogeneous/windowhead/RESULTS_REPORT.md) · [窗与物理头](heterogeneous/windowhead/BOUNDARY.md) · [留数与保护](heterogeneous/windowhead/READOUT.md) · [数值复核](heterogeneous/windowhead/NUMERICS.md) · [决策](heterogeneous/windowhead/DECISION.md) · [运行和数据](heterogeneous/windowhead/README.md)

M_W 保留为模态外推对照。联合 F1、弱阶留数及直接与模态预测一起报告。桁架白谱 5 dB 的负差不能由框架改善抵消。没有足够证据按末段能量或带外功率切换模型。冻结 D、DK，不继续调阈，不重训。框架原始频响的 230 次评分翻转已定位到稳定链代表极点的并列处理。下一步检查桁架物理输入头带来的额外提名。

## 上轮跨锤与第二件实物验证

[上轮报告](heterogeneous/crosshammer/RESULTS_REPORT.md) · [决定](heterogeneous/crosshammer/DECISION.md) · [白谱](heterogeneous/crosshammer/WHITE_DIAGNOSIS.md) · [弱阶增量](heterogeneous/crosshammer/SPECTRUM_DIAGNOSIS.md) · [跨锤](heterogeneous/crosshammer/CROSS_HAMMER_RESULTS.md) · [第二件实物](heterogeneous/crosshammer/FRAME_RESULTS.md) · [全部派生数据和运行记录](heterogeneous/crosshammer/README.md)

实测默认方法保持不变。同样的有色修正 M 在两件实物上结果不同。新噪声 5 dB 的[桁架](heterogeneous/crosshammer/CROSS_HAMMER_RESULTS.md)上，raw、联合经验维纳、MU、M 的有色联合 F1 分别为 34.56%、45.03%、33.62%、33.42%。跨锤判决 M+D 为 33.44%，白谱和有色组均未达到不低于 raw 的要求。[十二通道框架](heterogeneous/crosshammer/FRAME_RESULTS.md) 5 dB 有色组依次为 38.54%、49.71%、53.40%、57.09%，加 D 后为 56.21%。

白谱下逐通道主干加入物理输入头，在桁架旧三批降低 9.25 个百分点，在框架提高 4.27。固定真极点的仿真中，谱头使弱阶增量方向增益降低 11.54 个百分点，主要损失来自加性复谱项。暂不更换模型或以 D 删阶，优先核对有限窗边界影响。实物指标使用不同锤击的一致性，已知的是人工叠加噪声的互谱。没有继续训练。

## 更早的固定极点审计


[上轮结果](heterogeneous/residue/RESULTS_REPORT.md) · [上轮决策](heterogeneous/residue/DECISION.md) · [固定极点与振型](heterogeneous/residue/METHOD.md) · [同一原始响应与邻阶核验](heterogeneous/residue/REFERENCE_RESULTS.md) · [分组明细](heterogeneous/residue/DETAILS.md) · [代码及表格](heterogeneous/residue/README.md)

**上轮研究判断。** 保留仿真中的谱修正候选，实测不切换到 M。当前谱修正的得失主要通过极点选择表现，白噪声下也已有明显缺口。下一步优先检验共同极点是否能在不同原始锤击上稳定获得支持，并保留幅相与弱模态保护检查。

## 前轮三批验证


[前轮判断](heterogeneous/timing/DECISION.md) · [三批迁移分解](heterogeneous/timing/TRANSFER_AUDIT.md) · [跨批逐阶复核](heterogeneous/timing/REPEATABILITY.md) · [前置与后置](heterogeneous/timing/ORDER_RESULTS.md) · [跨锤位约束](heterogeneous/timing/DRIVE_RESULTS.md) · [短窗、真值与力峰对齐](heterogeneous/timing/RESULTS_REPORT.md) · [多测点幅相](heterogeneous/spatial/RESULTS_REPORT.md) · [辨识数值复核](heterogeneous/spatial/NUMERICAL_AUDIT.md) · [四参考频响分图](heterogeneous/timing/artifacts/clockclose/GALLERY.md)

**研究判断**　保留 M 为仿真候选，不作为实测默认。针对单一试件上新增有色噪声的三组低信噪条件，M 对同算力 MU 的实测留锤联合 F1 降低 2.75 个百分点，其中 M4 布置降低 14.83 个百分点。白噪声下 MU 相对联合经验维纳已低 18.21 个百分点。有效的模拟迁移和当前现场限制需要同时保留。

跨锤位约束作用于原始记录可改善联合分数，但加入谱修正流程后有近频损失。对极点已配对但振型不一致的重复案例，[固定共同极点比较留数](heterogeneous/residue/RESULTS_REPORT.md)已经完成。不采用对照之后再挑阈值、删除困难配置或按布置切换的规则。

## 之前的多测点与少锤试验

[多测点 EMA 加测](heterogeneous/EMA_RESULTS.md) · [驱动点 128 张分图](heterogeneous/artifacts/emagallery/GALLERY.md) · [桁架少锤](heterogeneous/FEW_HIT_RESULTS.md) · [两锤合并](heterogeneous/GLS_RESULTS.md) · [白模型偏差与噪声波动](heterogeneous/ARRAY_RISK_RESULTS.md)

## 梁板与少锤试验后的判断

**保留稠密多视角加谱修正 M，适用结论限定在已验证分布。** 48 个仿真梁板在 0、5 dB 有色噪声下，单锤联合 F1 为 79.79%，加谱头的净增量 5.24 个百分点。单锤弱召回 20.96%，近频成对找回 43.35%，驱动点倒数质量估计存在长尾。单锤稀疏旋转 S 较 M 低 3.34 个百分点。另一批独立结构说明共源有色噪声下的复频响风险下降主要来自减小输出波动，原白模型也存在可测偏差。二者均不能证明得到了精确的有色 Score。

同一 IPPT 桁架上四参考两锤联合 F1 从 MU 的 33.03% 到 M 的 30.28%，主要损失来自同时配到的模态跨过 MAC 门槛。新噪声下测试先将两锤合并再恢复，M 的普通 H1 版本优于逐锤去噪，但仍落后于同条件的联合经验维纳。不能仅用频响误差或仿真排名挑实测算法。

本阶段提出的多测点复响应比例检验已在[空间对照](heterogeneous/spatial/RESULTS_REPORT.md)完成。没有用本批测试选新权重。下文记录先前实验的独立判定。

## 此前少通道证据

**结论**　低信噪比下，在观测噪声互谱已知或具备独立同步底噪标定时，保留逐方向谱修正 M。其在三个彼此不同的仿真面板上均比同等白模型调用量的对照有更高的联合 F1。不要把与维纳固定平均或单锤自动选比例作为默认替代。下一步的主要障碍是弱模态仍大量漏检以及某些真实试件的多报。现有结果不能证明获得了精确的有色 Score，也无法直接给出未标定现场噪声下的收益。

[进展简报](PROGRESS.md) · [完整入口](README.md) · [七组小表](heterogeneous/artifacts/releasecheck/comparisons.csv) · [链路核查](RUNS.md)

![主候选相对同白模型开销和联合经验维纳的逐组差异](heterogeneous/artifacts/splitstats/replication.png)

## 1　选择的依据

1. 看实际任务。同一锤的多点同步加速度和力构成复 FRF。主指标要求配频并且振型 MAC ≥0.80。仿真和原始模型参数配对，实测和未进入去噪器的其他锤击配对。0、5 dB 都按受力支持频带和整组通道的期望功率定义。
2. 按白模型调用量配对。先让白模型按四套测点坐标和两个正负号估计，得到 MU。M 只多用相应方向的谱修正。每通道每窗两组均使用 8 个单通道白模型样本，不把坐标组合带来的收益算到谱形上。对原生 2048 点窗 C 路加速度，M 每锤用 8C 份白模型样本和原有谱头，另有线性代数与 FFT 成本。部署方式见[推理接口](heterogeneous/README.md)。没有足够的同步底噪时，不应直接从衰减尾部假定得到纯噪声。
3. 模型来源。[P1](../../../teacher_p/manifest.json) 是 C 第 400 步 EMA 加物理输入头与物理字典合成头，后两个各经过 768 步。三套 [BS 谱头](../train_v2/PROTOCOL.md) 来自同一历史训练，各 5707 参数，不同初始化、同一批仿真有色监督，共 512 步，训练流见过 6144 条。M 对三者输出取均值。本轮只调用这些已有参数。精确平谱使修正门控归零，M 和 MU 的白噪声结果逐值相同是预期行为，不能验证白 Score 正确，也不保证从有限静段估计的白谱完全平坦。
4. 保留传统方法。实验中的 Wjoint 仅从观测估计局部空间信号功率，使用已知或独立估计的噪声互谱。它并不知道真实干净分布，用它作对照可以分清“知道噪声谱”与“额外使用白网络”的作用。未知真实信号协方差时，不能把它称为最优线性真值。

## 2　现有证据能说明什么

- [同谱主试验](RESULTS_REPORT.md)中，传感器采用相同谱形。固定的坐标和极性变换组合能提高已训练模型的模态表现。对 768 个未参与选择的父结构，相比具有相同白模型调用量的对照，联合 F1 增加 1.11 个百分点，95% 配对区间 [0.54, 1.69]。
- [通道异谱检验](heterogeneous/RESULTS_REPORT.md)包括两种真实传感器的功率谱形、随机带峰谷的谱和带传播相位的共源。另 768 个结构上，已知谱 M 对 MU 的联合增量为 2.77 [2.28, 3.27] 个百分点，用 8 段独立同律底噪估计时为 2.71 [2.23, 3.20]。同一次有色输入上，M 也比共享平均谱高 0.56 [0.26, 0.86]，说明按方向传播有额外价值。只去除互谱在共源条件的影响还未分清，M 对 Gdiag 的差为 0.51 [−0.06, 1.08]。
- [观测信息分析](heterogeneous/MECHANISM.md)显示，Y 的联合指标保住了白模型的净收益，弱配频净收益却低了 2.99 个百分点。对同一有色输入，谱适配把弱召回从 23.73% 提高到 31.27%，仍有多数未命中。即便两种噪声中幅度信息相近，弱模态净增益差仍为 −5.94 [−7.27, −4.63] 个百分点。真实频率、阻尼和模态方向未输入网络或辨识器。
- [真实振动数据](FIELD.md)的 ETH 16 锤和 [IPPT 附加质量](heterogeneous/TRUSS_RESULTS.md)72 锤上，加入谱修正后的整体点估计更高。但 IPPT 中白色时网络本身就落后于 Wjoint。该试件有色时 M 报了更多与参考频率及振型都匹配的模态，也多报了大量其他极点，联合指标仍落后于 Wjoint。实测加噪只控制新增扰动，原记录未知底噪、重复冲击变化和参照辨识误差都存在。重复用同一试件不能替代新试件确认。

## 3　为什么不能直接把白 Score 乘上协方差

对给定的高斯噪声协方差 K，有 $\mathbb E[X\mid Y,K]=Y+K\nabla_Y\log p(Y\mid K)$。K 同时改变观测边缘分布。即使白 Score 精确，在一般机械先验上，把白模型对应的梯度直接代入也没有保真保证。M 精确传播的是每个线性测点组合的**噪声功率**，非线性恢复仍然是近似的。[理论推导与失效对照](EVIDENCE.md)

三测点 36 状态的[解析混合控制](heterogeneous/MECHANISM.md)对同一先验换掉白入口。现有白模型的有色加权误差 0.07751，加入谱适配后 0.02831。换成精确逐方向白条件均值时，不加适配为 0.00140，沿用同一个谱头反而为 0.01410。误差向量存在负交叉项。真实桁架的[已知白扰动检验](heterogeneous/TRUSS_RESULTS.md)还发现白模型的残差可以被同路维纳方向部分预测。因此，白模型在某些输入上有偏差，现有谱头会补偿它。换白模型后要重新验证，不能将这一头当作通用白到有色的转换。不能把任何一项的平方比解释成训练不足占比。


## 4　能重复的收益与不可推断的结论

| 仿真，所有有色组等权 | MU→M 联合 F1 | 配对增量 pp，95% | MU→M 弱配频召回 | M 相对多路经验维纳，联合 F1 pp |
|:---|---:|---:|---:|---:|
| [Y，768 父](heterogeneous/RESULTS_REPORT.md) | 76.30%→79.07% | +2.77 [2.28, 3.27] | 23.73%→31.27% | +14.81 |
| [K，512 父](heterogeneous/FUSION_RESULTS.md) | 76.56%→78.95% | +2.38 [1.82, 2.95] | 24.00%→31.82% | +14.65 |
| [V，384 父](heterogeneous/SPLIT_RESULTS.md) | 77.26%→79.68% | +2.42 [1.68, 3.18] | 27.00%→33.74% | +14.41 |

三批合计 1664 个不同仿真父结构。K 和 V 分别用于冻结后的两种融合对照，M 的推理保持不变。未把三份区间合成更窄的区间。全部与各自的原始记录、维纳和同等白模型计算对照比较。V 的低信噪比收益较大，有色 0 dB 的 M−MU 为 +3.19 [2.06, 4.33] 个百分点，5 dB 为 +1.65 [0.81, 2.50]。同时在两种传感器谱形的 Mx 组出现每百锤多报约 4.7 个极点的代价。

[更严格的局部信息配对](heterogeneous/PRECISION_RESULTS.md)将目标模态的幅度、频率和对数衰减信息差都限制到 0.5 dB 内。Y、K 的有色弱配频召回相对原始输入的净增量仍比白噪声各少 3.40 和 5.67 个百分点。有色输入本身的检测难度会随频带改变，三个标量无法完全控制它。即便局部信息相近，未知阶数、跨模态歧义和共同极点读出仍在。没有实验能把差额全部归到白 Score 学习或全部归到有色迁移。

## 5　为什么不统一改成维纳融合

- 固定各半在 IPPT 的第二轮扰动上把 M 的联合 F1 从 41.95% 提至 46.36%，但在仿真 K 从 78.95% 降到 75.14%。仿真中 M 的配频机会损失 1099、增加 113。振型通过比例的提高未能补偿。计入参考和报告总数的不同口径仍是同样的方向。
- [只用一锤估比例](heterogeneous/SPLIT_RESULTS.md)使 V 从 79.68% 到 79.91%，配对差 +0.22 [−0.08, 0.54] 个百分点。弱召回差 −0.02 [−0.34, 0.32] 个百分点，复 FRF 误差增加 0.00134，且模型计算量增至三倍。IPPT 的第三轮扰动则从 M 的 43.33% 到 47.20%，超过经验维纳的 45.48%。仿真与该试件上的增量不一致。按事前联合判据，**未通过替换条件**。
- 即使每条都拿到参考答案，在 M 与维纳的连线上挑最小的多点复 FRF 误差，V 相对 M 的平方风险均值最多改善 1.26%。桁架以同锤加噪前记录为参照可改善 22.88%，实际自动融合改善 22.09%。这个界只针对这两种输出、给定频带和这一种连续误差。它不约束模态识别上限，也不能证明统一最优参数。
- [固定输入敏感性](heterogeneous/AUXILIARY_RESULTS.md)在四个仿真结构和桁架六锤上重新抽了 16 对辅助扰动。单锤复频响相对波动中位数分别为 1.24% 和 2.43%。即使在数值分解中扣掉种子内波动，仍只有 7/24 个仿真条件的同锤连续风险低于 M。没有改动真实计分。

## 6　早期提出的后续优先级

先保留 M 与多路经验维纳作为两个独立基线。在另一种多测点试件上，用同一参考匹配和噪声标定分开测未配报告与弱模态漏失，优先检验白模型能否适应不同的采样带宽与结构密度。相同数字长度不代表相同物理频带。对 IPPT 的 0.25 秒窗和仿真的 4 秒窗，观测频带与频率容差折合的频格数也不同。当前不能把试件差异归到单一因素。没有证据支持从头重训、把谱头直接嫁接给任意其他模型，或继续围绕同一个试件搜融合参数。
