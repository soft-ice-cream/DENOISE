# 白噪声模型迁移到低信噪比多测点有色噪声 · 进展简报

[高信噪比与背景漂移验证](heterogeneous/mc_guard/RESULTS_REPORT.md) · [决定](heterogeneous/mc_guard/DECISION.md) · [可复现数据](heterogeneous/mc_guard/README.md) · [训练及断点](heterogeneous/mc_guard/HEAD_TRAINING.md)

**mc_guard**　在 96 个仿真父结构、两个实物的相同布置上，完成三阶段共 1,145,568 条逐折评分。白模型冻结，颜色头从种子 294101、294102 各续训 512 步。5 dB 四窗的仿真弱阶召回较联合维纳高 24.52 pp，框架联合 F1 高 12.84 pp，桁架低 9.44 pp。已核算配频、振型拒绝和额外提名的贡献。

## 以往阶段记录

[互谱盲估与高信噪比](heterogeneous/mc_quiet/RESULTS_REPORT.md) · [模态诊断](heterogeneous/mc_quiet/MODAL_AUDIT.md) · [决策](heterogeneous/mc_quiet/DECISION.md) · [公式](heterogeneous/mc_quiet/METHODS.md) · [数据、脚本和运行](heterogeneous/mc_quiet/README.md) · [清单](heterogeneous/mc_quiet/MANIFEST.json)

**第二阶段已汇总 96 个仿真父、同一桁架的 6 个布置和同一框架的 16 组记录。** 5 dB 四窗标定，仿真弱阶召回 A 58.81%、联合维纳 33.81%。桁架已知谱收紧到四级可提高 F1，但留锤预测误差增加。安静段模拟和原生框架预触发结果分开报告。

## 第一阶段历史记录

[第一阶段报告](heterogeneous/mc_fidelity/RESULTS_REPORT.md) · [同阶诊断](heterogeneous/mc_fidelity/MECHANISM.md) · [分谱及逐布置](heterogeneous/mc_fidelity/ENDPOINTS.md) · [理论](heterogeneous/mc_fidelity/THEORY.md) · [运行与断点](heterogeneous/mc_fidelity/README.md) · [判定](heterogeneous/mc_fidelity/DECISION.md)

**新仿真与两件实物已完成配对评估。** 两个随机种子各 512 步，A、B 共 2,048 次更新，白模型冻结。新仿真 96 父中 B 相对 A 的保幅与正交离散同时增加。A 通过而 B 漏掉的 82 次弱阶判定中，69 次未形成足够长的稳定链，其中 50 次固定极点投影反而更准。保留全部有利与不利结果。

## 上一阶段的固定极点诊断

[零训练诊断](heterogeneous/pole_isolation/RESULTS_REPORT.md) · [极点替换](heterogeneous/pole_isolation/SWAPS.md) · [阻尼和振型](heterogeneous/pole_isolation/NOMINATIONS.md) · [幅相保留](heterogeneous/pole_isolation/ALL_MODES.md) · [两次噪声](heterogeneous/pole_isolation/REPEATS.md) · [决定](heterogeneous/pole_isolation/DECISION.md) · [数据](heterogeneous/pole_isolation/README.md)

在原 48 个仿真父与两件实物上完成了零训练核查。4,349 个配频项对应 86,980 行读出和极点对照，6,918 对全参考项复核两次扰动。5 dB 下，CC_W 已配频弱阶的留数幅差在纠正衰减后从 66.19% / 57.70% 降至 13.92% / 19.70%。25 / 28 个漏阶观测项仍在。桁架 V 的 X 谱联合 F1 落后 Wjoint 8.33 个百分点，其中 6.56 来自配频后振型淘汰差异。无网络前向或训练。

## 上轮 CC 提名与联合维纳读出

[上轮报告](heterogeneous/cc_readout/RESULTS_REPORT.md) · [阻尼和单阶响应](heterogeneous/cc_readout/POLE_WIDTH.md) · [极点与振型](heterogeneous/cc_readout/ATTRIBUTION.md) · [决定](heterogeneous/cc_readout/DECISION.md) · [数据与复现](heterogeneous/cc_readout/README.md)

完成 6,048 条多测点有色输入、13 臂 17,784 条评分和已存复留数复核。5 dB 新噪声下，桁架联合 F1 从 38.56% 到 39.98%，框架从 55.37% 到 55.27%。仿真两批合计 31 个已配频弱阶观测项只涉及 8 阶。CC_W 留数都偏高，该阶对真频率处的贡献仍都偏低。共 167,616 次教师等价前向，模型更新为零。

## 上轮白模型输入头取舍与有色谱迁移

[上轮报告](heterogeneous/headchoice/RESULTS_REPORT.md) · [极点诊断](heterogeneous/headchoice/POLES.md) · [有色迁移](heterogeneous/headchoice/TRANSFER.md) · [决策 B](heterogeneous/headchoice/DECISION.md) · [运行与数据](heterogeneous/headchoice/README.md)

冻结教师和有色修正头，在 GitHub Actions 上完成 1,632 条多测点输入的推理与 7,182 行评分。桁架白谱 0/5 dB 的 569 个新增提名里，只开复谱支路可重现 407 个的频率及振型，只开模板为 15 个。三份原生单锤表均无邻近极点的有 336 个，但不能由此确认物理假峰。框架获益集中在振型和短稳定链。旧头缩放方案在新噪声上未通过。已复核并保留全部不利结果。

## 上轮窗效应与物理输入头

[上轮报告](heterogeneous/windowhead/RESULTS_REPORT.md) · [窗与物理头](heterogeneous/windowhead/BOUNDARY.md) · [留数与保护](heterogeneous/windowhead/READOUT.md) · [数值复核](heterogeneous/windowhead/NUMERICS.md) · [决策](heterogeneous/windowhead/DECISION.md) · [运行和数据](heterogeneous/windowhead/README.md)

完成五档有限窗对照、两件实物、144 个原仿真父及 48 个新父的留数和谱项检验。桁架白谱加入物理输入头后，提名数均值由 5.92 增至 9.86，联合命中几乎不变。尾段达到 1% 时同极点、同带外反事实差为 −0.07 pp，95% 区间 [−1.62, +1.47]。发现框架参考极点表存在数值敏感性，保留原表，并用同一留出参考重算带外干预。权重未变。

## 上轮跨锤与第二件实物验证

[上轮报告](heterogeneous/crosshammer/RESULTS_REPORT.md) · [决定](heterogeneous/crosshammer/DECISION.md) · [白谱](heterogeneous/crosshammer/WHITE_DIAGNOSIS.md) · [弱阶增量](heterogeneous/crosshammer/SPECTRUM_DIAGNOSIS.md) · [跨锤](heterogeneous/crosshammer/CROSS_HAMMER_RESULTS.md) · [第二件实物](heterogeneous/crosshammer/FRAME_RESULTS.md) · [全部派生数据和运行记录](heterogeneous/crosshammer/README.md)

跨锤验证及第二试件的全量结果已核验。同样的有色修正 M 在两件实物上结果不同。新噪声 5 dB 的[桁架](heterogeneous/crosshammer/CROSS_HAMMER_RESULTS.md)上，raw、联合经验维纳、MU、M 的有色联合 F1 分别为 34.56%、45.03%、33.62%、33.42%。跨锤判决 M+D 为 33.44%，白谱和有色组均未达到不低于 raw 的要求。[十二通道框架](heterogeneous/crosshammer/FRAME_RESULTS.md) 5 dB 有色组依次为 38.54%、49.71%、53.40%、57.09%，加 D 后为 56.21%。

白谱下逐通道主干加入物理输入头，在桁架旧三批降低 9.25 个百分点，在框架提高 4.27。固定真极点的仿真中，谱头使弱阶增量方向增益降低 11.54 个百分点，主要损失来自加性复谱项。暂不更换模型或以 D 删阶，优先核对有限窗边界影响。实物指标使用不同锤击的一致性，已知的是人工叠加噪声的互谱。没有继续训练。

## 更早的固定极点审计


[上轮结果](heterogeneous/residue/RESULTS_REPORT.md) · [上轮决策](heterogeneous/residue/DECISION.md) · [固定极点与振型](heterogeneous/residue/METHOD.md) · [同一原始响应与邻阶核验](heterogeneous/residue/REFERENCE_RESULTS.md) · [分组明细](heterogeneous/residue/DETAILS.md) · [代码及表格](heterogeneous/residue/README.md)

**上轮交付。** 复核 6,336 个两锤结果，完成 55,296 组主拟合和 475,012 个复留数矩阵检查。含各处理器路径核验共 295,680 个样本等价前向。冻结表代入原始频响和最近邻敏感性对照均为零网络调用。所有实验无训练。单一实测桁架的成绩衡量留锤重复性，不能当作多试件验证。

## 前轮三批验证


[前轮判断](heterogeneous/timing/DECISION.md) · [三批迁移分解](heterogeneous/timing/TRANSFER_AUDIT.md) · [跨批逐阶复核](heterogeneous/timing/REPEATABILITY.md) · [前置与后置](heterogeneous/timing/ORDER_RESULTS.md) · [跨锤位约束](heterogeneous/timing/DRIVE_RESULTS.md) · [短窗、真值与力峰对齐](heterogeneous/timing/RESULTS_REPORT.md) · [多测点幅相](heterogeneous/spatial/RESULTS_REPORT.md) · [辨识数值复核](heterogeneous/spatial/NUMERICAL_AUDIT.md) · [四参考频响分图](heterogeneous/timing/artifacts/clockclose/GALLERY.md)

**前轮检验**　空间复响应比例、辨识数值并列、实测锤力驱动的真值控制、时间位置、跨锤位方向约束先后顺序、三批迁移分解和实测逐阶复核均已交付。全部采用低信噪多测点加速度与共同辨识器。

- 48 个新梁板的有色联合 F1 从 MU 的 74.44% 升到 M 的 79.59%。按 MU 恢复方向且保留 M 总幅值，得分 78.11%，未能稳定超过 M。偶数稳定链并列导致的数值漂移已有独立复现与显式规则，保留旧结果。
- 另外三批共 144 个短窗结构使用实测力，谱修正相对 MU 提高 5.32 个百分点 [4.71, 5.90]，相对联合经验维纳提高 1.32 个百分点 [0.62, 2.04]。不统一平移到力峰，不将跨锤位滤波接在网络前或后。
- 同一桁架的三批加噪结果对留出锤的一致性从 MU 的 30.85% 变为 M 的 28.09%，联合经验维纳为 40.59%。有色情况下 M4 配置最值得复核。白谱也有明显差距。
- 合计 599,040 个白模型单路样本等价前向，零训练。三批 19,152 个参照评分已复算，四种公共方法的主要对照为其中 6,336 条。[缓存核算与全部表格](heterogeneous/timing/TRANSFER_AUDIT.md) · [逐阶证据](heterogeneous/timing/REPEATABILITY.md)

## 之前的多测点与少锤试验

[多测点 EMA 加测](heterogeneous/EMA_RESULTS.md) · [驱动点 128 张分图](heterogeneous/artifacts/emagallery/GALLERY.md) · [桁架少锤](heterogeneous/FEW_HIT_RESULTS.md) · [两锤合并](heterogeneous/GLS_RESULTS.md) · [白模型偏差与噪声波动](heterogeneous/ARRAY_RISK_RESULTS.md)

**前批结论。** 给白模型提供投影后的真实扰动谱，对 17 路梁和 25 路板有效。单锤时，48 个结构有 44 个联合 F1 提高，新增的弱模态联合命中为净 109 次。仍漏掉 792/1,002 次弱模态机会。稀疏坐标替换降低了联合 F1，保留原稠密方案。

现场证据存在限制。在原始信号仍有未知噪声的同一真实桁架上，加入人工扰动后，M 比直接做四参考辨识更容易复现留出锤的结果，却未超过同计算量白模型或联合经验维纳。两锤互谱加权降低了频响误差，模态得分低于先普通 H1 再去噪。实际重复只有三锤，不能用仿真换算实测节省次数。

## 前期小通道数结果

**本轮核心判断**　对同一锤和同一组通道，在白模型调用量固定时，让每个测点组合都使用自身噪声谱，确实能多找回一部分频率和振型同时正确的极点。对弱模态仍然漏掉大多数，针对一种结构有效的融合方式未能普遍奏效。

## 先看几个数字

0 和 5 dB，三类有色噪声。MU 为等白模型调用量的对照，M 为逐方向使用谱修正。仿真联合 F1 对照已知模态，实测联合 F1 对照其他锤击的参考模态。

| 数据 | MU | M | 多通道经验维纳 | 检查内容 |
|:---|---:|---:|---:|:---|
| [新仿真 Y，768 个结构](heterogeneous/RESULTS_REPORT.md) | 76.30% | 79.07% | 64.26% | M − MU 为 +2.77 个百分点，95% 配对区间 [2.28, 3.27] |
| [另一批仿真 K，512 个结构](heterogeneous/artifacts/combine/focus.csv) | 76.56% | 78.95% | 64.29% | +2.38 [1.82, 2.95] 个百分点 |
| [新仿真 V，384 个结构](heterogeneous/SPLIT_RESULTS.md) | 77.26% | 79.68% | 65.28% | +2.42 [1.68, 3.18] 个百分点 |
| [ETH，16 锤，每锤 6 路全长](heterogeneous/RESULTS_REPORT.md) | 53.27% | 57.79% | 43.13% | 加噪后跨锤一致性提高 |
| [IPPT，72 锤，每锤 3 路](heterogeneous/TRUSS_RESULTS.md) | 41.12% | 42.18% | 43.19% | M 有更多命中，也多报了极点 |

差值用未取整数据计算。实测只知道附加扰动，试件本底和参考锤误差仍在。重复锤击不能增加独立试件数。

## 哪些问题已缩小

1. **是否仅仅得益于多算几次。** MU 也做相同正交坐标组合与正负极性平均，两者每通道每窗各用 8 个白模型等价样本。M 另用已有的轻量谱修正头。Y 改用 8 段独立同律静段估谱，联合收益仍有 2.71 个百分点。
2. **白模型是否会限制迁移。** [精确小分布控制](heterogeneous/MECHANISM.md)显示，冻结谱修正头会补偿白模型自身的误差。换用精确逐方向白模型再沿用同一个头，部分误差反而扩大。不能声称已求出通用有色 Score。
3. **为什么仍然漏弱峰。** Y 的弱配频召回由 23.73% 增至 31.27%。[将幅度、频率、对数衰减的三项局部信息差均限制在 0.5 dB 以内](heterogeneous/artifacts/precision/summary.csv)后，Y 和 K 的弱召回相对各自原始输入的净增仍比白噪声少 3.40 和 5.67 个百分点。尚不能将缺口分配给白网络、谱修正或最后的盲辨识。
4. **直接与维纳各取一半。** 同一 IPPT 换新扰动，等权融合把联合 F1 从 41.95% 提至 46.36%。K 的联合 F1 却降至 75.14%，近频双命中率由 45.71% 降至 27.60%。暂不采用统一平均。

## 早期融合的独立对照

[冻结方案](heterogeneous/SPLIT.md) · [运行记录](https://github.com/soft-ice-cream/DENOISE/actions/runs/51526692843)

用一条同步观测及已知的噪声互谱，构造正负辅助扰动，估计同一锤全部通道共用的融合比例。另取 384 个新仿真结构和同一 IPPT 72 锤的新附加噪声。所有方案不重训白模型，不把真值或其他锤击输入去噪器。

| 同一批有色观测 | 多通道经验维纳 | M | 固定各半 | 单锤自适应 |
|:---|---:|---:|---:|---:|
| 仿真 V | 65.28% | 79.68% | 75.42% | 79.91% |
| IPPT 新附加噪声 L | 45.48% | 43.33% | 46.88% | 47.20% |

**自适应融合不作为默认方案。** 在仿真上，自适应相对 M 的联合 F1 增量 +0.22 个百分点，95% 区间 [−0.08, 0.54]，弱召回 33.74%→33.72%，相对复 FRF 误差 0.1307→0.1321。即便逐锤用参考答案选最优线性比例，仿真中这一维的复频响平方误差改善空间也只有 1.26%。桁架上空间大，但 21/72 锤跨锤联合 F1 仍比 M 低。

[新一批完整报告](heterogeneous/SPLIT_RESULTS.md) · [识别、噪声与计算约定](RUNS.md) · [最终取舍](DECISION.md)

**模型来源**　白入口为已有的 P1 单步模型，含物理输入与字典合成头。三个既有残差头已使用有色仿真监督，本次冻结并直接使用。精确平谱会令修正项归零，这是白色退化校验，不能证明白 Score 精确。

**看一个具体例子。** [密集结构 274901-4-000 的独立分图](heterogeneous/artifacts/readable/GALLERY.md)有三路加速度、七个仿真模态。在延迟共同源、0 dB 下，原始观测、MU、M 的复频响相对误差分别为 0.714、0.252、0.135，联合 F1 为 44.4%、54.5%、72.7%。同一记录中，经验维纳的相对误差 0.286，联合 F1 也有 72.7%。这展示了为什么要把两项指标分开看。四条记录在看结果前按结构层的首条指定，不替代全体统计。

## 检查原数据

- [七组各方法、信噪比和噪声条件的小表](heterogeneous/artifacts/releasecheck/scores.csv) · [对照差值](heterogeneous/artifacts/releasecheck/comparisons.csv) · [计算来源](heterogeneous/artifacts/releasecheck/audit.json)
- [四类仿真的独立频响图](heterogeneous/artifacts/readable/GALLERY.md) · [多路复数频响](heterogeneous/artifacts/releasecheck/frequencies.npz) · [原时域数据](heterogeneous/artifacts/V00/examples.npz)
- [固定波形、只换辅助随机数的复核](heterogeneous/AUXILIARY_RESULTS.md)。在 10 条固定多测点记录上，输出相对参考频响范数的波动中位数为仿真 1.24%、桁架 2.43%。它们是 16 次重复的数值稳定性指标，没有增加独立结构数。
