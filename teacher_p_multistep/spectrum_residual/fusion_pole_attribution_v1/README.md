# 分频融合的极点追踪

[结果与解释](RESULTS_REPORT.md) · [判断和下一步](DECISION.md) · [诊断约定](PROTOCOL.md) · [逐个翻转](artifacts/summary/flips.csv) · [全部数据](artifacts)

## 本次回答的问题

同一条含噪加速度，单步 P1 和分频融合 F 送入相同的盲辨识器后，哪些真模态只在其中一路命中？检查另一侧留在拟合和筛选过程中的记录。CC 是校准采样，作为第二组对照。比较对象在[上一轮](../frequency_fusion_confirmation_v1/README.md)确定。本轮不引入新观测，不拟合新网络，不从结果调节参数。真值不进入拟合和判峰。

## 精确复现

[输入版本](https://github.com/soft-ice-cream/DENOISE/tree/55aedd3128ca931647001b34f417c710705acc4c/teacher_p_multistep/spectrum_residual/frequency_fusion_confirmation_v1)内的 16 个归档块有模拟锤击力、结构参数、归一化预测和上轮逐条命中。层 1 至 4 对应 1–2 模态、3–6 分离、3–6 近频、7–10 模态，各 128 父。每父水滴谱 D 和大传感器谱 L 各有独立复本 0、1。两谱均为依据传感器底噪构造的有色高斯模拟，协方差已知。

1. [追踪工作流](../../../.github/workflows/audit-spectrum-ffpole-trace.yml)运行 [replay.py](replay.py)。从历史汇总清单的每块 SHA-256 核验归档，重建力谱、有效线、频响和原 R00。对存档代码的分母求根步骤插入只读记录，保留物理筛选前的正虚部复根。稳定链跟踪沿用[旧回放工具](../frozen_audit_v1/modal.py)的 relink，断言与原链逐项相同。逐条比对已报告的频率、衰减、分数、连续阶次数、配给的真值、强模态命中和相邻对双命中。[运行记录](https://github.com/soft-ice-cream/DENOISE/actions/runs/51296795555)。
2. [统计工作流](../../../.github/workflows/audit-spectrum-ffpole-tables.yml)运行 [tables.py](tables.py)，重新核对本轮每个数据块的清单和所有相关代码，然后生成逐父账本、汇总和图。[运行记录](https://github.com/soft-ice-cream/DENOISE/actions/runs/51298867026)。在独立的干净检出中运行，输入归档不动，输出目录须为空。可单独读回本轮追踪层重新汇总。依赖为 Ubuntu 24.04、CPU、Python 3.11、NumPy 2.2.6、SciPy 1.15.3、Matplotlib 3.10.3。工作流设置单线程 BLAS 并按结构层并行。每轮检出先执行快进同步。

3. [逐案例画图](examples.py)使用[单独工作流](../../../.github/workflows/audit-spectrum-ffpole-examples.yml)读取已保存根和链，详见[运行记录](https://github.com/soft-ice-cream/DENOISE/actions/runs/51299211484)。对 P1 参照的强模态、近频对各取丢失和新增，再取 CC 参照下高带强模态新增。每组取最常见漏检情形，平局按名称，优先第 3 层、再第 4 层，然后按父编号、谱、复本和真值索引取首个。示例编号和选择依据见[案例表](artifacts/examples/cases.csv)。图中点是各阶合格根，连线是跨阶分配，上方三角和叉分别为通过和未通过筛选的链。原程序允许合并不同片段，图中无直接连接的两段也可能属于同一链，最终以[链参数表](artifacts/examples/candidates.csv)为准。

第一次汇总因第 2 层没有合格近频对而缺少空表。统计程序现在先核对该层各真值均不属于近频对，再允许零行。第二次因汇总字段拼写不一致中断。两处均只修订了读表程序，没有重跑极点拟合或改变辨识标准。两个失败的工作流也保留在 Actions 记录中。

## 如何定位未命中侧

[原稳定性拟合](../stable.py)采用 2 至 36 的偶数阶实系数有理函数，共 18 阶，每阶先线性拟合再做两轮分母重加权。[原频响读出](../reader.py)在 10–220 Hz 且力谱幅值至少是直流的 10% 的频线上求解。最终命中按阻尼频率 ±1 Hz 全带一对一分配。上游稳定性判断用自然频率，不能直接把它当作最后的匹配频率。

- **原始根。** 保存每阶正虚部复根，分开记录无根、单位圆外、自然频带外及其他筛除。用合格复根的阻尼频率查真值窗，阶次内重复根不能充当连续多个阶次。
- **稳定链。** 相邻偶数阶匹配，两个值的差除以二者模的较大值。自然频率、阻尼比和复留数的门限为 0.5%、10%、15%。至少三阶次后再按原规则合并不重叠片段。记录成员、代表频率以及代表与成员跨窗。报告分解档位按**最后可见的支持**回溯，根、代表和报告各自的真值窗不要求严格嵌套。
- **最终筛选。** 令 L 为最长连续阶次数，e 为全部链一起在复频响拟合时该分量的二范数与观测二范数之比。分数为 $L+(2/\pi)\arctan(e)$，门槛 5.071567770038975。L=3 或 4 时任何有限强度都过不了线。L=5 时还需要 e 至少约 0.113，L≥6 即可过分数线。这里按原程序最长连续阶次计算，未用合并后链的总成员数代替 L。筛选还要求代表频率在有效频线上。
- **分配。** 已有合格报告却未命中单个真值，或两条报告能分别覆盖一对但全带分配未双命中，记为匹配竞争。近频要求两个不同的对象，分别检查同阶双根、双链和双报告。成员失去两条也只计一对。一个三峰簇可贡献两对。

## 查表

- [汇总目录](artifacts/summary)中 totals 按观测和合格对象计数，attribution 给出失败侧归因，intervals 给出分层父级配对区间，parents 是重抽底表。delta、roots、chains、screen、matching 的 pct 均为差值百分点，后四者之和等于 delta。ref_roots 等字段是相应阶段是否有支持，独立于最终是否被分配。F 的单次未命中只进入一类。
- [全记录比较](artifacts/summary/comparisons.csv)与[命中翻转](artifacts/summary/flips.csv)以 id、noise、rep、kind、index、ref 为键。index 从零开始，pair 使用左侧成员索引。gain 是 F 命中但基线漏检，loss 相反。band_identical 指完整的 ±1 Hz 观察窗位于 F 与基线共用的区域，P1 对应 ≤19 Hz，CC 对应 ≥21 Hz。同一结构的弱与强互斥，两者均可属于近频对。
- [成员账本](artifacts/summary/member_diagnosis.csv)以漏检成员为单位，近频对可出现两行。run3 至 run5 指未命中侧窗内最佳合格链的连续阶次数。path 后的名字表示在窗内逐个去掉对应连接条件，存在至少三阶次路径。多项可以同时成立。multiple 表示任意单门去掉仍不足。这只是局部可达性诊断，没有改动盲读出。
- 各层 [1](artifacts/1)、[2](artifacts/2)、[3](artifacts/3)、[4](artifacts/4) 的 modes 和 pairs 保存每个真值及每对的各阶段支持，chains 保存链的阶次、成员、留数、分数、是否通过和分配。P*.csv.gz 为逐阶原始复根，root 为阶次和该阶内部索引，next 为原程序选中的后续根，chain 对应本观测本方法下的链编号 candidate，−1 表示没有进入保留的稳定链。编号不用于跨方法强行对齐极点。
- 重抽单位为父结构，四层内分别有放回抽取，每轮保留一个父的全部观测，计算总命中差除以总合格数量。种子 271705，10000 次，逐项百分位 95% 区间，无分母的轮次不计。没有进行多项比较校正。这些区间只描述已用面板的事后关联。

## 追加的短链核对

[脚本](short.py)和[工作流](../../../.github/workflows/audit-spectrum-ffpole-short.yml)只读取已经保存的逐真值图可达长度、短链和真值评分标签。[运行记录](https://github.com/soft-ice-cream/DENOISE/actions/runs/51299403109)及[核对结果](artifacts/short)独立存放。这是看过主分析后追加的机制描述。逐阶记录和原判决一直没有变化。

[分组列](artifacts/short/by_kind.csv)中 at_least_5 开头的项为边际计数，允许重复。其余原因列为互斥计数。no_residue 表示在三种各去掉一个条件的诊断下，只有去掉复留数条件可达。no_residue+no_damp 表示分别忽略复留数或阻尼比均可达。no_single_release 表示有足够连续阶次的候选，但分别忽略任何单项均无法恢复到五阶次。未出现的互斥类型单元格留空，计数为零。近频短链按漏检成员而非整对统计。窗口由仿真真值决定，只用于定位，不能在实际部署时调用。

[短链池](artifacts/short/short_chain_pool.csv)以候选链为单位。near_miss 表示与至少一个未命中的合格真值相距不超过 1 Hz，near_already_hit 表示附近合格真值均已命中，outside 表示没有邻近合格真值。此处只统计原筛选前的候选位置，没有重新分配、调门槛或增报。
