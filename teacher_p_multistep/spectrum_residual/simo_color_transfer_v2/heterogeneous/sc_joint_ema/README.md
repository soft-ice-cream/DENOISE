# 单通道去噪与多测点联合模态分析

[研究方案](PLAN.md) · [执行协议](PROTOCOL.md) · [输入身份](INPUTS.json) · [数据清单](MANIFEST.json) · [研究结果](RESULTS_REPORT.md) · [后续决策](DECISION.md)

仅使用开发数据，教师和修正头均冻结，训练步数为零，第三件实物封存。权重沿用 [A](../mc_fidelity/README.md) 与 [Tune](../mc_guard/HEAD_TRAINING.md) 的 294101、294102 双种子第 512 步。没有产生新权重。CPU、Python、依赖版本、线程和路径在[手动工作流](../../../../../.github/workflows/audit-spectrum-simoc2-sc.yml)内固定。

## 执行及复核顺序

1. [核心运行](https://github.com/soft-ice-cream/DENOISE/actions/runs/52063523948)先校验旧档和输入隔离，18 个工程教师行。Q00–Q11 为 12 个力源簇，每簇 8 个父结构。每父 14 条核心条件，正式 64,512 行。
2. [实物和保护运行](https://github.com/soft-ice-cream/DENOISE/actions/runs/52064054316)按 T0–T1、F0–F3、S00–S11 顺序执行。前两组在单块内连续运行单路处理与固定极点消融。S 复用 Q 的父结构，补齐每父其余 26 条条件。仿真 40 条条件均为配对开发对照。白谱 W 与原有色格分开。不会将 O/V、种子、折及子组当作新试件。
3. [独立复核和发布](https://github.com/soft-ice-cream/DENOISE/actions/runs/52065609924)读取上游运行并校验块级 SHA-256。需完全重放时，在相应代码版本的隔离检出中运行。新生成的上游运行须显式替换下载绑定，输出使用空目录，避免覆盖旧档。复查已发布结果直接读取本目录即可。
4. [单路前端](single.py)只用本路时程及本路自谱。安静段生成在接口外。单路与多路使用同一组原始安静窗，但单路加载只用本路功率。[计算入口](bench.py)按原锤序生成 H1 及辨识结果。[实物消融](factors.py)重用同块 H1，以完整有序极点表与输入为缓存键。汇总在 [aggregate_sc.py](aggregate_sc.py) 中执行，重新统计原生三级提名、命中、未配频和各参考四格 MAC。各块的 OK.json 登记代码哈希、运行、教师行、每对象 CPU 与墙钟秒及文件哈希。

## 方法与表格

|标记|含义|
|---|---|
|Ws、WhiteFirst|主基线 Wsingle 与先按本路噪声预白化再收缩的标量对照|
|Wjoint、Wdiag|全互谱与仅保留估计互谱对角的多路联合维纳。两者都用跨测点响应|
|C、SA、ST|单路 SC-MC、SC-A、SC-Tune。Head 为 ST 退避前结果。ST 使用本路局部退避，不调用依赖额外安静窗的整锤白谱开关|
|MC、A、Tune|原投影路线。实物有色格现场重建，仿真与实物白谱从历史取回。Old 前缀为同步保留的历史对照，Pre 和 Solo 是空间 Tune 头的退避前与只用本路退避诊断|

- [按条件](summary/conditions.csv)、[双头分列](summary/by_seed.csv)、[逐簇](summary/clusters.csv)、[逐父](summary/parents.csv)、[实物分组](summary/sites.csv)。F1 与 weak_pct 按百分数，forecast 为原始留锤相对误差。energy 是折内能量比均值，pooled_energy 为能量先求和再相除。gate=3 是主值。archive=1 的缺字段不填零。逐根表只对本轮生成的三级结果保存。
- [配对差](summary/intervals.csv)按 12 个力源簇同权重采样 4,000 次。F1 和弱阶为百分点，forecast 为相对基线的百分比增幅，energy 为绝对能量比。仿真真实弱阶按分子分母重算。保护判定见 [guard](summary/guard.csv)。[低响应带](summary/flat.csv)的 extra、restored 和 control 依次为原输出、恢复低响应带、恢复对照频格后的新增未配真值数均值。
- 每个对象的 vectors.npz 在 case、holdout、方法名后以 p、r、v 标记频率阻尼、复留数、复振型。H 仅存仿真主要单路端点。实物交叉格的表名@输入名配 R 和 V。实物数据不保存原记录和 H1。参考表中 node、peak 均按参考振型分量排序，fixed 为仿真真值极点固定读出。
- 实物 [四格](summary/cells.csv)的 legacy 为 Wjoint 对 Tune，single 为 Ws 对 ST，joint 为 Wjoint 对 ST。左字母选表、右字母选输入。各对象 targets、cells、recover、groups 给出逐参考、逐折、历史表对应及竞争组子空间。blocks 的 g000–g111 三位按 A 删除新增、B 对齐共同根、D 补回缺根排列。gA、gB、gD 后接冒号与原序号的行为单根干预。每条都保留正负末位干预与有效标志。
- [逐目标](summary/factor_targets.csv)和[面板](summary/factor_panel.csv)中 rec、harm 分别表示两种输入下均挽回、均新损失，only 排除其他单项也能挽回的重叠。valid 要求两输入所有八格均稳定且原端点稳定，未决仍占分母。all 表示完整切换。g000 到 g111 的方向为比较方法的其余表换回基线。位于 U 目标时才用于主分叉。逐背景连续差见 [effects](summary/effects.csv.gz)。[频距桶](summary/bands.csv)按干预行统计，不把逐目标极值当唯一成因。
