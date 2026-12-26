# 冻结 SIMO 逐极点诊断

[主报告](RESULTS_REPORT.md) · [决策](DECISION.md) · [验证清单](MANIFEST.json) · [成功归档](https://github.com/soft-ice-cream/DENOISE/actions/runs/51949126877)

[事前方案](PROTOCOL.md) · [上轮结论](../mc_guard/DECISION.md) · [计算工作流](../../../../../.github/workflows/audit-spectrum-simoc2-poles.yml) · [汇总工作流](../../../../../.github/workflows/audit-spectrum-simoc2-poles-summary.yml)

本轮检查少次冲击下去噪是否帮助辨识可重复模态。模型只处理本次同步响应和标定，预测支持只作离线诊断。没有训练或试件专用阈值。QN 在文件中保留内部面板键 Q，以便复用原识别和加噪接口。uid 为 645600–645695，区别于历史 Q。T、F 仍只代表两件实物。

## 复核路径

1. 从 [sources.py](sources.py) 查看划分、随机键、冻结教师和各臂权重身份，实际运行记录在 [sources.json](sources.json)。计算源提交由 [MANIFEST.json](MANIFEST.json) 标记。小样本测试为新组 80700 的格 4，W 和 R、O 复本，8 个输入条件。另有 192 行的白谱控制。冒烟测试不并入正式样本。
2. [panel.py](panel.py) 在每一条件只运行一次带符号的白教师投影，复用结果产生各有色头和保护对照。采用上轮 Python 3.11、NumPy 2.2.6、SciPy 1.15.3、PyTorch 2.6.0 CPU，单进程单 BLAS 线程。来源和模型哈希校验失败时停止。实物依赖上游下载与校验，严禁替换为合成同名文件。
3. [diagnose.py](diagnose.py) 完成盲提名、删根、双参考及交叉读出。逐折计算后再平均。A、Dead、Guard、Norm、Tune 的 0/1 后缀代表两个头种子。交叉读出名称中 @ 前为提名来源，后为拟合 FRF 来源。固定极点的结果只作机制核查。
4. [verify.py](verify.py) 只用 Python 标准库，从各对象原始压缩表复算三级计数、弱阶联合命中、逐折 F1 和删根误差恒等式，核对各文件与分块 SHA。已封存目录再次运行 verify.py 只做校验。[aggregate.py](aggregate.py) 在全新汇总目录复核后重算统计。已存在结果时禁止覆盖，复现实验应使用源提交的新检出，仅在 GitHub Actions 计算。工作流不以结果提交作为再次触发条件。
5. 由 [summary/source.txt](summary/source.txt) 追溯汇总运行，文件校验见 [SHA256SUMS](summary/SHA256SUMS)。复现时保留每一分块的同一代码提交和相同随机键。跨 CPU 数值差异可能改变离散判定，旧面板重放核对见 [replay.csv](summary/replay.csv)。

## 逐条回查

[artifacts](artifacts) 按分块和 uid 编排。在一个对象内以 case、holdout、method 为基本键。case 映射到 calls 的 kind、db、spectrum、batch、cal。参考相关表还必须加入 reference，scores 另加 gate。跨臂关联用 links，不能跨方法复用行号。

| 文件 | 内容 |
| --- | --- |
| ledger.json、calls、calibration | 原生输入与力的指纹、观测与使用谱的哈希、输出指纹、安静段随机键和白谱检验 |
| paths、probe | 逐阶候选、链状态和代表阶次，Probe 另含扰动回放 |
| complex.npz | 每个 case_holdout_名称 的 _p 为频率与阻尼，_v 为复振型，_r 为复留数矩阵。方法名后缀 s 为四级。truth 与 held 是评分参考。以 allow_pickle=False 读取 |
| scores、reference、poles | 逐折评分、参考侧漏阶及原因、候选侧的频率匹配与 MAC。aligned 是消除全局相位并单位化后的向量距离 |
| deletions、groups | 逐根与成组重拟合差值，组内关联、有效秩和主夹角。members 用竖线连接当前方法的候选 j。局部和全带采用同一全带分母 |
| changes、links | 同一参考下真阶或实物参考阶的新增和丢失，以及方法间频率一一匹配与多邻居数 |

原始实物与未授权源记录不随提交发布。复数归档支持离线振型、极点和留数复查。独立重建原生时序与整套拟合需要按源哈希重取数据。

恢复工作流专供本次运行，在原分块临时产物有效期内使用。长期复核直接在 Actions 上检出封存提交，运行本目录 verify.py 即可，不依赖临时产物。要重算汇总，使用未含 summary 的独立临时副本，保留原 sources、MANIFEST 与全部 artifacts，运行 aggregate.py。verify.py 锁定本轮原始运行号和计算提交，新实验在独立目录使用新身份。

## 统计口径

[主表](summary/headline.csv) 采用谱、锤折、复本和头种子的平衡平均。[逐父与布置](summary/unit.csv) 是区间计算基础。[配对区间](summary/paired.csv) 按 12 个力源簇抽样 4000 次，弱阶为命中总数除以真弱阶总数。近频双中只在具有近频对的父结构中定义。held 参考没有真弱阶标签，弱召回留空。区间仅作逐项描述。

[双参考变化](summary/bias.csv) 的 shift 为相对基线的分差从真值换到单锤参考后的变化，翻转只计严格异号。[身份交叉表](summary/identity.csv) 与 [支持份额](summary/shares.csv) 均为候选事件统计，双种子各计一次，事件数不当成独立样本数。s、ls、joint_s 和 multi 分别表示整带正贡献、局部正贡献、两者均正和属于多根组。不能累加不同根的贡献。

[近频组](summary/groups.csv) 的角度按组最大主夹角统计，维数不同或两边均满秩的组不计入角度均值。参考邻域可能重叠，不能把候选组直接认作真实模态组。[逐布置](summary/placements.csv) 保留桁架 M4 和其余五布置的平均。现场结论不能外推到第三件实物。
