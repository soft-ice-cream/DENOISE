# P1 单步加速度 FRF 辨识的独立谱加权对照

[研究问题与结果](RESULTS_REPORT.md) · [判定记录](DECISION.md) · [执行前协议](PROTOCOL.md) · [开发样本量计算](artifacts/DEV/design.json) · [新父结构结果](artifacts/summary)

## 研究边界

这次只改变**从同一条复频响拟合极点时各频线残差的权重**。三种方法必须读到逐值相同的 P1 输出和锤击力谱，预测一次后存档，既不重新去噪，也不重新标定阈值。这里没有对比 P1 与原始含噪波形，没有做白 Score 到有色 Score 的新转换。

沿用[上轮决策](../paired_gp_reader_v1/DECISION.md)和[原响应生成器](../mechanical.py)。第 1 层是 1–2 模态，第 2 和 3 层是 3–6 模态的分离和近频，第 4 层是 7–10 模态。第 5 层仅用于阴性保护，删掉一项孤立模态后仍可包含其他模态。加速度、已知力和有限窗归一化沿用旧定义。水滴 D 和大传感器 L 指两种实测底噪的谱形，本轮观测和底噪段由相同的循环高斯过程独立模拟。

### 为什么比较三臂

令加速度频谱为 $Y_j$，力谱为 $F_j$，有效线上 $H_j=Y_j/F_j$。若响应误差由加性、循环平稳输入噪声主导，实 FFT 协方差特征值为 $k_j$，则复频响噪声均方与 $k_j/|F_j|^2$ 成比例。最小二乘残差乘的应是 $|F_j|/\sqrt{k_j}$。该因子在平方损失内已经平方。原始 R00 只乘 $|F_j|$，WK 再用已知谱，WE 用估计谱。三者都在有效带归一化残差权重，保持原 SK 分母迭代和后续极点处理。

每父每谱使用 8 条与观测独立的 4 秒底噪。按 $\hat k_j=\sum_b|\mathrm{rFFT}(e_b)_j|^2/(8N)$ 估计，不作单边翻倍。两份观测共用该谱估计，换父即换底噪。故重抽父结构包括了估谱的随机性。白教师仍使用已知总标准差，WE 不检验总噪声强度未知的情形。非线性 P1 输出残差的协方差一般与输入噪声不同，不能声称 WK 是最优拟合器。

## 如何核对数据

- [generate.py](generate.py) 生成和冻结父结构、去峰样本、含噪观测、P1 及谱。每块的 parents.json 保存真值、身份和哈希，freeze.json 记录谱源及权重。主数组为 [C00 示例](artifacts/C00/observations.npz)，同一行按 ids 对齐。clean 是干净加速度。Dk、Lk 是 1025 条谱线的已知特征值，Dhat、Lhat 是各父的底噪估计。D0y、D1y、L0y、L1y 是原观测，相应后缀 P1 为单步去噪输出。
- [score.py](score.py) 分别使用两种 OpenBLAS 内核。每块的 chains_H.jsonl.gz 和 chains_S.jsonl.gz 保存频率、阻尼、链长、留数、强度和置信分，scores 文件记录一对一匹配。H 表示 Haswell，S 表示 Sandybridge。真实模态不传给拟合器。去峰判据只对移除频率 ±1 Hz 内尚未匹配的多报计数。
- [size.py](size.py) 只用开发样本的波动确定测试规模，先锁定 SHA-256 再运行新面板。[summarize.py](summarize.py) 汇总，使用 [common_w.py](common_w.py) 校验每块文件。作业的源快照、随机种子、哈希和统计参数可在各块 OK.json、freeze.json、source.txt 与协议中查到。
- [总体与子组](artifacts/summary/metrics.csv)、[配对差异](artifacts/summary/paired.csv)、[父级差异](artifacts/summary/parents_paired.csv)、[去峰窗](artifacts/summary/removed.csv)、[估谱误差](artifacts/summary/spectral_error.csv)、[内核翻转](artifacts/summary/kernel.csv)、[主内核明细](artifacts/summary/scores_H.csv)、[复核内核明细](artifacts/summary/scores_S.csv)。scope 的 DL 表示合并，两谱各占一半，1–4 表示正例分层。added 和 lost 是同一观测相对 R00 新增和丢失的真实模态索引，竖线分隔。net 是记录层的真实命中数之差。百分比在 CSV 中以 0 到 1 的比例记，差值允许为负，分母为零时留空。

## 开发设计和确认预算

开发 128 个正例父和 64 个去模态父。按四层内配对方差计算下表。F1 和召回列单位为百分点，多报为每百条。目标量级用于规划样本量。区间和执行判据遵循[已冻结计划](PROTOCOL.md)，不把功效计算当成观察到的效应。

|权重来源|指标|父级标准差|目标量级|所需父数|当前预算下 90% 功效量级|目标量级的近似功效|
|---|---|---:|---:|---:|---:|---:|
|WK|F1|7.401|0.30|6395|0.612|35.5%|
|WK|强模态|3.643|0.50|558|0.301|100.0%|
|WK|近频|10.829|2.00|309|0.896|100.0%|
|WK|多报|13.981|1.00|2054|1.156|80.0%|
|WE|F1|7.646|0.30|6825|0.632|33.6%|
|WE|强模态|4.406|0.50|816|0.364|99.4%|
|WE|近频|8.685|2.00|199|0.718|100.0%|
|WE|多报|14.506|1.00|2212|1.200|77.1%|

样本量由最大名义需求 6,825 触及上限，故使用 1,536 个正例父，每层 384 个。另有 512 个去峰父。若新增去峰窗误报为零，单侧 97.5% 精确上界为 0.718%。当有事件时，用实际事件数计算上界。由于任一复本的新增误报都算作事件，这项保护不能靠其他复本少报来抵消。

## 运行记录

- 输入提交 [827286f](https://github.com/soft-ice-cream/DENOISE/tree/827286ffa350e642e43f277dfcfb918f429ba92a)，[开发协议和程序](https://github.com/soft-ice-cream/DENOISE/commit/f24a7c6ec1ba3fa239ef86a16309aebae1e8e218)，[开发作业](https://github.com/soft-ice-cream/DENOISE/actions/runs/51335000975)，[设计锁定提交](https://github.com/soft-ice-cream/DENOISE/commit/918df276352da513860792b12ce2336a19e5f1fc)。
- design.json 的 SHA-256 为 `07382c6f2eb6b87cad0fc1a03a78657f8d13466a73e85b3b4ab08913291c5e2c`。确认作业开始前逐块检查。确认使用结构拆分 272102，独立于开发 272101。所有确认波形生成前已提交[汇总和判据实现](https://github.com/soft-ice-cream/DENOISE/commit/0a916bd6dc26b2fbc874b73496f6e8a10b19e71f)。
- [确认作业](https://github.com/soft-ice-cream/DENOISE/actions/runs/51336640411) 的 C00–C15 每块含四个正例层各 24 父、去峰层 32 父，共 128 父。复现环境为 GitHub Ubuntu 24.04、Python 3.11、CPU PyTorch 2.6.0、NumPy 2.2.6、SciPy 1.15.3。每个读出进程单线程，两个工作进程分条并行。按 [开发工作流](../../../.github/workflows/audit-spectrum-p1w-dev.yml) 和 [确认工作流](../../../.github/workflows/audit-spectrum-p1w-confirm.yml) 的命令、版本与入口复核。
- 原脚本拒绝覆盖旧目录。在独立的 GitHub Actions 干净检出中，若只复算统计，可保留 DEV 和 C00–C15，指定空的汇总目录再运行 summarize.py。若要重放数据生成，使用独立空输出路径并同步修改工作流的制品路径，开发设计摘要必须核对。既有数据均可直接从[归档目录](artifacts)读取，不需要再次运行 P1。

[已归档的确认数据提交](https://github.com/soft-ice-cream/DENOISE/commit/fcef251e4988d49d9867c6a830d55c786fc20dd7)。开发 768 条、确认 8,192 条，共 8,960 个 P1 样本等价前向。训练更新、迭代采样及对原模型的写入均为零。
