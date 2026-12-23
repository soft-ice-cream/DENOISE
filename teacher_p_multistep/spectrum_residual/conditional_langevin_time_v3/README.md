# 延长条件 Langevin 采样时间

[结果](RESULTS_REPORT.md) · [判断](DECISION.md) · [冻结协议](PROTOCOL.md) · [上轮初值试验](../conditional_langevin_v2/RESULTS_REPORT.md)

## 如何复核

冻结白噪声教师 P1 和观测协方差。沿用[原推导和两种初值](../conditional_langevin_v2/THEORY.md)。在相同的初始扰动和逐步创新下，把每链求值次数从 48 延至 96 和 192。每个终点都只取最后 24 次白教师预测的平均。步长固定 0.5，192 次求值对应累计执行 192 次转移，最后一次用于保存下次继续的输入。读取前的轨迹长度变长，保留样本数不变。没有修改信号时长或采样率。

- 代码用 Ubuntu 24.04、Python 3.11、NumPy 2.2.6、SciPy 1.15.3、Matplotlib 3.10.3、PyTorch 2.6.0 CPU。网络 FP32 前向，递推与统计 FP64。每个分片先按主分支快进同步。教师参数及缓冲 SHA-256 为 `63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f`。
- [重放和延长](extend.py)使用 [GitHub Actions 51263996532](https://github.com/soft-ice-cream/DENOISE/actions/runs/51263996532)。[辨识](evaluate.py)与[汇总](aggregate.py)使用 [GitHub Actions 51265717256](https://github.com/soft-ice-cream/DENOISE/actions/runs/51265717256)。[事后误差分解](split.py)使用 [GitHub Actions 51267157579](https://github.com/soft-ice-cream/DENOISE/actions/runs/51267157579) 并在 [split](artifacts/split/levels.csv) 保存结果。独立复验可在隔离副本以新目录名放置这四个程序，相应替换仓库根目录下 `.github/workflows/audit-spectrum-cl3-{time,eval,split}.yml` 中的实验路径，再按 time、eval、split 顺序运行。工作流拒绝覆盖已存在的分片。
- [前向计数](artifacts/summary/compute.csv)单列上轮缺少终态而重放的开销。每片的 OK.json 记录文件哈希，重放核验见 [D0a 示例](artifacts/D0a/replay.json)。[汇总校验](artifacts/summary/OK.json)中 checks 的四列依次为 48 次输出最大绝对差、最大分片 RMS、与上轮有差异的评价字段数以及 R00 F1 不一致数。
- 波形、诊断、可续算状态分别见 [waves](artifacts/D0a/waves.npz)、[diagnostics](artifacts/D0a/diagnostics.npz)、[resume](artifacts/D0a/resume.npz)。D0a 表示 D 谱、复本 0、父 0–31，b 表示 32–63。相同命名适用于 D、L、HF、COMB 和两份复本。续算时将 z 作为第 193 次求值的六槽输入，恢复 rng 字段内的 PCG64 状态，保持每次生成 4 × 64 × 2048 标准正态后再取分片的顺序。槽位映射为 0、1、2、3、0、2。不要重复生成初始扰动。
- s 前缀为评分分片。示例有 [逐条指标](artifacts/sD0a/records.csv) 和 [R00 已报告极点及真模态对应](artifacts/sD0a/events.csv)。基准 BS0、BS1、BS2 先分别评分再取均值。
- [均值](artifacts/summary/main.csv)、[逐父数据](artifacts/summary/parent.csv)、[分层结果](artifacts/summary/strata.csv)、[配对区间](artifacts/summary/pairs.csv)、[报告得失](artifacts/summary/turnover.csv)、[初值差逐条记录](artifacts/summary/differences_by_record.csv)、[逐步路径](artifacts/summary/path.csv)、[窗口均值](artifacts/summary/memory.csv)、[窗口区间](artifacts/summary/memory_bootstrap.csv)。原表 F1 与复 FRF 误差都用小数。计数随父和复本取均值，报告为便于理解也给出合计。

## 初值影响的测量

原组 mixed 用槽 0、1、2、3，前后两种中心各占两条。warm 用槽 4、1、5、3，全用 P1 作中心。令两个被替换的槽位在同一 24 次读出窗口中分别产生波形差 $d_1$ 和 $d_2$，对应槽 4 减 0、5 减 2。给定观测，二者使用独立的随机流，每对内部的创新完全相同。以下内积按 2048 点平均。

$$
S=\langle d_1,d_2\rangle,\qquad V=\tfrac12\|d_1-d_2\|^2 .
$$

- 单链初始化差异能量 window 为两次平方差的平均，等于 $S+V$。四链输出差异 output 等于 $S/4+V/8$。每条记录分别核对恒等式。另列 10 至 20 Hz 左闭右开频带的贡献。
- sys 为 $S$，期望等于对采样随机性取平均后的初值效应平方。两份估计的点积可能为负，保留原值。fluct 为 $V$，估计差异中因随机流而异的部分。两者描述同一有限窗口。
- independent 是相同 P1 中心、不同随机流的两组窗口差异平方均值。报告给出窗口总体均方差比的平方根。该参照也会随时间变化，不能单独当作收敛门槛。
- R̂ 为四链各分为两个 12 点半段后，四个频带对数能量的最大分裂统计量。closure 为两种理论读出之差的范数除以主读出相对原观测的改变量范数。另一读出使用原观测加上有色协方差乘平均白 Score。有限步长、教师误差与有限样本都可能影响这两个统计量。
