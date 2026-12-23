# 条件 Langevin 的多报与初值记忆

[结果报告](RESULTS_REPORT.md) · [本轮决策](DECISION.md) · [数学说明](THEORY.md) · [缓存审计协议](PROTOCOL.md) · [配对约定](INITIALIZATION.md)

本轮只改短链初始化，沿用[原试验](../white_transfer_v1/RESULTS_REPORT.md)的 64 个开发父结构。训练更新为零，源权重未改，不含新实测或独立确认。主谱 D/L 是水滴和大传感器经验谱模拟的有色高斯噪声，HF、COMB 为压力对照。输入是 512 Hz、2048 点、固定全局归一化的仿真加速度响应。总噪声标准差 0.07143108，已知循环协方差。固定完整 Teacher P，参数及缓冲区 SHA-256 为 `63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f`。

## GitHub 运行顺序

| 步骤 | 程序 | 已完成运行 |
|---|---|---|
| 重读原缓存和匹配极点 | [frozen.py](frozen.py)、[audit.py](audit.py)、[compile_audit.py](compile_audit.py) | [51259234690](https://github.com/soft-ice-cream/DENOISE/actions/runs/51259234690) |
| 配对初值对照 | [centering.py](centering.py) | [51260167555](https://github.com/soft-ice-cream/DENOISE/actions/runs/51260167555) |
| 同一读出、统计与图 | [evaluate.py](evaluate.py)、[aggregate.py](aggregate.py) | [51261221367](https://github.com/soft-ice-cream/DENOISE/actions/runs/51261221367) |

使用 GitHub Actions 的 Ubuntu 24.04 和 Python 3.11。固定 NumPy 2.2.6、SciPy 1.15.3、Matplotlib 3.10.3、PyTorch 2.6.0 CPU。前向为 eval、FP32 与 MATH 注意力，链递推和汇总为 FP64。各次检出均先快进同步，计算和文件只落在远端。若独立复验，在隔离的分支或副本将本目录的源文件复制到同层空目录，替换三个工作流中的本轮路径，按上表顺序运行。工作流在仓库根目录 .github/workflows 下，前缀为 audit-spectrum-cl2-。分片输出目录有存在检查，不应直接对已归档目录重复运行。

## 数据索引

- [第一阶段汇总](artifacts/audit/summary.json)、[逐真模态变化](artifacts/audit/truth_changes.csv)、[逐极点对应](artifacts/audit/matched_reports.csv)。D0、D1 等无前缀分片内保存首轮重读的稳定极点及成员阶次，包括未通过触发线的极点。例如 [D0 极点](artifacts/D0/chains.csv)。
- n 前缀保存同流初值实验。例如 [D0 四类波形](artifacts/nD0/paired.npz)、[六条轨迹的后段均值及能量](artifacts/nD0/means.npz)、[路径差](artifacts/nD0/path.csv)。mixed 用槽位 0、1、2、3，warm 用 4、1、5、3，cold2 和 warm2 分别用 0、2 和 4、5。
- s 前缀是每个分片的同进程评价。例如 [D0 逐记录](artifacts/sD0/records.csv)、[D0 逐极点](artifacts/sD0/events.csv)。原始观测、干净波形及旧预测复用原文件，每个分片的 OK.json 给出来源和哈希。original 指上轮归档的条件链，mixed 指本轮同流重放的对照。
- [方法均值](artifacts/summary/main.csv)、[逐父指标](artifacts/summary/parents.csv)、[配对差及区间](artifacts/summary/pairs.csv)、[分层结果](artifacts/summary/strata.csv)、[两份复本的真模态标签与命中](artifacts/summary/truth_by_replica.csv)、[消失与新增多报](artifacts/summary/extras.csv)、[诊断](artifacts/summary/diagnostics.csv)、[核验和预算](artifacts/summary/OK.json)。MSE 保持未缩放值，FRF、F1 均为小数。配对差方向为方法减参照。