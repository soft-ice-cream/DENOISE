# 白噪声模型的两种有色噪声转换

[完整报告](RESULTS_REPORT.md) · [数学推导](THEORY.md) · [预定方案](PROTOCOL.md) · [决策](DECISION.md)

本轮全部计算在 GitHub Actions 上执行。没有新训练权重。每次均在独立检出中先快进同步，保留上游冻结教师、旧配对输入、三组模型和原始读出。历史目录的最后提交为 [B1](https://github.com/soft-ice-cream/DENOISE/commit/f8a02eff0f4f6ec5530680bac99674849b56086c)。

## 复现顺序

| 内容 | 入口 | GitHub Actions 运行 |
|---|---|---|
| 高斯和混合控制 | [controls.py](controls.py)、[transfer.py](transfer.py) | [51254330851](https://github.com/soft-ice-cream/DENOISE/actions/runs/51254330851) |
| 固定白教师、两种转换和采样敏感性 | [paired.py](paired.py) | [51254911013](https://github.com/soft-ice-cream/DENOISE/actions/runs/51254911013) |
| 全部对照统一读出、分层配对统计、图 | [evaluate.py](evaluate.py)、[aggregate.py](aggregate.py) | [51256032192](https://github.com/soft-ice-cream/DENOISE/actions/runs/51256032192) |
| 追加求解步数定位 | [numerical_probe.py](numerical_probe.py) | [51256202430](https://github.com/soft-ice-cream/DENOISE/actions/runs/51256202430) |
| 仅使用缓存的 SVD 与白谱复核 | [audit_cached.py](audit_cached.py) | [51257139890](https://github.com/soft-ice-cream/DENOISE/actions/runs/51257139890) |

运行器为 Ubuntu 24.04，Python 3.11、NumPy 2.2.6、SciPy 1.15.3、Matplotlib 3.10.3 和 CPU PyTorch 2.6.0。OMP、OpenBLAS、MKL 各 1 线程，OpenBLAS 指定 Haswell，完整网络为 FP32、eval、MATH 注意力。辅助线性代数与统计为 FP64。

复验应在隔离的 GitHub 工作副本内使用新的输出目录。已有工作流拒绝写入已存在的分片。在独立工作流中可将整个 white_transfer_v1 的代码文件复制到同层新目录，工作流的 A 和上传路径同步换成该目录。保留旧的上游实验路径，按表中顺序执行，第三行与第四行可并行。每个子任务先建立空的 artifacts/分片目录，再传入分片名作为唯一参数。aggregate.py 无参数，汇总所有 v 开头分片。原始工作流在仓库根目录的 .github/workflows 内，文件名前缀为 audit-spectrum-wt-。

## 数据如何对应

- [解析控制](artifacts/control/controls.json)给出精确均值、Score、反射例子和采样误差。
- [逐父结果](artifacts/summary/by_parent.csv)、[按结构分层](artifacts/summary/by_stratum.csv)、[均值](artifacts/summary/main.csv)、[配对区间](artifacts/summary/pairs.csv)、[计算账本](artifacts/summary/compute.csv)、[导数与链诊断](artifacts/summary/audit.csv)均保留原值。MSE 不乘 1000，F1 和 FRF 相对误差不乘 100。配对差方向为 method 减 reference。
- 以 D 的复本 0 为例，[原观测、P1 和 P4C](../frozen_audit_v1/artifacts/ID0/D_fix.npz)及[AS、BS 三种初始化](../train_v2/artifacts/old0/D_fix.npz)直接复用上游归档。相同顺序的 [J、Langevin 及换尺度输出](artifacts/D0/outputs.npz)、[四链均值和诊断](artifacts/D0/chain0.npz)、[线性估计](artifacts/vD0/linear.npz)和[逐条读出](artifacts/vD0/metrics.csv)使用同一父 ID 对齐。
- [全部归档](artifacts)按 D、L、HF、COMB、W 和复本 0、1 编号。各分片的 OK.json 含该分片数组及表的 SHA-256。v 前缀为评价，p 前缀为追加数值定位，qc 为[白谱和线性估计核验](artifacts/qc/qc.json)。采样基础种子为 271422，按谱、复本、敏感性组分流。解析控制为 271420 和 20261221，追加定位为 271425，配对重抽为 271430。
