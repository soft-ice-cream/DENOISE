# 传统去噪方法交叉基准

在四类合成振动上比较 Wiener、Wavelet、1D-TV 与 1D-NLM。主比较采用逐类、逐档 Dev 选参，在独立 Test 上冻结评价。预期主场优势、跨类差距和 S4 折衷均为待检验假设。

## 运行

使用 Python 3.11 或 3.12。每条命令的输出目录需为新目录。

```powershell
python -m pip install -r requirements.txt
python generate_benchmark.py --out data
python run_traditional_baselines.py tune --data data --out runs/dev
python run_traditional_baselines.py test --data data --params runs/dev/best_params.json --out runs/test
python plot_cross_matrix.py --test runs/test --out runs/report
```

默认采样率 512 Hz、长度 2048、干净信号 RMS 为 1。每类使用 64 个 Dev 父结构与 200 个 Test 父结构，每父结构在 5、10、20 dB 下各有两份独立白噪声复本。噪声按名义方差抽样，逐条输入 SNR 以实际噪声能量计算。四种方法均获知名义噪声标准差。脚本分别保存两份带 SHA-256 的 NPZ，Test 入口校验配置、开发记录指纹、波形重叠及冻结参数。小规模工程验证可通过 `--dev-parents`、`--test-parents`、`--seed` 和 `--resamples` 指定独立数据和预算。

## 实现口径

- **Wiener** 使用双边每频点的方差单位，Welch 分支先扣除白噪声底再裁剪。Oracle 谱直接使用对应干净信号的每频点功率，是使用额外信息的参考。4×4 主图以 Welch 版作为 Wiener 行，含噪与 Oracle 谱参考均写入明细和配对表。此滤波器在名义噪声模型下按各频点线性收缩，Oracle 谱的结果按实际指标报告。
- **Wavelet** 搜索 360 个候选组合，覆盖三种基、4–7 层、软/硬阈值、三种规则与五档倍率。使用周期延拓、逐细节带估阈值，保留近似系数。**TV** 使用 Condat 一维直接解。**NLM** 使用反射补边、长度固定的均匀块、已知噪声距离扣除及自身权重 1。 [Condat 算法原文](https://lcondat.github.io/publis/Condat-fast_TV-SPL-2013.pdf)
- **S1/S2/S3** 额外报告谐波拟合幅值误差、带外误差能量、局部超过真实电平包络的 RMSE、跳变点相邻差分保持率、冲击起点后十点峰值保持率，以及距各冲击至少六倍衰减时常的背景残余。S1 带外误差能量相对完整干净信号能量，S3 背景残余相对同窗口原始噪声能量。保持率以距 100% 的绝对偏差比较。
- **S4** 将复响应对齐到触发点，以已知单位冲量为力参考。前沿取记录开头 38 点，峰外频带取 10–220 Hz 中距所有真实模态频率超过 2 Hz 的频点。生成两阶时弱模态是近频对的第二支，三至四阶时单独生成弱模态。模态后端用统一的 Hankel 子空间辨识，只读取响应的固定自由衰减窗，按 0.40 Hz 容差一对一计分。严格命中要求全真模态命中且零多报，两项严格率因此相同。表中另列各目标的单独命中率，评测清单另保存同一辨识器的干净输入诊断。所有 S4 指标对应合成响应，外推到实测 EMA 须有独立证据。
- **统计** 先平均两份噪声复本，再在同一类和 SNR 内按共享父结构做 10,000 次配对 Bootstrap，报告双侧名义 95% 百分位区间。S1–S3 主场比较保留全部挑战方法及 2、4 dB 落差门。S4 报告前沿变化和结构恢复各项及其区间，便于在事先明确近频与弱模态合格阈值后检验联合判据。

主要产物为 `best_params.json`、`dev_grid.csv`、`test_metrics.csv`、`summary.csv`、`paired_comparisons.csv`、`home_advantages.csv`、两张图和 S4 汇总表。局部图固定使用每类首个 Test 父结构的首个噪声复本，避免按结果挑选记录。
