# Conv-CP-1D 整段一维去噪

输入为一维实信号和同量纲、已知的白高斯噪声标准差 σ。模型对整段做多尺度卷积，用同一组权重做精确伴随。固定参数时，输出是凸势能的梯度，Jacobian 对称正定，散度可解析计算。逐条 SURE 模式只用这一条含噪波形拟合。监督模式用训练对拟合参数，按验证误差选择 checkpoint，再以冻结权重推理。

## 在仓库根目录运行

使用 Python 3.10 或以上、NumPy 1.26 或以上、PyTorch 2.4 或以上。有 PyTorch 的 Python 环境即可运行前向和训练。默认在 CPU 上以 float64 和单线程运行。用 `--device cuda` 可在已安装 CUDA 版 PyTorch 的机器上试跑。每个命令需要单独的输出目录。

```powershell
$run = ".\conv_cp_runs\demo"
python -B -m unittest discover -s conv_cp_1d/tests -p "test_*.py" -v
python -B -m conv_cp_1d make-fixture --out "$run/data"
python -B -m conv_cp_1d train --train "$run/data/train.npz" --val "$run/data/val.npz" --epochs 2 --out "$run/train"
python -B -m conv_cp_1d predict --mode frozen --checkpoint "$run/train/best.pt" --input "$run/data/test.npz" --out "$run/frozen"
python -B -m conv_cp_1d predict --mode sure --steps 3 --input "$run/data/test.npz" --out "$run/sure"
python -B -m conv_cp_1d bench --panel fixture --input "$run/data/test.npz" --methods raw conv_sure conv_frozen haar_sure_v1 fft_wiener_v1 --checkpoint "$run/train/best.pt" --steps 3 --out "$run/bench"
```

不传 `--steps` 时，单条 SURE 默认对每条记录运行 100 次 Adam 更新，学习率 0.003。监督训练默认 20 个 epoch，batch size 16，学习率 0.001。模型默认用 `same`、`tanh` 势能和 `(16,16),(48,16),(128,16)` 三组（长度、通道数）。逐条拟合的阈值初值用输入长度，监督训练用训练集长度或配置中的 `reference_length`。

可用 `--config settings.json` 调整核长、参数和训练预算。下面的设置适合长度至少 32 的记录。显式 CLI 参数优先。冻结模式从 checkpoint 读取模型设置与 dtype。

```json
{
  "model": {"kernel_groups": [[8, 8], [16, 8], [32, 8]], "boundary": "circular", "potential": "debias", "reference_length": 256},
  "sure": {"steps": 40, "lr": 0.003, "seed": 0},
  "train": {"epochs": 10, "batch_size": 8},
  "threads": 1
}
```

模型边界可选 `valid`、`same`、`circular`。`same` 零填充，偶数核多一个右侧填充点。`circular` 对循环移位等变。`debias` 是标量通道尾部偏移趋零的对照势能。

## 机械 Q1 对照

把原 `Route3_Test_Code.zip` 解压到任意目录，令 `$route3` 指向其中的 `route3_test_code`。输入重建使用其 `requirements.txt` 中的 NumPy 和 SciPy 版本。重建脚本先核对冻结数据的数组指纹。

```powershell
$route3 = "C:/path/to/route3_test_code"
python -B "$route3/portable/rebuild_inputs.py" --panels q1 --out "$run/mech_input"
python -B -m conv_cp_1d bench --panel q1 --route3-root "$route3" --input "$run/mech_input/q1.npz" --methods raw conv_sure lse_sub_cyclic4 haar_sure_v1 fft_wiener_v1 --steps 3 --limit 1 --out "$run/q1_smoke"
```

Q1 面板有 3,716 条记录。若已有经原入口校验的 `q1.npz`，可以直接传给 `--input`。`--limit 1` 按输入顺序取第一条。已有正式子集清单时用 `--ids FILE` 按 UTF-8 文件中的 ID 顺序选取。正式评测应固定方法、子集及更新预算。Q1 报告第 38 点前后的 MSE，两段分别使用 `[:38]` 和 `[38:]`。原 LSE-SUB-CYCLIC4 源文件来自指定的 Route 3 代码包，其 SHA-256 写入评测记录。

`haar_sure_v1` 是分层 SURE 选阈值的正交 Haar 软阈值参考实现。`fft_wiener_v1` 用正交归一化 FFT、循环 9 点功率平滑以及 Wiener 形式的估计增益。原八类面板或其他成对面板提供下述 NPZ 后即可接入。

## 文件格式与结果

- 输入 NPZ 使用 `id[M]`（唯一字符串）、`raw[M,N]`、`sigma[M]`。监督训练、验证和评分需要 `clean[M,N]`，可选 `parent[M]`、`group[M]` 和名义分贝数 `snr[M]`。训练、验证和测试应按父信号分组。命令用固定噪声标准差，保留波形单位。
- `predict` 输出 `predictions.npz`、`records.csv` 和 `run.json`。`bench` 输出各方法的 `<method>/predictions.npz`，外加统一的 `records.csv`、`summary.csv` 和 `run.json`。预测 NPZ 的三个数组为 `id`、`sigma` 和 `prediction_normalized`，后者沿用仓库命名，数值和输入同量纲。
- `summary.csv` 的 `delta_mse` 为该方法减去原观测的逐记录每点 MSE 差，负值表示改善。统计包括尝试数、完成数、失败数和使用已记录最优参数回退的条数。SNR 的零能量或零误差情形用状态列标记。
- `div_frozen`、`sure_total`、`sure_per_point` 使用当前参数冻结时的解析散度。逐条拟合后的真实误差用成对真值评分。Q1 的 LSE 原始窗口 SURE 诊断使用 `window_` 前缀。

Python 调用示例

```python
import numpy as np
import torch
from conv_cp_1d import ConvCP1D, FitConfig, ModelConfig, denoise_sure, sure_per_record

y = np.random.default_rng(3).normal(size=256)
config = ModelConfig(boundary="same")
prediction, info = denoise_sure(y, 0.25, config, FitConfig(steps=10))

model = ConvCP1D(config, dtype=torch.float64)
t = torch.from_numpy(y)
estimate, div = model.forward_with_divergence(t, 0.25)
sure = sure_per_record(estimate, t, div, 0.25)
```
