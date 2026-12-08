# Conv-CP-1D v13 Hot 与 v14 模型

从本仓库根目录可直接加载推理包。运行环境为 Python 3.10 及以上，依赖 PyTorch、NumPy、SciPy。导出使用 Python 3.10、PyTorch 2.6、NumPy 2.2、SciPy 1.15。

| 加载名称 | 种子 17 | 种子 29 | 模型状态 |
|---|---:|---:|---|
| `v13-hot` | 24,000 步 | 24,000 步 | 512 Hz、2,048 点的独立确认模型 |
| `v14-warmup` | 8,000 步 | 8,000 步 | 支持变网格的首轮预热版本。原域开发板未达到预定门槛 |
| `v14-warmup-retry` | 4,000 步 | 4,000 步 | 提高原域锤击占比的补救预热快照 |

v13 Hot 在各 2,048 条独立近频记录上恢复 680、619 条，两个种子均通过五项工程条件。v14 支持 256、512、1,024 和 2,048 Hz，可按输入长度生成物理字典，已验证到 8,192 点。版本、训练步数、原始断点和推理权重的 SHA-256 见权重清单。权重是包含模型参数与缓冲区的 PyTorch `state_dict`。[权重清单](weights/manifest.json) · [训练参数](training_config.json)

## 推理

输入为单通道加速度波形，`sigma` 为与波形同单位的已知高斯噪声标准差。已按训练尺度归一化的信号使用默认 `scale=1`。对于原仿真振幅，传入 `scale=DATA_SCALE`，模型在内部归一化并还原输出振幅。真实仪器的数据使用相应的预先标定尺度。归一化后 σ 的适用区间为 0.003 到 1，区间外返回输入波形。

```python
import numpy as np
from conv_cp_release import load_model, predict

model = load_model("v13-hot", seed=17, device="cpu")
wave = np.load("wave.npy", allow_pickle=False)
clean = predict(model, wave, sigma=0.08, fs=512)
np.save("denoised.npy", clean)
```

`predict` 接受一条波形或形状为 `[批量, 样点数]` 的等长批次。v14 取样率应与输入一致，例如用 `load_model("v14-warmup", seed=17)` 和 `fs=1024` 处理 1,024 Hz、4,096 点数据。模型通过对输入求导生成输出，请让推理代码运行在常规 PyTorch 上下文中。`predict` 在内部管理求导。
