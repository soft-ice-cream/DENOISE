# Conv-CP-1D v14 实验归档

本目录保存 v14 实验源码和八份训练断点。断点包含模型权重、Adam 状态和训练批次记录。[文件清单与 SHA-256](MANIFEST.json)

## 训练断点

| 训练配置 | 种子 | 4,000 步 | 8,000 步 |
|---|---:|---|---|
| 原域困难锤击占 15% | 17 | [下载](training/warmup/seed_17/step_04000.pt) | [下载](training/warmup/seed_17/step_08000.pt) |
| 原域困难锤击占 15% | 29 | [下载](training/warmup/seed_29/step_04000.pt) | [下载](training/warmup/seed_29/step_08000.pt) |
| 原域困难锤击占 22.5% | 17 | [下载](training/warmup_retry/seed_17/step_04000.pt) | [下载](training/warmup_retry/seed_17/step_08000.pt) |
| 原域困难锤击占 22.5% | 29 | [下载](training/warmup_retry/seed_29/step_04000.pt) | [下载](training/warmup_retry/seed_29/step_08000.pt) |

从仓库根目录运行以下代码可读取第一个种子的首轮正式端点。

```python
from pathlib import Path
import torch

path = Path("conv_cp_runs/mechanical_v14_01/training/warmup/seed_17/step_08000.pt")
checkpoint = torch.load(path, map_location="cpu", weights_only=True)
model_weights = checkpoint["models"]["warm"]
optimizer_state = checkpoint["optimizers"]["warm"]
```

完整复跑需在原 Conv-CP 实验工作区准备历史代码、v13 Hot 检查点、冻结的物理采集器与评分器，以及相应数据。在该环境中，零训练校验入口为 [v14_preflight.py](program/v14_preflight.py)，开发训练入口为 [v14_resume.py](program/v14_resume.py)。

## 实验结果

原域 512 Hz、2,048 点上，两个 v13 Hot 模型的 6,144 条输出逐值复现。跨网格的 65 项已知物理控制通过。两轮各训练 8,000 步，两个种子共计 32,000 次参数更新。

| 原域 10 dB 近频完整恢复 | 种子 17 | 种子 29 |
|---|---:|---:|
| v13 Hot 起点 | 136/384 | 124/384 |
| 首轮正式端点 | 50/384 | 59/384 |
| 补救轮正式端点 | 56/384 | 52/384 |

开发实验按原域止损判据结束。以上断点对应预热与补救实验的端点。
