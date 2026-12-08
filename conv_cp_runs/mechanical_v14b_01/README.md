# Conv-CP-1D v14b

这一轮从同种子的冻结 v13 Hot 出发，对比原域与混合批次上的 clean 和物理教师 P 监督。每对实验用同一批带噪记录和同一优化器参数。混合流沿用 v14 补救轮，原域合格困难锤击观测占 22.5%。[执行方案](../../conv_cp_1d_v14b_teacher_retained_crossgrid_plan_refined.md) · [结果](RESULTS.md) · [文件与断点清单](MANIFEST.json)

## 读取权重

断点采用 PyTorch 格式，包含每个训练臂的权重、Adam 状态和逐批记录。清单给出相对于本目录的文件路径、训练臂、种子、步数、字节数和 SHA-256。沿用的 v14 原始 clean 断点位于相邻归档目录。[v14 clean 断点](../mechanical_v14_01/README.md)

```python
import torch

snapshot = torch.load("step_08000.pt", weights_only=True, map_location="cpu")
print(snapshot["config"], list(snapshot["models"]))
weights = snapshot["models"]["P"]
adam = snapshot["optimizers"]["P"]
```

## 在另一台电脑上推理

便携入口复用已经发布的 `conv_cp_release`。从 GitHub 取该分支，在 Python 的模块搜索路径中加入包含 `conv_cp_release` 的目录。依赖 PyTorch、NumPy 和 SciPy。[推理包及依赖](https://github.com/soft-ice-cream/DENOISE/blob/28b355c7a7fdabfd06d1d78a256e3c7dcc5a3277/conv_cp_release/README.md)

以下命令从仓库根目录运行。输入 NPZ 含 `raw`、`sigma` 和可选 `id`。默认按训练尺度归一化输入，单位或量纲不同的记录应传入对应标定的 `--scale`。本例使用混合实验种子 17 的教师端点，采样率应与输入一致。

```powershell
git clone --branch codex/conv-cp-1d-v13-v14 https://github.com/soft-ice-cream/DENOISE.git ../DENOISE-inference
$env:PYTHONPATH = (Resolve-Path '../DENOISE-inference').Path
python conv_cp_runs/mechanical_v14b_01/program/v14b_inference.py conv_cp_runs/mechanical_v14b_01/training/mixed/seed_17/step_08000.pt observations.npz predictions.npz --arm P --fs 512
```

## 复跑实验

在装有 CUDA 的原实验工作区，准备 v13 Hot、v14 混合父库、物理教师与其标定文件，以及冻结的 Route 3 读出器。协议保存来源哈希及原工作区路径，迁移到不同路径时需按哈希恢复资产定位。历史环境为 Python 3.10、PyTorch 2.6.0+cu124、NumPy 2.2 和 SciPy 1.15。

从原工作区根目录运行。第一条命令完成开发实验与条件补救，第二条命令按开发决策执行门控残差或独立确认，然后核验断点和报告。

```powershell
python -u conv_cp_runs/mechanical_v14b_01/program/v14b_run.py --workers 6
python -u conv_cp_runs/mechanical_v14b_01/program/v14b_finish.py --workers 6
```
