# 教师 P

这是 v6 至 v13 蒸馏与评测所用的冻结加速度去噪器。推理顺序为 C 的 EMA 主干、物理输入头、物理字典合成头。三份原始检查点和固定模板保存在 `weights/`，原始文件的 SHA-256 见清单。[权重和来源清单](manifest.json)

| 文件 | 内容 |
|---|---|
| `C-original.pt` | 原 C 检查点，含第 400 步的 EMA 和训练状态 |
| `C-ema.pt` | 从原检查点原样抽取的 EMA 张量，供便携推理加载 |
| `physical-input.pt` | 冻结物理输入头 |
| `physical-synthesis.pt` | 冻结物理字典合成头 |
| `TEMPLATES.npz` | 原模板库。P 使用其中的 `physical` 矩阵 |

## 推理

在仓库根目录使用安装了 NumPy 和 PyTorch 的 Python 环境。输入为原采集条件的单通道加速度，采样率 512 Hz，每条 2,048 点。波形和噪声标准差均除以 `ACCELERATION_SCALE` 归一化。正 σ 超出归一化支持域 `[0.003, 1]` 时，沿用 v13 教师的原样回退策略。

```python
from teacher_p import ACCELERATION_SCALE, load_model

model = load_model(device="cpu")
denoised = model.predict(
    acceleration / ACCELERATION_SCALE,
    noise_std / ACCELERATION_SCALE,
) * ACCELERATION_SCALE
```

`acceleration` 可为 `(2048,)` 或 `(B, 2048)` 数组。`noise_std` 可为单个标准差或与批次对应的 `(B,)` 数组。`predict_stages` 返回三个阶段的归一化波形。接口接受 `device="cuda"` 在 CUDA 上运行。

已在 PyTorch 2.6 和 NumPy 2.2 下验证 CPU 推理。64 条支持域内的原开发板记录与原实现的 CPU 回算在三个阶段均逐值一致。和历史 GPU 归档相比，最终波形的最大逐条相对 L2 差为 `3.05e-6`。另有 8 条支持域外记录通过原样回退校验。
