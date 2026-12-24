# 异谱多测点推理接口

[方案与公式](PROTOCOL.md) · [全长实测前置约定](ETH.md) · [实现](marginal_noise.py) · [小型数值检查](artifacts/mtest/tests.json) · [结果](RESULTS_REPORT.md)

## 使用什么输入

- 一次锤击的加速度矩阵，C 路同步、相同单位、相同时钟，每路 2048 点。C ≥ 2。一次只处理一个激励，不能把先后锤击直接拼成多路。给的是时域响应，不是 FRF，不能用幅值谱替代。
- 以下二选一。已知复互谱矩阵 `[1025,C,C]`，或在相同仪器设置下独立获得的噪声记录 `[段数,C,2048]`。静段的测点次序、仪器增益、采样率和归一化必须与输入一致。试验使用 8 段。不要将原响应中的衰减尾段直接认作纯噪声。
- 本接口采用实序列的单位正交 FFT。若有 `X = np.fft.rfft(noise, norm="ortho")`，则 `noise_csd[f,i,j]` 表示 `E[X[i,f] * X[j,f].conj()]`。内部频线单独存储正频一侧但不倍增。白噪声的每个对角格值应等于时域方差。不可把单边每 Hz 的 PSD 数值不经量纲转换直接送入。若只有自谱，使用对角矩阵相当于假设未建模互相关，不能无条件声称跨路独立。
- 要求 Hermitian、正定，首末频点实数。零时差去相关对很小的特征值敏感。未自动添加岭惩罚，波形或标定不满足秩条件时应停止并检查。估谱使用多个独立静段、相邻九格平滑和共轭延拓，缺少同步静段时无从检验完整互谱。
- 阳性数值检查与本次噪声注入均针对指定仿真律，不能据此把任意现场底噪当作高斯或平稳。

## 调用

在仓库的独立执行环境中使用与[检查工作流](../../../../.github/workflows/audit-spectrum-simoc2-mtest.yml)一致的 Python、依赖版本及路径，工作目录为本文件夹。网络和修正头只加载一次。下面两种调用面向同一锤，择一使用。

```python
from marginal_noise import models, predict
white_model, spectrum_heads = models()

restored_known = predict(
    white_model, spectrum_heads, response, noise_csd=K
)

restored_calibrated = predict(
    white_model, spectrum_heads, response, quiet=quiet_segments
)
```

返回物理单位下的 `[C,2048]` 去噪时程。每次调用分别送入四个测点基底的正、负观测，折算 8C 个白模型样本，并经过原 BS 谱头。单次批量调用不等于一次白模型计算。方法不依赖真实峰位、阶数、clean 或其他锤的参考频率。计算 FRF 和做模态辨识仍需要保留同步的锤击力。

默认内部噪声标准差取全通道平均噪声方差的平方根，超过模型范围时用 0.1 并还原单位。ETH 的固定物理单位约定为 `level=0.03`。它改变内部响应尺度，不能按测试峰高临时选。长记录的完整实例见 [mixed_eth.py](mixed_eth.py)，根据实际全长协方差计算窗内期望复谱，首尾全覆盖，重叠部分用归一化 Hann 窗合成。避免把多个窗当成独立测点或独立样本。

## 复算归档的异谱例子

[首分组数组](artifacts/Y00/examples.npz)保留四种结构的第一条，不按分数筛选。X 表示独立随机谱，Mx 表示两传感器模板混合，R 有延迟的共同源，W 为白。尾数 0、5 是带内目标信噪比。每组第一个父的分组下标是 0、12、24、36。例子取密集结构、0 dB、互相关噪声。

```python
import numpy as np
from marginal_noise import models, predict

white_model, spectrum_heads = models()
with np.load("artifacts/Y00/examples.npz", allow_pickle=False) as z:
    q = slice(*z["bounds"][3:5])
    y = z["R0_raw"][q]
    expected = z["R0_M"][q]
    result = predict(white_model, spectrum_heads, y, noise_csd=z["K_R0_36"])
    rel = np.linalg.norm(result-expected) / np.linalg.norm(expected)
    print(rel)
```

归档的 `x` 是干净仿真，`F` 是公共冲击的力谱，逐条物理力谱还需按[对应结构](artifacts/Y00/parents.json)的 impulse 乘缩放。估计版的 `E_R0_36` 是通过独立底噪得到的复互谱矩阵，可用它单独调用并与 `R0_eM` 比较。运算顺序和硬件可能导致小的 FP32 波动。优先看同批输出和条件配对，不能只比较最后的二进制摘要。
