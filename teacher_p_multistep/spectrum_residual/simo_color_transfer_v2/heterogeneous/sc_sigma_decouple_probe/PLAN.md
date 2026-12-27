# `sc_sigma_decouple_probe` 冻结执行计划

本轮只做零训练的单通道接口审计、精确单路频域数据一致性算子烟测，以及预登记变体的可运行性判定。主路线严格使用 `gate=3` 和 `W/Mx/X`，`gate=4` 独立保留，`R` 只进入附录。只使用 `Q`、`T`、`F` 的既有 5 dB 切分，第三件实物继续封存。

## 冻结约束

- 推理接口只接收一个测点的 `y` 和同一测点安静段得到的 `S_nn(f)`。
- 不读取其他测点波形或跨通道互谱。
- 不更新 Teacher P、任何神经网络权重或训练状态。
- 频域算子使用 `numpy.fft.rfft/irfft(..., norm="ortho")`，`N=2048`。
- 四个预登记 ID 为 `DC_Y_outZ`、`DC_Y_outX`、`DC_W_outZ`、`DC_W_outX`。

## 执行边界

Phase 0 先审计仓库中的实际 Teacher P 接口。只有在接口暴露任意 `sigma_k` 或明确的原生离散调度时才运行四个变体。若接口不能满足这一条件，`run_probe.py` 只运行数学算子烟测，四个变体写入 `blocked_interface`，不生成伪造的 F1、根数或 LOH 结果。`audit.py` 将路线封存为 B2 候选，后续训练仍需单独授权和预登记。

所有结果由 `verify.py` 独立检查。发布封存包含结果文件 SHA-256、`training=0`、`strict_single_channel=true` 和输入代码指纹。
