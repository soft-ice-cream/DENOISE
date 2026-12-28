# CHAT_HANDOFF

## 交接范围

这份文档用于在新的 chat 继续 `DENOISE` 项目中的单通道有色噪声解耦验证。当前主线是

`严格单通道振动响应去噪 -> 多测点联合 EMA（pLSCF + LSFD）`

本交接对应的最后一个已验证远端提交是 [`294bbc876d39ca7a3811cff75b7e0962624dff1c`](https://github.com/soft-ice-cream/DENOISE/commit/294bbc876d39ca7a3811cff75b7e0962624dff1c)。

## 研究目标

在启动任何高算力训练前，验证冻结 Teacher P 先验和精确单路噪声功率谱 `S_nn(f)` 的 HQS / DiffPIR 式数据一致性交替是否能处理 5 dB 有色噪声和短窗桁架数据。

预登记的四个变体是

- `DC_Y_outZ`
- `DC_Y_outX`
- `DC_W_outZ`
- `DC_W_outX`

其中 `Y` 表示从含噪观测初始化，`W` 表示从 `Wsingle` 暖启动，`outZ` 使用最后一次数据一致性输出，`outX` 使用最后一次 Teacher P 输出。

## 不可改变的研究约束

1. 去噪函数只接收一个测点的含噪波形 `y` 和同一测点安静段得到的 `S_nn(f)`。禁止读取其他测点波形和跨通道互谱。
2. 本轮零训练。不得更新 Teacher P、任何神经网络权重或训练状态。
3. 主路线只使用 `gate=3`。`gate=4` 只能作为独立诊断列，禁止跨 gate 平均。
4. 主谱只使用 `W`、`Mx`、`X`。`R` 只能进入压力附录，不能进入主均值或路线判定。
5. 只使用 `Q`、`T`、`F` 的既有 5 dB 切分，第三件实物继续封存。
6. 需要运行科学代码时使用 GitHub Actions。不要把本地运行结果当作科学产物。
7. 新结果必须带输入指纹、代码 SHA-256、`training=0` 和单通道声明。

## 已完成的工作

### `sc_5db_mainline`

前序审计已经修复了两个统计口径问题

- `gate=3` 与 `gate=4` 已分离，路线判断只用 `gate=3`。
- `R` 已从主路线判断中排除，只保留 `appendix_R`。

该轮最终分支为 `route_A_plus_B`，但它只代表 5 dB 归因审计，不等于本轮 sigma 解耦探针已经运行。

### `sc_sigma_decouple_probe`

目录为 [`sc_sigma_decouple_probe`](https://github.com/soft-ice-cream/DENOISE/tree/294bbc876d39ca7a3811cff75b7e0962624dff1c/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_sigma_decouple_probe)。已提交并通过 release 和独立 verify 的文件包括

- `PLAN.md`
- `inspect_teacher.py`
- `run_probe.py`
- `audit.py`
- `verify.py`
- `RESULTS_REPORT.md`
- `DECISION.md`
- `results/teacher_interface.json`
- `results/unit_test_parseval.json`
- `results/probe_status.json`
- `results/method_ledger.csv`
- `results/delta_summary.csv`
- `results/decision.json`
- `SEAL.json`

## Phase 0 接口审计结果

原生 Teacher P 接口的结论如下

- `mode_A` 可用。`TeacherP.predict` / `predict_stages` 接收单路 2048 点波形和合法 `sigma`。
- `mode_B` 可用。发布采样器有固定四步调度。
- 原生归一化常数为 `ACCELERATION_SCALE=69332.40595134764`。
- 原生归一化输入是 `y_physical / ACCELERATION_SCALE`。
- 原生归一化噪声标准差是 `sigma_physical / ACCELERATION_SCALE`。
- 原生输出乘回同一 `ACCELERATION_SCALE`。
- 合法归一化 sigma 范围是 `[0.003, 1.0]`。
- 旧 `sc_joint_ema` 的 `odd_teacher` 适配器固定使用 `sigma=0.03`，没有 sigma 参数。不要把这个旧适配器和原生 Teacher P sampler 混为一谈。

原生接口文件见 [`teacher_interface.json`](https://github.com/soft-ice-cream/DENOISE/blob/294bbc876d39ca7a3811cff75b7e0962624dff1c/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_sigma_decouple_probe/results/teacher_interface.json)。

## Parseval 单测

单测使用 256 个长度 2048 的高斯白噪声安静段和 `rfft(norm="ortho")`。

- `passed=true`
- `mean(S_nn)/sigma²=0.9968415309378027`
- 最大 Parseval 相对误差为 `4.752387938183367e-16`

结果见 [`unit_test_parseval.json`](https://github.com/soft-ice-cream/DENOISE/blob/294bbc876d39ca7a3811cff75b7e0962624dff1c/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_sigma_decouple_probe/results/unit_test_parseval.json)。单边频谱的能量恒等式使用 `[1,2,...,2,1]` 权重。这个权重只用于时域能量的 Parseval 校验，不能错误地乘到 `S_nn` 均值上。

## 当前阻断与自动决策

`sc_joint_ema` 封存中没有可恢复的单通道含噪波形 `y`、安静段 `S_nn(f)` 或 H1 波形。现有封存可以提供 calls、scores 和 pole vectors，但这些内容无法重建四个变体的输入，也无法重新送入 pLSCF / LSFD。

因此本轮没有生成伪造的 F1、matched、unmatched 或 LOH 数值。四个变体均为 `blocked_missing_waveforms`。

最终 [`decision.json`](https://github.com/soft-ice-cream/DENOISE/blob/294bbc876d39ca7a3811cff75b7e0962624dff1c/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_sigma_decouple_probe/results/decision.json) 的核心字段是

```json
{
  "branch": "unresolved",
  "decision_status": "blocked_missing_waveforms",
  "probe_status": "blocked_missing_waveforms",
  "best_variant": null,
  "b1_criteria": {"evaluated": false},
  "b2_candidate": false,
  "training": 0,
  "strict_single_channel": true
}
```

下一步是恢复已封存的单通道 `y` 和安静段 `S_nn(f)`，之后才能在 B1 和 B2 之间判定。当前不能直接把路线定为 B2，因为四个变体尚未有分数。

## 产物和验证链接

- [`method_ledger.csv`](https://github.com/soft-ice-cream/DENOISE/blob/294bbc876d39ca7a3811cff75b7e0962624dff1c/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_sigma_decouple_probe/results/method_ledger.csv)
- [`delta_summary.csv`](https://github.com/soft-ice-cream/DENOISE/blob/294bbc876d39ca7a3811cff75b7e0962624dff1c/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_sigma_decouple_probe/results/delta_summary.csv)
- [`probe_status.json`](https://github.com/soft-ice-cream/DENOISE/blob/294bbc876d39ca7a3811cff75b7e0962624dff1c/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_sigma_decouple_probe/results/probe_status.json)
- [`SEAL.json`](https://github.com/soft-ice-cream/DENOISE/blob/294bbc876d39ca7a3811cff75b7e0962624dff1c/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_sigma_decouple_probe/SEAL.json)
- [`RESULTS_REPORT.md`](https://github.com/soft-ice-cream/DENOISE/blob/294bbc876d39ca7a3811cff75b7e0962624dff1c/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_sigma_decouple_probe/RESULTS_REPORT.md)

release run 为 [52127185696](https://github.com/soft-ice-cream/DENOISE/actions/runs/52127185696)，独立 verify run 为 [52127502423](https://github.com/soft-ice-cream/DENOISE/actions/runs/52127502423)。

## 下一 chat 的执行顺序

1. 先从 `sc_joint_ema` 原始运行或 Actions artifact 中寻找含噪单通道波形、安静段记录和 `S_nn(f)`。不能从 pole vectors 反推波形。
2. 对找到的每个文件计算 SHA-256，并写入输入清单。保持 `Q/T/F`、5 dB、L4、既有切分不变。
3. 在 `run_probe.py` 中调用原生 `TeacherP.predict_stages` 作为每一层的先验输出。不要在 HQS 外层再次调用 `sampler.predict`，否则会把每一层变成四步乘四次 draws 的嵌套采样。若明确选择发布 sampler，必须单独记录 NFE 和调度口径。
4. 实现四步闭式数据一致性

   `Z=(sigma_k^2*Y + S_nn*X)/(sigma_k^2+S_nn+1e-12)`

   并使用 `rfft/irfft(norm="ortho")`。所有输入仍然是单测点数据。
5. 只运行四个预登记变体，不做事后调参。输出 `gate=3` 和 `gate=4` 分列结果，`R` 只写附录。
6. 送入既有冻结 pLSCF / LSFD 管线，补齐 `matched`、`unmatched`、F1、LOH MSE/NRMSE 和输入指纹。
7. 重新执行 `audit.py`。B1 判据只检查 `T` 的 `Mx/X` gate 3 均值、`T W`、`Q W` 和 `SC-MC/Wsingle/SC-A` 对照。若任一条件不满足才进入 B2 候选。
8. 运行 `verify.py release`，确认 gate 行数相等、R 没进主判据、Parseval 通过、SEAL 的每个结果文件 SHA-256 一致。
9. 最后运行 workflow 的 `verify` stage，并把新的远端提交和 blob 链接写入下一份交接文档。

## 禁止事项

- 不要用 `sc_5db_mainline` 的 F1 代替四个新变体的 F1。
- 不要从 `vectors.npz` 或 poles 表伪造原始波形。
- 不要把 gate 3 和 gate 4 平均。
- 不要把 `R` 加到主均值。
- 不要在没有四个变体实际分数时直接宣布 B1 或 B2。
- 不要训练或改写 Teacher P 权重。
