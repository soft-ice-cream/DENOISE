# `sc_sigma_decouple_probe` 下一阶段执行方案

## 文档定位

本方案承接以下材料：

- [CHAT_HANDOFF.md](https://github.com/soft-ice-cream/DENOISE/blob/8b0f9ce72c6cc8c54961f897c0de5863713452b3/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_sigma_decouple_probe/CHAT_HANDOFF.md)
- [提交 `8b0f9ce72c6cc8c54961f897c0de5863713452b3`](https://github.com/soft-ice-cream/DENOISE/commit/8b0f9ce72c6cc8c54961f897c0de5863713452b3)
- 本地建议稿 `C:\复现\sc_sigma_decouple_probe.md`

用户请求是理解研究状态并确定下一步方案。交接文档中的实验约束作为执行边界，本地建议稿中的定标和分阶段闸门作为待验证的执行设计。

## 研究目标

在进行高算力训练前，验证冻结 Teacher P 先验和精确单路噪声功率谱 `S_nn(f)` 的 HQS / DiffPIR 式数据一致性交替，能否处理 5 dB 有色噪声和短窗桁架数据。

主线保持为：

```text
严格单通道振动响应去噪 -> 多测点联合 EMA -> pLSCF + LSFD
```

四个预登记变体保持不变：

- `DC_Y_outZ`
- `DC_Y_outX`
- `DC_W_outZ`
- `DC_W_outX`

`Y` 从含噪观测初始化，`W` 从 `Wsingle` 暖启动，`outZ` 返回最后一次数据一致性输出，`outX` 返回最后一次 Teacher P 输出。

## 当前状态

已有工作包括：

- `gate=3` 与 `gate=4` 已分离，路线判断只使用 `gate=3`
- `R` 已从主路线判断中排除，仅保留压力附录
- Teacher P 原生接口支持单路 2048 点波形和合法 sigma
- 原生归一化常数为 `ACCELERATION_SCALE=69332.40595134764`
- 合法归一化 sigma 范围为 `[0.003, 1.0]`
- Parseval 单测通过，最大相对误差约为 `4.75e-16`
- 当前 `run_probe.py` 只完成频域算子烟测，尚未运行四个变体

当前阻断是封存中没有可恢复的单通道含噪波形 `y`、安静段 `S_nn(f)` 和下游所需 H1 波形。现有 calls、scores、pole vectors 和 summary 不能替代这些输入。当前决策保持为 `blocked_missing_waveforms` 和 `unresolved`。

## 不可改变的研究约束

1. 去噪函数只接收一个测点的含噪波形 `y` 和同一测点安静段得到的 `S_nn(f)`。
2. 禁止读取其他测点波形和跨通道互谱。
3. 本轮零训练，不更新 Teacher P、神经网络权重或训练状态。
4. 主路线只使用 `gate=3`，`gate=4` 作为独立诊断列。
5. 主谱只使用 `W`、`Mx`、`X`，`R` 只能进入 `appendix_R`。
6. 只使用 `Q`、`T`、`F` 的既有 5 dB 切分，第三件实物继续封存。
7. 科学代码运行、结果生成和最终验证使用 GitHub Actions。
8. 结果必须带输入指纹、代码 SHA-256、`training=0` 和 `strict_single_channel=true`。
9. 禁止从 vectors、poles 或 summary 反推原始波形。
10. 禁止使用 `sc_5db_mainline` 的 F1 代替四个新变体的实测 F1。

## Phase 0 交付环境和实验冻结

1. 在干净的 delivery checkout 中执行 `git pull --ff-only`。
2. 冻结本轮运行配置，至少包括数据版本、Q/T/F 切分、5 dB 条件、L4 设置、随机种子、Teacher P 代码 SHA-256 和输入文件 SHA-256。
3. 本地 GPU 可以用于输入恢复准备。科学推理、基线复现、pLSCF / LSFD 评测、结果生成和 `verify.py` 验证必须落在 Actions 运行中。
4. 任何无法由 Actions 访问的数据或权重都视为运行阻断，不能把本地结果直接封存为科学产物。

## Phase 1 输入恢复和指纹登记

从 `sc_joint_ema` 原始运行或 Actions artifact 中恢复或确定性重建：

- 单通道含噪波形 `y`
- 同一测点安静段
- 安静段噪声自谱 `S_nn(f)`
- 冻结 pLSCF / LSFD 管线需要的 H1 波形

重建时直接复用 `sc_joint_ema/single.py`、`mc_quiet/qe_core.py` 的数据加载、随机种子、安静窗切分和加噪管线。每个输入文件计算 SHA-256，写入输入清单和最终 `SEAL.json`。原始波形和 Teacher P 权重保留在运行环境或 Actions artifact，不提交到 GitHub。

## Phase 2 SC-MC 基线熔断

运行四个新变体前，先用重建的 `(y, S_nn)` 复跑旧版 SC-MC，并检查 `T`、`gate=3` 的封存基准：

| 面板与谱 | SC-MC 基准 |
|---|---:|
| `T W` | `41.07%` |
| `T Mx` | `32.41%` |
| `T X` | `30.11%` |

三项中任一项与封存值的绝对偏差达到或超过 `0.05 pp`，立即停止后续变体运行，排查波形、加噪种子、安静窗和 EMA 管线。基线未通过时，状态保持为阻断状态，不进入 B1 或 B2 判定。

## Phase 3 sigma 解耦实现

### 外层调度

每条样本使用四步、固定的几何退火：

```text
sigma_k = sigma_eff * 0.25^(k/3),  k = 0, 1, 2, 3
```

附件建议的有效噪声尺度为：

```text
sigma_eff = sqrt(median(S_nn))
sigma_anchor = 0.05
c = sigma_eff / sigma_anchor
```

`c` 在一条样本的四步迭代内保持不变。该适配层需要在运行前写入清单，并用原生 `ACCELERATION_SCALE` 做归一化和往返单测，防止物理量纲与模型归一化重复或遗漏。所有 `sigma_k / c` 的 clip 情况记录到 `results/probe_status.json` 的 `clip_ratio`。

### Teacher P 调用

每个外层步骤调用原生 `TeacherP.predict_stages` 作为先验输出。禁止在 HQS 外层再次调用发布版 `sampler.predict`，避免形成四步乘四次 draws 的嵌套采样。若接口审计发现必须使用发布 sampler，需要单独登记 NFE、调度和随机种子。

### 物理口径数据一致性

频域数据一致性始终在物理口径计算：

```text
Z_k(f) = (sigma_k^2 * Y(f) + S_nn(f) * X_k(f))
         / (sigma_k^2 + S_nn(f) + 1e-12)
```

使用 `numpy.fft.rfft/irfft(..., norm="ortho")`，长度固定为 `N=2048`。`Y`、`X_k`、`S_nn` 和 `sigma_k^2` 必须保持同一物理量纲。

## Phase 4 Stage 1

先运行 `T` 的 `W`、`Mx`、`X`，四个变体均输出 `gate=3` 和 `gate=4` 独立结果。主闸门只看 `gate=3`。

继续 Stage 2 的条件是存在变体满足全部条件：

1. `T` 的独立有色谱 `Mx/X` 均值相对 SC-MC 提升至少 `+5.0 pp`
2. 相对 `Wsingle` 的差距缩小到至少 `-2.5 pp`，或超过 SC-A 的 `35.10%`
3. `T W` 不低于 `Wsingle` 的 `39.86%`

若 Stage 1 未达到条件，停止昂贵的 `QN/F` 全量补跑。按照交接文档的 B1 判据，最终落 B2 前补齐或核对冻结的 `Q W` 条件。确认输入链路和量纲均通过后，`decision.json` 才能将路线记为 `train_native_colored_base`。

## Phase 5 Stage 2

只有 Stage 1 通过才补跑 `QN` 与 `F` 的 `W`、`Mx`、`X`。`R` 仅作为附录输出。随后送入冻结的 pLSCF / LSFD 管线，补齐：

- `matched`
- `unmatched`
- F1
- LOH MSE / NRMSE
- 输入指纹和代码指纹

最终路线判定仍只使用 `gate=3` 和 `W/Mx/X`。

## 结果文件和验收

需要更新或新增的轻量文件包括：

- `results/probe_status.json`
- `results/method_ledger.csv`
- `results/delta_summary.csv`
- `results/decision.json`
- `results/input_manifest.json`
- `RESULTS_REPORT.md`
- `DECISION.md`
- `SEAL.json`

验收条件如下：

- `probe_status.status` 为 `completed_stage1_stop_b2` 或 `completed_full`
- `probe_status.clip_ratio` 已记录
- `scmc_repro_max_abs_diff < 0.05`
- ledger 和 delta 表均有 `gate` 列，`gate=3` 与 `gate=4` 行数相等且严格分离
- `decision.json` 的主判定只使用 `gate=3` 和 `W/Mx/X`
- `R` 只出现在 `appendix_R`
- `SEAL.json` 中 `training=0`、`strict_single_channel=true`
- `verify.py release` 通过
- Actions 的独立 `verify` stage 通过
- `SEAL.json` 中每个结果文件和代码文件的 SHA-256 校验通过

## GitHub 交付

本轮为方案文档交付，不执行科学实验，也不上传权重。实际实验轮次遵循以下顺序：

1. 在干净检出中 `git pull --ff-only`
2. 只暂存本轮交付文件
3. 提交并推送到 `origin/main`
4. 核验远端提交、blob 链接和 Actions 运行
5. 在交接文档中记录远端提交、验证运行、种子、步数、文件路径和 SHA-256

若未来进入训练轮次，额外上传最终权重和保留的里程碑断点，并记录种子、步数、路径和 SHA-256。当前零训练轮次不产生权重交付。

## 已知风险和处理决定

- 当前本地工作树是无提交、无远端配置且包含大量未跟踪文件的工作目录，不能直接作为交付检出使用。
- 本地建议稿要求本地 GPU 直接运行科学代码，与交接文档的 Actions 约束存在冲突。本方案优先遵循交接文档，保留本地 GPU 作为输入恢复辅助。
- 静态 `c` 定标尚未通过真实数据验证。本方案将其作为预注册适配层，先做量纲往返单测，再运行正式结果。
- Stage 1 失败只触发算力止损。最终 B2 记录仍需满足交接文档要求的 `Q W` 核对和完整验收。
