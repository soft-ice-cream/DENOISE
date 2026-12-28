# `sc_sigma_decouple_probe` 下一阶段执行方案（修订定稿）

## 文档定位

本方案承接以下材料：

- `CHAT_HANDOFF.md`（commit `8b0f9ce72c6cc8c54961f897c0de5863713452b3`）
- 提交 `8b0f9ce72c6cc8c54961f897c0de5863713452b3`（Phase 0 接口审计与 Parseval 单测已通过）

本方案已将定标适配层、基线双熔断、迭代伪代码与分阶段止损闸门全部内联定稿，可直接用于编码 Agent 执行与 GitHub Actions 验收。

---

## 研究目标

在启动高算力重训（路线 B）前，以零训练方式验证“冻结 `Teacher P` 白噪声先验 + 推理期精确单路噪声功率谱 $S_{nn}(f)$ 的 HQS / DiffPIR 式数据一致性交替”，能否有效处理 5 dB 有色噪声与 0.25 s 短窗实物桁架数据。

核心主线保持为：

```text
严格单通道振动响应去噪 -> 多测点联合 EMA -> pLSCF + LSFD
```

四个预登记变体保持不变：

- `DC_Y_outZ`
- `DC_Y_outX`
- `DC_W_outZ`
- `DC_W_outX`

其中 `Y` 表示从含噪观测 $y$ 初始化，`W` 表示从 `Wsingle(y)` 暖启动；`outZ` 返回最后一步数据一致性输出 $z^{(4)}$，`outX` 返回最后一步 `Teacher P` 先验输出 $x^{(3)}$。

---

## 当前状态

已完成项：

- `gate=3` 与 `gate=4` 已严格分离，主路线判定仅使用 `gate=3`；
- 跨通道相关噪声 `R` 已从主路线判定中排除，仅保留在压力附录 `appendix_R`；
- `Teacher P` 原生接口已确认支持单路 2048 点波形与合法 $\sigma$ 输入；
- 原生归一化常数为 `ACCELERATION_SCALE = 69332.40595134764`，合法归一化噪声范围为 $\sigma_{\text{norm}} \in [0.003,\, 1.0]$；
- Parseval 单测已通过，最大相对误差约为 $4.75 \times 10^{-16}$；
- 当前 `run_probe.py` 仅完成频域算子烟测，尚未执行四个变体的实测推理。

当前阻断项：仓库稀疏检出中不含原始单通道含噪波形 $y$、安静段 $S_{nn}(f)$、下游 H1 波形及 `Teacher P` 权重，当前状态为 `blocked_missing_waveforms` / `unresolved`。

---

## 不可改变的研究约束

1. **严格单通道**：去噪函数仅接收单个测点的含噪波形 $y$ 和同一测点安静段估计的 $S_{nn}(f)$，严禁读取其他测点波形或跨通道互谱。
2. **零训练**：本轮严禁更新 `Teacher P` 或任何神经网络权重（`training = 0`）。
3. **主指标铁律**：主路线判定仅使用 `gate=3`；`gate=4` 仅作为独立诊断列输出，严禁跨 `gate` 平均。
4. **主谱范围铁律**：主表与主判定仅使用 `W`、`Mx`、`X`；`R` 仅进入 `appendix_R`。
5. **数据边界**：仅使用 `Q`、`T`、`F` 的既有 5 dB 切分，第三件实物继续封存。
6. **审计与可复现**：科学推理、基线复现、pLSCF / LSFD 评测、结果生成与 `verify.py` 均由 GitHub Actions 触发并封存；所有结果必须附带输入指纹、代码 SHA-256、`training = 0` 与 `strict_single_channel = true`。
7. **禁止替代与反推**：严禁从 `vectors`、`poles` 或 `summary` 反推原始波形；严禁使用 `sc_5db_mainline` 的旧 F1 替代四个新变体的实测 F1。

---

## Phase 0：交付环境冻结与 Actions 数据通道配置（解除死锁）

1. 在干净的 delivery checkout 中执行 `git pull --ff-only`。
2. 冻结本轮配置：数据版本、`Q/T/F` 切分、5 dB 条件、L4 安静窗设置、随机种子、`Teacher P` 代码 SHA-256 及输入清单 SHA-256。
3. **明确 Actions 访问原始数据与权重的合规通道（二选一，启动前写死在 workflow 中）**：
   - **通道 A（推荐：Self-Hosted GPU Runner）**：在具备原始数据与 `Teacher P` 权重的本地 GPU 机器上挂载 GitHub Actions Self-Hosted Runner。所有推理、评测与校验均由 Actions workflow 正式触发、记录日志并生成 `SEAL.json`，既满足全流程 Actions 审计约束，又避免上传大体积文件与 CPU 超时。
   - **通道 B（纯云端 Runner + 最小输入包）**：先在本地确定性重建 Stage 1（`T` 的 `W/Mx/X` 共 36 折）最小输入包与 `Teacher P` 权重，上传至带 SHA-256 校验的私有 Release 资产或受控云存储；Actions workflow 下载并校验哈希通过后再执行推理（若触发 Stage 2，按面板分片执行防超时）。
4. 原始波形与权重**均不提交至 Git 仓库**；若所选通道无法在 Actions 中通过哈希校验加载数据与权重，则保持阻断，严禁将未经 Actions 运行的本地结果直接封存。

---

## Phase 1：输入恢复与指纹登记

直接复用 `sc_joint_ema/single.py` 与 `mc_quiet/qe_core.py` 的原始数据加载、随机种子、安静窗切分和加噪管线，确定性重建：

- 单通道含噪波形 $y$
- 同一测点安静段及噪声自谱 $S_{nn}(f)$（`norm="ortho"` 口径）
- 冻结 pLSCF / LSFD 管线所需的 H1 波形

对每个重建输入文件计算 SHA-256，写入 `results/input_manifest.json` 并登记至最终 `SEAL.json`。

---

## Phase 2：`SC-MC` 与 `Wsingle` 双基线熔断校验

在运行四个新变体之前，必须用同一套重建输入 $(y,\, S_{nn}(f))$ **同时复跑旧版 `SC-MC` 与 `Wsingle`**，并与 `sc_5db_mainline/results/method_ledger.csv` 中 `gate=3` 的**全精度封存基准值**比对（下表保留两位小数仅供人工速览，代码必须直接读取 CSV 全精度数值）：

| 面板与谱（5 dB, `gate=3`） | `SC-MC` 封存基准（锁死 $y$ + `Teacher P` + EMA） | `Wsingle` 封存基准（锁死 $S_{nn}(f)$ + EMA） | 允许最大绝对偏差 |
|---|---:|---:|---:|
| `T W` | $41.07\%$ | $39.86\%$ | $< 0.05\ \text{pp}$ |
| `T Mx` | $32.41\%$ | $39.43\%$ | $< 0.05\ \text{pp}$ |
| `T X` | $30.11\%$ | $42.14\%$ | $< 0.05\ \text{pp}$ |

- **熔断规则**：以上 6 项中**任一项**与全精度封存值的绝对偏差 $\ge 0.05\ \text{pp}$，立即中止后续变体运行，排查波形、加噪种子、安静窗或 $S_{nn}(f)$ 归一化链路。熔断未通过时保持阻断状态，不进入 B1/B2 判定。
- 将 `scmc_repro_max_abs_diff` 与 `wsingle_repro_max_abs_diff` 一并写入 `results/probe_status.json`。

---

## Phase 3：精确 $\Sigma$ 解耦实现规范

### 3.1 静态定标与单一缩放接口（严禁双重归一化）

每条样本计算一个在 $K=4$ 步迭代内保持不变的静态定标系数 $c$：

$$\sigma_{\text{eff}} = \sqrt{\operatorname{median}\!\left(S_{nn}(f)\right)}, \qquad \sigma_{\text{anchor}} = 0.05, \qquad c = \frac{\sigma_{\text{eff}}}{\sigma_{\text{anchor}}}$$

外层 4 步固定几何退火调度（物理口径）：

$$\sigma_k = \sigma_{\text{eff}} \cdot 0.25^{k/3}, \qquad k \in \{0, 1, 2, 3\}$$

**`Teacher P` 单一缩放约束（运行前必须通过往返单测）**：

- 调用原生 `TeacherP.predict_stages` 作为单步先验，严禁在外层再嵌套调用发布版 4 步 `sampler.predict`。
- 明确检查 `predict_stages(x_in, sigma_in)` 内部是否包含 `/ ACCELERATION_SCALE`：
  - **若内部接收已归一化张量**（不含 `ACCELERATION_SCALE` 除法）：直接传入 $\tilde{z}^{(k)} = z^{(k)} / c$ 与 $\tilde{\sigma}_k = \operatorname{clip}(\sigma_k / c,\, 0.003,\, 1.0)$，输出还原为 $x^{(k)} = c \cdot \text{predict\_stages}(\tilde{z}^{(k)},\, \tilde{\sigma}_k)$，**严禁**再除以 `ACCELERATION_SCALE`。
  - **若内部自带 `/ ACCELERATION_SCALE`**：传入前先乘以 $\text{ACCELERATION\_SCALE} / c$ 抵消原生常数，输出端同步反算还原。
- **哨兵断言**：由于 $\sigma_k / c$ 数学上恒等于 $\{0.0500,\, 0.0315,\, 0.0198,\, 0.0125\} \subset [0.003,\, 1.0]$，正常情况下 `clip_ratio` **必为 `0.0`**。将实际 `clip_ratio` 写入 `results/probe_status.json`，一旦 $> 0$ 立即报警排查双重缩放错误。

### 3.2 精确迭代顺序与量纲无关的数据一致性步

使用 `numpy.fft.rfft / irfft(..., norm="ortho")`，固定长度 $N = 2048$。为杜绝物理幅值极小时绝对常数 `1e-12` 造成幅值截断，数据一致性分母采用**相对量纲保护** $\varepsilon_k = 10^{-12} \cdot \max(\sigma_k^2,\, 10^{-30})$。

Agent 必须严格按以下循环顺序实现（$k = 0, 1, 2, 3$）：

```python
# 初始化
z = y.copy() if init_mode == "Y" else wsingle_denoise(y, S_nn)
Y_f = np.fft.rfft(y, n=2048, norm="ortho")

# 4 步精确 Sigma 解耦交替
for k in range(4):
    sigma_k = sigma_eff * (0.25 ** (k / 3.0))
    # Step 1: 先验去噪步（调用冻结 Teacher P，单一静态缩放 c）
    x_k = teacher_p_prior_step(z, sigma_k, c)
    # Step 2: 精确有色噪声数据一致性步（物理口径，相对防除零）
    X_f = np.fft.rfft(x_k, n=2048, norm="ortho")
    eps_k = 1e-12 * max(sigma_k ** 2, 1e-30)
    Z_f = ((sigma_k ** 2) * Y_f + S_nn * X_f) / ((sigma_k ** 2) + S_nn + eps_k)
    z = np.fft.irfft(Z_f, n=2048, norm="ortho")

# 端点输出
out = z if output_mode == "outZ" else x_k
```

---

## Phase 4：Stage 1 算力止损闸门（先跑桁架 `T`）

1. 在通过 Phase 2 双熔断后，先在 `T` 的 `W`、`Mx`、`X`（共 36 折）上运行全部 4 个预登记变体，按 `gate=3` 和 `gate=4` 严格分列输出。
2. **Stage 1 继续闸门（严格仅看 `gate=3`）**：存在变体 $M^*$ **同时**满足以下 3 条，才允许进入 Stage 2：
   - `T` 独立有色谱（`Mx, X` 均值）相对 `SC-MC` 提升 $\ge +5.0\ \text{pp}$；
   - `T` 独立有色谱（`Mx, X` 均值）相对 `Wsingle` 的差距缩小至 $\ge -2.5\ \text{pp}$，**或**绝对值超过 `SC-A` 的 $35.10\%$；
   - `T W` 不低于 `Wsingle` 的 $39.86\%$（即 $M^*|_{T\,W} - \text{Wsingle}|_{T\,W} \ge 0.0\ \text{pp}$）。
3. **Stage 1 止损落盘规则**：
   - 若 4 个变体均未满足上述 3 条（且 Phase 2 双熔断与 `clip_ratio == 0.0` 均已通过），则 B1 联合条件已明确否决。
   - **立即停止昂贵的 `QN` / `F` 全量补跑**（无需单独补跑 `Q W`），将 `probe_status.status` 置为 `completed_stage1_stop_b2`，在 `decision.json` 中正式落锤 **`train_native_colored_base`（路线 B2）**，并完成全套封存与 `verify.py` 校验。

---

## Phase 5：Stage 2 全量验证与 B1/B2 自动判定（仅 Stage 1 通过时触发）

若 Stage 1 通过，补跑 `QN` 与 `F` 的 `W`、`Mx`、`X`（`R` 仅作 `appendix_R` 输出），送入冻结 pLSCF / LSFD 管线，输出 `matched`、`unmatched`、F1、弱阶召回（`Q`）、LOH 波形 MSE/NRMSE 及全部指纹。

`audit.py` **严格仅基于 `gate=3` 且 `spectrum in ['W', 'Mx', 'X']`** 执行最终路线判定：

- **触发路线 B1（`unroll_from_teacher_p`）**：选出在 `T`（`Mx, X` 均值）上最佳的变体 $M^*$，需**同时满足**：
  1. `T`（`Mx, X` 均值）：$M^* - \text{SC-MC} \ge +5.0\ \text{pp}$，且（$M^* - \text{Wsingle} \ge -2.5\ \text{pp}$ 或 $M^* > \text{SC-A}$）；
  2. 白谱不退化：$M^*|_{T\,W} \ge \text{Wsingle}|_{T\,W}$ **且** $M^*|_{Q\,W} \ge \text{Wsingle}|_{Q\,W}$；
  3. 无跨面板灾难性崩盘：`Q`（`Mx, X` 均值）与 `F`（`W, Mx, X` 均值）上 $M^* - \text{Wsingle} \ge -2.0\ \text{pp}$。
- **触发路线 B2（`train_native_colored_base`）**：上述任一条件未满足时，登记为 B2，并将 `probe_status.status` 置为 `completed_full`。

---

## 结果文件与 `verify.py` 验收清单

需要更新或新增的轻量交付文件：

- `results/input_manifest.json`
- `results/probe_status.json`
- `results/method_ledger.csv`
- `results/delta_summary.csv`
- `results/decision.json`
- `RESULTS_REPORT.md`
- `DECISION.md`
- `SEAL.json`

`verify.py` 必须通过以下全部防回归断言：

- [ ] `probe_status.status` 为 `completed_stage1_stop_b2` 或 `completed_full`；
- [ ] `probe_status.clip_ratio == 0.0`（或显式说明异常原因）；
- [ ] `scmc_repro_max_abs_diff < 0.05` 且 `wsingle_repro_max_abs_diff < 0.05`；
- [ ] `method_ledger.csv` 与 `delta_summary.csv` 均含 `gate` 列，且 `gate=3` 与 `gate=4` 行数相等、严格分离；
- [ ] `decision.json` 主判定严格仅使用 `gate=3` 且 `spectrum in ['W', 'Mx', 'X']`，`R` 仅存在于 `appendix_R`；
- [ ] `SEAL.json` 中 `training == 0`、`strict_single_channel == true`，且所有结果文件与代码文件的 SHA-256 校验通过；
- [ ] `verify.py release` 与 Actions 独立 `verify` stage 全部通过。

---

## GitHub 交付流程

1. 在干净检出中执行 `git pull --ff-only`；
2. 仅暂存本轮轻量交付文件（严禁暂存原始波形与权重）；
3. 提交并推送至 `origin/main`，核验远端提交、`blob` 链接与 Actions 运行状态；
4. 在 `CHAT_HANDOFF.md` 中登记远端提交哈希、Actions 运行链接、随机种子、步数、交付文件路径及 SHA-256。