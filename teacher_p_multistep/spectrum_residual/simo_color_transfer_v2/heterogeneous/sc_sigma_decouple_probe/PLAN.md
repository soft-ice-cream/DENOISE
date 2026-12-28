# `sc_sigma_decouple_probe` 通道 A 零占位符落地规范（基于源码对齐定稿）

**适用范围**：承接 commit `2f14c631`，彻底移除 `prepare_inputs.py` 空壳、`SIGMA_TEACHER_READY` 占位开关以及 `audit.py` 的硬编码分支，直接复用仓库内 `sc_joint_ema/bench.py` 确定性数据与 `pLSCF + LSFD` 评测闭环，在本地 Self-Hosted GPU Runner 上跑出真实 `gate=3` / `gate=4` 实测结果。

---

## 一、源码审计确认的 3 条核心对齐铁律（Agent 严禁违背）

1. **严禁调用 `TeacherP.predict_stages()["physical_synthesis"]`，必须调用 `net._control` + 奇对称化**
   * `teacher_p/model.py` 中后两段（`physical_input`、`physical_synthesis`）的频域词典头硬编码了 `BAND = slice(40, 881)`（对应 4 s 网格的 10–220 Hz），在 0.25 s 短窗桁架 `T`（$\Delta f = 4\ \text{Hz}$）上会严重错位。
   * `sc_joint_ema/single.py` 与 `mc_quiet/qe_core.py` 中的 `SC-MC`（代号 `C`）实际调用的是第一段全频段 EDM 主干 `net._control(raw, sigma)`（内部**不除** `ACCELERATION_SCALE`，原生支持任意连续 $\sigma \in [0.003,\, 1.0]$），并外包奇对称化：
     $$D_{\text{odd}}(v, \sigma) = \frac{1}{2}\Big(\text{net.\_control}(v, \sigma) - \text{net.\_control}(-v, \sigma)\Big)$$
   * 本轮精确 $\Sigma$ 解耦的先验步必须统一封装为 `odd_control(net, z / c, sigma_norm)`，与 `SC-MC` 严格同底座、同全频段口径。

2. **直接复用 `sc_joint_ema/bench.py` 内置数据与评测闭环（废弃扁平 `files/{index}_y.npy`）**
   * **输入装载与加噪**：实物 `T0, T1, F0..F3` 由 `panel.preparation(part)` 装载，仿真 `Q00..Q11` 由 `sources.parent(80700 + k, i)` 确定性生成；5 dB 含噪观测与单通道 L4 噪声谱直接调用：
     ```python
     J, log = panel.shots(pn, uid, site, x, b, 5, w)
     obs = np.stack([v for v, k in J])
     S = single.quiet(pn, uid, b, J, log)['L4']
     ```
     并保留与旧归档一致的输入指纹断言：`assert ps.digest(obs) == r['Y']`。
   * **尺度零换算**：`qe_core.periodograms` 输出的 `S` 已为正交 `rfft(..., norm="ortho")` 口径的双边方差，可直接代入频域数据一致性公式，无需乘除 $N$ 或 $2$。
   * **下游冻结评测**：直接复用 `ps.tx` $\to$ `ps.p.weighted(spectra, F, [i, j])` $\to$ `chains.trace` $\to$ `mfscore.estimate_modes` $\to$ `cross_validation.grade`，并将 `f1 * 100` 转为百分制与 `sc_5db_mainline` 对齐。

3. **`Wsingle` 与 `SC-MC` 严格同源**
   * `Wsingle`（`Ws`）与 `DC_W_outZ` / `DC_W_outX` 的暖启动统一复用 `single.py` 逻辑：
     ```python
     s = np.sqrt((2 * k.sum(1) - k[:, 0] - k[:, -1]) / 2048)
     d = k / s[:, None] ** 2
     ws = adapter.wiener(u, s, d)
     ```
   * `SC-MC`（`C`）统一复用 `z = 0.03 * u / s[:, None]` $\to$ `odd_control(net, z, 0.03)` $\to$ 还原乘 `s[:, None] / 0.03`。

---

## 二、本机 Self-Hosted GPU Runner 准备（人工操作）

1. 在仓库 `Settings` $\to$ `Actions` $\to$ `Runners` $\to$ `New self-hosted runner`（Windows / x64）注册，解压至仓库外独立目录（如 `D:\actions-runner`）。
2. 运行 `config.cmd` 时：
   * 自定义标签（Labels）务必包含 **`gpu`**（如 `gpu,cuda`）；
   * 公开仓库安全红线：`Run runner as service` **必须选 `N`**，仅在开跑前手动执行 `.\run.cmd`，跑完封存后按 `Ctrl+C` 关闭。
3. 确认本机 `Teacher P` 权重目录完整可用（默认路径：`C:/Users/89516/Documents/ChatGPT/denoise/.github-delivery-v14/teacher_p/weights`，内含 `C-ema.pt`、`physical-input.pt`、`physical-synthesis.pt`、`TEMPLATES.npz`）。

---

## 三、Workflow 完整改造（`.github/workflows/audit-spectrum-simoc2-sigma.yml`）

* `stage` 选项恢复为 `[preflight, release, verify]`；
* 将 `input_root` 替换为 `teacher_weights_dir`（指向本机 `teacher_p/weights` 目录，运行期由脚本按 `teacher_p/manifest.json` 校验 SHA-256 加载，严禁提交至仓库）；
* `audit` 作业在 `self_hosted` 时路由至 `["self-hosted", "gpu"]`，`proof` 作业留在云端 `ubuntu-24.04` 完成独立校验与封存推送。

```yaml
name: Sigma decouple probe

on:
  workflow_dispatch:
    inputs:
      stage:
        description: "Execution stage (preflight, release, or verify)"
        required: true
        default: "release"
        type: choice
        options:
          - preflight
          - release
          - verify
      data_channel:
        description: "Data access channel"
        required: true
        default: "self_hosted"
        type: choice
        options:
          - self_hosted
          - none
      teacher_weights_dir:
        description: "Local Teacher P weights directory (self_hosted only)"
        required: false
        default: "C:/Users/89516/Documents/ChatGPT/denoise/.github-delivery-v14/teacher_p/weights"
        type: string
      python_bin:
        description: "Local Python executable with CUDA PyTorch (self_hosted only; blank uses python)"
        required: false
        default: ""
        type: string

permissions:
  contents: write

env:
  PROBE_DIR: teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_sigma_decouple_probe

jobs:
  audit:
    if: ${{ inputs.stage != 'verify' }}
    runs-on: ${{ inputs.data_channel == 'self_hosted' && fromJSON('["self-hosted", "gpu"]') || 'ubuntu-24.04' }}
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4
        with:
          fetch-depth: 1

      - name: Setup Python (cloud only)
        if: ${{ inputs.data_channel != 'self_hosted' }}
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install minimal dependencies (cloud only)
        if: ${{ inputs.data_channel != 'self_hosted' }}
        run: python -m pip install --upgrade pip numpy pandas scipy

      - name: Verify local GPU environment (self_hosted only)
        if: ${{ inputs.data_channel == 'self_hosted' }}
        shell: bash
        run: |
          PY="${{ inputs.python_bin }}"
          if [ -z "$PY" ]; then PY="python"; fi
          "$PY" -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

      - name: Run Phase 0-5 Sigma decouple probe
        shell: bash
        env:
          SIGMA_DATA_CHANNEL: ${{ inputs.data_channel }}
          TEACHER_WEIGHTS_DIR: ${{ inputs.teacher_weights_dir }}
          SIGMA_STAGE: ${{ inputs.stage }}
        run: |
          PY="${{ inputs.python_bin }}"
          if [ -z "$PY" ]; then PY="python"; fi
          "$PY" "$PROBE_DIR/inspect_teacher.py"
          "$PY" "$PROBE_DIR/run_probe.py"
          "$PY" "$PROBE_DIR/audit.py"
          "$PY" "$PROBE_DIR/verify.py" check

      - name: Upload lightweight probe results (strict whitelist)
        uses: actions/upload-artifact@v4
        with:
          name: sigma-decouple-probe
          path: |
            ${{ env.PROBE_DIR }}/results/
            ${{ env.PROBE_DIR }}/RESULTS_REPORT.md
            ${{ env.PROBE_DIR }}/DECISION.md
          if-no-files-found: error

  proof:
    needs: audit
    if: ${{ always() && (inputs.stage == 'verify' || needs.audit.result == 'success') }}
    runs-on: ubuntu-24.04
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4
        with:
          fetch-depth: 0

      - name: Setup Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install verification dependencies
        run: python -m pip install --upgrade pip numpy pandas

      - name: Download lightweight probe results
        if: ${{ inputs.stage != 'verify' }}
        uses: actions/download-artifact@v4
        with:
          name: sigma-decouple-probe
          path: ${{ env.PROBE_DIR }}

      - name: Run verification and generate SEAL.json
        env:
          SIGMA_STAGE: ${{ inputs.stage }}
          GITHUB_RUN_ID: ${{ github.run_id }}
        run: |
          python "$PROBE_DIR/verify.py" ${{ inputs.stage }}

      - name: Commit and push sealed lightweight results
        if: ${{ inputs.stage == 'release' }}
        run: |
          git config user.name "github-actions[bot]"
          git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
          git add \
            "$PROBE_DIR/results/" \
            "$PROBE_DIR/RESULTS_REPORT.md" \
            "$PROBE_DIR/DECISION.md" \
            "$PROBE_DIR/SEAL.json"
          if ! git diff --cached --quiet; then
            git commit -m "chore(sc_sigma_decouple_probe): seal run ${{ github.run_id }} (${{ inputs.data_channel }})"
            git push origin HEAD:main
          fi
```

---

## 四、交给编码 Agent 的 5 项零占位符代码改造清单

> **前置自查**：动工前先读取 `sc_joint_ema/book.py` 与 `panel.py`，确认 `OLD`（归档 `calls.csv.gz`、`complex.npz`）及 `panel.preparation('T0')` 所需原始数据文件的查找路径；若依赖本机环境变量，在脚本与 workflow 中同步透传。

### 1. 清理冗余空壳文件
* 删除不再需要的空壳 `sc_sigma_decouple_probe/prepare_inputs.py`；
* 删除仓库根目录重复的 `sc_sigma_decouple_probe_next_step_plan.md`（统一以 `sc_sigma_decouple_probe/PLAN.md` 为单一事实源）。

### 2. 升级 `inspect_teacher.py`
* 检查 `TEACHER_WEIGHTS_DIR` 中 4 个权重文件是否存在且 SHA-256 与 `teacher_p/manifest.json` 完全一致，同时检查 `panel.preparation('T0')` 是否可读，结果写入 `results/input_manifest.json`（替代旧的 `files/{index}_y.npy` 检查）。
* 当权重可用时，在 `cuda`（或 `cpu`）上对 `net._control` 执行一次**真实单测**：
  * 验证连续 $\sigma \in \{0.0500,\, 0.0315,\, 0.0198,\, 0.0125\}$ 前向输出有限且无 NaN；
  * 验证 `odd_control(net, -v, sigma) == -odd_control(net, v, sigma)`（误差 $< 10^{-6}$）；
  * 写入 `results/teacher_interface.json`（`internal_accel_scale_division: false`、`odd_symmetry_verified: true`）。

### 3. 补全 `run_probe.py`（彻底删除 `SIGMA_TEACHER_READY` 与 `"ready"` 占位逻辑）
1. **模型加载**：根据 `TEACHER_WEIGHTS_DIR` 校验 SHA-256 并加载冻结 `Teacher P`（`model.eval()` + `torch.no_grad()`，严禁任何梯度与参数更新）。
2. **封装 `odd_control(net, v, sigma_norm)`**：在 `net.templates.device` 上分批（`batch=16`）执行 `0.5 * (net._control(v, s) - net._control(-v, s))`。
3. **Phase 2 双基线熔断（桁架 `T0, T1`，`W / Mx / X`，5 dB，L4，`O/V` 两批）**：
   * 复用 `bench.py` 管线同时复跑 `Ws`（`Wsingle`）与 `C`（`SC-MC`），送入冻结 `trace + estimate_modes + grade`；
   * 读取 `sc_5db_mainline/results/method_ledger.csv` 的全精度 `gate=3` 基准值做差，将 `scmc_repro_max_abs_diff` 和 `wsingle_repro_max_abs_diff` 写入 `results/probe_status.json`；
   * **熔断断言**：任一项 $\ge 0.05\ \text{pp}$ 立即置 `status = "blocked_baseline_mismatch"` 并中止。
4. **Phase 3–4 Stage 1（`T0, T1`，`W / Mx / X`）**：
   * 在同一 `(obs, S)` 上严格单通道运行 `DC_Y_outZ`、`DC_Y_outX`、`DC_W_outZ`、`DC_W_outX`（4 步 `decouple()` 循环，$\sigma_k = \sigma_{\text{eff}}\cdot 0.25^{k/3}$，$c = \sigma_{\text{eff}}/0.05$，$\varepsilon_k = 10^{-12}\max(\sigma_k^2, 10^{-30})$）；
   * 送入冻结 `pLSCF + LSFD` 输出 `gate=3` 与 `gate=4` 的 `f1`（百分制）、`matched`（`J`）、`unmatched`、`loh_err`（`forecast`），并统计 `clip_ratio` 与真实 `forward / h1 / plscf / lsfd` 计数；
   * 按 `gate=3` 判定 Stage 1 闸门（3 条全过才进 Stage 2）；未通过则直接止损，写 `status = "completed_stage1_stop_b2"`。
5. **Phase 5 Stage 2（仅 Stage 1 通过时执行）**：
   * 补跑 `Q00..Q11` 与 `F0..F3` 的 `W / Mx / X` 及压力附录 `R`，写 `status = "completed_full"`。
6. 将所有实测变体结果写入 `results/probe_scores.csv`。

### 4. 修复 `audit.py`（真实汇总与自动判定）
* 读取 `results/probe_scores.csv`，将四个新变体的真实指标合入 `results/method_ledger.csv`，并按 `gate=3` 与 `gate=4` 分别计算 `results/delta_summary.csv`（严禁填全 `NaN`、严禁跨 `gate` 平均）。
* 严格仅基于 `gate=3` 且 `spectrum in ['W', 'Mx', 'X']` 执行路线分支判定（`R` 仅入 `appendix_R`）：
  * 任何 `blocked_*` $\to$ `branch = "unresolved"`；
  * `completed_stage1_stop_b2` $\to$ `branch = "train_native_colored_base"`；
  * `completed_full` $\to$ 逐条校验 B1 的 3 条全量门槛（`T Mx/X` 提升 $\ge +5.0\ \text{pp}$ 且距 `Wsingle` $\ge -2.5\ \text{pp}$ 或胜 `SC-A`；`T W` 与 `Q W` 均 $\ge \text{Wsingle}$；`Q Mx/X` 与 `F W/Mx/X` 相对 `Wsingle` 均 $\ge -2.0\ \text{pp}$），全部通过才落 `unroll_from_teacher_p`，否则落 `train_native_colored_base`。
* 动态渲染真实的 `RESULTS_REPORT.md` 与 `DECISION.md`（含实测 `gate=3` / `gate=4` 对比表与 `unmatched` 诊断，删除写死的 `"blocked"` 模板）。

### 5. 加强 `verify.py`
* 禁止 `status == "ready"` 通过校验；
* 当 `status in {"completed_stage1_stop_b2", "completed_full"}` 时，强制断言：
  * `scmc_repro_max_abs_diff < 0.05` 且 `wsingle_repro_max_abs_diff < 0.05`；
  * `clip_ratio == 0.0`；
  * 已完成面板（`T`，或全量 `Q/T/F`）的 4 变体 `f1`、`unmatched` 在 `gate=3` 和 `gate=4` 下全部非空且有限；
  * 用 `method_ledger.csv`（`gate=3` 且 `W/Mx/X`）独立复算 `decision.json["branch"]` 并断言一致。
* `SEAL.json` 中的 `forward`、`h1`、`plscf`、`lsfd` 必须从 `results/probe_status.json` 读取真实计数，同时死锁断言 `training == 0`、`teacher_updates == 0`、`strict_single_channel == True`。
