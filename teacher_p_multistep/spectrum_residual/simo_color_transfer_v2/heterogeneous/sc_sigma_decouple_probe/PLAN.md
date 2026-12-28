# `sc_sigma_decouple_probe` 通道 A（Self-Hosted GPU Runner）改造与落地规范

**适用范围**：承接 commit `9e3faaaf`，修复 `run_probe.py` / `audit.py` / `verify.py` 中的空跑与假阳性 `"B1"` Bug，并将 GitHub Actions 工作流切换为“**本地 GPU Runner 执行推理 + 云端 Runner 执行校验与封存**”的合规通道 A 架构。

---

## 一、本机挂载 Windows GPU Runner（人工操作，约 5 分钟）

1. **在 GitHub 仓库注册 Runner**
   进入 `soft-ice-cream/DENOISE` $\to$ `Settings` $\to$ `Actions` $\to$ `Runners` $\to$ `New self-hosted runner`，选择 **Windows / x64**。
2. **安装到仓库外独立目录**（严禁放在本地 Git 仓库内）
   创建独立目录（如 `D:\actions-runner`），按 GitHub 页面提示下载解压并运行 `config.cmd`：
   * Runner 名称：`win-gpu-local`
   * **自定义标签（Labels）**：务必填写 `gpu,cuda`（workflow 将按 `["self-hosted", "gpu"]` 精准路由）
   * **安全红线**：由于仓库为公开仓库，配置时 `Run runner as service` **必须选 `N`**。仅在触发实验前手动运行 `.\run.cmd`，实验封存完成后按 `Ctrl+C` 退出，避免外部任务占用本机。
3. **准备仓库外输入根目录**
   创建 `D:\DENOISE_DATA\sc_sigma_decouple_input`，用于存放确定性重建的 `(y, S_nn, H1)`、`Teacher P` 权重路径引用及 `input_manifest.json`。该目录完全游离于 Git 仓库之外，杜绝大文件误提交。

---

## 二、Workflow 完整改造草稿（`.github/workflows/audit-spectrum-simoc2-sigma.yml`）

核心设计：**`audit` 作业在 `data_channel == 'self_hosted'` 时路由至本机 GPU Runner 执行推理与 pLSCF/LSFD 评测，仅上传轻量结果白名单；`proof` 作业留在云端 `ubuntu-24.04` 完成独立 `verify.py release` 校验、生成 `SEAL.json` 并由 bot 推送至 `main`。**

```yaml
name: Sigma decouple probe

on:
  workflow_dispatch:
    inputs:
      stage:
        description: "Execution stage (preflight or release)"
        required: true
        default: "release"
        type: choice
        options:
          - preflight
          - release
      data_channel:
        description: "Data access channel"
        required: true
        default: "self_hosted"
        type: choice
        options:
          - self_hosted
          - none
      input_root:
        description: "External input root directory (containing input_manifest.json)"
        required: false
        default: "D:/DENOISE_DATA/sc_sigma_decouple_input"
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
          SIGMA_INPUT_ROOT: ${{ inputs.input_root }}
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
        uses: actions/download-artifact@v4
        with:
          name: sigma-decouple-probe
          path: ${{ env.PROBE_DIR }}

      - name: Run release verification and generate SEAL.json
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

## 三、交给编码 Agent 的 5 项代码改造清单

### 1. 新增本地输入重建脚本 `prepare_inputs.py`
* 复用 `sc_joint_ema/single.py` 与 `mc_quiet/qe_core.py` 的原始数据装载、确定性加噪种子、L4 安静窗切分及 `rfft(..., norm="ortho")` 谱估计逻辑，将 `(y, S_nn, H1)` 导出至 `--output-root`（默认 `D:/DENOISE_DATA/sc_sigma_decouple_input`）。
* 支持 `--stage1-only` 参数（先仅导出桁架 `T` 的 `W / Mx / X` 共 36 折，或全量导出 `Q / T / F`）。
* 生成 `input_manifest.json`，必须包含：
  * 顶层字段：`teacher_ckpt_path`、`teacher_ckpt_sha256`、`data_source_fingerprint`、`seed`、`ortho_fft: true`；
  * 样本列表 `records`：每条记录含 `panel`、`spectrum`、`y_path`、`y_sha256`、`snn_path`、`snn_sha256`、`h1_path`、`h1_sha256`。

### 2. 补齐 `inspect_teacher.py`
* 读取 `SIGMA_INPUT_ROOT/input_manifest.json`，真实核查 `y_path`、`snn_path`、`h1_path` 与 `teacher_ckpt_path`，**移除写死的 `missing_h1 = True`**。
* 增加**单一缩放往返单测**：检查 `teacher_p/model.py` 中 `predict_stages(x_in, sigma_in)` 内部是否包含 `/ ACCELERATION_SCALE`，将布尔结果写入 `results/teacher_interface.json` 的 `internal_accel_scale_division` 字段，确保 `run_probe.py` 不会出现双重缩放。

### 3. 补全 `run_probe.py`（核心推理与双熔断闭环）
1. **`inventory()` 强哈希校验**：同时校验 `y_path`、`snn_path`、`h1_path`、`teacher_ckpt_path` 全部存在，且**实算 SHA-256 严格等于 `input_manifest.json` 声明的预期哈希**；任一不匹配立刻阻断并记录原因。
2. **Phase 2 双基线熔断**：
   * 加载冻结 `Teacher P`（强制 `model.eval()` + `torch.no_grad()`，严禁任何梯度计算）；
   * 用同一套重建输入在 `T` 的 `W / Mx / X` 上复跑旧版 `SC-MC` 与 `Wsingle`，送入冻结的 `pLSCF + LSFD` 管线；
   * 直接读取 `sc_5db_mainline/results/method_ledger.csv` 中 `gate=3` 的**全精度基准值**做差，将 `scmc_repro_max_abs_diff` 和 `wsingle_repro_max_abs_diff` 写入 `results/probe_status.json`；
   * **熔断断言**：任一项 $\ge 0.05\ \text{pp}$ 时，立即将 `status` 置为 `"blocked_baseline_mismatch"` 并中止后续变体运行。
3. **Phase 3–4 Stage 1 执行与止损**：
   * 按已通过烟测的 4 步 `decouple()` 循环（`k = 0..3`，相对保护 $\varepsilon_k = 10^{-12} \cdot \max(\sigma_k^2,\, 10^{-30})$）在 `T` 的 `W / Mx / X` 上运行 `DC_Y_outZ`、`DC_Y_outX`、`DC_W_outZ`、`DC_W_outX`，送入冻结 `pLSCF + LSFD`，分别输出 `gate=3` 与 `gate=4` 的 `f1`、`matched`、`unmatched`、`loh_err`；
   * 记录 `clip_ratio` 及真实调用计数（`forward`、`h1`、`plscf`、`lsfd`）到 `results/probe_status.json`；
   * 按 `gate=3` 判定 Stage 1 闸门（3 条全部满足才进 Stage 2）；未通过则直接止损，写入 `status = "completed_stage1_stop_b2"`。
4. **Phase 5 Stage 2（仅 Stage 1 通过时执行）**：
   * 补跑 `Q` 与 `F` 的 `W / Mx / X` 及附录 `R`，写入 `status = "completed_full"`。
5. 将所有实测变体分数写入 `results/probe_scores.csv` 供 `audit.py` 汇总。

### 4. 修复 `audit.py`（彻底消除假阳性 `"B1"` Bug）
* **删除写死的 `branch = "unresolved" if blocked else "B1"` 占位符**。
* 读取 `results/probe_scores.csv` 合入 `results/method_ledger.csv`，计算真实的 `results/delta_summary.csv`（强制按 `gate` 分组，严禁跨 `gate` 平均）。
* 严格仅基于 `gate=3` 与 `spectrum in ['W', 'Mx', 'X']` 执行路线判定（`R` 仅入 `appendix_R`）：
  * `status` 为任何 `blocked_*` $\to$ `branch = "unresolved"`；
  * `status == "completed_stage1_stop_b2"` $\to$ `branch = "train_native_colored_base"`（路线 B2）；
  * `status == "completed_full"` $\to$ 逐条复核 B1 的 3 条全量门槛（`T Mx/X` 提升 $\ge +5.0\ \text{pp}$ 且距 `Wsingle` $\ge -2.5\ \text{pp}$ 或胜 `SC-A`；`T W` 与 `Q W` 均不低于 `Wsingle`；`Q Mx/X` 与 `F W/Mx/X` 相对 `Wsingle` 均 $\ge -2.0\ \text{pp}$），全部满足才落 `unroll_from_teacher_p`（路线 B1），否则落 `train_native_colored_base`（路线 B2）。

### 5. 加强 `verify.py` 并同步 `PLAN.md`
* **封死空跑放行漏洞**：禁止 `probe_status.status == "ready"` 通过校验；当状态为 `completed_stage1_stop_b2` 或 `completed_full` 时，强制断言：
  * `scmc_repro_max_abs_diff < 0.05` 且 `wsingle_repro_max_abs_diff < 0.05`；
  * `clip_ratio == 0.0`；
  * 已完成面板（Stage 1 为 `T`，Stage 2 为 `Q/T/F`）的 4 变体 `f1`、`unmatched` 在 `gate=3` 和 `gate=4` 下均非空且有限；
  * 用 `method_ledger.csv`（`gate=3` 且 `W/Mx/X`）独立复算 `decision.json["branch"]`，断言完全一致。
* **动态写入 `SEAL.json` 计数**：从 `results/probe_status.json` 读取实际的 `forward`、`h1`、`plscf`、`lsfd` 计数写入 `SEAL.json`，同时死锁断言 `training == 0`、`teacher_updates == 0`、`strict_single_channel == True`。
* **同步计划文档**：用最新修订定稿覆盖 `sc_sigma_decouple_probe/PLAN.md`（并清理仓库根目录的重复副本），保持单一事实源。

---

## 四、三步开跑验收清单

- [ ] **Step 1（Agent 落地）**：完成上述 workflow 与 5 项代码改造并推送至 `main`。
- [ ] **Step 2（本机准备）**：在本机执行 `prepare_inputs.py` 生成 `D:\DENOISE_DATA\sc_sigma_decouple_input\input_manifest.json`；在 `D:\actions-runner` 中运行 `.\run.cmd` 挂起 Runner。
- [ ] **Step 3（云端触发）**：在 GitHub Actions 手动触发 `Sigma decouple probe`（`stage: release`，`data_channel: self_hosted`，填入 `input_root` 与本机 `python_bin`），等待 `audit`（本机 GPU）与 `proof`（云端校验封存）全部变绿后，按 `Ctrl+C` 关闭本机 Runner。