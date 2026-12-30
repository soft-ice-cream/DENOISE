# DENOISE 研究任务执行状态

更新时间为 2026-12-30。本文汇总本轮之前交给助手的 B2 研究任务、交付状态和未解决问题。第三件未见实物始终保持封存，没有接触、读取或评测。

## 总结

已完成并形成 GitHub 封存交付的阶段包括 M0 闭环、3,000 步双臂探针、3,000 步三臂消融、25,000 步全板冻结评测、diag25k 零训练归因诊断，以及 B2-v2 Seed 0 阶段一。

尚未完成的是 EB-Calib 零训练经验贝叶斯噪声底校准。其 29 个基线与实测分片多次全部通过，最终 proof 作业因为 GitHub Actions 的 sparse checkout 和 proof 依赖配置连续失败。用户要求暂停后，最新运行已取消，没有生成 EB-Calib 结果文件或 seal。

## 已完成的任务

| 阶段 | 完成内容 | 交付状态 |
|---|---|---|
| M0 | 架构、数据、损失、评测闭环。通过单通道、缩放等变、梯度烟测、Wsingle 对齐和零泄露检查 | 已完成并有 `M0_REPORT.md`、`SEAL.json` |
| Probe3k | B2-Base 和 B2-Full 各 3,000 步，桁架 T 评测，outZ 主端点和 outX 诊断端点 | 已完成并有 `PROBE3K_REPORT.md`、`PROBE3K_SEAL.json`。随后得到人工审核通过 |
| Ablation3k | B2-SmoothInit、B2-MMSE-TopK、B2-TimeOnly 三臂逐层消融，含 zf0 诊断和 T 评测 | 已完成并有 `ABLATION3K_REPORT.md`、`ABLATION3K_SEAL.json`。随后得到人工审核通过 |
| Full25k | B2-TimeOnly Seed 0、Seed 1 和 B2-MMSE-TopK Seed 0 的 25,000 步训练、EMA 权重、Q/T/F 冻结评测和 appendix_R | 已完成并有 `FULL25K_REPORT.md`、`FULL25K_SEAL.json` |
| Diag25k | Protect 反事实、3k 对 25k 权重与背景剖面、F/Q 漏检画像、Q 峰顶偏置诊断 | 已完成并有 `DIAG25K_REPORT.md`、`DIAG25K_SEAL.json` |
| B2-v2 阶段一 | Seed 0、step 15,000 EMA 的阶段一评测，含 Protect 对照和门控结果 | 已完成并有 `b2_v2/B2V2_STAGE1_REPORT.md` 与封存清单。阶段一放行红线未全部达到 |

## 已确认的主要研究结果

### M0

- 四项 M0 自检通过。
- 最大缩放误差约为 `4.959e-07`。
- 奇对称误差、邻行扰动和跨行梯度均为 0。
- Wsingle 基线 gate=3 最大复现偏差约为 `3.21e-11 pp`。

### 3k 探针

- 原始 B2-Base 和 B2-Full 在 T 上表现较差，尤其是 W 谱。
- B2-Base outZ 的 W gate=3 F1 约为 `28.29%`，三谱未匹配极点约为 `6.61`。
- 该结果促成后续三臂消融，而不是直接启动全量训练。

### 3k 消融

- B2-TimeOnly outZ 达到三谱未匹配极点约 `3.06`，Mx/X 平均 F1 约 `42.89%`，W F1 约 `39.31%`。
- B2-SmoothInit 和 B2-MMSE-TopK 也达到当时的放行门槛。
- 这一步支持继续进行 25k 全量训练。

### Full25k 和 Diag25k

- Full25k 的主表、逐板结果、Q 高信噪比门禁和 appendix_R 已封存。
- B2-TimeOnly 双种子均值的 Q 高信噪比门禁为 `27/40`。
- 外挂 `protect()` 后提高到 `33/40`，其中 LOH 通过数从 `0/10` 提高到 `6/10`。
- Protect 对 T 和 F 的部分 5 dB 指标有改善，但 Q 上存在 F1 和弱阶召回下降。
- Diag25k 结论支持继续验证噪声底校准，但没有证明 EB-Calib 已经完成。

### B2-v2 阶段一

- B2-v2+Protect 门禁为 `33/40`。
- Q 有色 Mx/X、T 有色 Mx/X 和 F 有色 Mx/X 的阶段一目标没有全部达到。
- T W 达到阶段一目标，F 的 LOH 目标未达到。
- 因此不能把 B2-v2 阶段一报告解释为最终放行结论。

## 未完成的任务

### EB-Calib

用户要求的 EB-Calib 定义包括以下内容，但截至暂停时尚未完成

- 没有生成 `eb_calib/results/invariants.json` 的最终封存版本。
- 没有生成 `eb_guard.csv`、`eb_5db.csv` 和 `gamma_stats.json` 的最终结果。
- 没有生成 `EB_CALIB_REPORT.md`。
- 没有生成 `EB_CALIB_SEAL.json`。
- 没有完成 Ubuntu CI 的 proof 和 verify 两阶段闭环。
- 没有得到 Q guard 是否达到 `38–40/40` 的最终判断。

### 不能宣称已完成的内容

- 不能宣称 EB-Calib 已通过不变量硬校验。
- 不能宣称 EB-Calib 已完成 Q/T/F 冻结评测。
- 不能宣称 EB-Calib 已上传结果和哈希封存清单。
- 不能宣称第三件未见实物已经启封。它仍然封存。

## EB-Calib 遇到的问题

### 1. proof 中的环境变量没有展开

`EB_INVARIANTS` 最初写成了字面值 `$A/eb_invariants.py`，Actions 因而找不到脚本。已改为使用 `${{ github.workspace }}` 的绝对路径。

### 2. proof 的 sparse checkout 不完整

矩阵作业使用的文件范围比 proof 更宽。proof 运行时先后缺少以下已存在的只读依赖

- `templates.json`
- `frozen_audit_v1/LF.b64`
- `timing/paired.py`
- `scripts/ippt_plscf.py` 的 Python 搜索路径
- `spatial/stable_ties.py`
- `residue/polefit.py`

这些问题都属于 proof 检出或 `PYTHONPATH` 配置，和模型权重、训练数据及评分数值无关。

### 3. proof 的 Python 包安装不完整

proof job 与 align job 的依赖安装列表不一致。先后补齐了

- `openpyxl==3.1.5`
- `matplotlib==3.10.3`

### 4. 早期不变量检查受到批处理浮点顺序影响

原始不变量脚本把多条记录一次性送入网络。为避免 CPU 批处理归约顺序影响严格单通道检查，脚本改为逐行调用并保留逐行比较。该改动没有放宽用户要求的阈值，也没有修改模型权重。

### 5. 交付过程中出现过一次工作流误提交

在 sparse checkout 检出过程中曾误把工作流文件写成空文件并推送删除提交。随后已从 `6075a5d` 恢复完整工作流，并推送恢复提交。最终远端工作流内容已恢复，删除提交仍会保留在 Git 历史中。这是交付过程中的操作瑕疵，应在审计时保留记录。

## GitHub 运行状态

- 29 个基线与实测分片在多次 EB-Calib release 运行中均成功完成。
- proof 作业在依赖修复前后连续失败，尚未进入最终 reducer 和 publish 阶段。
- 用户要求暂停后，最新运行 `52704494498` 已取消。
- 当前没有 EB-Calib 结果提交。

## 当前封存边界

- 已保存的 M0、Probe3k、Ablation3k、Full25k、Diag25k 和 B2-v2 阶段一归档未修改。
- 已保存的 Full25k EMA 权重未修改。
- EB-Calib 期间没有新模型训练。
- 第三件未见实物没有接触、读取或评测。

## 相关报告

- [M0_REPORT.md](teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/M0_REPORT.md)
- [PROBE3K_REPORT.md](teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/PROBE3K_REPORT.md)
- [ABLATION3K_REPORT.md](teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/ABLATION3K_REPORT.md)
- [FULL25K_REPORT.md](teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/FULL25K_REPORT.md)
- [DIAG25K_REPORT.md](teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/DIAG25K_REPORT.md)
- [B2V2_STAGE1_REPORT.md](teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/b2_v2/B2V2_STAGE1_REPORT.md)
- [EB-Calib 工作流](.github/workflows/eb-calib.yml)

## 结论

研究主线在 EB-Calib 之前的阶段已经完成并封存。当前唯一未完成的主任务是 EB-Calib 的 proof、汇总、seal 和远端发布。暂停点是工程交付阻塞，不是新的训练结果，也不是第三件实物的评测结果。
