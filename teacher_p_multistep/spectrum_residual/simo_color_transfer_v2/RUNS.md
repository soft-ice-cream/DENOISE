# 运行与复现记录

[主报告](RESULTS_REPORT.md) · [实测结果](FIELD.md) · [理论与失效分析](EVIDENCE.md) · [完整性审计作业](https://github.com/soft-ice-cream/DENOISE/actions/runs/51511613346)

## 主体与同谱压力测试

以 [v1 交付提交](https://github.com/soft-ice-cream/DENOISE/commit/95863a12071a12f258bcedb653f3bc32db844d82) 为历史基线。代码、执行、数据、图和报告均位于 DENOISE。标准 GitHub 托管 CPU 运行器从干净的稀疏检出执行快进拉取，计算完仅暂存指定目录并推送至 main。分组计算为只读，完成后的专用汇总才落库。没有训练或替换模型，也没有更改历史质量标记。仅调用已存在的 [P1](../../../teacher_p/manifest.json) 和 [既有谱修正头](../train_v2/artifacts/fit/OK.json)。

- 白模型参数摘要，使用原 weight_hash 算法 `63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f`。组成权重文件及 SHA-256 见 P1 清单。
- [BS 步数 512 权重](../train_v2/artifacts/fit/weights_0512.pt) 的文件 SHA-256 为 `28a6193c4018206eb5432ed5bd81e8ed9801b61b6689f645cf4099c02a88a1d2`。该历史断点已见 6144 条样本，模型由 BS0–2 三个头的输出平均得到。本次只读。
- [审计结果](artifacts/audit/audit.json)核对 98 个分组清单、1176 个文件条目、38 个来源摘要。[文件清单](artifacts/audit/files.csv)｜[脚本来源](artifacts/audit/sources.json)｜[分组提交、哈希和计数](artifacts/audit/bill.csv)。同谱各阶段已完成的白模型调用合计 625110 个单通道 2048 点样本等价量，包含 1182 个由重放代码和通道数推回的调用。多路、多个窗、诊断项以及同输入多次实际调用都计入。失败中止作业不计入，因此该数字只描述已交付计算，不是计费分钟或总 GPU 成本。
- [实测跨锤原始值](artifacts/audit/base.csv)｜[同谱曝光](artifacts/audit/noise.csv)｜[实测重新计数](artifacts/audit/field.csv)｜[实测净差](artifacts/audit/field_change.csv)｜[风险复核](artifacts/audit/field_risk.csv)。仿真复核按逐父表重新计算均值、召回和联合指标。图按保存的时域波形与力谱重新计算复 FRF，并与指标文件比对。保存了首批代表案例的完整数组、各分组逐记录结果与来源指纹，没有保存所有中间网络波形。

| 运行及分组 | Actions 完成记录 | 前向样本等价量 |
|:---|---:|---:|
| [inventory](artifacts/inventory/OK.json) | [51497373406](https://github.com/soft-ice-cream/DENOISE/actions/runs/51497373406) | 0 |
| [V00](artifacts/V00/OK.json) 到 [V07](artifacts/V07/OK.json) | [51498103134](https://github.com/soft-ice-cream/DENOISE/actions/runs/51498103134) | 9504 |
| [devlab](artifacts/devlab/OK.json) | [51498239881](https://github.com/soft-ice-cream/DENOISE/actions/runs/51498239881) | 8640 |
| [devsummary](artifacts/devsummary/OK.json) | [51498875761](https://github.com/soft-ice-cream/DENOISE/actions/runs/51498875761) | 0 |
| [replay](artifacts/replay/OK.json) | [51500297635](https://github.com/soft-ice-cream/DENOISE/actions/runs/51500297635) | 1182 |
| [A00](artifacts/A00/OK.json) 到 [A07](artifacts/A07/OK.json) | [51500912929](https://github.com/soft-ice-cream/DENOISE/actions/runs/51500912929) | 35244 |
| [risklab](artifacts/risklab/OK.json) | [51500914015](https://github.com/soft-ice-cream/DENOISE/actions/runs/51500914015) | 19008 |
| [riskstats](artifacts/riskstats/OK.json) | [51501805549](https://github.com/soft-ice-cream/DENOISE/actions/runs/51501805549) | 0 |
| [analytic](artifacts/analytic/OK.json) | [51501981470](https://github.com/soft-ice-cream/DENOISE/actions/runs/51501981470) | 21384 |
| [ippt](artifacts/ippt/OK.json) | [51502362883](https://github.com/soft-ice-cream/DENOISE/actions/runs/51502362883) | 78624 |
| [C00](artifacts/C00/OK.json) 到 [C15](artifacts/C15/OK.json) | [51502363124](https://github.com/soft-ice-cream/DENOISE/actions/runs/51502363124) | 101376 |
| [M01](artifacts/M01/OK.json) 到 [mhold](artifacts/mhold/OK.json) | [51502824365](https://github.com/soft-ice-cream/DENOISE/actions/runs/51502824365) | 88452 |
| [simstats](artifacts/simstats/OK.json) | [51503786295](https://github.com/soft-ice-cream/DENOISE/actions/runs/51503786295) | 0 |
| [transportlab](artifacts/transportlab/OK.json) | [51504390475](https://github.com/soft-ice-cream/DENOISE/actions/runs/51504390475) | 4896 |
| [T00](artifacts/T00/OK.json) 到 [T07](artifacts/T07/OK.json) | [51504391543](https://github.com/soft-ice-cream/DENOISE/actions/runs/51504391543) | 17952 |
| [transportstats](artifacts/transportstats/OK.json) | [51505423885](https://github.com/soft-ice-cream/DENOISE/actions/runs/51505423885) | 0 |
| [transitions](artifacts/transitions/OK.json) | [51505766346](https://github.com/soft-ice-cream/DENOISE/actions/runs/51505766346) | 0 |
| [orientlab](artifacts/orientlab/OK.json) | [51506772739](https://github.com/soft-ice-cream/DENOISE/actions/runs/51506772739) | 6912 |
| [G00](artifacts/G00/OK.json) 到 [G07](artifacts/G07/OK.json) | [51506774594](https://github.com/soft-ice-cream/DENOISE/actions/runs/51506774594) | 25344 |
| [gallery](artifacts/gallery/OK.json) | [51506866271](https://github.com/soft-ice-cream/DENOISE/actions/runs/51506866271) | 0 |
| [orientstats](artifacts/orientstats/OK.json) | [51507731163](https://github.com/soft-ice-cream/DENOISE/actions/runs/51507731163) | 0 |
| [Q00](artifacts/Q00/OK.json) 到 [Q15](artifacts/Q15/OK.json) | [51508373622](https://github.com/soft-ice-cream/DENOISE/actions/runs/51508373622) | 126720 |
| [ethcheck](artifacts/ethcheck/OK.json) | [51508476622](https://github.com/soft-ice-cream/DENOISE/actions/runs/51508476622) | 0 |
| [X00](artifacts/X00/OK.json) 到 [X03](artifacts/X03/OK.json) | [51508828580](https://github.com/soft-ice-cream/DENOISE/actions/runs/51508828580) | 33792 |
| [E00](artifacts/E00/OK.json) 到 [E02](artifacts/E02/OK.json) | [51508828748](https://github.com/soft-ice-cream/DENOISE/actions/runs/51508828748) | 46080 |
| [gbstats](artifacts/gbstats/OK.json) | [51509912801](https://github.com/soft-ice-cream/DENOISE/actions/runs/51509912801) | 0 |
| [ethstats](artifacts/ethstats/OK.json) | [51510547030](https://github.com/soft-ice-cream/DENOISE/actions/runs/51510547030) | 0 |
| [stressstats](artifacts/stressstats/OK.json) | [51510897109](https://github.com/soft-ice-cream/DENOISE/actions/runs/51510897109) | 0 |
| [gbfig](artifacts/gbfig/OK.json) | [51511193127](https://github.com/soft-ice-cream/DENOISE/actions/runs/51511193127) | 0 |

### 主要随机流

| 组 | 结构 | 创新或扰动 | 备注 |
|:---|---:|:---|:---|
| 开发 V、A、T、G | 274101 | 274111 | 重用 192 个结构，风险种子 274131，坐标 274181 |
| C 组 | 274102 | 274112 | 512 父，风险 274135，微扰 274139 |
| Q 组 | 274103 | 274113 | 768 父，坐标 274181 |
| X 压力 | Q 前四组 | 274116 | 192 父，随机谱 274117，静段 274118 |
| 解析 | 36 个结构状态 | 274161 | 各三次，风险探针 274163 |
| MANDI | 原记录 | 274121 | 两次扰动，风险 274132 |
| IPPT E、M | 原记录 | 274125、274141–274146 | 风险分别加 100 |
| ETH 9、15、26 | 原记录 | 274201 | 全长一次性叠加 |

[开发约定](PROTOCOL.md) · [原 512 确认](CONFIRM.md) · [测点组合设计](ORIENTATION.md) · [768 确认](GB_CONFIRM.md) · [ETH](ETH.md)

### 失败作业与恢复

- [资料清点](https://github.com/soft-ice-cream/DENOISE/actions/runs/51497045883)遇到同锤多测点重复保存的力。先核对实际分组，再按独立锤击计数。BRB 归档缺少所需同步力，未拿无力波形替代。
- [重放记录](REPLAY.md)保留早期跨运行摘要不等的停止。后续同一运行器比较。没有据此放宽模态判定。
- [解析首次检查](https://github.com/soft-ice-cream/DENOISE/actions/runs/51501378754)发现解析 FP64 入口和冻结头 FP32 接口精度不一致。保留完整精度真值，仅在入口模拟原接口并检验注入差。
- [图册初次生成](https://github.com/soft-ice-cream/DENOISE/actions/runs/51506138164)修正目标 SNR 和实测值列的区分。[ETH 核对](https://github.com/soft-ice-cream/DENOISE/actions/runs/51508021740)修正锤号字段后再验证旧结果。
- [压力测试汇总](https://github.com/soft-ice-cream/DENOISE/actions/runs/51510601582)把 observation 键误写为 input。按真实列名复核，用同一批 X 分组 51508828580 重新汇总，没有重跑网络或改输入。

## 如何复核

GitHub 工作流位于仓库根目录 [.github/workflows](../../../.github/workflows)，前缀 audit-spectrum-simoc2-。每份 [source.txt 示例](artifacts/Q00/source.txt)依次保存触发提交、运行号、快进后的计算提交。复现以计算提交和清单为准。环境为 Ubuntu 24.04、Python 3.11、NumPy 2.2.6、SciPy 1.15.3、PyTorch CPU 2.6.0，作图使用 Matplotlib 3.10.3。线程、指令集、路径和完整命令在各工作流中。如需重新核算已完成数据，在独立检出和新的空输出目录使用 [audit_release.py](audit_release.py) 以及 [gb_stats.py](gb_stats.py) 等统计入口，沿用工作流 PYTHONPATH。核算脚本的审计目录检查假定只存在原先指定的 98 个清单，加上当前审计目录，复现时使用审计提交或在独立工作区隔离输出。已有目录由创建前检查保护，禁止覆盖历史结果。Actions 临时制品有保留期，主分支中已固化验证和汇总所需产物。

## 不同测点不同谱

这部分在上述主体冻结和审计后独立实现。另见[异谱方案](heterogeneous/PROTOCOL.md)、[全长实测协议](heterogeneous/ETH.md)和[独立结果](heterogeneous/RESULTS_REPORT.md)。其前向量与上表分列，不重复计数。
