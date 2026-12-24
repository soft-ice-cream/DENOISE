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

| 内容 | Actions 运行号 | 首组或汇总示例 | 本轮完成的白模型等价量 |
|:---|---:|---:|---:|
| 预检和同谱退化 | [51512481639](https://github.com/soft-ice-cream/DENOISE/actions/runs/51512481639) | [mtest](heterogeneous/artifacts/mtest/OK.json) | 981 |
| 异谱仿真 Y00–Y15 | [51512814378](https://github.com/soft-ice-cream/DENOISE/actions/runs/51512814378) | [Y00](heterogeneous/artifacts/Y00/OK.json) | 321024 |
| Y 统计 | [51515509861](https://github.com/soft-ice-cream/DENOISE/actions/runs/51515509861) | [mixstats](heterogeneous/artifacts/mixstats/OK.json) | 0 |
| ETH 全长 Z00–Z07 | [51513744268](https://github.com/soft-ice-cream/DENOISE/actions/runs/51513744268) | [Z00](heterogeneous/artifacts/Z00/OK.json) | 116736 |
| Z 统计 | [51515572031](https://github.com/soft-ice-cream/DENOISE/actions/runs/51515572031) | [zstats](heterogeneous/artifacts/zstats/OK.json) | 0 |
| 样本核对和接口重放 | [51515876046](https://github.com/soft-ice-cream/DENOISE/actions/runs/51515876046) | [validate](heterogeneous/artifacts/validate/OK.json) | 48 |
| IPPT 源归档 | [51517729848](https://github.com/soft-ice-cream/DENOISE/actions/runs/51517729848) | [modified](heterogeneous/artifacts/modified/OK.json) | 0 |
| 附加质量 I00–I05 和残差检验 | [51518233518](https://github.com/soft-ice-cream/DENOISE/actions/runs/51518233518) | [I00](heterogeneous/artifacts/I00/OK.json) | 100224 |
| I 重新计数 | [51519527318](https://github.com/soft-ice-cream/DENOISE/actions/runs/51519527318) | [imetrics](heterogeneous/artifacts/imetrics/OK.json) | 0 |
| 精确联合后验控制 | [51519579530](https://github.com/soft-ice-cream/DENOISE/actions/runs/51519579530) | [directions](heterogeneous/artifacts/directions/OK.json) | 27840 |
| 同模态幅度信息 | [51522368700](https://github.com/soft-ice-cream/DENOISE/actions/runs/51522368700) | [information](heterogeneous/artifacts/information/OK.json) | 0 |
| K00–07 固定融合和 J00–05 桁架 | [51520360060](https://github.com/soft-ice-cream/DENOISE/actions/runs/51520360060) | [K00](heterogeneous/artifacts/K00/OK.json) | 207872 |
| K/J 配对核算 | [51524031171](https://github.com/soft-ice-cream/DENOISE/actions/runs/51524031171) | [combine](heterogeneous/artifacts/combine/OK.json) | 0 |
| 截至 K/J 的哈希和父结构 | [51524444354](https://github.com/soft-ice-cream/DENOISE/actions/runs/51524444354) | [summarycheck](heterogeneous/artifacts/summarycheck/OK.json) | 0 |
| 三项局部信息匹配 | [51524971576](https://github.com/soft-ice-cream/DENOISE/actions/runs/51524971576) | [precision](heterogeneous/artifacts/precision/OK.json) | 0 |
| V00–11 和 L00–05 融合 | [51526692843](https://github.com/soft-ice-cream/DENOISE/actions/runs/51526692843) | [V00](heterogeneous/artifacts/V00/OK.json) | 244224 |
| V/L 统计与配频分解 | [51528449357](https://github.com/soft-ice-cream/DENOISE/actions/runs/51528449357) | [splitstats](heterogeneous/artifacts/splitstats/OK.json) | 0 |
| 固定输入辅助随机性 | [51529352617](https://github.com/soft-ice-cream/DENOISE/actions/runs/51529352617) | [auxcheck](heterogeneous/artifacts/auxcheck/OK.json) | 44544 |
| 完整核验与小表 | [51532109159](https://github.com/soft-ice-cream/DENOISE/actions/runs/51532109159) | [releasecheck](heterogeneous/artifacts/releasecheck/OK.json) | 0 |

### 异谱、机理和独立融合的种子

- Y 组 768 父和 Z 组 ETH 16 锤采用[异谱协议](heterogeneous/PROTOCOL.md)及[全长协议](heterogeneous/ETH.md)。结构种子 274301。Y 的逐分组来源见[分组账本](heterogeneous/artifacts/validate/ledger.csv)，含预检后的统计项。核验 27 份历史清单，随后额外执行固定接口 48 个单通道样本等价量。
- [附加质量桁架](heterogeneous/MODIFIED.md)固定 6 个配置、72 锤、216 条实测加速度与同锤力。已核对同锤输入哈希。[探针](heterogeneous/WHITE_RESIDUAL.md)的系数拟合和风险检验采用不同的噪声重复，不能将不同扰动重复当作不同试件。
- [单方向替换](heterogeneous/DIRECTIONAL_ORACLE.md)使用 274501，三路机械状态共 36 项，比较精确联合与投影后验。[幅度信息分析](heterogeneous/EXPOSURE.md)沿用 Y 的全部原始输出，整父重抽种子 274511。[首次汇总](https://github.com/soft-ice-cream/DENOISE/actions/runs/51521667169)在少量父结构的分层抽样中因出现一次分母为零而停止。[复核](heterogeneous/artifacts/information/contrasts.csv)仅修改统计层空值处理，记录未定义次数，没有改抽样或再次执行网络。
- [融合](heterogeneous/FUSION.md)用新仿真结构 274601，噪声 274611，静段 274613，整父重抽 274614。实测仍是同一批 IPPT 72 锤，新扰动 274621，独立静段 274623。K 仿真与 J 实测分别统计。各组脚本记录 SHA-256，合并核算另有指向每组的清单哈希。去噪记录只来自同一锤，不使用参考锤或标签。
- 桁架、ETH、MANDI 的试验记录只在运行节点按来源约定读取，报告只按对应的仿真真值或实测参照解释。未把实测记录当成无任何本底噪声的真值。全部阶段没有更新或生成模型权重。
- [局部信息](heterogeneous/LOCAL_PRECISION.md)沿用 768 和 512 两个仿真面板，重抽流 274811、274812，不重新执行模型。[新 384 父和 72 锤单次融合](heterogeneous/SPLIT.md)分别使用 274901 生成结构，274911、274921 生成噪声，辅助扰动种子 274919、274929。配对抽样种子 274914。V 和 L 已和原几组核对对应的结构或加噪观测身份。两次风险分拆计算同一锤的异号扰动，不能把两个符号当作独立观测。
- [固定输入随机性](heterogeneous/AUXILIARY.md)只再算辅助扰动后的网络输出。基础种子为 275011、275012。V00 的 4 个固定示例和 L00–L05 六个配置的原顺序首锤。每一原观测 16 次，3 种有色谱，每谱 0 和 5 dB，共 960 对随机扰动，没有改动原计分或重新辨识。
- 固定融合的[首次统计](https://github.com/soft-ice-cream/DENOISE/actions/runs/51523341478)因静段误差字段缺失停止，修复后在 576 个桁架条件上重放静段种子，四类哈希全部对上，不增加前向。旧统计汇总的范围到 K/J 为止，[最终核验](heterogeneous/artifacts/releasecheck/audit.json)另外纳入 V/L 和随机性复核。二者不相加。

## 少通道阶段的复核

[执行代码](heterogeneous/release_check.py)从已交付的 174 个输入清单检查 1679 个带摘要的文件条目，核验现用白模型、物理头、模板和已有谱头。共 3136 个不同仿真父结构，ID、几何、完整干净波形、首通道哈希均无重复。本轮从同谱开发到随机性复核已交付的单路窗计算合计 1688603 个等价样本，训练更新 0。与原交付一致，未计入失败中断的计算。

[源模型各组件](heterogeneous/artifacts/releasecheck/components.csv) · [所有结构摘要](heterogeneous/artifacts/releasecheck/population.csv) · [分组文件和校验](heterogeneous/artifacts/releasecheck/ledger.csv) · [各方法小表](heterogeneous/artifacts/releasecheck/scores.csv) · [差值小表](heterogeneous/artifacts/releasecheck/comparisons.csv)

## 多测点 EMA 加测

[总结果](heterogeneous/EMA_RESULTS.md) · [本阶段执行清单](heterogeneous/artifacts/emaclose/execution.csv) · [文件摘要](heterogeneous/artifacts/emaclose/manifest.csv) · [源文件 SHA-256](heterogeneous/artifacts/emaclose/code.json) · [计量口径](heterogeneous/artifacts/emaclose/counts.json)

全部运行在 DENOISE 的标准托管 CPU 运行器。保留仓库根目录 teacher_p 中的白模型和 train_v2 的谱头，不曾开启训练。主测试和诊断另算，不能加在一起声称验证结构翻倍。六个桁架配置只作同试件跨锤一致性分析。与历史阶段合计，主验证另增 48 个仿真结构，风险诊断另用 48 个，工程控制另用 4 个。未把重复位置、锤次、频格或多测点记为独立样本。

| 作业 | 入口归档 | 目的 | 单路窗等价前向 |
|:---|---:|---:|---:|
| [51537800857](https://github.com/soft-ice-cream/DENOISE/actions/runs/51537800857) | [readable](heterogeneous/artifacts/readable) | 按原 60 条波形频响重绘两种纵轴，共 120 张，每张只有一个方法 | 0 |
| [51538509623](https://github.com/soft-ice-cream/DENOISE/actions/runs/51538509623) | [F00](heterogeneous/artifacts/F00) | F00–05 三折、四位置多参考和逐位置少锤 | 13824 |
| [51539461797](https://github.com/soft-ice-cream/DENOISE/actions/runs/51539461797) | [emareal](heterogeneous/artifacts/emareal) | 汇总 H1 和留出参考锤 | 0 |
| [51541402092](https://github.com/soft-ice-cream/DENOISE/actions/runs/51541402092) | [emadelta](heterogeneous/artifacts/emadelta) | 桁架联合 F1 的精确对称分解 | 0 |
| [51539283408](https://github.com/soft-ice-cream/DENOISE/actions/runs/51539283408) | [emacheck](heterogeneous/artifacts/emacheck) | 梁板工程自检 9900–9903，含纯噪声与旋转 | 2016 |
| [51540411130](https://github.com/soft-ice-cream/DENOISE/actions/runs/51540411130) | [E00](heterogeneous/artifacts/E00) | E00–11 多通道主评估，新父 0–47 | 354816 |
| [51547399706](https://github.com/soft-ice-cream/DENOISE/actions/runs/51547399706) | [emaresults](heterogeneous/artifacts/emaresults) | 按结构分层配对区间和模态统计 | 0 |
| [51541752082](https://github.com/soft-ice-cream/DENOISE/actions/runs/51541752082) | [emarisk](heterogeneous/artifacts/emarisk) | 未用于主评估的父 100–147，双流白模型与迁移检验 | 34272 |
| [51544736487](https://github.com/soft-ice-cream/DENOISE/actions/runs/51544736487) | [emamoments](heterogeneous/artifacts/emamoments) | 已存方向的一阶矩和误差分解 | 0 |
| [51543039927](https://github.com/soft-ice-cream/DENOISE/actions/runs/51543039927) | [O00](heterogeneous/artifacts/O00) | O00–05 桁架用新噪声检验双锤合并策略 | 69120 |
| [51544603819](https://github.com/soft-ice-cream/DENOISE/actions/runs/51544603819) | [emapair](heterogeneous/artifacts/emapair) | 三条路径的共同参考及条件配对 | 0 |
| [51547927372](https://github.com/soft-ice-cream/DENOISE/actions/runs/51547927372) | [emagallery](heterogeneous/artifacts/emagallery) | 从归档时序重建驱动点复 FRF 及分图 | 0 |
| [51548358078](https://github.com/soft-ice-cream/DENOISE/actions/runs/51548358078) | [emaclose](heterogeneous/artifacts/emaclose) | 逐源、逐包、权重身份及统计分母复核 | 0 |

新增 474048 个等价单路窗，优化器更新 0。MU 和 M 共用白模型，窗数只计一次。S 对完全平谱读取既有输出，未计重复前向。每项完整配置可从对应工作流的运行快照和 source.txt 追溯。数字种子和物理条件见 [梁板协议](heterogeneous/ARRAY_DESIGN.md)、[双流设计](heterogeneous/ARRAY_RISK_DESIGN.md)、[少锤](heterogeneous/FEW_HIT_DESIGN.md) 与 [双锤 GLS](heterogeneous/GLS_DESIGN.md)。

### 故障处置与复算边界

- [首次双锤汇总](https://github.com/soft-ice-cream/DENOISE/actions/runs/51544065151) 校验脚本时，稀疏检出缺少 scripts/ippt_plscf.py。已将该目录加入汇总检出，复用同一批 O00–05 源作业，没有重做机械计算。
- 发布绘图代码时 main 已由独立风险测试推进，远端以 HTTP 422 拒绝非快进更新。核对未发生路径冲突后，依据新 main 建立普通后继提交，没有强推或改写原结果。
- [首次梁板汇总](https://github.com/soft-ice-cream/DENOISE/actions/runs/51546126901) 在读取无噪记录时发现，源作业仅在 clean 行上对调了 spectrum 和 db 两个元数据位置。保留原 E00–E11 的 CSV 和 SHA-256。仅在读取时将 method=clean、spectrum=-1、db=native、n=1 识别为无噪参考。对带噪行单独断言谱名和档位。这两个标记不参与模态计算。修复后的汇总和图集复用 [原始矩阵作业](https://github.com/soft-ice-cream/DENOISE/actions/runs/51540411130) 的输出，没有重新生成试验数据。
- 已有结果目录防覆盖。重现时选新的交付位置或以源提交在干净检出中复算，勿删除已发布结果。矩阵作业只上传专属分组，汇总交叉核对全部源码哈希。主面板统计还固定检查所属运行号，独立复现要显式指向重建的矩阵运行号。历史归档不依赖临时 Actions 下载期限。

### 多测点配对复核文件

[主面板统计](heterogeneous/artifacts/emaresults/summary.csv) · [核验记录](heterogeneous/artifacts/emaresults/verification.json) · [同极点与锤次对比](heterogeneous/artifacts/emaclose/paired_checks.csv) · [联合 F1 拆分](heterogeneous/artifacts/emaclose/f1_identity.csv) · [条件级明细](heterogeneous/artifacts/emaclose/components_by_condition.csv) · [汇总校验脚本](heterogeneous/ema_verify.py)

主比较种子 275061。复核种子 275091，按相同分层再抽 4,000 次，另比较共同极点、方法独有配频、原始多锤和联合 F1 各分量。属于已知主结果后的描述性复核。核验了 33 个分组或单项的 418 个文件、35 个依赖源文件、144 份不同干净响应摘要，计 254 张图。三个计数的范围分别是上游结果清单、核验涉及的源码和仿真波形，未将它们解释成独立试件数。
