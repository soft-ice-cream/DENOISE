# 未知互谱下的多测点锤击试验

[主报告](RESULTS_REPORT.md) · [决策](DECISION.md) · [桁架及弱阶机制](MODAL_AUDIT.md) · [统计与公式](METHODS.md) · [先决协议](PROTOCOL.md) · [完整性清单](MANIFEST.json)

本目录使用上一轮[已封存文件](../mc_fidelity/MANIFEST.json)。原模型、两种头、训练代码和历史结果均留在原处。用既有训练种子 294101、294102 的第 512 步权重，A 作主比较，B 只追踪已有短链损失。代码、表和报告在 GitHub 保存，实验运行于 GitHub Actions 的 Ubuntu 24.04 CPU。没有将第三方测量原始文件作为本轮产物再次上传。

## 读表指南

| 问题 | 可直接打开的表 |
|---|---|
| 标定时长、信噪比与总体结果 | [三谱均值和原生条件](artifacts/qestats/headline.csv) · [按谱结果](artifacts/qestats/individual_spectra.csv) · [两个训练种子和 O/V](artifacts/qestats/seeds_repeats.csv) |
| 决策依据 | [决策 JSON](artifacts/qestats/gates.json) · [四窗评估](artifacts/qestats/blind_gate.csv) · [高 SNR 检查](artifacts/qestats/no_harm.csv) · [关键区间](artifacts/qestats/key_intervals.csv) · [配对长表](artifacts/qestats/paired.csv) |
| 互谱与退化来源 | [谱误差](artifacts/qestats/spectrum_quality.csv) · [主指标斜率](artifacts/qestats/sensitivity_main.csv) · [各谱斜率](artifacts/qestats/sensitivity.csv) · [X 相对 Mx 及 R 相对 X](artifacts/qestats/color_contrasts.csv) · [白谱下修正误触发](artifacts/qestats/white_leakage.csv) |
| 模型输出与机械变化 | [方法差](artifacts/qestats/mechanisms.csv) · [原生改动及传递上下界](artifacts/qestats/distortion.csv) · [实际 SNR](artifacts/qestats/realized_snr.csv) · [A 相对 MC 的输出改动](artifacts/qestats/head_strength.csv) |
| 面板内差异 | [父结构](artifacts/qestats/parents.csv.gz) · [变好变差的父结构数](artifacts/qestats/parent_changes.csv) · [实物逐布置](artifacts/qestats/field_units.csv) · [实物配对](artifacts/qestats/physical_pairs.csv) · [实测背景处理](artifacts/qestats/frame_background.csv) · [背景来源](artifacts/qestats/native_frontend.csv) |
| 桁架误差拆解 | [逐布置差](artifacts/qestats/truss_split.csv) · [各方法](artifacts/qestats/truss_counts.csv) · [每折变化](artifacts/qestats/assignment_changes.csv) · [逐根](artifacts/qestats/roots_joined.csv.gz) · [属性](artifacts/qestats/root_profile.csv) · [跨扰动](artifacts/qestats/replica_summary.csv) |
| 链长与断链 | [链长分解](artifacts/qestats/chain_decomposition.csv) · [短链清单](artifacts/qestats/breaks_join.csv) · [中断统计](artifacts/qestats/breaks_summary.csv) |
| 运算记录 | [控制](artifacts/qecontrol/controls.json) · [小批复现](artifacts/qesmoke/ledger.json) · [正式逐单元](artifacts/qestats/ledger.csv) · [相对前轮](artifacts/qestats/replay.json) · [全部汇总](artifacts/qestats/all_scores.csv.gz) |

主表 F1、召回、MAC 用 0 至 1 的比例。sensitivity 和 sensitivity_main 两张表的 F1 和弱召回已乘 100，逐项检查单位列。带 `_pp` 的差是百分点，`truss_split.csv` 的 F1 也是百分点。`f13/f14` 是三级和四级 F1。`forecast_relative` 为两种方法平均误差的比值减 1。`weak_joint/weak` 只对仿真有定义，实物空白表示不可得。`db=-1` 是没有另加噪声的占位值。`site` 中 T 是布置，F 是损伤状态和位置，Q 是对应的力来源组。`cal=Inf` 指正则化互谱的极限，`L4` 指四个独立窗口。`method=A0_W` 表示 A0 提名、Wjoint 读出。`Zero` 保存统一接口下各方法的直接返回值。

[高信噪比附加诊断](artifacts/qestats/high_snr_components.csv)含 MC 和 A 的精确损失差及改动能量的区间。此表与[删根重算](artifacts/qestats/deletion_check.json)仅作归因。所有极点、指标、实际每锤互谱和图表均可用已给脚本和原始来源重建。表内保留输入、互谱与输出摘要，不含每锤完整时域张量。

## 模型来源

白主干既有文件指纹为 `63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f`，以[原模型控制表](artifacts/qecontrol/controls.json)和[前次训练清单](../mc_fidelity/MANIFEST.json)为准。旧端点并未重复训练或覆盖。

| 臂 | 种子 | 步数 | 已见 | 端点文件 SHA-256 |
| --- | ---: | ---: | ---: | ---: |
| A | 294101 | [512](../mc_fidelity/artifacts/mftrain/A0/weights_0512.pt) | 196608 | `14e340d3a8c29b98cfd08624eafa432a9df08b48e42a803dbf677d37f47cce9e` |
| A | 294102 | [512](../mc_fidelity/artifacts/mftrain/A1/weights_0512.pt) | 196608 | `76d4e4d1a0a1447124ce4a8203f20865177987e2cc7f4d432e2d9825f3e7149f` |
| B | 294101 | [512](../mc_fidelity/artifacts/mftrain/B0/weights_0512.pt) | 196608 | `aa57d9c42073e028040b47981dbfd4422e49173cbe67b46b7ac7184606a5e801` |
| B | 294102 | [512](../mc_fidelity/artifacts/mftrain/B1/weights_0512.pt) | 196608 | `cf40982f62eaf032b12166a795f84c79852526272a99d0895b39c766a4bb333b` |

## 复算和追溯

每个正式块的 [artifacts](artifacts) 中有 `source.txt`、`OK.json`、`ledger.json` 和按 uid 保存的 gzip CSV。`Q00…Q11` 为 12 个力来源块，`T0/T1` 为六布置，`F0…F3` 为 16 个状态位置组合。`scores_*.csv.gz` 按信号、加噪批次、谱、锤折、训练种子、标定方式和链长给出量值。`csd_*` 为每锤谱误差。`calls_*` 是同一标定入口的输入、互谱和输出指纹。`inputs_*` 保留与上轮对应的观测和创新身份。`breaks_*` 只在有短链时生成，`edges_json` 记录所有候选短链两端的频率、阻尼容差及配对信息。桁架另含 `refs_*`、`roots_*`、`share_*`，框架另含 `native_*`。

1. 从源提交 [be770015](https://github.com/soft-ice-cream/DENOISE/tree/be770015d46523c06bfae5be406521e58056c302) 保留全部历史依赖。若要在独立副本从零复跑，只取本目录的脚本、文档与下列八个工作流，不带本目录已发布的 `artifacts` 和 `MANIFEST.json`。原仓库有防覆盖检查。无需重新训练，无需更改旧文件。
2. [控制](../../../../../.github/workflows/audit-spectrum-simoc2-qecontrol.yml)核验上一阶段清单、正交 FFT 约定与冻结预测，再运行[小样本复现](../../../../../.github/workflows/audit-spectrum-simoc2-qesmoke.yml)。`qe_run.py` 是复现试跑入口，只用于 `qesmoke` 的复现。正式入口为 [qe_panel.py](qe_panel.py)。通过[18 块矩阵](../../../../../.github/workflows/audit-spectrum-simoc2-qepanel.yml)从原来源读取相同多测点记录。每个工作流都先执行 `git pull --ff-only origin main` 并验证初始 HEAD，正式发布还复查每块的来源与代码摘要。
3. [汇总](../../../../../.github/workflows/audit-spectrum-simoc2-qestats.yml)只读已有分块。顺序为来源复核、谱误差、主表、配对区间、机制分析、作图。图由 [qe_plots.py](qe_plots.py)生成。已封存读者可在干净检出中直接使用[独立核验](../../../../../.github/workflows/audit-spectrum-simoc2-qeproof.yml)。已有清单时逐项核对并退出，不重算去噪。
4. [最初的矩阵运行](https://github.com/soft-ice-cream/DENOISE/actions/runs/51889721973)在历史比对时将 10、20、30 dB 新条件也查询到只有 0/5 dB 的旧表，Q09 抛出 KeyError。其余任务停止，未发布分块。修正仅限制历史匹配到 0/5 dB，并断言旧表交集的记录数。[修正运行](https://github.com/soft-ice-cream/DENOISE/actions/runs/51891264931)保持新档位、窗口、噪声种子、模型、评估和预定判据。无效运行使用过计算资源，不计为额外独立样本，未归档的部分工作量无法精确追溯。

5. 修正后，17 块通过，Q10 的 644880 在旧表上出现留锤误差差 1.10618e−7、模态重构误差差 2.11244e−7，超过固定代码要求 1e−7。该父的提名数、配频、联合命中和拒绝数没有变化，F1 差 4.71e−14。矩阵的整批自动发布被阻止。已成功的六个实物分块由[独立工作流](../../../../../.github/workflows/audit-spectrum-simoc2-qefield.yml)逐项复验后发布，见[先行报告数据](https://github.com/soft-ice-cream/DENOISE/actions/runs/51895283260)和[全量复核](artifacts/qestats/field_replication.json)。
6. [恢复工作流](../../../../../.github/workflows/audit-spectrum-simoc2-qefix.yml)固定首个父 644880 的 5 dB、R/W 两谱、O 复本、8 条记录及 7 路输出，先查 112 项旧 SHA 和同机新旧接口逐值一致。只按历史指纹判断计算路径，未读取任何模态得分用于选择。[AMD](https://github.com/soft-ice-cream/DENOISE/actions/runs/51894630399) 与 [Intel](https://github.com/soft-ice-cream/DENOISE/actions/runs/51895675068) 的两次 AVX512 检查，新旧接口差 0，各 80 份与历史 SHA 不同，均在面板前退出。另一次[检出](https://github.com/soft-ice-cream/DENOISE/actions/runs/51895330166)遇到实物分块刚发布使主分支前移，HEAD 校验阻止运行。
7. 最终[仅补 Q10](https://github.com/soft-ice-cream/DENOISE/actions/runs/51896087583)，运行器 AMD EPYC 7763 64-Core Processor，PyTorch 指令集 AVX2，原生分派下 112 项全部逐值符合，见[实测指纹](artifacts/Q10/fingerprint.json)。在同一分派下执行相同七个计算源文件，沿用全部八个父、原序列和全部复现阈值。没有换样本、修改预测或放宽数值标准。旧运行器硬件未做完整存档，不从指纹倒推其 CPU 型号。
8. [仿真组装](https://github.com/soft-ice-cream/DENOISE/actions/runs/51899958113)从两次计算取对应 11 + 1 个成功分块，逐项核验源提交、运行号、控制、文件和脚本哈希，[组装脚本](../../../../../.github/workflows/audit-spectrum-simoc2-qemerge.yml)不再推理。[正式汇总](https://github.com/soft-ice-cream/DENOISE/actions/runs/51900291877)只在 18 块均落库后计算。逐个工作流已有结果时拒绝覆盖。临时工件依赖原运行号，有效期 14 天，持久产物在本目录 Git 中，不靠临时下载。
9. 复算现有结果优先使用封存表和 `qe_verify.py`，必要时在独立检出仅移除副本中的汇总输出再使用 `qe_stats.py`。重新执行全推理时须保留上阶段依赖、相同外部文件来源和数值环境。正常 18 块全部成功时，原矩阵可直接发布，跳过本次特有的恢复和手工组装。恢复工作流及最终来源验证包含本轮特定运行号，不可将其他运行的产物改名冒用此清单。
