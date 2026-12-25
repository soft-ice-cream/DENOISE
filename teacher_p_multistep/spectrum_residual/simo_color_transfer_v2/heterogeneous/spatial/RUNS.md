# 复核与复现

[主报告](RESULTS_REPORT.md) · [独立数值核验](NUMERICAL_AUDIT.md) · [决策](DECISION.md)

## 运行顺序和预算

原始分支 [1161f20](https://github.com/soft-ice-cream/DENOISE/commit/1161f20b7026373c59a3b9b3d5eae43b6ab178d8)，主设计及无网络检查 [144dc63](https://github.com/soft-ice-cream/DENOISE/commit/144dc63080a0d37ea91b5c9fb70b49232a2689e7)。主实验后添加 [同极点重放设计](REPEAT_DESIGN.md)和[并列处理设计](TIE_DESIGN.md)，保留原统计。运行文件均在 GitHub，临时读入的 IPPT 数据不进版本库。

| 工作流 | 脚本 | 内容 | 白模型样本等价量 | 远端记录 |
|:---|---:|---:|---:|---:|
| [vectest](../../../../../.github/workflows/audit-spectrum-simoc2-vectest.yml) | [check.py](check.py) | 代数、旧 E00 样例与原 37/58 事件重建 | 0 | [51705379549](https://github.com/soft-ice-cream/DENOISE/actions/runs/51705379549) |
| [vecpanel](../../../../../.github/workflows/audit-spectrum-simoc2-vecpanel.yml) | [arrays.py](arrays.py) | 新 48 梁板，Z00–11 | 64512 | [51705707326](https://github.com/soft-ice-cream/DENOISE/actions/runs/51705707326) |
| [vecreal](../../../../../.github/workflows/audit-spectrum-simoc2-vecreal.yml) | [field.py](field.py) | 原桁架重放与两组新扰动，J00–05 | 41472 | [51706074636](https://github.com/soft-ice-cream/DENOISE/actions/runs/51706074636) |
| [vectruss](../../../../../.github/workflows/audit-spectrum-simoc2-vectruss.yml) | [field_stats.py](field_stats.py) | 桁架按配置与跨流分解 | 0 | [51706885263](https://github.com/soft-ice-cream/DENOISE/actions/runs/51706885263) |
| [vecarrays](../../../../../.github/workflows/audit-spectrum-simoc2-vecarrays.yml) | [panel_stats.py](panel_stats.py) | 按独立结构做配对重采样 | 0 | [51706957321](https://github.com/soft-ice-cream/DENOISE/actions/runs/51706957321) |
| [vecplot](../../../../../.github/workflows/audit-spectrum-simoc2-vecplot.yml) | [illustrate.py](illustrate.py) | 图、预选频响和输入核对 | 0 | [51707410493](https://github.com/soft-ice-cream/DENOISE/actions/runs/51707410493) |
| [vecrepeat](../../../../../.github/workflows/audit-spectrum-simoc2-vecrepeat.yml) | [repeat.py](repeat.py) | 参考极点身份对齐，零前向 | 0 | [51708431138](https://github.com/soft-ice-cream/DENOISE/actions/runs/51708431138) |
| [vectie](../../../../../.github/workflows/audit-spectrum-simoc2-vectie.yml) | [tie_audit.py](tie_audit.py) | 并列及数值干预，U00–05 | 41472 | [51709221262](https://github.com/soft-ice-cream/DENOISE/actions/runs/51709221262) |
| [vecstable](../../../../../.github/workflows/audit-spectrum-simoc2-vecstable.yml) | [tie_stats.py](tie_stats.py) | 同批配对数值诊断和新扰动 C | 0 | [51710055149](https://github.com/soft-ice-cream/DENOISE/actions/runs/51710055149) |
| [vecclose](../../../../../.github/workflows/audit-spectrum-simoc2-vecclose.yml) | [seal.py](seal.py) | 精确有理数、合成矩阵与全量校验 | 0 | [51710580060](https://github.com/soft-ice-cream/DENOISE/actions/runs/51710580060) |

累计 147,456 个单通道白模型样本等价量，其中主实验 105,984，数值复核 41,472。U 分块对 A、B 两套输入重新取预测，再加一组 C。这部分已计入，不能把重放算成新试件。MU 和 M 共用 P1 结果，M 再用三个已有谱修正头。每个多路观测按 8 倍通道数计。没有更新模型或优化器。

## 冻结来源与随机流

- [白模型清单](../../../../../teacher_p/manifest.json)，本次 P1 权重内容哈希（不等同于清单文件 SHA-256） `63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f`。谱头封存标识 `28a6193c4018206eb5432ed5bd81e8ed9801b61b6689f645cf4099c02a88a1d2`。见 [适配入口](../../adapter.py)、[视角及边缘噪声](../marginal_noise.py)、[原谱头协议](../../../train_v2/PROTOCOL.md)。本次只读已有权重。
- 梁板 id=200…247，结构键 [275041, id]，驱动位置为 (id // 4) % 2。扰动键 [275051, id, drive, dB, 0]，同一键在 W、Mx、R、Pink 间共用白创新。48 个结构、96 份创新、384 组不同含噪输入。期望带内 0、5 dB，实测单次相对名义偏差最大 0.320 dB。按 id % 8 分层，Bootstrap 种子 276131。见 [Z00 输入](artifacts/Z00/identity.csv)、[单例物理核验](artifacts/Z00/source_rows.csv)、[物理代码](../ema_physics.py)。
- 桁架复用既有[来源与归档哈希](../artifacts/modified/archive.csv)和[文件对应表](../artifacts/modified/files.csv)。加载时逐锤核对原文件、解析后的力、响应及频带。参见[下载与转换](../structure_files.py)、[加噪](../truss.py)、[主设计](../FEW_HIT_DESIGN.md)。配置顺序 M1、M3、M4、M2-M5、M3-M4、M3-M5，序号从 0 起。每次的第 b 锤，谱型参数流 [274312,9100+配置序号,b,4401]，白创新键 [seed,9100+配置序号,b,dB]。历史 274921，A、B 为 276101、276102，最后一次 C 为 276201。实测记录与原始锤击均未增加。
- 附加复扰动键 [276211,配置序号,seed,dB,留出锤号]。仅在 FRF 上做数值敏感性解释。原 pLSCF 控制种子 42，接口对照种子 276231。
- 载入时核对 P1 与谱头标识。每个推理分块结束后再次核对 P1 内容哈希并检查无参数梯度。Python 3.11、CPU PyTorch 2.6.0、NumPy 2.2.6、SciPy 1.15.3。固定 BLAS/OMP 单线程与数值环境见各工作流。单配置两个进程承担独立辨识。历史神经输出跨运行未全部逐位一致。结论只比较同轮同折，具体差异见[数值报告](NUMERICAL_AUDIT.md)。

## 怎样核对已有结果

1. [最终检查](artifacts/vecclose/OK.json)列出复核阶段的文件摘要。[总表](artifacts/vecclose/ledger.csv)给出此前 30 个分块和统计目录的 362 个文件条目，逐分块的 `OK.json` 也在内。[运行键](artifacts/vecclose/runs.csv)记录工作流请求提交、实际检出提交、运行号及等价量。[代码](artifacts/vecclose/source.json)和[工作流](artifacts/vecclose/workflows.json)另有 SHA-256。原始模型、上轮分块未重写。
2. 查看 [Z00–11](artifacts/vecarrays/jobs.csv) 的每个 `results.csv`、`poles.csv.gz`、`energy.csv` 和 `identity.csv`。Z00、Z01 额外存 8 个预选案例全测点复 FRF，[线性与对数频响](artifacts/vecplot/GALLERY.md)逐方法分开。由数组独立核对 96 项相对误差，最大绝对偏差 $1.78\times10^{-15}$。
3. [J00–05](artifacts/vectruss/jobs.csv) 有每折 `results.csv`、配频 `links.csv.gz`、八组合 `cubes.csv.gz`、`decomposition.csv`、`factors.csv`、`energy.csv`、`replay.csv`。全部 4,484 个共同配频记录完成八组合重建，含 W、原流及两种锤数。两端 MAC 最大重建差 $1.37\times10^{-13}$ 以内。逐频几何误差分解的最大闭合差小于 $3\times10^{-16}$。
4. [U00–05](artifacts/vecstable/jobs.csv) 的 `stress.csv` 保存每种探测和规则的逐次结果，`reference_switch.csv` 是输入和参考两侧的交换，`identity.csv` 给出复测的输入和输出摘要。[总计](artifacts/vecclose/numbers.csv)、[逐配置配对差](artifacts/vecclose/deltas.csv)以及[独立接口回归](artifacts/vecclose/implementation.csv)可直接读取。
5. 历史运行的汇总有明确键。仿真 `all` 只含三种有色，W 单列。桁架 `new` 为 A 和 B，`replay` 为历史噪声的重放。数值补测中 `AB`、`A`、`B` 重叠，不可再次相加。处理汇总表时不要将空单元格当零。

## 如何在隔离环境复现

每个阶段在干净检出上先快进同步，手工触发。工作流拒绝已存在的同名输出，**不要直接向封存的主分支重复派发**。独立复算应在隔离的 GitHub 复现检出中从上面记录的代码版本和对应上游输入开始，在隔离副本中为新结果使用无同名产物的目录。工作流提供精确依赖、导入路径和运行命令。矩阵组与汇总组依次为 vecpanel → vecarrays、vecreal → vectruss、vectie → vecstable。汇总提供各自 `source_run`，按运行号与 SHA 核对，不从“最新”猜测。矩阵中间制品有时限，合并的分块和结果已提交至 main，不依赖制品过期时间。只查数值使用现存 CSV 和 NPZ，无须重跑。
