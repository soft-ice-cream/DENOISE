# 多测点极点替换与幅相诊断 · 复现索引

**[结论首页](RESULTS_REPORT.md)　[是否值得训练](DECISION.md)　[方法](METHOD.md)　[运行账本和 90 项 SHA-256](MANIFEST.json)**

| 想核对的问题 | 说明 | 直接下载或查看 |
| --- | --- | --- |
| 单改衰减、单改频率、两者都改各有何作用 | [逐极点](SWAPS.md) | [主判据](artifacts/pistats/decay_gate.csv) · [弱阶逐项](artifacts/pistats/weak_fits.csv) · [原频率案例](artifacts/piview/example.csv) |
| 接入旧头之后阻尼更准还是更差 | [盲提名](NOMINATIONS.md) | [各法分布](artifacts/pistats/controls.csv) · [共同配频项](artifacts/pistats/common_deltas.csv) |
| 桁架 X 谱为什么低 8.33 个百分点 | [实物分解](NOMINATIONS.md) | [逐布置](artifacts/pistats/field_sites.csv) · [逐留锤](artifacts/pistats/field_folds.csv) |
| 直接给真极点，还剩多少机械响应 | [同向与正交](ALL_MODES.md) | [逐父](artifacts/pifixed/fixed_parents.csv) · [逐真实弱阶](artifacts/pifixed/fixed_weak_rows.csv) |
| 另换一次扰动能否重现误差 | [跨噪声重复性](REPEATS.md) | [34,590 行配对结果](artifacts/pirepeat/noise_rows.csv.gz) · [力组区间](artifacts/pirepeat/noise_deltas.csv) |

## 来源和范围

- [原始提交](https://github.com/soft-ice-cream/DENOISE/tree/d56da308132baf289527c708fb195019874af034) → [本轮事前规约](https://github.com/soft-ice-cream/DENOISE/commit/41c87c780f07401514512352b3027d639bbf004f) → [四格试验和盲提名](PROTOCOL.md)。主判据锁定后才提出[全参考复核](POSTCHECK.md)和[两次扰动的误差核算](REPEAT_CHECK.md)。评审文件 cc_readout.md 的 SHA-256 记入清单，未原文发布。
- 输入使用[上一轮记录](../cc_readout/README.md)和[实际观测及谱构造](../cc_readout/paired_sources.py)。IPPT 桁架和 IIT Mandi 框架的作者、许可和预处理沿用[实测归属](../crosshammer/README.md)。只用已有派生量，无新增实物记录。多测点联合分析使用独立锤力和响应，实物参照有不确定性。
- 仿真沿用[原物理求解器](../timing/known_system.py)，结构种子为 [277101, 力组, 单元]，6 组实测激励各 8 个结构，带内 6 或 10 阶。对相同种子重建输入及无噪控制以核对原始身份。2048 点，8192 Hz，160–1200 Hz。每次噪声抽样有 48 父 × 2 档 × 3 谱，O/V 两次共 576 个频响组。重放已有噪声标识，不增加随机试验。另做 48 × 3 份无噪控制。实物和仿真各自使用原采样和频带，不能把桁架的频格直接套到框架。
- 仿真 4,608 个参考项 × 7 个提名源，共 32,256 行。CC 配到 4,349 项。每项 5 张设计 × 4 个读出给出 86,980 个结果。00 和全真表在同组内共享，故多右端的设计求解数为 576 × 2 + 4,349 × 3 = 14,199。另有原求解器复核和无噪辨识。这些线性拟合不更新模型。新增网络前向、训练更新、新试件和新增噪声抽样均为零。

## 执行与追溯

实验只在 GitHub 托管 CPU 上计算，依赖版本和运行目录见各工作流。每次使用干净检出，先执行 `git pull --ff-only origin main` 并核对提交。只提交实验自身输出，历史模型、质量标志、旧成绩和提名表均未改变。

| 步骤 | 程序 | 工作流及已完成运行 | 校验 |
| --- | ---: | ---: | ---: |
| [piswap](../../../../../.github/workflows/audit-spectrum-simoc2-piswap.yml) | [audit_archive.py](audit_archive.py) | [Actions 51807157464](https://github.com/soft-ice-cream/DENOISE/actions/runs/51807157464) | [SL](artifacts/piswap/SL/OK.json) · [SR](artifacts/piswap/SR/OK.json) |
| [pistats](../../../../../.github/workflows/audit-spectrum-simoc2-pistats.yml) | [report_figures.py](report_figures.py) | [Actions 51807616581](https://github.com/soft-ice-cream/DENOISE/actions/runs/51807616581) | [文件清单](artifacts/pistats/OK.json) |
| [pifixed](../../../../../.github/workflows/audit-spectrum-simoc2-pifixed.yml) | [full_reference.py](full_reference.py) | [Actions 51808642192](https://github.com/soft-ice-cream/DENOISE/actions/runs/51808642192) | [文件清单](artifacts/pifixed/OK.json) |
| [piview](../../../../../.github/workflows/audit-spectrum-simoc2-piview.yml) | [case_plot.py](case_plot.py) | [Actions 51809376572](https://github.com/soft-ice-cream/DENOISE/actions/runs/51809376572) | [文件清单](artifacts/piview/OK.json) |
| [pirepeat](../../../../../.github/workflows/audit-spectrum-simoc2-pirepeat.yml) | [repeat_geometry.py](repeat_geometry.py) | [Actions 51810314324](https://github.com/soft-ice-cream/DENOISE/actions/runs/51810314324) | [文件清单](artifacts/pirepeat/OK.json) |

### 如何复核已保存的数值

1. [SL](artifacts/piswap/SL) 与 [SR](artifacts/piswap/SR) 各有四个分片。每个分片含 tracks、controls、swaps 压缩 CSV 与 vectors NPZ。行由相同分片内的 matrix_row 关联。fit 数组每行含 CC、Wjoint、raw、clean、连续真值和 FOH 六张 3 × 4 复矩阵。isolated 为单阶独立项对留数的贡献，neighbor 为四种读出下相邻已指派阶的矩阵。照[替换程序](separate_poles.py)读取。邻阶不存在时按表中空身份处理，零占位不代表命中。拟合结果和派生表是真实数据，清单只用于完整性校验。
2. [统计目录](artifacts/pistats)含各层级单元格、线性分解、邻阶、命中、条件数和重抽明细。先用[核验程序](evidence_checks.py)核对归档，再参考[仿真配对](paired_summary.py)和[实物分解](field_gap.py)。有符号改善在四格中为原误差减干预误差。全参考补充表使用试验减基准，符号定义见各报告。CSV 比率为小数，空值不填成零。两次噪声不得当成两份结构。
3. 全参考核查关联[旧极点向量](../cc_readout/artifacts/crscores)的 references 与 matrices 文件，按同一分片的 vector_idx 读取。所有新结果见 [pifixed](artifacts/pifixed)、[piview](artifacts/piview)、[pirepeat](artifacts/pirepeat)。最后一项对应 1,356 桁架、7,872 框架、4,608 仿真共 13,836 个参考行，按两份噪声对齐得到 6,918 对，五种读出分别核算。
4. 统计复算不需要新网络推理。可在 GitHub 独立临时检出中按上述工作流使用各程序执行前的提交，保留上游结果，写入空的对应输出目录和来源文件，跳过发布步骤。主统计的代码提交为 [948e91f](https://github.com/soft-ice-cream/DENOISE/commit/948e91f982b1dd3d748f89a5c85b4156a0116e3c)。训练、测试和日常推理入口不依赖这里的真值诊断。不要向已有输出目录重复运行。
5. 从头重放四格线性拟合需要上轮 [SL/SR 频带缓存](../cc_readout/TEMPORARY_BANKS.json)。这些 Actions 临时输入预定在 2026-12-29 UTC 到期，之后如需重建必须走上轮的独立重放流程，单独核对预测并记前向成本。本轮永久归档的复留数、逐项表、统计和图不随临时缓存过期。原始波形和临时教师输出没有重复收入本目录。

## 误差检查与运行记录

| 核对内容 | 结果 |
| --- | ---: |
| 与历史估计的模态频响误差、留锤相对误差最大标度差 | 8.66 × 10⁻¹²、4.66 × 10⁻¹² |
| 用旧表有限位数极点重建的复留数最大标度差 | 5.03 × 10⁻⁹ |
| 与原独立求解器的复留数最大标度差 | 2.09 × 10⁻¹³ |
| 六项复矩阵分解、投影分解最大标度差 | 1.70 × 10⁻¹⁴、3.32 × 10⁻¹⁵ |
| 设计秩亏、条件数至少 10⁶ 的记录 | 0、0 |
| 最大列归一化条件数 | 123.737 |
| 四格对称分解闭合、实物 F1 闭合 | 3.60 × 10⁻¹⁶、9.34 × 10⁻¹⁴ |
| 60 组原固定极点幅差、MAC 最大差 | 4.98 × 10⁻¹³、4.83 × 10⁻¹³ |
| 跨噪声参考差、双分解闭合最大标度差 | 0、7.48 × 10⁻¹⁶ |
| 5 种方法共 60 组两批均值与独立复算差 | 2.76 × 10⁻¹¹ |

标度差逐元素以绝对差除以 max(1, 参考绝对值)。浮点闭合与经验可靠性是两个问题。完整结果见[核验](artifacts/pistats/integrity.json)和[全清单对照](artifacts/pifixed/old_comparison.csv)。

补充核算的[首次运行](https://github.com/soft-ice-cream/DENOISE/actions/runs/51808184386)被历史一致性检查拦截。实物各锤参考阶数不等，直接合并所有阶会使部分锤权重过大，曾出现 0.00823529 的差。按原定义先表内平均、再设置内和设置间等权后，60 组全部复现。没有改原指标、阈值或前向。另一次[画图失败](https://github.com/soft-ice-cream/DENOISE/actions/runs/51808761588)来自 Python 复数标量的共轭调用，仅改用 conjugate() 重新绘图。两个失败都未发布不完整结果。

90 个有清单的核心脚本、规约和结果已从 GitHub 的两个结果快照按原字节回读，共 70,976,594 字节，文件长度及 SHA-256 均相符。各步骤的 source.txt、OK.json 与仓库提交共同记录来源。
