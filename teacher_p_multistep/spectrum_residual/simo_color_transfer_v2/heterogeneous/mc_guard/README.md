# 多测点冲击响应去噪的高信噪比保护与背景漂移验证

[完整报告](RESULTS_REPORT.md) · [研究决策](DECISION.md) · [原理和限制](MECHANICS.md) · [逐文件 SHA-256](MANIFEST.json) · [第三件实物资格](P2_ELIGIBILITY.md)

本轮依据 mc_quiet.md，在 [mc_quiet](../mc_quiet/README.md) 的旧三面板上做配对实验。只在 GitHub Actions 上运行。数据源包含实物信号及独立人工噪声，原生实物响应与模拟真值分别解释。未在该目录重复发布第三方实物原文件。

## 阅读结果

[定位](P0_DIAGNOSIS.md) · [微调与权重](HEAD_TRAINING.md) · [同分布复测](HEAD_EVALUATION.md) · [背景漂移](DRIFT_RESULTS.md) · [F1 分解](CREDIT_RULE.md) · [分解表](artifacts/mgcredit/attribution.csv)

| 入口 | 说明 |
| --- | --- |
| [无训练保护](artifacts/mgstats/gates.json) | 主候选 Guard，逐个失败原因及微调触发。 |
| [历史条件重放](artifacts/mgstats/review.csv) | 以原面板单元为准复算原始、联合维纳、MC、A。 |
| [总体](artifacts/mgustats/headline.csv) · [分谱](artifacts/mgustats/spectra.csv) · [物理单元](artifacts/mgustats/field_detail.csv.gz) | 每个方法与标定方式的全部指标，含频率、阻尼、MAC、真值弱阶、FRF 和预测。 |
| [配对差](artifacts/mgustats/paired.csv) · [单方法区间](artifacts/mgustats/level_intervals.csv) · [门槛](artifacts/mgustats/screens.csv) | pp 以百分点计，held_rel 为相对差分数。空值代表未定义或无可信真值。 |
| [校正能量](artifacts/mgread/partition.csv) · [动态范围](artifacts/mgustats/dynamic.csv) · [方向](artifacts/mgustats/direction_counts.csv) | 每个分区相对整带配对噪声的可加超额，逐锤符号计数。 |
| [实物分布置](artifacts/mgread/placements.csv) · [模态计数变化](artifacts/mgread/modal_accounting.csv) | 保留 M4 与其余布置，不能当 6 件独立物体。 |
| [压力结果](artifacts/mgdrift/headline.csv) · [同输入对比](artifacts/mgdrift/drift_pairs.csv.gz) · [误开](artifacts/mgdrift/activation.csv) | 相对原输入、同条件联合维纳以及同一方法四窗匹配情形的变化。 |
| [压力检查](artifacts/mgdrift/screens.csv) · [汇总](artifacts/mgread/overview.json) | 方法按预先公布的运行顺序确定，逐项确认试件是否可打开。 |
| [微调合同](TUNE_PROTOCOL.md) · [训练记录](artifacts/mgtrain/trace.csv) · [训练输入](artifacts/mgtrain/stream.csv) · [断点](artifacts/mgtrain/checkpoints.csv) | 训练数据、种子、端点 SHA 与优化状态核对。 |

## 运行顺序和可复现性

[定位记录](DIAGNOSTIC_PLAN.md)、[保护协议](PROTOCOL.md)、[预定筛查](GATES.md)、[压力测试协议](DRIFT_PROTOCOL.md)固定各自阶段的输入、方法和阈值。重跑必须用无既有产物的新副本，保留上游 mc_quiet、mc_fidelity 和固定模型文件，不能删除或覆盖原分支的历史目录。在独立复现仓库的 main 上用下列手动工作流逐项启动。矩阵的 publish 需要全部分块通过才合并。每次启动前确认上一轮产物已经写入，作业运行中保持 main 不动。只有脚本和工作流的 SHA 与本轮一致时才可比较。已发布仓库可以单独重跑最后的复核，不重启推理。

| 工作流 | 执行记录 | 用途 |
| --- | --- | --- |
| [mgdiag](../../../../../.github/workflows/audit-spectrum-simoc2-mgdiag.yml) | [运行 51903679008](https://github.com/soft-ice-cream/DENOISE/actions/runs/51903679008) | 每个训练力源一个参照，两个仿真开发对象和两件实物的首布置定位。 |
| [mgcontrol](../../../../../.github/workflows/audit-spectrum-simoc2-mgcontrol.yml) | [运行 51905268857](https://github.com/soft-ice-cream/DENOISE/actions/runs/51905268857) | 历史模型、白谱等价、随机置换、局部退避、功率缩放及输入一致性控制。 |
| [mgsmoke](../../../../../.github/workflows/audit-spectrum-simoc2-mgsmoke.yml) | [运行 51905616356](https://github.com/soft-ice-cream/DENOISE/actions/runs/51905616356) | 三个面板各一个锤位组，先核验原始输入、背景、预测及历史计数。 |
| [mgpanel](../../../../../.github/workflows/audit-spectrum-simoc2-mgpanel.yml) | [运行 51906243483](https://github.com/soft-ice-cream/DENOISE/actions/runs/51906243483) | 完整的无训练比较。T0–T1、F0–F3、Q00–Q11 共 18 块。此处 T 是桁架编号。 |
| [mgstats](../../../../../.github/workflows/audit-spectrum-simoc2-mgstats.yml) | [运行 51912021457](https://github.com/soft-ice-cream/DENOISE/actions/runs/51912021457) | 33 项主核对及 19 项历史筛查，逐父、频带和更新方向。 |
| [mgtrain](../../../../../.github/workflows/audit-spectrum-simoc2-mgtrain.yml) | [运行 51912292641](https://github.com/soft-ice-cream/DENOISE/actions/runs/51912292641) | 按预案触发的一次微调，源检查点各训练 512 步，核对两个增量里程碑。 |
| [mgupanel](../../../../../.github/workflows/audit-spectrum-simoc2-mgupanel.yml) | [运行 51915023520](https://github.com/soft-ice-cream/DENOISE/actions/runs/51915023520) | 以 U 为前缀的 18 块，重验原方法，加 Norm 和 Tune。 |
| [mgustats](../../../../../.github/workflows/audit-spectrum-simoc2-mgustats.yml) | [运行 51917609414](https://github.com/soft-ice-cream/DENOISE/actions/runs/51917609414) | 使用相同 33+19 项筛查和分母重算终点。 |
| [mgstress](../../../../../.github/workflows/audit-spectrum-simoc2-mgstress.yml) | [运行 51917736176](https://github.com/soft-ice-cream/DENOISE/actions/runs/51917736176) | 以 S 为前缀的 18 块，固定冲击波形，改变标定并比较可观测信号哈希。 |
| [mgdrift](../../../../../.github/workflows/audit-spectrum-simoc2-mgdrift.yml) | [运行 51921896426](https://github.com/soft-ice-cream/DENOISE/actions/runs/51921896426) | 57 项有色背景压力检查，白谱并列报告。 |
| [mgread](../../../../../.github/workflows/audit-spectrum-simoc2-mgread.yml) | [运行 51922102391](https://github.com/soft-ice-cream/DENOISE/actions/runs/51922102391) | 能量闭合、实物逐布置敏感性、模态计数和图件。 |
| [mgcredit](../../../../../.github/workflows/audit-spectrum-simoc2-mgcredit.yml) | [运行 51922462868](https://github.com/soft-ice-cream/DENOISE/actions/runs/51922462868) | 从已封存的逐折结果核算配频、振型拒绝、未配频提名对联合 F1 的贡献。 |
| [mgproof](../../../../../.github/workflows/audit-spectrum-simoc2-mgproof.yml) | 见最终清单 | 从逐折文件独立复算并检查整个目录。运行编号记入最终清单。 |

- Ubuntu 24.04、Python 3.11、NumPy 2.2.6、SciPy 1.15.3、pandas 2.2.3、CPU PyTorch 2.6.0。每个求解进程使用单线程 BLAS。最终复核仅使用 Python 标准库。不同 CPU 的浮点结果可能跨过离散稳定图边界，波形与离散计数差异在逐块 ledger.json 里保留。
- 各块的 OK.json 记录代码和数据身份。calls 保存同一观察与谱矩阵的指纹、逐方法输出指纹，scores 保存逐锤折原始评分。drive 为逐锤输入范围和门控，calibration 为谱估计、独立随机流和置换判定，energy 与 impact 为误差账本。指纹用来检验重复生成，不是完整波形文件。必要原生数据按上游固定来源和哈希复原。源数据下载不可用时应停止。
- 频域推理使用 [mg_local.py](mg_local.py)、[mg_white.py](mg_white.py)、[mg_gate.py](mg_gate.py)。[估谱](mg_csd.py)与[模态评分](mg_score.py)分开。对照算法的定义见 [mc_quiet 方法](../mc_quiet/METHODS.md)。两个训练种子先各自算分，随后平均指标，不平均波形。

## 运行中的几次技术中断

- [控制任务第一次](https://github.com/soft-ice-cream/DENOISE/actions/runs/51904857725)在入口提交校验时发现主分支已前移，尚未运行控制。保留失败运行，重新从同一已提交计算规则启动。
- [背景压力表第一次](https://github.com/soft-ice-cream/DENOISE/actions/runs/51921265451)停在与上一步计分表的交叉检查。单独读取的仿真分块将纯数字布置编号解析成整数，而包含实物命名的总表将它解析成字符串。[修正](https://github.com/soft-ice-cream/DENOISE/commit/563797774a98d11bc26b4269eed78260d1d8e9f2)保留原始编号的完整文本，严格要求所有字段一对一匹配。没有改模型、预测、标定、评分或样本，也没有重复运行压力推理。
- [压力统计第二次](https://github.com/soft-ice-cream/DENOISE/actions/runs/51921732052)已匹配全部 12,744 个共同单元，随后因分组键把谱种和标定方式的顺序颠倒而在断言处中止。[修正](https://github.com/soft-ice-cream/DENOISE/commit/e59db0a34d0541d65db835f0b0efa53af6ddb7aa)明确列名和解包顺序，仍要求所有观察配对、各方法计数和原始输入逐项通过。三次统计调用都只读取同一批冻结结果。

- [独立校验第一次](https://github.com/soft-ice-cream/DENOISE/actions/runs/51923618926)尝试在实物逐折文件中读取仿真专有的 weak 列，因该列不存在停止。校验器现在要求仿真弱阶字段存在、实物弱阶真值缺省，实物汇总弱阶召回为空。只重读封存数据，不填零，不重训或重跑推理。
