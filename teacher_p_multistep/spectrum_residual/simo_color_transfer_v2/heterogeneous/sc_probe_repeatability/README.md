# Probe30 同方法跨批重复性

[预登记](PLAN.md) · [结果报告](RESULTS_REPORT.md) · [后续决策](DECISION.md) · [运行与输出校验](SEAL.json) · [输入 SHA-256](results/inputs.json)

## 复核路径

[手动工作流](../../../../../.github/workflows/audit-spectrum-simoc2-ov.yml)只在 GitHub Actions CPU 运行。三棵上游目录树与计划文件按 Git 对象锁定，取 Q00–Q11 的归档表及全精度数组。两锤建模，第三锤留出。没有引入新的波形、网络、教师调用、训练、H1、pLSCF 或 LSFD 计算。仍为单通道去噪、多测点联合 EMA。ST0、ST1 是原 294101、294102 第 512 步的成绩。Ws 不含网络种子。

1. [明细预检](https://github.com/soft-ice-cream/DENOISE/actions/runs/52080812923)运行 `ledger`。[audit.py](audit.py)核查输入和真值，从原生候选完整表按频率指派。每组 3 次跨批和 4 次同批跨方法。另做反向重新求解检查。
2. [发布运行](https://github.com/soft-ice-cream/DENOISE/actions/runs/52081536683)执行 `release`。在本目录依次运行 `python -P -u ../mc_pole_support/checked.py audit.py`、`python -P -u ../mc_pole_support/checked.py summarize.py`，设置 `PYTHONPATH=.`。[summarize.py](summarize.py)使用 12 个力源簇、种子 298021、4,000 次配对重采样。独立作业运行 `python -P -u ../mc_pole_support/checked.py verify.py release`，通过后才发布。
3. [verify.py](verify.py)从上轮未配根流向重建每个源端的新增集合，按原始频率重算所有跨表指派，核验单根、交集、四类计数及分位区间。完整重放使用 SEAL 中的源提交、固定依赖和空输出目录。复核已归档结果只需运行 `verify` 阶段。[封存复核](https://github.com/soft-ice-cream/DENOISE/actions/runs/52081787837)对比输入、输出和脚本哈希，不写回仓库。

[首次发布尝试](https://github.com/soft-ice-cream/DENOISE/actions/runs/52081344051)在独立复算区间时停止，未写入结果。验证器将列名 compare 读成了同名方法，筛选得到空表。[修正提交](https://github.com/soft-ice-cream/DENOISE/commit/f1cca6fa9100f6df6b151e470962d162d5dd3735)改为显式列索引并检查各组完整性、标定及独有计数。重新运行了完整流程，配对与统计脚本未变。

## 读表说明

- [输入调用](results/calls.csv.gz)、[批次身份](results/identity.csv)、[异常清单](results/exceptions.csv)、[簇与标定覆盖](results/support.csv)按 uid、spectrum 与 holdout 追溯，caseO 和 caseV 回指原序。仅在同父结构同谱内比较。calibration 表示整组单路自谱 S 指纹是否一致。参考来自同编号的 [mc_pole_support](../mc_pole_support/MANIFEST.json)，原生候选来自 [sc_joint_ema](../sc_joint_ema/MANIFEST.json)。
- [逐对](results/pairs.csv)、[基数与空组](results/pair_summary.csv)、[完整指派](results/links.csv.gz)中跨批方向固定 O 到 V，同批固定 Ws 到 ST。empty 的 left 或 right 指该侧没有新增未配根。changed 为反向重新求解时完整指派有变化，changedExtra 为筛选后的对应关系有变化。j 和 i 只在各自表内有效。
- [逐根](results/roots.csv.gz)和[逐组四类计数](results/counts.csv.gz)中，model 和 batch 决定源端，compare 指同批另一方法。n10 仅跨批重现，n01 仅跨方法重现，n11 两者都重现，n00 均未重现。D 为四类合计。Ws 分别与两种子比较，源端相同，不可将两个对照计为独立根。没有新增的组保留在 counts。
- [重复根位置](results/repeat.csv)和[按谱汇总](results/repeat_summary.csv)每个跨批 ST 重合对只登记一次。wsO、wsV 表示该批与 Ws 新增根配上，exclusive=1 表示两端均没有此类对应。该标记不代表附近没有其他 Ws 候选。
- [逐簇分母](results/clusters.csv.gz)、[配对区间](results/intervals.csv)、[标定子集差](results/calibration_contrast.csv)、[预登记分叉](results/decision.json)中，R、C 分别为同方法跨批率和同批跨方法率，均为百分数，delta 为百分点差。reverse、reverseR 是反向重解下的差及同法率。后缀 lo、hi、n 为区间端点和有效重采样次数。equal 行中计数为合计，比例是三谱等权，不能直接用合计计数相除。main 为全部合格组，available 要求两个目标表均有新增，equalS 与 changedS 按指纹关系分层。缺分母的结果留空，缺少对照时标定子集差只保留表头。
