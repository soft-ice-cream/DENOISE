# 单通道联合 EMA 的逐参考复核

[研究结果](RESULTS_REPORT.md) · [后续选择](DECISION.md) · [预登记](PLAN.md) · [结果与代码校验](SEAL.json) · [输入文件 SHA-256](results/inputs.json)

## 复现

[手动工作流](../../../../../.github/workflows/audit-spectrum-simoc2-ref.yml)仅在 GitHub Actions CPU 上运行。教师、模型前向、训练、pLSCF、LSFD、新 H1 干预均为零。ST 和 SA 的种子编号 0、1 各指向 [294101、294102 第 512 步](../sc_joint_ema/INPUTS.json)的原成绩，无新权重。−1 表示没有网络种子的 Ws 对 raw。只读原 18 个块，不重建原始记录。

1. [明细预检](https://github.com/soft-ice-cream/DENOISE/actions/runs/52069899694)执行 `ledger`。按两棵上游 Git 目录树、原清单及分块哈希检查源对象。只取旧实物参考的 held_p、held_v。全精度提名在各自原序中一一配对，不允许重排后任取最近根。
2. [正式运行](https://github.com/soft-ice-cream/DENOISE/actions/runs/52070710179)的 `release` 在干净检出运行 [audit.py](audit.py) 和 [summarize.py](summarize.py)。第二个作业另取原始评分与本次导出文件，运行 [verify.py](verify.py)，通过后才发布。完整重放需使用清单中的源提交及空输出目录。复核已封存结果使用 `verify`，仅验算，不会更新文件。
3. [首次发布检查](https://github.com/soft-ice-cream/DENOISE/actions/runs/52070446840)把平均真阶数 8 当成了每个父结构的固定值，断言失败，未发布。[修正](https://github.com/soft-ice-cream/DENOISE/commit/e65d1c001d6c82b8e3f4535ea0d89fb3290bd32b)后对三种 Probe 比较均逐折要求两侧命中数等于本折真阶数，另行核验父结构内一致及总体平均 8。明细和汇总脚本未改动。
4. [封存后只读复核](https://github.com/soft-ice-cream/DENOISE/actions/runs/52071108204)再次通过。仿真表的 n 指折次，N 指非弱阶贡献，读取时要区分大小写。白谱无四格与竞争标记，field 表中的 clear_same、clear_switch、ambiguous 三个零值不用于白谱推断。
5. 主表定义、抽样、留一、尾部及判读以[预登记](PLAN.md)为准。F1 均按折计算，pp 表示百分点。白谱没有交叉格。F 的组和 T 的布置均不视作不同试件。

## 从汇总追到原始记录

|文件|用法|
|---|---|
|[逐折](results/folds.csv.gz) · [参考](results/references.csv.gz) · [未配频流向](results/flows.csv.gz)|`fid` 串联本次三表。回查上游用 panel、uid、case、holdout、方法及 ref 或 j。B 和 U 分别为该对照的基线与比较端。contrast 的减号左侧为比较端。|
|[实物分解](results/field.csv) · [事件](results/events.csv)|free 为未配频净项，entry 为单侧配频，switch、same 为共同参考换根与同候选。hits 与 size 是另一个可加分解。table 与 input 是四格分解。三种分解各自闭合。omit_ 表示留出，site_ 表示只看该组。events 中净贡献以对应布置、谱、种子的全部折为分母。|
|[固定表](results/fixed.csv.gz) · [主要尾部](results/tail_main.csv) · [完整尾部](results/tails.csv.gz)|表 W 表示 Ws 的提名表。B、U 在这里是两种输入的 MAC。state 按同一表的两种输入判定。tail5_share 为连续下降总量中最差 5% 的份额。tail5_pp 是该尾部对对称换输入项的贡献，按所有折归一。不是去除尾部后能取得的增益。|
|[分量](results/shape.csv) · [尾部分量](results/tail_shape.csv) · [邻距](results/spacing.csv)|均按固定表及种子。isolated=0 为其余样本，1 为安全且无竞争。tail_shape 按整面板该表、该种子预定尾部权重分组，分量为比较端减基线端的误差差。相位差为弧度。缺相位不补零。|
|[端点条件](results/geometry.csv.gz) · [逐目标干预](results/by_target.csv.gz) · [干预汇总](results/interventions.csv)|只覆盖局部唯一目标。geometry 对应 W 的 g111 与 U 的 g000，分别列两种输入。干预相对同一位置及输入的 g000。A 删除新增、B 对齐共同、D 补回缺根。先在目标内平均可用行，再跨有可用值的目标平均。干预距离指被编辑根到目标的距离，与最近候选距离分开。|
|[仿真分层](results/simulation.csv) · [配对区间](results/intervals.csv)|Added 的 G、N、free 分别为弱阶、其他阶及未配频对联合 F1 的贡献。weak 为弱阶召回率点差。Probe 的 born、persist、to_free 表示输出未配中的新增、原未配、原已配。gone、to_paired 为反向退出。common 只计两侧均相对 raw 新增且未配真值者。shareB 与 shareU 分别除以两侧该类提名数。|

估计量均为同批开发数据的描述或配对比较。复核通过只说明可从归档复得数字。频率对应不保证物理同源，不能直接转化为可部署的删根规则。
