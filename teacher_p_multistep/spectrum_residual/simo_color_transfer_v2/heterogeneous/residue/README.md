# 如何复算与查表

本次在公开的 DENOISE 仓库用 GitHub 托管 CPU 执行。脚本按任务分目录，数据表在 [artifacts](artifacts/) 中。原始实验和模型文件保持原状，实测信号由原始发布方提供，不在结果中二次分发。

## 先读这些

- [结果](RESULTS_REPORT.md) · [决策](DECISION.md) · [计算定义](METHOD.md) · [冻结设计](PROTOCOL.md)
- [按方法汇总](artifacts/resstats/summary.csv) 每行是一种参考、噪声、提名方式和响应方法。n 是记录组数，n_nonempty 是至少配上一阶的记录组数。形状、相位和幅值在可匹配的子集上汇总。n_hits、n_paired、n_reports、denom 是总命中、频率配对、提名和参照次数。F1 是各条件 F1 的均值，不用总次数相除代替。
- [父结构等权结果](artifacts/resstats/macro.csv)和[各列有效父数](artifacts/resstats/macro_denominators.csv)。无配对时，条件形状均值未定义。需要覆盖整个分母时用 soft 或 soft_recall。空提名与未配频都保留在 F1 中。
- [各方法的父级差](artifacts/resstats/parent_fixed.csv) · [固定表的配对区间](artifacts/resstats/fixed_intervals.csv) · [分解区间](artifacts/resstats/decomposition_intervals.csv) · [按信噪比](artifacts/resstats/by_snr.csv) · [按信噪比及噪声谱](artifacts/resstats/by_spectrum.csv) · [按配置](artifacts/resstats/by_case.csv) · [按仿真设计格](artifacts/resstats/by_physics.csv)。
- [每个参照模态的四格比较](artifacts/resstats/matched_references.csv) · [失去或增加的命中](artifacts/resstats/flips.csv) · [仅保留无配对竞争且直接配对闭合](artifacts/resstats/stable_matches.csv) · [M4 跨批丢失](artifacts/resstats/M4_repeated.csv)及[交叉单锤](artifacts/resstats/M4_swap.csv)。

## 列与单位

| 名称 | 解释 |
|---|---|
| dataset，uid，batch，case | sim 的 uid 为 0–143，field 的 uid 是六个质量布置的序号。批次 T/K/Q。不同批次现场仍是同一个试件 |
| cell | 仿真 0–7，奇数格 10 阶、偶数格 6 阶。2、3、6、7 为较高阻尼。4–7 含近频。实测填 −1 |
| holdout，nom，fit_hit | 每锤位内锤号从 0 起算。nom 和 fit_hit 指独立提名和估计锤。双锤合并填 −1 |
| db，spectrum，area | 0、5 表示设计信噪比。W 为白噪声，color 汇总 Mx、X、R。设计值针对原响应加上的那一份噪声 |
| method | raw、Wjoint、MU、M 分别表示加噪原记录、联合经验维纳、冻结白噪声模型、同一白模型加冻结谱头 |
| kind | free 自身提名及自身响应，fix 后接提名者。split 是单锤盲提名和对侧单锤拟合，force 改用带力权重，known 给定仿真的物理极点 |
| fit，catalog | 逐行表的实际拟合方案和极点表来源。pooled 且 catalog 等于 method 的记录同时是 free 主成绩，不重复计入样本数 |
| f，fd，z，zeta | 估计与参照的阻尼振荡频率（Hz）、阻尼比（小数）。df 是绝对频差，dz 是绝对阻尼比差的百分点。独立参数审计表中 df、dz 带符号，后缀 abs 表示绝对值，rel 表示相对于参照 |
| R，P，J，paired | 参照数、提名数、联合命中数、仅配频数。soft 的分子用两倍匹配 MAC 之和。shape 是配频后的平均 MAC |
| mac，rmac，short_mac | 主参照振型 MAC、同一极点拟合原留出响应的 MAC（仿真匹配项以物理振型为准）、同一极点拟合同窗未加噪响应的 MAC |
| s1，amp，ampabs，r21，fraction | 留数首奇异值、相对幅值偏差、偏差绝对值、第二与首奇异值之比、首项能量份额。主汇总中 highdim 表示 r21 的平均值 |
| phase0–2，pivot，phase | 各输出以参照最强通道为零点的相位差（度）、零点通道、剔除零点后的平均绝对相差 |
| forecast，unfit | 留数模型与原始复频响各自对留出响应的相对平方预测误差。越小越好。它们与以同锤未加噪频响作参照的误差口径不同 |
| bb，ab，ba，aa | 前一字母表示响应，后一字母表示极点表。a=M，b=MU。mode 是参照行号，pole 是该表中的阶号。空值表示无配频或不可计算 |
| unstable，exceptions | 对应专表分别保留奇异值近并列或近零项、空提名或无配对或病态的拟合记录。没有据此删除样本 |

## 复现流程

1. [verify_basis.py](verify_basis.py) 对照解析加速度传递函数，验证复留数、力加权、缺项、重复极点和空表。[polefit.py](polefit.py) 为实际线性求解。数值检查不访问实验记录。
2. 从上轮 [来源清单](../timing/artifacts/clockrepeat/OK.json) 指向的 T00–05、K00–05、Q00–05 读输入及输出身份。[run_fixed.py](run_fixed.py) 和 [fixed_score.py](fixed_score.py) 复用 [原始记录校验](../truss.py)、[机械模型](../timing/known_system.py)、[冻结推理](../timing/joint_drive.py)及[原全局辨识器](../spatial/stable_ties.py)。原始档案仅在临时运行器读取。
3. [cpu_probe.py](cpu_probe.py) 检查 CPU 上首锤输出指纹。[match_shard.py](match_shard.py) 在兼容的运行器重放，保留全部输入、网络与维纳输出、双锤复频响的严格校验。首锤不匹配的运行路径不用于该分批。运行器和指纹见[数值记录](artifacts/resdata/numerics.json)。执行范围与失败成本见[计算记录](artifacts/resdata/budget.json)。
4. [collect_replay.py](collect_replay.py) 检查来源、唯一性、双锤摘要和原始评分。每份 [F00](artifacts/F00/) 至 [F05](artifacts/F05/) 保存三批的压缩表，metrics 为逐拟合分数，poles 为逐提名复留数诊断，links 为按参照模态追踪，replayed 为原评分复算，cross 为四格分解。每个目录含哈希清单。
5. 所有统计可直接从**已经提交的六份 F 目录**重算，无需下载原始测量或执行网络。在新的干净检出中进入本目录，使用[汇总工作流](../../../../../.github/workflows/audit-spectrum-simoc2-resstats.yml)列出的 Python 版本、依赖与数值环境。使用未占用的输出目录，依次执行下列命令。无需重新执行取回临时任务包的步骤。

```bash
mkdir -p artifacts/recheck
python -u aggregate.py recheck
```

[统计脚本](aggregate.py) · [通道与参数诊断](channel_diagnostics.py) · [图表](visualize_fit.py) · [统计清单](artifacts/resstats/OK.json)。历史工作流中的临时分片有保留期。离线重算只依赖已提交的文件。

## 同一原始频响及邻阶对照

在查看主对照后增加了以下同数据检验。它们没有影响主评分或者模型。

- [相同原始响应的换表结果](REFERENCE_RESULTS.md)，[计算前的定义](REFERENCE_CHECK.md)，[参考表](artifacts/resref/)和[运行脚本](reference_control.py)。original 是与两锤拟合同锤的未追加噪声响应，held 为留出锤原响应。在相同参照下，bb 是 MU 的本阶和其余极点，ab 只把本阶替换为 M，ba 只替换其余极点，aa 全部来自 M。此处前一个字母表示本阶，与主四格表的前一个字母表示去噪响应不同。upper 使用参照信息给出一对一匹配上限，只用于检查配对。
- [邻阶检查范围](NEIGHBOR_CHECK.md)，[运行脚本](neighbor_control.py)和[全表](artifacts/resneighbor/)。nearest.csv.gz 是已配极点的长表。catalog 表示提名者。raw 与 original 前缀表示公共输入，raw 是加噪后，original 是追加前。held 只作参照。delta 是去掉最近邻后的 MAC 减去完整表的 MAC。drop_neighbor 和 drop_selected 是分别去掉邻阶和本阶后留锤预测误差的增加量，正值支持保留对应项。local_neighbor 和 local_selected 在全带共同分母下只计参考附近 ±8 Hz 的分子变化。表中的 gains 和 losses 记录保持所配极点身份时 MAC 通过状态的变化，未对删除后的表重新配频。它们不等于一个新方法的 F1。

[补充计算如何复算](REFERENCE_RESULTS.md) · [核验与运行记录](DETAILS.md)


[封存数据交叉检查](artifacts/resverify/OK.json) · [脚本](geometry_check.py) · [混合表最近间距敏感性](artifacts/resverify/geometry.csv) · [同一条目全带和局部预测代价](artifacts/resverify/predictive_cost.csv) · [738.565 Hz 三批明细](artifacts/resverify/m4_738.csv) · [两批案例图](artifacts/resverify/held_738.png)。geometry 中 gap_ge4 要求交叉表的本阶和其余阶间距至少 4 Hz，simple 要求两边都只有一个窗内提名且两表直接配对一致。predictive_cost 中 regained 为仅在该次去邻阶后通过振型门槛，both 为全带以及局部预测误差均增加。差值以去掉邻阶减原表计。以上只诊断同批结果，未用来调参。
