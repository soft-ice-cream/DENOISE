# 冻结模型的稳定链审计

[研究结果](RESULTS_REPORT.md) · [决策](DECISION.md) · [执行方案](PLAN.md) · [预登记](PROTOCOL.md) · [输入身份](INPUTS.json) · [输出清单](MANIFEST.json) · [旧档案](../mc_pole_support/README.md)

## 从哪张表开始

- [逐折计分分解汇总](summary/account.csv)及[分布置](summary/by_site.csv)给出右方法减左方法的 F1 点差。numerator 是联合命中项，denominator 是提名数项。加权恒等式在折内成立。按[参考阶](summary/reference.csv)或[候选](summary/candidate.csv)展开时，pp 已除以全部比较数。每条机制只能在相应账本中加一次。
- [均值](summary/means.csv)、[逐父](summary/by_parent.csv)、[配对区间](summary/interval.csv)、[逐力源簇](summary/clusters.csv)。先在父结构内平均各折、谱、复本、适用种子和随机相位重复。各父结构样本数平衡。簇比率使用相同权重重算分子和分母。区间均为逐项区间，不作多重比较放行。J 和 weak 是命中数，held 是留锤归一化误差，f1pp 用百分数。net 表示相对 raw 的差。dose-iid 和 common-iid 为前者减后者，interaction 为 MC 的该差减 Wjoint 的该差。
- [原始读出和交叉拟合](summary/readout.csv)及[逐父](summary/readout_site.csv)取自旧档案同格。左侧提名、右侧拟合记为 左@右。gate 为最低链长。新干预只使用三级。其他信噪比、白谱和功率失配见[旧端点重算](summary/historical.csv)。
- [新增未配频根](summary/geometry.csv)、[候选特征](summary/geometry_summary.csv)、[跨步事件](summary/breakpoints.csv.gz)、[分布置前身](summary/bridges_site.csv)、[配对移动](summary/transitions.csv.gz)。status 和 source 都指向指定基线。频率匹配和同阶链匹配回答不同问题，不能混为物理身份。swap 只计相同数量但存在未匹配提名。
- [实物参考路径](summary/reference_paths.csv.gz)中 path 的五个位置对应 0、0.25、0.5、0.75、1。J 为联合命中，M 为已配频但 MAC 不足，横线为未配频。[提名事件](summary/proposal_paths.csv.gz)使用同折的原始根号。根号 j 和链号 chain 只在当前 trace_id 内有效。
- [门控开关](summary/switch.csv)及[分布置](summary/switch_site.csv)均为右减左。[过渡带暴露](summary/exposure.csv)及[逐父](summary/exposure_site.csv)按同一父内的候选或参考分母计算。changed 指候选增删或联合命中翻转。只在该组有样本时计算，缺失组不补零。frequency 为格数加权，exposure 为各窗口等权，coverage 是同折全带过渡占比，excess 扣除此基线，adjacent 是窗口相邻格 β 绝对差。
- [桁架全部未配频及拒绝事件](summary/support_events.csv.gz)与[各布置摘要](summary/support.csv)。[案例表](summary/cards.csv)和[离线案例卡](summary/cards.html)按登记规则抽取。下载 HTML 后用浏览器打开。曲线为局部最大奇异值，非原始时序。跨折复现按另两折容差内最近根、MAC ≥ 0.8 计数，允许同一根支持不同案例。局部支持不是独立的物理标签。

## 复核与再运行

1. 只在 GitHub Actions 的干净检出工作。使用[专用工作流](../../../../../.github/workflows/audit-spectrum-simoc2-chain.yml)锁定依赖和线程。原始数据源和既有权重按上轮仓库及授权源读取。无训练和推理权重修改。头的两个种子为 294101、294102，既有第 512 步的文件由上游校验。源和权重索引见[上轮来源](../mc_pole_support/sources.json)和[保护实验清单](../mc_guard/MANIFEST.json)。
2. archive 在零教师前向下运行旧 verify.py 与 archive.py。compute 依赖预检、12 个仿真块、6 个实物块依次通过。reduce 固定读取对应两次的 Actions 产物并执行独立验证和测试。提交前用 check_release.py 逐文件复查。已发布版本不覆盖已有 artifacts 或 summary。重算须在独立检出中保留脚本及输入，写入空的输出目录并把工作流下载编号指向新运行。Actions 临时副本有保留期，Git 中的版本是持久副本。
3. 已发布资料只读校验可在该目录的 Actions 步骤中执行 `env -u GITHUB_SHA python check_release.py`。GITHUB_SHA 的严格比对用于原发布作业。重新生成统计表时在独立副本中只带原 artifacts 和代码，采用工作流的轻量依赖及 reduce.py，输出到新 summary 和清单。计时与运行编号以原清单为准。
4. [数值复现](summary/drift.csv)按对象记录旧输出 SHA-256 不一致次数、最大频移、留锤评分偏差及核对根数。输入信号、力、噪声协方差、模型和仿真父结构均做身份校验。原端点计数、链号、链长、配频或命中变化会停止发布。代表阶次变化另查整条链的成员、最大数值偏移和去除相关力源簇的敏感性，详见报告。

## 每块的字段

[artifacts](artifacts) 中 archive 为旧归档配对重算。smoke 单列，不计入总体。各 Q、T、F 块的 OK.json 记录文件 SHA-256、源版本、逐对象耗时与教师计费。对象子目录内为以下派生量。

| 文件 | 内容 |
|---|---|
| counts.csv.gz | 唯一键为对象加 id。end 为原端点及门控对照，dose 为 raw 出发，bridge 和 finish 为实物连线，equal 为等 Frobenius 范数，common 与 iid 为全带与逐格随机相位，ulp 为 Tune 浮点扰动 |
| lineage.csv.gz | 用 trace_id 连接 counts 的 id。added 依据最终频差指派，assigned 为已配参考，joint 为通过 MAC。edges 是同阶重合票，prev_edges 对应前一网格点。jitter 与 dz 是链内频率及阻尼中位绝对偏差。delta 与 local 为删根重拟合后相对完整拟合的误差平方增量 |
| roots.npz | 使用 allow_pickle=False。键 id 是按求解阶拼接的未过滤复特征值，id 加 leaders 为链号、频率、阻尼、代表阶次、链长、状态 0 短链、1 合并、2 保留。随机相位臂仅存逐次得分和计数。case_gate 存逐锤局部 SNR、β、中心差分绝对值。桁架另存 case_holdout_sv_方法 曲线 |
| gate.csv.gz | 每个候选并集及参考邻域内过渡格数、局部梯度、门前及移除能量。Flat 为按各锤实际修正范数设置的常数门，依 Parseval 与全长双边正交谱等价 |
| hashes.csv.gz、locations.csv.gz | 前者核对每格输入和模型输出，后者只在桁架记录未配频事件局部位置 |

在 Actions 中执行 `python edges.py 文件路径 trace_id Q` 可解码逐阶过滤、频差及阻尼余量和实际一一边，框架将 Q 换成 F。frontier.across 可由任意两条轨迹的同阶节点复算跨步全部可行边。breakpoints 中 first 在新链的求解阶遍历顺序下记录第一个可见差异。no_neighbor 表示匹配窗中缺少前身，不能区分过滤前消失或已移出窗口。flags 保留多项变化。歧义归类优先于唯一前身。状态短链与合并之和为保守计数，另把全部歧义加入给出该口径的敏感性上界。
