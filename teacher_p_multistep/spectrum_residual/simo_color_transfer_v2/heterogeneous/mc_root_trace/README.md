# 同阶根轨迹与交叉拟合命中界限

[结果](RESULTS_REPORT.md) · [决策](DECISION.md) · [原方案](PLAN.md) · [登记](PROTOCOL.md) · [输入](INPUTS.json) · [清单](MANIFEST.json)

## 重读顺序

- 先读[源身份](results/sources.csv)、[对象](results/objects.csv)、[归档键与指纹](results/inventory.csv)和[交叉向量缺项](results/coverage.csv)。inventory 中 root_keys、vector_keys 是对应 NPZ 文件的 SHA-256，roots、vectors 是文件内键数。每个 uid 的目录由块名和对象编号定位。
- QN 看[主结果及区间](results/intervals.csv)、[各簇](results/clusters.csv)、[逐父](results/per_parent.csv)、[原前身归类](results/source.csv)、[逐成员标签](results/member_causes.csv)和[命中链对照](results/controls.csv)。scope 的 all 表示全部新增未配频，none 指原来没有匹配前身。certain 是明确依赖，possible 是明确依赖加全部未决的保守上界。complete 是每个成员路径都获确认，any_filtered 是至少一个确定成员来自原始过滤范围外。loose_full、loose_dep 为去掉半间距要求后的对应诊断。区间按配对力源簇重采样，不能把上下界之间的未知来源变成确定来源。
- 实物看[四格均值](results/effects_panel.csv)、[逐布置](results/effects_site.csv)、[分 M4](results/effects_subset.csv)、[可行数量](results/bounds_panel.csv)、[逐布置界限](results/bounds_site.csv)、[分 M4 界限](results/bounds_subset.csv)、[原生参考分层](results/diagnostic_panel.csv)和[可行模式集合](results/patterns.csv)。f1 的单位为百分点，J 为命中个数，forecast 为留锤归一化误差。nomW/nomU 表示固定 W/U 输入而换提名，fitW/fitU 表示固定 W/U 提名而换拟合输入。

## 每个对象的表

若某个父结构没有新增未配频事件，则没有 members 文件，仍按 cases 和 events 核对。没有近频组的对象同样不写 groups 文件。在 [results](results) 下按块名及 uid 取用 CSV.GZ。两条线按 panel 或块、uid、case、holdout、方法或头种子连接。seed 0/1 对应头 294101/294102。T 和 F 的 W 基线复用，不能把两个头当作两件独立实物。

| 表 | 内容 |
|---|---|
| QN cases | 每个建模条件 1% 与 raw 的数量变化和同数换根。trace 对应旧 counts.id |
| QN events | 以 trace、j 唯一定位最终提名；status 是旧链间关联。role 分 hit、rejected、added、shared。confirmed 表示获得唯一直接和分段路径的成员数，Wjoint 只有直连。mask 是遮除后的保留状态，verdict 为事件级判定 |
| QN members | 全部新增未配频链各阶未过滤数组下标及证据。ids 和 indices 由 raw 顺次到 1%。margins 各步依次为虚部、单位圆余量、频带下限和上限余量、阻尼余量。direct 和 steps 的每条边依次为来源下标、放宽和严格确认标志、距离、正反次近距离、最近根间距、全局指派下标。无确认时的来源下标只是近邻候选 |
| 实物 missing、effects | 两种提名大小与固定配频数、交叉命中总数、缺项、每折四格和两因素分解 |
| 实物 reference | 每个 ref 的候选集合、原生指派、MAC、阈值余量、相位对齐误差及其他两折的参考复现数。Wcross/Ucross 表示 WU/UW 在命中总数约束下可确定的二元命中状态，空值表示无法定位。same 只指频率匹配的一对候选仍指向同一参考。competition 为存在多个可行边的提示 |
| 实物 groups | 对任一侧容差内有多个候选的参考记录子空间秩、维数差和主角，单位为度。空子空间不产生主角。两侧都占满观测维数时一致性不足以区分振型 |
| 实物 bounds | 每折 MAC 丢失和获得的子集大小及可行界限。nomination、fit、both、either 分别为跟随提名、跟随拟合、两项都改才翻转、任一项改变即翻转。wu、uw 为交叉格命中总数，wu_lo/hi、uw_lo/hi 为目标子集内可行命中数 |

## 复现

使用[专用工作流](../../../../../.github/workflows/audit-spectrum-simoc2-trace.yml)所列的 Ubuntu、Python 3.11、NumPy 2.2.6、SciPy 1.15.3 和 pandas 2.2.3。只在 GitHub Actions 的干净检出中计算。已发布目录禁止覆盖。独立重读时先核对 MANIFEST.json 各 SHA-256；重新计算应在独立空输出副本使用登记版本代码和相同输入，关闭回写步骤，按工作流顺序执行 run.py 与 verify.py。运行号和提交号以原清单为准。

[records.py](records.py) 校验来源，[trajectory.py](trajectory.py) 解码上轮未过滤复根并遮除，[cross.py](cross.py) 从原生复振型和交叉总数构造界限。[run.py](run.py) 做边界测试、锚点复核和对象级调度。[verify.py](verify.py) 独立从明细检查差值及判定，枚举每折目标子集的可行四格计数，核对闭式界限。缺失向量和未决路径保留原状。
