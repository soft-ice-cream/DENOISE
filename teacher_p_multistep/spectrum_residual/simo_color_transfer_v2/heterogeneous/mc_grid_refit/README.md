# QN 轨迹加密与 T/F 固定提名交叉拟合

[执行方案](PLAN.md) · [冻结补充](PROTOCOL.md) · [输入](INPUTS.json) · [清单](MANIFEST.json) · [结果](RESULTS_REPORT.md) · [决策](DECISION.md)

本轮沿用 [研究交接](../../CHAT_HANDOFF.md) 和 [上轮原事件](../mc_root_trace/RESULTS_REPORT.md)。只用已登记开发资料。教师冻结，Tune 头种子 294101、294102，步 512。沿用 [权重记录](../mc_guard/MANIFEST.json) 与 [源指纹](../mc_pole_support/sources.json)。没有优化步骤、新模型或新断点。第三件实物保持封存。

## 运行与复核

使用 [手动工作流](../../../../../.github/workflows/audit-spectrum-simoc2-grid.yml)，每阶段在干净的 GitHub Actions CPU 检出运行。原始批次、随机流、环境、单锤输入边界和预算见方案。运行目录为本目录，依赖路径由工作流设置。每块的 `OK.json` 登记运行、提交、代码及数据的 SHA-256、教师行和时间。QN 的 `inputs.json` 另记端点生成记录。构建时 CPU 秒为工作进程截至各对象结束的累计值，网格计时为每对象增量。分块清单和汇总表由顶层清单核验。各运行的执行顺序见报告。

1. `infer` 先执行 [preflight.py](preflight.py) 与旧版验收，再用 [build.py](build.py) 恢复 QN 输入。旧记录没有可核验的完整 H1 和交叉向量缓存。
2. `compute` 从指定的输入运行下载分块，执行 [compute.py](compute.py)、[spectral.py](spectral.py) 和 [nested.py](nested.py)。旁路不替换原求解器返回值。
3. `field` 复用构建程序并依次运行 T、F。`frame` 允许复用 T 的合格记录，单独重跑 F。[fieldgrid.py](fieldgrid.py) 只读原极点表，[fieldcheck.py](fieldcheck.py) 从保存的复向量重算一一对应和命中。
4. `reduce` 从已指定的三次运行聚合 18 块。[reduce.py](reduce.py) 校验哈希、逐根计数、原分母、遮除、区间和实物分解。交付目录只创建一次。完全重放需在无输出的代码版本上建立独立工作目录，显式绑定当次已验收的上游运行标识，避免覆盖现有交付。已封存结果可直接从 Git 检出，无须依赖临时运行附件。

5. `layers` 在正式数据封存后用 [layers.py](layers.py) 只读核对每层遮除。独立[补表清单](layers/OK.json)绑定原 MANIFEST。legacy 要求直连，segment 只看单层严格边，paired 比较相邻两层严格路径，vectors 再加向量复核。direct、step、alias、reentry、veto 分别标记至少一个成员的直连不符、分段不合格、公共索引不一致、过滤状态序列有差异、向量复核未通过。这些标签允许重叠。lo 和 hi 是遮除依赖事件数上下界。

## 仿真分块

每个 `artifacts/Qxx/uid/` 下，`input.npz` 保存频格、仿真留锤及每个条件的 raw 和四个完整方法 H1。表中的 node 为分子，除以 8000 得到插值系数，另以 floor 的 node 表示十进指数。重复编号从 0 起，原方案种子键见计算脚本。每次迭代只改变建模输入。没有实物 H1。

- `tables.csv.gz` 的 id 是 `disks.npz` 第一维。proposals 每行元素依次为链号、代表阶次、频率、阻尼、新增、未配频、联合命中。rank 最后一维依次为有效秩、截断线、最小保留值、最大舍弃值、两侧相对余量、固定设计重算差、固定伴随矩阵重算差。没有舍弃值或未进行旁路重复时留空。各求解阶依次为 16 到 64，间隔 4。
- 各条件与方法的独立 NPZ 中，info 依次记录间距、后向误差、条件估计、误差半径、配回偏差、可分离标志。存储使用单精度，判定使用双精度。edges 的行对应脚本中 EDGES，列按求解阶串接。低 6 位为目的根反向最近邻的阶内下标，位 6 为严格距离通过，位 7 为同时通过向量复核。完整余量可从未过滤复根按原 [margins](../mc_root_trace/trajectory.py) 重建。
- 重点路径和每簇第一个父结构的对照还保存伴随矩阵末四行 C、索引 i 和向量生成块 v。右向量后续块由前块乘特征值获得。左向量从末块开始按共轭转置特征方程反向递推，每步减去对应末行块的转置乘末向量块。生成块用于复核，重建有浮点舍入，不等同于全向量的逐位快照。
- `events.csv.gz` 保留旧事件与细网格判定。old8、old4、old2、old1 对应 G0 至 G3 的全链直连口径，conflict4、2、1 为依次相邻层的冲突。成员 walk 按层存阶内索引、去连续重复的过滤状态和各边双向 MAC 差及通过位。原窗外 75 个成员另见 [window.csv](summary/window.csv)。没有目标事件的对象可无成员或敏感性文件。

## 实物分块

每个 `artifacts/T*/uid/` 或 `artifacts/F*/uid/` 下，fits.npz 保留各格派生的复留数 r、振型 v、主奇异值相对间隔 g 和混合表目标留数。t 取 0、1、−1 分别表示基准、向正无穷和向负无穷的末位干预。W 为 Wjoint，U 为当前种子的 Tune，首字母固定极点表，次字母指定输入。两头共用 WW。references 表保留未配频缺失值、连续余量和翻转。candidates 与 switches 分别给出双向替换清单和结果。局部唯一要求两张表在原容差内互为唯一候选，竞争参考另标，混合表近重根、秩亏及主奇异值未分离不进入稳健翻转。近邻组的子空间结果见有竞争的对象的 groups 表。
