# 复现入口和输出索引

[结果报告](RESULTS_REPORT.md) · [决策与限制](DECISION.md) · [实验设计](PROTOCOL.md) · [数学与实现](METHOD.md) · [上轮](../crosshammer/README.md)

## 从什么开始

上一轮源提交为 [e72b8738](https://github.com/soft-ice-cream/DENOISE/tree/e72b87384be7e217d372b6a336294ac4f38073fe)。[封存条件](PROTOCOL.md)先于对比计算。64 个历史文件和 13 组归档、仿真父标识、模型和实物清单的核对见[预检](artifacts/whprep/sources.json)及[独立重放核对](artifacts/whreview/checks.json)。仅使用原教师与已有的三个谱头。内部噪声恒为 0.03。

| 用途 | 冻结的 SHA-256 |
| :--- | :--- |
| 白模型状态，沿用项目权重哈希 | 63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f |
| 额外有色谱头的原检查点文件 | 28a6193c4018206eb5432ed5bd81e8ed9801b61b6689f645cf4099c02a88a1d2 |
| 两组原框架加速度与锤力缓存 | a84cd3d0378e4f254a11ae02d03dd9e60a251783aff23683f0d11346fa306512 |

- [IPPT 多测点测量](https://info.ippt.gov.pl/~ljank/index.php?id=benchmark.html)复用[原清单与文件指纹](../artifacts/modified/archive.csv)，按 4 位置、3 个响应、3 次重复读取。模拟系统使用相同实测力。原始文件在临时运行器解压，各锤须通过三通道力一致性及文件 SHA。
- [IIT Mandi 剪切框架 v4](https://data.mendeley.com/datasets/bxmd7c78zf/4)由 Md Armanul Hoda、Eshwar Kuncham、Subhamoy Sen 发布，CC BY 4.0。沿用[读取与转换说明](../crosshammer/FRAME_PROTOCOL.md)，派生处理包含去基线、力截取、重采样、人工加噪、带外能量干预和模态评价。零新增现场试验，原始数据不随本轮再发布。

## 快速查数

| 问题 | 直接读取 |
| :--- | :--- |
| 5 dB 是否损害联合 F1 | [逐谱与门禁](artifacts/whstat/gates.csv)、[逐布置](artifacts/whstat/settings.csv)、[M4 与非 M4](artifacts/whstat/truss_areas.csv)、[框架各状态](artifacts/whcross/frame_states.csv) |
| 尾段落在哪一档 | [每个物理求解](artifacts/whstat/solutions.csv)、[目标覆盖率](artifacts/whstat/terminal_checks.csv)、[每档辨识及留锤误差](artifacts/whstat/boundary.csv) |
| 是尾段、初态还是带外敏感 | [配对差](artifacts/whstat/paired.csv)、[初态与带外交互](artifacts/whstat/interactions.csv)、[相对最短尾档变化](artifacts/whcross/boundaries.csv)、[输入特征](artifacts/whcross/profile.csv) |
| 真的保护了弱阶吗 | [全部弱阶](artifacts/whstat/weak_modes.csv)、[按模态统计](artifacts/whstat/by_mode.csv)、[实际选阶的分母](artifacts/whcross/weak_links.csv)、[有限窗无噪对照](artifacts/whmask/floor.csv) |
| 两阶段读出的收益和代价 | [已知真值](artifacts/whstat/physical.csv)、[实物一致性](artifacts/whstat/specimens.csv)、[同记录切换方法](artifacts/whcross/spectrum_effect.csv)、[近频与阶数](artifacts/whstat/structural.csv) |
| 门是否找对了频点 | [观测门与真谱对照](artifacts/whmask/gate_reach.csv)、[弱阶能量加权](artifacts/whmask/parent_balanced.csv)、[各父](artifacts/whmask/per_parent.csv)、[门与信号投影分层压缩表](artifacts/whmask/mask_strata.csv.gz) |
| 逐条复核 | [各父结果](artifacts/whstat/per_parent.csv.gz)、[完整数据目录](artifacts/)、[各分组清单](artifacts/whcollect/shards.csv)、[汇总与图源核对](artifacts/whrelease/registry.json) |

分组 S00–S05 为五档边界试验，A00–A05 为 144 个原父、48 个新父和原桁架三批噪声，B00–B03 为框架原生及带外控制。分组内 inputs.csv.gz 记每锤输入与输出哈希、种子、尺度与能量统计，scores.csv.gz 为每个留出比较，modes.csv.gz 在有参考弱阶或实物参考极点时存在。physics.csv.gz 保存原生特征和求解核验。R00–R03 与 B00–B03 对应，用于共用参考重放。whunit 是程序控制，不进入比较。

## 表中定义

- db 为 0 或 5，−1 为两者平均。spectrum 为 W 白谱、Mx 两类传感器谱形、X 未见谱形、R 有公共源及相对时延的有色谱，color 为后三种等权。不同 uid 在各 dataset 内计数。重复锤击、颜色、传感器和 FFT 点不增加父样本量。
- domain 为 native 原始条件、band80 框架带外控制，或 [F、P、FB、PB、PE](METHOD.md) 五种模拟条件。tail 为末段目标比例乘 10000。表中 1、10、50、100、300 依次是 0.01%、0.1%、0.5%、1%、3%。非扫描场景取 −1。末 10% 指最后 205 点。
- R、P、J 为参考数、提名数、联合命中数。f1 为逐记录比值的配置均值，micro 按计数合并。freq_f1 仅要求频率命中。df 为配频后的绝对频差 Hz，dz 为阻尼比绝对差乘 100。shape 为配频后复 MAC 均值，near_both 为真近频对同时联合命中。rejected 为配频后 MAC 未过，unmatched 为未配频提名。
- direct_frf、modal_frf 为同两锤的 H1 或 LSFD 频响相对无新增噪声 H1 的复 L2，direct、forecast 是对应的第三锤响应误差。nom_direct 和 nom_frf 固定极点提名所用的信号。M_W 或 M_raw 的 direct 读数属于 Wjoint 或 raw。固定提名改拟合不会反过来改变原 M 波形。
- fixed_bias、fixed_abs 为真极点拟合下弱阶的首奇异值有符号与绝对相对误差，signed 为复矩阵投影。weak_free、weak_matched 只计成功配频，weak_miss 对未配频项计 1。主表先在每个父内平均，逐模态表直接按真阶计，故两套表的均值可不同。fixed_repeat 系列用实物留锤参考极点，不能作真实物理留数误差。无分母的格留空。PE 幅度改变，物理留数偏差不纳入主评分。
- G50、G100 只抑制有色加性谱项。dictOnly、specOnly、both 分别只替换物理头中的模板、原始复谱流或同时替换二者。筛查 D/DK 没有进入任何读出。

## 执行顺序

运行器采用 Ubuntu 24.04、Python 3.11、torch 2.6 CPU、NumPy 2.2.6、SciPy 1.15.3、pandas 2.2.3、固定单线程。每次先做干净检出与 git pull --ff-only，再执行指定脚本。工作流拒绝覆盖已有输出。复跑须在独立的 GitHub 检出或新分支使用空的新实验输出目录，保留旧跨锤与时间对齐归档。按新矩阵任务的运行号和提交更新汇集工作流的下载来源与验证参数。已发布的历史结果不需要重跑。每个目录的 source.txt 记录运行代码提交、Actions 运行号和检出提交，OK.json 保存文件哈希。


### 运行与依赖

[分段诊断](BOUNDARY.md) · [提名和留数](READOUT.md) · [共用参考复核](NUMERICS.md) · [本轮原始比对](artifacts/whreview/checks.json)

| 顺序 | 入口和源码 | 运行 | 作用 |
| :--- | :--- | :--- | :--- |
| 1 | [whprep](preflight.py) | [51762644396](https://github.com/soft-ice-cream/DENOISE/actions/runs/51762644396) | 核对来源与原有弱阶清单 |
| 2 | [whunit](self_check.py) | [51763316376](https://github.com/soft-ice-cream/DENOISE/actions/runs/51763316376) | 纯模拟控制，未进入主表 |
| 3 | [whbatch](compare_wh.py) | [51763629968](https://github.com/soft-ice-cream/DENOISE/actions/runs/51763629968) | 16 份 A、B、S 计算，分别执行[同极点初态对照和长尾](terminal_wh.py)、[多路径预测](probe_wh.py)和[留数](readout_wh.py) |
| 4 | [whcollect](import_wh.py) | [51769169364](https://github.com/soft-ice-cream/DENOISE/actions/runs/51769169364) | 按源提交、运行号和摘要逐份核验与入库 |
| 5 | [whstat](statistics_wh.py) | [51769397498](https://github.com/soft-ice-cream/DENOISE/actions/runs/51769397498) | 生成原始表、[交叉表](contrasts_wh.py)、[复核](verify_wh.py)、[图](plots_wh.py) |
| 6 | [whmask](gate_wh.py) | [51769677553](https://github.com/soft-ice-cream/DENOISE/actions/runs/51769677553) | 从同一批输入复算门值与无噪幅差，未调用网络 |
| 7 | [whanchor](common_anchor.py) | [51770274976](https://github.com/soft-ice-cream/DENOISE/actions/runs/51770274976) | [补核计划](ANCHOR_PROTOCOL.md)冻结后重放带内 80% 的同一批框架键 |
| 8 | [whfixed](collect_anchor.py) | [51772901809](https://github.com/soft-ice-cream/DENOISE/actions/runs/51772901809) | R00–R03 合并，核对原始结果与共用参考 |
| 9 | [whrelease](release_wh.py) | [51773082437](https://github.com/soft-ice-cream/DENOISE/actions/runs/51773082437) | [逐记录分解](partition_wh.py)和独立封装验证 |

附加的[辨识器零效应测试](controls/PLAN.md)在主结果发布核验之后单独运行，未调用网络，未改变原统计。[控制脚本](controls/roundoff_wh.py)、[清单](controls/out/OK.json)、[输入次序和舍入敏感性](controls/out/effect.csv)、[原始最小二乘系统](controls/out/system.csv)、[逐阶记录](controls/out/singular.csv.gz)、[逐条比较](controls/out/pairs.csv.gz)与 [GitHub 运行 51773700304](https://github.com/soft-ice-cream/DENOISE/actions/runs/51773700304) 可单独复核。

为核验框架读出，保留以下三组双评分。前两组不调用模型。第三组对相同输入只预测一次，每份频响只算一套根，先后采用两种代表点规则评分。它们都不参与主方法选择。

| 编号 | 范围 | 文件和复算记录 |
| :--- | :--- | :--- |
| [51774685867](https://github.com/soft-ice-cream/DENOISE/actions/runs/51774685867) | 框架白谱、输入倒序和相邻双精度数 | [设计](controls/TIE.md) · [程序](controls/tie_wh.py) · [摘要](controls/ties/summary.csv) · [清单](controls/ties/OK.json) |
| [51775427377](https://github.com/soft-ice-cream/DENOISE/actions/runs/51775427377) | 框架两种带外状态下的同一带内原始频响 | [设计](controls/MATCHED.md) · [程序](controls/matched_wh.py) · [汇总](controls/matched/summary.csv) · [清单](controls/matched/OK.json) |
| [51776310986](https://github.com/soft-ice-cream/DENOISE/actions/runs/51776310986) | 16 个框架设置，原生和带外干预，四谱两档的同批输出 | [设计](controls/PAIRED.md) · [程序](controls/paired_wh.py) · [结论对照](controls/paired/contrasts.csv) · [清单](controls/paired/OK.json) |

最后一组的[逐设置结果](controls/paired/by_setting.csv.gz)按相同 16 个设置聚合。[按评分规则的绝对指标](controls/paired/aggregate.csv)中的 archive、original、center 分别为封存、同次预测原规则和同次预测明确并列。数值影响见 [deltas](controls/paired/deltas.csv)。[原始分组文件夹](controls/paired/)中 inputs0–3 记录输入与预测哈希，systems0–3 记录并列改变的代表阶及频率，scores0–3 保存 48,384 行读数。压缩 CSV 用支持 gzip 的读表工具读取即可。按每个原生 uid 除以四的余数确定分组编号。此处不提供原始实物信号镜像。

完整工作流位于[仓库 workflows](../../../../../.github/workflows/)，本轮文件名前缀为 audit-spectrum-simoc2-wh。每个单元的环境、数值线程、输入脚本及执行命令以对应 yml 为准。每个运行的代码版本可在 [registry](artifacts/whrelease/registry.json) 和 [最终核验来源](artifacts/whrelease/source.txt) 中找到。无须依赖 Actions 的临时下载件，矩阵压缩结果也已入库。结果清单记录代码、参数状态及数据文件的哈希，console.log 为运行日志，未计入派生表的 SHA 验证。

### 两项追加说明

1. 4 秒框架的带外干预请读 [whfixed/frame.csv](artifacts/whfixed/frame.csv)、[逐设置](artifacts/whfixed/by_setting.csv)、[共用参考图](artifacts/whfixed/common_frame.png)。whstat、whcross 与 whplots 目录中原始窗口的结果保留。它们的 band80 行和旧 frame.png 只用于复查数值敏感性，不能替代共用参考结果。原始参考、干预参考、原始提名、干预提名的四格零效应试验见 [null.csv](artifacts/whfixed/null.csv)。旧跨锤弱阶同口径对照用 [weak_identity](artifacts/whfixed/weak_identity.csv)，不使用检查表里跨范数的最大差。
2. [逐记录联合 F1 分解](artifacts/whrelease/f1_by_record.csv.gz)、[汇总](artifacts/whrelease/f1_parts.csv)、[按布置](artifacts/whrelease/f1_by_setting.csv)由保留原始输入的对照计算，不含已被修订的框架干预。按同一弱阶和频率匹配状态比较 [弱阶逐项](artifacts/whrelease/weak_pairs.csv.gz)与[摘要](artifacts/whrelease/weak_partition.csv)。这些是解释已有差异的事后分解，无新标签、阈值或推理。
