# 多测点冲击试验中的白模型迁移与独立锤击核验

[主报告](RESULTS_REPORT.md) · [行动决定](DECISION.md) · [P0 白模型](WHITE_DIAGNOSIS.md) · [P1 弱阶](SPECTRUM_DIAGNOSIS.md) · [P2 跨锤](CROSS_HAMMER_RESULTS.md) · [框架](FRAME_RESULTS.md) · [公式与实现](METHOD.md)

本轮全部实算使用 GitHub Actions 标准 Ubuntu CPU 运行器。每次先在干净检出中执行 `git pull --ff-only origin main`，核对触发提交，只提交相应目录。分片先只读运行，再校验合并。没有训练、参数调整、正式替换和验收标记变化。原始试验下载与中间波形只在运行器内使用，公开仓库存放派生表、脚本、图片、身份信息和计算清单。

## 1　读表入口

| 目的 | 汇总 | 逐记录数据 |
| :--- | :--- | :--- |
| 域差异、训练输入 | [多组分位数](artifacts/xhwstat/domain_summary.csv) · [去掉重复噪声](artifacts/xhverify/unique_windows.csv) | [训练参照](artifacts/xhdomain/training_profile.csv.gz) · [桁架及仿真样例](artifacts/H00/domain.csv.gz) |
| 白谱重放 | [所有输出](artifacts/xhwstat/white_scores.csv) · [换表与计数分解](artifacts/xhwstat/white_steps.csv) · [相互作用](artifacts/xhverify/spatial_interaction.csv) | [逐项配对](artifacts/xhwstat/white_paired.csv) · [历史偏差](artifacts/xhverify/score_recheck.csv) |
| 弱阶幅相和频率响应 | [每谱每档](artifacts/xhwstat/weak_summary.csv) · [配对区间](artifacts/xhwstat/weak_paired.csv) · [频率及视图](artifacts/xhwstat/frequency_curves.csv) | [全部 304 行](artifacts/xhwstat/weak_detail.csv) · [局部信噪比及功率](artifacts/xhwstat/local_snr_power.csv) |
| 跨锤剔除 | [评分](artifacts/xhpstat/scores.csv) · [5 dB](artifacts/xhpstat/gates5.csv) · [仿真区间](artifacts/xhpstat/paired_sim.csv) | [方向示例](artifacts/J00/single.csv.gz) · [关联示例](artifacts/J00/pooled.csv.gz) · [评分示例](artifacts/J00/modes.csv.gz) |
| 第二件实物 | [状态和锤位](artifacts/xhfstat/scores.csv) · [论文频率](artifacts/xhfstat/published.csv) | [原始文件身份和掩码](artifacts/xhframe/source.csv.gz) · [逐锤逐阶](artifacts/xhframe/modes.csv.gz) · [论文对照明细](artifacts/xhfstat/published_pairs.csv.gz) |
| 尾部可重复性 | [按布置](artifacts/xhtail/summary.csv) | [逐测点及锤对](artifacts/xhtail/pairs.csv.gz) |

在表内，H00–H05 对应历史条件，J00–J05 对应新条件。两者依次为 M1、M3、M4、M2-M5、M3-M4、M3-M5。逐组入口如下。

| 布置 | 原三批 | 新三批 |
| :--- | :--- | :--- |
| M1 | [H00](artifacts/H00) | [J00](artifacts/J00) |
| M3 | [H01](artifacts/H01) | [J01](artifacts/J01) |
| M4 | [H02](artifacts/H02) | [J02](artifacts/J02) |
| M2-M5 | [H03](artifacts/H03) | [J03](artifacts/J03) |
| M3-M4 | [H04](artifacts/H04) | [J04](artifacts/J04) |
| M3-M5 | [H05](artifacts/H05) | [J05](artifacts/J05) |

- 识别一条评分用 dataset、case、batch、uid、db、spectrum、holdout、method、stage。仿真与实测分开。frame 另有 state 与 position。重复锤编号从 0 起，提名及验证用锤对、参考锤和噪声批次均不可拆为独立试件。锤位不是重复锤编号。尾部独立核对表的锤位、测点和重复编号从 1 起。
- H 的 identity 保存输入、随机数和预测指纹，branches 保存各白谱阶段，weak 保存有无该阶的配对量，curves 保存复数二次量之和。mismatches 在有输出散列差异时才出现。局部谱功率分类 0/1/2 依次为低于 0.5、0.5 到 2、至少 2。局部信噪比分类 0/1/2/3 的边界为 −10、0、10 dB，等于边界归入较高档。weak=1 时取所有弱阶 ±8 Hz 的并集。
- J 和框架的 single 表用 train、valid、proposal 区分单锤方向和提名，pooled 中 A 和 B 为对应单锤表的索引，空白表示无关联，不按零分处理。modes 的 ref 是参考表序号，j 为合并表原始索引。scores 中 R、P、J 分别为参考数、提名数、联合命中数。D 和 DK 筛前使用 base。F1 先逐条计算再按结构平均，micro 只供检查。空白量不补零。仅对仿真存在的幅差、近邻指标不向实物移植。
- direct 的定义要按文件区分。白模型消融的 branches 记录同锤带内响应相对误差，pred 是直接预测留出锤的误差。跨锤 scores 的 direct 指直接预测留出锤，forecast 指由拟合模态模型外推留出锤。两者均不使用该锤校准。
- 图和大表均已入库。GitHub 预览可能省略较大的 CSV，完整内容在相应文件的 Raw 视图或压缩文件中。无需获得原始波形即可复核计数和配对统计。

补充阅读包括[物理参数与外推误差](PARAMETER_CHECK.md)、[现有仿真覆盖](INPUT_SUPPORT.md)和[跨试件的信噪比换算](SPECIMEN_COMPARISON.md)。逐谱的结果可直接下载[统一对照表](artifacts/xhpanel/spectrum.csv)与[全配置配对差](artifacts/xhpanel/layout.csv)。

## 2　哪些数据可以逐值复现

- [冻结教师说明](../../../../../teacher_p/TRAINING.md) · [文件哈希](../../../../../teacher_p/manifest.json) · [谱头输入](artifacts/xhdomain/OK.json)。白教师标识为 `63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f`，谱头标识为 `28a6193c4018206eb5432ed5bd81e8ed9801b61b6689f645cf4099c02a88a1d2`。每个运行分片结束时复核模型状态。谱头使用的 6,144 份输入由 512 个父结构复现，全部通过批次 SHA。另有生成器的 4 条开发输入，16 个抽查点数值均相符，其中 dev-3-08 的整条散列不同。未用该哨兵替代实际训练样本。白模型训练代理 C_law/P_law 使用 120263101/120264601，只有相同分布设计，不能宣称逐记录复原。
- [桁架](https://info.ippt.gov.pl/~ljank/index.php?id=benchmark.html)采用 6 个 modified 布置。通过[原下载和同步性代码](../structure_files.py)检查压缩包、源文件、力、三路同步响应、采样率和降采样前后有效频带。保留原文件归属，不把 6 个布置当六件试件。已知模拟使用[原物理生成器](../timing/known_system.py)和同样的实测力。
- 历史 T/K/Q 各 48 个仿真系统，分别由组号 0–5、100–105、200–205 生成。新 J/L 为 300–305、400–405，三批桁架 J/L/N 仅换噪声。每组八格，带内 6 或 10 阶、两类阻尼、含或不含预置近频对。随机数发生器按源代码同时使用系统号、单元号及锤位。不同噪声谱间共享基础创新，不能把有色与白色样本当成独立抽样。
- 第二试件为 [IIT Mandi 三维剪切框架 v4](https://data.mendeley.com/datasets/bxmd7c78zf/4)，Md Armanul Hoda、Eshwar Kuncham、Subhamoy Sen，CC BY 4.0。使用力和 12 路加速度，进行去基线、力脉冲截窗、分段、单位转换、重采样、叠加已知噪声、辨识及统计。与[论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC9679664/)频率对照的含义见[补充记录](EXTERNAL_PROTOCOL.md)。

## 3　复现方法和版本

[预登记](PROTOCOL.md) · [第二件实物](FRAME_PROTOCOL.md) · [补充论文配频](EXTERNAL_PROTOCOL.md) · [补充尾部诊断](TAIL_PROTOCOL.md) · [输入重叠](CONTEXT_PROTOCOL.md) · [实物条件核对](COVERAGE_PROTOCOL.md)

下面各项对应 GitHub Actions 的实际运行号。分片在只读工作流产生，由汇总工作流验哈希后原样入库。下载的临时 Actions 归档有保留期，Git 树中的各个 CSV 和 gzip 不依赖临时链接。所有脚本使用相应运行器配置定义的仓库搜索路径。输入工作区均取该次 source.txt 的第一列提交。

| 工作 | 运行号 | 源提交 | 复现目录或入口 |
| :--- | :--- | :--- | :--- |
| 重建教师输入 | [51743494491](https://github.com/soft-ice-cream/DENOISE/actions/runs/51743494491) | [0077d16a4](https://github.com/soft-ice-cream/DENOISE/tree/0077d16a4a7fa5813f08c9af1ce9476f4e3aa0ca) | [source_domain.py](source_domain.py) |
| 旧批 P0/P1 重放 | [51744289198](https://github.com/soft-ice-cream/DENOISE/actions/runs/51744289198) | [1bbc44a02](https://github.com/soft-ice-cream/DENOISE/tree/1bbc44a02dd47e0fe799a8228b5e2a0e238d3489) | [replay_xh.py](replay_xh.py) |
| 新批 P2 双向检查 | [51743869883](https://github.com/soft-ice-cream/DENOISE/actions/runs/51743869883) | [1bbc44a02](https://github.com/soft-ice-cream/DENOISE/tree/1bbc44a02dd47e0fe799a8228b5e2a0e238d3489) | [fresh_pairs.py](fresh_pairs.py) |
| 白谱和谱头统计 | [51746925280](https://github.com/soft-ice-cream/DENOISE/actions/runs/51746925280) | [278decef5](https://github.com/soft-ice-cream/DENOISE/tree/278decef57a4bda18d32781ebfba6c41e42fffd9) | [summarize_white.py](summarize_white.py) |
| 两锤、三锤与仿真汇总 | [51745585607](https://github.com/soft-ice-cream/DENOISE/actions/runs/51745585607) | [cdec59933](https://github.com/soft-ice-cream/DENOISE/tree/cdec5993367c55cd23fd0e38f504c405ec088a45) | [summarize_pairs.py](summarize_pairs.py) |
| 原生力响应末段 | [51748713846](https://github.com/soft-ice-cream/DENOISE/actions/runs/51748713846) | [cbf31cd97](https://github.com/soft-ice-cream/DENOISE/tree/cbf31cd97ebab339e498d882072dec4a587a28eb) | [tail_repeatability.py](tail_repeatability.py) |
| 输入描述量重叠 | [51751647584](https://github.com/soft-ice-cream/DENOISE/actions/runs/51751647584) | [55e9a26d8](https://github.com/soft-ice-cream/DENOISE/tree/55e9a26d81073d25cc041fb1861d3a1ae2870ac1) | [input_overlap.py](input_overlap.py) |
| 第二件实物 | [51744612049](https://github.com/soft-ice-cream/DENOISE/actions/runs/51744612049) | [05e05a22a](https://github.com/soft-ice-cream/DENOISE/tree/05e05a22a6039a9b73c35a7fc102d3237decd691) | [frame_pairs.py](frame_pairs.py) |
| 第二件实物及论文核对 | [51752352964](https://github.com/soft-ice-cream/DENOISE/actions/runs/51752352964) | [cbf702350](https://github.com/soft-ice-cream/DENOISE/tree/cbf702350b1a9cb6b3a41f1047bf33ae235e191b) | [frame_extra.py](frame_extra.py) |
| 评分、观测与输入身份复核 | [51752579733](https://github.com/soft-ice-cream/DENOISE/actions/runs/51752579733) | [c0646bbb4](https://github.com/soft-ice-cream/DENOISE/tree/c0646bbb474aa758b5b80603ee3b15b19837b44c) | [independent_check.py](independent_check.py) |
| 按实物和频谱分组 | [51753247722](https://github.com/soft-ice-cream/DENOISE/actions/runs/51753247722) | [c6e145210](https://github.com/soft-ice-cream/DENOISE/tree/c6e1452102d8d4105847220ff7af8791c9eb6576) | [compare_samples.py](compare_samples.py) |

[工作流目录](../../../../../.github/workflows)中所有本轮入口名以 `audit-spectrum-simoc2-xh` 开头。环境为 Ubuntu 24.04、Python 3.11、NumPy 2.2.6、SciPy 1.15.3、pandas 2.2.3、matplotlib 3.10.3，模型推理任务用 PyTorch 2.6.0 CPU。线性代数线程固定为 1。工作流设置了 Python 路径、CPU 特性、Git 版本校验与每步命令。

### 不重新运行网络的核算

在完整检出的独立分析工作区中使用上面的运行器版本。将工作目录设在本文件所在目录，先在新目录写入本轮工作流同格式的 source.txt，按以下顺序处理。脚本不会更新任何模型权重。用一个从未出现过的新目录名作为参数，原始归档目录只读。GitHub 复算时通过独立工作流运行这些 Python 命令，保留本仓库 artifacts/ 下已发布的数据。

```bash
mkdir -p artifacts/recheck
printf '%s %s %s\n' "$GITHUB_SHA" "$GITHUB_RUN_ID" "$GITHUB_SHA" > artifacts/recheck/source.txt
python independent_check.py recheck
```

[独立核验](independent_check.py)读取已公开的历史和新批次，检查评分与输入数组指纹的来源、相同观测配对、参考和筛查互斥、两方向 D 与 DK 所有可关联项、删除决定和 5 dB 门禁。只需 NumPy、pandas、matplotlib 和标准库。也可单独恢复 [白谱和弱阶汇总](summarize_white.py)、[跨锤汇总](summarize_pairs.py)和[框架汇总](frame_extra.py)。各自指定不同的空输出目录，每个目录都在 artifacts 下，使用目录名作为参数。

### 需要重放推理时

按此运行的源提交在独立复现分支中执行。先运行 [source_domain.py](source_domain.py) 和 [replay_xh.py](replay_xh.py) 的 H00 至 H05，以及 [fresh_pairs.py](fresh_pairs.py) 的 J00 至 J05。不要覆盖原始目录。重新产生矩阵时将 [verify_shards.py](verify_shards.py) 的运行号和源提交成对指向该次运行，不读其他批次。框架用 [frame_pairs.py](frame_pairs.py) 生成，再运行 frame_extra.py。要对照尾部用 [tail_repeatability.py](tail_repeatability.py)，无需推理。上述入口都检查输入身份。所有网络步骤均使用已冻结的权重和相同输入缩放，未把评分器的真实频率或留出响应传入去噪器。

## 4　复核、差异和计算边界

本轮入库的模型推理按单条、单通道、单视图等价量计。历史白谱重放与弱阶探针 321,024，新增结构及桁架 188,928，框架 110,592，共 620,544。估计器接收同批次多个方向及正负号，数量不等于独立结构、锤击或优化步数。统计、核对、输入域重建与尾部检查的网络调用均为零。

| 项目 | 新仿真与桁架 | 第二试件 | 合计 |
| :--- | ---: | ---: | ---: |
| 全部评分行 | 14,400 | 13,824 | 28,224 |
| 单锤提名 | 88,421 | 81,338 | 169,759 |
| 两锤表条目 | 45,998 | 43,986 | 89,984 |
| 对参考项的联合判断 | 106,272 | 189,504 | 295,776 |
| D / DK 两方向已关联复核 | 107,168 | 107,272 | 214,440 |
| 从单锤表重建的分数最大差 | 0 | 0 | 0 |

- 14,400 行包含仿真 9,216、桁架 5,184。两个试件的评分合计 19,008，仍只有两件实物。已核对所有评分的联合命中、提名、参考计数，重建了删项和 5 dB 门禁，所有相关回归设计满秩。上表 214,440 计的是关联项和两种评分的核验次数，没有把它当作独立观测数。
- 历史 10,944 条输入记录和新 7,872 条记录没有相同的噪声创新或含噪输入散列。新 96 个模拟系统与旧 144 个没有相同的干净响应及特征值数组。传感器、位置、噪声和处理方法有多层重复。原始实物记录在多次加噪中有意复用。
- 对旧输入、互谱、创新、谱对角、raw、Wjoint、MU、M 的 87,552 项 SHA 比较有 13,376 项不相同，**只发生在 MU 和 M 输出**。记录见[分组指纹差异](artifacts/xhverify/array_digest_differences.csv)和 H 分片。1,188 条白谱两锤评分逐项复算中，242 条 MU 频响数组的 SHA 不同。报告数、配频、拒绝与联合数全部一致。频响相对误差标量最大差 1.62×10⁻⁸，平均 MAC 最大差 6.62×10⁻⁷，F1 差小于 4.8×10⁻¹³。可复现主结论，未断言不同运行器上逐点无差。
- 旧弱阶绝对相对幅差的增加量重算为 0.138255534319，和历史记录 0.138255534107 差约 2.12×10⁻¹⁰。逐项对照六组拆分及不同非线性指标，最大闭合差低于 4.1×10⁻¹⁰。详见[核验输出](artifacts/xhverify/OK.json)。

- [训练域重建](artifacts/xhdomain/OK.json) · [历史重放](artifacts/xhwstat/OK.json) · [独立加噪](artifacts/xhpstat/OK.json) · [框架记录](artifacts/xhframe/OK.json) · [框架汇总](artifacts/xhfstat/OK.json) · [尾部复核](artifacts/xhtail/OK.json) · [输入描述](artifacts/xhoverlap/OK.json) · [评分交叉检查](artifacts/xhverify/OK.json) · [两件实物](artifacts/xhpanel/OK.json)
- 初次训练域核验把设计表的 6,144 个样本槽位当成 512 个批次。已针对 [失败记录](https://github.com/soft-ice-cream/DENOISE/actions/runs/51742797447) 修正文件口径。一次早期 [历史重放](https://github.com/soft-ice-cream/DENOISE/actions/runs/51743396927) 遇到源版本前进，发现过滤条件会跳过 raw 后终止，未合并任何早期分片。正式矩阵只来自表内运行号。样本等价数按成功入库的整批计，取消任务中未记账的部分不计为零，也未重复计入统计结果。
