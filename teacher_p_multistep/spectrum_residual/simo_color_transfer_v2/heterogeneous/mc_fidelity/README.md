# MC 上的轻量有色头配对试验

[结论和主要结果](RESULTS_REPORT.md) · [下一步决定](DECISION.md) · [端点评分附表](ENDPOINTS.md) · [预注册条件](PROTOCOL.md) · [理论与边界](THEORY.md) · [复现与指标](REPRODUCE.md)

**结论**　A 在独立仿真和框架有收益，B 提高保幅但丢失部分稳定链。两臂均未达到桁架要求。保留诊断权重，未更换默认模型，工程盲测保持封存。

[漏阶和误报分析](MECHANISM.md) · [归档 SHA-256](MANIFEST.json)

## 读结果

| 需要的数据 | 文件 |
| --- | --- |
| 是否跨过原始响应和联合维纳门槛 | [逐种子和复本](artifacts/mfstats/raw_gate.csv) · [预设必要条件](artifacts/mfstats/screen.json) · [剔除单一布置](artifacts/mfstats/field_influence.csv) |
| 盲辨识全表 | [主表](artifacts/mfstats/headline.csv) · [分谱](artifacts/mfstats/by_spectrum.csv) · [O 与 V 分列](artifacts/mfstats/by_repeat.csv) · [全部指标](artifacts/mfstats/blind.csv) |
| 新臂相对基线的配对差 | [主要配对差](artifacts/mfstats/paired_key.csv) · [全部配对及区间](artifacts/mfstats/paired.csv) · [逐父表](artifacts/mfstats/by_parent.csv.gz) |
| 拆分提名、配频与振型 | [稳定链结果](artifacts/mfstats/attrition.csv) · [精确 F1 拆分](artifacts/mfstats/f1_identity.csv.gz) · [共同配到的模态](artifacts/mfstats/common_key.csv) · [逐布置差](artifacts/mfstats/common_modes.csv.gz) |
| 固定极点诊断 | [核心数据](artifacts/mfstats/fixed_key.csv) · [分谱分组](artifacts/mfstats/fixed.csv) · [逐父](artifacts/mfstats/geometry_by_parent.csv.gz) |
| 优化过程 | [梯度与裁剪](artifacts/mfstats/fit.csv) · [32 步均值](artifacts/mfstats/train_bins.csv) · [固定训练父上的端点梯度](artifacts/mfstats/local_gradients.csv) |
| 身份、加噪与复现 | [核验记录](artifacts/mfstats/checks.json) · [实际带内 SNR](artifacts/mfstats/SNR.csv) · [历史数值差](artifacts/mfcompare/replay_delta.csv) · [同机入口比较](artifacts/mfcompare/wrapper_summary.csv) · [图](artifacts/mfstats/figures/) |

[F1 三项分解](artifacts/mfexplain/paired_terms.csv) · [弱阶盲判与固定极点逐行联表](artifacts/mfmatch/weak_joined.csv) · [未配频根复现](artifacts/mfmatch/catalog_summary.csv)

## 数据从哪里来

新仿真按独立锤力来源分组。每组八个父，四个锤位和三个同步响应测点。每个父有三次锤击，两次建频响，另一次评分。原生实物另作加噪与轮换留锤，未重发任何实物原始测量。以下是包含逐锤身份、逐阶误差与逐次判决的实际压缩数据表目录。相同信号经过多个算法的评分行不能视作新的样本。

| 面板 | 规模 | 原始评分目录 |
| --- | --- | --- |
| 新仿真训练 | 32 组、256 父 | [输入身份与生成检查](artifacts/mftrain/cache.json) |
| 新仿真开发 | 2 组、16 父 | [DEV](artifacts/DEV/) |
| 独立仿真确认 | 12 组、96 父 | [Q0](artifacts/Q0/) · [Q1](artifacts/Q1/) · [Q2](artifacts/Q2/) · [Q3](artifacts/Q3/) · [Q4](artifacts/Q4/) · [Q5](artifacts/Q5/) |
| 旧仿真回归 | 6 组、48 父 | [SL](artifacts/SL/) · [SR](artifacts/SR/) |
| IPPT 桁架 | 1 件，6 布置，4 锤位 × 3 响应 | [T](artifacts/T/) |
| 框架 | 1 件，16 组状态与位置，1 锤位 × 12 响应 | [F](artifacts/F/) |

## 代码、断点和运行

[新力与噪声生成](mfdata.py) · [H1 和伴随](mfops.py) · [模型与缓存](mfmodel.py) · [配对训练](mftrain.py) · [评分管线](mfbench.py) · [逐阶分解](mfscore.py) · [配对统计](mfstats.py) · [计算门槛](mfsummary.py) · [图表](mfplot.py)

[训练作业](https://github.com/soft-ice-cream/DENOISE/actions/runs/51816514609) · [八个断点 SHA-256](artifacts/mftrain/checkpoints.csv) · [训练记录](artifacts/mftrain/OK.json)

| 方法 | 种子 | 里程碑 | 报告终点 | 每步日志 |
| --- | ---: | --- | --- | --- |
| A0 | 294101 | [256](artifacts/mftrain/A0/weights_0256.pt) | [512](artifacts/mftrain/A0/weights_0512.pt) | [更新明细](artifacts/mftrain/A0/updates.csv) |
| A1 | 294102 | [256](artifacts/mftrain/A1/weights_0256.pt) | [512](artifacts/mftrain/A1/weights_0512.pt) | [更新明细](artifacts/mftrain/A1/updates.csv) |
| B0 | 294101 | [256](artifacts/mftrain/B0/weights_0256.pt) | [512](artifacts/mftrain/B0/weights_0512.pt) | [更新明细](artifacts/mftrain/B0/updates.csv) |
| B1 | 294102 | [256](artifacts/mftrain/B1/weights_0256.pt) | [512](artifacts/mftrain/B1/weights_0512.pt) | [更新明细](artifacts/mftrain/B1/updates.csv) |

[梯度与标定运行](https://github.com/soft-ice-cream/DENOISE/actions/runs/51815150457) · [原始响应控制](https://github.com/soft-ice-cream/DENOISE/actions/runs/51817454977) · [盲评及原始数据发布](https://github.com/soft-ice-cream/DENOISE/actions/runs/51818591527) · [汇总运行](https://github.com/soft-ice-cream/DENOISE/actions/runs/51820810247) · [数值复核](https://github.com/soft-ice-cream/DENOISE/actions/runs/51820220135)

[盲评分解作业](https://github.com/soft-ice-cream/DENOISE/actions/runs/51822123958) · [同阶联表作业](https://github.com/soft-ice-cream/DENOISE/actions/runs/51822574758) · [核验脚本](mfproof.py)
