# 多测点有色读出对照　复现索引

[研究报告](RESULTS_REPORT.md) · [归因](ATTRIBUTION.md) · [决定](DECISION.md) · [原始规约](PROTOCOL.md) · [公式与口径](METHOD.md)

## 运行与数据来源

全部实验仅在 DENOISE 的 GitHub 托管 CPU 上执行。工作流在干净检出中先运行 `git pull --ff-only origin main` 并核对触发提交。原教师、修正头、历史极点表和实验结果保留原样。新增训练步数为零，未改质量验收。

[历史快照](https://github.com/soft-ice-cream/DENOISE/tree/9451f646e174355c93805f98709f4650d011eb0b) → [事前规约](https://github.com/soft-ice-cream/DENOISE/commit/e54afc0bf7888161342f29191f5d118be7d7563a) → [生成带内预测](https://github.com/soft-ice-cream/DENOISE/actions/runs/51797231704) → [辨识与读出](https://github.com/soft-ice-cream/DENOISE/actions/runs/51798322889) → [统计和复算](https://github.com/soft-ice-cream/DENOISE/actions/runs/51799456179)。

- 实物来源为 [IPPT 桁架](https://info.ippt.gov.pl/~ljank/index.php?id=benchmark.html) 与 [IIT Mandi 三维剪切框架 v4](https://data.mendeley.com/datasets/bxmd7c78zf/4)。后者由 Md Armanul Hoda、Eshwar Kuncham、Subhamoy Sen 提供，CC BY 4.0。沿用[原归属、预处理和使用范围](../crosshammer/README.md)，作去基线、截窗、单位转换、重采样、数值加噪和辨识。原始时序未收入本目录。
- [12 自由度仿真](../timing/known_system.py)由六组实测力驱动。结构种子为 [277101, 力组, 单元]，每组八个单元覆盖 6/10 个带内模态、两档阻尼比和分离/近频。按实测力分段线性插值求解，降采样前后核对动力学响应。真值不进入提名或拟合。
- 先核对[上轮来源及哈希](../headchoice/artifacts/hcinputs/sources.json)、[上轮选择](../headchoice/artifacts/hcseal/verified.json)与[历史签名](../headchoice/artifacts/hcexact/OK.json)。教师文件组 SHA-256 为 `63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f`，有色修正头文件组为 `28a6193c4018206eb5432ed5bd81e8ed9801b61b6689f645cf4099c02a88a1d2`。输入种子和谱形见[规约第 2 节](PROTOCOL.md)与[构造代码](paired_sources.py)。
- 5 dB 实物 O 复用[上轮输入缓存](https://github.com/soft-ice-cream/DENOISE/actions/runs/51787900013)。新推理 5,688 条，共 167,616 次单通道教师样本等价前向。另在 C、I、U 三个底座各执行 167,616 次冻结有色修正组合，包含诊断用 I，不计作教师前向。无需新的模型文件。

| 分片 | 输入 | 频带包 | 复用输入 | 教师等价 | 评分行 | 参考项 | 提名项 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [T](artifacts/crscores/T/OK.json) | 864 | 72 | 216 | 15552 | 2808 | 1356 | 12528 |
| [F](artifacts/crscores/F/OK.json) | 576 | 192 | 144 | 41472 | 7488 | 7872 | 40400 |
| [SL](artifacts/crscores/SL/OK.json) | 2304 | 288 | 0 | 55296 | 3744 | 2304 | 22090 |
| [SR](artifacts/crscores/SR/OK.json) | 2304 | 288 | 0 | 55296 | 3744 | 2304 | 22158 |

T 和 F 为桁架和框架，SL 和 SR 为仿真 0–23、24–47 号。840 个频带包生成 1,368 张表，每张 13 臂。保存 17,784 条评分、13,836 条参考项索引、110,688 条逐方法参考评分和 97,176 条原始提名。对旧 5 dB 三谱的 22 个实物设置，3 次轮换、9 个历史方法共 1,782 条，配频、命中、F1、预测和幅差等十项与旧表最大差均为 0。

## 如何复算

1. [临时输入工作流](../../../../../.github/workflows/audit-spectrum-simoc2-crbanks.yml)调用 [compute_banks.py](compute_banks.py)。[带内预测压缩包摘要](TEMPORARY_BANKS.json)记录归档编号、过期日和 SHA-256，四个包合计 596,906,393 字节，保留四天。永久存放逐条观测、互谱、随机创新、预测和包的哈希，不把哈希当作波形数据。
2. [评分工作流](../../../../../.github/workflows/audit-spectrum-simoc2-crscores.yml)调用 [score_bank.py](score_bank.py) 和 [readout_cc.py](readout_cc.py)。四个只读任务分开校验并计算，通过后才提交[全部派生数据](https://github.com/soft-ice-cream/DENOISE/commit/fd5ab25cc7ce993b3ce0704ec0ea29aeb1185f96)。每个评分包均记录来源和 SHA-256。
3. [统计工作流](../../../../../.github/workflows/audit-spectrum-simoc2-crsummary.yml)只依赖已提交的评分目录。[archive_checks.py](archive_checks.py)核验文件签名并从矩阵重算，[statistics_cc.py](statistics_cc.py)按冻结规则汇总，[plots_cc.py](plots_cc.py)作图。[验算记录](artifacts/crsummary/verification.json)与[输出签名](artifacts/crsummary/OK.json)可独立查阅。
4. 只复算汇总时，在 GitHub 的独立分支或运行器临时检出中，以[本次统计源提交](https://github.com/soft-ice-cream/DENOISE/commit/d811aa30926aea07844f75485bb0343584a234e5)为起点，按统计工作流设定 Python 3.11 和依赖，使用空的 crsummary 输出目录并写入来源，运行统计入口。可跳过提交步骤。不要直接在已有结果的 main 覆盖运行。完整重放需要访问原数据，缓存到期后须先按原工作流重建上轮 hcinputs，再在独立分支更新绑定的来源运行号、提交和清单。跨机器 FP32 差异需单独核验。
5. [首次统计](https://github.com/soft-ice-cream/DENOISE/actions/runs/51799210458)把单谱的 594 行误写为三谱总数，校验中断，没有发布结果。改成逐试件、逐谱和总数三重核对，没有重跑推理、修改阈值或更换样本。
6. 在主检验结束后，[极点宽度核算](../../../../../.github/workflows/audit-spectrum-simoc2-crlines.yml)只读取已发布表格及矩阵，按[补充代码](attribution_cc.py)重算已配频模态的频响贡献。[运行 51799970869](https://github.com/soft-ice-cream/DENOISE/actions/runs/51799970869) · [输出签名](artifacts/crlines/OK.json) · [补充报告](POLE_WIDTH.md)。没有重新拟合任何极点或调整主判据。

## 数据字典

路径 [artifacts/crscores](artifacts/crscores) 下分 T、F、SL、SR。每个分片再按 0–3 号计算进程分文件，行键用 group、holdout、method。group 包含面板、设置或父编号、噪声批次、分贝档和谱形。holdout 为留出的锤次，从 0 开始。

| 文件 | 单位及字段 |
|---|---|
| bank_inputs.csv.gz、bank_banks.csv | 前者逐锤，含 drive、hit、seed、index、sd、actual_db、输入与各方法的哈希。后者逐包含力、参考、字节数与复用标志 |
| scores*.csv.gz | 逐方法。nominate 为极点来源，fit_source 为 LSFD 来源。R、P、paired、J 分别为参考、提名、配频、联合数。df 以 Hz、dz 以阻尼比百分点计。direct、forecast 分别由频响和拟合后的模态模型预测留出响应。fixed_abs、free_abs、free_missed1 在仿真只看弱阶，全阶看 all_ 开头列 |
| catalogs*.csv.gz | 原始七种方法的每个提名，含频率、阻尼比、代表阶、链、匹配、MAC、首奇异值和清单指纹。换读出不重复提名 |
| references*.csv.gz | 每张表每一参考项的序号、极点与各臂的指派及命中。vector_idx 在**同一分片同一进程**的 matrices 文件内从 0 开始 |
| modes*.csv.gz | 八种重点方法，按参考项列出复留数误差、首奇异值偏差、有符号投影与相位。free_phase、fixed_angle 均为度。漏配项无相位。selection 保存失败环节，paths、longest、stable 为邻域链信息 |
| matrices*.npz | complex128。每行 12 个复数，按响应 × 激励顺序展开。ref 为参考，fixed_ 为给定参考极点的留数，free_ 为自由提名后频率配对的留数，漏配用零矩阵。只收录参考项对应的矩阵 |
| pairs*.csv.gz | CC_W 相对 CC 的每张表新增、丢失、差值及固定参考读出恒等检查 |

以下为可直接查看的汇总数据。默认差值均按首方法减参照，F1 越大越好，误差越小越好。CSV 中的比率为小数。空项表示无对应参考或分母，不填成零。

- [全方法逐谱](artifacts/crsummary/panel.csv) · [实物逐设置](artifacts/crsummary/setting.csv) · [桁架分区](artifacts/crsummary/truss.csv) · [仿真逐父](artifacts/crsummary/parent.csv) · [注入 SNR](artifacts/crsummary/snr.csv)
- [配对差值](artifacts/crsummary/paired.csv) · [交叉分解](artifacts/crsummary/crossed.csv) · [各设置输赢](artifacts/crsummary/site_changes.csv) · [固定的门槛](artifacts/crsummary/gate.json) · [对照实值](artifacts/crsummary/gate_detail.csv)
- [振型转移](artifacts/crsummary/transitions.csv) · [振型翻转明细](artifacts/crsummary/mac_changes.csv) · [同项变化](artifacts/crsummary/linked_effects.csv) · [配频项中位数](artifacts/crsummary/paired_medians.csv) · [极点缺口](artifacts/crsummary/catalog_gaps.csv)
- [复矩阵误差](artifacts/crsummary/two_draws.csv) · [弱阶与近频对](artifacts/crsummary/counts.csv) · [逐弱阶](artifacts/crsummary/weak_modes.csv) · [逐阶汇总](artifacts/crsummary/weak_micro.csv)
- [重抽输入](artifacts/crsummary/cluster_input.csv) · [六个力组重抽序号](artifacts/crsummary/cluster_draws.csv) · [父级配对区间](artifacts/crsummary/bootstrap.csv)。OV 是同一父的两次抽样等权，抽样单位为力源簇。
