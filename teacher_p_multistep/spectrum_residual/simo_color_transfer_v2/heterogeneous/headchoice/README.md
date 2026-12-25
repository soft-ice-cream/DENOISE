# 复现与数据字典　白模型输入头取舍

[报告](RESULTS_REPORT.md) · [决定](DECISION.md) · [筛选协议](PROTOCOL.md) · [数学与实现](METHOD.md) · [上轮原件](../windowhead/README.md)

## 计算顺序

[历史起点](https://github.com/soft-ice-cream/DENOISE/tree/712d7c147f0403c9920714bd87e781e05ae26e5b)和[事前协议](https://github.com/soft-ice-cream/DENOISE/commit/e0b96eb61a30eeba701471066d0a2d50a2548b2c)先于推理。沿用两件实物的原始文件、预处理和模型。下表包括四次主体作业和一次只读缓存的补充核算，均在 GitHub 托管 CPU 上运行。每次先快进到干净 main，只提交对应新目录。历史结果、教师和谱修正权重没有改动。

| 作业与工作流 | 运行 | 输出与核对 |
|---|---|---|
| [输入前向](../../../../../.github/workflows/audit-spectrum-simoc2-hcinputs.yml) | [51787900013](https://github.com/soft-ice-cream/DENOISE/actions/runs/51787900013) | [输入证据](artifacts/hcinputs/OK.json) |
| [旧噪声与原生评分](../../../../../.github/workflows/audit-spectrum-simoc2-hcdev.yml) | [51789546139](https://github.com/soft-ice-cream/DENOISE/actions/runs/51789546139) | [冻结选择](artifacts/hcdev/lock.json) |
| [新噪声单项复核](../../../../../.github/workflows/audit-spectrum-simoc2-hchold.yml) | [51790272224](https://github.com/soft-ice-cream/DENOISE/actions/runs/51790272224) | [复核决定](artifacts/hchold/recheck.json) |
| [统计与验算](../../../../../.github/workflows/audit-spectrum-simoc2-hcstat.yml) | [51791119829](https://github.com/soft-ice-cream/DENOISE/actions/runs/51791119829) | [核验凭据](artifacts/hcseal/verified.json) |
| [连续频率与三锤核查](../../../../../.github/workflows/audit-spectrum-simoc2-hcexact.yml) | [51792025396](https://github.com/soft-ice-cream/DENOISE/actions/runs/51792025396) | [补充核算与输入摘要](artifacts/hcexact/OK.json) |

[第一次统计尝试](https://github.com/soft-ice-cream/DENOISE/actions/runs/51790828590)在绘制有色结果时缺少 Python 导入，未发布该次汇总。补齐导入后从已保存的评分生成表图并独立核算。额外教师前向为零，没有重新选择修补项。

[历史源文件与摘要](artifacts/hcinputs/sources.json) · [逐锤输入输出哈希](artifacts/hcinputs/inputs.csv.gz) · [缓存索引](artifacts/hcinputs/manifest.csv) · [旧臂波形哈希对照](artifacts/hcseal/model_identity.csv) · [极点表差异](artifacts/hcdev/replay_error.csv)

- [sealed.py](sealed.py) 核对历史索引、原始锤力与响应、仿真真值和输入。含 6 个桁架布置、16 个框架设置和 48 个既有仿真父。J/L/N 是三组旧噪声，H 是同试件的新噪声，N0/N5 未注入新噪声。仿真批次 T 与面板 T 使用不同列。面板 T、F、S 依次为桁架、框架、仿真。命名 W0/W5 表示原 J/L/N 白谱 0/5 dB，both 为桁架 W0 与 W5 等权，color 为旧 J 在 5 dB 的三谱等权。各组有重复项，不能相加当样本量。
- [input_heads.py](input_heads.py) 单次冻结前向，1,632 个多测点输入，共 248 组。1,320 个重放、192 个标尺对照、120 个 H。教师文件组 SHA-256 为 `63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f`，谱头文件组为 `28a6193c4018206eb5432ed5bd81e8ed9801b61b6689f645cf4099c02a88a1d2`。模型更新数为零。每个通道四方向组和正负各一次，教师合计 66,816 次，占前轮 1,350,144 次的 4.95%。另重放后半头 47,808 次，分支屏蔽后半头 191,232 次、上下文起始卷积 47,808 次、三个不同底座各调用一次固定谱修正组合共 200,448 个样本。5% 只约束完整教师等价次数，未把这些操作视为免费。
- [scoring.py](scoring.py) 只读取前一阶段处理后的频带缓存。重建原始加噪输入作 raw，重新计算力谱，逐锤核对输入哈希和缓存摘要。旧噪声与 H 分在两台运行器。H 阶段校验旧评分清单和提名哈希，仅读取获选修补项以及 raw、Wjoint、MC、MI、MU。单一新噪声试验没有重选资格。
- [chains.py](chains.py) 复用原求根与打分函数，显式保留路径。开发 6,786 行、复核 396 行方法评分。表的单位为每个处理方法在一个设置、一个谱和一个留出锤配置上的评分。不要按行数解释为独立试件数。[audit_heads.py](audit_heads.py) 负责配对汇总，[charts.py](charts.py) 负责作图，[verify_heads.py](verify_heads.py) 不重新推理，通过计数表独立验算决策。
- 原始输入复核须能够访问 IPPT 和 IIT Mandi 数据源，沿用[上轮数据和许可说明](../crosshammer/README.md)。未把实测时序作为此轮交付。前向临时频带包共 310,170,788 字节，GitHub 作业间保留 3 天。永久保留哈希、派生表和桁架的 MC/MI 复频响。汇总复查无须临时频带包。复核全部原预测需要重新从数据源计算。

## 表与张量

开发和新噪声数据分别在 [hcdev](artifacts/hcdev/) 和 [hchold](artifacts/hchold/)。同名前缀 0–3 是并行分片，不代表四次独立运行。CSV 使用 UTF-8 和 gzip。关联键为 group、holdout、method，再按 id 或 k 关联提名或参考。表中 F1 为 0–1，报告中为百分数。dz 为阻尼比绝对差乘 100。频率单位 Hz。

| 文件前缀 | 内容 |
|---|---|
| scores、modes | 全方法评分，实物各参考极点与仿真弱阶的固定及自由留数 |
| transitions、nominations | 两张名单的配对流转，逐项频率、阻尼比、复振型、相位共线性、最近邻、参考、原生峰谷和跨轮换支持 |
| paths、reference | 各阶过滤后根和稳定链，MC 及 MI 给同一参考提名或漏掉的原因 |
| response、bands、color | 响应改动投影、不同 FFT 支持带的精确平方误差分解、颜色直挂与重用残差的距离 |
| nulls、recurrence、native | 数值零效应、不同屏蔽下相同新增项留存、原生三锤 H1 的两条谱。recurrence 只覆盖白谱，native 只在开发目录保存 |
| polebank*.npz | 仅桁架。键前缀为 group、下划线、holdout 和下划线。ref 为各参考频率、阻尼比和复振型。MC_h1 和 MI_h1 为 4×3×261 复频响。`*_residues` 是模态数×3×4 的复留数。`*_poles` 各行依次为频率、阻尼比、路径 ID、代表阶次、链长及响应侧复振型。仿真和框架不复制原始波形 |

[补充核算程序](sensitivity.py)逐一核验前六个输出目录和程序的 SHA-256，读取桁架的 1,083 条新增提名。用连续极点频率与原生频格找峰谷。对有色修正相对 MC 的分数变化按联合命中和名单长度分解。未执行前向或重新辨识。逐项看 [exact_events.csv](artifacts/hcexact/exact_events.csv)，逐设置看 [color_sites.csv](artifacts/hcexact/color_sites.csv)。首轮离散定位与补充定位的差异只影响描述性分类，详见[极点审计](POLES.md)。

## 从现有表复查

[独立清单](artifacts/hcseal/verified.json)按 source.txt 记录各阶段源提交、运行号、程序和结果哈希。使用 GitHub 上五个工作流的固定依赖和 PYTHONPATH。全量复现须在单独实验分支或副本使用空输出目录。仓库内现成工作流拒绝覆盖历史，不能直接在已出结果的 main 上再点运行。若临时包过期，按本轮协议使用新分支复算 hcinputs，再把后两步的下载来源绑定该次运行。不同 CPU 可能出现 FP32 差异，应保留运行清单并检查极点翻转，不强求跨机器哈希一致。

读取原表无需网络推理。例如在本目录内用以下方式读取桁架白谱 5 dB 评分。

```python
from pathlib import Path
import pandas as pd

stage = Path("artifacts/hcdev")
data = pd.concat(pd.read_csv(p, keep_default_na=False, na_values=[""])
                 for p in sorted(stage.glob("scores?.csv.gz")))
white = data[(data.panel == "T") & data.batch.isin(list("JLN")) &
             (data.spectrum == "W") & (data.db == 5)]
print(white.groupby(["method", "site"]).f1.mean().unstack().mean(axis=1))
```

## 可核对的数值范围

- 两路关闭的波形与 MC 最大相对 L2 为 1.65×10⁻⁸，逆合成原输入的最大误差为 3.31×10⁻¹⁵。双路同时接通时逐批重放原输入头的输出，要求逐值相等。
- 对照上轮的 3,084 个同口径评分，提名数、配频数、联合数及 F1 无翻转。框架以本轮固定并列规则对应的上轮 center 表为准，不能对原来未处理并列的表要求完全一致。与旧产物逐字节相等的 MC、MI、MU、M 各为桁架 324/648、框架 0/288、仿真 192/384。输入身份与预测哈希要分开。这些差异可能来自批处理与 CPU 数值环境，没有单因素定位，不能宣称逐字节复现。处理后 H1 相对误差这一指标跨运行最大绝对差为 1.991×10⁻⁸，模态频响误差最大绝对差为 1.006×10⁻⁷。
- 保留 648 组 MC–MI 配对极点表、13,045 条两法提名和 205,914 条跨阶根记录。根记录只含实物通过第一轮极点过滤的根。桁架用同一参考表对 MC 与 MI 各做输出倒序复原和逐实虚部一个浮点间距扰动。792 次开发检查和 72 次新噪声检查中，提名数、频率指派、联合集合和联合 F1 都没有翻转。详见[数值核查](artifacts/hcstat/numerics.csv)。
