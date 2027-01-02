# DENOISE 论文资料包

从 [论文提纲](PAPER_OUTLINE.md) 开始，先看第一个表，再读单锤相对双锤的证据边界。数据基准为 [c93262d4](https://github.com/soft-ice-cream/DENOISE/commit/c93262d4043c42194875ba091adba1be5f1e5c1b)。本次整理没有训练、模型推理、模态重估或新采集。验证期内没有访问封存的第三件实物。

## 解压后的最短阅读路径

| 想做什么 | 在包里打开什么 | 取数要点 |
|---|---|---|
| 写摘要、核对主结论 | `01_Figures/paper_table.csv`、`论文数据速查.xlsx` | 先筛 `baseline=Raw2`，保留三个工况。主判据区间已按协议选择。Excel 是中文速查副本 |
| 找数据和讨论边界 | `PAPER_EVIDENCE_SUMMARY.md` | 原七节点总报告的离线阅读副本，仅调整了本地链接 |
| 插图、改图 | `02_Plots/All_figures.pdf`、四组 SVG / PDF / 320 dpi PNG | 矢量文字优先用 SVG，PDF 宜直接排版。图稿用英文，中文图注见提纲 |
| 查每一张图的原表 | `01_Figures/figure_index.csv`、`figure_sources.json` | 前者为中文导航，后者给出原始表、筛选字段和指纹。27 张 fig 表逐字节复制 |
| 同锤原生与受控加噪对比 | `01_Figures/same_hit.csv` | 从 V1 的 `results/intervals.csv` 筛出 4 行，均对 Raw 单锤 |
| 查失败案例、耗时、调用次数 | `01_Figures/failure_atlas.csv`、`latency.csv`、`timings.csv`、`cost_ledger.csv` | 失败图谱混合了最差切面和指定对照，不可按行数算失败率 |
| 复核统计、寻找补充材料 | `03_Evidence/validation_runs/` | 完整保留独立摘要复算所需的 301 份文件，按下表找阶段 |
| 写方法、训练配置和数据来源 | `04_Methods/` | 见下文。本目录仅提供先前方法的选定材料，不能单独启动训练 |
| 检查文件是否被修改 | `MANIFEST.json`、`verify.py` | SHA-256 覆盖包内除清单自身以外的每个文件。外部 `.zip.sha256` 校验整个压缩包 |

图表、Excel 与本资料包新增的两张便捷表都属于派生展示。原始精度、标签和缺失值以已封存 CSV/JSON 为准。所有 CSV 使用 UTF-8。若 Excel 双击显示乱码，按 UTF-8 导入并将 `Test`、`layout`、`condition`、`spectrum` 和含连字符的分桶设成文本。不要直接另存覆盖封存表。

## 原表定位

`03_Evidence/validation_runs/` 中，V0 与 V1 共享目录。报告中的「未启动」等描述只对应当次封存时间。末次完成状态看 V5c。

| 目录前缀 | 主要内容 |
|---|---|
| `v01_d38d028d` | V0 技术核查、V1 四锤参考质量、D431 角色、相对 Raw1 与 Raw2 的成对区间、共同模态、固定极点、原生和重叠敏感性 |
| `v3b_7efd3f78` | 原生 PSD 倍率、因果尾窗、低频平铺、低阶轨迹、按方向和残振强度的分层 |
| `v5a_7efd3f78` | 128 个母体参数、目标移除、纯噪声、逐事件配对及 16 簇区间 |
| `v4_qtf_7efd3f78` | Q 门禁、T 轨迹、F 模态转移、原六项判据及跨系统差异，R 压力单列 |
| `v2b_7efd3f78` | 三工况、两种子、长短参考、共同比值支持数、逐 Test 与逐布置数据、四列同时区间、解耦诊断 |
| `v5c_closeout` | 时间与内存、失败图谱、论文总报告、总清单及七节点摘要复算脚本 |

冻结协议见 `03_Evidence/validation_plan_20261231/`，后续设计见 `03_Evidence/post_v1_roadmap_20261231/`。原始锤次分段表在 `03_Evidence/eth_multi_sensor/results/hit_segmentation.csv`。各阶段报告中的相对链接按原目录保留，部分链接指向本包之外的源项目代码或输入，需使用清单中的 `git_path` 结合固定提交查阅。

`04_Methods/` 包含原训练概要 `results/full25k/training.json`、模型实现 `ablation3k/model.py`、目标函数 `ablation3k/losses.py`、校准 `eb_calib/eb_core.py` 和保护函数 `sc_joint_ema/single.py`，以及若干开发期报告。`eth_multi_sensor/ETH_INTAKE_AUDIT.md` 记录数据来源和九锤异常，`ETH_MULTI_SENSOR_REPORT.md` 记录早期共享参考结果。不能把该报告里的共享参考 F1 当成 V1 独立参考结论。训练过程已经发生在前期，论文宜写「冻结迁移，无目标域再训练」。

## 便捷表口径

- `paper_table.csv` 的 12 行来自 `fig1_primary.csv`。每个工况固定 B11.s0、单锤、短参考、gate 3，比较 Raw2、W-EBP、Wsingle、SC-Tune.s0。仅 W5、H10 对 Raw2 的 `f1_lo/hi` 和 `loh_lo/hi` 由 `fig1_simultaneous.csv` 的 `sim_lo/hi` 覆盖。其余均为逐项区间。`engineering_pass` 空白表示该比较不用于工程主判据。
- F1 用百分数表示，ΔF1 用百分点。LOH 是留出原生锤频响的相对误差，主判据用算术差，`loh_relative_pct` 等于 100 × (候选均值 / 基线均值 − 1)。数值为负表示误差降低。
- `same_hit.csv` 过滤条件为 `B11.s0`、`Raw`、`gate=3`、`R4_short`，取 `fresh4_mean` 与 `native` 两类输入的 `f1` 和 `loh`。这一表与上述 12 行中的 Raw2 工程比较采用不同基线。
- 统计单位是布置或激励簇。固定根、共同比值与逐模态事件的样本量不同。未配频记作 U，配频后 MAC 不足另列拒判。空值保留空支持或不适用的语义。
- 图 4 主图聚焦两种固定极点设计。跨结构判定放在独立表，避免在同一坐标上混用百分点、根数、预测误差和角度。

## 离线检查

解压至短路径，在包含 `MANIFEST.json` 的文件夹中运行。默认检查只需 Python 3.10 或 3.11 的标准库。请先在副本中作图，避免修改原包。

```bash
python -B verify.py
```

重建摘要区间使用 Python 3.11 和 NumPy 2.2.6，也在本地 Python 3.10 验证过。若该环境已经安装 NumPy 2.2.6，全程无需联网。脚本按清单在独立临时目录恢复原仓库路径，核对封存后重算摘要，不调用模型。Windows 若提示临时路径过长，可加 `--scratch` 并指定一个已存在的短路径，例 `C:\Temp`。不要使用 `python -O`。

```bash
python -B verify.py --replay
```

若需要另存一套图，在资料包的副本中运行 `python -B draw.py`。制图环境为 NumPy 2.2.6、Matplotlib 3.10.9、DejaVu Sans。不同字体和图形库可能导致渲染文件哈希不同。

## 从 Git 重新整理

本节用于在 DENOISE 仓库里重建资料包。需要保留源提交的 Git 对象，并使用同目录下的 `build_kit.py`、`verify.py`、`draw.py` 与两份 Markdown。指定仓库外的空目录。Excel 是附加速查文件，脚本不依赖它复算数值，可选传入 `--xlsx`。

```bash
python -B build_kit.py <output-directory>
```

归档不含原始锤击波形、训练样本、模型权重或逐极点大缓存。原始 ETH 数据和资料来源见 [Brambilla 等的 Zenodo 数据集](https://doi.org/10.5281/zenodo.15516419)。本包支持从已封存的统计量独立复核，不支持从原始信号端到端重跑。原七节点 [Ubuntu 复核回执](https://github.com/soft-ice-cream/DENOISE/actions/runs/53036079058) 适用于 c93262d4 的封存结果，新增图稿和速查表不在该历史回执范围内。
