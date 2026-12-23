# 分频融合的独立机械验证

[冻结试验协议](PROTOCOL.md) · [结果及区间](RESULTS_REPORT.md) · [决策](DECISION.md) · [完整输出](artifacts)

## 如何把两路预测变回一条加速度波形

用 $p$ 表示对整条归一化观测的一次 P1 去噪，$c$ 表示用同一条观测得到的低频残差校准采样均值 CC。取实数偶对称权重

$$
w(f)=\frac{1-\cos(\pi\,\mathrm{clip}((21-|f|)/2,0,1))}{2}.
$$

令 $X_p=\mathcal F(p)$、$X_c=\mathcal F(c)$。融合输出为

$$
x_F=\mathcal F^{-1}\left[X_c+w(X_p-X_c)\right].
$$

包括直流在内的 19 Hz 及以下完全使用单步，20 Hz 两者各半，21 Hz 及以上完全使用采样。实部和虚部用同一权重，所以保留了构造实数响应所需的共轭对称性。这里没有对模值独立插值。对同一次锤击，力谱记作 $U$，在力谱有效频线上有

$$
H_F=\mathcal F(x_F)/U=wH_p+(1-w)H_c.
$$

检验做法是先输出完整实波形，再除以力谱，最后与上式右侧比较。10 Hz 以下不进辨识器，但影响整波 MSE。所有信号保持同一全局归一化。合成波形不保证严格满足某个单一因果结构的极点模型，也没有证明为某一后验的条件均值。

## 采样设置

P1 在原总噪声标准差 0.07143108 处给出初始中心。水滴谱 D 和大传感器谱 L 来自传感器底噪经验谱形。噪声由独立白高斯向量按已知循环协方差着色。两种谱只决定采样规则，不进入机械真值。采用[原校准系数](../low_frequency_calibration_v1/artifacts/fit/coefficients.json)和[已冻结的采样实现](../low_frequency_calibration_v1/simulate.py)。

对每种协方差 $K$ 取 $t=\lambda_{\min}(K)$、$J=I-tK^{-1}$、$r=\exp(-0.5)$。$P$ 是仅投影到 0.25–9.75 Hz 的正交算子，与融合的余弦权重分开。白去噪输出为 $D_a(z)=D(z,\sqrt{t})-aPz$。D 和 L 的 $a$ 分别为 0.0431573733 和 0.0683531173。每链初始与转移为

$$
z_0=y+J(p-y)+\sqrt{tJ}\xi_0,
$$

$$
z_{j+1}=rz_j+(1-r)\left[y+J(D_a(z_j)-y)\right]+\sqrt{t(1-r^2)J}\xi_{j+1}.
$$

在频域逐频执行各个算子。4 链各算 48 次白预测，链内 47 次转移，平均第 25–48 次校准后的预测，得到 CC。只计算一次 CC，融合复用它和初始中心，融合本身无需额外网络前向。单独使用融合依然要付出 CC 的计算成本。模型不接收真值参数、干净波形、另一复本或最终评价指标。

## 数据及读出

采用[原机械生成程序](../mechanical.py)和[盲辨识程序](../frozen_audit_v1/modal.py)。每父固定一种结构和干净响应，真实模态数与极点只用于数据生成和事后计分。D 和 L 各两次独立噪声。所有方法使用相同力谱、10–220 Hz 采集有效频线和触发线。R00 为主，R11 只作敏感性检查。

- 每条记录对报告的阻尼频率与合格真模态按 ±1 Hz 做全带一对一匹配。F1 是 $2H/(T+H+E)$，其中 $T,H,E$ 依次为真目标数、命中数、多报数。先求逐记录 F1，再在父内和四层之间等权平均。汇总计数不直接代入此式。
- 弱模态的孤立 FRF 峰高不超过本结构最大值的 20%。近频双命中为相邻合格真模态相距不超过 4 Hz 且两者均命中。按**真频率**统计低带 [10,20) 和高带 ≥21 Hz 的命中。多报按**报告频率**分带。高带翻转指同一真模态是否被命中的状态变化，不要求同一极点编号。
- 对 12–14 Hz 使用左闭右开，空邻域要求没有真模态位于闭区间 [9,17] Hz。空邻域误报率是有至少一个该带多报的空邻域观测数除以全部空邻域观测数。它和全带多报数含义不同。
- 全带复 FRF 误差是有效频线的相对二范数。峰周误差仅在真频率 ±3 Hz 并集内计算。波形 MSE 对整条 2048 点平均，分带按 Parseval 换算，所有频带均用整段长度归一化。e_below 含直流至不足 10 Hz，e_low 为 [10,20)，e_body 为 [20,220]，e_top 为 220 Hz 以上。e_valid_band 包含 10–220 Hz 全部谱线，FRF 还要求力谱有效。

## 统计及功效

本轮新父结构与选择频带的面板隔离。样本量只参考上轮 PCsoft 与原模型的父级配对差。以各层内配对差样本方差的等权均值为 $s^2$，双侧主比较各分配 0.025 显著性水平，正态近似下 80% 功效对应可区分差约 $(2.2414+0.8416)s/\sqrt{512}$。小于此量级的差不一定能分辨。

设 512 个父结构每个有两谱和两复本，首先在同一父内平均，谱间等权。固定分层各 128 父，层内有放回配对重抽 10000 次。主比较为融合相对 P1 及 CC 的全模态 F1 差，以 Bonferroni 调整的 97.5% 百分位区间共同判读。其余分项、分谱、分组是描述性结果。召回率与空邻域误报率采用重抽后分子和分母分别求和再相除，无分母的重抽不计，保存有效次数。区间不含重新训练、先验选择、传感器谱估计等不确定性。

同一条记录中，记 $D_j=T+H_j+E_j$。相对基线 0 的 F1 变化可精确分解为

$$
\Delta F_1=\frac{(2T+E_0+E_1)(\Delta H_{\rm strong}+\Delta H_{\rm weak})-(H_0+H_1)(\Delta E_{\rm low}+\Delta E_{\rm rest})}{D_0D_1}.
$$

这项核算只解释计分来源。它不能独立证明采样或辨识器的内部机制。

## 复现顺序和数据字段

本次从 [62ad1c0](https://github.com/soft-ice-cream/DENOISE/commit/62ad1c0bc90447ee090e10f4f2f230f90832755f) 继续，按三个阶段交付。所有任务在 GitHub Actions 的 Ubuntu 24.04 干净检出执行，先做快进同步。依赖固定为 Python 3.11、CPU PyTorch 2.6.0、NumPy 2.2.6、SciPy 1.15.3、Matplotlib 3.10.3。完整重现需从独立检出、空的本轮结果目录开始，保留历史依赖和协议。已有输出会被保护。只核算统计时可直接读取归档，无需再运行网络。

1. [模拟和推理](https://github.com/soft-ice-cream/DENOISE/actions/runs/51290261975)使用 [simulate.py](simulate.py) 和[推理工作流](../../../.github/workflows/audit-spectrum-ff1-test.yml)。P10 至 P43 的首个数字为结构层 1–4，第二个数字为块 0–3。例如 [P10](artifacts/P10) 包含 parents.json、clean.npz、D0.npz、D1.npz、L0.npz、L1.npz、路径稀疏日志和清单。clean.npz 中的 x 是按原尺度归一化的干净加速度。每份观测归档内有 ids、k、weight、raw、P1、CC、F，分别是父编号、协方差谱特征值、单步频带权重、含噪观测、单步结果、采样均值与融合结果。各分支对应同一条完整时域输入。频响可用父结构 impulse 及 [reader.setup 和 conform](../reader.py) 重建。
2. [盲辨识](https://github.com/soft-ice-cream/DENOISE/actions/runs/51292026671)使用 [evaluate.py](evaluate.py) 和[评分工作流](../../../.github/workflows/audit-spectrum-ff1-eval.yml)。例如 [sP10](artifacts/sP10) 内 records.csv 保存逐观测指标，events.csv 保存已报告极点、衰减、连续阶次信息、置信分数及对应真值索引，target 等于 −1 表示未匹配。changes.csv 跟踪相对 P1、CC 命中的出现和丢失。每条记录的主键由 id、noise、rep、method 组成。
3. [统计](https://github.com/soft-ice-cream/DENOISE/actions/runs/51292943273)使用 [aggregate.py](aggregate.py) 和[汇总工作流](../../../.github/workflows/audit-spectrum-ff1-summary.yml)。每个输入分片由 SHA-256 清单关联，所有分片核对原始生成器、读出和冻结校准的身份。结果详见[汇总校验](artifacts/summary/OK.json)及[父结构面板](artifacts/summary/panel.json)。

### 汇总表

- [逐父差的原始数据](artifacts/summary/parents.csv) · [分层均值](artifacts/summary/strata.csv) · [方法均值](artifacts/summary/means.csv)
- [主比较与波形差](artifacts/summary/paired.csv) · [报峰与命中数](artifacts/summary/counts.csv) · [召回与空邻域误报](artifacts/summary/rates.csv)
- [同一真模态的命中翻转](artifacts/summary/changes.csv) · [F1 贡献](artifacts/summary/accounting.csv)

CSV 中 F1、召回率及频响相对误差使用 0–1 比例量，差值左方法减右方法。DL 表示两谱等权。主结果 paired.csv 的 adjust_lo 和 adjust_hi 用于融合对两条基线的合并面板主比较，其他 _lo 和 _hi 为逐项 95% 区间。counts.csv 给出观测累计次数，paired.csv 中的计数型差值为每条记录的均值差。goals_other 从 20 Hz 开始，goals_high 从 21 Hz 开始。后者用于判断输入未改变的高频带是否仍有辨识变化。

### 非预定的描述性核对

[补充脚本](robustness.py)只读取已归档的 parents.csv，核对主汇总 SHA-256，输出[父级敏感性结果](artifacts/robustness)。[补充工作流](../../../.github/workflows/audit-spectrum-ff1-robust.yml)和[运行记录](https://github.com/soft-ice-cream/DENOISE/actions/runs/51293875599)独立保存。中位数以每父四次观测的平均指标为对象。优劣父数按未舍入值严格比较，极小的浮点差同样计数，不能解读为有实际意义的改善。各层区间用相同重抽种子给出逐项 95% 描述。未使用该核对重新选择模型、参数或主结果。
