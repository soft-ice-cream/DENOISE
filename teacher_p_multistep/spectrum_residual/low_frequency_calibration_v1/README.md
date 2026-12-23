# 低频观测残差校准

[结果](RESULTS_REPORT.md) · [事先冻结的协议](PROTOCOL.md) · [决策](DECISION.md) · [开发系数](artifacts/fit/coefficients.json) · [计算与文件哈希](artifacts/summary/OK.json)

## 修正哪一项

对固定尺度 $\sigma$，白噪声输入为 $u=x+\sigma\epsilon$。定义 $P$ 为实序列 2048 点 DFT 的双侧正交投影，保留频率绝对值在 0.25 至 9.75 Hz 的谱线。共 78 个实维度，排除直流和 10 Hz。用 $D$ 表示原 P1 去噪输出，校准后的三个等价表示为

$$
D_a(u)=D(u)-aPu,\qquad q_a=q-aPu/\sigma,\qquad s_a=s-aPu/\sigma^2.
$$

$D_a$ 仍返回完整波形。修正项是一个对称线性场，只去掉平均意义上沿低频观测方向的一部分残差。对原 Jacobian 的反对称部分没有直接修复作用。各尺度独立估计，不能推出同一先验在连续噪声尺度上的一致性。

在开发集上最小化 $\sum\|D_a(u)-x\|^2$，展开后得到唯一的最小二乘解

$$
a=\frac{\sum\langle D(u)-x,Pu\rangle}{\sum\|Pu\|^2}.
$$

若真实条件均值为 $D^*(u)$，任何可积输入函数与 $D^*(u)-x$ 正交。用 $Pu$ 作探针测到非零期望，说明在该数据分布上存在相关偏差。一个方向的矩接近零仍不能证明所有方向正确。新父上的检验量为

$$
c=\frac{E\langle D(u)-x,Pu\rangle}{78\sigma^2},\quad
g=\frac{E\|Pu\|^2}{78\sigma^2},\quad
c_a=c-ag,\quad R_a-R=-2ac+a^2g .
$$

这里 $R=E\|P(q+\epsilon)\|^2/78$ 含不可约噪声。因条件正交性，两个固定预测器的总体风险差等于其与真实 scaled Score 的均方误差差。有限面板只给出这个差的估计。测试集不重新估计 $a$。能量按双侧 Parseval 折算。分带波形 MSE 以整条记录的 2048 点为分母，可直接相加。白风险以各频带的实维度为分母。

## 采样和读出分开

设已知循环有色协方差 $K$，取 $t=\lambda_{\min}(K)$、$H=I-tK^{-1}$、$r=\exp(-0.5)$。所有谱运算按频点进行。使用冻结 P1 在总噪声标准差处给出的中心 $d_0$，初始化

$$z_0 = y+H(d_0-y)+\sqrt{tH}\xi_0.$$

每链计算 48 次白去噪预测，中间发生 47 次状态转移。

$$z_{i+1}=rz_i+(1-r)[y+H(D_b(z_i,\sqrt{t})-y)]+\sqrt{t(1-r^2)H}\xi_{i+1}.$$

$b$ 为零或冻结系数 $a$。两种漂移的初始状态逐值一致，随机流一致。对每条输入平均四链的第 25–48 次预测。只改读出时减去 $aP\bar z$，等价于逐状态先减再平均。漂移会改变后续非线性网络的输入，因而可能影响其他频段。读出单独修正不可能改变 10–220 Hz 有效力谱线。程序先验证带内复 FRF 差异，再共用辨识结果。矩阵 $H$ 带有频率权重，修正量不能直接当作原始有色观测的衰减比例。有限步链也不保证达到正确条件分布。

## 面板与评分

使用原[机械生成器](../mechanical.py)的全局尺度，4 秒、512 Hz、2048 点、4 ms 锤击，仿真加速度。四层依次为 1–2 模态、3–6 分离、3–6 近频、7–10 多模态。每层 32 父。测试父与本次开发父、前轮白噪声面板、有限混合几何模板和历史开发面板核验身份。相同结构可在不同噪声、谱和方法下重复评分。此处的分层混合权重不必等于网络历史训练分布。

主读出沿用[复 FRF 辨识器](../reader.py)及[固定评价程序](../frozen_audit_v1/modal.py)。10–220 Hz 内还要满足采集通带与激励线要求。±1 Hz 一对一匹配，强弱按单模态峰值是否超过最大单模态峰值的 20% 划分。近频双命中要求间距不超过 4 Hz 的相邻合格模态都被匹配。多报是未匹配极点的数量。复 FRF 误差为有效频线上的相对二范数，峰周取真频率 ±3 Hz 的并集，真值只用于评分。F1 逐记录计算后平均。

区间用 10000 次四层父结构配对重抽。父内先平均复本，再按需要等权平均两谱，始终使用同一组重抽索引。区间只描述冻结系数下测试父结构和噪声的抽样波动，不包含开发集系数估计、谱估计、训练种子或多重比较的校正。

## 归档与复现

在 GitHub Actions 的 Ubuntu 24.04 干净检出内按顺序执行。使用 Python 3.11、CPU torch 2.6.0、NumPy 2.2.6、SciPy 1.15.3 和 Matplotlib 3.10.3。各任务由工作流指定单线程、路径和依赖。在已归档的 main 上，任务会拒绝覆盖同名输出。完整重现应从独立检出或派生仓库的空实验输出目录开始，保留前序依赖和源脚本。只查结果无需重新计算。

1. [校准任务](https://github.com/soft-ice-cream/DENOISE/actions/runs/51278504107)在 [lowband.py](lowband.py) 中计算系数，先归档 [fit](artifacts/fit) 并冻结。训练参数不变。
2. [测试任务](https://github.com/soft-ice-cream/DENOISE/actions/runs/51279231831)调用 [simulate.py](simulate.py)。[white](artifacts/white) 保存白噪声输入、正向噪声抽样、原预测和逐父指标，另两组反向噪声取负。D00 到 L13 的三位标识依次表示谱、复本号 0–1、结构层号 0–3。例如 [D00](artifacts/D00) 的 waves.npz 包含真实响应 x、协方差谱 k、系数 alpha、原观测 raw、P1 及四个配对结果。chains.npz 保存初值和每链最后 24 次状态与白预测的均值。所有创新可从记录的种子再生。
3. [评分任务](https://github.com/soft-ice-cream/DENOISE/actions/runs/51280365922)的 16 个计算分组用 [evaluate.py](evaluate.py) 评分。以 [sD00](artifacts/sD00) 为例，records.csv 给逐观测指标，events.csv 给极点参数和真值链接，target 为 −1 表示多报，matches.csv 给新增和丢失的真模态。读出共享方见 reader_source。无需重新运行网络。
4. 首次发布在跨机器几何哈希逐位检查处停止。独立的[归档任务](https://github.com/soft-ice-cream/DENOISE/actions/runs/51281929577)读取上一步的原始 16 个评分分片，核对运行号、提交及文件哈希。保留两套几何哈希并检查相位不变量，详见[逐行比对](artifacts/summary/identity.csv)。没有重新模拟、去噪或辨识。现在的评分工作流也会调用已修订的汇总程序。
5. [aggregate.py](aggregate.py) 复核各分片，生成[逐父指标](artifacts/summary/parent.csv)、[分层表](artifacts/summary/strata.csv)、[命中变化](artifacts/summary/flips.csv)、[白噪声指标](artifacts/summary/white.csv)、[有色指标](artifacts/summary/main.csv)和[配对差](artifacts/summary/pairs.csv)。文件中 e_cal 为校准带，e_below 加上直流，e_low 为 10 至不足 20 Hz，e_body 为 20 至 220 Hz，e_top 为高于 220 Hz。e_valid_band 为 10–220 Hz 全部频点，复 FRF 还需满足有效力谱掩码。正负号按左侧方法减右侧方法。交互量为 (CC−CO)−(OC−OO)。

工作流文件见 [fit](../../../.github/workflows/audit-spectrum-lf1-fit.yml)、[test](../../../.github/workflows/audit-spectrum-lf1-test.yml)、[eval](../../../.github/workflows/audit-spectrum-lf1-eval.yml) 和 [仅归档原评分分片](../../../.github/workflows/audit-spectrum-lf1-archive.yml)。
