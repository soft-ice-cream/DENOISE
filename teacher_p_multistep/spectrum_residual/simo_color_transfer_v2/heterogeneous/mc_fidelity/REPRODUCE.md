# 复现与逐项核对

分支和数据约定见 [PROTOCOL.md](PROTOCOL.md)，推导见 [THEORY.md](THEORY.md)。此目录只增补诊断。保存的权重供审计，未覆盖白模型、旧有色头、工程默认项或验收标记。

## 调用接口

[单锤推理实现](mfmodel.py)使用已有白教师链的第一个时间域输出 C，后续阶段不传回新头。接口只接收一起采集的响应以及添加噪声互谱。对三通道或十二通道，y 的形状为通道数乘 2048，K 的形状为 1025 乘通道数乘通道数，按正交实 FFT 对应的双边功率，Hermitian 正定，直流和 Nyquist 为实数。K 可以是频率相关的复矩阵。训练时只经静态白化与方向边缘谱使用 K；联合维纳逐频使用整个 K，获得的信息相同，使用方式不同。

在下列 Actions 运行环境，已按 [评估工作流](../../../../../.github/workflows/audit-spectrum-simoc2-mfbench.yml) 设置 PYTHONPATH，工作目录为本目录。

```python
from mfmodel import frozen, infer
from mfbench import load_models

net, old_heads = frozen()
heads = load_models()
# jobs contains only (y, K) tuples. Measurements in one call must have equal channel counts.
predictions, signed_teacher_rows = infer(net, old_heads, heads, [(y, K)])
for name in ["raw", "Wjoint", "MC", "CC", "M", "A0", "A1", "B0", "B1"]:
    x_hat = predictions[name][0]
```

每进程加载一次冻结教师；内部固定线程。模型先按平均零时滞协方差白化，再用一个单位基、三个固定正交基投影。每个方向区分正负号，按 0.03 内部标准差处理。头的输入含归一化原响应、白估计、两者之差的复频谱及幅值、对数方向功率、频率坐标、对数尺度和原连续门。三路卷积输出形成频谱残差增益和复偏置。白谱门恰为零。两符号差除以二，各方向逆旋转后平均，除 0.03 得原始单位响应。实际估计器用单锤；锤力、真结构、另一锤和另一份加噪都不进入该函数。

M_W、CC_W、A0_W 等后缀方法是盲读出的混合诊断。它们仅使用前缀模型提名的极点，读出换成 Wjoint 的 H1 和 LSFD。不存在与后缀方法同名的新去噪波形。表内 wave、frf 指读出源的波形和 H1。A、B 汇总对每个种子的评分取平均，未做两模型输出集成。

## 可重复链路

GitHub Actions 标准 Linux CPU，Python 3.11、PyTorch 2.6.0 CPU、NumPy 2.2.6、SciPy 1.15.3、Pandas 2.2.3，线程和指令集约束写入工作流。各任务干净检出后先执行 git pull --ff-only origin main 并核验 SHA。所有提交只包含本实验目录、对应的工作流或项目导航。结果按实验代次拒绝覆盖。

| 执行环节 | 留存依据 | 复核重点 |
| --- | --- | --- |
| mfpre | [标定值](artifacts/mfpre/calibration.json) · [算子控制](artifacts/mfpre/controls.json) · [16 父来源](artifacts/mfpre/sources.json) | 原求解器、手算伴随、两组中心差分、白谱、带宽扰动及互谱上界 |
| mftrain | [断点索引](artifacts/mftrain/checkpoints.csv) · [训练来源](artifacts/mftrain/cache.json) · [运行账本](artifacts/mftrain/OK.json) | 逐步缓存身份与 A/B 同起点、每轮恰好访问每父一次、八个断点含参数、AdamW 状态、完整顺序、步数、随机状态 |
| mfcheck | [原始波形读出对照](artifacts/mfcheck/raw_only.json) | 分别核验三种输入上原始信号与历史 pLSCF 读出，不把同一原始信号填在不同槽位的控制算成训练结果 |
| mfbench | [驱动脚本](mfbench.py) · [盲评与分解](mfscore.py) | T 桁架、F 框架、SL/SR 历史仿真各半、DEV 开发、Q0 至 Q5 新仿真，独立分片并核验所有输出 |
| mfstats | [汇总](mfstats.py) · [冻结端点梯度](mfendcheck.py) · [图](mfplot.py) | 哈希、步数与优化器回读、父级闭合、力来源区间、门槛，每种子均保留 |

1. 查询任意运行的精确父提交和编号用该目录的 source.txt，成功输出 SHA-256 清单为 OK.json，工作流编排见仓库根目录的 .github/workflows/audit-spectrum-simoc2-mf*.yml。代码按成功提交冻结。只读重算统计时可在临时 Actions 工作树把输出改到空目录，已发布的清单和标定文件保持只读。重跑整套流程需在独立实验分支或独立目录中修改工作流的输出位置、运行号和前序产物引用，禁止覆盖生产分支的封存输出。
2. 标定前 16 父的内存缓存仅通过 Actions 临时产物传递。过期后可从 mfmodel.make_cache(0,16) 原样再生，进程只需清空本次新工作树的临时缓存，检查来源、每个数组哈希及前序标定；不得替换评价谱、抽取新父或选择新权重。归档的训练缓存索引不包含传感器原始实物数据。完整新仿真由代码、来源整数和种子恢复。
3. 结构种子 [277101,group,cell]，力种子 [294001,group]，谱种子 [294002,uid,drive,hit]，扰动种子 [294003,uid,drive,hit,batch_id]，其中 O/V 为 0/1。训练顺序种子 [294005,seed]，校核方向 294004，来源重采样 294011。每个来源固定 8 个结构，频率、阻尼和空间振型由 [结构与力学求解器](../timing/known_system.py) 确定。训练随机连续谱并不意味着覆盖所有正定互谱。D/L 是原传感器模板随离散频格迁移，未将不同采样率的相同频格解释为实测同一物理频率。
4. 实物由[原档案提取器](../cc_readout/paired_sources.py)重新提取，并验证原生记录、力、噪声与输入身份。历史 O/V 仅重放。实物指标是与同一布置原生记录或原生留锤结果的相符程度，不能声称绝对精确。外部数据将来若不可访问，已保存的统计仍能独立读取，禁止另换实物冒充重现。

## 指标口径

- 每个分片的 inputs0…3.csv.gz 是逐锤身份、功率和输出频谱哈希；systems 为父与力来源；poles 为盲提名；modes 每行对应一个参照阶；scores 是每次留锤汇总；geometry 将相同参考键的 O/V 关联。压缩 CSV 可用 pandas.read_csv 直接读取。频率均为 Hz，阻尼比是无量纲量。主仿真使用完整复物理真值，另外列出同窗结果。弱阶定义只在可知参照真值的仿真使用。
- 固定极点下，令 $e_b$ 为复响应误差除参考 Frobenius 范数，参考单位向量为 $q$，$u_b=\Re\langle q,e_b\rangle$。$E=(\|e_O\|^2+\|e_V\|^2)/2$，$C=\Re\langle e_O,e_V\rangle$，$S=\|e_O-e_V\|^2/2$。$C_{\parallel}=u_Ou_V$，$S_{\parallel}=(u_O-u_V)^2/2$，其余使用正交误差，方向保留为 $1+(u_O+u_V)/2$。两个重复的内积只在独立同分布条件下期望等于偏差平方，可以为负。复平方误差、方向保留、峰高和真峰命中不能互换。
- 频率偏差及阻尼相对误差仅在配频项，df 为绝对 Hz，dz 为阻尼比差乘 100，df_rel 和 dz_rel 为绝对相对误差。残量幅用留数矩阵最大奇异值。amp 和 cpx 在参照阻尼频率计算共轭对的幅差及复矩阵相对 L2。后缀 1 对漏项填 1；相对误差可大于 1，因此漏项分数不能单独用来选模型。完整误报数 false 包含未配对和配到后 MAC 未达标两类。weak_recall 按总真弱阶数加权，near_both 按含密集对的父取均值。
- forecast 使用两锤拟合的有理频响乘第三锤实测力谱，相对该锤未额外加噪的响应频谱算带内 L2。wave_nmse 用整窗时域误差能量除以参照能量，frf 为双锤 H1 相对原生或无噪 H1 的复 L2，modal_frf 为盲重构频响的同项。三个口径不要混用。
- 逐次联合 F1 满足 $2J/(P+R)=2N_{\rm paired}/(P+R)-2N_{\rm MAC<0.80}/(P+R)$。表 f1_identity 先逐条算分再汇总，避免平均分母错误。未配对时用稳定链历史追溯未提名、短链、代表偏移、合并或指派落败。仅替换 LSFD 的方法复用同一提名。
