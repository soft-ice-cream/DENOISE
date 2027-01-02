# 执行、统计及停机规则

[总方案](PLAN.md) · [机器可读设计](protocol.json) · [预算明细](design/workload.csv)

## 本轮已做的设计复核

设计只读既有表、协议和已授权派生缓存。离线包在本文所在目录执行以下两条命令即可复核设计，无需网络、Torch、权重、MAT 文件和原始测量。

```sh
python -B design.py
python -B -m unittest -v test_design
```

在仓库内还可执行 `python -B design.py --repo`，对照 [上游清单](design/source_locks.json) 重新生成预选表和预算，校验文本按 UTF-8、LF 统一后的 SHA-256。只有修订方案时才用 `--write`。不要以 Python 的优化模式运行检查。

可选 `python -B check_cache.py <缓存父目录>` 对 V1 与 V2b 的派生分片作原字节校验。父目录下应有 v01_d38d028d_20261231 和 v2b_7efd3f78_20270101。结果与[缓存检查回执](cache_receipt.json)对照。本文的索引和派生文件来自历史运行，历史缓存通过不表示本轮运行通过。V5a、模型、ETH 原始文件和新增独立背景均需在将来的对应入口另验。

## G0　获准执行后按阶段准入

1. 使用独立检出，记录冻结方案提交及主分支起点。新运行路径为 `validation_runs/ema_supplement_<方案短SHA>_<日期>/`，每个 E 单独建目录。全部旧目录只读。禁止直接重启旧总调度脚本，其结果路径和截止时间属于历史任务。允许直接调用既有纯函数及只读适配器。新代码只能写新运行目录和仓库外独立缓存。
2. 先核对 [总封存](https://github.com/soft-ice-cream/DENOISE/blob/c93262d4043c42194875ba091adba1be5f1e5c1b/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/validation_runs/v5c_closeout_20270101/MASTER_SEAL.json)、对应阶段及 [ETH](https://github.com/soft-ice-cream/DENOISE/blob/c93262d4043c42194875ba091adba1be5f1e5c1b/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/eth_multi_sensor/ETH_MULTI_SENSOR_SEAL.json) 清单、模型和代码 SHA-256。依据 [数据白名单](https://github.com/soft-ice-cream/DENOISE/blob/c93262d4043c42194875ba091adba1be5f1e5c1b/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/eth_multi_sensor/results/data_manifest.json)仅验健康态 Phase 1 的 32 组及同名说明，单锤用前八锤。V5a 使用登记的解析开发母体。不得全盘搜索试件。禁止访问第三件实物、其他状态或未授权结构。
3. 固定 Python、NumPy、SciPy、PyWavelets、PyTorch 和 BLAS 版本、CPU 与线程，默认每进程单线程，禁用梯度与权重更新。记录运行环境、源码哈希、协议、种子、输入键、可用内存和临时目录。开发、正文、验证、回放四类调用分别记账。
4. 新方法执行合成数值验收。按行验证替换邻居、固定宽度隔离、逆置换和并行顺序差为 0，单行与批次相对误差 <10⁻⁶。随机性使用固定行内规则，重排不可改变结果。B11 复用已封存的奇对称、零谱、γ=0 直通和跨行梯度检查。He 服从[专门规则](HE_STSA.md)。DWT 和 SVD 检验奇对称误差 <10⁻⁸，尺度 −3.7、0.001、1000 下相对误差 <10⁻⁵。能量为零时用最大绝对差，SVD 门限相切夹具另报秩变化。输入的负谱、非有限数、维度错误和锤力全零须显式拒绝。
5. 对参考、留出和无关候选分别作置换干预。留出变化只能改变 LOH，参考变化不得改变候选输出和拟合。逐片验证一次写入、相同环境重放和重复键、缺片、错键、版本不符的拒绝路径。先在合成夹具完成故障注入，真实首片计入预算，完整通过后直接复用。

**算时。** 开发验收另记账。首个正式分片的冷启动、读写、单通道处理、H₁、辨识、两门评分和汇总分段计时。记录设备、精度、并发数、峰值内存与探针缓存命中。后续从正式分片直接给中位数和第 95 百分位。历史模型未在相同环境复测时并列出处，不据异机秒数计算加速比。计入静置、估谱和补锤所需资源后才讨论现场效率。

## ETH 固定口径

- 使用 [冻结 D431](https://github.com/soft-ice-cream/DENOISE/blob/c93262d4043c42194875ba091adba1be5f1e5c1b/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/validation_plan_20261231/METHODS.md)，只保留相同组、事件、轴向和物理通道的组合。16 布置 × 两方向。每 Test 70 个参考子集、280 折，每折 6 个嵌套比较。每个输入版本有 53,760 条边，每个四实现条件有 215,040 条。独立推断单位仍为 **16 个布置**。每个方法只按唯一候选键拟合。
- 六路响应分别从 t₀ 前四点开始取 2,048 点，采样 100 Hz，未加窗送入去噪器。估谱只用本通道背景。H5 为异构有色 5 dB，使用 2026123101–04。W5 与 H10 分别为白噪声 5 dB、异构有色 10 dB，共用 2027010101–04 的基础抽样键。H5 与后两者独立。实际生成顺序、归一化和四段 L4 必须调用冻结 [V1](https://github.com/soft-ice-cream/DENOISE/blob/c93262d4043c42194875ba091adba1be5f1e5c1b/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/validation_runs/v01_d38d028d_20261231/exposures.py) 与 [V2b](https://github.com/soft-ice-cream/DENOISE/blob/c93262d4043c42194875ba091adba1be5f1e5c1b/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/validation_runs/v2b_7efd3f78_20270101/v2fit.py) 对应实现并核对哈希。原生用首锤前 Welch，不暗示无噪真值。
- 对处理后的响应及原锤力同步施加 exp20，α=ln(10)/20.48 s⁻¹。正交 FFT，0.8–20 Hz。H₁ 复用 [eth_ref_check](https://github.com/soft-ice-cream/DENOISE/blob/c93262d4043c42194875ba091adba1be5f1e5c1b/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/eth_multi_sensor/eth_ref_check.py) 的互谱平均和防零规则。pLSCF 阶数 8 至 40 步长 2，续接 0.048828125 Hz，配频 0.09765625 Hz。去偏、去重、LSFD、配频和 [eth_score](https://github.com/soft-ice-cream/DENOISE/blob/c93262d4043c42194875ba091adba1be5f1e5c1b/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/eth_multi_sensor/eth_score.py) 保持原口径。主参考 R4_short 为 2,048 点 exp20，R4_long 为 8,192 点矩形窗。gate 3 主指标，gate 4 和完整四主阶子集只作诊断。两门均对 gate 3 参考。换参考时自由极点 LOH 要逐字节相同。
- 按一对一配频后 MAC ≥0.8 定义 J。未配频预测根 U 与配频后拒判分开。预测数=J+U+拒判。F1 以 100×2J/(参考数+预测数) 计。候选无根且参考非空时 F1=0，记录实际失败。两侧均空或不可定义项保留缺失标志。整组空参考为技术异常。LOH 为拟合 FRF 相对独立原生留锤 FRF 的归一化复误差，越小越好。原生组的同锤差只能叫改动量。

## 配对统计与结论

按[原统计程序](https://github.com/soft-ice-cream/DENOISE/blob/c93262d4043c42194875ba091adba1be5f1e5c1b/teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/validation_runs/v2b_7efd3f78_20270101/v2reduce.py)的层级，先对同一折六条边等权，再对 280 折、同 Test 的实现、同布置两方向及 16 布置依次等权。估计差值只用成对有效项，逐层公开支持和原因。主比较必须有全部 16 布置及预定暴露，缺一即暂停该比较。次要的逐阶或分层项若支持不足只作描述。参考机会汇总率与布置均值分开标注。

以 `numpy.random.default_rng(298021).integers(0,16,(4000,16),dtype=np.int64)` 取同一张索引表，按布置编号排序。每次抽整个布置的全部方向和工况。E3、E4a 独立按其自身激励簇或配对簇抽，不能同 ETH 合并。逐项区间取 2.5% 和 97.5% 分位。E1 与 E5b 各有独立问题和预设校正族，不声称跨五项整体控制。

对每个同时区间族，设点差 dⱼ，重抽差 d*ᵦⱼ，sⱼ 为重抽差标准差（ddof=1）。逐次取 maxⱼ |d*ᵦⱼ−dⱼ|/sⱼ，95% 分位为 c。报 dⱼ ± c sⱼ。统一使用线性分位插值。若 s=0 则公开退化、只报点值与范围，不把退化项用作通过证据。E3 按其协议处理稀有事件。相对 LOH 百分数是均值比的派生描述，裁决使用算术差。不得挑选有利种子、二级门限、合格参考折或置信区间。

## 停机、复核与交付

- **技术失败。** 哈希、角色、算法不变量、预算、形状、复算或调用计数不符时写 `HOLD.json`。记录阶段、分片键、期望、实得、最差行、环境和已消耗次数，停止依赖任务。缓存变更不得静默重新拟合。归档对账时离散身份和计数必须一致，同环境连续值要求绝对差 <10⁻⁸。历史 V0c 跨 CPU 例外仅限原 QTF 对账，不移植到新实验。
- **结果不利。** 如实记录漏阶、零命中、幅相受损、无效口径和置信区间跨零。性能不佳不触发删臂、补锤、改阈值或回训。E4 数据不符合要求标记 WAIT_DATA，不阻断已独立获准的其余实验。
- **轻量交付。** 每项提交 `flightcheck.json`、输入清册、调用台账、布置或母体级充分统计量、主表与区间、失败清单、`decision.json`、`REPORT.md`、`SEAL.json`，附冻结参数及所需源码。以 Git 提交和 SHA-256 绑定数据及缓存身份，清单不自哈希。原始波形、逐根大分片、探针和缓存均在 Git 外。逐项登记 training=0、model_updates=0、strict_single_channel=true、third_specimen_sealed=true、third_specimen_accessed=false。
- **将来的复算。** Ubuntu 独立检出按锁定版本重算轻量统计量、配对区间、图源和总预算，真实波形不上传。审核通过后仅向 main 提交该阶段轻量交付，核验远端，给出固定提交链接。本设计不触发工作流。
