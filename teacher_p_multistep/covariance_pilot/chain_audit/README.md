# 协方差开发批的稳定链审计

[结果与局限](run01/RESULTS_REPORT.md) · [上轮开发实验](../run01/RESULTS_REPORT.md)

在已有研究工作区运行，依赖上轮本机 run01/waves、FRF、parents.json、PRIMARY.csv、FLIPS.csv 和 CACHE_SHA.json 等缓存，以及原 SK2 模块。父目录需保留上轮 core.py 与 score.py。公开仓库的汇总表不能替代本机缓存。

从研究根目录用上轮 Python 环境依次运行 replay.py、explain.py、localize.py、summary.py。默认输出到 conv_cp_runs/teacher_p_sensor_covariance_pair_v1/chain_audit/run01。复现时在另一个研究副本运行，避免覆盖已有审计。输入文件只读。无需网络推理或优化器。图片中文字体使用 Microsoft YaHei。

- replay 对全部 10 dB 主比较记录运行原读出，只在本进程包裹 stable_chains 以收集实际传入的逐阶根。捕获的根与稳定链明细保留在本机 local 下。INPUTS.json 中各分片为文件名、波形档、评分档、导出 FRF 和本地重放档的 SHA-256。
- explain 对照 74 次匹配翻转。翻转码 10 表示原 P4 找到而 C 漏检，01 反之。F、D、R 代表自然频率、阻尼比和离散复留数。path_without 是真频率附近可能连续阶数的图诊断，不给出新报峰结果。
- COUNTERFACTUAL.csv 中 mask 的最低位、中间位、最高位分别控制 10–100、100–160、160–220 Hz 是否选用 C。0 为 P4，7 为 C。FLIP_BANDS.csv 的 bits 从左到右按 mask 0 到 7 排列。分界频点归入较高频段。BAND_EFFECTS 是六种替换顺序下每一带边际贡献的平均，方向为 C 减 P4。FRF_BUDGET 则以误差减少为正。
- localize 用同一复频响读出复核 10–20 Hz 的交换与精度敏感性。summary 核验分解闭合，汇总分层区间，绘图。所有结果只描述给定冻结开发样本。
