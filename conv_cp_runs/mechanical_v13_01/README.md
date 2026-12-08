# v13 原开发板与评分资料

原开发板包含 512 个父结构、3,072 条记录。采样率为 512 Hz，每条 2,048 点。观测和干净参考按 `id` 一一对应。`raw`、`clean`、`sigma` 使用与 v13 训练相同的归一化尺度。[路径、筛选条件及 SHA-256](development_manifest.json)

| 工程切片 | 选择条件 | 记录数 |
|---|---|---:|
| 近频开发板 | `snr == 10`、`group == "near"` | 384 |
| 单模态 | `snr == 10`、`group == "singleton"` | 256 |
| 常规分离模态 | `snr == 10`、`group == "separated"` | 256 |
| 前沿 SNR | `snr == 20`、`wave[:, :38]` | 1,024 |
| 纯噪声后缀 | 独立纯噪声档案的 `wave[:, 38:]` | 512 |

- [开发板观测和噪声标准差](../mechanical_v3_01/data/dev_observed.npz) · [干净参考、模态参数和逐条冲量](../mechanical_v3_01/data/dev_truth.npz) · [纯噪声档案](../mechanical_v2_01/historical/noise.npz)
- [原力谱 `ACQUISITION.npz`](../../route3_test_code/unconditional_score/experiments/mechanical_score_tail_coverage_dsm/acceleration_transfer/run01/ACQUISITION.npz) 包含单位力的复频谱 `unit_force_spectrum` 和保留 10–220 Hz 频点的掩码 `fri`。评分器结合每条记录的 `impulse` 换算力归一化复频响。
- [续训 5,000 步逐条结果](comparison/continuation/step_05000/by_id.csv) · [工程指标](comparison/continuation/step_05000/engineering.csv)
- [冷、热起点 24,000 步逐条结果](comparison/initialization/step_24000/by_id.csv) · [工程指标](comparison/initialization/step_24000/engineering.csv)

## 评分和前沿保护

冻结的 Route 3 拟合使用 10–220 Hz、0.25 Hz 间隔的复频响，遍历 2–24 的偶数阶数。源码记录了稳定极点筛选、模态匹配和残差回归设置。[冻结评分器](../mechanical_v2_01/program/v2_score.py) · [极点配置](../../route3_test_code/unconditional_score/diagnostics/pure_v2_modal_identification/modal.py) · [复频响辨识](../../route3_test_code/unconditional_score/experiments/mechanical_score_tail_coverage_dsm/acceleration_transfer/direct_frf_modal/solver.py)

原 v13 入口先经 `v7_evaluate.forecast` 调用 `student_prediction` 生成全长波形，对支持域外的 σ 回退到原始观测。随后评分器计算 `[:38]` 的 SNR，工程判据比较 20 dB 记录相对于 raw 的前沿 SNR。早期 v2 的 `PrefixProtected` 属于模型内部的硬保护路径。v13 Hot 的字典势梯度作用于全长波形，前沿条件通过评分和门控执行。[原 v13 入口](program/v13_evaluate.py) · [预测链路](../mechanical_v7_01/program/v7_evaluate.py) · [字典势](../mechanical_v7_01/program/v7_potential.py) · [工程端点](../mechanical_v3_01/program/v3_stats.py) · [v2 硬保护](../mechanical_v2_01/program/v2_model.py)

在仓库根目录运行以下命令可重评开发板波形。Python 环境需安装 NumPy 和 SciPy。预测 NPZ 提供 `id` 和形状为 `[记录数, 2048]` 的 `prediction`，可附带 `sigma` 以核对噪声尺度。全量开发板和按 ID 筛选的子集均可使用。命令输出逐条记录、模态、极点及评分核对信息。[便携评分入口](program/score_dev_archive.py) · [v13 Hot 权重及推理说明](https://github.com/soft-ice-cream/DENOISE/blob/28b355c7a7fdabfd06d1d78a256e3c7dcc5a3277/conv_cp_release/README.md)

```console
python conv_cp_runs/mechanical_v13_01/program/score_dev_archive.py predictions.npz --out dev-score --workers 4
```

## 独立确认板

原确认板的 8 个分片共含 5,888 个父结构、35,328 条波形。其中 2,048 条为 `snr == 10` 且 `group == "near"` 的近频确认记录。每片的观测与真值按 `id` 对齐，工程切片的筛选条件记录在清单中。[原始分片](data/confirm/) · [原封存清单](data/confirm/seal.json) · [工程评分汇总](comparison/confirm/engineering.csv)

原 `seal.json` 的 SHA-256 与工作区原件一致，文件中的路径保留生成时的工作区位置。在其他电脑上可用确认板清单的仓库相对路径定位分片，并核对 SHA-256。后续实验仍按 Stage 2 通过门控后使用确认板的流程执行。[分片路径和 SHA-256](confirmation_manifest.json)
