# 低信噪比多测点有色噪声迁移 · 第 1 轮

本阶段的目标是让已经训练的白噪声去噪器在有色传感器噪声下，继续为多测点模态分析保留有用信息。**已有实测对照和新校正器训练已完成，新校正器未在新结构上评分。** 目前 GitHub Actions 未能启动归档后的独立检查。

[完整报告与数据](RESULTS_REPORT.md)　[决策](DECISION.md)　[数学推导](THEORY.md)　[主表](artifacts/dev/paired.csv)　[权重清单和 SHA-256](artifacts/provenance/checkpoints.csv)

![5 dB 开发对照](figures/paired.svg)

## 已有结果的复核入口

所有路径相对于本目录，协议均在相应计算之前提交。GitHub 执行环境为 Ubuntu 24.04、Python 3.11、PyTorch 2.6 CPU、NumPy 2.2.6、SciPy 1.15.3。每个工作流在干净检出执行快进拉取，分片任务上传产物，汇总任务只提交当前实验对应文件。已保存的路径有防覆盖检查。不要在原输出目录盲目重跑。

|内容|实现|可核验的文件|
|---|---|---|
|有色生成、白化、维纳、共识和四步对照|[dev.py](dev.py) · [methods.py](methods.py)|[S00 文件清单](artifacts/S00/OK.json) 至 [S15](artifacts/S15/OK.json)|
|复 FRF 和振型匹配|[crio.py](crio.py) · [joint.py](../p1_simo_validation_v1/joint.py)|[匹配记录示例](artifacts/S00/matched.csv)|
|分层统计和共同命中|[compare.py](compare.py)|[统计清单](artifacts/dev/OK.json) · [逐父汇总](artifacts/dev/parents.csv)|
|解析分布控制|[control.md](control.md) · [control.py](control.py)|[真值校验和数据摘要](artifacts/control/control.json) · [分解误差](artifacts/control/errors.csv)|
|白模型矩条件|[witness.md](witness.md) · [witness.py](witness.py)|[拟合结果](artifacts/white_check/coefficients.json)|
|输入、校正器与两次断点|[phaseB.md](phaseB.md) · [FIT.md](FIT.md) · [views.py](views.py) · [calibrator.py](calibrator.py)|[训练视图摘要](artifacts/provenance/views.csv) · [训练日志示例](artifacts/J/training.csv)|
|新输入的开发与独立确认|[panel.py](panel.py) · [choose.py](choose.py) · [confirm.py](confirm.py) · [test_summary.py](test_summary.py)|[确认协议](confirmation.md)，尚无测试结果|

图中数值来自 `artifacts/dev/paired.csv`。在副本内可用 `node make_chart.cjs` 生成同一 SVG。复现完整配对结构需从启动基准 `3843b2dc5518d2883358983c5123eb673fd2ec57` 的历史白噪声配对数据和测点缓存开始，沿用本目录的工作流和已冻结的输入种子。在另一个输出目录生成新分片，使用对应运行编号替换旧任务中的归档编号。新运行不会保证不同 CPU 上的输出逐位相同。

## 下一次执行只需验证

历史训练输入和输出包已分别核对压缩包和包内文件哈希。权重、清单及训练观测标识已直接存入主分支。后续核验读取这些文件，无须重新训练。下列步骤均为手动入口，无定时任务和收费设置变更。资源受限时不要循环重试。

1. [weights](../../../.github/workflows/audit-spectrum-simoc1-weights.yml) 调用 [reconcile.py](reconcile.py) 核对五组各两个断点、输入顺序、优化器槽和原始先验哈希，再发布 training 清单。原训练脚本内已验证可重载，此步用于独立检出后的复核。
2. [select](../../../.github/workflows/audit-spectrum-simoc1-select.yml) 计算 8 个分片，共 256 个新父结构。全部成功后用其运行编号作为 [decision](../../../.github/workflows/audit-spectrum-simoc1-decision.yml) 的 source_run 参数，保存唯一选择，不能读取确认集后再选。
3. [confirm](../../../.github/workflows/audit-spectrum-simoc1-confirm.yml) 对独立的 16 个分片进行配对。全部成功后用其编号作为 [report](../../../.github/workflows/audit-spectrum-simoc1-report.yml) 的 source_run 参数。检查主终点、分层表、共同命中及白噪声正交性差值，并注明对未见噪声谱的验证仍需单独进行。

控制变量、适用边界及解释以 [RESULTS_REPORT.md](RESULTS_REPORT.md) 为准。