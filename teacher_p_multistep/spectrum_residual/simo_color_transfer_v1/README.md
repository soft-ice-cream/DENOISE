# 白噪声模型向有色振动噪声迁移

**低信噪比多测点验证已完成。** 512 个独立仿真结构上，已有 BS 在有色观测上的频率与振型联合 F1 为 79.63%，同尺度白模型为 77.95%。J 合并多个测点后波形改善，联合 F1 降至 76.78%，未入选。12 测点实测锤击上叠加扰动时，对经验维纳没有稳定优势。

[本轮主报告](VALIDATION_REPORT.md) · [最终决策](DECISION.md) · [主表](artifacts/confirmation/focus.csv) · [逐父结果](artifacts/confirmation/parents.csv) · [单图频响](artifacts/figures/GALLERY.md) · [检查点与 SHA-256](artifacts/training/checkpoints.csv)

![不同结构中的联合匹配与弱模态结果](artifacts/figures/paired.png)

## 结果复核与训练历史

早期的[开发对照](RESULTS_REPORT.md)、[当时的决策](DECISION_PHASE_A.md)与[推导](THEORY.md)仅作留档。原资源中断发生在独立核验前，后续已从主分支核验 10 个断点并完成所有预定验证。没有重训。


所有路径相对于本目录，协议均在相应计算之前提交。GitHub 执行环境为 Ubuntu 24.04、Python 3.11、PyTorch 2.6 CPU、NumPy 2.2.6、SciPy 1.15.3。每个工作流在干净检出执行快进拉取，分片任务上传产物，汇总任务只提交当前实验对应文件。已保存的路径有防覆盖检查。不要在原输出目录盲目重跑。

|内容|实现|可核验的文件|
|---|---|---|
|有色生成、白化、维纳、共识和四步对照|[dev.py](dev.py) · [methods.py](methods.py)|[S00 文件清单](artifacts/S00/OK.json) 至 [S15](artifacts/S15/OK.json)|
|复 FRF 和振型匹配|[crio.py](crio.py) · [joint.py](../p1_simo_validation_v1/joint.py)|[匹配记录示例](artifacts/S00/matched.csv)|
|分层统计和共同命中|[compare.py](compare.py)|[统计清单](artifacts/dev/OK.json) · [逐父汇总](artifacts/dev/parents.csv)|
|解析分布控制|[control.md](control.md) · [control.py](control.py)|[真值校验和数据摘要](artifacts/control/control.json) · [分解误差](artifacts/control/errors.csv)|
|白模型矩条件|[witness.md](witness.md) · [witness.py](witness.py)|[拟合结果](artifacts/white_check/coefficients.json)|
|输入、校正器与两次断点|[phaseB.md](phaseB.md) · [FIT.md](FIT.md) · [views.py](views.py) · [calibrator.py](calibrator.py)|[训练视图摘要](artifacts/provenance/views.csv) · [训练日志示例](artifacts/J/training.csv)|
|新输入的开发与独立确认|[panel.py](panel.py) · [choose.py](choose.py) · [confirm.py](confirm.py) · [test_summary.py](test_summary.py)|[确认协议](confirmation.md)，[确认结果](artifacts/confirmation/focus.csv)|

首页区间图由 `plots.py` 根据 `artifacts/confirmation/focus.csv` 生成。上轮历史 SVG 的数据来自 `artifacts/dev/paired.csv`。在副本内可用 `node make_chart.cjs` 生成同一 SVG。复现完整配对结构需从启动基准 `3843b2dc5518d2883358983c5123eb673fd2ec57` 的历史白噪声配对数据和测点缓存开始，沿用本目录的工作流和已冻结的输入种子。在另一个输出目录生成新分片，使用对应运行编号替换旧任务中的归档编号。新运行不会保证不同 CPU 上的输出逐位相同。


## 本次新增的对照

|问题|协议或脚本|数据|
|---|---|---|
|哪种新校正方法符合开发约束|[choose.py](choose.py)|[唯一选择](artifacts/selection/chosen.json)|
|512 父、3 种谱、2 档强度的比较|[confirmation.md](confirmation.md)|[主结果](artifacts/confirmation/primary.json) · [完整统计](artifacts/confirmation/statistics.csv)|
|空间形状和多报的代价|[plots.py](plots.py)|[增减明细](artifacts/figures/decomposition.csv) · [原始示例](artifacts/C00/examples.npz)|
|短底噪、线谱、相关、去峰|[stress.md](stress.md)|[汇总](artifacts/robustness/summary.csv) · [误报](artifacts/robustness/removed.csv)|
|测点相对幅相约束|[spatial.md](spatial.md)|[开发判定](artifacts/spatial_dev/frozen.json)|
|实测响应加噪|[lab_transfer.py](lab_transfer.py) · [band.md](band.md)|[全带定标](artifacts/lab/summary.csv) · [带内定标](artifacts/band/summary.csv)|
|基准重复性与统计复算|[checks.py](checks.py)|[原始重复性](artifacts/checks/baseline.json) · [总计数](artifacts/checks/totals.csv)|
|仿真带内功率复核|[matched.md](matched.md) · [输入精度重放](REPLAY.md)|[强度](artifacts/matched/levels.csv) · [统计](artifacts/matched/focus.csv)|

全部任务通过人工触发的标准 GitHub Actions 执行。新评估不需要重新训练。原始与补充试验的 SHA、步骤、分片和 GitHub 运行编号见[主报告](VALIDATION_REPORT.md)。分片的实际产物均已提交在本目录下，读取不依赖临时 Actions 工件。不要向含有已有结果的目录重复写入。