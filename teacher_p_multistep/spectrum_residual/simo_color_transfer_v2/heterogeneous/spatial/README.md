# 多测点幅相与四参考模态辨识

[结果与原因](RESULTS_REPORT.md) · [识别器数值问题](NUMERICAL_AUDIT.md) · [决策和限制](DECISION.md) · [全量运行清单](RUNS.md) · [独立分图](artifacts/vecplot/GALLERY.md)

![仿真和实测两种比较](artifacts/vecplot/overview.png)

| 问题 | 入口 |
|:---|:---|
| 保留测点方向能否稳定改善 | [原方案](DESIGN.md)、[梁板](artifacts/vecarrays/averages.csv)、[桁架](artifacts/vectruss/main.csv) |
| 同一极点还是随机丢失 | [复查口径](REPEAT_DESIGN.md)、[逐目标](artifacts/vecrepeat/reference_grid.csv)、[频率与振型分解](artifacts/vectruss/main_factors.csv) |
| 为何重放有微小差别 | [独立协议](TIE_DESIGN.md)、[缩放结果](artifacts/vecstable/robustness.csv)、[新噪声与双侧规则](artifacts/vecstable/f1.csv) |
| 需要哪些数据 | [主结果文件 SHA-256](artifacts/vecclose/ledger.csv)、[运行号与代码提交](artifacts/vecclose/runs.csv)、[验证](artifacts/vecclose/audit.json) |
| 最小独立接口 | [显式并列 pLSCF](stable_ties.py)、[调用说明](NUMERICAL_AUDIT.md)、[原谱修正推理入口](../README.md) |
