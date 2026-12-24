# 补充核对的复现记录

[首轮配平运行](https://github.com/soft-ice-cream/DENOISE/actions/runs/51491506942) 5 个分片完成，M00、M02、M03 在网络预测前因重建身份检查停止。未使用失败分片的任何评分，也没有整体重跑。

[独立输入重放](https://github.com/soft-ice-cream/DENOISE/actions/runs/51492053837)在同一标准运行器上对比 NumPy 原生指令选择与禁用 AVX512 系列特性的路径。使用原机械生成脚本和原随机流。默认路径可匹配 12 个完整分片的几何摘要，其余 4 个分片 C00、C02、C03、C07 可由第二种路径逐位复现。默认路径与原档案的 512 个结构中有 23 个几何摘要不同，其中 3 个还影响 FP32 波形摘要。阻尼频率最大差为 5.12×10⁻¹³ Hz。这说明浮点调度足以产生这种差异。无法由这些数字推定原运行器的具体 CPU 型号。

- [原生摘要](artifacts/replay/native.json)和[逐父核对](artifacts/replay/native.csv)
- [禁用相应指令的摘要](artifacts/replay/generic.json)和[逐父核对](artifacts/replay/generic.csv)
- [输入重放代码](replay_check.py)和[归档摘要](artifacts/replay/OK.json)

只允许原结构哈希、各数值字段、首测点、所有测点干净波形和 6 个原加噪输入摘要全部一致的重放路径。两种路径只用于定位并恢复输入。在全部重放证据中，每个分片只有一种路径同时符合这些条件。没有按去噪指标选路径。

[恢复入口](matched_recovery.py)只对中断的三个分片从精确缓存恢复输入，并调用未修改的 [matched.py](matched.py)。原五个完整分片直接使用。对应运行号见各自 source.txt。合并脚本通过归档摘要和统计口径复核，所有结果仅作为冻结模型的补充敏感性分析。