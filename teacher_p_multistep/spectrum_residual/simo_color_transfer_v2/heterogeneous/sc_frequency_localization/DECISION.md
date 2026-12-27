# 判定

自动判定为 `unresolved`。

判定依据是固定 128 Hz 频带上的 ST exclusive 与 Ws repeat 对比。只有同时满足正的 bootstrap 下置信界、至少 10 个 ST cluster 和至少 10 个 Ws cluster 的频带才会进入稳定信号分支。当前 43 个 contrast 行中没有满足这些条件的频带。

Mx、ST1 的 `[128,256)` 区间显示较大的正向点估计和正下置信界，但 ST cluster 数只有 2，因此保留为探索性线索。下一阶段应扩展独立 parent 或 cluster 覆盖，再按相同规则复核。
