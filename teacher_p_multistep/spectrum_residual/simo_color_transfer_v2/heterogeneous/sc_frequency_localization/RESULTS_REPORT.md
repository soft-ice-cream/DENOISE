# 固定频带 Probe30 结果报告

## 运行和交付

本轮使用 GitHub Actions 工作流 `audit-spectrum-simoc2-fl.yml` 的 `release` 阶段完成。运行编号为 `52094320211`，远端发布提交为 `05d95bb592606e75d3841eb86165867aabb5ba4a`。结果由 [SEAL.json](./SEAL.json) 固定文件哈希、代码哈希和输入约束。

## 数据审计

审计覆盖 Mx、X、R 三种 spectrum，Probe30、L16、gate 3、archive 0，并按 O/V batch 绑定 scores 行。每个端点都通过 pole 数量、extra 数量和 unmatched 数量检查。重复根总数为 624。ST0 与 ST1 的 Ws 排他性合计为 36，ST common 为 382，Ws repeat 为 206。

## 频率定位汇总

频带使用 `[0,128)` 到 `[3968,4096]` 的固定 128 Hz 划分。每个重复根记录中点频率、两端点漂移、truth 距离、raw 距离和 Ws 全体候选的最近距离。bootstrap 使用固定种子 `298021`、4000 次重采样，重采样单位为 12 个 cluster。

contrast 表共有 43 行。有效 bootstrap 样本数范围为 3559 到 3999。探索性最强的正向区间是 Mx、ST1 的 `[128,256)`，delta 约为 0.432，区间约为 `[0.279,0.531]`，但该区间只有 2 个 ST cluster，未达到决策所需的至少 10 个 ST cluster 和 10 个 Ws cluster。满足稳健性门槛的频带没有出现正的下置信界，因此自动分支为 `unresolved`。

## 解释边界

本轮结果支持继续做受限的重复性审计，不支持宣称已经发现稳定的频率定位带。下一步应优先增加独立 parent 或 cluster 覆盖，并保持同一固定频带和 bootstrap 规则。当前结果不能用于训练结论、教师更新或第三对象推断。
