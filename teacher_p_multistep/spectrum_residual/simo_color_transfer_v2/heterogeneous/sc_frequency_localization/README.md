# SIMO Probe30 频率定位

本目录记录固定频带的 Probe30 重复根审计。研究目标是比较 ST0、ST1 与 Ws 重复根在频率轴上的分布，并用固定 128 Hz 频带、真值距离、raw 距离、端点漂移和 Ws 邻近度检查频率定位是否具有可重复性。

## 最终状态

- GitHub Actions release 运行 [52094320211](https://github.com/soft-ice-cream/DENOISE/actions/runs/52094320211) 已成功。
- 结果发布提交为 `05d95bb592606e75d3841eb86165867aabb5ba4a`。
- 封存清单位于 [SEAL.json](./SEAL.json)，源代码提交为 `4e7b5592a11cd2aff0a70b18d9e813bb3ed18881`。
- 共审计 624 个重复根，包含 ST_common 382、ST_exclusive 36 和 Ws_repeat 206。
- 固定频带宽度为 128 Hz，频点使用两端点中点，漂移使用两端点绝对差。
- 结论分支为 `unresolved`。当前证据不足以把某一频带升级为稳定的 ST 频率定位信号。

## 结果文件

- [roots.csv.gz](./results/roots.csv.gz) 保存重复根及距离、漂移、分箱字段。
- [candidates.csv.gz](./results/candidates.csv.gz) 保存端点候选根。
- [contrast.csv](./results/contrast.csv) 保存 ST exclusive 与 Ws repeat 的 cluster bootstrap 对比。
- [band_stats.csv](./results/band_stats.csv)、[truth_bin_stats.csv](./results/truth_bin_stats.csv)、[raw_bin_stats.csv](./results/raw_bin_stats.csv) 和 [drift_bin_stats.csv](./results/drift_bin_stats.csv) 保存分层汇总。
- [loo.csv](./results/loo.csv) 保存逐 cluster 留一检查。
- [near_ws.csv](./results/near_ws.csv) 保存 Ws 邻近度检查。
- [decision.json](./results/decision.json) 保存自动判定。

计算在 GitHub Actions 中完成，没有训练、教师更新、forward 重算或第三对象解封。`SEAL.json` 中这些字段均为零。
