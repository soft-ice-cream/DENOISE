# V0 技术复验进度

V0b 和 V0c 的 ETH 本地部分已通过。Q/T/F 仍需由独立的 Ubuntu 任务复验。此提交没有启动 V1，不作科学裁决。

- [V0b 检查](flightcheck.json) 保留两种子及 14 法独立性检查，详见 [channel.json](results/channel.json)。
- [ETH 回放](results/eth_v0c.json) 逐项核对 310 行和 1,152 组区间端点，最大差分别为 0 与 0。逐根记账审计覆盖 43,416 个评分单元。
- 仅修正 [checks.py 第 219 行](checks.py#L219) 的邻居首行切片，保留其余断言和阈值。上次 [HOLD 异常](evidence/67e1a44b/HOLD.json) 已原样存档。
- 训练次数为 0。第三件未见实物持续封存。权重、历史归档和批准方案均保持原样。V2–V5 未启动。
