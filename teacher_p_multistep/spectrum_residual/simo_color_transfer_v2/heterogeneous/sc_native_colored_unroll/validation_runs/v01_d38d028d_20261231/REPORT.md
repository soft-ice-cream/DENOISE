# V0c 历史回放在 LOH 对账处停机

**HOLD · V1 未启动。** [Run 52968759314](https://github.com/soft-ice-cream/DENOISE/actions/runs/52968759314) 的 14 个基线分片、基线汇总和 14 个批宽对照分片均已通过。首个失败发生在 [reduce](https://github.com/soft-ice-cream/DENOISE/actions/runs/52968759314/job/164007236388)，检查历史 5 dB 主表的 `loh_err` 时中止。此前的 V0b 单行隔离问题已复验通过。

## 1　哪一行触发停机

[原始回执](results/qtf_status.json) 指向 [qtf_v0.py 第 336 行](qtf_v0.py#L336) 发起的主表比较和 [第 287 行](qtf_v0.py#L287) 的断言。失败键为框架 F、X 谱、5 dB、L4、gate=3、`B2-TimeOnly+EB+Protect-s0`。该行有 96 个评分单元。LOH 为相对预测误差，以下各值使用原单位。

| 核对项 | 数值 |
|---|---:|
| [原 EB 归档](../../eb_calib/results/eb_5db.csv) | 0.4613589241255109 |
| 本轮回放 | 0.4613603830935988 |
| 回放减归档 | +0.000001458968087897361 |
| 本轮汇总脚本的绝对差要求 | < 0.00000001 |
| 最大差与检查界值之比 | 145.90 倍 |

[批准细则](../../validation_plan_20261231/METHODS.md) 在同平台双精度连续统计复核中建议绝对差小于 10⁻⁸。本次新增的汇总脚本也把这个值用作 Q/T/F 历史连续指标的硬检查。Wsingle 与 SC-MC 的 18 项 F1 基线复现另按严格小于 0.05 pp 检查，已经通过。两个界值的单位和用途不同。

此记录只证明最大 LOH 偏差超出了这项实现检查。当前没有逐折证据将偏差归因给批宽、运行环境、浮点归约或某个极点。失败方法是原有逐行的 EB+Protect s0。新增的仅 Protect 批宽 8 与批宽 1 对照是独立问题。没有调整阈值、重新运行失败环节或启动 V1。

## 2　执行进度

| 环节 | 状态 | 核验范围 |
|---|---|---|
| V0a | 沿用通过记录 | [输入清单](run_manifest.json) 核过 979 个不重复仓库输入、2 份下载和 64 份 Phase 1 文件 |
| V0b 修复 | 通过 | [第 219 行](checks.py#L219) 仅补上 `altered[k][:1]`，逆置换保留整批比较。此前 [V0b 异常](evidence/67e1a44b/HOLD.json) 已逐字节归档 |
| V0b 两种子、14 法 | 通过 | [通道数值表](results/channel.json) 中，14 法单行、换邻居及逆置换误差均为 0。两种子的合成与实测最大尺度误差为 5.338×10⁻⁷，奇对称和跨行输入梯度误差均为 0 |
| V0b 历史批宽 | 通过 | 旧接口有 8 个可比输出。B01、B11 两种子及 Raw、Wsingle 的最大差为 0。SC-Tune 两种子最大相对差为 4.8872×10⁻⁸。其他 6 法无旧输出，已纳入 14 法隔离测试 |
| V0b 角色、并行和缓存 | 通过 | [完整检查](flightcheck.json) 覆盖 32 组分锤、改变参考或留出、串并行及重排恢复、缺片、重复、错键和版本错误。13 个非 Raw 双锤请求全部被拒绝 |
| V0c ETH | 通过 | [输入回放](results/noise_replay.json) 包含九锤组的重叠事件核对。[评分回放](results/eth_v0c.json) 中 310 行与 1,152 组区间端点的最大差均为 0。43,416 个评分单元共 294,446 个配频项，开关逐根记账后身份差异为 0。详见 [逐项对账表](results/eth_alignment.csv) |
| V0c Q/T/F | 汇总失败 | 基线 18/18 通过，14 个批宽分片全部通过。未发布最终批宽与门禁翻转表，不能推断翻转为 0。超限行总数和基线精确最大差未写入失败回执 |
| Gate V1.0 与 V1 | 未启动 | 0 / 4,480 份四锤参考，V1 累计 0 / 31,360 次 pLSCF，额外固定根 LSFD 为 0。未生成 primary.csv，四行科学判据均未评估 |

## 3　停机和证据边界

[回执任务](https://github.com/soft-ice-cream/DENOISE/actions/runs/52968759314/job/164007719937) 已通过 [fae20e1a](https://github.com/soft-ice-cream/DENOISE/commit/fae20e1a6bc6b3ad77ea3927ce28429e16b19823) 写入失败记录。其末尾复核要求 `passed=true`，失败回执使任务也以失败结束。首错仍是前一阶段的 LOH 对账。

V0b 的 16 次 pLSCF 技术试算和 ETH 旧流程的 23,468 次 pLSCF 均单独记账。未训练、未修改权重、历史归档或批准协议。第三件未见实物持续封存，V2–V5 未启动。原始文件和计算缓存均在 Git 工作树外。已准备的后续脚本留在仓库外，没有执行正式 V1 计算。

[HOLD.json](HOLD.json) 保存首错和上下文。[decision.json](decision.json) 仅登记技术停机与未执行的四项比较。[SEAL.json](SEAL.json) 覆盖本轮已交付代码、轻量结果和工作流。清单与回执中的 `stages` 表示授权范围，实际进度以 `executed_stages` 为准。

相对 `67e1a44b`，已有源文件仅修改 `checks.py` 的一行。为执行此前未实现的历史回放，我另行新增了 [legacy.py](legacy.py)、[exposures.py](exposures.py)、[qtf_v0.py](qtf_v0.py)、[qtf_receipt.py](qtf_receipt.py) 和 [V0c 工作流](https://github.com/soft-ice-cream/DENOISE/blob/3e8867f011898b3928310c836f8509d842a8eb08/.github/workflows/v01-d38d028d.yml)。这些新增文件超出了单行修复本身。

复核优先级为先保留本次分片，核查同一失败键的 96 个评分单元、输入及输出摘要、H₁ 和配频身份，再判断差异首次出现在哪一步。需要单独审定跨运行 LOH 对账条件。当前没有获准更改阈值或放行 V1。
