# 有色残差头的训练与交付

[执行记录](https://github.com/soft-ice-cream/DENOISE/actions/runs/51912292641) · [触发记录](artifacts/mgstats/gates.json) · [训练协议](TUNE_PROTOCOL.md) · [实现](mg_train.py) · [加载与评估](mg_extension.py)

[零训练筛查](P0_DIAGNOSIS.md)触发了唯一一次配对微调。修正头继续从各自原 512 步权重开始。在本次新增训练中，两个头的输入流完全相同，原权重不同。白域模型哈希 `63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f`，参数更新为 0。本轮没有训练单独的多测点 Score，也没有对实验拟合真极点标签。

## 断点清单

下列步数均为本次新优化器的增量。每个断点含 5,707 个参数、优化器状态、训练次序、下一项索引及 PyTorch 随机状态。全部在保存后用 CPU 严格重载并核对。原模型没有覆盖。四个文件和两份原始权重的哈希分别为

| 种子 | 步数 | 断点 | 重载 | 文件 SHA-256 |
| --- | ---: | ---: | ---: | ---: |
| 294101 | 256 | [Tune0/weights_0256.pt](artifacts/mgtrain/Tune0/weights_0256.pt) | 通过 | `05cafe5d1f006d94a531e45673fce54d07882efc6adb7a3d8650a7e78a54ad21` |
| 294102 | 256 | [Tune1/weights_0256.pt](artifacts/mgtrain/Tune1/weights_0256.pt) | 通过 | `ac9e1e6b24f1d64d1dcca5a027b25764470d16db2747974f99102d59909223d2` |
| 294101 | 512 | [Tune0/weights_0512.pt](artifacts/mgtrain/Tune0/weights_0512.pt) | 通过 | `05f521baf73da0d72d8571e1ab23c9fde976209b0f597994efb7b0ca38e7b56d` |
| 294102 | 512 | [Tune1/weights_0512.pt](artifacts/mgtrain/Tune1/weights_0512.pt) | 通过 | `ece5feb52ca3bfd75774fe7d787bb0c6315639086de60f1782978a9abd1dd8ba` |

| 分支 | 原始权重 | 源文件 SHA-256 |
| --- | ---: | ---: |
| Tune0 | [A0 第 512 步](../mc_fidelity/artifacts/mftrain/A0/weights_0512.pt) | `14e340d3a8c29b98cfd08624eafa432a9df08b48e42a803dbf677d37f47cce9e` |
| Tune1 | [A1 第 512 步](../mc_fidelity/artifacts/mftrain/A1/weights_0512.pt) | `76d4e4d1a0a1447124ce4a8203f20865177987e2cc7f4d432e2d9825f3e7149f` |

完整模型张量哈希、见过的投影行数、配对输入流哈希和检查点文件哈希见[断点账本](artifacts/mgtrain/checkpoints.csv)。正式比较固定取本次第 512 步。第 256 步仅作恢复与审核，没有按测试表现选用。

## 训练数据与目标

- 仍为仿真训练用的 32 组独立锤力和 256 个结构。新一轮按种子 296011 打乱，每结构两个条件，复用原锤击、噪声与谱形，第二次轮换标称条件。每种子共 512 个结构次。0、5 dB 各 128 个，10、20、30 dB 及 Probe30 各 64 个。没有使用 Q/T/F 评分记录调权。
- 每次取 4 个锤位、各 2 锤、两个噪声实现、每次 3 个响应方向的 4 组投影、正负符号成对，得到 384 行。每头共 196,608 行，输入流共享，只需 196,608 行冻结白模型前向。行之间相关，不能算作等量独立结构。
- [限幅特征](mg_head.py)只在有色头内部使用，保留白支路的原始输出。所有噪声条件均按同一损失训练，比较输出和同一空间投影的无噪信号，以内部标度 0.03 归一后求均方。AdamW 以 0.0003 固定步长、0 权重衰减、(0.9, 0.99) 动量、梯度范数上限 1 更新。各自从空状态开始，未继承旧优化器。
- Probe30 在每个条件仍有非零背景标定，输入本身不叠加该噪声。它让网络学习如何少改动干净波形。它与完全零噪声的恒等控制不同。部署时没有 Probe 标签。

## 优化记录

| 头 | 步数 | 平均损失 | 平均裁剪前梯度范数 | 裁剪比例 |
| --- | ---: | ---: | ---: | ---: |
| Tune0 | 1–256 | 0.13227 | 0.4370 | 12.11% |
| Tune0 | 257–512 | 0.12730 | 0.4009 | 11.72% |
| Tune1 | 1–256 | 0.13097 | 0.4023 | 12.50% |
| Tune1 | 257–512 | 0.12592 | 0.3781 | 12.50% |

![有色头训练记录](artifacts/mgread/training.png)

两半程中每个结构对应的条件发生变化，不能把两半平均损失的差额解释成配对泛化收益。[逐步损失](artifacts/mgtrain/trace.csv) · [训练输入](artifacts/mgtrain/stream.csv) · [逐条件](artifacts/mgtrain/loss_by_cell.csv)。

## 复用边界

加载时先以 [mg_io.py](mg_io.py) 核对清单，再调用 [new_heads](mg_extension.py) 和 [apply](mg_local.py)，保持零时滞白化、投影、正负符号奇对称、噪声谱输入、局部退避和白谱检验。必须给 apply 传入 soften 才得到本轮报告的 Tune，取两个头分别评分。不能省去合成步骤或把单独的头当作整网。用 Norm 保持相同特征、加载原权重，才能在同一推理条件下观察参数更新的贡献。没有放行时保留为研究对照。
