# 已知有色噪声条件下的去噪与模态辨识对照

[读结果](RESULTS_REPORT.md) · [看决策](DECISION.md) · [0A 预案](PROTOCOL.md) · [0B 预案](READER_PROTOCOL.md)

## 复算顺序与数据位置

本目录以 `cb00ad984c4477ef564d298b3d849f417d967ea6` 为历史起点。所有计算在 GitHub Actions 完成。每个批次使用稀疏干净检出，执行 `git pull --ff-only origin main`。结果目录存在时作业会拒绝覆盖。分析已有数据时直接取下表的归档，无需重复推理。仓库内工作流以 `audit-spectrum-gpr1-` 开头。

|作业|作用与入口|可核对的结果|
|---|---|---|
|[gp](https://github.com/soft-ice-cream/DENOISE/actions/runs/51326547502)|[gp.py](gp.py) 分两谱和四次载荷运行，固定随机流，前四次嵌套于八次|AD0–AD3、AL0–AL3 各自的 [预测示例](artifacts/AD0/predictions.npz) 和 [输入及计算哈希](artifacts/AD0/OK.json)|
|[anchor](https://github.com/soft-ice-cream/DENOISE/actions/runs/51328039937)|[anchor.py](anchor.py) 逐条核算 MSE、解析距离和原始方法指标，检查输入及预测哈希|[完整结果](artifacts/anchor)、[主判定](artifacts/anchor/brief.json)|
|[neg](https://github.com/soft-ice-cream/DENOISE/actions/runs/51327408309)|[negative.py](negative.py) 构造补充去模态校准记录|[D 谱](artifacts/ND)、[L 谱](artifacts/NL)|
|[poles](https://github.com/soft-ice-cream/DENOISE/actions/runs/51327740095)|[extract.py](extract.py) 调用 [sub.py](sub.py) 处理冻结的 2,048 对输入，原始读出始终保留。每内核八块|[候选链示例](artifacts/BH10/chains.jsonl.gz)、[内核和解析测试](artifacts/BH10/OK.json)|
|[modal](https://github.com/soft-ice-cream/DENOISE/actions/runs/51329259546)|[compare_reader.py](compare_reader.py) 汇总，并在校准端先锁定阈值，再计算留出得分|[汇总](artifacts/modal)、[父结构划分](artifacts/modal/split.csv)、[校准路径](artifacts/modal/threshold_path.csv)|
|[span](https://github.com/soft-ice-cream/DENOISE/actions/runs/51329837683)|[span.py](span.py) 用同一训练矩阵与历史预测分解误差|[逐条数据](artifacts/span/by_record.csv)|
|[coverage](https://github.com/soft-ice-cream/DENOISE/actions/runs/51331063909)|[attrition.py](attrition.py) 只使用候选缓存核算触发前覆盖|[覆盖明细](artifacts/coverage/records.csv)|

最后两项均为事后解释，不参与门槛或模型选择。覆盖核算首次运行时原档以噪声谱为外循环，父结构连续性断言阻止了错误重抽。修复仅对汇总行排序，核对每父 D0、D1、L0、L1 四条齐全后重算。主结果保持原样。统计工具见 [shared.py](shared.py)。

## 复核与重放

- A 的源为 [WET1](../white_error_transfer_v1/artifacts)。每条以谱、rep、i 关联相应 D0 至 L3 的 waves.npz，x 为干净响应，oracle 为条件均值，raw 为有色观测，k 为循环协方差的实 FFT 特征值。新预测键名同 records.csv 的 arm。AS、BS 在汇总中平均了三组得分，未对三套波形先平均。频线的噪声模型假设已知，未估计实测噪声协方差。
- B 的源为 [FF1](../frequency_fusion_confirmation_v1/artifacts)。按父编号、谱 D/L、复本 0/1、波形 P1/F 关联。候选 BH、BS 前缀分别对应 Haswell 与 Sandybridge，后两位为结构层与分块，BHN 和 BSN 为去峰校准。scores.csv 内 core 表示内核，rule 表示辨识方法，H 在两列中含义不同。targets 是真实命中索引集合，供评分使用。
- 范围限定为 Ubuntu 24.04、Python 3.11、NumPy 2.2.6、SciPy 1.15.3 的冻结运行环境。依赖安装命令及随机数使用顺序按对应工作流和脚本。各目录的 OK.json 记录产物 SHA-256、关联输入或脚本校验信息。教师张量摘要为 `63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f`，训练集 verified.npy 文件 SHA-256 为 `3cb31c4fd378bc11e0ef35295b42ae925cac40c780676e504b7cd8ab6105458d`。
- 如需复算统计，应在独立 GitHub Actions 检出使用新的输出目录，保留上述分块，按各工作流的 PYTHONPATH 和环境变量执行统计脚本。完整重放需使用未占用的输出路径，并将两个汇总工作流的下载 run-id 指向对应的新矩阵作业。旧的运行编号只标识本次执行，归档结果已提交到仓库。
- 0A 调用白网络 9,216 个样本等价前向，含中心、两秩、两种噪声设置和嵌套抽样。0B 的 512 父不做神经网络前向，补充去峰阴性控制使用 64 × (1 + 4 × 48) = 12,352 个样本等价前向。合计 21,568，训练更新为零。未修改旧权重、旧结果或验收标志。
