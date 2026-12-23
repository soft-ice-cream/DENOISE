# 白噪声 Score 的函数、导数、解析条件均值与采样误差

[结果报告](RESULTS_REPORT.md) · [结论](DECISION.md) · [冻结方案](PROTOCOL.md) · [数学说明](THEORY.md) · [汇总表和图](artifacts/summary)

## 复现

研究文件位于 DENOISE 主分支。冻结 [Teacher P](../../../teacher_p/README.md) 的 [C EMA 和两组物理头](../../../teacher_p/manifest.json)，前向含全部预条件和修正。模型的参数及缓冲指纹为 `63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f`。复用原[机械生成器](../mechanical.py)、[历史谱模板校验](../conditional_langevin_v2/frozen.py)与[傅里叶算子](../white_transfer_v1/transfer.py)。程序用 GitHub Actions，检出后先快进同步。Python 3.11、NumPy 2.2.6、SciPy 1.15.3、Matplotlib 3.10.3、PyTorch CPU 2.6.0，单线程，MATH 注意力。模型 eval、FP32，输入导数用自动微分，模拟、解析求解和统计用 FP64。白噪声生成在 FP64 完成，教师入口按原 API 取 FP32，解析参考和残差使用同一个舍入前观测，因此包含这一微小推理舍入影响。

| 步骤 | 代码 | 工作流 |
|---|---|---|
| 两组数据、导数与解析白参考 | [common.py](common.py)、[white.py](white.py) | [51274039890](https://github.com/soft-ice-cream/DENOISE/actions/runs/51274039890) |
| 同流路径和读出交换 | [chain.py](chain.py) | [51274756479](https://github.com/soft-ice-cream/DENOISE/actions/runs/51274756479) |
| 配对区间、统计和图 | [aggregate.py](aggregate.py) | [51275533741](https://github.com/soft-ice-cream/DENOISE/actions/runs/51275533741) |

首次[白噪声任务](https://github.com/soft-ice-cream/DENOISE/actions/runs/51273355751)在读取归档时失败，没有执行前向。原固定谱 NPZ 不含父编号。修复为先验证其 SHA-256 与关联的历史 outputs 来源一致，再从配套输出核对旧编号顺序。本轮只沿用这些文件的噪声尺度和谱形，未把旧记录混入新面板。工作流均拒绝覆盖已有结果。若要独立复验，请在独立副本中更改根目录 .github/workflows/audit-spectrum-ws1-{white,chain,summary}.yml 的本轮目录名，复制本轮源代码到同层空目录，按上表先后运行。

## 归档说明

- D、L、W、HF、COMB 单独作为目录名时标记白噪声标准差来源。示例为 [D 的父结构](artifacts/D/parents.json)、[白输入及三阶段输出](artifacts/D/continuous.npz)、[混合模板参数](artifacts/D/geometries.json)、[白混合波形、真值及责任概率](artifacts/D/mix.npz)、[父级函数统计](artifacts/D/white.csv)、[导数数据](artifacts/D/jacobian.csv)。每个 NPZ 的 y 与预测按第 1 对正、负，第 2 对正、负依次堆叠，每组 64 行。混合的第 i 行对应模板 i//4，分量 i//2。
- D0–D3 和 L0–L3 是有色输入分片，每片 16 条，数字表示结构层的零起算索引。示例为 [D0 的路径与条件均值](artifacts/D0/paths.npz)、[逐步诊断](artifacts/D0/trace.csv)、[误差](artifacts/D0/scores.csv)、[分解](artifacts/D0/decomposition.csv)。paths 保存初始状态及保留窗口的链均值，没有存全部轨迹状态。加噪和采样种子见 [D0 元信息](artifacts/D0/OK.json)。
- [整体校验与前向账本](artifacts/summary/OK.json)、[原机械律函数矩](artifacts/summary/physical.csv)、[输入导数](artifacts/summary/derivatives.csv)、[逐阶段风险差](artifacts/summary/stage_deltas.csv)、[解析混合白误差](artifacts/summary/mixture.csv)、[有色估计](artifacts/summary/colored.csv)、[路径配对差](artifacts/summary/effects.csv)、[含交叉项的分解](artifacts/summary/decomposition.csv)。每个分片清单记录 SHA-256。核验和汇总不用网络。