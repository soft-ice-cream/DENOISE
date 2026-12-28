# B2 执行登记与 M0 验收边界

本轮以用户两阶段指令为准。下附原始方案 b2.md，参数预算和命名按本轮指令修订。M0 完成后等待人工验收。未授权 3,000 步探针、25,000 步训练、消融结论或第三件实物启封。

- 仅运行种子 0 的 10 个共享合成批次，每批 16 条。B2-Base 和 B2-Full（原 AntiPole）各更新 10 次。两个模型使用同样的四层结构，预算各 150k–400k，默认 outZ。FiLM 用偶对称的频域增益，时间卷积的正负分支在共享线性读出前相减。软维纳初始系数取 1。
- 合成器使用无量纲阻尼模态叠加、有限半正弦或脉冲激励。按批次分层保证白谱占 25%、快慢衰减各半。信噪比一半在 0–15 dB 均匀抽取，另一半在 2–8 dB 加密。合成与新增模型、损失的 FFT 使用正交归一化，冻结评分链保留原有数值定义。
- 烟测采用 FP32、固定学习率 0.0003、梯度裁剪 1、EMA 0.999。时域 L1 加 MSE，128、512、2048 点复谱及对数幅值损失权重 0.5。非共振区误差能量和相邻三点均落在背景区的功率二阶差分绝对值构成 ripple，Base 权重 0，Full 权重 0.05。后两项系数为 M0 实现选值，未按实物调参。
- Windows 下直接执行 train.py，不使用编译模式。性能记录包括首次运行，报告统计第 2–10 步中位数，数据合成另计。显存为同进程两臂共存时的 PyTorch 峰值已分配量。保留两份仅供 M0 复核的 EMA 快照，均不得作为下一阶段起点。
- 在 Actions 上运行 eval_ema.py。复用 sc_sigma_decouple_probe/runtime.py 的 backend 和 run_probe.py 的 observe、evaluate，沿用原双基线分支。仅以 Wsingle 的 gate 3 三谱最大偏差严格小于 0.05 pp 为对齐门槛。SC-MC 和 gate 4 保留作诊断。只回放基线，不评估烟测权重。
- verify.py 校验本机烟测与 Actions 实测证据，生成 M0 报告和哈希清单。独立 verify 从远端重检。所有通过只表示 M0 可以交给用户验收。

---

# 路线 B2 执行方案：`sc_native_colored_unroll`（原生单通道有色物理展开底座）

**立项依据**：`sc_sigma_decouple_probe` Stage 1（`cpu-52273549260`，桁架 `T`，36 折，双基线复现误差 $< 10^{-10}\ \text{pp}$）已证实：冻结白噪声扩散先验 `net._control` 搭配零训练解析 $S_{nn}(f)$ 解耦无法通过 Stage 1 闸门（有色谱最佳 `DC_W_outX` 仅 $35.65\%$，落后 `Wsingle` $-5.14\ \text{pp}$，且在白谱 `T W` 跌至 $34.55\%$）。同时，该实验明确揭示了 3 个核心机理靶点：
1. **未白化冷启动失配**：纯白噪声先验会把有色噪声的带限隆起误判为结构共振峰；
2. **`L4` 有限安静窗估计方差**：`Wsingle` 暖启动引入的 `L4` 谱估计起伏会被未见过此类残差的白先验放大为假极点；
3. **3 阶假极点挤垮 LSFD**：`DC_W_outX` 在 `T Mx` 的 `gate=4` 上高达 $50.63\%$（反超 `Wsingle` $+6.42\ \text{pp}$），但在 `gate=3` 下因多出大量稳定长度为 3 的假极点（`unmatched` 从 $1.28$ 暴涨至 $3.97$），通过 LSFD 共线性把真模态振型挤出 `MAC >= 0.8`。

**本轮目标**：从头设计并训练一个**原生内嵌精确 $S_{nn}(f)$ 物理层、全频段尺度无关、对 `L4` 估计方差免疫且显式抑制 3 阶假极点**的紧凑单通道展开去噪底座，在 `Q / T / F` 的 5 dB 主战场（`W / Mx / X`，`gate=3`）全面反超 `Wsingle`，为启封第三件盲测实物奠定基础。

---

## 0. 不可逾越的科研与防泄露红线（Agent 必须严格遵守）

1. **严格单通道**：模型推理仅接收单测点含噪波形 $y \in \mathbb{R}^{2048}$ 与同一测点安静段估计的单路噪声自谱 $\hat{S}_{nn}(f) \in \mathbb{R}^{1025}_{\ge 0}$（正交 `rfft(..., norm="ortho")` 口径），严禁读取其他测点波形或跨通道互谱。
2. **严格零测试谱泄露**：训练集噪声**严禁**使用测试集 `Mx`、`X`、`R` 的真实噪声谱型或实测背景噪声片段，仅允许使用下文定义的**正交基础谱元随机混合**。
3. **严格零实物泄露**：训练集干净信号**仅允许**由纯物理模态叠加生成器合成，严禁包含任何 `T`、`F` 或第三件实物的实测波形；第三件实物继续封存，本轮严禁触碰。
4. **主指标与主谱铁律**：所有路线判定**严格仅使用 `gate=3` 且 `spectrum in ['W', 'Mx', 'X']`**；`gate=4` 仅作为独立诊断列输出，`R` 仅作 `appendix_R` 压力附录，严禁混入主均值。
5. **评测闭环冻结**：所有验证与最终评测必须直接复用 `sc_joint_ema/bench.py` 的确定性加噪、`L4` 安静窗估计与冻结 `pLSCF + LSFD` 管线，并继续通过 `Wsingle` 复现对齐断言（$< 0.05\ \text{pp}$）。

---

## 1. Phase 0：零泄露合成数据与 `L4` 在线谱估计管线

为避免 `Teacher P` 的“4 s 网格硬编码”与“仅见过白噪声”两大缺陷，训练集在无量纲采样索引 $n \in \{0, \dots, 2047\}$ 上在线合成：

### 1.1 干净锤击响应合成（覆盖短窗 `T` 与长窗 `Q/F`）
* 复用物理模态叠加生成器（含有限脉宽半正弦/脉冲起振前沿、随机微触发抖动与宽范围阻尼比），按以下无量纲特征分布随机采样：
  * 模态阶数 $M \in [1, 12]$（覆盖稀疏单/双峰与密集近频双峰）；
  * 无量纲归一化频率 $f_{\text{norm}} \in [0.015, 0.46]$（全频段通用，不再锁死 `slice(40, 881)`）；
  * **双尺度衰减覆盖**：50% 样本为快速衰减/短窗形态（对应 0.25 s 桁架 `T` 的高阻尼/快截断特性），50% 样本为慢速衰减/长窗形态（对应 4 s 框架 `F` 与仿真 `Q`）。

### 1.2 零泄露正交基础谱元混训（覆盖任意 $\Sigma_n$）
每条训练样本独立随机抽取一种或多种正交基础谱元，构造解析目标噪声谱 $S_{nn}^{\text{true}}(f)$：
1. **白谱（White）**：平坦谱（占比 25%，确保白噪声主场不退化）；
2. **幂律斜率谱（$1/f^\alpha$）**：$\alpha \in [-1.5, +1.5]$，覆盖粉红/红噪与紫/蓝噪；
3. **低阶对数平滑谱（Log-Smooth）**：$\log S_{nn}(f) = \sum_{m=1}^{6} a_m \cos(\pi m f / f_{\text{nyq}})$，平滑随机起伏（动态范围 $10\text{–}30\ \text{dB}$）；
4. **随机宽/窄带隆起与陷波（Band-Bump / Notch）**：在随机频段叠加 1–3 个高斯型谱隆起或陷波（与信号共振峰位置独立），专门训练网络“借助 $\hat{S}_{nn}(f)$ 识别噪声隆起、不将其误判为结构模态”。

信噪比均匀覆盖 $\text{SNR} \in [0, 15]\ \text{dB}$（重点加密 $[2, 8]\ \text{dB}$ 区间）。

### 1.3 关键设计：现场 `L4` 有限安静窗谱估计（免疫估计方差）
* **严禁直接把 $S_{nn}^{\text{true}}(f)$ 喂给网络**。
* 每条训练样本必须按 $S_{nn}^{\text{true}}(f)$ 独立生成 $L=4$ 段长度为 2048 的纯噪声安静窗，调用与 `mc_quiet/qe_core.py` 完全一致的正交 `rfft` 周期图平均函数，现场算出带真实有限样本方差的 $\hat{S}_{nn}^{(L4)}(f)$ 作为网络输入。

---

## 2. Phase 1：原生有色物理展开网络架构（`NativeColoredUnrollNet`）

采用轻量、可微的 **$K=4$ 层物理算法展开架构**（总参数量控制在 `1.5M–3M` 级别，适配单卡本地 GPU 快速迭代与低延迟推理）：

### 2.1 输入静态尺度归一化（与量纲完全无关）
对每条样本，按 `norm="ortho"` 口径下的有效噪声标准差做静态归一化：
$$\sigma_{\text{eff}} = \sqrt{\operatorname{median}\!\left(\hat{S}_{nn}^{(L4)}(f)\right) + 10^{-30}}, \qquad \tilde{y} = \frac{y}{\sigma_{\text{eff}}}, \qquad \tilde{S}_{nn}(f) = \frac{\hat{S}_{nn}^{(L4)}(f)}{\sigma_{\text{eff}}^2}$$
在此无量纲域中，噪声中位功率恒为 $1.0$，彻底杜绝实物 `T`/`F` 与仿真 `Q` 之间的幅值量纲冲突；最终网络输出乘回 $\sigma_{\text{eff}}$ 还原至物理口径。

### 2.2 $K=4$ 层交替展开结构（内嵌解析 $S_{nn}(f)$ 算子）
初始化 $\tilde{z}^{(0)}$ 为带温和防除零保护的**可微软维纳准白化估计**（避免冷启动把强有色隆起直接送入卷积层）：
$$\tilde{Z}^{(0)}(f) = \frac{\max(|\tilde{Y}(f)|^2 - \gamma_0 \tilde{S}_{nn}(f),\, 0)}{|\tilde{Y}(f)|^2 + \varepsilon} \tilde{Y}(f)$$
随后执行 $k = 0, 1, 2, 3$ 四层展开（每层参数独立或轻度共享）：
1. **知噪双域先验残差块 $\mathcal{P}_{\theta_k}$**：
   * **时域分支**：轻量多尺度扩张 1D 卷积 U-Net / ConvNeXt 块，输入 $\tilde{z}^{(k)}$ 以及经逆变换得到的**准白化残差** $\mathcal{F}_{\text{ortho}}^{-1}\!\left(\frac{\tilde{Y}(f) - \tilde{Z}^{(k)}(f)}{\sqrt{\tilde{S}_{nn}(f) + \varepsilon}}\right)$（让卷积核一眼看穿当前残差在哪个频段还留着有色噪声）；
   * **频域条件调制（FiLM）**：将 $\log(\tilde{S}_{nn}(f) + 10^{-6})$ 与当前信噪比特征经轻量 1D 频域卷积映射到频域通道，对特征图做逐频点幅值门控；
   * **强制奇对称输出**：
     $$\tilde{x}^{(k)} = \frac{1}{2}\Big(\mathcal{P}_{\theta_k}(\tilde{z}^{(k)}, \tilde{y}, \tilde{S}_{nn}) - \mathcal{P}_{\theta_k}(-\tilde{z}^{(k)}, -\tilde{y}, \tilde{S}_{nn})\Big)$$
     从结构上消除直流偏置与非对称谐波伪影。
2. **可微解析 $S_{nn}(f)$ 数据一致性层（DC Layer）**：
   $$\tilde{Z}^{(k+1)}(f) = \frac{\lambda_k\, \tilde{Y}(f) + \tilde{S}_{nn}(f)\, \tilde{X}^{(k)}(f)}{\lambda_k + \tilde{S}_{nn}(f) + 10^{-8}}, \qquad \tilde{z}^{(k+1)} = \mathcal{F}_{\text{ortho}}^{-1}\!\left(\tilde{Z}^{(k+1)}\right)$$
   其中 $\lambda_k = \operatorname{softplus}(\alpha_k) > 0$ 为每层可学习的标量平衡权重。
3. **最终输出**：取最后一层先验或 DC 端点（预登记 `outZ` 为主，消融对比 `outX`）。

---

## 3. Phase 2：直击 3 阶假极点的复合损失函数

为解决“MSE 训出来的网络把非共振区雕琢出规整波纹、诱发 pLSCF 3 阶假极点”的核心痛点，总损失函数定义为：
$$\mathcal{L} = \mathcal{L}_{\text{time}} + w_{\text{freq}}\,\mathcal{L}_{\text{freq}} + w_{\text{anti}}\,\mathcal{L}_{\text{anti-pole}}$$

1. **时域保真损失 $\mathcal{L}_{\text{time}}$**：无量纲域的 L1 + L2 混合损失，保护冲击起振前沿与整体波形能量。
2. **多尺度复频域损失 $\mathcal{L}_{\text{freq}}$**：正交 FFT 复谱的实部/虚部误差 + 对数幅值误差，确保弱阶共振峰的幅值与相位精度（pLSCF 极度依赖相位连续性）。
3. **反假极点平坦度/白度正则 $\mathcal{L}_{\text{anti-pole}}$（核心创新点）**：
   * 在训练期利用已知的干净信号谱 $|S(f)|^2$ 定义**非共振背景掩码** $M_{\text{bg}}(f) = \mathbb{I}\!\left(|S(f)|^2 < 0.05\, S_{nn}^{\text{true}}(f)\right)$；
   * 设预测误差频谱为 $E(f) = \hat{X}(f) - S(f)$，在非共振背景区 $M_{\text{bg}}(f)$ 上施加两项联合约束：
     * **能量压制**：惩罚 $M_{\text{bg}}(f)\cdot |E(f)|^2$，压低非共振区残留幅值；
     * **窄带波纹惩罚（抑假峰）**：惩罚非共振区残差功率谱的局部峰值突出度（或频域二阶差分/一阶平滑峰度），防止网络在纯噪声底上残留带阻尼极点形态的窄带凸起。

---

## 4. Phase 3：极简受控实验矩阵与单卡 GPU 训练协议

严格控制实验预算，仅跑 **2 个预登记配置**（均使用相同随机种子、相同在线数据流与相同训练步数，直接在本地 GPU Runner 上执行）：

| 模型 ID | 架构与数据 | 损失函数 | 验证目的 |
|---|---|---|---|
| **`B2_Base`** | `NativeColoredUnrollNet`（$K=4$，内嵌 $S_{nn}$ DC + `L4` 在线谱估计） | $\mathcal{L}_{\text{time}} + w_{\text{freq}}\mathcal{L}_{\text{freq}}$ | 检验原生有色展开底座 + `L4` 免疫能否先在有色桁架与白谱上全面翻身 |
| **`B2_AntiPole`** | 同 `B2_Base` | $\mathcal{L}_{\text{time}} + w_{\text{freq}}\mathcal{L}_{\text{freq}} + w_{\text{anti}}\mathcal{L}_{\text{anti-pole}}$ | 检验反假极点正则能否显著压低 `gate=3` `unmatched`、释放 `gate=4` 已展现的高 F1 潜力 |

**训练与早停规范**：
* 优化器：`AdamW`（`lr=3e-4`，余弦退火至 `1e-5`，梯度裁剪 `1.0`），使用 EMA 权重（decay `0.999`）做推理；
* **严禁用 `T`/`F` 实物做早停选点**：验证早停仅使用独立的合成验证集（含白谱与正交有色谱的波形/复谱指标及合成 pLSCF 代理指标），每 `10k` 步保存里程碑断点；训练结束后再一次性送入 `Q / T / F` 冻结评测管线。

---

## 5. Phase 4：目录结构、脚本与验收标准

在仓库下新建独立目录：
`teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll/`

```text
sc_native_colored_unroll/
├── PLAN.md                  # 本方案文档（提交冻结）
├── synth_data.py            # Phase 0：零泄露模态叠加 + 正交谱元 + L4 在线估计器
├── model.py                 # Phase 1：NativeColoredUnrollNet（K=4 展开 + 奇对称 + DC 层）
├── losses.py                # Phase 2：时域/复频域 + 反假极点正则损失
├── train.py                 # Phase 3：单卡 GPU 训练脚本（输出权重、训练日志与 SHA-256）
├── eval_ema.py              # 复用 sc_joint_ema/bench.py 在 Q/T/F（5 dB）上跑冻结 pLSCF+LSFD
├── audit.py                 # 生成 method_ledger.csv、delta_summary.csv、decision.json
├── verify.py                # 独立防回归校验与 SEAL.json 生成
└── results/
    ├── train_summary.json
    ├── method_ledger.csv    # 必含 gate=3 与 gate=4 严格分列
    ├── delta_summary.csv
    └── decision.json
```

### B2 成功交付与启封第三件实物的硬性门槛（严格仅看 `gate=3` 与 `W / Mx / X`）
1. **双基线对齐**：同次运行中 `Wsingle` 复现偏差 $< 0.05\ \text{pp}$；
2. **桁架 `T` 全面翻身**：`T` 的有色谱均值（`Mx, X`）**超过 `Wsingle`（$40.79\%$）**，且白谱 `T W` **不低于 `Wsingle`（$39.86\%$）**；
3. **跨面板无退化**：`Q`（`W, Mx, X` 均值）与 `F`（`W, Mx, X` 均值）均**不低于 `Wsingle`**；
4. **假极点受控**：`T` 与 `Q` 上的 `unmatched` 均值不超过 `Wsingle` $+ 0.30$；
5. **合规封存**：通过通道 A Workflow 运行，轻量结果与最终权重 SHA-256 全部通过 `verify.py` 校验。

**达标后动作**：正式冻结 B2 权重，启封完全未见的**第三件实物**做一次性盲测验证。
