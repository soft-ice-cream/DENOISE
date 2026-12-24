# 分开的多测点频响图

每行对应同一条信号的同一份扰动，点击误差数值查看单独图片，噪声、参考、各方法均为独立图片。每条记录内共用纵轴范围，纵轴为各传感器 FRF 幅值的均方根，避免相位抵消。纵轴对数刻度。图中频率间隙保留，不连接缺失频线。表内为复数 FRF 相对误差，先比较各路复数再取范数，并非屏幕上两条幅值曲线的距离。

参考分别为仿真真值和同一锤叠加人工噪声之前的记录。实测跨锤 H1 参照另列。W 表示白噪声，D 和 L 表示水滴和大传感器的谱模板。例子来自方案事前指定位置。原时域及频域数据见 [仿真](../C00/examples.npz)、[实测](../ippt/examples.npz)、[全路复频响](complex_frf.npz)和[文件索引](index.csv)。复频响数组按测点、频率排列，频率由每个样例的 frequency 数组给出，force_spectrum 是对应选中频点的复力谱。

## 274102-1-008

sim1 · 2 路同步响应 · 841 条受力支持的频线。

[干净仿真](frf/sim1_clean.png)

|谱与带内 SNR|raw|U|BS|CE4|Wiener|Wjoint|WB|S|
|---|---|---|---|---|---|---|---|---|
|W · 0 dB|[1.153](frf/sim1_W0_raw.png)|[0.119](frf/sim1_W0_U.png)|[0.119](frf/sim1_W0_BS.png)|[0.119](frf/sim1_W0_CE4.png)|[0.279](frf/sim1_W0_Wiener.png)|[0.345](frf/sim1_W0_Wjoint.png)|[0.183](frf/sim1_W0_WB.png)|[0.111](frf/sim1_W0_S.png)|
|W · 5 dB|[0.664](frf/sim1_W5_raw.png)|[0.086](frf/sim1_W5_U.png)|[0.086](frf/sim1_W5_BS.png)|[0.086](frf/sim1_W5_CE4.png)|[0.203](frf/sim1_W5_Wiener.png)|[0.240](frf/sim1_W5_Wjoint.png)|[0.146](frf/sim1_W5_WB.png)|[0.088](frf/sim1_W5_S.png)|
|D · 0 dB|[0.971](frf/sim1_D0_raw.png)|[0.244](frf/sim1_D0_U.png)|[0.138](frf/sim1_D0_BS.png)|[0.165](frf/sim1_D0_CE4.png)|[0.239](frf/sim1_D0_Wiener.png)|[0.293](frf/sim1_D0_Wjoint.png)|[0.175](frf/sim1_D0_WB.png)|[0.120](frf/sim1_D0_S.png)|
|D · 5 dB|[0.565](frf/sim1_D5_raw.png)|[0.147](frf/sim1_D5_U.png)|[0.095](frf/sim1_D5_BS.png)|[0.109](frf/sim1_D5_CE4.png)|[0.180](frf/sim1_D5_Wiener.png)|[0.208](frf/sim1_D5_Wjoint.png)|[0.138](frf/sim1_D5_WB.png)|[0.093](frf/sim1_D5_S.png)|
|L · 0 dB|[0.985](frf/sim1_L0_raw.png)|[0.255](frf/sim1_L0_U.png)|[0.143](frf/sim1_L0_BS.png)|[0.165](frf/sim1_L0_CE4.png)|[0.235](frf/sim1_L0_Wiener.png)|[0.290](frf/sim1_L0_Wjoint.png)|[0.167](frf/sim1_L0_WB.png)|[0.123](frf/sim1_L0_S.png)|
|L · 5 dB|[0.573](frf/sim1_L5_raw.png)|[0.152](frf/sim1_L5_U.png)|[0.095](frf/sim1_L5_BS.png)|[0.109](frf/sim1_L5_CE4.png)|[0.176](frf/sim1_L5_Wiener.png)|[0.203](frf/sim1_L5_Wjoint.png)|[0.133](frf/sim1_L5_WB.png)|[0.092](frf/sim1_L5_S.png)|

## 274102-2-000

sim2 · 3 路同步响应 · 841 条受力支持的频线。

[干净仿真](frf/sim2_clean.png)

|谱与带内 SNR|raw|U|BS|CE4|Wiener|Wjoint|WB|S|
|---|---|---|---|---|---|---|---|---|
|W · 0 dB|[1.112](frf/sim2_W0_raw.png)|[0.173](frf/sim2_W0_U.png)|[0.173](frf/sim2_W0_BS.png)|[0.173](frf/sim2_W0_CE4.png)|[0.378](frf/sim2_W0_Wiener.png)|[0.450](frf/sim2_W0_Wjoint.png)|[0.269](frf/sim2_W0_WB.png)|[0.171](frf/sim2_W0_S.png)|
|W · 5 dB|[0.610](frf/sim2_W5_raw.png)|[0.094](frf/sim2_W5_U.png)|[0.094](frf/sim2_W5_BS.png)|[0.094](frf/sim2_W5_CE4.png)|[0.251](frf/sim2_W5_Wiener.png)|[0.275](frf/sim2_W5_Wjoint.png)|[0.192](frf/sim2_W5_WB.png)|[0.094](frf/sim2_W5_S.png)|
|D · 0 dB|[0.947](frf/sim2_D0_raw.png)|[0.263](frf/sim2_D0_U.png)|[0.170](frf/sim2_D0_BS.png)|[0.179](frf/sim2_D0_CE4.png)|[0.326](frf/sim2_D0_Wiener.png)|[0.385](frf/sim2_D0_Wjoint.png)|[0.234](frf/sim2_D0_WB.png)|[0.163](frf/sim2_D0_S.png)|
|D · 5 dB|[0.512](frf/sim2_D5_raw.png)|[0.135](frf/sim2_D5_U.png)|[0.090](frf/sim2_D5_BS.png)|[0.104](frf/sim2_D5_CE4.png)|[0.211](frf/sim2_D5_Wiener.png)|[0.221](frf/sim2_D5_Wjoint.png)|[0.161](frf/sim2_D5_WB.png)|[0.089](frf/sim2_D5_S.png)|
|L · 0 dB|[0.963](frf/sim2_L0_raw.png)|[0.285](frf/sim2_L0_U.png)|[0.191](frf/sim2_L0_BS.png)|[0.163](frf/sim2_L0_CE4.png)|[0.326](frf/sim2_L0_Wiener.png)|[0.390](frf/sim2_L0_Wjoint.png)|[0.247](frf/sim2_L0_WB.png)|[0.188](frf/sim2_L0_S.png)|
|L · 5 dB|[0.526](frf/sim2_L5_raw.png)|[0.141](frf/sim2_L5_U.png)|[0.094](frf/sim2_L5_BS.png)|[0.106](frf/sim2_L5_CE4.png)|[0.214](frf/sim2_L5_Wiener.png)|[0.230](frf/sim2_L5_Wjoint.png)|[0.167](frf/sim2_L5_WB.png)|[0.093](frf/sim2_L5_S.png)|

## 274102-3-000

sim3 · 3 路同步响应 · 841 条受力支持的频线。

[干净仿真](frf/sim3_clean.png)

|谱与带内 SNR|raw|U|BS|CE4|Wiener|Wjoint|WB|S|
|---|---|---|---|---|---|---|---|---|
|W · 0 dB|[1.130](frf/sim3_W0_raw.png)|[0.148](frf/sim3_W0_U.png)|[0.148](frf/sim3_W0_BS.png)|[0.148](frf/sim3_W0_CE4.png)|[0.397](frf/sim3_W0_Wiener.png)|[0.460](frf/sim3_W0_Wjoint.png)|[0.287](frf/sim3_W0_WB.png)|[0.149](frf/sim3_W0_S.png)|
|W · 5 dB|[0.634](frf/sim3_W5_raw.png)|[0.085](frf/sim3_W5_U.png)|[0.085](frf/sim3_W5_BS.png)|[0.085](frf/sim3_W5_CE4.png)|[0.283](frf/sim3_W5_Wiener.png)|[0.291](frf/sim3_W5_Wjoint.png)|[0.207](frf/sim3_W5_WB.png)|[0.085](frf/sim3_W5_S.png)|
|D · 0 dB|[0.965](frf/sim3_D0_raw.png)|[0.261](frf/sim3_D0_U.png)|[0.189](frf/sim3_D0_BS.png)|[0.208](frf/sim3_D0_CE4.png)|[0.360](frf/sim3_D0_Wiener.png)|[0.410](frf/sim3_D0_Wjoint.png)|[0.270](frf/sim3_D0_WB.png)|[0.184](frf/sim3_D0_S.png)|
|D · 5 dB|[0.546](frf/sim3_D5_raw.png)|[0.156](frf/sim3_D5_U.png)|[0.113](frf/sim3_D5_BS.png)|[0.125](frf/sim3_D5_CE4.png)|[0.255](frf/sim3_D5_Wiener.png)|[0.262](frf/sim3_D5_Wjoint.png)|[0.191](frf/sim3_D5_WB.png)|[0.112](frf/sim3_D5_S.png)|
|L · 0 dB|[0.981](frf/sim3_L0_raw.png)|[0.258](frf/sim3_L0_U.png)|[0.181](frf/sim3_L0_BS.png)|[0.196](frf/sim3_L0_CE4.png)|[0.358](frf/sim3_L0_Wiener.png)|[0.411](frf/sim3_L0_Wjoint.png)|[0.269](frf/sim3_L0_WB.png)|[0.176](frf/sim3_L0_S.png)|
|L · 5 dB|[0.555](frf/sim3_L5_raw.png)|[0.166](frf/sim3_L5_U.png)|[0.111](frf/sim3_L5_BS.png)|[0.118](frf/sim3_L5_CE4.png)|[0.254](frf/sim3_L5_Wiener.png)|[0.262](frf/sim3_L5_Wjoint.png)|[0.190](frf/sim3_L5_WB.png)|[0.110](frf/sim3_L5_S.png)|

## 274102-4-000

sim4 · 3 路同步响应 · 841 条受力支持的频线。

[干净仿真](frf/sim4_clean.png)

|谱与带内 SNR|raw|U|BS|CE4|Wiener|Wjoint|WB|S|
|---|---|---|---|---|---|---|---|---|
|W · 0 dB|[0.804](frf/sim4_W0_raw.png)|[0.170](frf/sim4_W0_U.png)|[0.170](frf/sim4_W0_BS.png)|[0.170](frf/sim4_W0_CE4.png)|[0.404](frf/sim4_W0_Wiener.png)|[0.394](frf/sim4_W0_Wjoint.png)|[0.303](frf/sim4_W0_WB.png)|[0.170](frf/sim4_W0_S.png)|
|W · 5 dB|[0.451](frf/sim4_W5_raw.png)|[0.081](frf/sim4_W5_U.png)|[0.081](frf/sim4_W5_BS.png)|[0.081](frf/sim4_W5_CE4.png)|[0.262](frf/sim4_W5_Wiener.png)|[0.239](frf/sim4_W5_Wjoint.png)|[0.193](frf/sim4_W5_WB.png)|[0.081](frf/sim4_W5_S.png)|
|D · 0 dB|[0.684](frf/sim4_D0_raw.png)|[0.206](frf/sim4_D0_U.png)|[0.147](frf/sim4_D0_BS.png)|[0.162](frf/sim4_D0_CE4.png)|[0.316](frf/sim4_D0_Wiener.png)|[0.315](frf/sim4_D0_Wjoint.png)|[0.234](frf/sim4_D0_WB.png)|[0.147](frf/sim4_D0_S.png)|
|D · 5 dB|[0.390](frf/sim4_D5_raw.png)|[0.110](frf/sim4_D5_U.png)|[0.076](frf/sim4_D5_BS.png)|[0.085](frf/sim4_D5_CE4.png)|[0.211](frf/sim4_D5_Wiener.png)|[0.197](frf/sim4_D5_Wjoint.png)|[0.151](frf/sim4_D5_WB.png)|[0.076](frf/sim4_D5_S.png)|
|L · 0 dB|[0.702](frf/sim4_L0_raw.png)|[0.231](frf/sim4_L0_U.png)|[0.162](frf/sim4_L0_BS.png)|[0.169](frf/sim4_L0_CE4.png)|[0.343](frf/sim4_L0_Wiener.png)|[0.333](frf/sim4_L0_Wjoint.png)|[0.252](frf/sim4_L0_WB.png)|[0.160](frf/sim4_L0_S.png)|
|L · 5 dB|[0.401](frf/sim4_L5_raw.png)|[0.129](frf/sim4_L5_U.png)|[0.086](frf/sim4_L5_BS.png)|[0.091](frf/sim4_L5_CE4.png)|[0.225](frf/sim4_L5_Wiener.png)|[0.206](frf/sim4_L5_Wjoint.png)|[0.158](frf/sim4_L5_WB.png)|[0.085](frf/sim4_L5_S.png)|

## IPPT e1g1h1

ipptE · 12 路同步响应 · 261 条受力支持的频线。

[未叠加扰动的实测](frf/ipptE_observed.png) · [其他两锤 H1](frf/ipptE_other.png)

|谱与带内 SNR|raw|U|TU|BS|TBS|TWB|CE4|Wiener|Wjoint|S|
|---|---|---|---|---|---|---|---|---|---|---|
|W · 0 dB|[1.040](frf/ipptE_W0_raw.png)|[0.709](frf/ipptE_W0_U.png)|[0.679](frf/ipptE_W0_TU.png)|[0.709](frf/ipptE_W0_BS.png)|[0.679](frf/ipptE_W0_TBS.png)|[0.649](frf/ipptE_W0_TWB.png)|[0.709](frf/ipptE_W0_CE4.png)|[0.667](frf/ipptE_W0_Wiener.png)|[0.717](frf/ipptE_W0_Wjoint.png)|[0.642](frf/ipptE_W0_S.png)|
|W · 5 dB|[0.585](frf/ipptE_W5_raw.png)|[0.513](frf/ipptE_W5_U.png)|[0.493](frf/ipptE_W5_TU.png)|[0.513](frf/ipptE_W5_BS.png)|[0.493](frf/ipptE_W5_TBS.png)|[0.446](frf/ipptE_W5_TWB.png)|[0.513](frf/ipptE_W5_CE4.png)|[0.466](frf/ipptE_W5_Wiener.png)|[0.442](frf/ipptE_W5_Wjoint.png)|[0.442](frf/ipptE_W5_S.png)|
|D · 0 dB|[0.961](frf/ipptE_D0_raw.png)|[0.629](frf/ipptE_D0_U.png)|[0.606](frf/ipptE_D0_TU.png)|[0.632](frf/ipptE_D0_BS.png)|[0.604](frf/ipptE_D0_TBS.png)|[0.584](frf/ipptE_D0_TWB.png)|[0.673](frf/ipptE_D0_CE4.png)|[0.623](frf/ipptE_D0_Wiener.png)|[0.666](frf/ipptE_D0_Wjoint.png)|[0.575](frf/ipptE_D0_S.png)|
|D · 5 dB|[0.540](frf/ipptE_D5_raw.png)|[0.448](frf/ipptE_D5_U.png)|[0.431](frf/ipptE_D5_TU.png)|[0.453](frf/ipptE_D5_BS.png)|[0.437](frf/ipptE_D5_TBS.png)|[0.403](frf/ipptE_D5_TWB.png)|[0.497](frf/ipptE_D5_CE4.png)|[0.432](frf/ipptE_D5_Wiener.png)|[0.410](frf/ipptE_D5_Wjoint.png)|[0.398](frf/ipptE_D5_S.png)|
|L · 0 dB|[0.916](frf/ipptE_L0_raw.png)|[0.647](frf/ipptE_L0_U.png)|[0.625](frf/ipptE_L0_TU.png)|[0.624](frf/ipptE_L0_BS.png)|[0.599](frf/ipptE_L0_TBS.png)|[0.567](frf/ipptE_L0_TWB.png)|[0.626](frf/ipptE_L0_CE4.png)|[0.594](frf/ipptE_L0_Wiener.png)|[0.635](frf/ipptE_L0_Wjoint.png)|[0.561](frf/ipptE_L0_S.png)|
|L · 5 dB|[0.515](frf/ipptE_L5_raw.png)|[0.454](frf/ipptE_L5_U.png)|[0.437](frf/ipptE_L5_TU.png)|[0.443](frf/ipptE_L5_BS.png)|[0.428](frf/ipptE_L5_TBS.png)|[0.388](frf/ipptE_L5_TWB.png)|[0.466](frf/ipptE_L5_CE4.png)|[0.408](frf/ipptE_L5_Wiener.png)|[0.390](frf/ipptE_L5_Wjoint.png)|[0.384](frf/ipptE_L5_S.png)|
