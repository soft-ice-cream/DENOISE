# 独立 768 结构面板中的多测点复频响

每行对应同一条信号的同一份扰动，点击误差数值查看单独图片，噪声、参考、各方法均为独立图片。每条记录内共用纵轴范围，纵轴为各传感器 FRF 幅值的均方根，避免相位抵消。纵轴对数刻度。图中频率间隙保留，不连接缺失频线。表内为复数 FRF 相对误差，先比较各路复数再取范数，并非屏幕上两条幅值曲线的距离。

这里是 Q00 每一类别中的首个父结构，不按算法得分选图。W 为白谱，D 和 L 为水滴和大传感器的谱模板，均为人工注入。GU 是白模型的相同极性与测点基底平均，GB 在此基础上加入原谱适配。原始时域与频域数据见 [四个结构的时域数组](../Q00/examples.npz)、[全路复频响](complex_frf.npz)和[索引](index.csv)。复频响按测点、频率排列。频率见 frequency，复力谱见 force_spectrum。

## 274103-1-008

sim1 · 2 路同步响应 · 841 条受力支持的频线。

[干净仿真](frf/sim1_clean.png)

|谱与带内 SNR|raw|U|BS|CE4|Wiener|Wjoint|GU|GB|
|---|---|---|---|---|---|---|---|---|
|W · 0 dB|[1.090](frf/sim1_W0_raw.png)|[0.134](frf/sim1_W0_U.png)|[0.134](frf/sim1_W0_BS.png)|[0.134](frf/sim1_W0_CE4.png)|[0.364](frf/sim1_W0_Wiener.png)|[0.413](frf/sim1_W0_Wjoint.png)|[0.118](frf/sim1_W0_GU.png)|[0.118](frf/sim1_W0_GB.png)|
|W · 5 dB|[0.612](frf/sim1_W5_raw.png)|[0.079](frf/sim1_W5_U.png)|[0.079](frf/sim1_W5_BS.png)|[0.079](frf/sim1_W5_CE4.png)|[0.237](frf/sim1_W5_Wiener.png)|[0.262](frf/sim1_W5_Wjoint.png)|[0.073](frf/sim1_W5_GU.png)|[0.073](frf/sim1_W5_GB.png)|
|D · 0 dB|[0.931](frf/sim1_D0_raw.png)|[0.227](frf/sim1_D0_U.png)|[0.139](frf/sim1_D0_BS.png)|[0.162](frf/sim1_D0_CE4.png)|[0.307](frf/sim1_D0_Wiener.png)|[0.349](frf/sim1_D0_Wjoint.png)|[0.220](frf/sim1_D0_GU.png)|[0.135](frf/sim1_D0_GB.png)|
|D · 5 dB|[0.524](frf/sim1_D5_raw.png)|[0.137](frf/sim1_D5_U.png)|[0.082](frf/sim1_D5_BS.png)|[0.092](frf/sim1_D5_CE4.png)|[0.203](frf/sim1_D5_Wiener.png)|[0.225](frf/sim1_D5_Wjoint.png)|[0.131](frf/sim1_D5_GU.png)|[0.078](frf/sim1_D5_GB.png)|
|L · 0 dB|[0.954](frf/sim1_L0_raw.png)|[0.232](frf/sim1_L0_U.png)|[0.138](frf/sim1_L0_BS.png)|[0.160](frf/sim1_L0_CE4.png)|[0.311](frf/sim1_L0_Wiener.png)|[0.358](frf/sim1_L0_Wjoint.png)|[0.225](frf/sim1_L0_GU.png)|[0.131](frf/sim1_L0_GB.png)|
|L · 5 dB|[0.532](frf/sim1_L5_raw.png)|[0.143](frf/sim1_L5_U.png)|[0.083](frf/sim1_L5_BS.png)|[0.089](frf/sim1_L5_CE4.png)|[0.205](frf/sim1_L5_Wiener.png)|[0.226](frf/sim1_L5_Wjoint.png)|[0.137](frf/sim1_L5_GU.png)|[0.076](frf/sim1_L5_GB.png)|

## 274103-2-000

sim2 · 3 路同步响应 · 841 条受力支持的频线。

[干净仿真](frf/sim2_clean.png)

|谱与带内 SNR|raw|U|BS|CE4|Wiener|Wjoint|GU|GB|
|---|---|---|---|---|---|---|---|---|
|W · 0 dB|[1.189](frf/sim2_W0_raw.png)|[0.176](frf/sim2_W0_U.png)|[0.176](frf/sim2_W0_BS.png)|[0.176](frf/sim2_W0_CE4.png)|[0.409](frf/sim2_W0_Wiener.png)|[0.473](frf/sim2_W0_Wjoint.png)|[0.149](frf/sim2_W0_GU.png)|[0.149](frf/sim2_W0_GB.png)|
|W · 5 dB|[0.684](frf/sim2_W5_raw.png)|[0.096](frf/sim2_W5_U.png)|[0.096](frf/sim2_W5_BS.png)|[0.096](frf/sim2_W5_CE4.png)|[0.297](frf/sim2_W5_Wiener.png)|[0.311](frf/sim2_W5_Wjoint.png)|[0.084](frf/sim2_W5_GU.png)|[0.084](frf/sim2_W5_GB.png)|
|D · 0 dB|[1.021](frf/sim2_D0_raw.png)|[0.312](frf/sim2_D0_U.png)|[0.194](frf/sim2_D0_BS.png)|[0.213](frf/sim2_D0_CE4.png)|[0.382](frf/sim2_D0_Wiener.png)|[0.419](frf/sim2_D0_Wjoint.png)|[0.282](frf/sim2_D0_GU.png)|[0.163](frf/sim2_D0_GB.png)|
|D · 5 dB|[0.587](frf/sim2_D5_raw.png)|[0.191](frf/sim2_D5_U.png)|[0.114](frf/sim2_D5_BS.png)|[0.119](frf/sim2_D5_CE4.png)|[0.275](frf/sim2_D5_Wiener.png)|[0.273](frf/sim2_D5_Wjoint.png)|[0.180](frf/sim2_D5_GU.png)|[0.101](frf/sim2_D5_GB.png)|
|L · 0 dB|[1.034](frf/sim2_L0_raw.png)|[0.319](frf/sim2_L0_U.png)|[0.191](frf/sim2_L0_BS.png)|[0.201](frf/sim2_L0_CE4.png)|[0.369](frf/sim2_L0_Wiener.png)|[0.412](frf/sim2_L0_Wjoint.png)|[0.285](frf/sim2_L0_GU.png)|[0.158](frf/sim2_L0_GB.png)|
|L · 5 dB|[0.602](frf/sim2_L5_raw.png)|[0.200](frf/sim2_L5_U.png)|[0.115](frf/sim2_L5_BS.png)|[0.113](frf/sim2_L5_CE4.png)|[0.269](frf/sim2_L5_Wiener.png)|[0.275](frf/sim2_L5_Wjoint.png)|[0.188](frf/sim2_L5_GU.png)|[0.102](frf/sim2_L5_GB.png)|

## 274103-3-000

sim3 · 3 路同步响应 · 841 条受力支持的频线。

[干净仿真](frf/sim3_clean.png)

|谱与带内 SNR|raw|U|BS|CE4|Wiener|Wjoint|GU|GB|
|---|---|---|---|---|---|---|---|---|
|W · 0 dB|[1.075](frf/sim3_W0_raw.png)|[0.129](frf/sim3_W0_U.png)|[0.129](frf/sim3_W0_BS.png)|[0.129](frf/sim3_W0_CE4.png)|[0.440](frf/sim3_W0_Wiener.png)|[0.467](frf/sim3_W0_Wjoint.png)|[0.113](frf/sim3_W0_GU.png)|[0.113](frf/sim3_W0_GB.png)|
|W · 5 dB|[0.599](frf/sim3_W5_raw.png)|[0.077](frf/sim3_W5_U.png)|[0.077](frf/sim3_W5_BS.png)|[0.077](frf/sim3_W5_CE4.png)|[0.301](frf/sim3_W5_Wiener.png)|[0.286](frf/sim3_W5_Wjoint.png)|[0.069](frf/sim3_W5_GU.png)|[0.069](frf/sim3_W5_GB.png)|
|D · 0 dB|[0.931](frf/sim3_D0_raw.png)|[0.253](frf/sim3_D0_U.png)|[0.146](frf/sim3_D0_BS.png)|[0.160](frf/sim3_D0_CE4.png)|[0.380](frf/sim3_D0_Wiener.png)|[0.402](frf/sim3_D0_Wjoint.png)|[0.235](frf/sim3_D0_GU.png)|[0.129](frf/sim3_D0_GB.png)|
|D · 5 dB|[0.510](frf/sim3_D5_raw.png)|[0.137](frf/sim3_D5_U.png)|[0.084](frf/sim3_D5_BS.png)|[0.092](frf/sim3_D5_CE4.png)|[0.245](frf/sim3_D5_Wiener.png)|[0.231](frf/sim3_D5_Wjoint.png)|[0.129](frf/sim3_D5_GU.png)|[0.077](frf/sim3_D5_GB.png)|
|L · 0 dB|[0.948](frf/sim3_L0_raw.png)|[0.264](frf/sim3_L0_U.png)|[0.149](frf/sim3_L0_BS.png)|[0.156](frf/sim3_L0_CE4.png)|[0.380](frf/sim3_L0_Wiener.png)|[0.405](frf/sim3_L0_Wjoint.png)|[0.248](frf/sim3_L0_GU.png)|[0.132](frf/sim3_L0_GB.png)|
|L · 5 dB|[0.523](frf/sim3_L5_raw.png)|[0.151](frf/sim3_L5_U.png)|[0.090](frf/sim3_L5_BS.png)|[0.091](frf/sim3_L5_CE4.png)|[0.247](frf/sim3_L5_Wiener.png)|[0.234](frf/sim3_L5_Wjoint.png)|[0.141](frf/sim3_L5_GU.png)|[0.080](frf/sim3_L5_GB.png)|

## 274103-4-000

sim4 · 3 路同步响应 · 841 条受力支持的频线。

[干净仿真](frf/sim4_clean.png)

|谱与带内 SNR|raw|U|BS|CE4|Wiener|Wjoint|GU|GB|
|---|---|---|---|---|---|---|---|---|
|W · 0 dB|[1.144](frf/sim4_W0_raw.png)|[0.162](frf/sim4_W0_U.png)|[0.162](frf/sim4_W0_BS.png)|[0.162](frf/sim4_W0_CE4.png)|[0.477](frf/sim4_W0_Wiener.png)|[0.514](frf/sim4_W0_Wjoint.png)|[0.168](frf/sim4_W0_GU.png)|[0.168](frf/sim4_W0_GB.png)|
|W · 5 dB|[0.649](frf/sim4_W5_raw.png)|[0.109](frf/sim4_W5_U.png)|[0.109](frf/sim4_W5_BS.png)|[0.109](frf/sim4_W5_CE4.png)|[0.352](frf/sim4_W5_Wiener.png)|[0.348](frf/sim4_W5_Wjoint.png)|[0.101](frf/sim4_W5_GU.png)|[0.101](frf/sim4_W5_GB.png)|
|D · 0 dB|[0.988](frf/sim4_D0_raw.png)|[0.284](frf/sim4_D0_U.png)|[0.194](frf/sim4_D0_BS.png)|[0.186](frf/sim4_D0_CE4.png)|[0.432](frf/sim4_D0_Wiener.png)|[0.464](frf/sim4_D0_Wjoint.png)|[0.289](frf/sim4_D0_GU.png)|[0.194](frf/sim4_D0_GB.png)|
|D · 5 dB|[0.550](frf/sim4_D5_raw.png)|[0.155](frf/sim4_D5_U.png)|[0.124](frf/sim4_D5_BS.png)|[0.126](frf/sim4_D5_CE4.png)|[0.309](frf/sim4_D5_Wiener.png)|[0.294](frf/sim4_D5_Wjoint.png)|[0.152](frf/sim4_D5_GU.png)|[0.118](frf/sim4_D5_GB.png)|
|L · 0 dB|[1.012](frf/sim4_L0_raw.png)|[0.299](frf/sim4_L0_U.png)|[0.196](frf/sim4_L0_BS.png)|[0.186](frf/sim4_L0_CE4.png)|[0.448](frf/sim4_L0_Wiener.png)|[0.478](frf/sim4_L0_Wjoint.png)|[0.303](frf/sim4_L0_GU.png)|[0.197](frf/sim4_L0_GB.png)|
|L · 5 dB|[0.558](frf/sim4_L5_raw.png)|[0.160](frf/sim4_L5_U.png)|[0.125](frf/sim4_L5_BS.png)|[0.124](frf/sim4_L5_CE4.png)|[0.316](frf/sim4_L5_Wiener.png)|[0.299](frf/sim4_L5_Wjoint.png)|[0.157](frf/sim4_L5_GU.png)|[0.118](frf/sim4_L5_GB.png)|
