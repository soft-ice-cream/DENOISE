# 低信噪比 · 同一锤击、不同去噪器的频响

同一结构的所有方法和信噪比使用共同纵轴。每张图只画一种结果。点开“线性”或“对数”可放大查看。对数图在标明的下限以内用线性轴连续延伸至零，避免极少数近零频格让其他峰挤在图顶。所有频格和原始复数值完整保留。

沿用预先保存的四个多测点仿真结构。R 为自谱不同、含 55% 时延共源的高斯扰动。信噪比按带内 0 和 5 dB 设置。纵轴是每条频线各测点幅值的均方根，识别和相对误差都使用每路的复频响。

MU 与 M 使用相同白模型计算量，M 使用逐方向谱修正。Wjoint 为联合经验维纳，Mix 为等权，Auto 为单锤自动融合，AutoU 保留自适应融合但移除谱修正。F1 要求频率与振型同时符合标准。

[四组复力谱与全部复频响](../releasecheck/frequencies.npz) · [时域数据](../V00/examples.npz) · [核心结果](../../SPLIT_RESULTS.md) · [不带线性底部的原始图](../releasecheck/GALLERY.md)

## 双模态 · 274901-1-008

2 路加速度，2 个物理模态。对数图的线性区为 0 至 10^-4。

|条件|方法|线性幅值|对数幅值|复 FRF 误差|配频 / 联合 / 报告|联合 F1|
|:---|:---|:---|:---|---:|---:|---:|
|无噪|clean|[线性](v1_clean_linear.png)|[对数](v1_clean_log.png)|0.0000|—|—|
|0 dB|raw|[线性](v1_R0_raw_linear.png)|[对数](v1_R0_raw_log.png)|0.9475|1 / 1 / 1|66.7%|
|0 dB|MU|[线性](v1_R0_MU_linear.png)|[对数](v1_R0_MU_log.png)|0.3785|1 / 1 / 1|66.7%|
|0 dB|M|[线性](v1_R0_M_linear.png)|[对数](v1_R0_M_log.png)|0.2637|1 / 1 / 1|66.7%|
|0 dB|Wjoint|[线性](v1_R0_Wjoint_linear.png)|[对数](v1_R0_Wjoint_log.png)|0.3359|1 / 1 / 1|66.7%|
|0 dB|Mix|[线性](v1_R0_Mix_linear.png)|[对数](v1_R0_Mix_log.png)|0.2443|1 / 1 / 1|66.7%|
|0 dB|AutoU|[线性](v1_R0_AutoU_linear.png)|[对数](v1_R0_AutoU_log.png)|0.3457|1 / 1 / 1|66.7%|
|0 dB|Auto|[线性](v1_R0_Auto_linear.png)|[对数](v1_R0_Auto_log.png)|0.2637|1 / 1 / 1|66.7%|
|5 dB|raw|[线性](v1_R5_raw_linear.png)|[对数](v1_R5_raw_log.png)|0.5344|1 / 1 / 1|66.7%|
|5 dB|MU|[线性](v1_R5_MU_linear.png)|[对数](v1_R5_MU_log.png)|0.1603|2 / 1 / 3|40.0%|
|5 dB|M|[线性](v1_R5_M_linear.png)|[对数](v1_R5_M_log.png)|0.1273|2 / 2 / 2|100.0%|
|5 dB|Wjoint|[线性](v1_R5_Wjoint_linear.png)|[对数](v1_R5_Wjoint_log.png)|0.2334|2 / 2 / 2|100.0%|
|5 dB|Mix|[线性](v1_R5_Mix_linear.png)|[对数](v1_R5_Mix_log.png)|0.1521|2 / 2 / 2|100.0%|
|5 dB|AutoU|[线性](v1_R5_AutoU_linear.png)|[对数](v1_R5_AutoU_log.png)|0.1533|2 / 2 / 2|100.0%|
|5 dB|Auto|[线性](v1_R5_Auto_linear.png)|[对数](v1_R5_Auto_log.png)|0.1441|2 / 1 / 2|50.0%|

## 分离模态 · 274901-2-000

3 路加速度，3 个物理模态。对数图的线性区为 0 至 10^-3。

|条件|方法|线性幅值|对数幅值|复 FRF 误差|配频 / 联合 / 报告|联合 F1|
|:---|:---|:---|:---|---:|---:|---:|
|无噪|clean|[线性](v2_clean_linear.png)|[对数](v2_clean_log.png)|0.0000|—|—|
|0 dB|raw|[线性](v2_R0_raw_linear.png)|[对数](v2_R0_raw_log.png)|0.6614|1 / 1 / 1|50.0%|
|0 dB|MU|[线性](v2_R0_MU_linear.png)|[对数](v2_R0_MU_log.png)|0.2390|2 / 2 / 2|80.0%|
|0 dB|M|[线性](v2_R0_M_linear.png)|[对数](v2_R0_M_log.png)|0.1203|2 / 2 / 2|80.0%|
|0 dB|Wjoint|[线性](v2_R0_Wjoint_linear.png)|[对数](v2_R0_Wjoint_log.png)|0.2614|2 / 2 / 2|80.0%|
|0 dB|Mix|[线性](v2_R0_Mix_linear.png)|[对数](v2_R0_Mix_log.png)|0.1611|2 / 2 / 2|80.0%|
|0 dB|AutoU|[线性](v2_R0_AutoU_linear.png)|[对数](v2_R0_AutoU_log.png)|0.1945|2 / 2 / 2|80.0%|
|0 dB|Auto|[线性](v2_R0_Auto_linear.png)|[对数](v2_R0_Auto_log.png)|0.1208|2 / 2 / 2|80.0%|
|5 dB|raw|[线性](v2_R5_raw_linear.png)|[对数](v2_R5_raw_log.png)|0.3775|2 / 2 / 2|80.0%|
|5 dB|MU|[线性](v2_R5_MU_linear.png)|[对数](v2_R5_MU_log.png)|0.1512|2 / 2 / 2|80.0%|
|5 dB|M|[线性](v2_R5_M_linear.png)|[对数](v2_R5_M_log.png)|0.0875|2 / 2 / 2|80.0%|
|5 dB|Wjoint|[线性](v2_R5_Wjoint_linear.png)|[对数](v2_R5_Wjoint_log.png)|0.1635|2 / 2 / 2|80.0%|
|5 dB|Mix|[线性](v2_R5_Mix_linear.png)|[对数](v2_R5_Mix_log.png)|0.1122|2 / 2 / 2|80.0%|
|5 dB|AutoU|[线性](v2_R5_AutoU_linear.png)|[对数](v2_R5_AutoU_log.png)|0.1318|2 / 2 / 2|80.0%|
|5 dB|Auto|[线性](v2_R5_Auto_linear.png)|[对数](v2_R5_Auto_log.png)|0.0875|2 / 2 / 2|80.0%|

## 近频结构 · 274901-3-000

3 路加速度，3 个物理模态。对数图的线性区为 0 至 10^-4。

|条件|方法|线性幅值|对数幅值|复 FRF 误差|配频 / 联合 / 报告|联合 F1|
|:---|:---|:---|:---|---:|---:|---:|
|无噪|clean|[线性](v3_clean_linear.png)|[对数](v3_clean_log.png)|0.0000|—|—|
|0 dB|raw|[线性](v3_R0_raw_linear.png)|[对数](v3_R0_raw_log.png)|0.5753|1 / 1 / 1|50.0%|
|0 dB|MU|[线性](v3_R0_MU_linear.png)|[对数](v3_R0_MU_log.png)|0.2266|1 / 1 / 1|50.0%|
|0 dB|M|[线性](v3_R0_M_linear.png)|[对数](v3_R0_M_log.png)|0.1073|1 / 1 / 1|50.0%|
|0 dB|Wjoint|[线性](v3_R0_Wjoint_linear.png)|[对数](v3_R0_Wjoint_log.png)|0.2432|1 / 1 / 1|50.0%|
|0 dB|Mix|[线性](v3_R0_Mix_linear.png)|[对数](v3_R0_Mix_log.png)|0.1516|2 / 1 / 3|33.3%|
|0 dB|AutoU|[线性](v3_R0_AutoU_linear.png)|[对数](v3_R0_AutoU_log.png)|0.1920|1 / 1 / 1|50.0%|
|0 dB|Auto|[线性](v3_R0_Auto_linear.png)|[对数](v3_R0_Auto_log.png)|0.1154|1 / 1 / 2|40.0%|
|5 dB|raw|[线性](v3_R5_raw_linear.png)|[对数](v3_R5_raw_log.png)|0.3091|1 / 1 / 1|50.0%|
|5 dB|MU|[线性](v3_R5_MU_linear.png)|[对数](v3_R5_MU_log.png)|0.1100|1 / 1 / 2|40.0%|
|5 dB|M|[线性](v3_R5_M_linear.png)|[对数](v3_R5_M_log.png)|0.0550|1 / 1 / 2|40.0%|
|5 dB|Wjoint|[线性](v3_R5_Wjoint_linear.png)|[对数](v3_R5_Wjoint_log.png)|0.1219|2 / 1 / 2|40.0%|
|5 dB|Mix|[线性](v3_R5_Mix_linear.png)|[对数](v3_R5_Mix_log.png)|0.0740|2 / 1 / 2|40.0%|
|5 dB|AutoU|[线性](v3_R5_AutoU_linear.png)|[对数](v3_R5_AutoU_log.png)|0.0843|2 / 1 / 2|40.0%|
|5 dB|Auto|[线性](v3_R5_Auto_linear.png)|[对数](v3_R5_Auto_log.png)|0.0544|1 / 1 / 2|40.0%|

## 密集多模态 · 274901-4-000

3 路加速度，7 个物理模态。对数图的线性区为 0 至 10^-4。

|条件|方法|线性幅值|对数幅值|复 FRF 误差|配频 / 联合 / 报告|联合 F1|
|:---|:---|:---|:---|---:|---:|---:|
|无噪|clean|[线性](v4_clean_linear.png)|[对数](v4_clean_log.png)|0.0000|—|—|
|0 dB|raw|[线性](v4_R0_raw_linear.png)|[对数](v4_R0_raw_log.png)|0.7145|2 / 2 / 2|44.4%|
|0 dB|MU|[线性](v4_R0_MU_linear.png)|[对数](v4_R0_MU_log.png)|0.2522|4 / 3 / 4|54.5%|
|0 dB|M|[线性](v4_R0_M_linear.png)|[对数](v4_R0_M_log.png)|0.1355|4 / 4 / 4|72.7%|
|0 dB|Wjoint|[线性](v4_R0_Wjoint_linear.png)|[对数](v4_R0_Wjoint_log.png)|0.2857|4 / 4 / 4|72.7%|
|0 dB|Mix|[线性](v4_R0_Mix_linear.png)|[对数](v4_R0_Mix_log.png)|0.1843|4 / 4 / 4|72.7%|
|0 dB|AutoU|[线性](v4_R0_AutoU_linear.png)|[对数](v4_R0_AutoU_log.png)|0.2208|4 / 3 / 5|50.0%|
|0 dB|Auto|[线性](v4_R0_Auto_linear.png)|[对数](v4_R0_Auto_log.png)|0.1397|4 / 4 / 4|72.7%|
|5 dB|raw|[线性](v4_R5_raw_linear.png)|[对数](v4_R5_raw_log.png)|0.4119|2 / 2 / 2|44.4%|
|5 dB|MU|[线性](v4_R5_MU_linear.png)|[对数](v4_R5_MU_log.png)|0.1476|5 / 4 / 5|66.7%|
|5 dB|M|[线性](v4_R5_M_linear.png)|[对数](v4_R5_M_log.png)|0.0850|5 / 5 / 5|83.3%|
|5 dB|Wjoint|[线性](v4_R5_Wjoint_linear.png)|[对数](v4_R5_Wjoint_log.png)|0.1804|5 / 4 / 5|66.7%|
|5 dB|Mix|[线性](v4_R5_Mix_linear.png)|[对数](v4_R5_Mix_log.png)|0.1183|5 / 4 / 5|66.7%|
|5 dB|AutoU|[线性](v4_R5_AutoU_linear.png)|[对数](v4_R5_AutoU_log.png)|0.1340|5 / 4 / 5|66.7%|
|5 dB|Auto|[线性](v4_R5_Auto_linear.png)|[对数](v4_R5_Auto_log.png)|0.0910|5 / 5 / 5|83.3%|
