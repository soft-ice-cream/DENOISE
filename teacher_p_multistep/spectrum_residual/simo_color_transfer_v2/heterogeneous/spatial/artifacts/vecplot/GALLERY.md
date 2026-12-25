# 观测与参考的驱动点频响分图

事前固定每层首条新结构和两个激励位置，共 8 个不同结构。全部为时延共源 R、名义 0 dB，分别显示同一条信号不同处理的线性幅值和对数幅值。共享坐标范围，低于所标阈值线性延伸到零。小圆点标示真实阻尼振荡频率，并不意味着每个点都能在驱动点频响上看到峰。联合 F1 由所有测点的复 FRF 求得。

[第一批全测点复数频响](../Z00/complex_examples.npz) · [第二批全测点复数频响](../Z01/complex_examples.npz) · [紧凑驱动点数组](drive_spectra.npz) · [判读方法](../../DESIGN.md)


## 200 · Beam · Classical

驱动点通道索引 3。每张图的低幅线性区截止于 0.001 /kg。

| 方法 | 线性图 | 对数图 | 驱动点相对误差 | 全部测点相对误差 | 联合 F1 |
|:---|:---|:---|---:|---:|---:|
| reference | [线性](id200_reference_linear.png) | [对数](id200_reference_log.png) | 0.0000 | 0.0000 | — |
| raw | [线性](id200_raw_linear.png) | [对数](id200_raw_log.png) | 0.9401 | 1.0353 | 66.67% |
| Wjoint | [线性](id200_Wjoint_linear.png) | [对数](id200_Wjoint_log.png) | 0.6062 | 0.6676 | 66.67% |
| MU | [线性](id200_MU_linear.png) | [对数](id200_MU_log.png) | 0.2045 | 0.2701 | 85.71% |
| M | [线性](id200_M_linear.png) | [对数](id200_M_log.png) | 0.1751 | 0.2092 | 85.71% |
| Norm | [线性](id200_Norm_linear.png) | [对数](id200_Norm_log.png) | 0.1825 | 0.2313 | 85.71% |
| Dir | [线性](id200_Dir_linear.png) | [对数](id200_Dir_log.png) | 0.1899 | 0.2457 | 85.71% |

## 201 · Plate · Classical

驱动点通道索引 0。每张图的低幅线性区截止于 0.0001 /kg。

| 方法 | 线性图 | 对数图 | 驱动点相对误差 | 全部测点相对误差 | 联合 F1 |
|:---|:---|:---|---:|---:|---:|
| reference | [线性](id201_reference_linear.png) | [对数](id201_reference_log.png) | 0.0000 | 0.0000 | — |
| raw | [线性](id201_raw_linear.png) | [对数](id201_raw_log.png) | 0.5124 | 0.8406 | 16.67% |
| Wjoint | [线性](id201_Wjoint_linear.png) | [对数](id201_Wjoint_log.png) | 0.3666 | 0.6008 | 16.67% |
| MU | [线性](id201_MU_linear.png) | [对数](id201_MU_log.png) | 0.1582 | 0.2244 | 52.63% |
| M | [线性](id201_M_linear.png) | [对数](id201_M_log.png) | 0.1113 | 0.1706 | 57.14% |
| Norm | [线性](id201_Norm_linear.png) | [对数](id201_Norm_log.png) | 0.1254 | 0.1878 | 60.00% |
| Dir | [线性](id201_Dir_linear.png) | [对数](id201_Dir_log.png) | 0.1398 | 0.2101 | 50.00% |

## 202 · Beam · Coupled

驱动点通道索引 3。每张图的低幅线性区截止于 0.001 /kg。

| 方法 | 线性图 | 对数图 | 驱动点相对误差 | 全部测点相对误差 | 联合 F1 |
|:---|:---|:---|---:|---:|---:|
| reference | [线性](id202_reference_linear.png) | [对数](id202_reference_log.png) | 0.0000 | 0.0000 | — |
| raw | [线性](id202_raw_linear.png) | [对数](id202_raw_log.png) | 0.6971 | 0.9759 | 66.67% |
| Wjoint | [线性](id202_Wjoint_linear.png) | [对数](id202_Wjoint_log.png) | 0.4465 | 0.6210 | 85.71% |
| MU | [线性](id202_MU_linear.png) | [对数](id202_MU_log.png) | 0.2097 | 0.2576 | 100.00% |
| M | [线性](id202_M_linear.png) | [对数](id202_M_log.png) | 0.1536 | 0.2030 | 100.00% |
| Norm | [线性](id202_Norm_linear.png) | [对数](id202_Norm_log.png) | 0.1848 | 0.2217 | 85.71% |
| Dir | [线性](id202_Dir_linear.png) | [对数](id202_Dir_log.png) | 0.1665 | 0.2372 | 100.00% |

## 203 · Plate · Coupled

驱动点通道索引 0。每张图的低幅线性区截止于 0.001 /kg。

| 方法 | 线性图 | 对数图 | 驱动点相对误差 | 全部测点相对误差 | 联合 F1 |
|:---|:---|:---|---:|---:|---:|
| reference | [线性](id203_reference_linear.png) | [对数](id203_reference_log.png) | 0.0000 | 0.0000 | — |
| raw | [线性](id203_raw_linear.png) | [对数](id203_raw_log.png) | 0.5746 | 0.7985 | 30.77% |
| Wjoint | [线性](id203_Wjoint_linear.png) | [对数](id203_Wjoint_log.png) | 0.4079 | 0.5640 | 30.77% |
| MU | [线性](id203_MU_linear.png) | [对数](id203_MU_log.png) | 0.1563 | 0.2299 | 63.16% |
| M | [线性](id203_M_linear.png) | [对数](id203_M_log.png) | 0.1183 | 0.1676 | 72.73% |
| Norm | [线性](id203_Norm_linear.png) | [对数](id203_Norm_log.png) | 0.1340 | 0.1860 | 66.67% |
| Dir | [线性](id203_Dir_linear.png) | [对数](id203_Dir_log.png) | 0.1486 | 0.2148 | 70.00% |

## 204 · Beam · Classical

驱动点通道索引 8。每张图的低幅线性区截止于 0.001 /kg。

| 方法 | 线性图 | 对数图 | 驱动点相对误差 | 全部测点相对误差 | 联合 F1 |
|:---|:---|:---|---:|---:|---:|
| reference | [线性](id204_reference_linear.png) | [对数](id204_reference_log.png) | 0.0000 | 0.0000 | — |
| raw | [线性](id204_raw_linear.png) | [对数](id204_raw_log.png) | 0.8412 | 1.0585 | 66.67% |
| Wjoint | [线性](id204_Wjoint_linear.png) | [对数](id204_Wjoint_log.png) | 0.5392 | 0.6693 | 66.67% |
| MU | [线性](id204_MU_linear.png) | [对数](id204_MU_log.png) | 0.1515 | 0.2623 | 66.67% |
| M | [线性](id204_M_linear.png) | [对数](id204_M_log.png) | 0.1262 | 0.2056 | 85.71% |
| Norm | [线性](id204_Norm_linear.png) | [对数](id204_Norm_log.png) | 0.1660 | 0.2354 | 66.67% |
| Dir | [线性](id204_Dir_linear.png) | [对数](id204_Dir_log.png) | 0.1407 | 0.2276 | 66.67% |

## 205 · Plate · Classical

驱动点通道索引 10。每张图的低幅线性区截止于 0.001 /kg。

| 方法 | 线性图 | 对数图 | 驱动点相对误差 | 全部测点相对误差 | 联合 F1 |
|:---|:---|:---|---:|---:|---:|
| reference | [线性](id205_reference_linear.png) | [对数](id205_reference_log.png) | 0.0000 | 0.0000 | — |
| raw | [线性](id205_raw_linear.png) | [对数](id205_raw_log.png) | 0.7287 | 0.8133 | 16.67% |
| Wjoint | [线性](id205_Wjoint_linear.png) | [对数](id205_Wjoint_log.png) | 0.5181 | 0.5750 | 30.77% |
| MU | [线性](id205_MU_linear.png) | [对数](id205_MU_log.png) | 0.1355 | 0.2239 | 58.82% |
| M | [线性](id205_M_linear.png) | [对数](id205_M_log.png) | 0.1171 | 0.1573 | 58.82% |
| Norm | [线性](id205_Norm_linear.png) | [对数](id205_Norm_log.png) | 0.1268 | 0.1789 | 58.82% |
| Dir | [线性](id205_Dir_linear.png) | [对数](id205_Dir_log.png) | 0.1344 | 0.2057 | 58.82% |

## 206 · Beam · Coupled

驱动点通道索引 8。每张图的低幅线性区截止于 0.001 /kg。

| 方法 | 线性图 | 对数图 | 驱动点相对误差 | 全部测点相对误差 | 联合 F1 |
|:---|:---|:---|---:|---:|---:|
| reference | [线性](id206_reference_linear.png) | [对数](id206_reference_log.png) | 0.0000 | 0.0000 | — |
| raw | [线性](id206_raw_linear.png) | [对数](id206_raw_log.png) | 0.6587 | 1.0542 | 40.00% |
| Wjoint | [线性](id206_Wjoint_linear.png) | [对数](id206_Wjoint_log.png) | 0.4570 | 0.6880 | 85.71% |
| MU | [线性](id206_MU_linear.png) | [对数](id206_MU_log.png) | 0.2301 | 0.2303 | 75.00% |
| M | [线性](id206_M_linear.png) | [对数](id206_M_log.png) | 0.1566 | 0.1942 | 100.00% |
| Norm | [线性](id206_Norm_linear.png) | [对数](id206_Norm_log.png) | 0.2036 | 0.2165 | 100.00% |
| Dir | [线性](id206_Dir_linear.png) | [对数](id206_Dir_log.png) | 0.1675 | 0.2016 | 100.00% |

## 207 · Plate · Coupled

驱动点通道索引 10。每张图的低幅线性区截止于 0.001 /kg。

| 方法 | 线性图 | 对数图 | 驱动点相对误差 | 全部测点相对误差 | 联合 F1 |
|:---|:---|:---|---:|---:|---:|
| reference | [线性](id207_reference_linear.png) | [对数](id207_reference_log.png) | 0.0000 | 0.0000 | — |
| raw | [线性](id207_raw_linear.png) | [对数](id207_raw_log.png) | 0.5757 | 0.7392 | 16.67% |
| Wjoint | [线性](id207_Wjoint_linear.png) | [对数](id207_Wjoint_log.png) | 0.4162 | 0.5237 | 42.86% |
| MU | [线性](id207_MU_linear.png) | [对数](id207_MU_log.png) | 0.1475 | 0.1975 | 50.00% |
| M | [线性](id207_M_linear.png) | [对数](id207_M_log.png) | 0.1205 | 0.1484 | 77.78% |
| Norm | [线性](id207_Norm_linear.png) | [对数](id207_Norm_log.png) | 0.1275 | 0.1665 | 70.59% |
| Dir | [线性](id207_Dir_linear.png) | [对数](id207_Dir_log.png) | 0.1415 | 0.1811 | 62.50% |
