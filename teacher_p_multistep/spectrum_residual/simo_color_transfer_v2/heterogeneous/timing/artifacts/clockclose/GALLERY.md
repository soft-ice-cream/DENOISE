# 四参考模拟频响分图

数据保留六组力各自的第一个模拟结构，统一为六阶、低阻尼、分离和 0 dB 相关有色 R。K00 单独出图。采用同一条件各方法及干净目标的统一坐标。频率 160–1200 Hz，4 Hz 间隔。每张图仅含一个方法。第一种为四输入三响应整个频响矩阵的 Frobenius 范数，第二种为单条 E1→S1。两种纵坐标各画线性与对数。图上频率虚线为带内真实阻尼振荡频率，可能在单条传递列不形成明显峰。图上极点位置只作评分标记。已知模型使用实测锤击力，响应由模拟得到。实测数据未作为干净真值。

整组模拟的定量结论见[报告](../../DRIVE_RESULTS.md)。这些图只用于核对原始复数输出，数据表见图上方链接。

## K00 / 3 x 4 FRF matrix norm

[复频响数组](../K00/sim.npz) · [逐项复算表](examples.csv)

| 输入或方法 | 线性 | 对数 | 联合 F1 % | 复 FRF 误差 |
|:---|:---|:---|---:|---:|
| Clean | [线性](matrix_Clean_linear.png) | [对数](matrix_Clean_log.png) | — | 0 |
| raw | [线性](matrix_raw_linear.png) | [对数](matrix_raw_log.png) | 58.82 | 0.6355 |
| Wjoint | [线性](matrix_Wjoint_linear.png) | [对数](matrix_Wjoint_log.png) | 85.71 | 0.2857 |
| MU | [线性](matrix_MU_linear.png) | [对数](matrix_MU_log.png) | 60.00 | 0.2843 |
| M | [线性](matrix_M_linear.png) | [对数](matrix_M_log.png) | 75.00 | 0.2412 |
| raw+P | [线性](matrix_rawplusP_linear.png) | [对数](matrix_rawplusP_log.png) | 70.59 | 0.4357 |
| Wjoint+P | [线性](matrix_WjointplusP_linear.png) | [对数](matrix_WjointplusP_log.png) | 80.00 | 0.2563 |
| MU+P | [线性](matrix_MUplusP_linear.png) | [对数](matrix_MUplusP_log.png) | 63.16 | 0.2742 |
| M+P | [线性](matrix_MplusP_linear.png) | [对数](matrix_MplusP_log.png) | 70.59 | 0.2560 |

## K00 / E1 to S1 accelerance

[复频响数组](../K00/sim.npz) · [逐项复算表](examples.csv)

| 输入或方法 | 线性 | 对数 | 联合 F1 % | 复 FRF 误差 |
|:---|:---|:---|---:|---:|
| Clean | [线性](E1S1_Clean_linear.png) | [对数](E1S1_Clean_log.png) | — | 0 |
| raw | [线性](E1S1_raw_linear.png) | [对数](E1S1_raw_log.png) | 58.82 | 0.6355 |
| Wjoint | [线性](E1S1_Wjoint_linear.png) | [对数](E1S1_Wjoint_log.png) | 85.71 | 0.2857 |
| MU | [线性](E1S1_MU_linear.png) | [对数](E1S1_MU_log.png) | 60.00 | 0.2843 |
| M | [线性](E1S1_M_linear.png) | [对数](E1S1_M_log.png) | 75.00 | 0.2412 |
| raw+P | [线性](E1S1_rawplusP_linear.png) | [对数](E1S1_rawplusP_log.png) | 70.59 | 0.4357 |
| Wjoint+P | [线性](E1S1_WjointplusP_linear.png) | [对数](E1S1_WjointplusP_log.png) | 80.00 | 0.2563 |
| MU+P | [线性](E1S1_MUplusP_linear.png) | [对数](E1S1_MUplusP_log.png) | 63.16 | 0.2742 |
| M+P | [线性](E1S1_MplusP_linear.png) | [对数](E1S1_MplusP_log.png) | 70.59 | 0.2560 |

## 其他结构复数数组

[K01](../K01/sim.npz) · [K02](../K02/sim.npz) · [K03](../K03/sim.npz) · [K04](../K04/sim.npz) · [K05](../K05/sim.npz)

K00 出图，另五组保留计算数据。联合 F1 和误差针对四个锤位与三个响应总体。单条曲线仅供定位。
