# EB-Calib 零训练噪声底校准验证

本轮 training=0，只读取封存的 B2-TimeOnly Seed 0/1 step 25,000 EMA。主端点为 outZ，第三件未见实物保持封存。

## Q 高信噪比门禁

| 方法 | F1 | weak | energy | forecast | 合计 |
|---|---:|---:|---:|---:|---:|
| B2-TimeOnly+Protect | 8/10 | 9/10 | 10/10 | 6/10 | 33/40 |
| B2-TimeOnly+EB+Protect | 10/10 | 10/10 | 10/10 | 9/10 | 39/40 |

门禁按 diag25k 的 12 簇 Bootstrap seed=298021、4000 次抽样复用。完整逐项结果见 [eb_guard.csv](results/eb_guard.csv)。

## 5 dB 主战场

下表只列 gate=3 的双种子均值。gate=4 与种子级明细位于 [eb_5db.csv](results/eb_5db.csv)。

| 板 / 谱 | Protect F1 | EB+Protect F1 | ΔF1 pp | ΔJ | Δunmatched | ΔLOH |
|---|---:|---:|---:|---:|---:|---:|
| Q / W | 87.319 | 87.251 | -0.068 | -0.003 | +0.013 | -0.000084 |
| Q / Mx | 86.724 | 86.781 | +0.058 | -0.003 | -0.016 | -0.000032 |
| Q / X | 86.403 | 86.316 | -0.087 | -0.005 | +0.008 | -0.000037 |
| T / W | 32.021 | 32.021 | +0.000 | +0.000 | +0.000 | +0.000000 |
| T / Mx | 38.480 | 38.480 | +0.000 | +0.000 | +0.000 | +0.000000 |
| T / X | 38.405 | 38.405 | +0.000 | +0.000 | +0.000 | -0.000000 |
| F / W | 50.265 | 50.265 | +0.000 | +0.000 | +0.000 | -0.000003 |
| F / Mx | 54.477 | 54.477 | +0.000 | +0.000 | +0.000 | -0.000000 |
| F / X | 55.609 | 55.609 | +0.000 | +0.000 | +0.000 | -0.000001 |

## gamma 遥测

`gamma=0` 表示严格旁路，`gamma=1` 表示完整使用原 PSD。

| 面板 | dB | 校准 | 工况 | 谱 | p50 | frac_zero | frac_one |
|---|---:|---|---|---|---:|---:|---:|
| F | 5 | L4 | Added | Mx | 1.000000 | 0.000000 | 0.999132 |
| F | 5 | L4 | Added | R | 1.000000 | 0.000000 | 1.000000 |
| F | 5 | L4 | Added | W | 1.000000 | 0.000000 | 0.993924 |
| F | 5 | L4 | Added | X | 1.000000 | 0.000000 | 0.999132 |
| Q | 20 | L16 | Added | Mx | 1.000000 | 0.000000 | 0.992188 |
| Q | 20 | L16 | Added | R | 1.000000 | 0.000000 | 0.996745 |
| Q | 20 | L16 | Added | X | 1.000000 | 0.000000 | 0.994792 |
| Q | 30 | Hot | Added | Mx | 0.742635 | 0.000000 | 0.005208 |
| Q | 30 | Hot | Added | R | 0.756502 | 0.000000 | 0.008247 |
| Q | 30 | Hot | Added | X | 0.757310 | 0.000000 | 0.008030 |
| Q | 30 | L16 | Added | Mx | 1.000000 | 0.000000 | 0.997179 |
| Q | 30 | L16 | Added | R | 1.000000 | 0.000000 | 0.999783 |
| Q | 30 | L16 | Added | X | 1.000000 | 0.000000 | 0.998481 |
| Q | 30 | L16 | Probe | Mx | 0.000000 | 1.000000 | 0.000000 |
| Q | 30 | L16 | Probe | R | 0.000000 | 1.000000 | 0.000000 |
| Q | 30 | L16 | Probe | X | 0.000000 | 1.000000 | 0.000000 |
| Q | 30 | L4 | Added | Mx | 1.000000 | 0.000000 | 0.998047 |
| Q | 30 | L4 | Added | R | 1.000000 | 0.000000 | 1.000000 |
| Q | 30 | L4 | Added | X | 1.000000 | 0.000000 | 0.998915 |
| Q | 5 | L4 | Added | Mx | 1.000000 | 0.000000 | 0.967882 |
| Q | 5 | L4 | Added | R | 1.000000 | 0.000000 | 0.977214 |
| Q | 5 | L4 | Added | W | 1.000000 | 0.000000 | 0.951606 |
| Q | 5 | L4 | Added | X | 1.000000 | 0.000000 | 0.977431 |
| T | 5 | L4 | Added | Mx | 1.000000 | 0.000000 | 0.997685 |
| T | 5 | L4 | Added | R | 1.000000 | 0.000000 | 1.000000 |
| T | 5 | L4 | Added | W | 1.000000 | 0.000000 | 0.997685 |
| T | 5 | L4 | Added | X | 1.000000 | 0.000000 | 1.000000 |

统计完整明细见 [gamma_stats.json](results/gamma_stats.json)。

## 跨模式一致性审计

以下最大绝对差记录 Mode A 与 diag25k 批处理之间的跨模式微扰。

```json
{
  "diag_5db_max_diff": {
    "f1": {
      "max_abs": 0.0,
      "worst": {
        "gate": 3,
        "method": "B2-TimeOnly+Protect",
        "panel": "F",
        "spectrum": "Mx",
        "value": 0.0
      }
    },
    "loh_err": {
      "max_abs": 3.6366505362650514e-09,
      "worst": {
        "gate": 3,
        "method": "B2-TimeOnly+Protect",
        "panel": "F",
        "spectrum": "W",
        "value": 3.6366505362650514e-09
      }
    },
    "matched": {
      "max_abs": 0.0,
      "worst": {
        "gate": 3,
        "method": "B2-TimeOnly+Protect",
        "panel": "F",
        "spectrum": "Mx",
        "value": 0.0
      }
    },
    "unmatched": {
      "max_abs": 0.0,
      "worst": {
        "gate": 3,
        "method": "B2-TimeOnly+Protect",
        "panel": "F",
        "spectrum": "Mx",
        "value": 0.0
      }
    }
  },
  "diag_guard_max_diff": {
    "delta": {
      "energy": {
        "max_abs": 8.81936401686545e-09,
        "worst": {
          "cal": "Hot",
          "db": 30,
          "gate": 3,
          "kind": "Added",
          "method": "B2-TimeOnly+Protect",
          "metric": "energy",
          "panel": "Q",
          "spectrum": "X",
          "value": -8.81936401686545e-09
        }
      },
      "f1": {
        "max_abs": 0.020032051282043994,
        "worst": {
          "cal": "L16",
          "db": 20,
          "gate": 3,
          "kind": "Added",
          "method": "B2-TimeOnly+Protect",
          "metric": "f1",
          "panel": "Q",
          "spectrum": "Mx",
          "value": -0.020032051282043994
        }
      },
      "forecast": {
        "max_abs": 0.00033009073893097707,
        "worst": {
          "cal": "L16",
          "db": 20,
          "gate": 3,
          "kind": "Added",
          "method": "B2-TimeOnly+Protect",
          "metric": "forecast",
          "panel": "Q",
          "spectrum": "Mx",
          "value": -0.00033009073893097707
        }
      },
      "weak": {
        "max_abs": 0.0,
        "worst": {
          "cal": "L16",
          "db": 20,
          "gate": 3,
          "kind": "Added",
          "method": "B2-TimeOnly+Protect",
          "metric": "weak",
          "panel": "Q",
          "spectrum": "Mx",
          "value": 0.0
        }
      }
    },
    "hi": {
      "energy": {
        "max_abs": 2.215394501181578e-08,
        "worst": {
          "cal": "Hot",
          "db": 30,
          "gate": 3,
          "kind": "Added",
          "method": "B2-TimeOnly+Protect",
          "metric": "energy",
          "panel": "Q",
          "spectrum": "X",
          "value": -2.215394501181578e-08
        }
      },
      "f1": {
        "max_abs": 0.007174930926426626,
        "worst": {
          "cal": "L16",
          "db": 20,
          "gate": 3,
          "kind": "Added",
          "method": "B2-TimeOnly+Protect",
          "metric": "f1",
          "panel": "Q",
          "spectrum": "Mx",
          "value": -0.007174930926426626
        }
      },
      "forecast": {
        "max_abs": 0.0006861664580695148,
        "worst": {
          "cal": "L16",
          "db": 20,
          "gate": 3,
          "kind": "Added",
          "method": "B2-TimeOnly+Protect",
          "metric": "forecast",
          "panel": "Q",
          "spectrum": "Mx",
          "value": -0.0006861664580695148
        }
      },
      "weak": {
        "max_abs": 0.0,
        "worst": {
          "cal": "L16",
          "db": 20,
          "gate": 3,
          "kind": "Added",
          "method": "B2-TimeOnly+Protect",
          "metric": "weak",
          "panel": "Q",
          "spectrum": "Mx",
          "value": 0.0
        }
      }
    },
    "lo": {
      "energy": {
        "max_abs": 2.1825438456524182e-08,
        "worst": {
          "cal": "L16",
          "db": 30,
          "gate": 3,
          "kind": "Added",
          "method": "B2-TimeOnly+Protect",
          "metric": "energy",
          "panel": "Q",
          "spectrum": "Mx",
          "value": -2.1825438456524182e-08
        }
      },
      "f1": {
        "max_abs": 0.018336252231721417,
        "worst": {
          "cal": "L16",
          "db": 20,
          "gate": 3,
          "kind": "Added",
          "method": "B2-TimeOnly+Protect",
          "metric": "f1",
          "panel": "Q",
          "spectrum": "Mx",
          "value": -0.018336252231721417
        }
      },
      "forecast": {
        "max_abs": 0.0006154958776214414,
        "worst": {
          "cal": "L16",
          "db": 20,
          "gate": 3,
          "kind": "Added",
          "method": "B2-TimeOnly+Protect",
          "metric": "forecast",
          "panel": "Q",
          "spectrum": "Mx",
          "value": -0.0006154958776214414
        }
      },
      "weak": {
        "max_abs": 0.0,
        "worst": {
          "cal": "L16",
          "db": 20,
          "gate": 3,
          "kind": "Added",
          "method": "B2-TimeOnly+Protect",
          "metric": "weak",
          "panel": "Q",
          "spectrum": "Mx",
          "value": 0.0
        }
      }
    }
  }
}
```

Wsingle / SC-MC 基线最大复现偏差为 4.83e-11 pp。
本轮处理波形 187776 条，其中 gamma=0 旁路 27648 条。

## 结论

EB-Calib 已完成零训练冻结验证，等待人工审核 Q guard 是否突破 38–40/40。
