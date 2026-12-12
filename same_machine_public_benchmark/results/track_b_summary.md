# Blackbox Sentinel — Same-Machine Public CPS Benchmark Summary (Track B)

**Execution Environment:** `Linux-7.0.0-48-generic-x86_64-with-glibc2.43` | **Pinning:** `taskset -c 0 (single-core isolated subprocess)`

## SKAB_Chronological (`8` channels, `4073` test windows, `1521` attacks)

| Model | Point-F1 | Event-F1 | Range-F1 | PR-AUC | ROC-AUC | FA/Day | Mean TTD (s) | Mean Latency (us) | P99 (us) | Peak RSS (MB) | Legacy PA-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **USAD (KDD '20)** | 0.0052 | 0.1000 | 0.0916 | 0.4266 | 0.5823 | 507.84 | 110.0 | 71.63 | 174.08 | 518.0 | 0.3990 |
| **GDN (AAAI '21)** | 0.0141 | 0.2759 | 0.2908 | 0.4238 | 0.5439 | 710.97 | 124.5 | 71.13 | 224.46 | 523.5 | 0.9922 |
| **TranAD (VLDB '22)** | 0.0540 | 0.2424 | 0.3533 | 0.4643 | 0.5770 | 846.39 | 101.5 | 161.76 | 313.05 | 526.1 | 0.9909 |
| **AnomalyTrans. (ICLR '22)** | 0.0091 | 0.6667 | 0.3610 | 0.4162 | 0.5708 | 135.42 | 142.2 | 248.47 | 550.57 | 526.9 | 0.9987 |
| **Sentinel Pure-ONNX** | 0.0013 | 0.2222 | 0.0958 | 0.3959 | 0.5411 | 135.42 | 300.0 | 27.56 | 106.16 | 57.9 | 0.3983 |
| **Sentinel Unified (C++20+ONNX)** | 0.0013 | 0.2222 | 0.0958 | 0.3959 | 0.5411 | 135.42 | 300.0 | 27.56 | 106.16 | 57.9 | 0.3983 |

*10-Block Paired Wilcoxon $p$-values (`Sentinel_Unified` vs. Baselines):* `{'USAD': 1.0, 'GDN': 0.125, 'TranAD': 0.03125, 'AnomalyTransformer': 0.0625}`

## BATADAL (`43` channels, `4162` test windows, `219` attacks)

| Model | Point-F1 | Event-F1 | Range-F1 | PR-AUC | ROC-AUC | FA/Day | Mean TTD (s) | Mean Latency (us) | P99 (us) | Peak RSS (MB) | Legacy PA-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **USAD (KDD '20)** | 0.0167 | 0.0800 | 0.0677 | 0.0595 | 0.5145 | 0.12 | 122400.0 | 114.04 | 192.30 | 520.1 | 0.4027 |
| **GDN (AAAI '21)** | 0.4833 | 0.1000 | 0.1196 | 0.5495 | 0.8397 | 0.55 | 41760.0 | 118.77 | 346.52 | 524.0 | 0.7240 |
| **TranAD (VLDB '22)** | 0.3181 | 0.0292 | 0.0655 | 0.5051 | 0.8936 | 2.02 | 4320.0 | 171.12 | 361.92 | 526.0 | 0.3776 |
| **AnomalyTrans. (ICLR '22)** | 0.1060 | 0.0441 | 0.1037 | 0.0683 | 0.4240 | 1.32 | 15120.0 | 231.88 | 446.97 | 526.6 | 0.5081 |
| **Sentinel Pure-ONNX** | 0.4868 | 0.3030 | 0.3907 | 0.4515 | 0.8023 | 0.14 | 15840.0 | 30.01 | 49.36 | 58.0 | 0.9182 |
| **Sentinel Unified (C++20+ONNX)** | 0.4868 | 0.3030 | 0.3907 | 0.4521 | 0.8023 | 0.14 | 15840.0 | 30.01 | 49.36 | 58.0 | 0.9182 |

*10-Block Paired Wilcoxon $p$-values (`Sentinel_Unified` vs. Baselines):* `{'USAD': 0.0625, 'GDN': 1.0, 'TranAD': 1.0, 'AnomalyTransformer': 0.1875}`

## HAI_23.05_test1 (`86` channels, `53985` test windows, `2981` attacks)

| Model | Point-F1 | Event-F1 | Range-F1 | PR-AUC | ROC-AUC | FA/Day | Mean TTD (s) | Mean Latency (us) | P99 (us) | Peak RSS (MB) | Legacy PA-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **USAD (KDD '20)** | 0.0575 | 0.3158 | 0.1395 | 0.1118 | 0.4962 | 3.39 | 99.0 | 204.62 | 571.16 | 522.3 | 0.3140 |
| **GDN (AAAI '21)** | 0.1098 | 0.2581 | 0.1580 | 0.2450 | 0.7205 | 22.02 | 88.5 | 202.56 | 398.38 | 524.8 | 0.3744 |
| **TranAD (VLDB '22)** | 0.1047 | 0.6512 | 0.0079 | 0.4955 | 0.7679 | 25.41 | 0.0 | 206.33 | 714.87 | 526.2 | 0.1047 |
| **AnomalyTrans. (ICLR '22)** | 0.0533 | 0.0078 | 0.0680 | 0.0469 | 0.2897 | 6035.67 | 16.3 | 301.75 | 756.88 | 526.8 | 0.3461 |
| **Sentinel Pure-ONNX** | 0.2050 | 0.3200 | 0.3470 | 0.2986 | 0.8379 | 83.01 | 78.8 | 39.26 | 109.79 | 58.3 | 0.9348 |
| **Sentinel Unified (C++20+ONNX)** | 0.2050 | 0.3200 | 0.3470 | 0.2996 | 0.8379 | 83.01 | 78.8 | 39.26 | 109.79 | 58.3 | 0.9348 |

*10-Block Paired Wilcoxon $p$-values (`Sentinel_Unified` vs. Baselines):* `{'USAD': 0.02734, 'GDN': 0.2031, 'TranAD': 0.1309, 'AnomalyTransformer': 0.01953}`

## HAI_23.05_test2 (`86` channels, `230385` test windows, `8403` attacks)

| Model | Point-F1 | Event-F1 | Range-F1 | PR-AUC | ROC-AUC | FA/Day | Mean TTD (s) | Mean Latency (us) | P99 (us) | Peak RSS (MB) | Legacy PA-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **USAD (KDD '20)** | 0.0577 | 0.1075 | 0.0638 | 0.0646 | 0.5153 | 19.46 | 201.6 | 204.62 | 571.16 | 522.3 | 0.4433 |
| **GDN (AAAI '21)** | 0.2018 | 0.1681 | 0.1602 | 0.2020 | 0.6245 | 27.63 | 61.4 | 202.56 | 398.38 | 524.8 | 0.5747 |
| **TranAD (VLDB '22)** | 0.1293 | 0.2909 | 0.3430 | 0.2566 | 0.6437 | 21.80 | 34.9 | 206.33 | 714.87 | 526.2 | 0.1895 |
| **AnomalyTrans. (ICLR '22)** | 0.0305 | 0.0121 | 0.0518 | 0.0376 | 0.3770 | 1068.02 | 51.2 | 301.75 | 756.88 | 526.8 | 0.3759 |
| **Sentinel Pure-ONNX** | 0.2985 | 0.1385 | 0.2054 | 0.2634 | 0.6774 | 68.89 | 44.6 | 39.26 | 109.79 | 58.3 | 0.6032 |
| **Sentinel Unified (C++20+ONNX)** | 0.3036 | 0.1385 | 0.2098 | 0.2682 | 0.6775 | 68.89 | 44.6 | 39.26 | 109.79 | 58.3 | 0.6032 |

*10-Block Paired Wilcoxon $p$-values (`Sentinel_Unified` vs. Baselines):* `{'USAD': 0.03125, 'GDN': 0.03125, 'TranAD': 1.0, 'AnomalyTransformer': 0.03125}`
