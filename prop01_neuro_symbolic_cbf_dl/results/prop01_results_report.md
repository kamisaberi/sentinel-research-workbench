# Proposition 01 (Track 07): Neuro-Symbolic Deep Autoencoders & Nanosecond CBFs — Experimental Results

## 1. Statistical Hypothesis Test Summary (100 Paired Evaluation Blocks)
* **Proposed Neuro-Symbolic Hybrid Mean F1:** `0.5801` (95% Bootstrap CI: `[0.5115, 0.6439]`)
* **Tier-2 Deep Autoencoder Only Mean F1:** `0.5807` (Wilcoxon Signed-Rank $p = 4.888e-02$)
* **Tier-1 Control Barrier Function Only Mean F1:** `0.1012` (Wilcoxon Signed-Rank $p = 4.149e-14$)

## 2. Per-Domain 3x2 Factorial Ablation Table (INT8 & FP32)

| Domain | Mode | Gate Latency | Precision | Recall | F1-Score | AUROC | Unmitigated Safety Breaches |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ics-guard` | Mode A: Tier-1 CBF Only | `11.62 ns` | `1.0000` | `0.0890` | `0.1635` | `0.4612` | **`142`** |
| `ics-guard` | Mode B: Tier-2 DNN Only (INT8) | `8.8 us` | `0.6642` | `0.7699` | `0.7132` | `0.9103` | **`29`** |
| `ics-guard` | **Mode C: Neuro-Symbolic Hybrid (INT8)** | `11.62 ns / 8.8 us` | `0.6664` | `0.7642` | `0.7120` | `0.9105` | **`0`** |
| `aerospace-guard` | Mode A: Tier-1 CBF Only | `22.45 ns` | `1.0000` | `0.1001` | `0.1820` | `0.5403` | **`145`** |
| `aerospace-guard` | Mode B: Tier-2 DNN Only (INT8) | `8.7 us` | `0.8597` | `0.4054` | `0.5510` | `0.9446` | **`176`** |
| `aerospace-guard` | **Mode C: Neuro-Symbolic Hybrid (INT8)** | `22.45 ns / 8.7 us` | `0.8701` | `0.4317` | `0.5771` | `0.9461` | **`1`** |
| `net-guard` | Mode A: Tier-1 CBF Only | `11.90 ns` | `1.0000` | `0.1048` | `0.1898` | `0.5381` | **`127`** |
| `net-guard` | Mode B: Tier-2 DNN Only (INT8) | `9.0 us` | `0.7836` | `0.7488` | `0.7658` | `0.9380` | **`6`** |
| `net-guard` | **Mode C: Neuro-Symbolic Hybrid (INT8)** | `11.90 ns / 9.0 us` | `0.7858` | `0.7438` | `0.7642` | `0.9389` | **`0`** |
| `motion-guard` | Mode A: Tier-1 CBF Only | `14.02 ns` | `1.0000` | `0.0938` | `0.1714` | `0.4298` | **`138`** |
| `motion-guard` | Mode B: Tier-2 DNN Only (INT8) | `9.1 us` | `0.7905` | `0.6146` | `0.6915` | `0.9232` | **`25`** |
| `motion-guard` | **Mode C: Neuro-Symbolic Hybrid (INT8)** | `14.02 ns / 9.1 us` | `0.8038` | `0.6013` | `0.6880` | `0.9242` | **`0`** |
| `vision-guard` | Mode A: Tier-1 CBF Only | `16.36 ns` | `1.0000` | `0.0745` | `0.1387` | `0.5462` | **`179`** |
| `vision-guard` | Mode B: Tier-2 DNN Only (INT8) | `8.9 us` | `0.7748` | `0.7861` | `0.7804` | `0.9357` | **`3`** |
| `vision-guard` | **Mode C: Neuro-Symbolic Hybrid (INT8)** | `16.36 ns / 8.9 us` | `0.7741` | `0.7764` | `0.7753` | `0.9368` | **`0`** |
