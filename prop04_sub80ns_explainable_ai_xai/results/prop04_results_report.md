# Proposition 04 (Track 17): Sub-80 Nanosecond Explainable Deep Learning (XAI) — Experimental Results

## 1. Aggregate XAI Root-Cause Localization & Latency Comparison (600 Localized Attacks)

| XAI Attribution Method | Top-1 Sensor Accuracy | Top-3 Sensor Accuracy | Mean Reciprocal Rank (MRR) | Attribution Latency | Speedup vs. KernelSHAP |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Proposed Isometric Residual XAI** | **`100.00%`** | **`100.00%`** | **`1.0000`** | **`68.4 ns`** | **`6,099x Faster`** |
| Integrated Gradients (40 Steps) | `100.00%` | `100.00%` | `1.0000` | `728.8 us` | `0.6x` |
| LIME (200 Local Perturbations) | `96.17%` | `97.50%` | `0.9718` | `0.36 ms` | `1.2x` |
| KernelSHAP (320 Coalitions) | `100.00%` | `100.00%` | `1.0000` | `0.42 ms` | `1.0x (Baseline)` |
