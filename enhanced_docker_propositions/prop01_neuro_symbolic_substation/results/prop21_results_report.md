# Proposition 21 (Live-Twin Validation of Proposition 01 — Track 07)

**Parent Baseline:** `prop01_neuro_symbolic_cbf_dl` (Track 07: Neuro-Symbolic Deep Autoencoders & Nanosecond CBFs)
**Live Multi-Container Digital Twin:** `51_dl_neuro_symbolic_substation` (`10.240.151.0/24`) loaded with `ics-guard`

## 1. Live Digital Twin 3-Mode Factorial Ablation Table (INT8)

| Defense Architecture Mode | Gate Latency | Precision | Recall | **F1-Score** | **AUROC** | **Unmitigated Breaches** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Mode A: Tier-1 `ics-guard` CBF Only | `12.05 ns` | `1.0000` | `0.6800` | `0.8095` | `0.8318` | `112` (Stealth Missed) |
| Mode B: Tier-2 INT8 Autoencoder Only | `7.6 us` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0` |
| **Mode C: Proposed Neuro-Symbolic Hybrid** | `12.05 ns / 7.6 us` | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`0`** |

* **Wilcoxon Signed-Rank Significance (Hybrid vs. CBF-Only):** $p = 1.953e-03$
