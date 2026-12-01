# Proposition 05 (Track 23): Normalized Shannon Entropy OOD Zero-Day Triage — Experimental Results

## 1. Aggregate Open-Set Zero-Day Detection & Calibration Table (5 Domains)

| Uncertainty Method | OOD AUROC ($\uparrow$) | OOD AUPR ($\uparrow$) | FPR95 ($\downarrow$) | Calibration ECE ($\downarrow$) | Per-Frame Latency |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Proposed Shannon Entropy XDR** | **`0.9961`** | **`0.9676`** | **`1.40%`** | **`0.0228`** | **`1.955 us`** |
| Energy-Based OOD Score ($T=1.5$) | `0.8235` | `0.4948` | `73.29%` | `0.1129` | `2.052 us` |
| Monte-Carlo Dropout (10 Passes) | `0.8529` | `0.5869` | `68.83%` | `0.1165` | `6.890 us` |
| Max-Softmax Probability (MSP) | `0.7924` | `0.4511` | `79.18%` | `0.1328` | `1.955 us` |
