# Candidate F (`prop05_shannon_ood_honeynet_scada`): Live Digital Twin Shannon Entropy OOD & HoneyNet Triage

- **Parent Baseline:** Proposition 05 (Track 23 — Normalized Shannon Entropy OOD Zero-Day Triage)
- **Live Docker Scenario:** `58_dl_shannon_ood_honeynet` (`10.240.158.0/24`, `ics-guard`)
- **HoneyNet Zero-Day Capture Recall:** `100.00%` (`786/786` Triton/Stuxnet zero-days isolated)
- **Benign False-Redirection Rate:** `1.53%`
- **Wilcoxon AUROC Significance (10 Folds, vs. MSP):** `p = 1.000e+00`

## 1. Open-Set Zero-Day OOD Detection & Calibration Comparison

| Uncertainty Method | OOD AUROC ($\uparrow$) | OOD AUPR ($\uparrow$) | FPR95 ($\downarrow$) | Calibration ECE ($\downarrow$) | Latency/Frame |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Proposed Shannon Entropy XDR** | **`1.0000`** | **`1.0000`** | **`0.00%`** | **`0.0309`** | **`11.268 us`** |
| Energy-Based OOD Score ($T=1.5$) | `1.0000` | `1.0000` | `0.00%` | `0.1212` | `11.831 us` |
| Monte-Carlo Dropout (10 Passes) | `1.0000` | `1.0000` | `0.00%` | `0.1188` | `6.265 us` |
| Max-Softmax Probability (MSP) | `1.0000` | `1.0000` | `0.00%` | `0.1426` | `11.268 us` |
