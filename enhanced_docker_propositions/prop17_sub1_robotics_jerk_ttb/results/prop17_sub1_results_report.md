# Proposition 17 Subject #1 (`prop17_sub1_robotics_jerk_ttb`): Collaborative & Surgical Robotics Kinematic Jerk Guard

## Executive Thesis Scorecard
- **Live Docker Twin:** `60_dl_survival_ttb_robotics` (`10.240.160.0/24`, `motion-guard` `14.02 ns`, `28_cobot_iso13849_governor`)
- **Corpus Scale:** `21,600` RK4 frames (`360` episodes across `6` robotic kinematic regimes, `W=12`, `24` features)
- **Proposed $\text{TTB}$ MAE:** **`7.69 ms`** (`-97.2%` vs. Linear `271.64 ms`, Wilcoxon $p = 1.953e-03$; vs. GRU $p = 2.324e-01$)
- **Censoring-Aware Harrell's C-Index:** **`0.9950`** | **Integrated Brier Score (IBS):** **`0.0112`** | **ORT Latency:** **`13.79 us`**
- **Split-Conformal Calibration (90% Target):** Empirical Coverage = **`87.59%`** | Margin $\hat{q} = 8.97$ ms | Width = `27.18 ms`
- **Closed-Loop 3-Stage CBF Mitigation:** Zero-Breach Interception = **`73.3%`** | Mechanical Jerk Reduction = **`-71.5%`** (`69.9` vs `245.0 m/s^3`) | Safe False-Trip = **`0.0%`**

## 1. 6-Model Robotics Survival, Concordance, IBS & ONNX Runtime Benchmark

| Survival Model | TTB MAE ($\downarrow$) | $\Delta$ vs. Linear | C-Index ($\uparrow$) | IBS ($\downarrow$) | Jerk Red. | ORT Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Proposed RK4-Physics-TCN** | `7.69 ms` | `-97.2%` | `0.9950` | `0.0112` | `-84.7%` | `13.79 us` |
| Causal GRU Survival ($W=12$) | `7.37 ms` | `-97.3%` | `0.9957` | `0.0111` | `-84.7%` | `11.88 us` |
| DeepHit Discrete (Lee et al.) | `12.12 ms` | `-95.5%` | `0.9928` | `0.0119` | `-84.3%` | `5.62 us` |
| DeepSurv MLP (Katzman et al.) | `14.16 ms` | `-94.8%` | `0.9894` | `0.0113` | `-84.2%` | `5.31 us` |
| CoxPH Linear Survival | `305.94 ms` | `+12.6%` | `0.8806` | `0.4322` | `-60.3%` | `3.95 us` |
| Naive Linear Extrapolation | `271.64 ms` | Baseline | `0.8530` | `0.0248` | `-63.1%` | `0.25 us` |

## 2. Closed-Loop 3-Stage Robotic CBF Mitigation Policy Comparison (120 Episodes)

| Mitigation Policy | Zero-Breach Interception | Peak Jerk | Jerk Reduction | Safe False-Trip | Mean Lead Time |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Policy_A_Reactive_STO_Slam` | `0.0%` | `245.0 m/s^3` | `-0.0%` | `0.0%` | `0.0 ms` |
| `Policy_B_Linear_TTB` | `58.9%` | `114.7 m/s^3` | `-53.2%` | `0.0%` | `58.9 ms` |
| `Policy_C_Proposed_Conformal_CBF` | `73.3%` | `69.9 m/s^3` | `-71.5%` | `0.0%` | `93.4 ms` |
