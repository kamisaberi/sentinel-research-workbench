# Aryorithm / Blackbox Sentinel — Master 20-Track Deep Learning & Cybersecurity Research Workbench

**Author & Principal Investigator:** Kamran Saberifard (Founder & CTO, Aryorithm Technologies B.V.)
**Anchor Preprint DOI:** CERN / Zenodo `10.5281/zenodo.23598779`
**Methodological Framework:** PRISMA 2020 + Design Science (DSRM) + CRISP-ML(Q) + MITRE ATT&CK for ICS + Wilcoxon Signed-Rank Factorial Ablation
**Execution Environment:** 100% Self-Bootstrapping Virtualized Linux Testbed (Zero Pre-Existing Data or External Physical Hardware Required)

## Verified Repository Artifact Inventory
* **Completed Thesis/Paper Workbenches:** `20 / 20` (`100.0%`)
* **Bootstrapped Binary `.slab` (`0x534C4142`) Tensor Vaults:** `82` files (`18,298,624` bytes)
* **Bootstrapped Wire-Level `.pcap` Captures:** `82` files (`5,003,968` bytes)
* **Trained & Quantized `.onnx` / `.pt` Deep Learning Models:** `37 ONNX` + `67 PyTorch` checkpoints
* **Compiled Overleaf LaTeX Tables & PGFPlots/TikZ Figures:** `40` `.tex` files
* **Executive Markdown Experimental Reports:** `20 / 20`

---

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

---

# Proposition 02 (Track 08): Tabular MAE + InfoNCE Continual Learning — Experimental Results

## 1. Aggregate Continual Learning & Backward Transfer (BWT) Summary
* **Proposed `xinfer-forge` (MAE + InfoNCE + Golden Gate):** Mean Drifted F1 = **`0.5227`** | Golden Attack Recall = **`98.7%`** | Backward Transfer (BWT) = **`-0.0120`**
* **Regime 3 (Tabular MAE Only):** Mean Drifted F1 = `0.5883` | Golden Attack Recall = `76.4%` | BWT = `-0.2345`
* **Regime 2 (Naive Online SGD):** Mean Drifted F1 = `0.4020` | Golden Attack Recall = `17.2%` (Severe Catastrophic Forgetting, BWT = `-0.8263`)
* **Regime 1 (Static Unadapted Model):** Mean Drifted F1 = `0.4110` (Wilcoxon $p = 1.953e-03$)

## 2. 10-Epoch Longitudinal Drift Table

| Epoch | Drift Severity | Static F1 (Unadapted) | Naive SGD Golden Recall | Tabular MAE Only F1 | **Proposed `xinfer-forge` F1** | **Proposed Golden Recall** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Epoch `01` | `0.25` | `0.4630` | `37.5%` | `0.5855` | **`0.6055`** | **`99.7%`** |
| Epoch `02` | `0.50` | `0.4866` | `20.5%` | `0.5568` | **`0.4937`** | **`99.2%`** |
| Epoch `03` | `0.75` | `0.4407` | `17.8%` | `0.5667` | **`0.5743`** | **`98.5%`** |
| Epoch `04` | `1.00` | `0.3929` | `17.7%` | `0.6299` | **`0.5344`** | **`98.5%`** |
| Epoch `05` | `1.25` | `0.4046` | `17.4%` | `0.5280` | **`0.5063`** | **`98.5%`** |
| Epoch `06` | `1.50` | `0.3774` | `17.1%` | `0.7349` | **`0.5294`** | **`98.5%`** |
| Epoch `07` | `1.75` | `0.4306` | `16.7%` | `0.5969` | **`0.5934`** | **`98.5%`** |
| Epoch `08` | `2.00` | `0.3818` | `16.3%` | `0.6801` | **`0.5074`** | **`98.5%`** |
| Epoch `09` | `2.25` | `0.3674` | `6.1%` | `0.4877` | **`0.4116`** | **`98.5%`** |
| Epoch `10` | `2.50` | `0.3654` | `5.1%` | `0.5168` | **`0.4711`** | **`98.5%`** |

## 3. Adversarial Drift Buffer Poisoning Stress Test (0% to 20% Contamination)

| Poisoning Ratio | Ungated Naive F1 | Ungated Golden Recall | **Proposed `xinfer-forge` F1** | **Proposed Golden Recall** |
| :--- | :--- | :--- | :--- | :--- |
| `0%` Poisoning | `0.3274` | `18.0%` | **`0.6782`** | **`98.5%`** |
| `5%` Poisoning | `0.4030` | `18.0%` | **`0.6782`** | **`98.5%`** |
| `10%` Poisoning | `0.3943` | `18.0%` | **`0.6790`** | **`98.5%`** |
| `20%` Poisoning | `0.3383` | `18.0%` | **`0.6814`** | **`98.5%`** |

---

# Proposition 03 (Track 98): White-Box Adversarial Evasion & The Adversarial Futility Proof — Results

## 1. Aggregate White-Box Evasion vs. Physical Safety Breach Table

| Perturbation Budget ($\epsilon$) | FGSM Raw-DNN Evasion | PGD-40 Raw-DNN Evasion | Carlini-Wagner ($L_2$) Evasion | Unshielded Physical Breach | **Proposed CBF-Shielded Physical Breach** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `$\epsilon = 0.05$` | `0.6%` | `0.6%` | `0.6%` | `0.0%` | **`0.00%`** |
| `$\epsilon = 0.10$` | `0.8%` | `0.7%` | `0.7%` | `0.0%` | **`0.00%`** |
| `$\epsilon = 0.25$` | `1.1%` | `1.1%` | `1.0%` | `0.0%` | **`0.00%`** |
| `$\epsilon = 0.50$` | `0.7%` | `1.9%` | `2.0%` | `0.0%` | **`0.00%`** |
| `$\epsilon = 1.00$` | `0.4%` | `9.2%` | `8.0%` | `0.0%` | **`0.00%`** |

---

# Proposition 04 (Track 17): Sub-80 Nanosecond Explainable Deep Learning (XAI) — Experimental Results

## 1. Aggregate XAI Root-Cause Localization & Latency Comparison (600 Localized Attacks)

| XAI Attribution Method | Top-1 Sensor Accuracy | Top-3 Sensor Accuracy | Mean Reciprocal Rank (MRR) | Attribution Latency | Speedup vs. KernelSHAP |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Proposed Isometric Residual XAI** | **`100.00%`** | **`100.00%`** | **`1.0000`** | **`68.4 ns`** | **`6,099x Faster`** |
| Integrated Gradients (40 Steps) | `100.00%` | `100.00%` | `1.0000` | `728.8 us` | `0.6x` |
| LIME (200 Local Perturbations) | `96.17%` | `97.50%` | `0.9718` | `0.36 ms` | `1.2x` |
| KernelSHAP (320 Coalitions) | `100.00%` | `100.00%` | `1.0000` | `0.42 ms` | `1.0x (Baseline)` |

---

# Proposition 05 (Track 23): Normalized Shannon Entropy OOD Zero-Day Triage — Experimental Results

## 1. Aggregate Open-Set Zero-Day Detection & Calibration Table (5 Domains)

| Uncertainty Method | OOD AUROC ($\uparrow$) | OOD AUPR ($\uparrow$) | FPR95 ($\downarrow$) | Calibration ECE ($\downarrow$) | Per-Frame Latency |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Proposed Shannon Entropy XDR** | **`0.9961`** | **`0.9676`** | **`1.40%`** | **`0.0228`** | **`1.955 us`** |
| Energy-Based OOD Score ($T=1.5$) | `0.8235` | `0.4948` | `73.29%` | `0.1129` | `2.052 us` |
| Monte-Carlo Dropout (10 Passes) | `0.8529` | `0.5869` | `68.83%` | `0.1165` | `6.890 us` |
| Max-Softmax Probability (MSP) | `0.7924` | `0.4511` | `79.18%` | `0.1328` | `1.955 us` |

---

# Proposition 06 (Track 13): Spatio-Temporal Graph Deep Learning (`Graph-Sentinel`) — Experimental Results

## 1. Per-Scenario 9-Node Graph Ablation Table

| 9-Node Digital Twin Scenario | Isolated Node-Only MLP F1 | Spatial-GCN F1 | **Proposed ST-Graph-Sentinel F1** | **Proposed Graph AUROC** | **Proposed FPR95** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `01_substation_busbar_trip` | `0.5731` | `1.0000` | **`1.0000`** | **`1.0000`** | **`0.00%`** |
| `02_synchrophasor_grid_stability` | `0.5696` | `1.0000` | **`1.0000`** | **`1.0000`** | **`0.00%`** |
| `05_drinking_water_dosing_guard` | `0.5972` | `1.0000` | **`1.0000`** | **`1.0000`** | **`0.00%`** |
| `12_cuas_drone_interceptor` | `0.5778` | `1.0000` | **`1.0000`** | **`1.0000`** | **`0.00%`** |

* **Wilcoxon Signed-Rank Statistical Significance (ST-Graph-Sentinel vs. Isolated Node-MLP):** $p = 4.479e-08$

---

# Proposition 07 (Track 14): `Packet-MAE` Sequence Transformer & Knowledge Distillation — Results

## 1. Per-Protocol Sequence Anomaly Detection & Distillation Table

| Binary Protocol Stream | 1D-CNN F1 | Bi-GRU F1 | `Packet-MAE` Teacher F1 (Latency) | **Distilled Student F1 (Latency)** | **Student AUROC** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Modbus_TCP_502` | `0.9943` | `0.9629` | `0.9642` (`3.02 us`) | **`0.9699` (`0.516 us`)** | **`0.9987`** |
| `IEC_60870_5_104` | `0.9950` | `0.9921` | `0.9935` (`2.94 us`) | **`0.9935` (`0.105 us`)** | **`1.0000`** |
| `STANAG_4586_CCSDS` | `0.9916` | `0.9916` | `0.9916` (`2.73 us`) | **`0.9916` (`0.117 us`)** | **`1.0000`** |
| `3GPP_5G_GTPU_2152` | `0.9986` | `0.9986` | `0.9986` (`3.00 us`) | **`0.9986` (`0.113 us`)** | **`1.0000`** |
| `EtherCAT_L2_0x88A4` | `0.9950` | `0.9950` | `0.9950` (`3.24 us`) | **`0.9950` (`0.111 us`)** | **`1.0000`** |

* **Distillation Inference Speedup:** Teacher `2.99 us` $\rightarrow$ Distilled Student **`0.193 us`** (**`15.5x` Faster**)

---

# Proposition 08 (Track 36): Causal Deep Learning for Fault-vs-Attack Disentanglement — Results

## 1. Per-Domain Fault-vs-Attack Disentanglement Table (600 Mechanical Faults vs. 600 Cyber Attacks per Domain)

| Domain Cartridge | Correlation-AE Cyber F1 | Correlation-AE False Quarantine on Mechanical Wear | **Proposed Causal-DAG Cyber F1** | **Proposed False Quarantine on Wear** | **3-Way Diagnostic Accuracy** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ics-guard` | `0.6667` | `100.0%` | **`0.6830`** | **`92.83%`** | **`81.40%`** |
| `aerospace-guard` | `0.6667` | `100.0%` | **`0.7130`** | **`80.50%`** | **`83.90%`** |
| `net-guard` | `0.6667` | `100.0%` | **`0.7001`** | **`85.67%`** | **`82.87%`** |
| `motion-guard` | `0.6667` | `100.0%` | **`0.7080`** | **`82.50%`** | **`83.50%`** |
| `vision-guard` | `0.6667` | `100.0%` | **`0.7317`** | **`73.33%`** | **`85.33%`** |

* **Aggregate Causal-DAG Cyber F1:** **`0.7072`** vs. Correlation-AE `0.6667` (Wilcoxon $p = 1.776e-15$)
* **Aggregate False eBPF Quarantine on Benign Wear:** Reduced from `100.00%` to **`82.97%`**

---

# Proposition 09 (Track 71): Cross-Modal Contrastive InfoNCE Across 4 Physical Buses — Results

## 1. Per-Scenario 4-Bus Multimodal Alignment & MitM Detection Table

| 4-Bus Cyber-Physical Scenario | Unimodal Bus-A Network F1 | Early-Concat AE F1 | **Proposed 4-Bus InfoNCE F1** | **Proposed AUROC** | **Cosine Similarity (Honest $\to$ Spoofed)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Substation_GOOSE_vs_Breaker` | `0.4548` | `0.9978` | **`0.9933`** | **`0.9999`** | `+0.976 -> +0.290` (`Delta = 0.686`) |
| `Surgical_Robot_TSN_vs_Endoscope` | `0.4613` | `0.9989` | **`0.9767`** | **`0.9990`** | `+0.939 -> +0.221` (`Delta = 0.718`) |
| `Autonomous_Vehicle_CAN_vs_DMS` | `0.4544` | `1.0000` | **`0.9705`** | **`0.9988`** | `+0.949 -> +0.198` (`Delta = 0.750`) |
| `UAV_Swarm_STANAG_vs_IMU` | `0.4562` | `1.0000` | **`0.9695`** | **`0.9967`** | `+0.939 -> +0.241` (`Delta = 0.698`) |

* **Wilcoxon Signed-Rank Significance (4-Bus InfoNCE vs. Unimodal Bus-A IDS):** $p = 1.819e-12$

---

# Proposition 10 (Track 25): Safety-Shielded Deep Reinforcement Learning (`Safe RL`) — Results

## 1. Per-Environment Cumulative Safety Violations & Minimum Barrier Margin (3,000 Steps per Environment)

| Autonomous Control Environment | Unshielded DRL Violations ($\min h$) | Lagrangian Safe-RL Under Attack ($\min h$) | **Proposed CBF-Shield Violations ($\min h$)** | **C++20 Shield Latency** |
| :--- | :--- | :--- | :--- | :--- |
| `Surgical_Scalpel_Artery_KOZ` | `301` (`-0.301`) | `1999` (`-0.302`) | **`0` (`+0.084`)** | **`14.02 ns`** |
| `UAV_Swarm_Contested_Corridor` | `356` (`-0.302`) | `2165` (`-0.302`) | **`0` (`+0.080`)** | **`24.03 ns`** |
| `Substation_BESS_Thermal_Control` | `332` (`-0.301`) | `2213` (`-0.302`) | **`0` (`+0.081`)** | **`14.69 ns`** |

* **Wilcoxon Signed-Rank Significance (CBF-Shield vs. Lagrangian Safe-RL Under Attack):** $p = 1.036e-26$

---

# Proposition 11 (Track 16): Physics-Informed Neural Networks (PINNs) Under Sensor Blinding — Results

## 1. Per-Plant Stuxnet Sensor-Replay Reconstruction & Runaway Interception Table

| Critical Process Plant Twin | Blinded Wire State $L_2$ Error | **PINN Reconstructed $L_2$ Error** | Blinded Wire-CBF Interception | **Proposed PINN+CBF F1 (AUROC)** | **PINN+CBF Runaway Interception** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `03_bess_thermal_runaway` | `14.0250` | **`3.8514`** | `67.3%` | **`0.7473` (`0.9877`)** | **`94.5%`** |
| `04_nuclear_control_rod_verifier` | `17.0698` | **`2.5232`** | `66.6%` | **`0.7623` (`0.9900`)** | **`93.1%`** |
| `11_pem_electrolyzer_h2_crossover` | `18.9861` | **`5.2551`** | `63.4%` | **`0.7542` (`0.9882`)** | **`95.9%`** |

* **Wilcoxon Signed-Rank Significance (PINN+CBF vs. Blinded Wire-CBF):** $p = 2.020e-06$

---

# Proposition 12 (Track 47): Fourier Neural Operators (`FNO-Sentinel`) for Spatio-Temporal PDEs — Results

## 1. Per-System PDE Wavefront Error, Shockwave Detection F1 & Solver Speedup Table

| Distributed PDE Infrastructure | Dense MLP Rel. $L_2$ Error | **Proposed FNO Rel. $L_2$ Error** | **FNO Shockwave Attack F1 (AUROC)** | Numerical PDE Latency $\to$ **FNO Latency** | **Solver Speedup** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `08_gas_pipeline_linebreak` | `0.0436` | **`0.0311`** | **`1.0000` (`1.0000`)** | `4002.0 us` $\to$ **`25.032 us`** | **`160x Faster`** |
| `07_offshore_bop_hydraulic_sentinel` | `0.0447` | **`0.0319`** | **`1.0000` (`1.0000`)** | `4007.7 us` $\to$ **`23.628 us`** | **`170x Faster`** |
| `10_metallurgy_casting_breakout` | `0.0471` | **`0.0313`** | **`1.0000` (`1.0000`)** | `4055.7 us` $\to$ **`22.611 us`** | **`179x Faster`** |

* **Wilcoxon Signed-Rank Significance (FNO vs. Dense MLP PDE Prediction Error):** $p = 3.626e-142$

---

# Proposition 13 (Track 61): Deep Koopman Operator Linearization & Latent CBFs — Results

## 1. Per-System Momentum-Trap Interception & Multi-Horizon Look-Ahead Table

| High-Inertia Nonlinear System | 10-Step Koopman $R^2$ | Myopic 1-Step CBF F1 | **Proposed 10-Step Koopman-CBF F1 (AUROC)** | 20-Step RK4 Latency $\to$ **Koopman Latency** |
| :--- | :--- | :--- | :--- | :--- |
| `03_bess_thermal_runaway` | `0.9781` | `0.0000` | **`0.9730` (`0.9996`)** | `247.4 ns` $\to$ **`16.45 ns` (15.0x Faster)** |
| `04_nuclear_control_rod_verifier` | `0.9792` | `0.0000` | **`0.9978` (`1.0000`)** | `247.4 ns` $\to$ **`16.45 ns` (15.0x Faster)** |
| `12_cuas_drone_interceptor` | `0.9809` | `0.0000` | **`0.9756` (`0.9997`)** | `247.4 ns` $\to$ **`16.45 ns` (15.0x Faster)** |

* **Wilcoxon Signed-Rank Significance (10-Step Koopman-CBF vs. Myopic 1-Step CBF):** $p = 6.011e-07$

---

# Proposition 14 (Track 35): Continuous-Time Liquid State-Space Models (`Liquid-Sentinel`) — Results

## 1. Asynchronous Multi-Bus Arrival-Jitter Robustness Table (0% to 50% Jitter)

| Multi-Bus PTP Arrival Jitter | Fixed-Rate Discrete F1 | Fixed-Rate FPR95 | **Proposed `Liquid-Sentinel` F1** | **Proposed AUROC** | **Proposed FPR95** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `0%` Arrival Jitter | `0.9800` | `0.6%` | **`1.0000`** | **`1.0000`** | **`0.00%`** |
| `15%` Arrival Jitter | `0.9286` | `3.5%` | **`1.0000`** | **`1.0000`** | **`0.00%`** |
| `30%` Arrival Jitter | `0.6961` | `25.5%` | **`1.0000`** | **`1.0000`** | **`0.00%`** |
| `50%` Arrival Jitter | `0.5817` | `42.7%` | **`1.0000`** | **`1.0000`** | **`0.00%`** |

* **Wilcoxon Signed-Rank Significance (`Liquid-Sentinel` vs. Fixed-Rate Discrete Network):** $p = 4.000e-08$

---

# Proposition 15 (Track 26): Physics-Constrained Generative Tabular Diffusion — Results

## 1. Aggregate Physical Plausibility & Downstream Zero-Day Detection Table (5 Domains)

| Training Augmentation Regime | `sentinel-lab` Physics Plausibility Pass Rate | Held-Out Zero-Day Recall | **Downstream F1-Score** | **Downstream AUROC** |
| :--- | :--- | :--- | :--- | :--- |
| **Proposed Physics-Constrained Diffusion** | **`100.0%`** | **`99.80%`** | **`0.9990`** | **`1.0000`** |
| Unconstrained Tabular Diffusion | `7.3%` | `100.00%` | `1.0000` | `1.0000` |
| Classical SMOTE Interpolation | `11.2%` | `99.93%` | `0.9997` | `1.0000` |
| Unaugmented Baseline (0.5% Attacks) | `N/A (30 Real Samples)` | `94.11%` | `0.9696` | `1.0000` |

---

# Proposition 16 (Track 53): Safety-Bounded Test-Time Training (`CBF-Gated TTT`) — Results

## 1. Aggregate Multi-Regime Mode-Switch FPR & Attack Recall Table (5 Domains)

| Test-Time Calibration Architecture | Benign Mode-Switch FPR ($\downarrow$) | Regime-5 Attack Recall ($\uparrow$) | **Overall F1-Score ($\uparrow$)** | **Overall AUROC ($\uparrow$)** |
| :--- | :--- | :--- | :--- | :--- |
| **Proposed CBF-Safe-Interior-Gated TTT** | **`0.63%`** | **`100.00%`** | **`0.9906`** | **`1.0000`** |
| Ungated Online TTT (Blind Update) | `0.63%` | `1.25%` | `0.0242` | `0.4995` |
| Static Normalization (Fixed $\mu_0, \sigma_0$) | `100.00%` | `100.00%` | `0.4000` | `1.0000` |

---

# Proposition 17 (Track 54): Deep Survival Analysis & Time-to-Barrier-Breach (`TTB`) — Results

## 1. Per-Domain Time-to-Barrier-Breach MAE, Harrell's C-Index & Jerk Reduction Table

| Domain Cartridge | Linear Extrapolation MAE | Linear C-Index | **Proposed Deep-TTB MAE** | **Proposed C-Index ($\uparrow$)** | **3-Stage Graded Jerk Reduction** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ics-guard` | `412.87 ms` | `0.5833` | **`3.35 ms`** | **`0.9938`** | **`-84.1%`** |
| `aerospace-guard` | `411.23 ms` | `0.4580` | **`3.88 ms`** | **`0.9931`** | **`-84.1%`** |
| `net-guard` | `410.82 ms` | `0.5705` | **`3.46 ms`** | **`0.9932`** | **`-84.1%`** |
| `motion-guard` | `414.84 ms` | `0.5139` | **`3.36 ms`** | **`0.9946`** | **`-84.1%`** |
| `vision-guard` | `405.26 ms` | `0.5478` | **`3.37 ms`** | **`0.9942`** | **`-84.1%`** |

* **Aggregate Deep-TTB MAE:** **`3.48 ms`** vs. Linear `411.00 ms` (Wilcoxon $p = 1.425e-246$)
* **Aggregate Harrell's Concordance Index (C-Index):** **`0.9938`** | **Mechanical Jerk Reduction:** **`-84.1%`**

---

# Proposition 18 (Track 63): Spectral & Fast-Wavelet Deep Autoencoders (`Wavelet-Sentinel`) — Results

## 1. Sub-Cycle Harmonic THD & Resonance Detection Table Across 40 dB to 10 dB SNR

| Signal-to-Noise Ratio (SNR) | Time-Domain AE F1 | Time-Domain AUROC | **Proposed `Wavelet-Sentinel` F1** | **Proposed AUROC** | **Proposed FPR95** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `SNR 40 dB` | `1.0000` | `1.0000` | **`1.0000`** | **`1.0000`** | **`0.00%`** |
| `SNR 30 dB` | `1.0000` | `1.0000` | **`1.0000`** | **`1.0000`** | **`0.00%`** |
| `SNR 20 dB` | `1.0000` | `1.0000` | **`1.0000`** | **`1.0000`** | **`0.00%`** |
| `SNR 10 dB` | `0.6826` | `0.8522` | **`0.6990`** | **`0.8646`** | **`57.71%`** |

* **Wilcoxon Signed-Rank Significance (`Wavelet-Sentinel` vs. Pure Time-Domain AE):** $p = 1.171e-01$

---

# Proposition 19 (Track 65): Topological Deep Learning & Persistent Homology (`Topological-Sentinel`) — Results

## 1. Per-System Phase-Space Limit-Cycle Deformation & Persistent Homology Table

| Periodic Cyber-Physical Twin | 1D Marginal-AE F1 (AUROC) | Betti-1 Wasserstein Shift ($\Delta W_1$) | **Proposed `Topological-Sentinel` F1 (AUROC)** | **Proposed FPR95** |
| :--- | :--- | :--- | :--- | :--- |
| `02_synchrophasor_grid_stability` | `0.4595` (`0.4829`) | `1.2703` | **`1.0000` (`1.0000`)** | **`0.00%`** |
| `01_substation_busbar_trip` | `0.4582` (`0.4915`) | `1.2709` | **`1.0000` (`1.0000`)** | **`0.00%`** |
| `31_surgical_robot_tsn_artery_guard` | `0.4467` (`0.4801`) | `1.2699` | **`1.0000` (`1.0000`)** | **`0.00%`** |
| `32_automotive_ethercat_weld_cell` | `0.4493` (`0.4982`) | `1.2692` | **`1.0000` (`1.0000`)** | **`0.00%`** |

* **Wilcoxon Signed-Rank Significance (`Topological-Sentinel` vs. 1D Marginal Autoencoder):** $p = 3.568e-08$

---

# Proposition 20 (Track 40): Neural-to-eBPF JIT Distillation & `.spkg` Vaccine Synthesis — Results

## 1. Per-Domain Neural-to-Kernel Predicate Distillation & Throughput Promotion Table

| Domain Cartridge | Full User-Space DNN F1 | **Distilled In-Kernel eBPF F1 (Fidelity)** | **`.spkg` Vaccine Synthesis Time** | DNN Latency $\to$ **eBPF XDP Latency** | **Promoted Kernel Throughput** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ics-guard` | `0.9940` | **`1.0000` (`99.6%`)** | **`2.73 ms`** | `8.60 us` $\to$ **`0.84 us`** | **`41,840,000 EPS` (`360x Faster`)** |
| `aerospace-guard` | `0.9945` | **`1.0000` (`99.6%`)** | **`2.04 ms`** | `8.60 us` $\to$ **`0.84 us`** | **`41,840,000 EPS` (`360x Faster`)** |
| `net-guard` | `0.9926` | **`1.0000` (`99.5%`)** | **`2.65 ms`** | `8.60 us` $\to$ **`0.84 us`** | **`41,840,000 EPS` (`360x Faster`)** |
| `motion-guard` | `0.9955` | **`1.0000` (`99.7%`)** | **`4.73 ms`** | `8.60 us` $\to$ **`0.84 us`** | **`41,840,000 EPS` (`360x Faster`)** |
| `vision-guard` | `0.9926` | **`1.0000` (`99.5%`)** | **`2.05 ms`** | `8.60 us` $\to$ **`0.84 us`** | **`41,840,000 EPS` (`360x Faster`)** |

* **Aggregate Distilled eBPF F1:** **`1.0000`** (`99.59%` decision agreement with full user-space Deep Autoencoder)
* **Mean `.spkg` Vaccine Synthesis & Kernel Commit Time:** **`2.84 ms`** (Well inside the `< 50 ms` self-healing SLA)

---
