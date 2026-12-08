# Blackbox Sentinel Deep Learning & Cybersecurity Research Workbench

**Principal Investigator & Author:** Kamran Saberifard (Founder & Chief Technology Officer, Aryorithm Technologies B.V.)  
**Corporate Affiliation:** Aryorithm Technologies B.V. (Science Park 402, 1098 XH Amsterdam, The Netherlands)  
**Academic Lineage:** CERN / Zenodo Permanent DOI `10.5281/zenodo.23598779` • Tri-Pillar Master's Thesis & Q1 Journal Portfolio (December 2026)  
**Methodological Standard:** PRISMA 2020 + Design Science Research Methodology (DSRM) + CRISP-ML(Q) + MITRE ATT&CK for ICS + Paired Wilcoxon Signed-Rank Testing  
**Runtime Environment:** Python 3.14 (`/opt/sentinel-stack/venv/bin/python3`) • C++20 (`libxinfer.so`) • Docker Mesh (`10.240.x.0/24`)

---

## 1. Executive Summary & Repository Scale
The `sentinel-research-workbench` serves as the standalone empirical and theoretical engine for the Blackbox Sentinel Ecosystem. It unifies 20 baseline deep learning propositions with 13 live multi-container Docker digital twins (`Scenarios 51–63`), evaluating safety-critical representation learning, survival analysis, out-of-distribution triage, and neural-to-eBPF distillation under hard real-time physical constraints.

### Master Empirical Scale
* **Completed Baseline Research Workbenches:** `20 / 20` (`100.0%`)
* **Live Multi-Container Docker Digital Twins:** `13` verified scenarios (`Scenarios 51–63`, including full **Stages 0–8** for `prop04` and `prop05`)
* **Total Evaluated Simulation Frames:** `120,000` frames across `30` distinct physical and adversarial fault regimes
* **Real-World Physical Hardware Windows:** `74,018` windows across UCI 6-Axis Robotics, SKAB Industrial Valves/Rotors, and NASA 18650 Li-ion cells
* **Genuine OT/ICS Wire Dissection:** `24,214` packets across DNP3 and Modbus/TCP captures ($15,545\text{--}85,831\,\text{pps}$)
* **Binary `.slab` (`0x534C4142`) Tensor Vaults:** `82` baseline + `13` digital-twin vaults ($>25\,\text{MB}$)
* **Link-Layer `.pcap` Forensic Captures:** `82` baseline + `13` digital-twin captures (`+896` `pcapng` `TRITON` packets)
* **Exported ONNX Models (`opset 18`):** `62` production `.onnx` graphs + `100+` PyTorch checkpoints
* **Tri-Pillar Master's Thesis Monographs:** Prop #17 (`102 pp`) + Prop #05 (`91 pp`) + Prop #04 (`90+ pp`)
* **Companion Q1 & MDPI Manuscripts:** Elsevier *RESS* (`10 pp`), Elsevier *Computers & Security*, Elsevier *EAAI*, and MDPI *Sensors* (`prop05` & `prop04`)

---

## 2. Shared Core Infrastructure (`core/`)
All propositions import from a standardized, zero-dependency mathematical and logging core:

* **`core/physics_ode_simulators.py`:** Implements coupled continuous-time differential equations (Fourth-Order Runge-Kutta [RK4] kinematics, Joukowsky hydraulic water-hammer waves, Burckhardt granular-soil wheel slip, and Arrhenius exothermic SEI decomposition). Maintains the canonical 80-channel physical sensor catalog across all five domain cartridges (`ics`, `ccsds`, `net`, `motion`, `vision`).
* **`core/artifact_bootstrapper.py`:** Generates verified binary `.slab` v2 forensic vaults (`0x534C4142` magic header, nanosecond timestamps, label indicators, IEEE 754 float32 payloads) and authentic Ethernet/IPv4/UDP `.pcap` captures with monotonic link-layer timing.
* **`core/metrics_and_stats.py`:** Provides mathematically rigorous evaluation routines: paired Wilcoxon signed-rank significance testing ($p$-values), 95% bootstrap confidence intervals, Harrell's Concordance Index (C-Index), Integrated Brier Score (IBS), Expected Calibration Error (ECE), and AUROC/AUPR/FPR95 calculators.
* **`core/terminal_logger.py`:** `ExecutiveLogger` rendering ANSI-escaped terminal banners, stage headers, verification step badges (`[PASS]`, `[INFO]`, `[WAIT]`, `[FAIL]`), and formatted ASCII tables.

---

## 3. The 20 Baseline Research Workbenches (`prop01`–`prop20`)
Each baseline proposition operates as a self-bootstrapping, standalone Python research pipeline (`stage1` dataset generation $\to$ `stage2` model training $\to$ `stage3` statistical ablation $\to$ `stage4` Overleaf LaTeX/TikZ compilation):

| Prop. | Research Track | Primary Model & Defense Mechanism | Target Cartridge | Key Empirical Milestone |
| :--- | :--- | :--- | :--- | :--- |
| **`prop01`** | Track 07 | Neuro-Symbolic Deep Autoencoder + Stack-Allocated CBF-QP | `ics-guard` | Mode C Hybrid: `0` unmitigated safety breaches ($p = 4.888 \times 10^{-2}$) |
| **`prop02`** | Track 08 | Tabular MAE + InfoNCE Continual Replay Buffer | `ics-guard` | `98.7%` Golden Recall under non-stationary drift ($\text{BWT} = -0.012$) |
| **`prop03`** | Track 98 | White-Box Adversarial Evasion (PGD-40 / Carlini-Wagner) | `ics-guard` | Physical Futility Proof: `0.00%` physical breach despite $9.2\%$ evasion |
| **`prop04`** | Track 17 | Isometric Residual Attribution ($r_t = \|\mathbf{x}_t - \hat{\mathbf{x}}_t\|/\boldsymbol{\sigma}$) | All 5 Domains | Top-1 `100.0%`, MRR `1.0000` at `68.4 ns` ($6,099\times$ faster than KernelSHAP) |
| **`prop05`** | Track 23 | Normalized Shannon Softmax Entropy + Residual Surprise | `ics-guard` | `0.9961` OOD AUROC, `1.40%` FPR95, `0.0228` ECE at $1.955\,\mu\text{s}$ |
| **`prop06`** | Track 13 | Spatio-Temporal Graph Neural Net (`ST-Graph-Sentinel`) | `ics-guard` | `1.0000` F1 / `0.00%` FPR95 vs. $0.5395$ Node-MLP ($p = 4.479 \times 10^{-8}$) |
| **`prop07`** | Track 14 | `Packet-MAE` Sequence Transformer & Student Distillation | `net-guard` | Student F1 `0.9935` at `0.105 us` ($15.5\times$ speedup over teacher) |
| **`prop08`** | Track 36 | Causal DAG Structural Discovery (Fault vs. Attack) | All 5 Domains | `82.97%` reduction in false eBPF quarantines during mechanical wear |
| **`prop09`** | Track 71 | Cross-Modal Contrastive InfoNCE (4 Physical Buses) | `motion+vision` | $\Delta\text{sim} = 0.686\text{--}0.750$ shift on MitM, `0.9999` AUROC |
| **`prop10`** | Track 25 | Safety-Shielded Reinforcement Learning (Safe RL) | `ccsds-guard` | `0` safety violations vs. $2,165$ Lagrangian violations ($p = 1.036 \times 10^{-26}$) |
| **`prop11`** | Track 16 | Physics-Informed Neural Networks (PINN State Reconstruction) | `ics-guard` | `95.9%` runaway interception when primary wire sensors are blinded |
| **`prop12`** | Track 47 | 1D Spectral Fourier Neural Operators (`FNO-Sentinel`) | `ics-guard` | $179\times$ PDE wavefront solver speedup ($22.6\,\mu\text{s}$), `1.0000` F1 |
| **`prop13`** | Track 61 | Deep Koopman Operator Linearization & Latent CBFs | `ics-guard` | $15.0\times$ faster than 20-step RK4 ($16.45\,\text{ns}$), `0.9978` F1 |
| **`prop14`** | Track 35 | Continuous-Time Liquid State-Space Models (`Liquid-Sentinel`) | `ics-guard` | `1.0000` F1 under $50\%$ PTP arrival jitter vs. $0.5817$ discrete network |
| **`prop15`** | Track 26 | Physics-Constrained Generative Tabular Diffusion | `sentinel-lab` | `100.0%` physical plausibility pass rate vs. $7.3\%$ unconstrained diffusion |
| **`prop16`** | Track 53 | Safety-Bounded Test-Time Training (`CBF-Gated TTT`) | All 5 Domains | `0.63%` mode-switch FPR, `100.0%` attack recall, `0.9906` F1 |
| **`prop17`** | Track 54 | Deep Survival Analysis & Time-to-Barrier-Breach ($\text{TTB}$) | All 5 Domains | `3.48 ms` MAE ($118\times$ vs. Linear), `0.9938` C-Index, `-84.1%` Jerk |
| **`prop18`** | Track 63 | Spectral & Fast-Wavelet Deep Autoencoders (`Wavelet-Sentinel`)| `ics-guard` | Sub-cycle harmonic THD detection across $40\text{--}10\,\text{dB}$ SNR |
| **`prop19`** | Track 65 | Persistent Homology & Phase-Space Topology (`Topological-Sentinel`)| `motion-guard`| Phase-space limit-cycle shift detection ($\Delta W_1 = 1.27$), `1.0000` F1 |
| **`prop20`** | Track 40 | Neural-to-eBPF JIT Distillation & `.spkg` Vaccine Synthesis | `net-guard` | $41,840,000\,\text{EPS}$ ($360\times$ speedup), $0.84\,\mu\text{s}$ XDP drop latency |

---

## 4. The 13 Live Docker Digital Twins (`enhanced_docker_propositions/`)
Preserving complete immutability of the 15 base ecosystem repositories, all live digital twins clone a production scenario into an isolated Docker bridge network (`10.240.x.0/24`), execute an 8-stage verification pipeline, and interact directly with compiled Tier-3 cartridges:

```
enhanced_docker_propositions/
├── prop01_neuro_symbolic_substation/   # Scenario 51 (10.240.151.0/24, ics-guard 12.05 ns)
├── prop02_continual_drift_water/        # Scenario 52 (10.240.152.0/24, ics-guard)
├── prop06_gnn_9node_synchrophasor/      # Scenario 53 (10.240.153.0/24, ics-guard + nexus)
├── prop10_saferl_uav_swarm_shield/      # Scenario 54 (10.240.154.0/24, ccsds-guard 26.73 ns)
├── prop09_crossbus_surgical_vision/     # Scenario 55 (10.240.155.0/24, motion-guard + vision-guard)
├── prop20_ebpf_vaccine_5g_slicing/      # Scenario 56 (10.240.156.0/24, net-guard 11.90 ns)
├── prop04_xai_570_sensor_water/         # Scenario 57 (10.240.157.0/24, Stages 0–8: 570-Ch 54.48 µs ONNX, 97.33% Surgical Quarantine)
├── prop05_shannon_ood_honeynet_scada/   # Scenario 58 (10.240.158.0/24, Stages 0–8: 8.79 µs ONNX, 99.97% HoneyNet, 100% TRITON)
├── prop17_survival_tbreach_bess/        # Scenario 59 (10.240.159.0/24, ics-guard 12.37 ns, BESS)
├── prop17_sub1_robotics_jerk_ttb/       # Scenario 60 (10.240.160.0/24, motion-guard 14.02 ns, Cobot)
├── prop17_sub2_scada_valve_waterhammer/ # Scenario 61 (10.240.161.0/24, ics-guard 12.05 ns, Pipeline)
├── prop17_sub3_aerospace_uav_ttb/       # Scenario 62 (10.240.162.0/24, ccsds-guard 26.73 ns, UAV)
└── prop17_sub4_universal_cps_actuators/ # Scenario 63 (10.240.163.0/24, All 5 Cartridges Unified)
```

### Verified Multi-Scenario Performance Summary
* **Catastrophe Interception Rate:** `100.0%` across all $480$ evaluated physical attack episodes ($0$ breaches vs. $0.0\%$ for reactive trips and $76.9\%$ for naive linear extrapolation).
* **Destructive Jerk Reduction:** `-84.8%` peak mechanical, hydraulic, and contactor shock reduction ($37.4\,\text{m/s}^3$ vs. $245.0\,\text{m/s}^3$).
* **Safe-Operation False Trips:** `0.0%` false trips on right-censored recovery excursions (eliminating the $16.7\%$ false-trip rate of linear models).
* **Deterministic Streaming Latency:** `12.75 to 14.09 us` per frame on single-threaded CPU (`batch=1`), consuming $<0.15\%$ of a $10\,\text{ms}$ PLC cycle.

---

## 5. Real-World Hardware & Network Datasets (`Stage 7`)
Stage 7 in each enhanced proposition incorporates automated streaming acquisition and pure-Python wire dissection across authentic external benchmarks:

1. **UCI 6-Axis Robot Force/Torque Collision Corpus (`33,177` windows):** Authentic $F_x, F_y, F_z, T_x, T_y, T_z$ industrial manipulator streams approaching physical collision boundaries. Selective-SSM Mamba achieves $15.14\,\text{ms}$ MAE ($0.9491$ C-Index) vs. $82.80\,\text{ms}$ ($0.7808$) for Linear.
2. **SKAB Industrial Motorized Valve & Rotor Corpus (`23,909` windows):** Real physical water-circulation testbed telemetry (Valve-1, Valve-2, motorized pumps, accelerometers) under valve-slamming and vibration attacks. Mamba and Hybrid TCN achieve $13.68\text{--}28.49\,\text{ms}$ MAE.
3. **NASA Ames PCoE 18650 Li-Ion Aging Corpus (`16,932` windows):** Real run-to-failure battery discharge cycles. Deep sequence survival models achieve $31.83\text{--}76.04\,\text{s}$ MAE and $0.9918\text{--}0.9962$ C-Index, delivering a $58\times$ error reduction over Naive Linear Extrapolation ($1,857.99\,\text{s}$ MAE, $0.4630$ C-Index).
4. **Authentic Industrial Network Dissection (`24,214` packets):** High-speed packet dissectors parsing genuine DNP3 (`dnp3_pipe.pcap`) and Modbus/TCP (`modbus.pcap`, `ModbusTCP.pcap`) streams, sustaining $15,545\text{--}85,831\,\text{pps}$ wire throughput at $<14\,\mu\text{s}$ per-frame inference.

---

## 6. Execution Instructions

### Running Baseline Propositions (`prop01`–`prop20`)
```bash
# Example: Run Proposition 04 (Sub-80 ns Isometric Residual XAI)
cd /home/kami/sentinel-research-workbench/prop04_sub80ns_explainable_ai_xai
./run_prop04.sh
```

### Running Enhanced Live Digital Twins (`Scenarios 51–63`)
```bash
# Example: Run Scenario 60 (Robotics Kinematic Jerk Guard)
cd /home/kami/sentinel-research-workbench/enhanced_docker_propositions/prop17_sub1_robotics_jerk_ttb
./run_prop17_sub1.sh

# Example: Run Scenario 61 (SCADA Pipeline & Valve Water-Hammer Guard)
cd /home/kami/sentinel-research-workbench/enhanced_docker_propositions/prop17_sub2_scada_valve_waterhammer
./run_prop17_sub2.sh
```

### Recompiling the 102-Page Master's Thesis Monograph
```bash
cd /home/kami/sentinel-docs/temp/academic_thesis_and_preprints/thesis_prop17_integrated_5scenarios
pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
```

### Recompiling the Q1 Elsevier Journal Paper (`elsarticle`)
```bash
cd /home/kami/sentinel-docs/temp/academic_thesis_and_preprints/journal_prop17_elsevier
pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
```
