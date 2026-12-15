# Blackbox Sentinel — Master Cyber-Physical & AI Research Workbench

**Author & Chief Systems Architect:** Kamran Saberifard  
**Institutional Affiliation:** Mehr Astan University (Astaneh-ye Ashrafiyeh, Iran)  
**Contact:** `kamran.saberifard@stu.mehrastan.ac.ir` (Primary) | `kamran.saberifard@aryorithm.com` | `kamisaberi@gmail.com`  
**Scholarly Lineage:** CERN/Zenodo `10.5281/zenodo.23598779` • SSRN `10.2139/ssrn.7753821` • `Sentinel-50-CPS v1.0.0` • `Sentinel-CPS-Qual v2.0` (`36/36 PASS`) & `v3.0` (`50/50 PASS`, `6.3 MB`)  
**Runtime Environment:** Python 3.14 (`/opt/sentinel-stack/venv/bin/python3`) • C++20 (`/usr/local/lib/lib*_guard.so`, `libxinfer.so`, `libblackbox.so`) • Isolated Single-Core Profiling (`taskset -c 0`, kernel `VmHWM`)

---

## Executive Overview
This workbench houses the complete empirical research, comparative benchmarking, industrial qualification, formal verification, and live multi-container digital-twin portfolio of **Blackbox Sentinel**:
* **7 Same-Machine Comparative Benchmark Suites (`Projects #0–#6`):** Executed head-to-head against peer-reviewed and industrial SOTA baselines under `taskset -c 0`, yielding **49 cleanly compiled official-template manuscripts** archived under `/home/kami/sentinel-docs/temp/academic_thesis_and_preprints/`.
* **Deep Industrial Qualification (`industrial_qualification_suite/`):** `36 / 36 [PASS]` in both `shadow-audit` and `closed-loop-hil` modes (extended to **`50 / 50 [PASS]`** in standalone `/home/kami/sentinel-cps-qual-v3/`).
* **Formal Verification, Coverage-Guided Fuzzing & Soak Hardening (`formal_fuzz_soak_assurance/`):** `1,250,000` `libFuzzer`+`ASan`+`UBSan` mutations across 19 C++20 protocol parsers (`0` crashes/UB), `SymPy 1.14.0` Grönwall/Lie CBF proofs (`0` residual), `17/17` IEEE-754 boundary oracle, and `5,000,000`-frame zero-allocation soak (`16.95–19.58 ns` mean, `0` hot-path heap allocs).
* **28 Live Multi-Container Docker Digital Twins (`enhanced_docker_propositions/`):** Scenarios `51–78` validating all 20 foundational propositions (`prop01`–`prop20`) plus flagship Stages 0–8 pillars (`prop04`, `prop05`, `prop17`, `prop21`, `prop22`, `prop24`, `prop26`).

---

## 1. Same-Machine Comparative Benchmark Suites (7 Folders — Projects #0 through #6)

| Project | Folder Name | Size | Research Domain & Public Corpora | Primary Entrypoint | Verbatim Verified Headline Results (Disk JSON) | Archived 7-PDF Suite (`/home/kami/sentinel-docs/temp/academic_thesis_and_preprints/...`) |
| :---: | :--- | :---: | :--- | :--- | :--- | :--- |
| **#0** | `same_machine_public_benchmark/` | `1.9 GB` | **Unified OT Wire, Flow/ASDU & HIL CPS**<br>`HAI 23.05` (86ch), `BATADAL` (43ch), `SKAB` (8ch), `4SICS` (246k pkts), `ELECTRON IEC-104` | `run_all_benchmarks_and_papers.sh` | **#1 Point-F1** on `BATADAL` (`0.4868`), `HAI_test1` (`0.2050`), `HAI_test2` (`0.3036`, $p=0.03125$) in `39.26 µs` ONNX (`58.3 MB` RSS); `547.5 ns` `libics_guard.so` (`100.0%` RFC-valid unsafe catch); `1.0000` IEC-104 ASDU F1 (`8.52 µs`). | `same_machine_ot_cps_benchmark_papers/` |
| **#1** | `same_machine_kernel_ebpf_benchmark/` | `1.9 GB` | **Kernel eBPF/XDP, `W^X` & `.slab` Vault**<br>`BETH` eBPF (1.14M rows), 120k XDP flood, 500k vault events | `run_all_kernel_benchmarks_and_papers.sh` | Real XDP drops at **`43.4 ns/pkt`** (`0.0 MB` RSS, `1,024.0×` vs. single-core Suricata); native 5G GTP-U guard `13.22 ns`; **`100.0%` sync `W^X` `SIGKILL`** (`0.0%` exploit survival vs. `100.0%` on Auditd/Falco/Tetragon); `.slab` CAS `3.68M EPS` (`100.0%` tamper catch). | `same_machine_kernel_ebpf_benchmark_papers/` |
| **#2** | `same_machine_genai_guardrail_benchmark/` | `898 MB` | **Industrial GenAI Copilot Guardrails**<br>6 prompt/physics regimes, `HAI 23.05`, `BATADAL`, `NASA 18650`, `SKAB`, `UCI` | `run_all_genai_benchmark.sh` | `Sentinel_TRiSM_CBF` ONNX at **`87.37 µs`** mean / `194.50 µs` P99 (`132.84 MB` RSS) + `130.0 ns` `aryo trism` + `12.1 ns` `libics_guard.so` (vs. `41,195 µs` / `1,371 MB` DeBERTa); `HAI 23.05` HIL **`0.9933` F1 & `0.00%` UPAR** ($p=0.001953$). | `same_machine_genai_copilot_benchmark_papers/` |
| **#3** | `same_machine_realtime_xai_benchmark/` | `121 MB` | **Real-Time Edge XAI & CBF Counterfactuals**<br>`HAI 23.05` (86ch), `ELECTRON ASDU` (111ch), `Loghub BGL` (128ch), `Industrial` (570ch) | `run_all_xai_benchmarks_and_papers.sh` | Amortized Neural Shapley ONNX in **`22.37–53.34 µs`** (`59.9–60.1 MB` RSS, `2,215.4×` vs. `Captum KernelSHAP`); Surgical Quarantine `94.19%` uptime & `99.99%` risk drop; `SentinelCF_CBF_ONNX` **`100.0%` CBF feasibility in `6.97 µs`** (`3,453×–4,899×` vs. Wachter/DiCE/CEM). | `same_machine_realtime_xai_benchmark_papers/` |
| **#4** | `same_machine_wifi_csi_health_benchmark/` | `2.7 GB` | **Contactless Wi-Fi CSI Elderly Cyber-Health**<br>`Zenodo 25020011` (361,888 pkts), `HuggingFace aselya9185` (15,678 windows) | `runners/` | `vision-guard` `ShmRing` **`16.01 ns`** (`0.0 MB` disk leak); `motion-guard` CBF **`12.83 ns`** (`50.3%` jerk cut); Zenodo frailty-drift FQR `98.24% -> 0.53%` (`0.9889` F1), Jamming `0.9944` F1, Replay `0.9765` F1 (`62.76 µs`); HF activity `51.32 µs` (`60.4 MB` RSS); TRiSM `0.00%` UPAR (`72.15 µs`). | `same_machine_wifi_csi_health_papers/` |
| **#5** | `project5_aerospace_robotics_benchmark/` | `36 MB` | **Space Telecommand & Cobot Safety**<br>`NASA Europa Clipper`, `NASA MSL` (55ch), 1 kHz Cobot, EtherCAT/CAN-FD, Mars Rover | `run_all_project5.sh` | 1 kHz Cobot `MotionGuard_Cpp20` **`3.28 µs`** (`0.0%` deadline miss vs. `70.7%` breach on static clamp); EtherCAT/CAN-FD `100.0%` unsafe semantic catch (`0.33 µs`); `NASA Europa Clipper` `ccsds-guard` **`22.68 ns`** native; Mars Rover Slip CBF **`12.12 ns`** (`0.0%` rollover breach). | `project5_aerospace_robotics_benchmark_papers/` |
| **#6** | `same_machine_soc_siem_benchmark/` | `2.5 GB` | **Sovereign SOC / SIEM / `.slab` Vault**<br>`Loghub BGL` (4.75M lines), `HDFS v1` (11.18M lines), `24,059` Suricata OT alerts | `run_all_soc_benchmarks_and_papers.sh` | `.slab` CAS **`2.62M EPS`** (`15.26 MB` / 500k events); Kill-Chain correlation `24,059 -> 6` incidents (**`4,009.8×` compression**, `100.0%` recall, `6.97 ms`); Sync C++20 SOAR **`4.39 µs`** (`0.0%` unsafe leak, `110.8×–133.3×` vs. Wazuh/Webhook); SOC XAI `10.10 µs` (`57.45 MB` RSS). | `same_machine_soc_siem_benchmark_papers/` |

---

## 2. Qualification, Formal Assurance & Live Docker Digital Twins (3 Folders)

| Folder Name | Size | Role & Scope | Primary Entrypoint | Verified Outcome & Provenance |
| :--- | :---: | :--- | :--- | :--- |
| `industrial_qualification_suite/` | `1.8 MB` | **Deep Six-Layer Industrial Qualification Platform (`v2.0`)** — 4 RK4 nonlinear plants, 5 binary OT protocols, native `libics_guard.so`, live `mock_plc`, OS `SIGKILL` failover (`4.70 ms`), 9-page FAT/SAT Dossier PDF. | `./build_and_run_all.sh` | **`36 / 36 [PASS]`** in both `shadow-audit` and `closed-loop-hil` modes; 23-page SSRN Technical Report (`preprint_industrial_qualification_v2/main.pdf`); extended to `50/50 [PASS]` in `/home/kami/sentinel-cps-qual-v3/` (`6.3 MB`). |
| `formal_fuzz_soak_assurance/` | `11 MB` | **Objective 4 (P2) Formal Verification, Fuzzing & Soak Suite** — Isolated `libFuzzer`+`ASan`+`UBSan`, `SymPy 1.14.0` Nagumo CBF proofs, compiled C++20 IEEE-754 oracle, and 5M-frame zero-allocation soak. | `/home/kami/sentinel-docs/build_and_run_assurance_p2.py` | **`1,250,000`** fuzz mutations across 19 C++20 parsers (`0` crashes/UB); Grönwall bound `h0*exp(-alpha*t)>=0` & Rover Lie residual `0`; **`17/17`** IEEE-754 oracle; **`5,000,000`** soak frames with **`0`** hot heap allocs (`16.95–19.58 ns` mean, `0` FD leaks). |
| `enhanced_docker_propositions/` | `265 MB` | **28 Live Multi-Container Docker Digital Twins (`Scenarios 51–78`)** — Isolated `/24` bridge subnets (`10.240.x.0/24`) covering all 5 domain cartridges, all 20 baseline propositions, plus Stages 0–8 flagships (`prop04`, `prop05`, `prop17` 5-domain, `prop21`, `prop22`, `prop24`, `prop26`). | Per-twin `run_*.sh` / `README.md` | Full 5-cartridge live container verification (`prop04` `96.33%` XAI, `prop05` `8.79 µs` OOD, `prop17` `-84.8%` jerk, `prop21` `100%` CBF-CF, `prop22` `0.9827` F1 / `2.81%` FQR, `prop24` `100%` watermark, `prop26` `0.00%` UPAR). |

---

## 3. The 20 Foundational Research Proposition Workbenches (`prop01`–`prop20`)

Every baseline proposition follows a self-bootstrapping 4-stage pipeline (`stage1` dataset generation $ightarrow$ `stage2` PyTorch/ONNX training $ightarrow$ `stage3` comparative ablation $ightarrow$ `stage4` LaTeX/figure compilation):

| Prop | Folder Name | Size | Research Focus & Core Mechanism | Entrypoint |
| :---: | :--- | :---: | :--- | :--- |
| **01** | `prop01_neuro_symbolic_cbf_dl/` | `9.8 MB` | Neuro-Symbolic Autoencoders coupled with nanosecond Control Barrier Functions (CBFs) (`3x2` factorial ablation). | `./run_prop01.sh` |
| **02** | `prop02_continual_tabular_mae_infonce/` | `4.2 MB` | Continual Tabular Masked Autoencoder (MAE) + Contrastive InfoNCE under 4-regime drift. | `./run_prop02.sh` |
| **03** | `prop03_whitebox_adversarial_futility/` | `7.2 MB` | White-Box Adversarial Futility against PGD-40 and Carlini-Wagner $L_2$ evasion attacks. | `./run_prop03.sh` |
| **04** | `prop04_sub80ns_explainable_ai_xai/` | `4.5 MB` | Sub-80 ns Isometric Residual Explainable AI (XAI) vs. SHAP and LIME. | `./run_prop04.sh` |
| **05** | `prop05_shannon_entropy_ood_triage/` | `9.0 MB` | Calibrated Shannon Entropy Out-of-Distribution (OOD) Zero-Day Triage & HoneyNet diversion. | `./run_prop05.sh` |
| **06** | `prop06_spatiotemporal_graph_gnn/` | `13 MB` | 9-Node Spatio-Temporal Graph Neural Network (`Graph-Sentinel`) for wide-area synchrophasors. | `./run_prop06.sh` |
| **07** | `prop07_packet_mae_sequence_transformer/` | `7.2 MB` | Packet-MAE Sequence Transformer Distillation (`3x3` compression ablation). | `./run_prop07.sh` |
| **08** | `prop08_causal_fault_vs_attack/` | `6.8 MB` | Pearl's Structural Causal Model (SCM) disentangling benign physical wear/faults from cyber-attacks. | `./run_prop08.sh` |
| **09** | `prop09_crossbus_multimodal_infonce/` | `5.5 MB` | 4-Bus Cross-Modal Contrastive InfoNCE Alignment detecting single-bus sensor spoofing. | `./run_prop09.sh` |
| **10** | `prop10_safe_rl_cbf_shield/` | `2.5 MB` | Nanosecond CBF-Shielded Safe Deep Reinforcement Learning under adversarial perturbation. | `./run_prop10.sh` |
| **11** | `prop11_pinn_sensor_blinding_reconstruction/` | `5.0 MB` | Physics-Informed Neural Networks (PINN) for Stuxnet-style sensor-blinding state reconstruction. | `./run_prop11.sh` |
| **12** | `prop12_fourier_neural_operator_pde/` | `6.1 MB` | 1D Spectral Fourier Neural Operators (`FNO-Sentinel`) vs. FEM and MLP for PDE dynamics. | `./run_prop12.sh` |
| **13** | `prop13_deep_koopman_latent_cbf/` | `8.5 MB` | Deep Koopman Operator Linearization ($K^k$ lookahead CBF) preventing nonlinear momentum traps. | `./run_prop13.sh` |
| **14** | `prop14_liquid_ssm_irregular_telemetry/` | `3.4 MB` | Continuous-Time Liquid State-Space Models (`Liquid-Sentinel`) for irregular jittery telemetry. | `./run_prop14.sh` |
| **15** | `prop15_physics_constrained_diffusion/` | `8.3 MB` | Physics-Constrained Tabular Denoising Diffusion boosting imbalanced zero-day recall. | `./run_prop15.sh` |
| **16** | `prop16_cbf_gated_test_time_training/` | `8.0 MB` | Safety-Bounded Test-Time Training (`CBF-Gated TTT`) across multi-regime plant shifts. | `./run_prop16.sh` |
| **17** | `prop17_deep_survival_ttb_hazard/` | `5.7 MB` | Deep Survival Analysis & Time-to-Barrier-Breach (TTB) hazard forecasting and jerk reduction. | `./run_prop17.sh` |
| **18** | `prop18_wavelet_spectral_harmonic_ae/` | `4.1 MB` | Wavelet & Spectral Harmonic Autoencoders (`Wavelet-Sentinel`) for sub-cycle grid distortion. | `./run_prop18.sh` |
| **19** | `prop19_topological_persistent_homology/` | `4.8 MB` | Topological Persistent Homology (`Topological-Sentinel`) detecting limit-cycle attractor shifts. | `./run_prop19.sh` |
| **20** | `prop20_neural_to_ebpf_jit_distillation/` | `6.8 MB` | Autonomous Neural-to-eBPF JIT Vaccine Distillation for line-rate volumetric flood promotion. | `./run_prop20.sh` |

---

## 4. Shared Framework Infrastructure, Reference Archives & Root Utilities (2 Folders + 3 Root Files)

| Path | Size | Purpose |
| :--- | :---: | :--- |
| `core/` | `96 KB` | Shared Python infrastructure (`artifact_bootstrapper.py`, `metrics_and_stats.py`, `physics_ode_simulators.py`, `terminal_logger.py`) imported across `prop01`–`prop20`. |
| `selected_thesis_and_papers/` | `16 KB` | Local working reference pointer (`prop17_survival_tbreach_bess`). All finalized monographs, Q1 journal papers, and 49 comparative PDFs are permanently archived in `/home/kami/sentinel-docs/temp/academic_thesis_and_preprints/`. |
| `MASTER_20_PROPOSITIONS_STUDY_GUIDE.md` | `84 KB` | Consolidated technical study guide covering the theoretical and empirical foundations of `prop01`–`prop20`. |
| `compile_master_20prop_summary.py` | `4 KB` | Aggregates executed JSON scorecards across `prop01`–`prop20` into a unified summary table. |
| `materialize_all_slabs.py` | `4 KB` | Utility script to serialize proposition datasets into binary `.slab` wire-protocol format. |
