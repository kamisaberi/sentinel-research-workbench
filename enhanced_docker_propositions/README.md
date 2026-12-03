# Enhanced Docker Digital-Twin Propositions (100% 5-Cartridge Coverage)

This directory houses live, multi-container Docker digital-twin validations for six flagship propositions from `/home/kami/sentinel-research-workbench/`. Every twin provisions an isolated `/24` bridge subnet (`10.240.151.0/24` through `10.240.156.0/24`), boots `matrix-nexus` + `matrix-edge-*` + `matrix-device-*` containers, executes live C++20 cartridge verification suites across all **5 domain cartridges**, and tears down cleanly.

| Enhanced Twin Module | Parent Baseline | Live Scenario & Subnet | Bound Cartridge(s) | Key Verified Result | Launcher |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `prop01_neuro_symbolic_substation` | **Prop 01 (Track 07)** | `51_dl_neuro_symbolic_substation (10.240.151.0/24)` | `ics-guard (12.05 ns)` | 1.0000 F1, 1.0000 AUROC, 0 breaches (Wilcoxon p = 1.95e-03) | `bash prop01_neuro_symbolic_substation/run_enhanced_prop01.sh` |
| `prop02_continual_drift_water` | **Prop 02 (Track 08)** | `52_dl_continual_drift_water (10.240.152.0/24)` | `ics-guard (libics_guard.so)` | 0.9832 Mean F1 vs. 0.5299 Static, 100.0% Golden Recall (BWT = +0.0000) | `bash prop02_continual_drift_water/run_enhanced_prop02.sh` |
| `prop06_gnn_9node_synchrophasor` | **Prop 06 (Track 13)** | `53_dl_gnn_9node_synchrophasor (10.240.153.0/24)` | `ics-guard + matrix-nexus (:50051)` | 1.0000 F1 vs. 0.5395 Node-MLP, 0.00% FPR95 (Wilcoxon p = 3.91e-03) | `bash prop06_gnn_9node_synchrophasor/run_enhanced_prop06.sh` |
| `prop10_saferl_uav_swarm_shield` | **Prop 10 (Track 25)** | `54_dl_saferl_uav_swarm (10.240.154.0/24)` | `ccsds-guard (26.73 ns)` | 0 Safety Violations / 3,000 steps vs. 2,178 Lagrangian (p = 2.74e-10) | `bash prop10_saferl_uav_swarm_shield/run_enhanced_prop10.sh` |
| `prop09_crossbus_surgical_vision` | **Prop 09 (Track 71)** | `55_dl_crossbus_surgical_vision (10.240.155.0/24)` | `motion-guard (14.02 ns) + vision-guard (16.36 ns)` | 0.9956 F1 (1.0000 AUROC) vs. 0.4549 Unimodal Bus-A (Delta_sim = 0.687) | `bash prop09_crossbus_surgical_vision/run_enhanced_prop09.sh` |
| `prop20_ebpf_vaccine_5g_slicing` | **Prop 20 (Track 40)** | `56_dl_ebpf_vaccine_5g_upf (10.240.156.0/24)` | `net-guard (11.90 ns) + xdp_drop.o` | 1.0000 Distilled F1 (99.53% fidelity), 3.47 ms .spkg, 581x to 41.84M EPS | `bash prop20_ebpf_vaccine_5g_slicing/run_enhanced_prop20.sh` |
