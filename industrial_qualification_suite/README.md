# Blackbox Sentinel — Deep Six-Pillar Industrial Qualification Platform (`v2.0`)

**Corporate Entity:** Aryorithm Technologies B.V. (Science Park 402, 1098 XH Amsterdam, The Netherlands)  
**Foundational Base Papers:**  
* **14-Dimensional Sentinel-Lab Base Paper (SSRN):** [https://dx.doi.org/10.2139/ssrn.7753821](https://dx.doi.org/10.2139/ssrn.7753821)  
* **Blackbox Sentinel v1 Preprint (CERN / Zenodo):** `DOI: 10.5281/zenodo.23598779`  
* **Open-Access Benchmark Suite (`Sentinel-50-CPS v1.0.0`):** Published on Zenodo & HuggingFace Datasets (`CC-BY-4.0`)

---

## 1. Overview

The **Deep Six-Pillar Industrial Qualification Platform (`v2.0`)** bridges the **TRL-4-to-TRL-7 qualification chasm** between academic Cyber-Physical AI prototypes and safety-instrumented European critical infrastructure (WaterCampus Leeuwarden, high-voltage substations, grid-scale lithium-ion BESS, and ISO/TS 15066 collaborative robotics).

Extending the 14-Dimensional `sentinel-lab` deterministic verification methodology ([SSRN 7753821](https://dx.doi.org/10.2139/ssrn.7753821)), this platform executes **36 atomic, clause-traceable qualification test cases (`TC-01`–`TC-36`)** spanning **8 multi-stage Red-Team APT campaigns (`APT-1`–`APT-8`)**, directly uniting:

* **Four Stateful RK4 Continuous-Time Nonlinear Industrial Plants:** Municipal Water Treatment (4-tank Torricelli hydraulics, cavitation, Joukowsky water-hammer, NaOH pH ODE), Grid 18650 BESS Electro-Thermal Runaway (Arrhenius SEI ODE), HV Substation Synchronous Swing Busbar, and 6-Axis ISO/TS 15066 Collaborative Robotics.
* **Five Authentic Binary OT Protocols:** Modbus/TCP (`:502`), Siemens S7Comm (`:102`), IEC 60870-5-104 (`:2404`), DNP3 IEEE 1815 (`:20000`), and OPC-UA Binary (`:4840`), plus a live TCP **Network Impairment & MITM Proxy** (switch jitter, packet drops, in-flight register mutation, stale-frame replay).
* **Direct In-Process Native C++20 Binding:** Calls compiled `/home/kami/ics-guard/build/libics_guard.so` (`ModbusTcpValidator`, `S7CommValidator`, `Iec104Validator`, `SynchrophasorValidator`, `CbfSafetyGate`, `plant_ode_step_rk4`) via `ctypes` at nanosecond speed, supervises compiled C++20 `mock_plc` multi-protocol deception, and executes genuine OS **`signal.SIGKILL`** child-process watchdog drills.
* **All Six Flagship Academic Pillar ONNX Binaries (Single-Threaded CPU Pinned):**
  1. **Pillar #1 (`Prop #17` — Survival TTB):** `physics_tcn_survival.onnx` (`35.6 KB`)
  2. **Pillar #2 (`Prop #05` — Entropy-Gated OOD & HoneyNet):** `prop05_stage5_calibrated_ood.onnx` (`64.5 KB`)
  3. **Pillar #3 (`Prop #04` — Amortized Neural Shapley XAI):** `prop04_stage5_xai_16ch.onnx` (`123.5 KB`)
  4. **Pillar #4 (`Prop #21` — ISS-Conformal Counterfactual Recourse):** `deep_counterfactual_cbf_64ch.onnx` (`1,419.7 KB`)
  5. **Pillar #5 (`Prop #22` — Physics-Disentangled $\beta$-VAE):** `prop22_deep_physics_bvae.onnx` (`589.9 KB`)
  6. **Pillar #6 (`Prop #26` — TRiSM + CBF GenAI Copilot):** `prop26_trism_cbf_governor.onnx` (`1,106.3 KB`)
* **Authentic External Corpus & Wire PCAP Live Replay:** Streams genuine `triton_malware_exec.pcap` (PCAPNG), `dnp3_pipe.pcap`, `ModbusTCP.pcap`, `NASA 18650`, `SKAB`, and `UCI 6-Axis` hardware traces live through the verification stack.

---

## 2. Directory Architecture

```text
industrial_qualification_suite/
├── build_and_run_all.sh                    # One-command compile, native verification & dual-mode runner
├── run_deep_qualification_v2.py            # Main CLI orchestrator (--mode & --target flags)
├── common/
│   ├── modbus_wire.py                      # RFC-compliant binary Modbus/TCP server & client
│   ├── sovereign_guards.py                 # Native CLI checks + 6-Pillar ONNX Registry + CBF gate
│   └── fat_sat_reporter.py                 # Lightweight v1 certificate generator
├── physics_plants/
│   └── coupled_plants_rk4.py               # 4 stateful continuous-time RK4 nonlinear industrial plants
├── native_bindings/
│   ├── ics_guard_c_bridge.cpp              # Zero-touch C++20 C-ABI shim linking libics_guard.so
│   ├── native_guard_bridge.py              # ctypes binding + compiled C++20 mock_plc supervisor
│   └── os_watchdog_harness.py              # True OS child-process isolation & signal.SIGKILL drill
├── protocols/
│   ├── ot_protocol_fabric.py               # Modbus/S7Comm/IEC-104/DNP3/OPC-UA builders + PCAP/PCAPNG reader
│   ├── forensic_capture.py                 # Live Wireshark .pcap & Blackbox Sentinel .slab vault writers
│   └── net_impairment.py                   # Live TCP switch jitter, packet drop, MITM & replay proxy
├── hil_and_rt/
│   └── rt_contention_and_hil.py            # Idle vs. 2-Core Contention CDF profiler + HILTargetAdapter
├── redteam_campaigns/
│   └── apt_qualification_engine.py         # 8 APT Campaigns (36 atomic test cases TC-01..TC-36)
├── reporting/
│   └── deep_engineering_dossier.py         # 9-page compiled LaTeX/PGFPlots Engineering FAT/SAT Dossier PDF
└── results/
    ├── v2_shadow-audit/                    # Day-1 passive customer pilot evidence bundle (0 FC16 writes)
    └── v2_closed-loop-hil/                 # Full active enforcement evidence bundle