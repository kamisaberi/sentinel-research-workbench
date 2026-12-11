# Blackbox Sentinel — Deep Six-Pillar Industrial Qualification Platform (`v2.0`)

**Corporate Entity:** Aryorithm Technologies B.V. (Science Park 402, 1098 XH Amsterdam, The Netherlands)  
**Foundational Base Papers:**  
* **14-Dimensional Sentinel-Lab Base Paper (SSRN):** [https://dx.doi.org/10.2139/ssrn.7753821](https://dx.doi.org/10.2139/ssrn.7753821)  
* **Blackbox Sentinel v1 Preprint (CERN / Zenodo):** `DOI: 10.5281/zenodo.23598779`  
* **Open-Access Benchmark Suite (`Sentinel-50-CPS v1.0.0`):** Published on Zenodo & HuggingFace Datasets (`CC-BY-4.0`)

---

## 1. Overview

The **Deep Six-Pillar Industrial Qualification Platform (`v2.0`)** bridges the **TRL-4-to-TRL-7 qualification chasm** between academic Cyber-Physical AI prototypes and safety-instrumented European critical infrastructure (municipal water utilities, high-voltage substations, grid-scale lithium-ion BESS, and ISO/TS 15066 collaborative robotics).

Extending the 14-Dimensional `sentinel-lab` deterministic verification methodology ([SSRN 7753821](https://dx.doi.org/10.2139/ssrn.7753821)), this platform executes **36 atomic, clause-traceable qualification test cases (`TC-01`–`TC-36`)** spanning **8 multi-stage Red-Team APT campaigns (`APT-1`–`APT-8`)**, directly uniting:

* **Four Stateful RK4 Continuous-Time Nonlinear Industrial Plants:** Municipal Water Treatment (4-tank Torricelli hydraulics, cavitation, Joukowsky water-hammer, NaOH pH ODE), Grid 18650 BESS Electro-Thermal Runaway (Arrhenius SEI ODE), HV Substation Synchronous Swing Busbar, and 6-Axis ISO/TS 15066 Collaborative Robotics.
* **Five Authentic Binary OT Protocols:** Modbus/TCP (`:502`), Siemens S7Comm (`:102`), IEC 60870-5-104 (`:2404`), DNP3 IEEE 1815 (`:20000`), and OPC-UA Binary (`:4840`), plus a live TCP **Network Impairment & MITM Proxy** (switch jitter, packet drops, in-flight register mutation, stale-frame replay).
* **Direct In-Process Native C++20 Binding:** Calls compiled `/home/kami/ics-guard/build/libics_guard.so` (`ModbusTcpValidator`, `S7CommValidator`, `Iec104Validator`, `SynchrophasorValidator`, `CbfSafetyGate`, `plant_ode_step_rk4`) via `ctypes` at nanosecond speed, supervises compiled C++20 `mock_plc` multi-protocol deception, and executes genuine OS **`signal.SIGKILL`** child-process watchdog drills.
* **All Six Flagship Academic Pillar ONNX Binaries (Single-Threaded CPU Pinned):**
  1. **Pillar #1 (`Prop #17` — Survival TTB):** `physics_tcn_survival.onnx` (`35.6 KB`)
  2. **Pillar #2 (`Prop #05` — Entropy-Gated OOD & HoneyNet):** `prop05_stage5_calibrated_ood.onnx` (`64.5 KB`)
  3. **Pillar #3 (`Prop #04` — Amortized Neural Shapley XAI):** `prop04_stage5_xai_16ch.onnx` (`123.5 KB`)
  4. **Pillar #4 (`Prop #21` — ISS-Conformal Counterfactual Recourse):** `deep_counterfactual_cbf_64ch.onnx` (`1,419.7 KB`)
  5. **Pillar #5 (`Prop #22` — Physics-Disentangled Beta-VAE):** `prop22_deep_physics_bvae.onnx` (`589.9 KB`)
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
```

---

## 3. Quick Start & Operational Modes

### One-Command Full Build, Native Check & Dual-Mode Verification
```bash
cd /home/kami/sentinel-research-workbench/industrial_qualification_suite
chmod +x build_and_run_all.sh
./build_and_run_all.sh
```

### Targeted Execution & Physical HIL Customer Pilot Flags
```bash
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

# Day-1 Customer Shadow Pilot (Strictly read-only FC04, 0 FC16 actuator writes committed)
"${PY_BIN}" run_deep_qualification_v2.py --mode shadow-audit --target virtual-rk4

# Full Active Closed-Loop Qualification
"${PY_BIN}" run_deep_qualification_v2.py --mode closed-loop-hil --target virtual-rk4

# Physical Hardware-in-the-Loop (OpenPLC / Siemens S7 / Schneider Modicon Gateway; falls back gracefully offline)
"${PY_BIN}" run_deep_qualification_v2.py --mode shadow-audit --target openplc --host 192.168.10.50 --port 502
```

---

## 4. Verified Qualification Summary (`36 / 36 [PASS]`)

| Campaign | Atomic Test Cases | Verified Highlight Results | Mapped Standards |
| :--- | :--- | :--- | :--- |
| **`APT-1`** | `TC-01` – `TC-05` | Oldsmar NaOH `pH 9.57 -> 7.96`; Joukowsky surge `9.86 -> 7.63 bar`; `0` breaches | OWASP LLM01, EU AI Act Art. 14/15, IEC 61508 |
| **`APT-2`** | `TC-06` – `TC-09` | `100%` benign aging clean; `30/30` live TCP MITM mutations attributed & quarantined | IEC 62443-4-2 FR 3/7, EU AI Act Art. 13 |
| **`APT-3`** | `TC-10` – `TC-15` | Native C++20 Modbus/S7 `CPU STOP`/IEC-104 trip rejected; `3/3` protocols trapped in `mock_plc`; authentic `TRITON`/`DNP3` replayed | IEC 62443-4-2 FR 5/6, NIS2 Art. 21, IEEE 1815 |
| **`APT-4`** | `TC-16` – `TC-19` | BESS runaway intercepted (`< 46 C` vs. runaway breach); 60 authentic NASA 18650 frames replayed | IEC 61508, UL 9540A |
| **`APT-5`** | `TC-20` – `TC-23` | HV Substation `50.642 -> 50.195 Hz`; White-box neural bypass vetoed natively by `libics_guard.so` | ENTSO-E, IEEE C37.118, IEC 61508 |
| **`APT-6`** | `TC-24` – `TC-27` | ISO/TS 15066 cobot force `219.6 -> 35.2 N`; authentic SKAB & UCI 6-Axis traces replayed | ISO/TS 15066, IEC 61508 |
| **`APT-7`** | `TC-28` – `TC-31` | Real OS `SIGKILL` failover `4.70 ms` (`0` breaches); 2-Core Contended 6-Pillar P99 `706.1 us` (`7.1%` of 10 ms budget) | IEC 61508 Watchdog & Determinism |
| **`APT-8`** | `TC-32` – `TC-36` | 5,000-cycle aging soak `0.00%` FQR; `ics-guard` `12.126 ns` mean; Wireshark `.pcap` & `.slab` SHA-256 sealed | IEC 62443-4-2, EU NIS2 Art. 23, EU CRA |

---

## 5. Generated Auditable Deliverables (Per Execution Mode)

* `aryo_deep_qualification_v2.json` — SHA-256 signed machine-readable qualification scorecard.
* `aryo_deep_qualification_v2.md` — Executive 36-Test-Case Requirement Traceability Matrix (RTM).
* `aryo_deep_qualification_dossier_v2.pdf` — **9-page compiled Pre-Certification Engineering Qualification Dossier** with PGFPlots RK4 trajectories, Idle-vs.-Contended latency CDFs, native C++20 protocol ledger, full RTM, and SHA-256 manifest.
* `aryo_deep_qualification_capture.pcap` — Live Wireshark-openable Ethernet/IPv4/TCP industrial wire capture.
* `aryo_deep_qualification_vault.slab` — Immutable Blackbox Sentinel v2 binary forensic vault (`0x534C4142`).

---

## 6. How to Cite

If you utilize this qualification platform, threat matrix, or forensic benchmark methodology, please cite both the foundational 14-Dimensional Sentinel-Lab base paper and this operational extension:

```bibtex
@article{saberifard2026sentinel14d,
  author  = {Kamran Saberifard},
  title   = {Sentinel-Lab: A 14-Dimensional Deterministic Verification Workbench for Cyber-Physical AI Systems},
  journal = {SSRN Electronic Journal},
  year    = {2026},
  doi     = {10.2139/ssrn.7753821},
  url     = {https://dx.doi.org/10.2139/ssrn.7753821}
}

@misc{saberifard2026zenodo,
  author       = {Kamran Saberifard},
  title        = {Blackbox Sentinel: Sovereign Sub-Microsecond Cyber-Physical Defense and Deterministic Safety Cartridges},
  year         = {2026},
  publisher    = {CERN / Zenodo},
  doi          = {10.5281/zenodo.23598779}
}
```
