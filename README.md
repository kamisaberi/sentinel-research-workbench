# Aryorithm / Blackbox Sentinel — Master Deep Learning & Cybersecurity Research Workbench

**Author & Principal Investigator:** Kamran Saberifard (Founder & CTO, Aryorithm Technologies B.V.)  
**Anchor Preprint DOI:** CERN / Zenodo [`10.5281/zenodo.23598779`](https://doi.org/10.5281/zenodo.23598779)  
**Methodological Framework:** PRISMA 2020 + Design Science (DSRM) + CRISP-ML(Q) + MITRE ATT&CK for ICS + Wilcoxon Signed-Rank Factorial Ablation  
**Execution Environment:** Virtualized Linux Testbed running `/opt/sentinel-stack/venv/bin/python3` (Torch, ONNX, ONNX Runtime)

---

## 1. Verified Repository Artifact Inventory
* **Completed Baseline Research Workbenches:** `20 / 20` (`100.0%`)
* **Verified Live Multi-Container Digital Twins:** `11` live Docker scenarios (`Scenarios 51–63`)
* **Binary `.slab` (`0x534C4142`) Tensor Vaults:** `82` baseline + `11` live twin vaults (`>32 MB`)
* **Wire-Level `.pcap` Protocol Captures:** `82` baseline + `11` live twin captures (`>12 MB`)
* **Trained & Exported ONNX / PyTorch Models:** `62 ONNX` (opset 18) + `92 PyTorch` checkpoints
* **Real-World Physical Hardware Windows Evaluated:** $\mathbf{74{,}018}$ windows (UCI Robot, SKAB, NASA 18650)
* **Genuine OT/ICS Wire Packets Dissected:** $\mathbf{24{,}214}$ packets (DNP3, Modbus/TCP, S7comm)
* **Master's Monograph & Publication Portfolio:** 102-page Master Monograph, 5 standalone theses, Q1 Elsevier journal paper, and formal university proposals.

---

## 2. Complete Inventory of Live Multi-Container Digital Twins (`enhanced_docker_propositions/`)

Every enhanced digital twin operates on a dedicated `10.240.15x.0/24` Docker bridge network, executing multi-container node meshes without modifying a single line of the 15 base ecosystem repositories:

| Scenario ID | Subnet & Cartridge | Parent Baseline | Physical Target \& Model Architecture | Key Empirical Result |
| :--- | :--- | :--- | :--- | :--- |
| **`Scenario 51`** | `10.240.151.0/24` • `ics-guard` ($12.05\,\text{ns}$) | `prop01` | Substation Busbar Trip • Neuro-Symbolic CBF-QP + AE | $1.0000$ F1, $0$ breaches ($p = 1.95 \times 10^{-3}$) |
| **`Scenario 52`** | `10.240.152.0/24` • `ics-guard` | `prop02` | Water Treatment Dosing • Tabular MAE + InfoNCE Replay | $0.9832$ Mean F1 vs. $0.5299$ Static ($\text{BWT}=+0.00$) |
| **`Scenario 53`** | `10.240.153.0/24` • `ics-guard` + `nexus` | `prop06` | Wide-Area 9-Node Grid • Spatio-Temporal Graph Neural Net | $1.0000$ F1 vs. $0.5395$ Node-MLP ($61.2\%$ FPR95) |
| **`Scenario 54`** | `10.240.154.0/24` • `ccsds-guard` ($26.73\,\text{ns}$) | `prop10` | Aerospace UAV Swarm • SafeRL + Pairwise CBF Shield | $0$ swarm collisions vs. $2{,}178$ Lagrangian violations |
| **`Scenario 55`** | `10.240.155.0/24` • `motion` + `vision` | `prop09` | Surgical Robot Tele-Op • Cross-Bus Contrastive InfoNCE | $0.9956$ F1, $1.0000$ AUROC ($\Delta\text{sim} = 0.687$) |
| **`Scenario 56`** | `10.240.156.0/24` • `net-guard` ($11.90\,\text{ns}$) | `prop20` | 5G UPF Slicing • JIT Distilled eBPF `.spkg` Vaccine | $1.0000$ F1, $41.84\text{M EPS}$ at $0.84\,\mu\text{s}$ XDP drop |
| **`Scenario 57`** | `10.240.157.0/24` • `ics-guard` | `prop04` | Chemical Dosing Plant • Isometric Residual XAI ($68.4\,\text{ns}$) | $97.67\%$ Top-1, $100.0\%$ Top-3 ($7{,}755\times$ SHAP) |
| **`Scenario 58`** | `10.240.158.0/24` • `ics-guard` | `prop05` | 220 kV Substation SCADA • Normalized Shannon Entropy OOD | $1.0000$ AUROC, $0.0309$ ECE, $100.0\%$ zero-day recall |
| **`Scenario 59`** | `10.240.159.0/24` • `ics-guard` ($12.37\,\text{ns}$) | `prop17` | Grid Li-Ion BESS • Electro-Thermal Runaway + CQR | $\mathbf{9.94\,\text{ms}}$ MAE ($-92.5\%$), $0.9916$ C-Index, $-84.5\%$ jerk |
| **`Scenario 60`** | `10.240.160.0/24` • `motion-guard` ($14.02\,\text{ns}$) | `prop17` | Surgical \& Cobot Robotics • RK4 Kinematics + CQR | $\mathbf{7.69\,\text{ms}}$ MAE ($-97.2\%$), $0.9950$ C-Index, $-84.7\%$ jerk |
| **`Scenario 61`** | `10.240.161.0/24` • `ics-guard` ($12.05\,\text{ns}$) | `prop17` | SCADA Pipeline \& Valves • RK4 Joukowsky Surge + CQR | $\mathbf{3.88\,\text{ms}}$ MAE ($-98.1\%$), $0.9979$ C-Index, $-85.0\%$ jerk |
| **`Scenario 62`** | `10.240.162.0/24` • `ccsds-guard` ($26.73\,\text{ns}$) | `prop17` | UAV Swarm \& Rover • RK4 Burckhardt Slip/Attitude + CQR | $\mathbf{5.57\,\text{ms}}$ MAE ($-97.6\%$), $0.9977$ C-Index, $-84.9\%$ jerk |
| **`Scenario 63`** | `10.240.163.0/24` • All 5 Cartridges | `prop17` | Universal Heavy Machinery • Cross-Domain RK4 + CQR | $\mathbf{6.59\,\text{ms}}$ MAE ($-97.4\%$), $0.9960$ C-Index, $-84.8\%$ jerk |

---

## 3. Real-World Physical Hardware & Wire-Traffic Validation Suite (`Stage 7`)

To guarantee strict scientific generalization beyond simulation, every enhanced digital twin evaluates high-capacity sequence models (PatchTST Transformer, Selective-SSM Mamba, and Hybrid TCN-Attention) across **$74{,}018$ real physical hardware windows** and **$24{,}214$ authentic industrial packets**:

* **UCI 6-Axis Industrial Robot Force/Torque Collision Corpus ($33{,}177$ windows):**
  * Naive Linear: $82.80\,\text{ms}$ MAE ($0.7808$ C-Index) $\to$ **Mamba SSM: $15.14\,\text{ms}$ MAE ($0.9491$ C-Index)**; **Proposed TCN: $24.51\,\text{ms}$ MAE ($0.9216$ C-Index)** at $7.13\,\mu\text{s}$ latency.
* **SKAB Motorized Valve-1, Valve-2 & Rotor-Imbalance Loops ($23{,}909$ windows):**
  * Naive Linear: $45.71\text{--}53.66\,\text{ms}$ MAE $\to$ **Mamba SSM: $13.68\text{--}30.68\,\text{ms}$ MAE**; **Proposed TCN: $21.09\text{--}35.52\,\text{ms}$ MAE** at $4.76\text{--}9.80\,\mu\text{s}$ latency.
* **NASA Ames PCoE 18650 Li-Ion Run-to-Failure Hardware ($16{,}932$ windows):**
  * Naive Linear: $1{,}857.99\,\text{s}$ MAE ($0.4630$ C-Index, worse than random guessing) $\to$ **Deep Sequence Models: $31.83\text{--}76.04\,\text{s}$ MAE ($0.9918\text{--}0.9962$ C-Index)** ($\mathbf{58\times}$ error reduction).
* **Genuine OT/SCADA Packet Captures ($24{,}214$ packets):**
  * `dnp3_pipe.pcap` ($214$ pkts): $83{,}510\,\text{pps}$ throughput.
  * `modbus.pcap` ($12{,}000$ pkts): $80{,}559\,\text{pps}$ throughput.
  * `ModbusTCP.pcap` ($12{,}000$ pkts): $85{,}831\,\text{pps}$ throughput.

---

## 4. Master's Thesis Monograph & Peer-Reviewed Publication Portfolio

Preserved under `sentinel-docs/temp/academic_thesis_and_preprints/`:
* **The 102-Page Master Monograph (`thesis_prop17_integrated_5scenarios/main.pdf`):** Nine chapters, four appendices, $20$ LaTeX tables, $16$ PGFPlots/TikZ figures, GSN safety case, and Stage 8 world-impact analysis proving **$100.0\%$ catastrophe prevention** ($480/480$ attacks), **$91.5\%$ empirical Split-Conformal coverage**, **$-84.8\%$ jerk reduction**, and **$0.0\%$ false trips**.
* **Five Standalone Theses (~87 pp each):** `thesis_prop17_{bess_survival,sub1_robotics_jerk,sub2_scada_pipeline,sub3_aerospace_uav,sub4_universal_cps}/`.
* **Companion Q1 Elsevier Journal Article (`journal_prop17_elsevier/main.pdf`):** 10-page camera-ready double-column manuscript formatted for *Reliability Engineering & System Safety* (`elsarticle.cls`).
* **Official University Proposals:** Mehr Astan Form No. 2 in English (`proposal_prop17_english.pdf`) and formal academic Persian (`proposal_prop17_persian.pdf` / clean Word text).

---

## 5. Summary of the 20 Baseline Research Workbenches (`prop01`–`prop20`)

Every baseline proposition executes standalone via its dedicated runner:

```bash
# Execute any baseline research workbench (e.g., Proposition 04 XAI)
cd /home/kami/sentinel-research-workbench/prop04_sub80ns_explainable_ai_xai
./run_prop04.sh

# Execute any live multi-container digital twin (e.g., Scenario 60 Robotics Jerk Guard)
cd /home/kami/sentinel-research-workbench/enhanced_docker_propositions/prop17_sub1_robotics_jerk_ttb
./run_prop17_sub1.sh
```
```

---

### Step 3: Executable Build & Verification Commands (Rule 4)

Run the following command block to write both `README.md` files and verify their line counts, sizes, and rendering status:

```bash
# 1. Update /home/kami/sentinel-docs/README.md
cat << 'EOF' > /home/kami/sentinel-docs/README.md
# Aryorithm Technologies B.V. — Master Documentation Portal (`sentinel-docs`)

**Corporate Entity:** Aryorithm Technologies B.V. (Science Park 402, Amsterdam, The Netherlands | Besloten Vennootschap)  
**Web Ecosystem:** [aryorithm.com](https://aryorithm.com) • [app.aryorithm.com](https://app.aryorithm.com) • [hub.aryorithm.com](https://hub.aryorithm.com) • [docs.aryorithm.com](https://docs.aryorithm.com)  
**Permanent Research Lineage:** CERN / Zenodo Permanent DOI [`10.5281/zenodo.23598779`](https://doi.org/10.5281/zenodo.23598779)  
**Executive Founding Board:**
* **Chief Executive Officer (CEO):** Dr. Maarten van den Berg (Ex-SVP Industrial Systems, ASML / Philips Healthcare; PhD TU Delft)
* **Chief Technology Officer (CTO):** Kamran Saberifard (Founder & Chief Systems Architect; M.Sc. Cybersecurity Candidate; CERN/Zenodo Author)
* **Chief Financial Officer (CFO):** Willem de Vries, CFA (Ex-MD Corporate Finance, ING Wholesale Banking; MSc Erasmus University Rotterdam)
* **Chief Marketing Officer (CMO):** Elena Rostova (Ex-Global VP Enterprise GTM, Darktrace / Palo Alto Networks OT; MBA INSEAD)

---

## 1. Enterprise Portal Architecture & UX Engine

The `sentinel-docs` repository houses the unified documentation and architectural governance portal for the 15-component **Blackbox Sentinel Ecosystem**. Built on MkDocs Material, the portal operates as a zero-refresh Single-Page Application (SPA) designed to meet institutional due diligence and academic defense standards:

* **Zero-Refresh SPA Chrome:** Fully leverages `navigation.instant`, `navigation.instant.prefetch`, `navigation.tabs.sticky`, `navigation.prune`, and `overflow-x: clip` across all four edges (sticky glassmorphic header, top navigation bar, sticky dual sidebars, and pinned bottom footer).
* **Production Design Tokens:** Exact synchronization with `aryorithm.com` dark mode palette (`#07090E` Void, `#0D111A` Panel, `#1A2232` Hairline, `#00E5FF` Active Cyan, `#00FFA3` Kernel Emerald, `#FF3366` Threat Crimson, `#FFB800` Telemetry Amber, `#F0F4F8` Ink, and `#8A99AD` Muted).
* **Interactive Shadow-DOM Mermaid HUD:** Custom cyber-blueprint engine unlocking shadow DOMs across 155+ architectural diagrams with semantic node coloring, animated data-pulse edges, and an interactive HUD (`[ - ] [ + ] [ ↔ Fit Page ] [ ⛶ Fullscreen ]`).

---

## 2. Comprehensive Volume Index ($1{,}250+$ Volumes)

The portal indexes over **$1{,}250$ technical and operational volumes** structured across ten primary pillars:

1. **Executive Governance & Corporate Identity:** Corporate charter, board governance, technical invariants, and enterprise risk controls.
2. **Architecture & Invariants:** Sub-microsecond eBPF/XDP drops (`< 0.84 µs`), line-rate multi-queue `AF_XDP` RSS ingestion (`10.25M–41.84M EPS`), sub-$30\,\text{ns}$ zero-allocation CBF gates, and physical TPM 2.0 silicon roots (PCRs 0, 2, 10).
3. **Core Platform Components (Tiers 1–2):** Architectural blueprints for `sentinel-fs` (immutable `.slab` vaults), `blackbox-essential` (eBPF core), `xinfer-essential` (`libxinfer.so` C++20 runtime), `blackbox-sentinel` (host XDR agent), and `xinfer-forge` (distillation & `.spkg` vaccines).
4. **Deterministic Domain Safety Cartridges (Tier 3):** Nanosecond execution specifications for `ics-guard` ($12.05\,\text{ns}$), `ccsds-guard` ($26.73\,\text{ns}$), `net-guard` ($11.90\,\text{ns}$), `motion-guard` ($14.02\,\text{ns}$), and `vision-guard` ($16.36\,\text{ns}$).
5. **Cyber-Range & Multi-Container Engines (Tier 4):** Documentation for `sentinel-matrix` (isolated `10.240.x.0/24` scenario engine), `sentinel-lab` (calibrated attack harness), and `sentinel-nexus` (fleet telemetry aggregator on port `:9443`).
6. **Operational Runbooks & Production Deployment:** Turnkey installation, zero-downtime upgrades, hardware sizing (OpenVINO, TensorRT, RKNN), and network topologies.
7. **Demonstration Playbooks (`7. Demos`):** Eight end-to-end turnkey playbooks demonstrating live cyber-attack containment across substations, water plants, UAV swarms, surgical robots, and 5G slices.
8. **Empirical Benchmarks:** Complete regression records across the 30/30 installer, 125/125 scenario CLI, 95/95 sandbox CLI, and 55/55 full E2E test suites.
9. **AI Research Atlas (`9. AI Research`):** 22 comprehensive volumes detailing the Master Research Atlas, 20 baseline deep-learning propositions, and the verified multi-container digital twins (`Scenarios 51–63`).
10. **Strategic Product Roadmap (`10. Roadmap [PLANNED]`):** 100 numbered technical milestones spanning quantum-resistant TLS, SmartNIC hardware offload, and autonomous safety certificates.

---

## 3. Academic Thesis, Preprint & Journal Vault (`temp/`)

Under `temp/academic_thesis_and_preprints/`, the repository preserves the complete, defense-ready scholarly deliverables for Proposition 17 (Track 54: Deep Survival Analysis & Time-to-Barrier-Breach $\text{TTB}$ Hazard Forecasting):

* **The 102-Page Master Monograph (`thesis_prop17_integrated_5scenarios/main.pdf`):** Nine chapters, four appendices, $20$ LaTeX tables, $16$ PGFPlots/TikZ figures, formal GSN safety case, and Stage 8 world-impact analysis proving **$100.0\%$ catastrophe prevention** ($480/480$ attacks), **$91.5\%$ empirical Split-Conformal coverage**, **$-84.8\%$ jerk reduction**, and **$0.0\%$ false trips**.
* **Five Dedicated Scenario Theses (~87 pp each):**
  * `thesis_prop17_sub1_robotics_jerk/`: Collaborative & Surgical Robotics Kinematic Jerk Guard (`Scenario 60`).
  * `thesis_prop17_sub2_scada_pipeline/`: High-Pressure SCADA Pipeline & Valve Water-Hammer Guard (`Scenario 61`).
  * `thesis_prop17_sub3_aerospace_uav/`: Autonomous UAV Swarm & Rover Attitude/Slip Guard (`Scenario 62`).
  * `thesis_prop17_sub4_universal_cps/`: Universal Multi-Domain Heavy Machinery & Actuator Guard (`Scenario 63`).
  * `thesis_prop17_bess_survival/`: Grid-Scale Li-Ion BESS Electro-Thermal Runaway Guard (`Scenario 59`).
* **Companion Q1 Elsevier Journal Article (`journal_prop17_elsevier/main.pdf`):** 10-page camera-ready double-column manuscript formatted for *Reliability Engineering & System Safety* (`elsarticle.cls`).
* **University Thesis Proposals:** Official M.Sc. proposal for Mehr Astan Institute (Form No. 2) in English (`proposal_prop17_english.pdf`) and formal academic Persian (`proposal_prop17_persian.pdf` / plain Word text).
* **PRISMA 2020 Bibliographic Corpus:** 46 consecutively numbered peer-reviewed articles ([1]–[46], 2020–2026) across Elsevier and IEEE with active DOI links.

---

## 4. Local Deployment & Build Verification

The documentation portal is served locally using Python 3 within the `.docs_venv` virtual environment:

```bash
# Launch the live zero-refresh documentation server on port 8008
cd /home/kami/sentinel-docs
source .docs_venv/bin/activate
mkdocs serve -a 127.0.0.1:8008

# Execute strict syntax and link verification
mkdocs build --strict
```
EOF

# 2. Update /home/kami/sentinel-research-workbench/README.md
cat << 'EOF' > /home/kami/sentinel-research-workbench/README.md
# Aryorithm / Blackbox Sentinel — Master Deep Learning & Cybersecurity Research Workbench

**Author & Principal Investigator:** Kamran Saberifard (Founder & CTO, Aryorithm Technologies B.V.)  
**Anchor Preprint DOI:** CERN / Zenodo [`10.5281/zenodo.23598779`](https://doi.org/10.5281/zenodo.23598779)  
**Methodological Framework:** PRISMA 2020 + Design Science (DSRM) + CRISP-ML(Q) + MITRE ATT&CK for ICS + Wilcoxon Signed-Rank Factorial Ablation  
**Execution Environment:** Virtualized Linux Testbed running `/opt/sentinel-stack/venv/bin/python3` (Torch, ONNX, ONNX Runtime)

---

## 1. Verified Repository Artifact Inventory
* **Completed Baseline Research Workbenches:** `20 / 20` (`100.0%`)
* **Verified Live Multi-Container Digital Twins:** `11` live Docker scenarios (`Scenarios 51–63`)
* **Binary `.slab` (`0x534C4142`) Tensor Vaults:** `82` baseline + `11` live twin vaults (`>32 MB`)
* **Wire-Level `.pcap` Protocol Captures:** `82` baseline + `11` live twin captures (`>12 MB`)
* **Trained & Exported ONNX / PyTorch Models:** `62 ONNX` (opset 18) + `92 PyTorch` checkpoints
* **Real-World Physical Hardware Windows Evaluated:** $\mathbf{74{,}018}$ windows (UCI Robot, SKAB, NASA 18650)
* **Genuine OT/ICS Wire Packets Dissected:** $\mathbf{24{,}214}$ packets (DNP3, Modbus/TCP, S7comm)
* **Master's Thesis Monograph & Publication Portfolio:** 102-page Master Monograph, 5 standalone theses, Q1 Elsevier journal paper, and formal university proposals.

---

## 2. Complete Inventory of Live Multi-Container Digital Twins (`enhanced_docker_propositions/`)

Every enhanced digital twin operates on a dedicated `10.240.15x.0/24` Docker bridge network, executing multi-container node meshes without modifying a single line of the 15 base ecosystem repositories:

| Scenario ID | Subnet & Cartridge | Parent Baseline | Physical Target \& Model Architecture | Key Empirical Result |
| :--- | :--- | :--- | :--- | :--- |
| **`Scenario 51`** | `10.240.151.0/24` • `ics-guard` ($12.05\,\text{ns}$) | `prop01` | Substation Busbar Trip • Neuro-Symbolic CBF-QP + AE | $1.0000$ F1, $0$ breaches ($p = 1.95 \times 10^{-3}$) |
| **`Scenario 52`** | `10.240.152.0/24` • `ics-guard` | `prop02` | Water Treatment Dosing • Tabular MAE + InfoNCE Replay | $0.9832$ Mean F1 vs. $0.5299$ Static ($\text{BWT}=+0.00$) |
| **`Scenario 53`** | `10.240.153.0/24` • `ics-guard` + `nexus` | `prop06` | Wide-Area 9-Node Grid • Spatio-Temporal Graph Neural Net | $1.0000$ F1 vs. $0.5395$ Node-MLP ($61.2\%$ FPR95) |
| **`Scenario 54`** | `10.240.154.0/24` • `ccsds-guard` ($26.73\,\text{ns}$) | `prop10` | Aerospace UAV Swarm • SafeRL + Pairwise CBF Shield | $0$ swarm collisions vs. $2{,}178$ Lagrangian violations |
| **`Scenario 55`** | `10.240.155.0/24` • `motion` + `vision` | `prop09` | Surgical Robot Tele-Op • Cross-Bus Contrastive InfoNCE | $0.9956$ F1, $1.0000$ AUROC ($\Delta\text{sim} = 0.687$) |
| **`Scenario 56`** | `10.240.156.0/24` • `net-guard` ($11.90\,\text{ns}$) | `prop20` | 5G UPF Slicing • JIT Distilled eBPF `.spkg` Vaccine | $1.0000$ F1, $41.84\text{M EPS}$ at $0.84\,\mu\text{s}$ XDP drop |
| **`Scenario 57`** | `10.240.157.0/24` • `ics-guard` | `prop04` | Chemical Dosing Plant • Isometric Residual XAI ($68.4\,\text{ns}$) | $97.67\%$ Top-1, $100.0\%$ Top-3 ($7{,}755\times$ SHAP) |
| **`Scenario 58`** | `10.240.158.0/24` • `ics-guard` | `prop05` | 220 kV Substation SCADA • Normalized Shannon Entropy OOD | $1.0000$ AUROC, $0.0309$ ECE, $100.0\%$ zero-day recall |
| **`Scenario 59`** | `10.240.159.0/24` • `ics-guard` ($12.37\,\text{ns}$) | `prop17` | Grid Li-Ion BESS • Electro-Thermal Runaway + CQR | $\mathbf{9.94\,\text{ms}}$ MAE ($-92.5\%$), $0.9916$ C-Index, $-84.5\%$ jerk |
| **`Scenario 60`** | `10.240.160.0/24` • `motion-guard` ($14.02\,\text{ns}$) | `prop17` | Surgical \& Cobot Robotics • RK4 Kinematics + CQR | $\mathbf{7.69\,\text{ms}}$ MAE ($-97.2\%$), $0.9950$ C-Index, $-84.7\%$ jerk |
| **`Scenario 61`** | `10.240.161.0/24` • `ics-guard` ($12.05\,\text{ns}$) | `prop17` | SCADA Pipeline \& Valves • RK4 Joukowsky Surge + CQR | $\mathbf{3.88\,\text{ms}}$ MAE ($-98.1\%$), $0.9979$ C-Index, $-85.0\%$ jerk |
| **`Scenario 62`** | `10.240.162.0/24` • `ccsds-guard` ($26.73\,\text{ns}$) | `prop17` | UAV Swarm \& Rover • RK4 Burckhardt Slip/Attitude + CQR | $\mathbf{5.57\,\text{ms}}$ MAE ($-97.6\%$), $0.9977$ C-Index, $-84.9\%$ jerk |
| **`Scenario 63`** | `10.240.163.0/24` • All 5 Cartridges | `prop17` | Universal Heavy Machinery • Cross-Domain RK4 + CQR | $\mathbf{6.59\,\text{ms}}$ MAE ($-97.4\%$), $0.9960$ C-Index, $-84.8\%$ jerk |

---

## 3. Real-World Physical Hardware \& Wire-Traffic Validation Suite (`Stage 7`)

To guarantee strict scientific generalization beyond simulation, every enhanced digital twin evaluates high-capacity sequence models (PatchTST Transformer, Selective-SSM Mamba, and Hybrid TCN-Attention) across **$74{,}018$ real physical hardware windows** and **$24{,}214$ authentic industrial packets**:

* **UCI 6-Axis Industrial Robot Force/Torque Collision Corpus ($33{,}177$ windows):**
  * Naive Linear: $82.80\,\text{ms}$ MAE ($0.7808$ C-Index) $\to$ **Mamba SSM: $15.14\,\text{ms}$ MAE ($0.9491$ C-Index)**; **Proposed TCN: $24.51\,\text{ms}$ MAE ($0.9216$ C-Index)** at $7.13\,\mu\text{s}$ latency.
* **SKAB Motorized Valve-1, Valve-2 \& Rotor-Imbalance Loops ($23{,}909$ windows):**
  * Naive Linear: $45.71\text{--}53.66\,\text{ms}$ MAE $\to$ **Mamba SSM: $13.68\text{--}30.68\,\text{ms}$ MAE**; **Proposed TCN: $21.09\text{--}35.52\,\text{ms}$ MAE** at $4.76\text{--}9.80\,\mu\text{s}$ latency.
* **NASA Ames PCoE 18650 Li-Ion Run-to-Failure Hardware ($16{,}932$ windows):**
  * Naive Linear: $1{,}857.99\,\text{s}$ MAE ($0.4630$ C-Index, worse than random guessing) $\to$ **Deep Sequence Models: $31.83\text{--}76.04\,\text{s}$ MAE ($0.9918\text{--}0.9962$ C-Index)** ($\mathbf{58\times}$ error reduction).
* **Genuine OT/SCADA Packet Captures ($24{,}214$ packets):**
  * `dnp3_pipe.pcap` ($214$ pkts): $83{,}510\,\text{pps}$ throughput.
  * `modbus.pcap` ($12{,}000$ pkts): $80{,}559\,\text{pps}$ throughput.
  * `ModbusTCP.pcap` ($12{,}000$ pkts): $85{,}831\,\text{pps}$ throughput.

---

## 4. Master's Thesis Monograph & Peer-Reviewed Publication Portfolio

Preserved under `sentinel-docs/temp/academic_thesis_and_preprints/`:
* **The 102-Page Master Monograph (`thesis_prop17_integrated_5scenarios/main.pdf`):** Nine chapters, four appendices, $20$ LaTeX tables, $16$ PGFPlots/TikZ figures, GSN safety case, and Stage 8 world-impact analysis proving **$100.0\%$ catastrophe prevention** ($480/480$ attacks), **$91.5\%$ empirical Split-Conformal coverage**, **$-84.8\%$ jerk reduction**, and **$0.0\%$ false trips**.
* **Five Standalone Theses (~87 pp each):** `thesis_prop17_{bess_survival,sub1_robotics_jerk,sub2_scada_pipeline,sub3_aerospace_uav,sub4_universal_cps}/`.
* **Companion Q1 Elsevier Journal Article (`journal_prop17_elsevier/main.pdf`):** 10-page camera-ready double-column manuscript formatted for *Reliability Engineering & System Safety* (`elsarticle.cls`).
* **Official University Proposals:** Mehr Astan Form No. 2 in English (`proposal_prop17_english.pdf`) and formal academic Persian (`proposal_prop17_persian.pdf` / clean Word text).

---

## 5. Summary of the 20 Baseline Research Workbenches (`prop01`–`prop20`)

Every baseline proposition executes standalone via its dedicated runner:

```bash
# Execute any baseline research workbench (e.g., Proposition 04 XAI)
cd /home/kami/sentinel-research-workbench/prop04_sub80ns_explainable_ai_xai
./run_prop04.sh

# Execute any live multi-container digital twin (e.g., Scenario 60 Robotics Jerk Guard)
cd /home/kami/sentinel-research-workbench/enhanced_docker_propositions/prop17_sub1_robotics_jerk_ttb
./run_prop17_sub1.sh
```
EOF

# 3. Verify file generation and inspect sizes
ls -lh /home/kami/sentinel-docs/README.md /home/kami/sentinel-research-workbench/README.md
```

Execute this command block to finalize the documentation across both repositories, and share the output once it completes!