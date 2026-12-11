# Blackbox Sentinel Deep Learning & Cybersecurity Research Workbench

**Principal Investigator & Author:** Kamran Saberifard (Founder & Chief Technology Officer, Aryorithm Technologies B.V.)  
**Corporate Affiliation:** Aryorithm Technologies B.V.  
**Academic Lineage:** Foundational 14-D Sentinel-Lab Base Paper ([SSRN DOI `10.2139/ssrn.7753821`](https://dx.doi.org/10.2139/ssrn.7753821)) • CERN/Zenodo (`10.5281/zenodo.23598779`) • `Sentinel-50-CPS v1.0.0` (Zenodo & HuggingFace)  
**Runtime Environment:** Python 3.14 (`/opt/sentinel-stack/venv/bin/python3`) • C++20 (`libxinfer.so` & `libics_guard.so`) • Docker Mesh (`10.240.x.0/24`)

---

## 1. Executive Summary & Ecosystem Scale
* **Baseline Workbenches:** `20 / 20` (`prop01`–`prop20`, 100%)
* **Live Multi-Container Docker Digital Twins:** **`28`** verified scenarios (`Scenarios 51–78`, 100% baseline coverage + `prop21, prop22, prop24, prop26`)
* **Deep Industrial Qualification Platform (`v2.0`):** **`36 / 36 [PASS]`** in both `--mode shadow-audit` (`0 FC16` writes) and `--mode closed-loop-hil`, combining 4 RK4 continuous-time nonlinear plants, 5 binary OT protocols, native C++20 `libics_guard.so` (`11.97 ns`), real `mock_plc`, and genuine OS `SIGKILL` failover (`4.70 ms`)
* **Six-Pillar Academic Portfolio:** Monographs for Prop #17 (`102 pp`), Prop #05 (`91 pp`), Prop #04 (`93 pp`), Prop #21 (`94 pp`), Prop #22 (`92 pp`), Prop #26 (`95 pp`), companion Q1 Elsevier & MDPI *Sensors* papers, bilingual proposals, and the **23-Page Flagship Preprint Technical Report** (`preprint_industrial_qualification_v2/main.pdf`)

---

## 2. All 28 Live Docker Digital Twins (`enhanced_docker_propositions/`, Scenarios 51–78)
* **Scenarios 51–56 (`prop01, prop02, prop06, prop10, prop09, prop20`):** Live multi-container validation across all 5 cartridges (`ics-guard`, `ccsds-guard`, `motion-guard`, `vision-guard`, `net-guard`).
* **Scenario 57 (`prop04_xai_570_sensor_water`, Stages 0–8):** `96.33%` 16-Ch & `85.00%` 570-Ch Top-1 (`54.48 µs` ONNX, `4,809.3×` vs. KernelSHAP), `97.33%` Surgical Quarantine (`0%` breaches), `100%` SKAB, `88.44%`/`100%` UCI Robot, `100%` Wire `TRITON+DNP3`.
* **Scenario 58 (`prop05_shannon_ood_honeynet_scada`, Stages 0–8):** `8.79 µs` ONNX (`ECE=0.0000`), `99.97%` HoneyNet isolation, `1.0000` SKAB, `0.9994` AUROC & `100.0%` `TRITON` capture.
* **Scenarios 59–63 (`prop17_*`, 5 Domains, Stages 0–7):** `3.88–9.94 ms` MAE, `0.9916–0.9979` C-Index, `-84.8%` Jerk, `74,018` real hardware windows.
* **Scenarios 64–74 (`prop11, prop12, prop18, prop03, prop07, prop08, prop13, prop14, prop15, prop16, prop19`):** Complete 100% baseline live-twin coverage.
* **Scenario 75 (`prop21_counterfactual_cbf_recovery`, Stages 0–8):** `267,577`-param `DTC-CBFNet` (`172.61 µs` ONNX); `100.00%` CBF feasibility & uptime across 5 stress regimes at `1.98×` lower $L_1$ cost (`66×–191×` vs. Wachter/DiCE); SKAB `100.00%`, NASA `93.44%`, UCI `62.75%`.
* **Scenario 76 (`prop22_disentangled_physics_bvae`, Stages 0–8):** `261,830`-param RBF-HSIC Temporal $\beta$-VAE (`42.10 µs` ONNX); `0.9827` macro F1 & `2.81%` FQR (`8.9×–35.6×` reduction vs. SOTA); NASA `0.9639` F1 ($r_w=0.9988$), SKAB `0.8301`, UCI `0.9503`.
* **Scenario 77 (`prop24_watermark_distillation_ip`):** `1.0000` F1 & `100.0%` TPM watermark retention after 30% pruning (`3.80 µs` ONNX).
* **Scenario 78 (`prop26_trism_cbf_genai_copilot`, Stages 0–8):** `275,268`-param `TRiSMCBFNeuroSymbolicGovernor` (`71.02 µs` ONNX + `148 ns` `aryo trism` + `12.05 ns` `ics-guard`); `0.9916` macro F1, **`0.00%` UPAR** across 5 regimes & NASA/SKAB/UCI, `98.13%` CBF fallback.

---

## 3. Deep Six-Layer Industrial Qualification Platform (`industrial_qualification_suite/`)
```bash
cd /home/kami/sentinel-research-workbench/industrial_qualification_suite
./build_and_run_all.sh
```
Generates `36 / 36 [PASS]` in both `shadow-audit` and `closed-loop-hil` modes, signed JSON scorecards, 9-page compiled FAT/SAT Engineering Dossier PDFs, Wireshark `.pcap` captures, and immutable `.slab` vaults—documented in `/home/kami/sentinel-docs/temp/academic_thesis_and_preprints/preprint_industrial_qualification_v2/main.pdf` (**23 pages**).
