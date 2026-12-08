# Proposition 11 Enhanced Live Twin Report — Scenario 64 (BESS Sensor Blinding)

* **Scenario:** `64_dl_pinn_bess_blinding` (`10.240.164.0/24`) | **Cartridge:** `ics-guard (12.05 ns)`
* **Wire-Only Blinded IDS F1:** `0.0000` (Collapses under Stuxnet spoofing)
* **Proposed PINN + `ics-guard` F1 / AUROC:** **`1.0000`** / **`1.0000`** (Wilcoxon $p = 1.953e-03$)
* **Thermal Reconstruction MAE:** `30.51 °C` | **Runaway Interception:** **`100.00%`**
* **Single-Threaded ONNX Latency:** `3.40 µs` (p99: `4.68 µs`)
