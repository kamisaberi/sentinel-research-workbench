# Proposition 06 (Track 13): Spatio-Temporal Graph Deep Learning (`Graph-Sentinel`) — Experimental Results

## 1. Per-Scenario 9-Node Graph Ablation Table

| 9-Node Digital Twin Scenario | Isolated Node-Only MLP F1 | Spatial-GCN F1 | **Proposed ST-Graph-Sentinel F1** | **Proposed Graph AUROC** | **Proposed FPR95** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `01_substation_busbar_trip` | `0.5731` | `1.0000` | **`1.0000`** | **`1.0000`** | **`0.00%`** |
| `02_synchrophasor_grid_stability` | `0.5696` | `1.0000` | **`1.0000`** | **`1.0000`** | **`0.00%`** |
| `05_drinking_water_dosing_guard` | `0.5972` | `1.0000` | **`1.0000`** | **`1.0000`** | **`0.00%`** |
| `12_cuas_drone_interceptor` | `0.5778` | `1.0000` | **`1.0000`** | **`1.0000`** | **`0.00%`** |

* **Wilcoxon Signed-Rank Statistical Significance (ST-Graph-Sentinel vs. Isolated Node-MLP):** $p = 4.479e-08$
