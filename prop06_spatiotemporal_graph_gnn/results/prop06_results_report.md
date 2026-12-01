# Proposition 06 (Track 13): Spatio-Temporal Graph Deep Learning (`Graph-Sentinel`) — Experimental Results

## 1. Per-Scenario 9-Node Graph Ablation Table

| 9-Node Digital Twin Scenario | Isolated Node-Only MLP F1 | Spatial-GCN F1 | **Proposed ST-Graph-Sentinel F1** | **Proposed Graph AUROC** | **Proposed FPR95** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `01_substation_busbar_trip` | `1.0000` | `1.0000` | **`0.9647`** | **`0.9990`** | **`0.87%`** |
| `02_synchrophasor_grid_stability` | `1.0000` | `1.0000` | **`0.9615`** | **`0.9989`** | **`0.93%`** |
| `05_drinking_water_dosing_guard` | `1.0000` | `1.0000` | **`0.9615`** | **`0.9989`** | **`1.07%`** |
| `12_cuas_drone_interceptor` | `1.0000` | `1.0000` | **`0.9615`** | **`0.9989`** | **`1.07%`** |

* **Wilcoxon Signed-Rank Statistical Significance (ST-Graph-Sentinel vs. Isolated Node-MLP):** $p = 1.259e-07$
