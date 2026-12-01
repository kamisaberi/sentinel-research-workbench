# Proposition 02 (Track 08): Tabular MAE + InfoNCE Continual Learning — Experimental Results

## 1. Aggregate Continual Learning & Backward Transfer (BWT) Summary
* **Proposed `xinfer-forge` (MAE + InfoNCE + Golden Gate):** Mean Drifted F1 = **`0.4110`** | Golden Attack Recall = **`98.2%`** | Backward Transfer (BWT) = **`+0.0000`**
* **Regime 3 (Tabular MAE Only):** Mean Drifted F1 = `0.5900` | Golden Attack Recall = `76.8%` | BWT = `-0.2143`
* **Regime 2 (Naive Online SGD):** Mean Drifted F1 = `0.4020` | Golden Attack Recall = `17.2%` (Severe Catastrophic Forgetting, BWT = `-0.8096`)
* **Regime 1 (Static Unadapted Model):** Mean Drifted F1 = `0.4110` (Wilcoxon $p = 1.000e+00$)

## 2. 10-Epoch Longitudinal Drift Table

| Epoch | Drift Severity | Static F1 (Unadapted) | Naive SGD Golden Recall | Tabular MAE Only F1 | **Proposed `xinfer-forge` F1** | **Proposed Golden Recall** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Epoch `01` | `0.25` | `0.4630` | `37.5%` | `0.5855` | **`0.4630`** | **`98.2%`** |
| Epoch `02` | `0.50` | `0.4866` | `20.5%` | `0.5582` | **`0.4866`** | **`98.2%`** |
| Epoch `03` | `0.75` | `0.4407` | `17.8%` | `0.5656` | **`0.4407`** | **`98.2%`** |
| Epoch `04` | `1.00` | `0.3929` | `17.7%` | `0.6291` | **`0.3929`** | **`98.2%`** |
| Epoch `05` | `1.25` | `0.4046` | `17.4%` | `0.5326` | **`0.4046`** | **`98.2%`** |
| Epoch `06` | `1.50` | `0.3774` | `17.1%` | `0.7370` | **`0.3774`** | **`98.2%`** |
| Epoch `07` | `1.75` | `0.4306` | `16.7%` | `0.5986` | **`0.4306`** | **`98.2%`** |
| Epoch `08` | `2.00` | `0.3818` | `16.3%` | `0.6847` | **`0.3818`** | **`98.2%`** |
| Epoch `09` | `2.25` | `0.3674` | `6.1%` | `0.4918` | **`0.3674`** | **`98.2%`** |
| Epoch `10` | `2.50` | `0.3654` | `5.1%` | `0.5168` | **`0.3654`** | **`98.2%`** |

## 3. Adversarial Drift Buffer Poisoning Stress Test (0% to 20% Contamination)

| Poisoning Ratio | Ungated Naive F1 | Ungated Golden Recall | **Proposed `xinfer-forge` F1** | **Proposed Golden Recall** |
| :--- | :--- | :--- | :--- | :--- |
| `0%` Poisoning | `0.3274` | `18.0%` | **`0.5560`** | **`98.2%`** |
| `5%` Poisoning | `0.4030` | `18.0%` | **`0.5392`** | **`98.2%`** |
| `10%` Poisoning | `0.3943` | `18.0%` | **`0.5232`** | **`98.2%`** |
| `20%` Poisoning | `0.3383` | `18.0%` | **`0.5158`** | **`98.2%`** |
