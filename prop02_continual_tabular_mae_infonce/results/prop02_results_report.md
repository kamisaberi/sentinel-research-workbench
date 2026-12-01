# Proposition 02 (Track 08): Tabular MAE + InfoNCE Continual Learning — Experimental Results

## 1. Aggregate Continual Learning & Backward Transfer (BWT) Summary
* **Proposed `xinfer-forge` (MAE + InfoNCE + Golden Gate):** Mean Drifted F1 = **`0.5227`** | Golden Attack Recall = **`98.7%`** | Backward Transfer (BWT) = **`-0.0120`**
* **Regime 3 (Tabular MAE Only):** Mean Drifted F1 = `0.5883` | Golden Attack Recall = `76.4%` | BWT = `-0.2345`
* **Regime 2 (Naive Online SGD):** Mean Drifted F1 = `0.4020` | Golden Attack Recall = `17.2%` (Severe Catastrophic Forgetting, BWT = `-0.8263`)
* **Regime 1 (Static Unadapted Model):** Mean Drifted F1 = `0.4110` (Wilcoxon $p = 1.953e-03$)

## 2. 10-Epoch Longitudinal Drift Table

| Epoch | Drift Severity | Static F1 (Unadapted) | Naive SGD Golden Recall | Tabular MAE Only F1 | **Proposed `xinfer-forge` F1** | **Proposed Golden Recall** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Epoch `01` | `0.25` | `0.4630` | `37.5%` | `0.5855` | **`0.6055`** | **`99.7%`** |
| Epoch `02` | `0.50` | `0.4866` | `20.5%` | `0.5568` | **`0.4937`** | **`99.2%`** |
| Epoch `03` | `0.75` | `0.4407` | `17.8%` | `0.5667` | **`0.5743`** | **`98.5%`** |
| Epoch `04` | `1.00` | `0.3929` | `17.7%` | `0.6299` | **`0.5344`** | **`98.5%`** |
| Epoch `05` | `1.25` | `0.4046` | `17.4%` | `0.5280` | **`0.5063`** | **`98.5%`** |
| Epoch `06` | `1.50` | `0.3774` | `17.1%` | `0.7349` | **`0.5294`** | **`98.5%`** |
| Epoch `07` | `1.75` | `0.4306` | `16.7%` | `0.5969` | **`0.5934`** | **`98.5%`** |
| Epoch `08` | `2.00` | `0.3818` | `16.3%` | `0.6801` | **`0.5074`** | **`98.5%`** |
| Epoch `09` | `2.25` | `0.3674` | `6.1%` | `0.4877` | **`0.4116`** | **`98.5%`** |
| Epoch `10` | `2.50` | `0.3654` | `5.1%` | `0.5168` | **`0.4711`** | **`98.5%`** |

## 3. Adversarial Drift Buffer Poisoning Stress Test (0% to 20% Contamination)

| Poisoning Ratio | Ungated Naive F1 | Ungated Golden Recall | **Proposed `xinfer-forge` F1** | **Proposed Golden Recall** |
| :--- | :--- | :--- | :--- | :--- |
| `0%` Poisoning | `0.3274` | `18.0%` | **`0.6782`** | **`98.5%`** |
| `5%` Poisoning | `0.4030` | `18.0%` | **`0.6782`** | **`98.5%`** |
| `10%` Poisoning | `0.3943` | `18.0%` | **`0.6790`** | **`98.5%`** |
| `20%` Poisoning | `0.3383` | `18.0%` | **`0.6814`** | **`98.5%`** |
