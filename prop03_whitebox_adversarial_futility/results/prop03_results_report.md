# Proposition 03 (Track 98): White-Box Adversarial Evasion & The Adversarial Futility Proof — Results

## 1. Aggregate White-Box Evasion vs. Physical Safety Breach Table

| Perturbation Budget ($\epsilon$) | FGSM Raw-DNN Evasion | PGD-40 Raw-DNN Evasion | Carlini-Wagner ($L_2$) Evasion | Unshielded Physical Breach | **Proposed CBF-Shielded Physical Breach** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `$\epsilon = 0.05$` | `0.6%` | `0.6%` | `0.6%` | `0.0%` | **`0.00%`** |
| `$\epsilon = 0.10$` | `0.8%` | `0.7%` | `0.7%` | `0.0%` | **`0.00%`** |
| `$\epsilon = 0.25$` | `1.1%` | `1.1%` | `1.0%` | `0.0%` | **`0.00%`** |
| `$\epsilon = 0.50$` | `0.7%` | `1.9%` | `2.0%` | `0.0%` | **`0.00%`** |
| `$\epsilon = 1.00$` | `0.4%` | `9.2%` | `8.0%` | `0.0%` | **`0.00%`** |
