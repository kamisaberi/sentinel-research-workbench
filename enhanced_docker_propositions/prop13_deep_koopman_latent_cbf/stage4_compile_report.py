#!/usr/bin/env python3
"""Stage 4: Compiles Markdown report for Scenario 70 (Prop 13)."""
import json
from pathlib import Path

RES_DIR = Path(__file__).resolve().parent / "results"


def main():
    m = json.loads((RES_DIR / "prop13_enhanced_metrics.json").read_text())
    md = f"""# Proposition 13 Enhanced Live Twin Report — Scenario 70 (Deep Koopman Latent CBF)

* **Scenario:** `{m['scenario']}` (`{m['subnet']}`) | **Cartridge:** `{m['cartridge']}`
* **Deep Koopman + `ics-guard` F1 / AUROC:** **`{m['koopman_f1']:.4f}`** / **`{m['koopman_auroc']:.4f}`** (Next-State MSE: `{m['state_pred_mse']:.4f}`)
* **Speedup vs. 20-Step RK4:** **`{m['speedup_vs_rk4']:.1f}×`** (`{m['koopman_onnx_us']:.2f} µs` ONNX vs. `{m['rk4_20step_us']:.2f} µs` RK4)
"""
    (RES_DIR / "prop13_enhanced_results_report.md").write_text(md)
    print(f"  [PASS] Compiled {RES_DIR / 'prop13_enhanced_results_report.md'}")


if __name__ == "__main__":
    main()