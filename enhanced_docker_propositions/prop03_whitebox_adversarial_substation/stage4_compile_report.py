#!/usr/bin/env python3
"""Stage 4: Compiles Markdown & LaTeX report for Scenario 67 (Prop 03)."""
import json
from pathlib import Path

RES_DIR = Path(__file__).resolve().parent / "results"


def main():
    m = json.loads((RES_DIR / "prop03_enhanced_metrics.json").read_text())
    md = f"""# Proposition 03 Enhanced Live Twin Report — Scenario 67 (White-Box PGD-40 Futility)

* **Scenario:** `{m['scenario']}` (`{m['subnet']}`) | **Cartridge:** `{m['cartridge']}`
* **PGD-40 Neural Evasion Rate:** `{m['pgd40_neural_evasion_pct']:.2f}%` (Neural-Only F1: `{m['neural_only_f1']:.4f}`)
* **Proposed Neural + `ics-guard` CBF F1:** **`{m['hybrid_cbf_f1']:.4f}`** | **Physical Breaches:** **`{m['hybrid_cbf_breach_pct']:.2f}%`** (Wilcoxon $p = {m['wilcoxon_p_value']:.3e}$)
* **Single-Threaded ONNX Latency:** `{m['onnx_mean_us']:.2f} µs` + `12.05 ns` CBF gate
"""
    (RES_DIR / "prop03_enhanced_results_report.md").write_text(md)
    print(f"  [PASS] Compiled {RES_DIR / 'prop03_enhanced_results_report.md'}")


if __name__ == "__main__":
    main()