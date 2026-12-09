#!/usr/bin/env python3
"""Stage 4: Compiles Markdown report for Scenario 71 (Prop 14)."""
import json
from pathlib import Path

RES_DIR = Path(__file__).resolve().parent / "results"


def main():
    m = json.loads((RES_DIR / "prop14_enhanced_metrics.json").read_text())
    md = f"""# Proposition 14 Enhanced Live Twin Report — Scenario 71 (Liquid SSM under PTP Jitter)

* **Scenario:** `{m['scenario']}` (`{m['subnet']}`) | **Cartridge:** `{m['cartridge']}`
* **Discrete Fixed-Step MLP F1:** `{m['discrete_mlp_f1']:.4f}`
* **Proposed Continuous-Time Liquid SSM F1 / AUROC:** **`{m['liquid_f1']:.4f}`** / **`{m['liquid_auroc']:.4f}`** ($p = {m['wilcoxon_p_value']:.3e}$)
* **Single-Threaded ONNX Latency:** `{m['onnx_mean_us']:.2f} µs`
"""
    (RES_DIR / "prop14_enhanced_results_report.md").write_text(md)
    print(f"  [PASS] Compiled {RES_DIR / 'prop14_enhanced_results_report.md'}")


if __name__ == "__main__":
    main()