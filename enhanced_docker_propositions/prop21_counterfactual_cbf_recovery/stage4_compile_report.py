#!/usr/bin/env python3
"""Stage 4: Compiles Markdown report for Scenario 75 (Prop 21)."""
import json
from pathlib import Path

RES_DIR = Path(__file__).resolve().parent / "results"


def main():
    m = json.loads((RES_DIR / "prop21_enhanced_metrics.json").read_text())
    md = f"""# Proposition 21 Live Twin Report — Scenario 75 (Counterfactual Safe Recovery)

* **Scenario:** `{m['scenario']}` (`{m['subnet']}`) | **Cartridge:** `{m['cartridge']}`
* **Legacy Binary Trip Uptime:** `{m['legacy_binary_trip_uptime_pct']:.2f}%`
* **Proposed Counterfactual CBF Uptime:** **`{m['counterfactual_cbf_uptime_pct']:.2f}%`** | **Physical Breaches:** **`{m['post_recourse_breach_pct']:.2f}%`** ($p = {m['wilcoxon_p_value']:.3e}$)
* **Single-Threaded ONNX Latency:** `{m['onnx_mean_us']:.2f} µs`
"""
    (RES_DIR / "prop21_enhanced_results_report.md").write_text(md)
    print(f"  [PASS] Compiled {RES_DIR / 'prop21_enhanced_results_report.md'}")


if __name__ == "__main__":
    main()