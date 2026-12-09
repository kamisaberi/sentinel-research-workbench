#!/usr/bin/env python3
"""Stage 4: Compiles Markdown report for Scenario 69 (Prop 08)."""
import json
from pathlib import Path

RES_DIR = Path(__file__).resolve().parent / "results"


def main():
    m = json.loads((RES_DIR / "prop08_enhanced_metrics.json").read_text())
    md = f"""# Proposition 08 Enhanced Live Twin Report — Scenario 69 (Causal DAG Fault vs. Attack)

* **Scenario:** `{m['scenario']}` (`{m['subnet']}`) | **Cartridge:** `{m['cartridge']}`
* **Non-Causal Threshold F1:** `{m['naive_f1']:.4f}` (False Quarantine on Wear: `{m['naive_wear_false_quarantine_pct']:.2f}%`)
* **Proposed Causal DAG + `ics-guard` F1:** **`{m['causal_f1']:.4f}`** (False Quarantine: **`{m['causal_wear_false_quarantine_pct']:.2f}%`**, **`{m['false_quarantine_reduction_pct']:.2f}%` reduction**, $p = {m['wilcoxon_p_value']:.3e}$)
* **Single-Threaded ONNX Latency:** `{m['onnx_mean_us']:.2f} µs`
"""
    (RES_DIR / "prop08_enhanced_results_report.md").write_text(md)
    print(f"  [PASS] Compiled {RES_DIR / 'prop08_enhanced_results_report.md'}")


if __name__ == "__main__":
    main()