#!/usr/bin/env python3
"""Stage 4: Compiles Markdown report for Scenario 73 (Prop 16)."""
import json
from pathlib import Path

RES_DIR = Path(__file__).resolve().parent / "results"


def main():
    m = json.loads((RES_DIR / "prop16_enhanced_metrics.json").read_text())
    md = f"""# Proposition 16 Enhanced Live Twin Report — Scenario 73 (CBF-Gated Test-Time Training)

* **Scenario:** `{m['scenario']}` (`{m['subnet']}`) | **Cartridge:** `{m['cartridge']}`
* **Un-Gated TTT F1 (Poisoned):** `{m['ungated_ttt_f1']:.4f}`
* **Proposed CBF-Gated TTT F1:** **`{m['cbf_gated_ttt_f1']:.4f}`** (Safe-Shift FPR: `{m['safe_shift_fpr_pct']:.2f}%`, Attack Recall: **`{m['attack_recall_pct']:.1f}%`**)
* **Single-Threaded ONNX Latency:** `{m['onnx_mean_us']:.2f} µs`
"""
    (RES_DIR / "prop16_enhanced_results_report.md").write_text(md)
    print(f"  [PASS] Compiled {RES_DIR / 'prop16_enhanced_results_report.md'}")


if __name__ == "__main__":
    main()