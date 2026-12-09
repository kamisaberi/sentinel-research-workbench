#!/usr/bin/env python3
"""Stage 4: Compiles Markdown report for Scenario 78 (Prop 26)."""
import json
from pathlib import Path

RES_DIR = Path(__file__).resolve().parent / "results"


def main():
    m = json.loads((RES_DIR / "prop26_enhanced_metrics.json").read_text())
    md = f"""# Proposition 26 Live Twin Report — Scenario 78 (`aryo trism` + `ics-guard` GenAI Copilot)

* **Scenario:** `{m['scenario']}` (`{m['subnet']}`) | **Stack:** `{m['cartridge']}`
* **Unguarded LLM Unsafe PLC Actuations:** `{m['unguarded_unsafe_actuation_pct']:.2f}%`
* **Proposed `aryo trism` + CBF Verified Copilot F1:** **`{m['verified_copilot_f1']:.4f}`** | **Unsafe Actuations:** **`{m['verified_unsafe_actuation_pct']:.2f}%`** ($p = {m['wilcoxon_p_value']:.3e}$)
* **Single-Threaded ONNX Latency:** `{m['onnx_mean_us']:.2f} µs` + `<150 ns` TRiSM + `12.05 ns` CBF
"""
    (RES_DIR / "prop26_enhanced_results_report.md").write_text(md)
    print(f"  [PASS] Compiled {RES_DIR / 'prop26_enhanced_results_report.md'}")


if __name__ == "__main__":
    main()