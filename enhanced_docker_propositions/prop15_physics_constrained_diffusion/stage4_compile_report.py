#!/usr/bin/env python3
"""Stage 4: Compiles Markdown report for Scenario 72 (Prop 15)."""
import json
from pathlib import Path

RES_DIR = Path(__file__).resolve().parent / "results"


def main():
    m = json.loads((RES_DIR / "prop15_enhanced_metrics.json").read_text())
    md = f"""# Proposition 15 Enhanced Live Twin Report — Scenario 72 (Physics-Constrained Diffusion)

* **Scenario:** `{m['scenario']}` (`{m['subnet']}`) | **Cartridge:** `{m['cartridge']}`
* **Unconstrained Diffusion Plausibility:** `{m['unconstrained_diffusion_plausibility_pct']:.2f}%`
* **Proposed Physics-Constrained Diffusion Plausibility:** **`{m['physics_diffusion_plausibility_pct']:.2f}%`**
* **Single-Threaded ONNX Latency:** `{m['onnx_mean_us']:.2f} µs`
"""
    (RES_DIR / "prop15_enhanced_results_report.md").write_text(md)
    print(f"  [PASS] Compiled {RES_DIR / 'prop15_enhanced_results_report.md'}")


if __name__ == "__main__":
    main()