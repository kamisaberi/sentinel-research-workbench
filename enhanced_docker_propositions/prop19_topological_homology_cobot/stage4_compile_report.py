#!/usr/bin/env python3
"""Stage 4: Compiles Markdown report for Scenario 74 (Prop 19)."""
import json
from pathlib import Path

RES_DIR = Path(__file__).resolve().parent / "results"


def main():
    m = json.loads((RES_DIR / "prop19_enhanced_metrics.json").read_text())
    md = f"""# Proposition 19 Enhanced Live Twin Report — Scenario 74 (Topological Persistent Homology)

* **Scenario:** `{m['scenario']}` (`{m['subnet']}`) | **Cartridge:** `{m['cartridge']}`
* **Proposed `Topological-Sentinel` + `motion-guard` F1 / AUROC:** **`{m['topo_f1']:.4f}`** / **`{m['topo_auroc']:.4f}`**
* **Phase-Space Wasserstein Shift ($\Delta W_1$):** `{m['persistence_wasserstein_w1']:.3f}` | **ONNX Latency:** `{m['onnx_mean_us']:.2f} µs`
"""
    (RES_DIR / "prop19_enhanced_results_report.md").write_text(md)
    print(f"  [PASS] Compiled {RES_DIR / 'prop19_enhanced_results_report.md'}")


if __name__ == "__main__":
    main()