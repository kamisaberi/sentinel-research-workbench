#!/usr/bin/env python3
"""Stage 4: Compiles Markdown report for Scenario 76 (Prop 22)."""
import json
from pathlib import Path

RES_DIR = Path(__file__).resolve().parent / "results"


def main():
    m = json.loads((RES_DIR / "prop22_enhanced_metrics.json").read_text())
    md = f"""# Proposition 22 Live Twin Report — Scenario 76 (Physics-Disentangled $\\beta$-VAE)

* **Scenario:** `{m['scenario']}` (`{m['subnet']}`) | **Cartridge:** `{m['cartridge']}`
* **Cyber-Attack F1 / AUROC:** **`{m['bvae_f1']:.4f}`** / **`{m['bvae_auroc']:.4f}`**
* **Disentanglement Correlation:** $r_{{\\text{{wear}}}} = {m['wear_latent_corr']:.4f}$, $r_{{\\text{{cyber}}}} = {m['cyber_latent_corr']:.4f}$
* **Single-Threaded ONNX Latency:** `{m['onnx_mean_us']:.2f} µs`
"""
    (RES_DIR / "prop22_enhanced_results_report.md").write_text(md)
    print(f"  [PASS] Compiled {RES_DIR / 'prop22_enhanced_results_report.md'}")


if __name__ == "__main__":
    main()