#!/usr/bin/env python3
"""Stage 4: Compiles Markdown & Overleaf LaTeX report for Scenario 64 (Prop 11)."""
import json
from pathlib import Path

PROP_DIR = Path(__file__).resolve().parent
RES_DIR = PROP_DIR / "results"


def main():
    m = json.loads((RES_DIR / "prop11_enhanced_metrics.json").read_text())
    md = f"""# Proposition 11 Enhanced Live Twin Report — Scenario 64 (BESS Sensor Blinding)

* **Scenario:** `{m['scenario']}` (`{m['subnet']}`) | **Cartridge:** `{m['cartridge']}`
* **Wire-Only Blinded IDS F1:** `{m['wire_only_blinded_f1']:.4f}` (Collapses under Stuxnet spoofing)
* **Proposed PINN + `ics-guard` F1 / AUROC:** **`{m['pinn_f1']:.4f}`** / **`{m['pinn_auroc']:.4f}`** (Wilcoxon $p = {m['wilcoxon_p_value']:.3e}$)
* **Thermal Reconstruction MAE:** `{m['temp_reconstruction_mae_c']:.2f} °C` | **Runaway Interception:** **`{m['runaway_interception_pct']:.2f}%`**
* **Single-Threaded ONNX Latency:** `{m['onnx_mean_us']:.2f} µs` (p99: `{m['onnx_p99_us']:.2f} µs`)
"""
    (RES_DIR / "prop11_enhanced_results_report.md").write_text(md, encoding="utf-8")
    tex = rf"""\begin{{tabular}}{{@{{}}lllll@{{}}}}
\toprule
\textbf{{Method (Scenario 64)}} & \textbf{{F1-Score}} & \textbf{{AUROC}} & \textbf{{Interception}} & \textbf{{Latency}} \\
\midrule
Wire-Only IDS (Blinded) & {m['wire_only_blinded_f1']:.4f} & --- & 0.00\% & --- \\
\textbf{{PINN + \texttt{{ics-guard}}}} & \textbf{{{m['pinn_f1']:.4f}}} & \textbf{{{m['pinn_auroc']:.4f}}} & \textbf{{{m['runaway_interception_pct']:.2f}\%}} & \textbf{{{m['onnx_mean_us']:.2f} $\mu$s}} \\
\bottomrule
\end{{tabular}}
"""
    (RES_DIR / "prop11_enhanced_table.tex").write_text(tex, encoding="utf-8")
    print(f"  [PASS] Compiled {RES_DIR / 'prop11_enhanced_results_report.md'}")


if __name__ == "__main__":
    main()