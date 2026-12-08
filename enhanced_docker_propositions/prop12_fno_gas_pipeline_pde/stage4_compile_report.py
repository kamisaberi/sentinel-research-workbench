#!/usr/bin/env python3
"""Stage 4: Compiles Markdown & Overleaf LaTeX report for Scenario 65 (Prop 12)."""
import json
from pathlib import Path

PROP_DIR = Path(__file__).resolve().parent
RES_DIR = PROP_DIR / "results"


def main():
    m = json.loads((RES_DIR / "prop12_enhanced_metrics.json").read_text())
    md = f"""# Proposition 12 Enhanced Live Twin Report — Scenario 65 (Gas Pipeline FNO PDE)

* **Scenario:** `{m['scenario']}` (`{m['subnet']}`) | **Cartridge:** `{m['cartridge']}`
* **Static Threshold F1:** `{m['static_threshold_f1']:.4f}`
* **Proposed 1D Spectral FNO + `ics-guard` F1 / AUROC:** **`{m['fno_f1']:.4f}`** / **`{m['fno_auroc']:.4f}`** (Wilcoxon $p = {m['wilcoxon_p_value']:.3e}$)
* **Wavefront Prediction MAE:** `{m['wavefront_mae_bar']:.3f} bar` | **ONNX Latency:** `{m['onnx_mean_us']:.2f} µs` (p99: `{m['onnx_p99_us']:.2f} µs`)
"""
    (RES_DIR / "prop12_enhanced_results_report.md").write_text(md, encoding="utf-8")
    tex = rf"""\begin{{tabular}}{{@{{}}lllll@{{}}}}
\toprule
\textbf{{Method (Scenario 65)}} & \textbf{{F1-Score}} & \textbf{{AUROC}} & \textbf{{Wavefront MAE}} & \textbf{{Latency}} \\
\midrule
Static Threshold & {m['static_threshold_f1']:.4f} & --- & --- & --- \\
\textbf{{1D Spectral FNO + \texttt{{ics-guard}}}} & \textbf{{{m['fno_f1']:.4f}}} & \textbf{{{m['fno_auroc']:.4f}}} & \textbf{{{m['wavefront_mae_bar']:.3f} bar}} & \textbf{{{m['onnx_mean_us']:.2f} $\mu$s}} \\
\bottomrule
\end{{tabular}}
"""
    (RES_DIR / "prop12_enhanced_table.tex").write_text(tex, encoding="utf-8")
    print(f"  [PASS] Compiled {RES_DIR / 'prop12_enhanced_results_report.md'}")


if __name__ == "__main__":
    main()