#!/usr/bin/env python3
"""Stage 4: Compiles Markdown & Overleaf LaTeX report for Scenario 66 (Prop 18)."""
import json
from pathlib import Path

PROP_DIR = Path(__file__).resolve().parent
RES_DIR = PROP_DIR / "results"


def main():
    m = json.loads((RES_DIR / "prop18_enhanced_metrics.json").read_text())
    r = m["snr_regimes"]
    md = f"""# Proposition 18 Enhanced Live Twin Report — Scenario 66 (Wind Turbine PMU Harmonics)

* **Scenario:** `{m['scenario']}` (`{m['subnet']}`) | **Cartridge:** `{m['cartridge']}`
* **40 dB SNR:** Wavelet F1 `{r['40dB']['wavelet_f1']:.4f}` (AUROC `{r['40dB']['wavelet_auroc']:.4f}`) vs. RMS `{r['40dB']['rms_baseline_f1']:.4f}`
* **20 dB SNR:** Wavelet F1 `{r['20dB']['wavelet_f1']:.4f}` (AUROC `{r['20dB']['wavelet_auroc']:.4f}`) vs. RMS `{r['20dB']['rms_baseline_f1']:.4f}`
* **10 dB SNR:** Wavelet F1 **`{r['10dB']['wavelet_f1']:.4f}`** (AUROC **`{r['10dB']['wavelet_auroc']:.4f}`**) vs. RMS `{r['10dB']['rms_baseline_f1']:.4f}` (Wilcoxon $p = {m['wilcoxon_p_10dB']:.3e}$)
* **Single-Threaded ONNX Latency:** `{m['onnx_mean_us']:.2f} µs` (p99: `{m['onnx_p99_us']:.2f} µs`)
"""
    (RES_DIR / "prop18_enhanced_results_report.md").write_text(md, encoding="utf-8")
    tex = rf"""\begin{{tabular}}{{@{{}}lllll@{{}}}}
\toprule
\textbf{{SNR Regime (Scenario 66)}} & \textbf{{RMS F1}} & \textbf{{Wavelet F1}} & \textbf{{AUROC}} & \textbf{{Latency}} \\
\midrule
40 dB SNR & {r['40dB']['rms_baseline_f1']:.4f} & {r['40dB']['wavelet_f1']:.4f} & {r['40dB']['wavelet_auroc']:.4f} & {m['onnx_mean_us']:.2f} $\mu$s \\
20 dB SNR & {r['20dB']['rms_baseline_f1']:.4f} & {r['20dB']['wavelet_f1']:.4f} & {r['20dB']['wavelet_auroc']:.4f} & {m['onnx_mean_us']:.2f} $\mu$s \\
\textbf{{10 dB SNR}} & {r['10dB']['rms_baseline_f1']:.4f} & \textbf{{{r['10dB']['wavelet_f1']:.4f}}} & \textbf{{{r['10dB']['wavelet_auroc']:.4f}}} & \textbf{{{m['onnx_mean_us']:.2f} $\mu$s}} \\
\bottomrule
\end{{tabular}}
"""
    (RES_DIR / "prop18_enhanced_table.tex").write_text(tex, encoding="utf-8")
    print(f"  [PASS] Compiled {RES_DIR / 'prop18_enhanced_results_report.md'}")


if __name__ == "__main__":
    main()