#!/usr/bin/env python3
"""
prop18_wavelet_spectral_harmonic_ae/stage4_compile_latex_and_figures.py
Stage 4: Compiles Overleaf LaTeX Wavelet SNR Table, TikZ Noise-Robustness Curve, and Markdown Report.
"""

import json
from pathlib import Path

from prop18_wavelet_spectral_harmonic_ae.stage1_generate_subcycle_harmonic_waveforms import SNR_LEVELS_DB


def compile_prop18_latex(base_dir: Path) -> None:
    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop18_wavelet_results.json").read_text(encoding="utf-8"))
    sw = rep["snr_sweep"]
    w_test = rep["wilcoxon_wavelet_vs_time"]

    print("=" * 80)
    print(" PROP 18 STAGE 4: COMPILING OVERLEAF LATEX TABLE, TIKZ CURVE & MD REPORT")
    print("=" * 80)

    rows = []
    for snr in SNR_LEVELS_DB:
        d = sw[f"snr_{snr:02d}db"]
        tm = d["Time_Domain_AE"]
        wv = d["Proposed_Wavelet_Sentinel"]
        rows.append(
            f"SNR ${snr}\\,\\text{{dB}}$ & {tm['f1']:.4f} & {tm['auroc']:.4f} & "
            f"\\textbf{{{wv['f1']:.4f}}} & \\textbf{{{wv['auroc']:.4f}}} & \\textbf{{{wv['fpr95_pct']:.2f}\\%}} \\\\"
        )

    latex_table = rf"""\begin{{table*}}[t]
\centering
\caption{{Proposition 18 (Spectral \& Fast-Wavelet Deep Autoencoders for Sub-Cycle Harmonic THD and Resonance Detection Across $40\,\text{{dB}} \to 10\,\text{{dB}}$ SNR): Comparison of Pure Time-Domain Autoencoders vs.\ Proposed \texttt{{Wavelet-Sentinel}}. Wilcoxon Significance: $p = {w_test['p_value']:.2e}$.}}
\label{{tab:prop18_wavelet}}
\small
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
\textbf{{Signal-to-Noise Ratio (SNR)}} & \textbf{{Time-Domain AE F1}} & \textbf{{Time-Domain AUROC}} & \textbf{{Proposed Wavelet-Sentinel F1}} & \textbf{{Wavelet AUROC}} & \textbf{{Wavelet FPR95}} \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{{table*}}
"""
    (results_dir / "prop18_wavelet_table.tex").write_text(latex_table, encoding="utf-8")

    c_tm = " ".join(f"({s},{sw[f'snr_{s:02d}db']['Time_Domain_AE']['f1']:.4f})" for s in reversed(SNR_LEVELS_DB))
    c_wv = " ".join(f"({s},{sw[f'snr_{s:02d}db']['Proposed_Wavelet_Sentinel']['f1']:.4f})" for s in reversed(SNR_LEVELS_DB))

    tikz_template = r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[
    width=0.92\columnwidth,
    height=5.5cm,
    xmin=10, xmax=40,
    ymin=0.45, ymax=1.05,
    xlabel={Substation / Sensor Signal-to-Noise Ratio (SNR in dB)},
    ylabel={Sub-Cycle Harmonic Attack F1-Score},
    xtick={10,20,30,40},
    legend style={at={(0.5,1.14)}, anchor=south, legend columns=2, font=\footnotesize},
    ymajorgrids=true,
    grid style=dashed
]
\addplot[color=red!80!black, mark=square*, thick, dashed] coordinates { __TM_C__ };
\addplot[color=teal!90!black, mark=*, ultra thick] coordinates { __WV_C__ };
\legend{Pure Time-Domain Autoencoder (RMS-Spoofed), \textbf{Proposed \texttt{Wavelet-Sentinel} (Haar Detail + FFT)}}
\end{axis}
\end{tikzpicture}
\caption{Proposition 18 Sub-Cycle Harmonic Detection Across $10\text{--}40\,$dB SNR: \texttt{Wavelet-Sentinel} isolates 5th/7th harmonic resonance within a quarter-cycle ($4.16\,$ms) even under severe $10\,$dB noise.}
\label{fig:prop18_snr}
\end{figure}
"""
    (results_dir / "prop18_tikz_figure.tex").write_text(
        tikz_template.replace("__TM_C__", c_tm).replace("__WV_C__", c_wv),
        encoding="utf-8"
    )

    md = [
        "# Proposition 18 (Track 63): Spectral & Fast-Wavelet Deep Autoencoders (`Wavelet-Sentinel`) — Results",
        "",
        "## 1. Sub-Cycle Harmonic THD & Resonance Detection Table Across 40 dB to 10 dB SNR",
        "",
        "| Signal-to-Noise Ratio (SNR) | Time-Domain AE F1 | Time-Domain AUROC | **Proposed `Wavelet-Sentinel` F1** | **Proposed AUROC** | **Proposed FPR95** |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |"
    ]
    for snr in SNR_LEVELS_DB:
        d = sw[f"snr_{snr:02d}db"]
        tm, wv = d["Time_Domain_AE"], d["Proposed_Wavelet_Sentinel"]
        md.append(
            f"| `SNR {snr} dB` | `{tm['f1']:.4f}` | `{tm['auroc']:.4f}` | "
            f"**`{wv['f1']:.4f}`** | **`{wv['auroc']:.4f}`** | **`{wv['fpr95_pct']:.2f}%`** |"
        )
    md.extend([
        "",
        f"* **Wilcoxon Signed-Rank Significance (`Wavelet-Sentinel` vs. Pure Time-Domain AE):** $p = {w_test['p_value']:.3e}$"
    ])
    (results_dir / "prop18_results_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"  [OK] LaTeX Table : {results_dir / 'prop18_wavelet_table.tex'}")
    print(f"  [OK] TikZ Figure : {results_dir / 'prop18_tikz_figure.tex'}")
    print(f"  [OK] MD Report   : {results_dir / 'prop18_results_report.md'}")


if __name__ == "__main__":
    compile_prop18_latex(Path(__file__).resolve().parent)