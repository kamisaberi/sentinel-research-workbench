#!/usr/bin/env python3
"""
prop05_shannon_entropy_ood_triage/stage4_compile_latex_and_figures.py
Stage 4: Compiles Overleaf LaTeX OOD Table, TikZ FPR95 & AUROC Chart, and Markdown Report.
"""

import json
from pathlib import Path


def compile_prop05_latex(base_dir: Path) -> None:
    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop05_ood_results.json").read_text(encoding="utf-8"))
    agg = rep["aggregate"]

    print("=" * 80)
    print(" PROP 05 STAGE 4: COMPILING OVERLEAF LATEX TABLE, TIKZ CHART & MD REPORT")
    print("=" * 80)

    msp = agg["MSP_MaxSoftmax"]
    mc = agg["MC_Dropout_10Pass"]
    en = agg["Energy_OOD"]
    pr = agg["Proposed_Shannon_Entropy_XDR"]

    latex_table = rf"""\begin{{table*}}[t]
\centering
\caption{{Proposition 05 (Open-Set Out-of-Distribution Zero-Day Triage Across 5 Domains): Comparison of Maximum Softmax Probability (MSP), 10-Pass Monte-Carlo Dropout, Energy-Based OOD Scoring, and Proposed Single-Pass Normalized Shannon Entropy + Autoencoder Surprise Routing.}}
\label{{tab:prop05_ood}}
\small
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
\textbf{{Uncertainty Quantification Method}} & \textbf{{OOD AUROC ($\uparrow$)}} & \textbf{{OOD AUPR ($\uparrow$)}} & \textbf{{FPR95 ($\downarrow$)}} & \textbf{{Calibration ECE ($\downarrow$)}} & \textbf{{Per-Frame Latency}} \\ \midrule
Max-Softmax Probability (MSP) & {msp['mean_auroc_ood']:.4f} & {msp['mean_aupr_ood']:.4f} & {msp['mean_fpr95_pct']:.2f}\% & {msp['mean_ece']:.4f} & ${msp['mean_latency_us']:.3f}\,\mu\text{{s}}$ \\
Monte-Carlo Dropout (10 Passes) & {mc['mean_auroc_ood']:.4f} & {mc['mean_aupr_ood']:.4f} & {mc['mean_fpr95_pct']:.2f}\% & {mc['mean_ece']:.4f} & ${mc['mean_latency_us']:.3f}\,\mu\text{{s}}$ \\
Energy-Based OOD Score ($T=1.5$) & {en['mean_auroc_ood']:.4f} & {en['mean_aupr_ood']:.4f} & {en['mean_fpr95_pct']:.2f}\% & {en['mean_ece']:.4f} & ${en['mean_latency_us']:.3f}\,\mu\text{{s}}$ \\
\textbf{{Proposed Shannon Entropy XDR}} & \textbf{{{pr['mean_auroc_ood']:.4f}}} & \textbf{{{pr['mean_aupr_ood']:.4f}}} & \textbf{{{pr['mean_fpr95_pct']:.2f}\%}} & \textbf{{{pr['mean_ece']:.4f}}} & \textbf{{${pr['mean_latency_us']:.3f}\,\mu\text{{s}}$}} \\
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    (results_dir / "prop05_ood_table.tex").write_text(latex_table, encoding="utf-8")

    tikz_template = r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[
    ybar,
    bar width=14pt,
    width=0.92\columnwidth,
    height=5.6cm,
    ymin=0, ymax=105,
    ylabel={Metric Percentage (\%)},
    symbolic x coords={MSP, MCDropout, EnergyOOD, ProposedShannon},
    xtick=data,
    xticklabels={Max-Softmax, MC-Dropout (10x), Energy-OOD, \textbf{Proposed Shannon-XDR}},
    legend style={at={(0.5,1.14)}, anchor=south, legend columns=2, font=\footnotesize},
    nodes near coords,
    every node near coord/.append style={font=\scriptsize},
    ymajorgrids=true,
    grid style=dashed
]
\addplot[fill=teal!85!black] coordinates { __AUROC_COORDS__ };
\addplot[fill=red!75!black] coordinates { __FPR_COORDS__ };
\legend{OOD Zero-Day AUROC ($\times 100\% \uparrow$), False Positive Rate @ 95\% TPR (FPR95 $\downarrow$)}
\end{axis}
\end{tikzpicture}
\caption{Proposition 05 Open-Set Zero-Day Triage: Proposed Shannon Entropy XDR maximizes OOD AUROC while minimizing FPR95 in a single forward pass.}
\label{fig:prop05_ood_bars}
\end{figure}
"""
    auroc_c = f"(MSP,{msp['mean_auroc_ood']*100:.1f}) (MCDropout,{mc['mean_auroc_ood']*100:.1f}) (EnergyOOD,{en['mean_auroc_ood']*100:.1f}) (ProposedShannon,{pr['mean_auroc_ood']*100:.1f})"
    fpr_c = f"(MSP,{msp['mean_fpr95_pct']:.1f}) (MCDropout,{mc['mean_fpr95_pct']:.1f}) (EnergyOOD,{en['mean_fpr95_pct']:.1f}) (ProposedShannon,{pr['mean_fpr95_pct']:.1f})"
    tikz_fig = tikz_template.replace("__AUROC_COORDS__", auroc_c).replace("__FPR_COORDS__", fpr_c)
    (results_dir / "prop05_tikz_figure.tex").write_text(tikz_fig, encoding="utf-8")

    md = [
        "# Proposition 05 (Track 23): Normalized Shannon Entropy OOD Zero-Day Triage — Experimental Results",
        "",
        "## 1. Aggregate Open-Set Zero-Day Detection & Calibration Table (5 Domains)",
        "",
        "| Uncertainty Method | OOD AUROC ($\\uparrow$) | OOD AUPR ($\\uparrow$) | FPR95 ($\\downarrow$) | Calibration ECE ($\\downarrow$) | Per-Frame Latency |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
        f"| **Proposed Shannon Entropy XDR** | **`{pr['mean_auroc_ood']:.4f}`** | **`{pr['mean_aupr_ood']:.4f}`** | **`{pr['mean_fpr95_pct']:.2f}%`** | **`{pr['mean_ece']:.4f}`** | **`{pr['mean_latency_us']:.3f} us`** |",
        f"| Energy-Based OOD Score ($T=1.5$) | `{en['mean_auroc_ood']:.4f}` | `{en['mean_aupr_ood']:.4f}` | `{en['mean_fpr95_pct']:.2f}%` | `{en['mean_ece']:.4f}` | `{en['mean_latency_us']:.3f} us` |",
        f"| Monte-Carlo Dropout (10 Passes) | `{mc['mean_auroc_ood']:.4f}` | `{mc['mean_aupr_ood']:.4f}` | `{mc['mean_fpr95_pct']:.2f}%` | `{mc['mean_ece']:.4f}` | `{mc['mean_latency_us']:.3f} us` |",
        f"| Max-Softmax Probability (MSP) | `{msp['mean_auroc_ood']:.4f}` | `{msp['mean_aupr_ood']:.4f}` | `{msp['mean_fpr95_pct']:.2f}%` | `{msp['mean_ece']:.4f}` | `{msp['mean_latency_us']:.3f} us` |"
    ]
    (results_dir / "prop05_results_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"  [OK] LaTeX Table : {results_dir / 'prop05_ood_table.tex'}")
    print(f"  [OK] TikZ Figure : {results_dir / 'prop05_tikz_figure.tex'}")
    print(f"  [OK] MD Report   : {results_dir / 'prop05_results_report.md'}")


if __name__ == "__main__":
    compile_prop05_latex(Path(__file__).resolve().parent)