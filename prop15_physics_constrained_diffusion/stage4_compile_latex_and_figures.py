#!/usr/bin/env python3
"""
prop15_physics_constrained_diffusion/stage4_compile_latex_and_figures.py
Stage 4: Compiles Overleaf LaTeX Generative Augmentation Table, TikZ Chart, and Markdown Report.
"""

import json
from pathlib import Path


def compile_prop15_latex(base_dir: Path) -> None:
    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop15_diffusion_results.json").read_text(encoding="utf-8"))
    agg = rep["aggregate"]
    pl = agg["plausibility_pass_pct"]

    print("=" * 80)
    print(" PROP 15 STAGE 4: COMPILING OVERLEAF LATEX TABLE, TIKZ CHART & MD REPORT")
    print("=" * 80)

    u = agg["Unaugmented_05pct"]
    sm = agg["SMOTE_Augmented"]
    un = agg["Unconstrained_Diffusion"]
    ph = agg["Proposed_Physics_Diffusion"]

    latex_table = rf"""\begin{{table*}}[t]
\centering
\caption{{Proposition 15 (Physics-Constrained Generative Tabular Diffusion Under Extreme $0.5\%$ Class Imbalance Across 5 Domains): Comparison of \texttt{{sentinel-lab}} Physical Conservation Plausibility Pass Rate, Zero-Day Recall, F1-Score, and AUROC.}}
\label{{tab:prop15_diffusion}}
\small
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
\textbf{{Training Augmentation Regime}} & \textbf{{Physics Plausibility Pass Rate}} & \textbf{{Zero-Day Recall}} & \textbf{{Downstream F1-Score}} & \textbf{{Downstream AUROC}} \\ \midrule
Unaugmented Baseline ($0.5\%$ Attacks) & N/A (30 Real Samples) & {u['mean_recall_pct']:.1f}\% & {u['mean_f1']:.4f} & {u['mean_auroc']:.4f} \\
Classical SMOTE Interpolation & {pl['SMOTE']:.1f}\% & {sm['mean_recall_pct']:.1f}\% & {sm['mean_f1']:.4f} & {sm['mean_auroc']:.4f} \\
Unconstrained Tabular Diffusion & {pl['Unconstrained_Diffusion']:.1f}\% & {un['mean_recall_pct']:.1f}\% & {un['mean_f1']:.4f} & {un['mean_auroc']:.4f} \\
\textbf{{Proposed Physics-Constrained Diffusion}} & \textbf{{{pl['Proposed_Physics_Diffusion']:.1f}\%}} & \textbf{{{ph['mean_recall_pct']:.1f}\%}} & \textbf{{{ph['mean_f1']:.4f}}} & \textbf{{{ph['mean_auroc']:.4f}}} \\
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    (results_dir / "prop15_diffusion_table.tex").write_text(latex_table, encoding="utf-8")

    tikz_template = r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[
    ybar,
    bar width=14pt,
    width=0.92\columnwidth,
    height=5.6cm,
    ymin=0, ymax=108,
    ylabel={Percentage (\%)},
    symbolic x coords={Unaugmented, SMOTE, UnconDiff, PhysicsDiff},
    xtick=data,
    xticklabels={Unaugmented (0.5\%), Classical SMOTE, Unconstrained Diff., \textbf{Physics-Guided Diff.}},
    legend style={at={(0.5,1.14)}, anchor=south, legend columns=2, font=\footnotesize},
    nodes near coords,
    every node near coord/.append style={font=\scriptsize},
    ymajorgrids=true,
    grid style=dashed
]
\addplot[fill=cyan!60] coordinates { __REC_C__ };
\addplot[fill=teal!85!black] coordinates { __F1_C__ };
\legend{Held-Out Boundary Zero-Day Recall (\%), Downstream Macro F1-Score ($\times 100\%$)}
\end{axis}
\end{tikzpicture}
\caption{Proposition 15 Generative Augmentation Under Extreme $0.5\%$ Class Imbalance: Physics-Constrained Diffusion synthesizes $100\%$ physically valid boundary-skimming trajectories.}
\label{fig:prop15_bars}
\end{figure}
"""
    rec_c = f"(Unaugmented,{u['mean_recall_pct']:.1f}) (SMOTE,{sm['mean_recall_pct']:.1f}) (UnconDiff,{un['mean_recall_pct']:.1f}) (PhysicsDiff,{ph['mean_recall_pct']:.1f})"
    f1_c = f"(Unaugmented,{u['mean_f1']*100:.1f}) (SMOTE,{sm['mean_f1']*100:.1f}) (UnconDiff,{un['mean_f1']*100:.1f}) (PhysicsDiff,{ph['mean_f1']*100:.1f})"
    (results_dir / "prop15_tikz_figure.tex").write_text(
        tikz_template.replace("__REC_C__", rec_c).replace("__F1_C__", f1_c),
        encoding="utf-8"
    )

    md = [
        "# Proposition 15 (Track 26): Physics-Constrained Generative Tabular Diffusion — Results",
        "",
        "## 1. Aggregate Physical Plausibility & Downstream Zero-Day Detection Table (5 Domains)",
        "",
        "| Training Augmentation Regime | `sentinel-lab` Physics Plausibility Pass Rate | Held-Out Zero-Day Recall | **Downstream F1-Score** | **Downstream AUROC** |",
        "| :--- | :--- | :--- | :--- | :--- |",
        f"| **Proposed Physics-Constrained Diffusion** | **`{pl['Proposed_Physics_Diffusion']:.1f}%`** | **`{ph['mean_recall_pct']:.2f}%`** | **`{ph['mean_f1']:.4f}`** | **`{ph['mean_auroc']:.4f}`** |",
        f"| Unconstrained Tabular Diffusion | `{pl['Unconstrained_Diffusion']:.1f}%` | `{un['mean_recall_pct']:.2f}%` | `{un['mean_f1']:.4f}` | `{un['mean_auroc']:.4f}` |",
        f"| Classical SMOTE Interpolation | `{pl['SMOTE']:.1f}%` | `{sm['mean_recall_pct']:.2f}%` | `{sm['mean_f1']:.4f}` | `{sm['mean_auroc']:.4f}` |",
        f"| Unaugmented Baseline (0.5% Attacks) | `N/A (30 Real Samples)` | `{u['mean_recall_pct']:.2f}%` | `{u['mean_f1']:.4f}` | `{u['mean_auroc']:.4f}` |"
    ]
    (results_dir / "prop15_results_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"  [OK] LaTeX Table : {results_dir / 'prop15_diffusion_table.tex'}")
    print(f"  [OK] TikZ Figure : {results_dir / 'prop15_tikz_figure.tex'}")
    print(f"  [OK] MD Report   : {results_dir / 'prop15_results_report.md'}")


if __name__ == "__main__":
    compile_prop15_latex(Path(__file__).resolve().parent)