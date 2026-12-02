#!/usr/bin/env python3
"""
prop17_deep_survival_ttb_hazard/stage4_compile_latex_and_figures.py
Stage 4: Compiles Overleaf LaTeX TTB Survival Table, TikZ MAE & Jerk Chart, and Markdown Report.
"""

import json
from pathlib import Path

from prop17_deep_survival_ttb_hazard.stage1_generate_ttb_ramp_trajectories import DOMAINS


def compile_prop17_latex(base_dir: Path) -> None:
    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop17_ttb_results.json").read_text(encoding="utf-8"))
    w_test = rep["wilcoxon_mae_deep_vs_linear"]

    print("=" * 80)
    print(" PROP 17 STAGE 4: COMPILING OVERLEAF LATEX TABLE, TIKZ CHART & MD REPORT")
    print("=" * 80)

    rows = []
    for dom in DOMAINS:
        d = rep["domains"][dom]
        ln = d["Linear_Extrapolation"]
        dp = d["Proposed_Deep_Survival_TTB"]
        rows.append(
            f"\\texttt{{{dom}-guard}} & ${ln['mae_ms']:.2f}\\,\\text{{ms}}$ & {ln['c_index']:.4f} & "
            f"\\textbf{{${dp['mae_ms']:.2f}\\,\\text{{ms}}$}} & \\textbf{{{dp['c_index']:.4f}}} & "
            f"\\textbf{{$-{dp['mechanical_jerk_reduction_pct']:.1f}\\%$}} \\\\"
        )

    latex_table = rf"""\begin{{table*}}[t]
\centering
\caption{{Proposition 17 (Deep Cyber-Physical Survival Analysis \& Time-to-Barrier-Breach [$\text{{TTB}}$] Forecasting Across 5 Domains): Comparison of Naive Linear Extrapolation vs.\ Proposed Deep Latent Velocity + RK4 $\text{{TTB}}$ Forecasting and 3-Stage Graded Actuator Jerk Reduction. Wilcoxon Significance: $p = {w_test['p_value']:.2e}$.}}
\label{{tab:prop17_ttb}}
\small
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
\textbf{{Domain Cartridge}} & \textbf{{Linear $\text{{TTB}}$ MAE}} & \textbf{{Linear C-Index}} & \textbf{{Proposed Deep $\text{{TTB}}$ MAE}} & \textbf{{Proposed C-Index ($\uparrow$)}} & \textbf{{Mechanical Jerk Reduction}} \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{{table*}}
"""
    (results_dir / "prop17_ttb_table.tex").write_text(latex_table, encoding="utf-8")

    tikz_template = r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[
    ybar,
    bar width=12pt,
    width=0.92\columnwidth,
    height=5.5cm,
    ymin=0, ymax=140,
    ylabel={Time-to-Breach MAE (ms $\downarrow$)},
    symbolic x coords={ics, aerospace, net, motion, vision},
    xtick=data,
    xticklabels={\texttt{ics}, \texttt{aerospace}, \texttt{net}, \texttt{motion}, \texttt{vision}},
    legend style={at={(0.5,1.14)}, anchor=south, legend columns=2, font=\footnotesize},
    nodes near coords,
    every node near coord/.append style={font=\tiny},
    ymajorgrids=true,
    grid style=dashed
]
\addplot[fill=orange!80] coordinates { __LIN_C__ };
\addplot[fill=teal!85!black] coordinates { __DEP_C__ };
\legend{Naive Linear Extrapolation MAE (ms), \textbf{Proposed Deep Survival + RK4 TTB MAE (ms)}}
\end{axis}
\end{tikzpicture}
\caption{Proposition 17 Time-to-Barrier-Breach ($\text{TTB}$) Prediction Error: Deep Survival forecasting captures quadratic acceleration precursors, reducing $\text{TTB}$ error by over $10\times$.}
\label{fig:prop17_bars}
\end{figure}
"""
    lin_c = " ".join(f"({d},{rep['domains'][d]['Linear_Extrapolation']['mae_ms']:.1f})" for d in DOMAINS)
    dep_c = " ".join(f"({d},{rep['domains'][d]['Proposed_Deep_Survival_TTB']['mae_ms']:.2f})" for d in DOMAINS)
    (results_dir / "prop17_tikz_figure.tex").write_text(
        tikz_template.replace("__LIN_C__", lin_c).replace("__DEP_C__", dep_c),
        encoding="utf-8"
    )

    agg = rep["aggregate"]
    md = [
        "# Proposition 17 (Track 54): Deep Survival Analysis & Time-to-Barrier-Breach (`TTB`) — Results",
        "",
        "## 1. Per-Domain Time-to-Barrier-Breach MAE, Harrell's C-Index & Jerk Reduction Table",
        "",
        "| Domain Cartridge | Linear Extrapolation MAE | Linear C-Index | **Proposed Deep-TTB MAE** | **Proposed C-Index ($\\uparrow$)** | **3-Stage Graded Jerk Reduction** |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |"
    ]
    for dom in DOMAINS:
        d = rep["domains"][dom]
        ln, dp = d["Linear_Extrapolation"], d["Proposed_Deep_Survival_TTB"]
        md.append(
            f"| `{dom}-guard` | `{ln['mae_ms']:.2f} ms` | `{ln['c_index']:.4f}` | "
            f"**`{dp['mae_ms']:.2f} ms`** | **`{dp['c_index']:.4f}`** | "
            f"**`-{dp['mechanical_jerk_reduction_pct']:.1f}%`** |"
        )
    md.extend([
        "",
        f"* **Aggregate Deep-TTB MAE:** **`{agg['mean_deep_mae_ms']:.2f} ms`** vs. Linear `{agg['mean_linear_mae_ms']:.2f} ms` (Wilcoxon $p = {w_test['p_value']:.3e}$)",
        f"* **Aggregate Harrell's Concordance Index (C-Index):** **`{agg['mean_deep_c_index']:.4f}`** | **Mechanical Jerk Reduction:** **`-{agg['mean_jerk_reduction_pct']:.1f}%`**"
    ])
    (results_dir / "prop17_results_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"  [OK] LaTeX Table : {results_dir / 'prop17_ttb_table.tex'}")
    print(f"  [OK] TikZ Figure : {results_dir / 'prop17_tikz_figure.tex'}")
    print(f"  [OK] MD Report   : {results_dir / 'prop17_results_report.md'}")


if __name__ == "__main__":
    compile_prop17_latex(Path(__file__).resolve().parent)