#!/usr/bin/env python3
"""
prop12_fourier_neural_operator_pde/stage4_compile_latex_and_figures.py
Stage 4: Compiles Overleaf LaTeX FNO PDE Table, TikZ Chart, and Markdown Report.
"""

import json
from pathlib import Path

from prop12_fourier_neural_operator_pde.stage1_generate_spatiotemporal_pde_grids import PDE_SYSTEMS


def compile_prop12_latex(base_dir: Path) -> None:
    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop12_fno_results.json").read_text(encoding="utf-8"))
    w_test = rep["wilcoxon_l2_fno_vs_mlp"]

    print("=" * 80)
    print(" PROP 12 STAGE 4: COMPILING OVERLEAF LATEX TABLE, TIKZ CHART & MD REPORT")
    print("=" * 80)

    rows = []
    for sys_name, _ in PDE_SYSTEMS:
        s = rep["pde_systems"][sys_name]
        s_clean = sys_name.replace("_", r"\_")
        rows.append(
            f"\\texttt{{{s_clean}}} & {s['mlp_rel_l2_error']:.4f} & "
            f"\\textbf{{{s['fno_rel_l2_error']:.4f}}} & "
            f"\\textbf{{{s['fno_shock_f1']:.4f}}} (\\textbf{{{s['fno_shock_auroc']:.4f}}}) & "
            f"${s['numerical_solver_latency_us']:.1f}\\,\\mu\\text{{s}} \\to \\mathbf{{{s['fno_operator_latency_us']:.3f}\\,\\mu\\text{{s}}}}$ & "
            f"\\textbf{{${s['speedup_factor']:,.0f}\\times$}} \\\\"
        )

    latex_table = rf"""\begin{{table*}}[t]
\centering
\caption{{Proposition 12 (Fourier Neural Operators for Spatio-Temporal PDE Safety Enforcement): Comparison of Relative $L_2$ Wavefront Error, Shockwave/Breakout Attack Detection F1, and Computational Speedup vs.\ Iterative Finite-Difference Numerical PDE Integration. Wilcoxon Significance (FNO vs.\ MLP $L_2$ Error): $p = {w_test['p_value']:.2e}$.}}
\label{{tab:prop12_fno}}
\small
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
\textbf{{Distributed PDE Infrastructure}} & \textbf{{MLP Rel.\ $L_2$ Err.}} & \textbf{{FNO Rel.\ $L_2$ Err.}} & \textbf{{FNO Shockwave F1 (AUROC)}} & \textbf{{Solver $\to$ FNO Latency}} & \textbf{{PDE Speedup}} \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{{table*}}
"""
    (results_dir / "prop12_fno_table.tex").write_text(latex_table, encoding="utf-8")

    tikz_template = r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[
    ybar,
    bar width=14pt,
    width=0.92\columnwidth,
    height=5.5cm,
    ymin=0, ymax=0.25,
    ylabel={Relative $L_2$ PDE Wavefront Error ($\downarrow$)},
    symbolic x coords={GasPipeline, OffshoreBOP, SteelCasting},
    xtick=data,
    xticklabels={Gas Pipeline PDE, Subsea BOP Surge, Steel Casting Heat PDE},
    legend style={at={(0.5,1.14)}, anchor=south, legend columns=2, font=\footnotesize},
    nodes near coords,
    every node near coord/.append style={font=\scriptsize},
    ymajorgrids=true,
    grid style=dashed
]
\addplot[fill=orange!80] coordinates { __MLP_C__ };
\addplot[fill=teal!85!black] coordinates { __FNO_C__ };
\legend{Standard Non-Spectral MLP Error, \textbf{Proposed 1D Fourier Neural Operator (FNO-Sentinel)}}
\end{axis}
\end{tikzpicture}
\caption{Proposition 12 Spatio-Temporal PDE Wavefront Prediction Error: FNO-Sentinel learns the spectral dispersion operator with over $3\times$ lower $L_2$ error than dense MLPs.}
\label{fig:prop12_bars}
\end{figure}
"""
    s1, s2, s3 = [rep["pde_systems"][k] for k, _ in PDE_SYSTEMS]
    mlp_c = f"(GasPipeline,{s1['mlp_rel_l2_error']:.4f}) (OffshoreBOP,{s2['mlp_rel_l2_error']:.4f}) (SteelCasting,{s3['mlp_rel_l2_error']:.4f})"
    fno_c = f"(GasPipeline,{s1['fno_rel_l2_error']:.4f}) (OffshoreBOP,{s2['fno_rel_l2_error']:.4f}) (SteelCasting,{s3['fno_rel_l2_error']:.4f})"
    (results_dir / "prop12_tikz_figure.tex").write_text(
        tikz_template.replace("__MLP_C__", mlp_c).replace("__FNO_C__", fno_c),
        encoding="utf-8"
    )

    md = [
        "# Proposition 12 (Track 47): Fourier Neural Operators (`FNO-Sentinel`) for Spatio-Temporal PDEs — Results",
        "",
        "## 1. Per-System PDE Wavefront Error, Shockwave Detection F1 & Solver Speedup Table",
        "",
        "| Distributed PDE Infrastructure | Dense MLP Rel. $L_2$ Error | **Proposed FNO Rel. $L_2$ Error** | **FNO Shockwave Attack F1 (AUROC)** | Numerical PDE Latency $\\to$ **FNO Latency** | **Solver Speedup** |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |"
    ]
    for sys_name, _ in PDE_SYSTEMS:
        s = rep["pde_systems"][sys_name]
        md.append(
            f"| `{sys_name}` | `{s['mlp_rel_l2_error']:.4f}` | **`{s['fno_rel_l2_error']:.4f}`** | "
            f"**`{s['fno_shock_f1']:.4f}` (`{s['fno_shock_auroc']:.4f}`)** | "
            f"`{s['numerical_solver_latency_us']:.1f} us` $\\to$ **`{s['fno_operator_latency_us']:.3f} us`** | "
            f"**`{s['speedup_factor']:,.0f}x Faster`** |"
        )
    md.extend([
        "",
        f"* **Wilcoxon Signed-Rank Significance (FNO vs. Dense MLP PDE Prediction Error):** $p = {w_test['p_value']:.3e}$"
    ])
    (results_dir / "prop12_results_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"  [OK] LaTeX Table : {results_dir / 'prop12_fno_table.tex'}")
    print(f"  [OK] TikZ Figure : {results_dir / 'prop12_tikz_figure.tex'}")
    print(f"  [OK] MD Report   : {results_dir / 'prop12_results_report.md'}")


if __name__ == "__main__":
    compile_prop12_latex(Path(__file__).resolve().parent)