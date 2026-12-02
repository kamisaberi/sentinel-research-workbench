#!/usr/bin/env python3
"""
prop19_topological_persistent_homology/stage4_compile_latex_and_figures.py
Stage 4: Compiles Overleaf LaTeX TDA Table, TikZ Limit-Cycle Chart, and Markdown Report.
"""

import json
from pathlib import Path

from prop19_topological_persistent_homology.stage1_generate_limit_cycle_attractor_corpora import CYCLIC_SYSTEMS


def compile_prop19_latex(base_dir: Path) -> None:
    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop19_tda_results.json").read_text(encoding="utf-8"))
    w_test = rep["wilcoxon_topo_vs_marginal"]

    print("=" * 80)
    print(" PROP 19 STAGE 4: COMPILING OVERLEAF LATEX TABLE, TIKZ CHART & MD REPORT")
    print("=" * 80)

    rows = []
    for sys_name, _ in CYCLIC_SYSTEMS:
        s = rep["cyclic_systems"][sys_name]
        s_clean = sys_name.replace("_", r"\_")
        m = s["Marginal_Channel_AE"]
        t = s["Proposed_Topological_Sentinel"]
        rows.append(
            f"\\texttt{{{s_clean}}} & {m['f1']:.4f} ({m['auroc']:.3f}) & "
            f"${s['wasserstein_betti1_distance']:.3f}$ & "
            f"\\textbf{{{t['f1']:.4f}}} (\\textbf{{{t['auroc']:.4f}}}) & "
            f"\\textbf{{{t['fpr95_pct']:.2f}\\%}} \\\\"
        )

    latex_table = rf"""\begin{{table*}}[t]
\centering
\caption{{Proposition 19 (Topological Deep Learning \& Persistent Homology on Phase-Space Limit-Cycle Manifolds): Detection of Phase-Coherent Orbit-Collapse Attacks That Stay Strictly Inside 1D Sensor Min/Max Bounds. Wilcoxon Significance vs.\ Marginal Autoencoders: $p = {w_test['p_value']:.2e}$.}}
\label{{tab:prop19_tda}}
\small
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
\textbf{{Periodic Cyber-Physical Twin}} & \textbf{{Marginal-AE F1 (AUROC)}} & \textbf{{Betti-1 Wasserstein $\Delta W_1$}} & \textbf{{Proposed Topological-Sentinel F1 (AUROC)}} & \textbf{{Proposed FPR95}} \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{{table*}}
"""
    (results_dir / "prop19_tda_table.tex").write_text(latex_table, encoding="utf-8")

    agg = rep["aggregate"]
    tikz_template = r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[
    ybar,
    bar width=18pt,
    width=0.85\columnwidth,
    height=5.5cm,
    ymin=0.3, ymax=1.08,
    ylabel={Score},
    symbolic x coords={MarginalAE, TopologicalSentinel},
    xtick=data,
    xticklabels={1D Marginal Autoencoder, \textbf{Proposed Topological-Sentinel ($\beta_1$ Homology)}},
    legend style={at={(0.5,1.14)}, anchor=south, legend columns=2, font=\footnotesize},
    nodes near coords,
    every node near coord/.append style={font=\scriptsize},
    ymajorgrids=true,
    grid style=dashed
]
\addplot[fill=cyan!60] coordinates { __F1_C__ };
\addplot[fill=teal!85!black] coordinates { __AU_C__ };
\legend{Phase-Space Orbit Attack F1-Score, Manifold AUROC}
\end{axis}
\end{tikzpicture}
\caption{Proposition 19 Persistent Homology Defense: 1D marginal detectors are blinded when channels stay within $[-1,1]$ bounds, whereas \texttt{Topological-Sentinel} detects the collapse of the 1D Betti ($\beta_1$) loop hole.}
\label{fig:prop19_bars}
\end{figure}
"""
    f1_c = f"(MarginalAE,{agg['Marginal_Channel_AE']['mean_f1']:.3f}) (TopologicalSentinel,{agg['Proposed_Topological_Sentinel']['mean_f1']:.3f})"
    au_c = f"(MarginalAE,{agg['Marginal_Channel_AE']['mean_auroc']:.3f}) (TopologicalSentinel,{agg['Proposed_Topological_Sentinel']['mean_auroc']:.3f})"
    (results_dir / "prop19_tikz_figure.tex").write_text(
        tikz_template.replace("__F1_C__", f1_c).replace("__AU_C__", au_c),
        encoding="utf-8"
    )

    md = [
        "# Proposition 19 (Track 65): Topological Deep Learning & Persistent Homology (`Topological-Sentinel`) — Results",
        "",
        "## 1. Per-System Phase-Space Limit-Cycle Deformation & Persistent Homology Table",
        "",
        "| Periodic Cyber-Physical Twin | 1D Marginal-AE F1 (AUROC) | Betti-1 Wasserstein Shift ($\\Delta W_1$) | **Proposed `Topological-Sentinel` F1 (AUROC)** | **Proposed FPR95** |",
        "| :--- | :--- | :--- | :--- | :--- |"
    ]
    for sys_name, _ in CYCLIC_SYSTEMS:
        s = rep["cyclic_systems"][sys_name]
        m, t = s["Marginal_Channel_AE"], s["Proposed_Topological_Sentinel"]
        md.append(
            f"| `{sys_name}` | `{m['f1']:.4f}` (`{m['auroc']:.4f}`) | `{s['wasserstein_betti1_distance']:.4f}` | "
            f"**`{t['f1']:.4f}` (`{t['auroc']:.4f}`)** | **`{t['fpr95_pct']:.2f}%`** |"
        )
    md.extend([
        "",
        f"* **Wilcoxon Signed-Rank Significance (`Topological-Sentinel` vs. 1D Marginal Autoencoder):** $p = {w_test['p_value']:.3e}$"
    ])
    (results_dir / "prop19_results_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"  [OK] LaTeX Table : {results_dir / 'prop19_tda_table.tex'}")
    print(f"  [OK] TikZ Figure : {results_dir / 'prop19_tikz_figure.tex'}")
    print(f"  [OK] MD Report   : {results_dir / 'prop19_results_report.md'}")


if __name__ == "__main__":
    compile_prop19_latex(Path(__file__).resolve().parent)