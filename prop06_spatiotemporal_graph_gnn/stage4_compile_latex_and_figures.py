#!/usr/bin/env python3
"""
prop06_spatiotemporal_graph_gnn/stage4_compile_latex_and_figures.py
Stage 4: Compiles Overleaf LaTeX Graph Ablation Table, TikZ Chart, and Markdown Report.
"""

import json
from pathlib import Path

from prop06_spatiotemporal_graph_gnn.stage1_generate_multinode_graph_topologies import SCENARIOS


def compile_prop06_latex(base_dir: Path) -> None:
    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop06_gnn_results.json").read_text(encoding="utf-8"))
    w_mlp = rep["wilcoxon_stg_vs_mlp"]

    print("=" * 80)
    print(" PROP 06 STAGE 4: COMPILING OVERLEAF LATEX TABLE, TIKZ CHART & MD REPORT")
    print("=" * 80)

    rows = []
    for scen_name, _ in SCENARIOS:
        s = rep["scenarios"][scen_name]
        s_clean = scen_name.replace("_", r"\_")
        m1, m2, m3 = s["Node_Only_MLP"], s["Spatial_GCN"], s["Proposed_ST_Graph_Sentinel"]
        rows.append(
            f"\\texttt{{{s_clean}}} & {m1['f1']:.4f} ({m1['auroc']:.3f}) & "
            f"{m2['f1']:.4f} ({m2['auroc']:.3f}) & "
            f"\\textbf{{{m3['f1']:.4f}}} (\\textbf{{{m3['auroc']:.4f}}}) & "
            f"\\textbf{{{m3['fpr95_pct']:.2f}\\%}} \\\\"
        )

    latex_table = rf"""\begin{{table*}}[t]
\centering
\caption{{Proposition 06 (9-Node Digital Twin Spatio-Temporal Graph Deep Learning Ablation): Detection of Coordinated Low-Amplitude Lateral Movement and Multi-Node FDIA Across Four Cyber-Physical Twins. Wilcoxon Signed-Rank Significance vs.\ Isolated Node-MLP: $p = {w_mlp['p_value']:.2e}$.}}
\label{{tab:prop06_gnn}}
\small
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
\textbf{{9-Container Digital Twin Scenario}} & \textbf{{Node-Only MLP F1 (AUROC)}} & \textbf{{Spatial-GCN F1 (AUROC)}} & \textbf{{Proposed ST-Graph-Sentinel F1 (AUROC)}} & \textbf{{Proposed FPR95}} \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{{table*}}
"""
    (results_dir / "prop06_gnn_table.tex").write_text(latex_table, encoding="utf-8")

    agg = rep["aggregate"]
    tikz_template = r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[
    ybar,
    bar width=16pt,
    width=0.88\columnwidth,
    height=5.5cm,
    ymin=0.3, ymax=1.08,
    ylabel={Score},
    symbolic x coords={NodeMLP, SpatialGCN, STGraphSentinel},
    xtick=data,
    xticklabels={Isolated Node-MLP, Spatial-GCN, \textbf{Proposed ST-Graph-Sentinel}},
    legend style={at={(0.5,1.14)}, anchor=south, legend columns=2, font=\footnotesize},
    nodes near coords,
    every node near coord/.append style={font=\scriptsize},
    ymajorgrids=true,
    grid style=dashed
]
\addplot[fill=cyan!60] coordinates { __F1_COORDS__ };
\addplot[fill=teal!85!black] coordinates { __AUROC_COORDS__ };
\legend{Coordinated Attack F1-Score, Graph-Level AUROC}
\end{axis}
\end{tikzpicture}
\caption{Proposition 06 Multi-Node Graph Correlation: ST-Graph-Sentinel detects coordinated low-amplitude FDIA attacks that bypass isolated single-node autoencoders.}
\label{fig:prop06_gnn_bars}
\end{figure}
"""
    f1_c = f"(NodeMLP,{agg['Node_Only_MLP']['mean_f1']:.3f}) (SpatialGCN,{agg['Spatial_GCN']['mean_f1']:.3f}) (STGraphSentinel,{agg['Proposed_ST_Graph_Sentinel']['mean_f1']:.3f})"
    au_c = f"(NodeMLP,{agg['Node_Only_MLP']['mean_auroc']:.3f}) (SpatialGCN,{agg['Spatial_GCN']['mean_auroc']:.3f}) (STGraphSentinel,{agg['Proposed_ST_Graph_Sentinel']['mean_auroc']:.3f})"
    (results_dir / "prop06_tikz_figure.tex").write_text(
        tikz_template.replace("__F1_COORDS__", f1_c).replace("__AUROC_COORDS__", au_c),
        encoding="utf-8"
    )

    md = [
        "# Proposition 06 (Track 13): Spatio-Temporal Graph Deep Learning (`Graph-Sentinel`) — Experimental Results",
        "",
        "## 1. Per-Scenario 9-Node Graph Ablation Table",
        "",
        "| 9-Node Digital Twin Scenario | Isolated Node-Only MLP F1 | Spatial-GCN F1 | **Proposed ST-Graph-Sentinel F1** | **Proposed Graph AUROC** | **Proposed FPR95** |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |"
    ]
    for scen_name, _ in SCENARIOS:
        s = rep["scenarios"][scen_name]
        m1, m2, m3 = s["Node_Only_MLP"], s["Spatial_GCN"], s["Proposed_ST_Graph_Sentinel"]
        md.append(
            f"| `{scen_name}` | `{m1['f1']:.4f}` | `{m2['f1']:.4f}` | "
            f"**`{m3['f1']:.4f}`** | **`{m3['auroc']:.4f}`** | **`{m3['fpr95_pct']:.2f}%`** |"
        )
    md.extend([
        "",
        f"* **Wilcoxon Signed-Rank Statistical Significance (ST-Graph-Sentinel vs. Isolated Node-MLP):** $p = {w_mlp['p_value']:.3e}$"
    ])
    (results_dir / "prop06_results_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"  [OK] LaTeX Table : {results_dir / 'prop06_gnn_table.tex'}")
    print(f"  [OK] TikZ Figure : {results_dir / 'prop06_tikz_figure.tex'}")
    print(f"  [OK] MD Report   : {results_dir / 'prop06_results_report.md'}")


if __name__ == "__main__":
    compile_prop06_latex(Path(__file__).resolve().parent)