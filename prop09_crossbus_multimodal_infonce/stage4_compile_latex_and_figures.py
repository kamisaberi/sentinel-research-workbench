#!/usr/bin/env python3
"""
prop09_crossbus_multimodal_infonce/stage4_compile_latex_and_figures.py
Stage 4: Compiles Overleaf LaTeX Table, TikZ Cosine Similarity & F1 Chart, and Markdown Report.
"""

import json
from pathlib import Path

from prop09_crossbus_multimodal_infonce.stage1_generate_4bus_synchronized_corpora import SCENARIOS_4BUS


def compile_prop09_latex(base_dir: Path) -> None:
    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop09_infonce_results.json").read_text(encoding="utf-8"))
    w_test = rep["wilcoxon_infonce_vs_unimodal"]

    print("=" * 80)
    print(" PROP 09 STAGE 4: COMPILING OVERLEAF LATEX TABLE, TIKZ CHART & MD REPORT")
    print("=" * 80)

    rows = []
    for scen_name, _ in SCENARIOS_4BUS:
        s = rep["scenarios"][scen_name]
        s_clean = scen_name.replace("_", r"\_")
        u, c, n = s["Unimodal_BusA_Only"], s["Early_Concat_AE"], s["Proposed_CrossBus_InfoNCE"]
        cs = s["cosine_similarity"]
        rows.append(
            f"\\texttt{{{s_clean}}} & {u['f1']:.4f} & {c['f1']:.4f} & "
            f"\\textbf{{{n['f1']:.4f}}} (\\textbf{{{n['auroc']:.4f}}}) & "
            f"${cs['honest_cos_sim']:+.3f} \\to {cs['spoofed_cos_sim']:+.3f}$ ($\\Delta={cs['separation_margin_delta']:.3f}$) \\\\"
        )

    latex_table = rf"""\begin{{table*}}[t]
\centering
\caption{{Proposition 09 (Cross-Modal Contrastive Deep Learning Across 4 Physical Buses): Detection of Single-Bus Man-in-the-Middle Deception Where Bus A Reports Valid On-Manifold Network States While Physical Buses B/C/D Reflect Machinery Runaway. Wilcoxon Significance vs.\ Unimodal Bus-A IDS: $p = {w_test['p_value']:.2e}$.}}
\label{{tab:prop09_infonce}}
\small
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
\textbf{{4-Bus Cyber-Physical Scenario}} & \textbf{{Unimodal Bus-A F1}} & \textbf{{Concat-AE F1}} & \textbf{{Proposed 4-Bus InfoNCE F1 (AUROC)}} & \textbf{{Hypersphere $\text{{sim}}(\mathbf{{z}}_A, \mathbf{{z}}_{{B,C,D}})$ Shift}} \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{{table*}}
"""
    (results_dir / "prop09_infonce_table.tex").write_text(latex_table, encoding="utf-8")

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
    symbolic x coords={UnimodalBusA, ConcatAE, CrossBusInfoNCE},
    xtick=data,
    xticklabels={Unimodal Bus-A IDS, Early-Concat AE, \textbf{Proposed 4-Bus InfoNCE}},
    legend style={at={(0.5,1.14)}, anchor=south, legend columns=2, font=\footnotesize},
    nodes near coords,
    every node near coord/.append style={font=\scriptsize},
    ymajorgrids=true,
    grid style=dashed
]
\addplot[fill=cyan!60] coordinates { __F1_C__ };
\addplot[fill=teal!85!black] coordinates { __AU_C__ };
\legend{Single-Bus MitM Detection F1, Cross-Modal AUROC}
\end{axis}
\end{tikzpicture}
\caption{Proposition 09 Cross-Bus Contrastive Verification: Unimodal network IDS is blinded when Bus A replays valid states, whereas 4-Bus InfoNCE detects the cross-bus physical divergence.}
\label{fig:prop09_bars}
\end{figure}
"""
    f1_c = f"(UnimodalBusA,{agg['Unimodal_BusA_Only']['mean_f1']:.3f}) (ConcatAE,{agg['Early_Concat_AE']['mean_f1']:.3f}) (CrossBusInfoNCE,{agg['Proposed_CrossBus_InfoNCE']['mean_f1']:.3f})"
    au_c = f"(UnimodalBusA,{agg['Unimodal_BusA_Only']['mean_auroc']:.3f}) (ConcatAE,{agg['Early_Concat_AE']['mean_auroc']:.3f}) (CrossBusInfoNCE,{agg['Proposed_CrossBus_InfoNCE']['mean_auroc']:.3f})"
    (results_dir / "prop09_tikz_figure.tex").write_text(
        tikz_template.replace("__F1_C__", f1_c).replace("__AU_C__", au_c),
        encoding="utf-8"
    )

    md = [
        "# Proposition 09 (Track 71): Cross-Modal Contrastive InfoNCE Across 4 Physical Buses — Results",
        "",
        "## 1. Per-Scenario 4-Bus Multimodal Alignment & MitM Detection Table",
        "",
        "| 4-Bus Cyber-Physical Scenario | Unimodal Bus-A Network F1 | Early-Concat AE F1 | **Proposed 4-Bus InfoNCE F1** | **Proposed AUROC** | **Cosine Similarity (Honest $\\to$ Spoofed)** |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |"
    ]
    for scen_name, _ in SCENARIOS_4BUS:
        s = rep["scenarios"][scen_name]
        u, c, n = s["Unimodal_BusA_Only"], s["Early_Concat_AE"], s["Proposed_CrossBus_InfoNCE"]
        cs = s["cosine_similarity"]
        md.append(
            f"| `{scen_name}` | `{u['f1']:.4f}` | `{c['f1']:.4f}` | "
            f"**`{n['f1']:.4f}`** | **`{n['auroc']:.4f}`** | "
            f"`{cs['honest_cos_sim']:+.3f} -> {cs['spoofed_cos_sim']:+.3f}` (`Delta = {cs['separation_margin_delta']:.3f}`) |"
        )
    md.extend([
        "",
        f"* **Wilcoxon Signed-Rank Significance (4-Bus InfoNCE vs. Unimodal Bus-A IDS):** $p = {w_test['p_value']:.3e}$"
    ])
    (results_dir / "prop09_results_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"  [OK] LaTeX Table : {results_dir / 'prop09_infonce_table.tex'}")
    print(f"  [OK] TikZ Figure : {results_dir / 'prop09_tikz_figure.tex'}")
    print(f"  [OK] MD Report   : {results_dir / 'prop09_results_report.md'}")


if __name__ == "__main__":
    compile_prop09_latex(Path(__file__).resolve().parent)