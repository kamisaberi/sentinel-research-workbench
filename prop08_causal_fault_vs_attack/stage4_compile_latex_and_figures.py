#!/usr/bin/env python3
"""
prop08_causal_fault_vs_attack/stage4_compile_latex_and_figures.py
Stage 4: Compiles Overleaf LaTeX Causal Disentanglement Table, TikZ Chart, and Markdown Report.
"""

import json
from pathlib import Path


DOMAINS = ["ics", "aerospace", "net", "motion", "vision"]


def compile_prop08_latex(base_dir: Path) -> None:
    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop08_causal_results.json").read_text(encoding="utf-8"))
    agg = rep["aggregate"]
    w_test = agg["wilcoxon_causal_vs_corr"]

    print("=" * 80)
    print(" PROP 08 STAGE 4: COMPILING OVERLEAF LATEX TABLE, TIKZ CHART & MD REPORT")
    print("=" * 80)

    rows = []
    for dom in DOMAINS:
        d = rep["domains"][dom]
        c_ae = d["Correlation_AE"]
        p_dag = d["Proposed_Causal_DAG"]
        rows.append(
            f"\\texttt{{{dom}-guard}} & {c_ae['cyber_f1']:.4f} & {c_ae['false_quarantine_on_mech_fault_pct']:.1f}\\% & "
            f"\\textbf{{{p_dag['cyber_f1']:.4f}}} & \\textbf{{{p_dag['false_quarantine_on_mech_fault_pct']:.2f}\\%}} & "
            f"\\textbf{{{p_dag['three_way_diagnostic_acc_pct']:.2f}\\%}} \\\\"
        )

    latex_table = rf"""\begin{{table*}}[t]
\centering
\caption{{Proposition 08 (Causal Deep Learning for Fault-vs-Attack Disentanglement Across 5 Domains / 3,000 Mechanical Faults \& 3,000 Cyber FDIA Events): Comparison of Standard Correlation Autoencoders vs.\ the Proposed Physics-DAG Structural Causal Model (SCM). Wilcoxon Signed-Rank Significance: $p = {w_test['p_value']:.2e}$.}}
\label{{tab:prop08_causal}}
\small
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
\textbf{{Domain Cartridge}} & \textbf{{Correlation-AE F1}} & \textbf{{Corr-AE False Quarantine}} & \textbf{{Proposed Causal-DAG F1}} & \textbf{{Causal False Quarantine}} & \textbf{{3-Way Diagnostic Acc.}} \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{{table*}}
"""
    (results_dir / "prop08_causal_table.tex").write_text(latex_table, encoding="utf-8")

    tikz_template = r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[
    ybar,
    bar width=12pt,
    width=0.92\columnwidth,
    height=5.5cm,
    ymin=0, ymax=108,
    ylabel={Rate / Accuracy (\%)},
    symbolic x coords={ics, aerospace, net, motion, vision},
    xtick=data,
    xticklabels={\texttt{ics}, \texttt{aerospace}, \texttt{net}, \texttt{motion}, \texttt{vision}},
    legend style={at={(0.5,1.14)}, anchor=south, legend columns=2, font=\scriptsize},
    nodes near coords,
    every node near coord/.append style={font=\tiny},
    ymajorgrids=true,
    grid style=dashed
]
\addplot[fill=red!75!black] coordinates { __FQ_CORR__ };
\addplot[fill=teal!85!black] coordinates { __ACC_CAUS__ };
\legend{Correlation-AE False Quarantine on Benign Wear ($\downarrow$), Proposed Causal-DAG 3-Way Diagnostic Accuracy ($\uparrow$)}
\end{axis}
\end{tikzpicture}
\caption{Proposition 08 Fault-vs-Attack Disentanglement: Correlation Autoencoders mistakenly quarantine benign mechanical wear, whereas the Physics-DAG Causal Network achieves near-zero false quarantines.}
\label{fig:prop08_causal_bars}
\end{figure}
"""
    fq_c = " ".join(f"({d},{rep['domains'][d]['Correlation_AE']['false_quarantine_on_mech_fault_pct']:.1f})" for d in DOMAINS)
    ac_c = " ".join(f"({d},{rep['domains'][d]['Proposed_Causal_DAG']['three_way_diagnostic_acc_pct']:.1f})" for d in DOMAINS)
    (results_dir / "prop08_tikz_figure.tex").write_text(
        tikz_template.replace("__FQ_CORR__", fq_c).replace("__ACC_CAUS__", ac_c),
        encoding="utf-8"
    )

    md = [
        "# Proposition 08 (Track 36): Causal Deep Learning for Fault-vs-Attack Disentanglement — Results",
        "",
        "## 1. Per-Domain Fault-vs-Attack Disentanglement Table (600 Mechanical Faults vs. 600 Cyber Attacks per Domain)",
        "",
        "| Domain Cartridge | Correlation-AE Cyber F1 | Correlation-AE False Quarantine on Mechanical Wear | **Proposed Causal-DAG Cyber F1** | **Proposed False Quarantine on Wear** | **3-Way Diagnostic Accuracy** |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |"
    ]
    for dom in DOMAINS:
        d = rep["domains"][dom]
        c_ae, p_dag = d["Correlation_AE"], d["Proposed_Causal_DAG"]
        md.append(
            f"| `{dom}-guard` | `{c_ae['cyber_f1']:.4f}` | `{c_ae['false_quarantine_on_mech_fault_pct']:.1f}%` | "
            f"**`{p_dag['cyber_f1']:.4f}`** | **`{p_dag['false_quarantine_on_mech_fault_pct']:.2f}%`** | "
            f"**`{p_dag['three_way_diagnostic_acc_pct']:.2f}%`** |"
        )
    md.extend([
        "",
        f"* **Aggregate Causal-DAG Cyber F1:** **`{agg['Proposed_Causal_DAG']['mean_cyber_f1']:.4f}`** vs. Correlation-AE `{agg['Correlation_AE']['mean_cyber_f1']:.4f}` (Wilcoxon $p = {w_test['p_value']:.3e}$)",
        f"* **Aggregate False eBPF Quarantine on Benign Wear:** Reduced from `{agg['Correlation_AE']['mean_false_quarantine_pct']:.2f}%` to **`{agg['Proposed_Causal_DAG']['mean_false_quarantine_pct']:.2f}%`**"
    ])
    (results_dir / "prop08_results_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"  [OK] LaTeX Table : {results_dir / 'prop08_causal_table.tex'}")
    print(f"  [OK] TikZ Figure : {results_dir / 'prop08_tikz_figure.tex'}")
    print(f"  [OK] MD Report   : {results_dir / 'prop08_results_report.md'}")


if __name__ == "__main__":
    compile_prop08_latex(Path(__file__).resolve().parent)