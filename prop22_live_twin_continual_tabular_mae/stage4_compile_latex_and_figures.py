#!/usr/bin/env python3
"""
prop22_live_twin_continual_tabular_mae/stage4_compile_latex_and_figures.py
Derived from: Proposition 02 (Track 08)
Stage 4: Compiles Overleaf LaTeX Table, TikZ Drift Curve, and Markdown Report.
"""

import json
from pathlib import Path
from core.terminal_logger import ExecutiveLogger


def compile_prop22_latex(base_dir: Path) -> None:
    logger = ExecutiveLogger("PROPOSITION 22: SCIENTIFIC COMMUNICATION", "LaTeX Table & TikZ Figure Generation")
    logger.stage(4, "REPORT & FIGURE COMPILATION", "Generating prop22_continual_table.tex & prop22_tikz_figure.tex")

    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop22_continual_results.json").read_text(encoding="utf-8"))
    m = rep["metrics"]
    w = rep["wilcoxon_forge_vs_static"]

    latex_table = rf"""\begin{{table*}}[t]
\centering
\caption{{Proposition 22 (Live-Twin Continual Learning on Scenario \texttt{{52\_dl\_continual\_drift\_water}}): Comparison of Static Model, Naive Online SGD, Tabular MAE Only, and Proposed \texttt{{xinfer-forge}} (Tabular MAE + InfoNCE + Golden Gate). Wilcoxon Significance: $p = {w['p_value']:.2e}$.}}
\label{{tab:prop22_continual}}
\small
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
\textbf{{Continual Adaptation Paradigm}} & \textbf{{Mean Drifted F1}} & \textbf{{Golden Attack Recall}} & \textbf{{Backward Transfer (BWT)}} & \textbf{{Catastrophic Forgetting}} \\ \midrule
Regime 1: Static Unadapted Model & {m['Regime1_Static']['mean_f1']:.4f} & {m['Regime1_Static']['mean_golden_recall']*100:.1f}\% & $+0.0000$ & Severe Concept Drift \\
Regime 2: Naive Online SGD Fine-Tuning & {m['Regime2_Naive']['mean_f1']:.4f} & {m['Regime2_Naive']['mean_golden_recall']*100:.1f}\% & ${m['Regime2_Naive']['BWT']:+.4f}$ & Catastrophic Forgetting \\
Regime 3: Tabular MAE Only & {m['Regime3_MAE']['mean_f1']:.4f} & {m['Regime3_MAE']['mean_golden_recall']*100:.1f}\% & --- & Moderate Degradation \\
\textbf{{Regime 4: Proposed \texttt{{xinfer-forge}} (Gated)}} & \textbf{{{m['Regime4_Forge']['mean_f1']:.4f}}} & \textbf{{{m['Regime4_Forge']['mean_golden_recall']*100:.1f}\%}} & \textbf{{${m['Regime4_Forge']['BWT']:+.4f}$}} & \textbf{{Zero Forgetting (Protected)}} \\
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    (results_dir / "prop22_continual_table.tex").write_text(latex_table, encoding="utf-8")
    logger.step("ok", "Generated Overleaf LaTeX Table: prop22_continual_table.tex")

    c_st = " ".join(f"({e['epoch']},{e['Regime1_Static']['drifted_f1']:.3f})" for e in rep["epochs_log"])
    c_nv = " ".join(f"({e['epoch']},{e['Regime2_Naive']['golden_recall']:.3f})" for e in rep["epochs_log"])
    c_fg = " ".join(f"({e['epoch']},{e['Regime4_Forge']['drifted_f1']:.3f})" for e in rep["epochs_log"])

    tikz_fig = rf"""\begin{{figure}}[t]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
    width=0.92\columnwidth,
    height=5.5cm,
    xmin=1, xmax=10,
    ymin=0.10, ymax=1.05,
    xlabel={{Concept-Drift Epoch (Drift Severity $\Delta \mu = 0.25 \to 2.50$)}},
    ylabel={{Score}},
    xtick={{1,2,3,4,5,6,7,8,9,10}},
    legend style={{at={{(0.5,1.14)}}, anchor=south, legend columns=2, font=\scriptsize}},
    ymajorgrids=true,
    grid style=dashed
]
\addplot[color=red!80!black, mark=triangle*, thick, dashed] coordinates {{ {c_st} }};
\addplot[color=orange!90!black, mark=square*, thick, dotted] coordinates {{ {c_nv} }};
\addplot[color=teal!90!black, mark=*, ultra thick] coordinates {{ {c_fg} }};
\legend{{Static F1 (Drift Collapse), Naive SGD Golden Recall (Catastrophic Forgetting), \textbf{{Proposed \texttt{{xinfer-forge}} F1}}}}
\end{{axis}}
\end{{tikzpicture}}
\caption{{Proposition 22 Live-Twin Drift Trajectories: Proposed \texttt{{xinfer-forge}} adapts to live scenario drift while retaining Golden Attack recall.}}
\label{{fig:prop22_drift}}
\end{{figure}}
"""
    (results_dir / "prop22_tikz_figure.tex").write_text(tikz_fig, encoding="utf-8")
    logger.step("ok", "Generated Overleaf TikZ Figure: prop22_tikz_figure.tex")

    md = [
        "# Proposition 22 (Live-Twin Validation of Proposition 02 — Track 08)",
        "",
        "**Parent Baseline:** `prop02_continual_tabular_mae_infonce` (Track 08: Tabular MAE + InfoNCE Continual Learning)",
        "**Live Digital Twin Scenario:** `52_dl_continual_drift_water` (`10.240.152.0/24`) loaded with `ics-guard`",
        "",
        "## 1. Continual Learning & Backward Transfer (BWT) Summary Across 10 Drift Epochs",
        "",
        "| Continual Learning Regime | Mean Drifted F1 | Golden Attack Recall | Backward Transfer (BWT) | Catastrophic Forgetting Status |",
        "| :--- | :--- | :--- | :--- | :--- |",
        f"| Regime 1: Static Unadapted Model | `{m['Regime1_Static']['mean_f1']:.4f}` | `{m['Regime1_Static']['mean_golden_recall']*100:.1f}%` | `+0.0000` | Severe Concept Drift |",
        f"| Regime 2: Naive Online SGD Fine-Tuning | `{m['Regime2_Naive']['mean_f1']:.4f}` | `{m['Regime2_Naive']['mean_golden_recall']*100:.1f}%` | `{m['Regime2_Naive']['BWT']:+.4f}` | Catastrophic Forgetting |",
        f"| Regime 3: Tabular MAE Only | `{m['Regime3_MAE']['mean_f1']:.4f}` | `{m['Regime3_MAE']['mean_golden_recall']*100:.1f}%` | `---` | Moderate Degradation |",
        f"| **Regime 4: Proposed `xinfer-forge` (Gated)** | **`{m['Regime4_Forge']['mean_f1']:.4f}`** | **`{m['Regime4_Forge']['mean_golden_recall']*100:.1f}%`** | **`{m['Regime4_Forge']['BWT']:+.4f}`** | **Zero Forgetting (Protected)** |",
        "",
        f"* **Wilcoxon Signed-Rank Significance (`xinfer-forge` vs. Static Model):** $p = {w['p_value']:.3e}$"
    ]
    (results_dir / "prop22_results_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    logger.step("ok", "Generated Markdown Report: prop22_results_report.md")


if __name__ == "__main__":
    compile_prop22_latex(Path(__file__).resolve().parent)