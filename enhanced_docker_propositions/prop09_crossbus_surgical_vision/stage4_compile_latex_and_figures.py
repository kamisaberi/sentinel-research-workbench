#!/usr/bin/env python3
"""
enhanced_docker_propositions/prop09_crossbus_surgical_vision/stage4_compile_latex_and_figures.py
Derived from: Proposition 09 (Track 71)
Stage 4: Compiles Overleaf LaTeX Table, TikZ Figure, and Markdown Report for Scenario 55.
"""

import json
from pathlib import Path
from core.terminal_logger import ExecutiveLogger


def compile_prop09_live_latex(base_dir: Path) -> None:
    logger = ExecutiveLogger("PROPOSITION 09 (ENHANCED): SCIENTIFIC COMMUNICATION", "LaTeX Table & TikZ Figure Generation")
    logger.stage(4, "REPORT COMPILATION", "Generating prop09_live_infonce_table.tex & prop09_live_infonce_tikz.tex")

    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop09_live_infonce_results.json").read_text(encoding="utf-8"))
    m = rep["metrics"]
    cs = rep["cosine_similarity"]
    c_ns = rep["cartridges"]
    w = rep["wilcoxon_infonce_vs_unimodal"]

    u = m["Unimodal Bus-A IDS"]
    c = m["Early-Concat 16D AE"]
    n = m["Proposed 4-Bus InfoNCE"]

    latex_table = rf"""\begin{{table*}}[t]
\centering
\caption{{Proposition 09 Enhanced (Live-Twin 4-Bus Contrastive InfoNCE on Scenario \texttt{{55\_dl\_crossbus\_surgical\_vision}} Loaded via \texttt{{motion-guard}} [${c_ns['motion_ns']:.2f}\,$ns] \& \texttt{{vision-guard}} [${c_ns['vision_ns']:.2f}\,$ns]): Detection of Single-Bus MitM Deception. Wilcoxon Significance vs.\ Unimodal Bus-A IDS: $p = {w['p_value']:.2e}$.}}
\label{{tab:prop09_live_infonce}}
\small
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
\textbf{{Multimodal Architecture}} & \textbf{{Precision}} & \textbf{{Recall}} & \textbf{{F1-Score}} & \textbf{{AUROC}} & \textbf{{FPR95 ($\downarrow$)}} \\ \midrule
Unimodal Bus-A IDS (TSN Ethernet) & {u['precision']:.4f} & {u['recall']:.4f} & {u['f1']:.4f} & {u['auroc']:.4f} & {u['fpr95_pct']:.2f}\% \\
Early-Concatenation 16D AE & {c['precision']:.4f} & {c['recall']:.4f} & {c['f1']:.4f} & {c['auroc']:.4f} & {c['fpr95_pct']:.2f}\% \\
\textbf{{Proposed 4-Bus InfoNCE Hypersphere}} & \textbf{{{n['precision']:.4f}}} & \textbf{{{n['recall']:.4f}}} & \textbf{{{n['f1']:.4f}}} & \textbf{{{n['auroc']:.4f}}} & \textbf{{{n['fpr95_pct']:.2f}\%}} \\
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    (results_dir / "prop09_live_infonce_table.tex").write_text(latex_table, encoding="utf-8")
    logger.step("ok", "Generated Overleaf LaTeX Table: prop09_live_infonce_table.tex")

    tikz_fig = rf"""\begin{{figure}}[t]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
    ybar,
    bar width=16pt,
    width=0.88\columnwidth,
    height=5.4cm,
    ymin=0.3, ymax=1.08,
    ylabel={{Score}},
    symbolic x coords={{UnimodalBusA, ConcatAE, CrossBusInfoNCE}},
    xtick=data,
    xticklabels={{Unimodal Bus-A IDS, Early-Concat AE, \textbf{{4-Bus InfoNCE}}}},
    legend style={{at={{(0.5,1.14)}}, anchor=south, legend columns=2, font=\footnotesize}},
    nodes near coords,
    every node near coord/.append style={{font=\scriptsize}},
    ymajorgrids=true,
    grid style=dashed
]
\addplot[fill=cyan!60] coordinates {{ (UnimodalBusA,{u['f1']:.4f}) (ConcatAE,{c['f1']:.4f}) (CrossBusInfoNCE,{n['f1']:.4f}) }};
\addplot[fill=teal!85!black] coordinates {{ (UnimodalBusA,{u['auroc']:.4f}) (ConcatAE,{c['auroc']:.4f}) (CrossBusInfoNCE,{n['auroc']:.4f}) }};
\legend{{MitM Detection F1-Score, Cross-Modal AUROC}}
\end{{axis}}
\end{{tikzpicture}}
\caption{{Proposition 09 Live-Twin 4-Bus Validation on Scenario 55: Hyperspherical alignment shifts from $+{cs['honest']:.3f}$ (honest) to $+{cs['spoofed']:.3f}$ (spoofed, $\Delta={cs['delta']:.3f}$).}}
\label{{fig:prop09_live_bars}}
\end{{figure}}
"""
    (results_dir / "prop09_live_infonce_tikz.tex").write_text(tikz_fig, encoding="utf-8")
    logger.step("ok", "Generated Overleaf TikZ Figure: prop09_live_infonce_tikz.tex")

    md = [
        "# Proposition 09 Enhanced (Live Scenario 55 Validation — Track 71)",
        "",
        "**Parent Baseline:** `prop09_crossbus_multimodal_infonce` (Track 71: 4-Bus Cross-Modal InfoNCE)",
        f"**Live Digital Twin Scenario:** `55_dl_crossbus_surgical_vision` (`10.240.155.0/24`) loaded with `motion-guard` (`{c_ns['motion_ns']:.2f} ns`) & `vision-guard` (`{c_ns['vision_ns']:.2f} ns`)",
        "",
        "## 1. 4-Bus Surgical & Endoscopic MitM Deception Ablation Table",
        "",
        "| Multimodal Architecture | Precision | Recall | **F1-Score** | **AUROC** | **FPR95** |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
        f"| Unimodal Bus-A IDS (TSN Ethernet) | `{u['precision']:.4f}` | `{u['recall']:.4f}` | `{u['f1']:.4f}` | `{u['auroc']:.4f}` | `{u['fpr95_pct']:.2f}%` |",
        f"| Early-Concatenation 16D AE | `{c['precision']:.4f}` | `{c['recall']:.4f}` | `{c['f1']:.4f}` | `{c['auroc']:.4f}` | `{c['fpr95_pct']:.2f}%` |",
        f"| **Proposed 4-Bus InfoNCE Hypersphere** | **`{n['precision']:.4f}`** | **`{n['recall']:.4f}`** | **`{n['f1']:.4f}`** | **`{n['auroc']:.4f}`** | **`{n['fpr95_pct']:.2f}%`** |",
        "",
        f"* **Cross-Bus Cosine Similarity Shift:** Honest `{cs['honest']:+.3f}` $\\to$ MitM-Spoofed `{cs['spoofed']:+.3f}` (`Delta = {cs['delta']:.3f}`)",
        f"* **Wilcoxon Signed-Rank Significance (4-Bus InfoNCE vs. Unimodal Bus-A):** $p = {w['p_value']:.3e}$"
    ]
    (results_dir / "prop09_live_results_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    logger.step("ok", "Generated Markdown Report: prop09_live_results_report.md")


if __name__ == "__main__":
    compile_prop09_live_latex(Path(__file__).resolve().parent)