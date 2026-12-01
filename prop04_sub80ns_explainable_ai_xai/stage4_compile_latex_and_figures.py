#!/usr/bin/env python3
"""
prop04_sub80ns_explainable_ai_xai/stage4_compile_latex_and_figures.py
Stage 4: Generates Overleaf LaTeX Table, TikZ Speedup-Accuracy Chart, and Markdown Report for Prop 04.
"""

import json
from pathlib import Path


def compile_prop04_latex(base_dir: Path) -> None:
    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop04_xai_results.json").read_text(encoding="utf-8"))
    agg = rep["aggregate"]

    print("=" * 80)
    print(" PROP 04 STAGE 4: COMPILING OVERLEAF LATEX TABLE, TIKZ CHART & MD REPORT")
    print("=" * 80)

    p = agg["Proposed_Residual_XAI"]
    ig = agg["Integrated_Gradients"]
    lm = agg["LIME_200"]
    sh = agg["KernelSHAP_320"]

    latex_table = rf"""\begin{{table*}}[t]
\centering
\caption{{Proposition 04 (Explainable Deep Learning Root-Cause Localization Across 80 Cataloged Sensor Channels / 600 Tampering Events): Comparison of Post-Hoc KernelSHAP, LIME, Integrated Gradients, and Proposed Sub-80 ns Isometric Residual Attribution.}}
\label{{tab:prop04_xai}}
\small
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
\textbf{{XAI Attribution Method}} & \textbf{{Top-1 Accuracy}} & \textbf{{Top-3 Accuracy}} & \textbf{{Mean Reciprocal Rank (MRR)}} & \textbf{{Attribution Latency}} & \textbf{{Relative Speedup}} \\ \midrule
KernelSHAP (320 Coalitions) & {sh['top1_acc_pct']:.1f}\% & {sh['top3_acc_pct']:.1f}\% & {sh['mrr']:.4f} & ${sh['mean_latency_ns']/1e6:.2f}\,\text{{ms}}$ & $1.0\times$ (Baseline) \\
LIME (200 Local Perturbations) & {lm['top1_acc_pct']:.1f}\% & {lm['top3_acc_pct']:.1f}\% & {lm['mrr']:.4f} & ${lm['mean_latency_ns']/1e6:.2f}\,\text{{ms}}$ & ${sh['mean_latency_ns']/max(1.0,lm['mean_latency_ns']):.1f}\times$ \\
Integrated Gradients (40 Steps) & {ig['top1_acc_pct']:.1f}\% & {ig['top3_acc_pct']:.1f}\% & {ig['mrr']:.4f} & ${ig['mean_latency_ns']/1e3:.1f}\,\mu\text{{s}}$ & ${sh['mean_latency_ns']/max(1.0,ig['mean_latency_ns']):.1f}\times$ \\
\textbf{{Proposed Isometric Residual XAI}} & \textbf{{{p['top1_acc_pct']:.1f}\%}} & \textbf{{{p['top3_acc_pct']:.1f}\%}} & \textbf{{{p['mrr']:.4f}}} & \textbf{{${p['mean_latency_ns']:.1f}\,\text{{ns}}$}} & \textbf{{${sh['speedup_vs_proposed']:,.0f}\times$ Faster}} \\
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    (results_dir / "prop04_xai_table.tex").write_text(latex_table, encoding="utf-8")

    tikz_fig = rf"""\begin{{figure}}[t]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
    ybar,
    bar width=14pt,
    width=0.92\columnwidth,
    height=5.6cm,
    ymin=0, ymax=108,
    ylabel={{Localization Accuracy (\%)}},
    symbolic x coords={{KernelSHAP, LIME, IntGrad, ProposedXAI}},
    xtick=data,
    xticklabels={{KernelSHAP, LIME-200, Integrated Grad., \textbf{{Proposed (<80ns)}}}},
    legend style={{at={{(0.5,1.14)}}, anchor=south, legend columns=2, font=\footnotesize}},
    nodes near coords,
    every node near coord/.append style={{font=\scriptsize}},
    ymajorgrids=true,
    grid style=dashed
]
\addplot[fill=cyan!60] coordinates {{ (KernelSHAP,{sh['top1_acc_pct']:.1f}) (LIME,{lm['top1_acc_pct']:.1f}) (IntGrad,{ig['top1_acc_pct']:.1f}) (ProposedXAI,{p['top1_acc_pct']:.1f}) }};
\addplot[fill=teal!85!black] coordinates {{ (KernelSHAP,{sh['top3_acc_pct']:.1f}) (LIME,{lm['top3_acc_pct']:.1f}) (IntGrad,{ig['top3_acc_pct']:.1f}) (ProposedXAI,{p['top3_acc_pct']:.1f}) }};
\legend{{Top-1 Sensor Attribution Accuracy, Top-3 Sensor Attribution Accuracy}}
\end{{axis}}
\end{{tikzpicture}}
\caption{{Proposition 04 Root-Cause Sensor Localization Accuracy across 600 multi-sensor tampering events.}}
\label{{fig:prop04_xai_bars}}
\end{{figure}}
"""
    (results_dir / "prop04_tikz_figure.tex").write_text(tikz_fig, encoding="utf-8")

    md = [
        "# Proposition 04 (Track 17): Sub-80 Nanosecond Explainable Deep Learning (XAI) — Experimental Results",
        "",
        "## 1. Aggregate XAI Root-Cause Localization & Latency Comparison (600 Localized Attacks)",
        "",
        "| XAI Attribution Method | Top-1 Sensor Accuracy | Top-3 Sensor Accuracy | Mean Reciprocal Rank (MRR) | Attribution Latency | Speedup vs. KernelSHAP |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
        f"| **Proposed Isometric Residual XAI** | **`{p['top1_acc_pct']:.2f}%`** | **`{p['top3_acc_pct']:.2f}%`** | **`{p['mrr']:.4f}`** | **`{p['mean_latency_ns']:.1f} ns`** | **`{sh['speedup_vs_proposed']:,.0f}x Faster`** |",
        f"| Integrated Gradients (40 Steps) | `{ig['top1_acc_pct']:.2f}%` | `{ig['top3_acc_pct']:.2f}%` | `{ig['mrr']:.4f}` | `{ig['mean_latency_ns']/1e3:.1f} us` | `{sh['mean_latency_ns']/max(1.0,ig['mean_latency_ns']):,.1f}x` |",
        f"| LIME (200 Local Perturbations) | `{lm['top1_acc_pct']:.2f}%` | `{lm['top3_acc_pct']:.2f}%` | `{lm['mrr']:.4f}` | `{lm['mean_latency_ns']/1e6:.2f} ms` | `{sh['mean_latency_ns']/max(1.0,lm['mean_latency_ns']):,.1f}x` |",
        f"| KernelSHAP (320 Coalitions) | `{sh['top1_acc_pct']:.2f}%` | `{sh['top3_acc_pct']:.2f}%` | `{sh['mrr']:.4f}` | `{sh['mean_latency_ns']/1e6:.2f} ms` | `1.0x (Baseline)` |"
    ]
    (results_dir / "prop04_results_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"  [OK] LaTeX Table : {results_dir / 'prop04_xai_table.tex'}")
    print(f"  [OK] TikZ Figure : {results_dir / 'prop04_tikz_figure.tex'}")
    print(f"  [OK] MD Report   : {results_dir / 'prop04_results_report.md'}")


if __name__ == "__main__":
    compile_prop04_latex(Path(__file__).resolve().parent)