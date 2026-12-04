#!/usr/bin/env python3
"""
prop04_xai_570_sensor_water/stage4_compile_latex_and_figures.py
Derived from: Proposition 04 (Track 17: Sub-80 ns Isometric Residual XAI)
Stage 4: Compiles Overleaf LaTeX table, TikZ localization figure, and Markdown report.
"""

import json
import time
from pathlib import Path

from core.terminal_logger import ExecutiveLogger


def compile_prop04_live_artifacts(base_dir: Path) -> None:
    logger = ExecutiveLogger(
        "CANDIDATE E (PROP 04 LIVE TWIN): PUBLICATION ARTIFACT COMPILER",
        "Overleaf LaTeX Table + TikZ Figure + Executive Markdown Report"
    )
    logger.stage(4, "LATEX & REPORT COMPILATION", "Generating publication-grade deliverables")
    t0 = time.perf_counter()

    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop04_live_xai_results.json").read_text(encoding="utf-8"))
    agg = rep["aggregate"]
    strata = rep["by_stratum"]
    wilc = rep["wilcoxon_latency_vs_shap"]

    p = agg["Proposed_Residual_XAI"]
    ig = agg["Integrated_Gradients"]
    lm = agg["LIME_200"]
    sh = agg["KernelSHAP_320"]

    latex_table = rf"""\begin{{table*}}[t]
\centering
\caption{{Candidate E / Live Digital Twin Proposition 04 (Scenario \texttt{{57\_dl\_xai\_water\_dosing}}, \texttt{{ics-guard}}, 300 Live-Anchored Multi-Sensor Faults across $k \in \{{1,2,3\}}$): Root-Cause Sensor Localization Accuracy and Attribution Latency.}}
\label{{tab:prop04_live_xai}}
\small
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
\textbf{{XAI Attribution Method}} & \textbf{{Top-1 Acc.}} & \textbf{{Top-3 Acc.}} & \textbf{{MRR}} & \textbf{{Attribution Latency}} & \textbf{{Speedup vs. SHAP}} \\ \midrule
KernelSHAP (320 Coalitions) & {sh['top1_acc_pct']:.2f}\% & {sh['top3_acc_pct']:.2f}\% & {sh['mrr']:.4f} & ${sh['mean_latency_ns']/1e6:.2f}\,\text{{ms}}$ & $1.0\times$ \\
LIME (200 Local Perturbations) & {lm['top1_acc_pct']:.2f}\% & {lm['top3_acc_pct']:.2f}\% & {lm['mrr']:.4f} & ${lm['mean_latency_ns']/1e6:.2f}\,\text{{ms}}$ & ${lm['speedup_vs_shap']:,.1f}\times$ \\
Integrated Gradients (40 Steps) & {ig['top1_acc_pct']:.2f}\% & {ig['top3_acc_pct']:.2f}\% & {ig['mrr']:.4f} & ${ig['mean_latency_ns']/1e3:.1f}\,\mu\text{{s}}$ & ${ig['speedup_vs_shap']:,.1f}\times$ \\
\textbf{{Proposed Isometric Residual XAI}} & \textbf{{{p['top1_acc_pct']:.2f}\%}} & \textbf{{{p['top3_acc_pct']:.2f}\%}} & \textbf{{{p['mrr']:.4f}}} & \textbf{{${p['mean_latency_ns']:.1f}\,\text{{ns}}$}} & \textbf{{${p['speedup_vs_shap']:,.0f}\times$}} \\
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    tex_table_path = results_dir / "prop04_live_xai_table.tex"
    tex_table_path.write_text(latex_table, encoding="utf-8")

    tikz_fig = rf"""\begin{{figure}}[t]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
    ybar,
    bar width=14pt,
    width=0.92\columnwidth,
    height=5.6cm,
    ymin=0, ymax=110,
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
\caption{{Candidate E (Scenario 57 Live Digital Twin) Root-Cause Sensor Localization Accuracy across 300 localized water-dosing faults.}}
\label{{fig:prop04_live_xai_bars}}
\end{{figure}}
"""
    tex_fig_path = results_dir / "prop04_live_xai_tikz.tex"
    tex_fig_path.write_text(tikz_fig, encoding="utf-8")

    p_val = wilc.get("wilcoxon_p_value", wilc.get("p_value", 0.0))
    md_lines = [
        "# Candidate E (`prop04_xai_570_sensor_water`): Live Digital Twin Sub-80 ns Isometric Residual XAI",
        "",
        "- **Parent Baseline:** Proposition 04 (Track 17 — Sub-80 ns Isometric Residual XAI)",
        "- **Live Docker Scenario:** `57_dl_xai_water_dosing` (`10.240.157.0/24`, `ics-guard`)",
        f"- **Evaluated Localized Events:** `{rep['events_evaluated']}` (`100` each for `k=1`, `k=2`, `k=3` simultaneously tampered channels)",
        f"- **Wilcoxon Latency Significance (Proposed vs. KernelSHAP):** `p = {p_val:.3e}`",
        "",
        "## 1. Aggregate XAI Localization & Latency Comparison",
        "",
        "| XAI Attribution Method | Top-1 Accuracy | Top-3 Accuracy | MRR | Mean Latency | Speedup vs. KernelSHAP |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| **Proposed Isometric Residual XAI** | **`{p['top1_acc_pct']:.2f}%`** | **`{p['top3_acc_pct']:.2f}%`** | **`{p['mrr']:.4f}`** | **`{p['mean_latency_ns']:.1f} ns`** | **`{p['speedup_vs_shap']:,.0f}x`** |",
        f"| Integrated Gradients (40 Steps) | `{ig['top1_acc_pct']:.2f}%` | `{ig['top3_acc_pct']:.2f}%` | `{ig['mrr']:.4f}` | `{ig['mean_latency_ns']/1e3:.1f} us` | `{ig['speedup_vs_shap']:,.1f}x` |",
        f"| LIME (200 Local Perturbations) | `{lm['top1_acc_pct']:.2f}%` | `{lm['top3_acc_pct']:.2f}%` | `{lm['mrr']:.4f}` | `{lm['mean_latency_ns']/1e6:.2f} ms` | `{lm['speedup_vs_shap']:,.1f}x` |",
        f"| KernelSHAP (320 Coalitions) | `{sh['top1_acc_pct']:.2f}%` | `{sh['top3_acc_pct']:.2f}%` | `{sh['mrr']:.4f}` | `{sh['mean_latency_ns']/1e6:.2f} ms` | `1.0x` |",
        "",
        "## 2. Stratified Localization Accuracy (Proposed Residual XAI by Tampered Sensor Count)",
        "",
        "| Fault Stratum | Top-1 Accuracy | Top-3 Accuracy | MRR |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for k_key in ("k=1", "k=2", "k=3"):
        s = strata[k_key]["Proposed_Residual_XAI"]
        md_lines.append(f"| `{k_key}` Tampered Sensor(s) | `{s['top1_acc_pct']:.2f}%` | `{s['top3_acc_pct']:.2f}%` | `{s['mrr']:.4f}` |")

    md_path = results_dir / "prop04_live_results_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", f"Compiled {tex_table_path.name}, {tex_fig_path.name}, and {md_path.name}", elapsed_ms=elapsed)


if __name__ == "__main__":
    compile_prop04_live_artifacts(Path(__file__).resolve().parent)