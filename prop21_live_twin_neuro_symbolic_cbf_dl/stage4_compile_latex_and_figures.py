#!/usr/bin/env python3
"""
prop21_live_twin_neuro_symbolic_cbf_dl/stage4_compile_latex_and_figures.py
Derived from: Proposition 01 (Track 07)
Stage 4: Compiles Overleaf LaTeX Table, TikZ Figure, and Markdown Report for Live Scenario 51.
"""

import json
from pathlib import Path


def compile_prop21_latex(base_dir: Path) -> None:
    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop21_live_ablation_results.json").read_text(encoding="utf-8"))
    t1_ns = rep["cpp_tier1_bench"]["mean_ns"]
    m8 = rep["modes"]["int8"]
    w_cbf = rep["wilcoxon_hyb_vs_cbf"]

    cbf = m8["ModeA_CBF_Only"]
    dnn = m8["ModeB_DNN_Only"]
    hyb = m8["ModeC_NeuroSymbolic_Hybrid"]

    latex_table = rf"""\begin{{table*}}[t]
\centering
\caption{{Proposition 21 (Live-Twin Validation of Proposition 01 on Multi-Container Scenario \texttt{{51\_dl\_neuro\_symbolic\_substation}} Loaded via \texttt{{ics-guard}}): Empirical Comparison of Tier-1 CBF Only, Tier-2 INT8 Autoencoder Only, and Proposed 2-Tier Neuro-Symbolic Hybrid. Wilcoxon vs.\ CBF-Only: $p = {w_cbf['p_value']:.2e}$.}}
\label{{tab:prop21_live_twin}}
\small
\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\toprule
\textbf{{Defense Mode (Scenario 51 Live Twin)}} & \textbf{{Latency}} & \textbf{{Precision}} & \textbf{{Recall}} & \textbf{{F1-Score}} & \textbf{{AUROC}} & \textbf{{Safety Breaches}} \\ \midrule
Mode A: Tier-1 \texttt{{ics-guard}} CBF Only & ${t1_ns:.2f}\,\text{{ns}}$ & {cbf['precision']:.4f} & {cbf['recall']:.4f} & {cbf['f1']:.4f} & {cbf['auroc']:.4f} & {cbf['missed_stealth_attacks']} (Stealth) \\
Mode B: Tier-2 INT8 Autoencoder Only & ${m8['tier2_p50_us']:.1f}\,\mu\text{{s}}$ & {dnn['precision']:.4f} & {dnn['recall']:.4f} & {dnn['f1']:.4f} & {dnn['auroc']:.4f} & {dnn['unmitigated_physical_breaches']} \\
\textbf{{Mode C: Proposed Neuro-Symbolic Hybrid}} & ${t1_ns:.2f}\,\text{{ns}} / {m8['tier2_p50_us']:.1f}\,\mu\text{{s}}$ & \textbf{{{hyb['precision']:.4f}}} & \textbf{{{hyb['recall']:.4f}}} & \textbf{{{hyb['f1']:.4f}}} & \textbf{{{hyb['auroc']:.4f}}} & \textbf{{{hyb['unmitigated_physical_breaches']}}} \\
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    (results_dir / "prop21_ablation_table.tex").write_text(latex_table, encoding="utf-8")

    md = [
        "# Proposition 21 (Live-Twin Validation of Proposition 01 — Track 07)",
        "",
        "**Parent Baseline:** `prop01_neuro_symbolic_cbf_dl` (Track 07: Neuro-Symbolic Deep Autoencoders & Nanosecond CBFs)",
        "**Live Multi-Container Digital Twin:** `51_dl_neuro_symbolic_substation` (`10.240.151.0/24`) loaded with `ics-guard`",
        "",
        "## 1. Live Digital Twin 3-Mode Factorial Ablation Table (INT8)",
        "",
        "| Defense Architecture Mode | Gate Latency | Precision | Recall | **F1-Score** | **AUROC** | **Unmitigated Breaches** |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        f"| Mode A: Tier-1 `ics-guard` CBF Only | `{t1_ns:.2f} ns` | `{cbf['precision']:.4f}` | `{cbf['recall']:.4f}` | `{cbf['f1']:.4f}` | `{cbf['auroc']:.4f}` | `{cbf['missed_stealth_attacks']}` (Stealth Missed) |",
        f"| Mode B: Tier-2 INT8 Autoencoder Only | `{m8['tier2_p50_us']:.1f} us` | `{dnn['precision']:.4f}` | `{dnn['recall']:.4f}` | `{dnn['f1']:.4f}` | `{dnn['auroc']:.4f}` | `{dnn['unmitigated_physical_breaches']}` |",
        f"| **Mode C: Proposed Neuro-Symbolic Hybrid** | `{t1_ns:.2f} ns / {m8['tier2_p50_us']:.1f} us` | **`{hyb['precision']:.4f}`** | **`{hyb['recall']:.4f}`** | **`{hyb['f1']:.4f}`** | **`{hyb['auroc']:.4f}`** | **`{hyb['unmitigated_physical_breaches']}`** |",
        "",
        f"* **Wilcoxon Signed-Rank Significance (Hybrid vs. CBF-Only):** $p = {w_cbf['p_value']:.3e}$"
    ]
    (results_dir / "prop21_results_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"  [OK] LaTeX Table : {results_dir / 'prop21_ablation_table.tex'}")
    print(f"  [OK] MD Report   : {results_dir / 'prop21_results_report.md'}")


if __name__ == "__main__":
    compile_prop21_latex(Path(__file__).resolve().parent)