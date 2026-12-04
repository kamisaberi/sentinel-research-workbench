#!/usr/bin/env python3
"""
prop17_survival_tbreach_bess/stage4_compile_latex_and_figures.py
Derived from: Proposition 17 (Track 54: Deep Survival Analysis & TTB Hazard Forecasting)
Stage 4: Compiles Overleaf LaTeX table, TikZ figure, and Markdown report.
"""

import json
import time
from pathlib import Path

from core.terminal_logger import ExecutiveLogger


def compile_prop17_live_artifacts(base_dir: Path) -> None:
    logger = ExecutiveLogger(
        "PROPOSITION 17 (LIVE TWIN): PUBLICATION ARTIFACT COMPILER",
        "Overleaf LaTeX Table + TikZ Figure + Executive Markdown Report"
    )
    logger.stage(4, "LATEX & REPORT COMPILATION", "Generating publication-grade deliverables")
    t0 = time.perf_counter()

    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop17_live_ttb_results.json").read_text(encoding="utf-8"))
    agg = rep["aggregate"]
    by_reg = rep["by_regime"]
    w_lin = rep["wilcoxon_mae_tcn_vs_linear"]
    w_cox = rep["wilcoxon_cindex_tcn_vs_coxph"]

    ln = agg["Naive_Linear_Extrapolation"]
    cx = agg["CoxPH_Linear_Survival"]
    gr = agg["Causal_GRU_Survival"]
    pr = agg["Proposed_PhysicsGuided_TCN"]

    latex_table = rf"""\begin{{table*}}[t]
\centering
\caption{{Live Digital Twin Proposition 17 (Scenario \texttt{{59\_dl\_survival\_ttb\_bess}}, \texttt{{ics-guard}}, 100 Coupled Electro-Thermal Li-Ion BESS Episodes across 4 Regimes Including Right-Censored Recoveries): Time-to-Barrier-Breach ($T_{{\text{{breach}}}}$) Forecasting, Concordance, Calibration, and 3-Stage Jerk Reduction.}}
\label{{tab:prop17_live_ttb}}
\small
\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\toprule
\textbf{{Survival Model}} & \textbf{{TTB MAE ($\downarrow$)}} & \textbf{{C-Index ($\uparrow$)}} & \textbf{{Brier@150ms ($\downarrow$)}} & \textbf{{Early Intercept}} & \textbf{{Jerk Red.}} & \textbf{{ORT Latency}} \\ \midrule
Naive Linear Extrapolation & ${ln['uncensored_mae_ms']:.2f}\,\text{{ms}}$ & {ln['c_index']:.4f} & {ln['brier_score_150ms']:.4f} & {ln['early_intercept_pct']:.1f}\% & $-{ln['jerk_reduction_pct']:.1f}\%$ & ${ln['ort_latency_us']:.2f}\,\mu\text{{s}}$ \\
CoxPH Linear Survival & ${cx['uncensored_mae_ms']:.2f}\,\text{{ms}}$ & {cx['c_index']:.4f} & {cx['brier_score_150ms']:.4f} & {cx['early_intercept_pct']:.1f}\% & $-{cx['jerk_reduction_pct']:.1f}\%$ & ${cx['ort_latency_us']:.2f}\,\mu\text{{s}}$ \\
Causal GRU Survival ($W=8$) & ${gr['uncensored_mae_ms']:.2f}\,\text{{ms}}$ & {gr['c_index']:.4f} & {gr['brier_score_150ms']:.4f} & {gr['early_intercept_pct']:.1f}\% & $-{gr['jerk_reduction_pct']:.1f}\%$ & ${gr['ort_latency_us']:.2f}\,\mu\text{{s}}$ \\
\textbf{{Proposed Physics-Guided TCN}} & \textbf{{${pr['uncensored_mae_ms']:.2f}\,\text{{ms}}$}} & \textbf{{{pr['c_index']:.4f}}} & \textbf{{{pr['brier_score_150ms']:.4f}}} & \textbf{{{pr['early_intercept_pct']:.1f}\%}} & \textbf{{$-{pr['jerk_reduction_pct']:.1f}\%$}} & \textbf{{${pr['ort_latency_us']:.2f}\,\mu\text{{s}}$}} \\
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    tex_table_path = results_dir / "prop17_live_ttb_table.tex"
    tex_table_path.write_text(latex_table, encoding="utf-8")

    tikz_template = r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[
    ybar,
    bar width=14pt,
    width=0.92\columnwidth,
    height=5.6cm,
    ymin=0, ymax=110,
    ylabel={Time-to-Breach MAE (ms $\downarrow$)},
    symbolic x coords={Linear, CoxPH, CausalGRU, PhysicsTCN},
    xtick=data,
    xticklabels={Linear Extrap., CoxPH-Linear, Causal GRU, \textbf{Proposed Physics-TCN}},
    nodes near coords,
    every node near coord/.append style={font=\scriptsize},
    ymajorgrids=true,
    grid style=dashed
]
\addplot[fill=teal!85!black] coordinates { __MAE_COORDS__ };
\end{axis}
\end{tikzpicture}
\caption{Live Digital Twin Proposition 17 (Scenario 59 BESS Thermal Runaway): Uncensored $T_{\text{breach}}$ Forecasting Error across 100 Electro-Thermal Episodes.}
\label{fig:prop17_live_ttb_bars}
\end{figure}
"""
    mae_c = (
        f"(Linear,{ln['uncensored_mae_ms']:.1f}) "
        f"(CoxPH,{cx['uncensored_mae_ms']:.1f}) "
        f"(CausalGRU,{gr['uncensored_mae_ms']:.1f}) "
        f"(PhysicsTCN,{pr['uncensored_mae_ms']:.1f})"
    )
    tex_fig_path = results_dir / "prop17_live_ttb_tikz.tex"
    tex_fig_path.write_text(tikz_template.replace("__MAE_COORDS__", mae_c), encoding="utf-8")

    p_lin = w_lin.get("wilcoxon_p_value", w_lin.get("p_value", 0.0))
    p_cox = w_cox.get("wilcoxon_p_value", w_cox.get("p_value", 0.0))

    md_lines = [
        "# Live Digital Twin Proposition 17 (`prop17_survival_tbreach_bess`): Deep Survival & $T_{\\text{breach}}$ Hazard Forecasting",
        "",
        "- **Parent Baseline:** Proposition 17 (Track 54 — Deep Survival Analysis & Time-to-Barrier-Breach $T_{\\text{breach}}$)",
        "- **Live Docker Scenario:** `59_dl_survival_ttb_bess` (`10.240.159.0/24`, `ics-guard`, `03_bess_thermal_runaway`)",
        f"- **Wilcoxon MAE Significance (vs. Linear Extrapolation, 10 Folds):** `p = {p_lin:.3e}`",
        f"- **Wilcoxon C-Index Significance (vs. CoxPH-Linear, 10 Folds):** `p = {p_cox:.3e}`",
        "",
        "## 1. Aggregate Survival, Concordance, Calibration & Jerk Reduction Benchmark",
        "",
        "| Survival Model | TTB MAE ($\\downarrow$) | Harrell's C-Index ($\\uparrow$) | Brier@150ms ($\\downarrow$) | Early Intercept | Jerk Reduction | ORT Latency |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Proposed Physics-Guided TCN** | **`{pr['uncensored_mae_ms']:.2f} ms`** | **`{pr['c_index']:.4f}`** | **`{pr['brier_score_150ms']:.4f}`** | **`{pr['early_intercept_pct']:.1f}%`** | **`-{pr['jerk_reduction_pct']:.1f}%`** | **`{pr['ort_latency_us']:.2f} us`** |",
        f"| Causal GRU Survival ($W=8$) | `{gr['uncensored_mae_ms']:.2f} ms` | `{gr['c_index']:.4f}` | `{gr['brier_score_150ms']:.4f}` | `{gr['early_intercept_pct']:.1f}%` | `-{gr['jerk_reduction_pct']:.1f}%` | `{gr['ort_latency_us']:.2f} us` |",
        f"| CoxPH Linear Survival | `{cx['uncensored_mae_ms']:.2f} ms` | `{cx['c_index']:.4f}` | `{cx['brier_score_150ms']:.4f}` | `{cx['early_intercept_pct']:.1f}%` | `-{cx['jerk_reduction_pct']:.1f}%` | `{cx['ort_latency_us']:.2f} us` |",
        f"| Naive Linear Extrapolation | `{ln['uncensored_mae_ms']:.2f} ms` | `{ln['c_index']:.4f}` | `{ln['brier_score_150ms']:.4f}` | `{ln['early_intercept_pct']:.1f}%` | `-{ln['jerk_reduction_pct']:.1f}%` | `{ln['ort_latency_us']:.2f} us` |",
        "",
        "## 2. Per-Regime $T_{\\text{breach}}$ MAE Breakdown (ms)",
        "",
        "| Physical Fault Regime | Naive Linear | CoxPH-Linear | Causal GRU | **Proposed Physics-TCN** |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for r_name, r_dict in by_reg.items():
        md_lines.append(
            f"| `{r_name}` | `{r_dict['Naive_Linear_Extrapolation']['mae_ms']:.2f} ms` | "
            f"`{r_dict['CoxPH_Linear_Survival']['mae_ms']:.2f} ms` | "
            f"`{r_dict['Causal_GRU_Survival']['mae_ms']:.2f} ms` | "
            f"**`{r_dict['Proposed_PhysicsGuided_TCN']['mae_ms']:.2f} ms`** |"
        )

    md_path = results_dir / "prop17_live_results_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", f"Compiled {tex_table_path.name}, {tex_fig_path.name}, and {md_path.name}", elapsed_ms=elapsed)


if __name__ == "__main__":
    compile_prop17_live_artifacts(Path(__file__).resolve().parent)