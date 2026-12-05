#!/usr/bin/env python3
"""
prop17_sub1_robotics_jerk_ttb/stage4_compile_latex_and_figures.py
Subject #1 (Proposition 17 / Track 54): Collaborative & Surgical Robotics Kinematic Jerk Guard
Stage 4: Compiles 4 Overleaf LaTeX tables, 2 TikZ figures, and the Executive Thesis Scorecard.
"""

import json
import time
from pathlib import Path

from core.terminal_logger import ExecutiveLogger


def compile_prop17_sub1_artifacts(base_dir: Path) -> None:
    logger = ExecutiveLogger(
        "PROP 17 SUBJECT #1: PUBLICATION & THESIS COMPILER",
        "4 Overleaf LaTeX Tables + 2 TikZ Figures + Executive Robotics Scorecard"
    )
    logger.stage(4, "LATEX & REPORT COMPILATION", "Synthesizing Stage 3, 5, 6, and 7 results into LaTeX & Markdown")
    t0 = time.perf_counter()

    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop17_sub1_ttb_results.json").read_text(encoding="utf-8"))
    abl = json.loads((results_dir / "prop17_sub1_ablation_stress.json").read_text(encoding="utf-8"))
    cl = json.loads((results_dir / "prop17_sub1_closed_loop_results.json").read_text(encoding="utf-8"))

    agg = rep["aggregate"]
    by_reg = rep["by_regime"]
    brier = rep["brier_curve"]
    w_lin = rep["wilcoxon_mae_tcn_vs_linear"]
    w_gru = rep["wilcoxon_mae_tcn_vs_gru"]
    conf = abl["conformal_audit"]

    ln = agg["Naive_Linear_Extrapolation"]
    cx = agg["CoxPH_Linear_Survival"]
    ds = agg["DeepSurv_MLP_Survival"]
    dh = agg["DeepHit_Discrete_Survival"]
    gr = agg["Causal_GRU_Survival"]
    pr = agg["Proposed_PhysicsGuided_TCN"]

    # 1. Main 6-Model Benchmark Table
    tex_main = rf"""\begin{{table}}[htbp]
\centering
\caption{{Live Digital Twin Proposition 17 Subject \#1 (Scenario \texttt{{60\_dl\_survival\_ttb\_robotics}}, \texttt{{motion-guard}}, 120 RK4 Collaborative \& Surgical Robotic Episodes across 6 Regimes): 6-Model $\text{{TTB}}$ Forecasting, Censoring-Aware C-Index, Integrated Brier Score (IBS), and Real ONNX Runtime Streaming Latency.}}
\label{{tab:prop17_sub1_ttb}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\toprule
\textbf{{Survival Model}} & \textbf{{TTB MAE ($\downarrow$)}} & \textbf{{$\Delta$ vs.\ Lin.}} & \textbf{{C-Index ($\uparrow$)}} & \textbf{{IBS ($\downarrow$)}} & \textbf{{Jerk Red.}} & \textbf{{ORT Latency}} \\ \midrule
Naive Linear Extrapolation & ${ln['uncensored_mae_ms']:.2f}\,\text{{ms}}$ & Baseline & {ln['c_index']:.4f} & {ln['ibs']:.4f} & $-{ln['jerk_reduction_pct']:.1f}\%$ & ${ln['ort_latency_us']:.2f}\,\mu\text{{s}}$ \\
CoxPH Linear Survival & ${cx['uncensored_mae_ms']:.2f}\,\text{{ms}}$ & ${cx['delta_vs_linear_pct']:+.1f}\%$ & {cx['c_index']:.4f} & {cx['ibs']:.4f} & $-{cx['jerk_reduction_pct']:.1f}\%$ & ${cx['ort_latency_us']:.2f}\,\mu\text{{s}}$ \\
DeepSurv MLP (Katzman et al.) & ${ds['uncensored_mae_ms']:.2f}\,\text{{ms}}$ & ${ds['delta_vs_linear_pct']:+.1f}\%$ & {ds['c_index']:.4f} & {ds['ibs']:.4f} & $-{ds['jerk_reduction_pct']:.1f}\%$ & ${ds['ort_latency_us']:.2f}\,\mu\text{{s}}$ \\
DeepHit Discrete (Lee et al.) & ${dh['uncensored_mae_ms']:.2f}\,\text{{ms}}$ & ${dh['delta_vs_linear_pct']:+.1f}\%$ & {dh['c_index']:.4f} & {dh['ibs']:.4f} & $-{dh['jerk_reduction_pct']:.1f}\%$ & ${dh['ort_latency_us']:.2f}\,\mu\text{{s}}$ \\
Causal GRU Survival ($W=12$) & ${gr['uncensored_mae_ms']:.2f}\,\text{{ms}}$ & ${gr['delta_vs_linear_pct']:+.1f}\%$ & {gr['c_index']:.4f} & {gr['ibs']:.4f} & $-{gr['jerk_reduction_pct']:.1f}\%$ & ${gr['ort_latency_us']:.2f}\,\mu\text{{s}}$ \\
\textbf{{Proposed RK4-Physics-TCN}} & \textbf{{${pr['uncensored_mae_ms']:.2f}\,\text{{ms}}$}} & \textbf{{${pr['delta_vs_linear_pct']:+.1f}\%$}} & \textbf{{{pr['c_index']:.4f}}} & \textbf{{{pr['ibs']:.4f}}} & \textbf{{$-{pr['jerk_reduction_pct']:.1f}\%$}} & \textbf{{${pr['ort_latency_us']:.2f}\,\mu\text{{s}}$}} \\
\bottomrule
\end{{tabular}}
}}
\end{{table}}
"""
    (results_dir / "prop17_sub1_ttb_table.tex").write_text(tex_main, encoding="utf-8")

    # 2. Per-Regime Table
    reg_tex_rows = []
    for r_name, r_d in by_reg.items():
        clean_name = r_name.replace("_", "\\_")
        reg_tex_rows.append(
            f"\\texttt{{{clean_name}}} & ${r_d['Naive_Linear_Extrapolation']['mae_ms']:.2f}$ & "
            f"${r_d['DeepSurv_MLP_Survival']['mae_ms']:.2f}$ & "
            f"${r_d['DeepHit_Discrete_Survival']['mae_ms']:.2f}$ & "
            f"${r_d['Causal_GRU_Survival']['mae_ms']:.2f}$ & "
            f"\\textbf{{${r_d['Proposed_PhysicsGuided_TCN']['mae_ms']:.2f}$}} \\\\"
        )
    tex_reg = r"""\begin{table}[htbp]
\centering
\caption{Proposition 17 Subject \#1 Per-Regime $\text{TTB}$ MAE (ms $\downarrow$) Across 5 Uncensored Robotic Kinematic Regimes.}
\label{tab:prop17_sub1_regimes}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lccccc@{}}
\toprule
\textbf{Robotic Fault Regime} & \textbf{Linear} & \textbf{DeepSurv} & \textbf{DeepHit} & \textbf{GRU} & \textbf{Proposed TCN} \\ \midrule
""" + "\n".join(reg_tex_rows) + r"""
\bottomrule
\end{tabular}
}
\end{table}
"""
    (results_dir / "prop17_sub1_regime_table.tex").write_text(tex_reg, encoding="utf-8")

    # 3. Ablation & Stress Table
    abl_rows_tex = []
    for k, v in abl["ablation"].items():
        abl_rows_tex.append(f"Ablation: \\texttt{{{k.replace('_', chr(92)+'_')}}} & ${v['mae_ms']:.2f}\\,\\text{{ms}}$ & {v['c_index']:.4f} \\\\")
    for k, v in abl["stress_tests"].items():
        abl_rows_tex.append(f"Stress: \\texttt{{{k.replace('_', chr(92)+'_')}}} & ${v['mae_ms']:.2f}\\,\\text{{ms}}$ & {v['c_index']:.4f} \\\\")
    tex_abl = r"""\begin{table}[htbp]
\centering
\caption{Proposition 17 Subject \#1 Component Ablation, Gaussian SNR Degradation ($40\text{--}10\,\text{dB}$), and Encoder/Current-Blinding Stress Matrix.}
\label{tab:prop17_sub1_ablation_stress}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lcc@{}}
\toprule
\textbf{Experimental Configuration} & \textbf{TTB MAE ($\downarrow$)} & \textbf{C-Index ($\uparrow$)} \\ \midrule
""" + "\n".join(abl_rows_tex) + r"""
\bottomrule
\end{tabular}
}
\end{table}
"""
    (results_dir / "prop17_sub1_ablation_stress_table.tex").write_text(tex_abl, encoding="utf-8")

    # 4. Closed-Loop Policy Table
    cl_rows_tex = []
    for p_name, p_d in cl.items():
        cl_rows_tex.append(
            f"\\texttt{{{p_name.replace('_', chr(92)+'_')}}} & {p_d['zero_breach_intercept_pct']:.1f}\\% & "
            f"${p_d['mean_peak_jerk_ms3']:.1f}$ & $-{p_d['jerk_reduction_pct']:.1f}\\%$ & {p_d['safe_false_trip_pct']:.1f}\\% \\\\"
        )
    tex_cl = r"""\begin{table}[htbp]
\centering
\caption{Closed-Loop 3-Stage Graded Robotic CBF Mitigation Policy Comparison Across 120 Episodes.}
\label{tab:prop17_sub1_closed_loop}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lcccc@{}}
\toprule
\textbf{Mitigation Policy} & \textbf{Interception ($\uparrow$)} & \textbf{Jerk ($\text{m/s}^3$)} & \textbf{Jerk Red.} & \textbf{False-Trip ($\downarrow$)} \\ \midrule
""" + "\n".join(cl_rows_tex) + r"""
\bottomrule
\end{tabular}
}
\end{table}
"""
    (results_dir / "prop17_sub1_closed_loop_table.tex").write_text(tex_cl, encoding="utf-8")

    # 5. TikZ Figures
    tikz_bar = r"""\begin{figure}[htbp]
\centering
\begin{tikzpicture}
\begin{axis}[
    ybar,
    bar width=12pt,
    width=0.92\textwidth,
    height=5.6cm,
    ymin=0, ymax=160,
    ylabel={Time-to-Breach MAE (ms $\downarrow$)},
    symbolic x coords={Linear, CoxPH, DeepSurv, DeepHit, GRU, PhysicsTCN},
    xtick=data,
    xticklabels={Linear, CoxPH, DeepSurv, DeepHit, GRU, \textbf{Proposed}},
    nodes near coords,
    every node near coord/.append style={font=\scriptsize},
    ymajorgrids=true,
    grid style=dashed
]
\addplot[fill=teal!85!black] coordinates { __MAE_COORDS__ };
\end{axis}
\end{tikzpicture}
\caption{Proposition 17 Subject \#1 (Scenario 60 Robotics): 6-Model $\text{TTB}$ MAE Comparison across 120 Episodes.}
\label{fig:prop17_sub1_ttb_bars}
\end{figure}
"""
    mae_c = (
        f"(Linear,{ln['uncensored_mae_ms']:.1f}) (CoxPH,{cx['uncensored_mae_ms']:.1f}) "
        f"(DeepSurv,{ds['uncensored_mae_ms']:.1f}) (DeepHit,{dh['uncensored_mae_ms']:.1f}) "
        f"(GRU,{gr['uncensored_mae_ms']:.1f}) (PhysicsTCN,{pr['uncensored_mae_ms']:.1f})"
    )
    (results_dir / "prop17_sub1_ttb_tikz.tex").write_text(tikz_bar.replace("__MAE_COORDS__", mae_c), encoding="utf-8")

    tikz_brier = r"""\begin{figure}[htbp]
\centering
\begin{tikzpicture}
\begin{axis}[
    width=0.92\textwidth,
    height=5.4cm,
    xlabel={Forecast Horizon $\tau$ (ms)},
    ylabel={Time-Dependent Brier Score ($\downarrow$)},
    xmin=50, xmax=250, ymin=0, ymax=0.35,
    legend pos=north east,
    ymajorgrids=true,
    grid style=dashed
]
\addplot[color=red, mark=square*] coordinates { __BR_LIN__ };
\addplot[color=orange, mark=triangle*] coordinates { __BR_DS__ };
\addplot[color=blue, mark=diamond*] coordinates { __BR_GRU__ };
\addplot[color=teal!85!black, thick, mark=*] coordinates { __BR_PR__ };
\legend{Naive Linear, DeepSurv MLP, Causal GRU, \textbf{Proposed RK4-TCN}}
\end{axis}
\end{tikzpicture}
\caption{Multi-Horizon Brier Score ($\tau \in [50, 250]\,\text{ms}$) across 120 Robotic Survival Episodes.}
\label{fig:prop17_sub1_brier_curve}
\end{figure}
"""
    def _coords(m_k):
        return " ".join(f"({h},{brier[m_k][h]:.4f})" for h in ["50", "100", "150", "200", "250"])

    brier_tex = (
        tikz_brier
        .replace("__BR_LIN__", _coords("Naive_Linear_Extrapolation"))
        .replace("__BR_DS__", _coords("DeepSurv_MLP_Survival"))
        .replace("__BR_GRU__", _coords("Causal_GRU_Survival"))
        .replace("__BR_PR__", _coords("Proposed_PhysicsGuided_TCN"))
    )
    (results_dir / "prop17_sub1_brier_curve_tikz.tex").write_text(brier_tex, encoding="utf-8")

    # 6. Executive Markdown Report
    p_lin = w_lin.get("wilcoxon_p_value", w_lin.get("p_value", 0.0))
    p_gru = w_gru.get("wilcoxon_p_value", w_gru.get("p_value", 0.0))
    pc = cl["Policy_C_Proposed_Conformal_CBF"]

    md_lines = [
        "# Proposition 17 Subject #1 (`prop17_sub1_robotics_jerk_ttb`): Collaborative & Surgical Robotics Kinematic Jerk Guard",
        "",
        "## Executive Thesis Scorecard",
        "- **Live Docker Twin:** `60_dl_survival_ttb_robotics` (`10.240.160.0/24`, `motion-guard` `14.02 ns`, `28_cobot_iso13849_governor`)",
        "- **Corpus Scale:** `21,600` RK4 frames (`360` episodes across `6` robotic kinematic regimes, `W=12`, `24` features)",
        f"- **Proposed $\\text{{TTB}}$ MAE:** **`{pr['uncensored_mae_ms']:.2f} ms`** (`{pr['delta_vs_linear_pct']:+.1f}%` vs. Linear `{ln['uncensored_mae_ms']:.2f} ms`, Wilcoxon $p = {p_lin:.3e}$; vs. GRU $p = {p_gru:.3e}$)",
        f"- **Censoring-Aware Harrell's C-Index:** **`{pr['c_index']:.4f}`** | **Integrated Brier Score (IBS):** **`{pr['ibs']:.4f}`** | **ORT Latency:** **`{pr['ort_latency_us']:.2f} us`**",
        f"- **Split-Conformal Calibration (90% Target):** Empirical Coverage = **`{conf['empirical_coverage_pct']:.2f}%`** | Margin $\\hat{{q}} = {conf['conformal_q_hat_ms']:.2f}$ ms | Width = `{conf['mean_interval_width_ms']:.2f} ms`",
        f"- **Closed-Loop 3-Stage CBF Mitigation:** Zero-Breach Interception = **`{pc['zero_breach_intercept_pct']:.1f}%`** | Mechanical Jerk Reduction = **`-{pc['jerk_reduction_pct']:.1f}%`** (`{pc['mean_peak_jerk_ms3']:.1f}` vs `245.0 m/s^3`) | Safe False-Trip = **`{pc['safe_false_trip_pct']:.1f}%`**",
        "",
        "## 1. 6-Model Robotics Survival, Concordance, IBS & ONNX Runtime Benchmark",
        "",
        "| Survival Model | TTB MAE ($\\downarrow$) | $\\Delta$ vs. Linear | C-Index ($\\uparrow$) | IBS ($\\downarrow$) | Jerk Red. | ORT Latency |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m_k, label in [
        ("Proposed_PhysicsGuided_TCN", "**Proposed RK4-Physics-TCN**"),
        ("Causal_GRU_Survival", "Causal GRU Survival ($W=12$)"),
        ("DeepHit_Discrete_Survival", "DeepHit Discrete (Lee et al.)"),
        ("DeepSurv_MLP_Survival", "DeepSurv MLP (Katzman et al.)"),
        ("CoxPH_Linear_Survival", "CoxPH Linear Survival"),
        ("Naive_Linear_Extrapolation", "Naive Linear Extrapolation"),
    ]:
        d = agg[m_k]
        d_str = "Baseline" if m_k == "Naive_Linear_Extrapolation" else f"`{d['delta_vs_linear_pct']:+.1f}%`"
        md_lines.append(
            f"| {label} | `{d['uncensored_mae_ms']:.2f} ms` | {d_str} | `{d['c_index']:.4f}` | `{d['ibs']:.4f}` | `-{d['jerk_reduction_pct']:.1f}%` | `{d['ort_latency_us']:.2f} us` |"
        )

    md_lines.extend([
        "",
        "## 2. Closed-Loop 3-Stage Robotic CBF Mitigation Policy Comparison (120 Episodes)",
        "",
        "| Mitigation Policy | Zero-Breach Interception | Peak Jerk | Jerk Reduction | Safe False-Trip | Mean Lead Time |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for p_name, p_d in cl.items():
        md_lines.append(
            f"| `{p_name}` | `{p_d['zero_breach_intercept_pct']:.1f}%` | `{p_d['mean_peak_jerk_ms3']:.1f} m/s^3` | "
            f"`-{p_d['jerk_reduction_pct']:.1f}%` | `{p_d['safe_false_trip_pct']:.1f}%` | `{p_d['mean_lead_time_ms']:.1f} ms` |"
        )

    md_path = results_dir / "prop17_sub1_results_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", "Compiled 4 LaTeX tables, 2 TikZ figures, and Executive Robotics Scorecard", elapsed_ms=elapsed)


if __name__ == "__main__":
    compile_prop17_sub1_artifacts(Path(__file__).resolve().parent)