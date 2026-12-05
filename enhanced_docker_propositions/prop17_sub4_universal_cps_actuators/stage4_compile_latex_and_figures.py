#!/usr/bin/env python3
"""
prop17_sub4_universal_cps_actuators/stage4_compile_latex_and_figures.py
Subject #4 (Proposition 17 / Track 54): Universal Multi-Domain Heavy-Machinery & CPS Actuator Guard
Stage 4: Compiles 4 Overleaf LaTeX tables, 2 TikZ figures, and Executive Universal CPS Scorecard.
"""

import json
import time
from pathlib import Path

from core.terminal_logger import ExecutiveLogger


def compile_prop17_sub4_artifacts(base_dir: Path) -> None:
    logger = ExecutiveLogger(
        "PROP 17 SUBJECT #4: PUBLICATION & THESIS COMPILER",
        "4 Overleaf LaTeX Tables + 2 TikZ Figures + Executive Universal CPS Scorecard"
    )
    logger.stage(4, "LATEX & REPORT COMPILATION", "Synthesizing Stage 3, 5, 6, and 7 results into LaTeX & Markdown")
    t0 = time.perf_counter()

    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop17_sub4_ttb_results.json").read_text(encoding="utf-8"))
    abl = json.loads((results_dir / "prop17_sub4_ablation_stress.json").read_text(encoding="utf-8"))
    cl = json.loads((results_dir / "prop17_sub4_closed_loop_results.json").read_text(encoding="utf-8"))

    agg, by_reg, brier = rep["aggregate"], rep["by_regime"], rep["brier_curve"]
    w_lin, conf = rep["wilcoxon_mae_tcn_vs_linear"], abl["conformal_audit"]

    ln, cx = agg["Naive_Linear_Extrapolation"], agg["CoxPH_Linear_Survival"]
    ds, dh = agg["DeepSurv_MLP_Survival"], agg["DeepHit_Discrete_Survival"]
    gr, pr = agg["Causal_GRU_Survival"], agg["Proposed_PhysicsGuided_TCN"]

    tex_main = rf"""\begin{{table}}[htbp]
\centering
\caption{{Live Digital Twin Proposition 17 Subject \#4 (Scenario \texttt{{63\_dl\_survival\_ttb\_universal\_cps}}, All 5 Cartridges Unified, 120 RK4 Heavy-Machinery \& Actuator Episodes across 6 Regimes): 6-Model $\text{{TTB}}$ Forecasting, C-Index, IBS, and Real ONNX Runtime Streaming Latency.}}
\label{{tab:prop17_sub4_ttb}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\toprule
\textbf{{Survival Model}} & \textbf{{TTB MAE ($\downarrow$)}} & \textbf{{$\Delta$ vs.\ Lin.}} & \textbf{{C-Index ($\uparrow$)}} & \textbf{{IBS ($\downarrow$)}} & \textbf{{Jerk Red.}} & \textbf{{ORT Latency}} \\ \midrule
Naive Linear Extrapolation & ${ln['uncensored_mae_ms']:.2f}\,\text{{ms}}$ & Baseline & {ln['c_index']:.4f} & {ln['ibs']:.4f} & $-{ln['jerk_reduction_pct']:.1f}\%$ & ${ln['ort_latency_us']:.2f}\,\mu\text{{s}}$ \\
CoxPH Linear Survival & ${cx['uncensored_mae_ms']:.2f}\,\text{{ms}}$ & ${cx['delta_vs_linear_pct']:+.1f}\%$ & {cx['c_index']:.4f} & {cx['ibs']:.4f} & $-{cx['jerk_reduction_pct']:.1f}\%$ & ${cx['ort_latency_us']:.2f}\,\mu\text{{s}}$ \\
DeepSurv MLP (Katzman et al.) & ${ds['uncensored_mae_ms']:.2f}\,\text{{ms}}$ & ${ds['delta_vs_linear_pct']:+.1f}\%$ & {ds['c_index']:.4f} & {ds['ibs']:.4f} & $-{ds['jerk_reduction_pct']:.1f}\%$ & ${ds['ort_latency_us']:.2f}\,\mu\text{{s}}$ \\
DeepHit Discrete (Lee et al.) & ${dh['uncensored_mae_ms']:.2f}\,\text{{ms}}$ & ${dh['delta_vs_linear_pct']:+.1f}\%$ & {dh['c_index']:.4f} & {dh['ibs']:.4f} & $-{dh['jerk_reduction_pct']:.1f}\%$ & ${dh['ort_latency_us']:.2f}\,\mu\text{{s}}$ \\
Causal GRU Survival ($W=12$) & ${gr['uncensored_mae_ms']:.2f}\,\text{{ms}}$ & ${gr['delta_vs_linear_pct']:+.1f}\%$ & {gr['c_index']:.4f} & {gr['ibs']:.4f} & $-{gr['jerk_reduction_pct']:.1f}\%$ & ${gr['ort_latency_us']:.2f}\,\mu\text{{s}}$ \\
\textbf{{Proposed Universal RK4-TCN}} & \textbf{{${pr['uncensored_mae_ms']:.2f}\,\text{{ms}}$}} & \textbf{{${pr['delta_vs_linear_pct']:+.1f}\%$}} & \textbf{{{pr['c_index']:.4f}}} & \textbf{{{pr['ibs']:.4f}}} & \textbf{{$-{pr['jerk_reduction_pct']:.1f}\%$}} & \textbf{{${pr['ort_latency_us']:.2f}\,\mu\text{{s}}$}} \\
\bottomrule
\end{{tabular}}
}}
\end{{table}}
"""
    (results_dir / "prop17_sub4_ttb_table.tex").write_text(tex_main, encoding="utf-8")

    reg_tex_rows = [
        f"\\texttt{{{r_name.replace('_', chr(92)+'_')}}} & ${r_d['Naive_Linear_Extrapolation']['mae_ms']:.2f}$ & "
        f"${r_d['DeepSurv_MLP_Survival']['mae_ms']:.2f}$ & ${r_d['DeepHit_Discrete_Survival']['mae_ms']:.2f}$ & "
        f"${r_d['Causal_GRU_Survival']['mae_ms']:.2f}$ & \\textbf{{${r_d['Proposed_PhysicsGuided_TCN']['mae_ms']:.2f}$}} \\\\"
        for r_name, r_d in by_reg.items()
    ]
    tex_reg = r"""\begin{table}[htbp]
\centering
\caption{Proposition 17 Subject \#4 Per-Regime $\text{TTB}$ MAE (ms $\downarrow$) Across 5 Uncensored Heavy-Machinery & CPS Regimes.}
\label{tab:prop17_sub4_regimes}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lccccc@{}}
\toprule
\textbf{Universal CPS Regime} & \textbf{Linear} & \textbf{DeepSurv} & \textbf{DeepHit} & \textbf{GRU} & \textbf{Proposed TCN} \\ \midrule
""" + "\n".join(reg_tex_rows) + r"""
\bottomrule
\end{tabular}
}
\end{table}
"""
    (results_dir / "prop17_sub4_regime_table.tex").write_text(tex_reg, encoding="utf-8")

    abl_rows_tex = [f"Ablation: \\texttt{{{k.replace('_', chr(92)+'_')}}} & ${v['mae_ms']:.2f}\\,\\text{{ms}}$ & {v['c_index']:.4f} \\\\" for k, v in abl["ablation"].items()]
    abl_rows_tex += [f"Stress: \\texttt{{{k.replace('_', chr(92)+'_')}}} & ${v['mae_ms']:.2f}\\,\\text{{ms}}$ & {v['c_index']:.4f} \\\\" for k, v in abl["stress_tests"].items()]
    tex_abl = r"""\begin{table}[htbp]
\centering
\caption{Proposition 17 Subject \#4 Component Ablation, Gaussian SNR ($40\text{--}10\,\text{dB}$), and Endoscope/Actuator-Blinding Stress Matrix.}
\label{tab:prop17_sub4_ablation_stress}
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
    (results_dir / "prop17_sub4_ablation_stress_table.tex").write_text(tex_abl, encoding="utf-8")

    cl_rows_tex = [
        f"\\texttt{{{p_name.replace('_', chr(92)+'_')}}} & {p_d['zero_breach_intercept_pct']:.1f}\\% & "
        f"${p_d['mean_peak_jerk_ms3']:.1f}$ & $-{p_d['jerk_reduction_pct']:.1f}\\%$ & {p_d['safe_false_trip_pct']:.1f}\\% \\\\"
        for p_name, p_d in cl.items()
    ]
    tex_cl = r"""\begin{table}[htbp]
\centering
\caption{Closed-Loop 3-Stage Graded Universal CPS Mitigation Policy Comparison Across 120 Episodes.}
\label{tab:prop17_sub4_closed_loop}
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
    (results_dir / "prop17_sub4_closed_loop_table.tex").write_text(tex_cl, encoding="utf-8")

    mae_c = f"(Linear,{ln['uncensored_mae_ms']:.1f}) (CoxPH,{cx['uncensored_mae_ms']:.1f}) (DeepSurv,{ds['uncensored_mae_ms']:.1f}) (DeepHit,{dh['uncensored_mae_ms']:.1f}) (GRU,{gr['uncensored_mae_ms']:.1f}) (PhysicsTCN,{pr['uncensored_mae_ms']:.1f})"
    tikz_bar = r"""\begin{figure}[htbp]
\centering
\begin{tikzpicture}
\begin{axis}[
    ybar, bar width=12pt, width=0.92\textwidth, height=5.6cm, ymin=0, ymax=320,
    ylabel={Time-to-Breach MAE (ms $\downarrow$)},
    symbolic x coords={Linear, CoxPH, DeepSurv, DeepHit, GRU, PhysicsTCN},
    xtick=data, xticklabels={Linear, CoxPH, DeepSurv, DeepHit, GRU, \textbf{Proposed}},
    nodes near coords, every node near coord/.append style={font=\scriptsize},
    ymajorgrids=true, grid style=dashed
]
\addplot[fill=teal!85!black] coordinates { """ + mae_c + r""" };
\end{axis}
\end{tikzpicture}
\caption{Proposition 17 Subject \#4 (Scenario 63 Universal CPS): 6-Model $\text{TTB}$ MAE Comparison.}
\label{fig:prop17_sub4_ttb_bars}
\end{figure}
"""
    (results_dir / "prop17_sub4_ttb_tikz.tex").write_text(tikz_bar, encoding="utf-8")

    def _coords(m_k):
        return " ".join(f"({h},{brier[m_k][h]:.4f})" for h in ["50", "100", "150", "200", "250"])

    tikz_brier = r"""\begin{figure}[htbp]
\centering
\begin{tikzpicture}
\begin{axis}[
    width=0.92\textwidth, height=5.4cm, xlabel={Forecast Horizon $\tau$ (ms)}, ylabel={Time-Dependent Brier Score ($\downarrow$)},
    xmin=50, xmax=250, ymin=0, ymax=0.35, legend pos=north east, ymajorgrids=true, grid style=dashed
]
\addplot[color=red, mark=square*] coordinates { """ + _coords("Naive_Linear_Extrapolation") + r""" };
\addplot[color=orange, mark=triangle*] coordinates { """ + _coords("DeepSurv_MLP_Survival") + r""" };
\addplot[color=blue, mark=diamond*] coordinates { """ + _coords("Causal_GRU_Survival") + r""" };
\addplot[color=teal!85!black, thick, mark=*] coordinates { """ + _coords("Proposed_PhysicsGuided_TCN") + r""" };
\legend{Naive Linear, DeepSurv MLP, Causal GRU, \textbf{Proposed RK4-TCN}}
\end{axis}
\end{tikzpicture}
\caption{Multi-Horizon Brier Score ($\tau \in [50, 250]\,\text{ms}$) across 120 Universal CPS Episodes.}
\label{fig:prop17_sub4_brier_curve}
\end{figure}
"""
    (results_dir / "prop17_sub4_brier_curve_tikz.tex").write_text(tikz_brier, encoding="utf-8")

    p_lin = w_lin.get("wilcoxon_p_value", w_lin.get("p_value", 0.0))
    pc = cl["Policy_C_Proposed_Conformal_CBF"]
    md = [
        "# Proposition 17 Subject #4 (`prop17_sub4_universal_cps_actuators`): Universal Multi-Domain Heavy-Machinery & CPS Actuator Guard",
        "",
        f"- **Live Docker Twin:** `63_dl_survival_ttb_universal_cps` (`10.240.163.0/24`, All 5 Cartridges Unified, `30_surgical_boundary_motion_clamp`)",
        f"- **Proposed $\\text{{TTB}}$ MAE:** **`{pr['uncensored_mae_ms']:.2f} ms`** (`{pr['delta_vs_linear_pct']:+.1f}%` vs. Linear `{ln['uncensored_mae_ms']:.2f} ms`, Wilcoxon $p = {p_lin:.3e}$)",
        f"- **Harrell's C-Index:** **`{pr['c_index']:.4f}`** | **IBS:** **`{pr['ibs']:.4f}`** | **ORT Latency:** **`{pr['ort_latency_us']:.2f} us`**",
        f"- **Split-Conformal Coverage:** **`{conf['empirical_coverage_pct']:.2f}%`** ($\\hat{{q}} = {conf['conformal_q_hat_ms']:.2f}$ ms)",
        f"- **Closed-Loop Heavy-Machinery Jerk Reduction:** **`-{pc['jerk_reduction_pct']:.1f}%`** (`{pc['mean_peak_jerk_ms3']:.1f}` vs `245.0 m/s^3`), False-Trip = **`{pc['safe_false_trip_pct']:.1f}%`**",
    ]
    (results_dir / "prop17_sub4_results_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    logger.step("ok", "Compiled 4 LaTeX tables, 2 TikZ figures, and Executive Universal CPS Scorecard", elapsed_ms=(time.perf_counter() - t0) * 1000.0)


if __name__ == "__main__":
    compile_prop17_sub4_artifacts(Path(__file__).resolve().parent)