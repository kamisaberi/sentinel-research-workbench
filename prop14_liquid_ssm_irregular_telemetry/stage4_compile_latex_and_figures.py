#!/usr/bin/env python3
"""
prop14_liquid_ssm_irregular_telemetry/stage4_compile_latex_and_figures.py
Stage 4: Compiles Overleaf LaTeX Jitter Table, TikZ Jitter-Degradation Curve, and Markdown Report.
"""

import json
from pathlib import Path

from prop14_liquid_ssm_irregular_telemetry.stage1_generate_irregular_jitter_streams import JITTER_LEVELS


def compile_prop14_latex(base_dir: Path) -> None:
    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop14_liquid_results.json").read_text(encoding="utf-8"))
    sw = rep["jitter_sweep"]
    w_test = rep["wilcoxon_liquid_vs_fixed"]

    print("=" * 80)
    print(" PROP 14 STAGE 4: COMPILING OVERLEAF LATEX TABLE, TIKZ CURVE & MD REPORT")
    print("=" * 80)

    rows = []
    for j_lvl in JITTER_LEVELS:
        j_key = f"jitter_{int(j_lvl*100):02d}pct"
        d = sw[j_key]
        fx = d["Fixed_Rate_Net"]
        lq = d["Proposed_Liquid_SSM"]
        rows.append(
            f"{d['jitter_pct']}\\% Arrival Jitter & {fx['f1']:.4f} & {fx['fpr95_pct']:.1f}\\% & "
            f"\\textbf{{{lq['f1']:.4f}}} & \\textbf{{{lq['auroc']:.4f}}} & \\textbf{{{lq['fpr95_pct']:.2f}\\%}} \\\\"
        )

    latex_table = rf"""\begin{{table*}}[t]
\centering
\caption{{Proposition 14 (Continuous-Time Liquid State-Space Models on Irregularly Sampled Multi-Bus Telemetry): Comparison of Fixed-Rate Discrete Transition Networks vs.\ Proposed \texttt{{Liquid-Sentinel}} Integrating Exact Hardware PTP Timestamp Deltas $\Delta t_i$ Across $0\%\text{{--}}50\%$ Arrival Jitter. Wilcoxon Significance: $p = {w_test['p_value']:.2e}$.}}
\label{{tab:prop14_liquid}}
\small
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
\textbf{{Multi-Bus PTP Arrival Jitter}} & \textbf{{Fixed-Rate F1}} & \textbf{{Fixed-Rate FPR95}} & \textbf{{Proposed Liquid-SSM F1}} & \textbf{{Liquid-SSM AUROC}} & \textbf{{Liquid-SSM FPR95}} \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{{table*}}
"""
    (results_dir / "prop14_liquid_table.tex").write_text(latex_table, encoding="utf-8")

    c_fx = " ".join(f"({int(j*100)},{sw[f'jitter_{int(j*100):02d}pct']['Fixed_Rate_Net']['f1']:.4f})" for j in JITTER_LEVELS)
    c_lq = " ".join(f"({int(j*100)},{sw[f'jitter_{int(j*100):02d}pct']['Proposed_Liquid_SSM']['f1']:.4f})" for j in JITTER_LEVELS)

    tikz_template = r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[
    width=0.92\columnwidth,
    height=5.5cm,
    xmin=0, xmax=50,
    ymin=0.45, ymax=1.05,
    xlabel={Asynchronous Packet Arrival Jitter Severity (\%)},
    ylabel={Anomaly Detection F1-Score},
    xtick={0,15,30,50},
    legend style={at={(0.5,1.14)}, anchor=south, legend columns=2, font=\footnotesize},
    ymajorgrids=true,
    grid style=dashed
]
\addplot[color=red!80!black, mark=triangle*, thick, dashed] coordinates { __FX_C__ };
\addplot[color=teal!90!black, mark=*, ultra thick] coordinates { __LQ_C__ };
\legend{Fixed-Rate Discrete Network (Ignores PTP $\Delta t_i$), \textbf{Proposed Continuous-Time Liquid-SSM (\texttt{Liquid-Sentinel})}}
\end{axis}
\end{tikzpicture}
\caption{Proposition 14 Arrival-Jitter Robustness: Fixed-rate models degrade as multi-bus arrival intervals stretch, whereas \texttt{Liquid-Sentinel} integrates exact hardware PTP $\Delta t_i$ timestamps to remain invariant.}
\label{fig:prop14_jitter}
\end{figure}
"""
    (results_dir / "prop14_tikz_figure.tex").write_text(
        tikz_template.replace("__FX_C__", c_fx).replace("__LQ_C__", c_lq),
        encoding="utf-8"
    )

    md = [
        "# Proposition 14 (Track 35): Continuous-Time Liquid State-Space Models (`Liquid-Sentinel`) — Results",
        "",
        "## 1. Asynchronous Multi-Bus Arrival-Jitter Robustness Table (0% to 50% Jitter)",
        "",
        "| Multi-Bus PTP Arrival Jitter | Fixed-Rate Discrete F1 | Fixed-Rate FPR95 | **Proposed `Liquid-Sentinel` F1** | **Proposed AUROC** | **Proposed FPR95** |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |"
    ]
    for j_lvl in JITTER_LEVELS:
        j_key = f"jitter_{int(j_lvl*100):02d}pct"
        d = sw[j_key]
        fx, lq = d["Fixed_Rate_Net"], d["Proposed_Liquid_SSM"]
        md.append(
            f"| `{d['jitter_pct']}%` Arrival Jitter | `{fx['f1']:.4f}` | `{fx['fpr95_pct']:.1f}%` | "
            f"**`{lq['f1']:.4f}`** | **`{lq['auroc']:.4f}`** | **`{lq['fpr95_pct']:.2f}%`** |"
        )
    md.extend([
        "",
        f"* **Wilcoxon Signed-Rank Significance (`Liquid-Sentinel` vs. Fixed-Rate Discrete Network):** $p = {w_test['p_value']:.3e}$"
    ])
    (results_dir / "prop14_results_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"  [OK] LaTeX Table : {results_dir / 'prop14_liquid_table.tex'}")
    print(f"  [OK] TikZ Figure : {results_dir / 'prop14_tikz_figure.tex'}")
    print(f"  [OK] MD Report   : {results_dir / 'prop14_results_report.md'}")


if __name__ == "__main__":
    compile_prop14_latex(Path(__file__).resolve().parent)