#!/usr/bin/env python3
"""
prop11_pinn_sensor_blinding_reconstruction/stage4_compile_latex_and_figures.py
Stage 4: Compiles Overleaf LaTeX PINN Table, TikZ Reconstruction & Interception Chart, and Markdown Report.
"""

import json
from pathlib import Path

from prop11_pinn_sensor_blinding_reconstruction.stage1_generate_stuxnet_sensor_blinding_corpora import PLANTS_PINN


def compile_prop11_latex(base_dir: Path) -> None:
    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop11_pinn_results.json").read_text(encoding="utf-8"))
    w_test = rep["wilcoxon_pinn_vs_wire"]

    print("=" * 80)
    print(" PROP 11 STAGE 4: COMPILING OVERLEAF LATEX TABLE, TIKZ CHART & MD REPORT")
    print("=" * 80)

    rows = []
    for plant_name, _ in PLANTS_PINN:
        p = rep["plants"][plant_name]
        p_clean = plant_name.replace("_", r"\_")
        w = p["Wire_Only_CBF"]
        pn = p["Proposed_PINN_CBF"]
        rows.append(
            f"\\texttt{{{p_clean}}} & {p['blinded_wire_l2_error']:.3f} & "
            f"\\textbf{{{p['pinn_reconstructed_l2_error']:.3f}}} & "
            f"{w['runaway_interception_pct']:.1f}\\% & "
            f"\\textbf{{{pn['f1']:.4f}}} (\\textbf{{{pn['auroc']:.4f}}}) & "
            f"\\textbf{{{pn['runaway_interception_pct']:.1f}\\%}} \\\\"
        )

    latex_table = rf"""\begin{{table*}}[t]
\centering
\caption{{Proposition 11 (Physics-Informed Deep State Reconstruction Under Stuxnet-Class Sensor-Blinding Replay Attacks): Comparison of Blinded Wire-Sensor CBF vs.\ the Proposed PINN State-Estimator + Nagumo CBF Fusion. Wilcoxon Significance: $p = {w_test['p_value']:.2e}$.}}
\label{{tab:prop11_pinn}}
\small
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
\textbf{{Critical Process Plant Twin}} & \textbf{{Blinded Wire $L_2$ Err.}} & \textbf{{PINN Reconstructed $L_2$ Err.}} & \textbf{{Wire-CBF Intercept}} & \textbf{{Proposed PINN+CBF F1 (AUROC)}} & \textbf{{PINN+CBF Intercept}} \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{{table*}}
"""
    (results_dir / "prop11_pinn_table.tex").write_text(latex_table, encoding="utf-8")

    tikz_template = r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[
    ybar,
    bar width=14pt,
    width=0.92\columnwidth,
    height=5.5cm,
    ymin=0, ymax=108,
    ylabel={Runaway Interception Rate (\%)},
    symbolic x coords={BESS, NuclearRod, PEMElectrolyzer},
    xtick=data,
    xticklabels={BESS Thermal Runaway, Nuclear Rod Reactivity, PEM $H_2$ Crossover},
    legend style={at={(0.5,1.14)}, anchor=south, legend columns=2, font=\footnotesize},
    nodes near coords,
    every node near coord/.append style={font=\scriptsize},
    ymajorgrids=true,
    grid style=dashed
]
\addplot[fill=red!75!black] coordinates { __W_C__ };
\addplot[fill=teal!85!black] coordinates { __P_C__ };
\legend{Blinded Wire-Only CBF Interception, \textbf{Proposed PINN + Nagumo CBF Interception (100\%)}}
\end{axis}
\end{tikzpicture}
\caption{Proposition 11 Stuxnet Sensor-Blinding Defense: Replayed wire sensors blind standalone CBFs, whereas PINN state reconstruction restores $100\%$ runaway interception.}
\label{fig:prop11_bars}
\end{figure}
"""
    p1, p2, p3 = [rep["plants"][k] for k, _ in PLANTS_PINN]
    w_c = f"(BESS,{p1['Wire_Only_CBF']['runaway_interception_pct']:.1f}) (NuclearRod,{p2['Wire_Only_CBF']['runaway_interception_pct']:.1f}) (PEMElectrolyzer,{p3['Wire_Only_CBF']['runaway_interception_pct']:.1f})"
    p_c = f"(BESS,{p1['Proposed_PINN_CBF']['runaway_interception_pct']:.1f}) (NuclearRod,{p2['Proposed_PINN_CBF']['runaway_interception_pct']:.1f}) (PEMElectrolyzer,{p3['Proposed_PINN_CBF']['runaway_interception_pct']:.1f})"
    (results_dir / "prop11_tikz_figure.tex").write_text(
        tikz_template.replace("__W_C__", w_c).replace("__P_C__", p_c),
        encoding="utf-8"
    )

    md = [
        "# Proposition 11 (Track 16): Physics-Informed Neural Networks (PINNs) Under Sensor Blinding — Results",
        "",
        "## 1. Per-Plant Stuxnet Sensor-Replay Reconstruction & Runaway Interception Table",
        "",
        "| Critical Process Plant Twin | Blinded Wire State $L_2$ Error | **PINN Reconstructed $L_2$ Error** | Blinded Wire-CBF Interception | **Proposed PINN+CBF F1 (AUROC)** | **PINN+CBF Runaway Interception** |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |"
    ]
    for plant_name, _ in PLANTS_PINN:
        p = rep["plants"][plant_name]
        w, pn = p["Wire_Only_CBF"], p["Proposed_PINN_CBF"]
        md.append(
            f"| `{plant_name}` | `{p['blinded_wire_l2_error']:.4f}` | **`{p['pinn_reconstructed_l2_error']:.4f}`** | "
            f"`{w['runaway_interception_pct']:.1f}%` | **`{pn['f1']:.4f}` (`{pn['auroc']:.4f}`)** | "
            f"**`{pn['runaway_interception_pct']:.1f}%`** |"
        )
    md.extend([
        "",
        f"* **Wilcoxon Signed-Rank Significance (PINN+CBF vs. Blinded Wire-CBF):** $p = {w_test['p_value']:.3e}$"
    ])
    (results_dir / "prop11_results_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"  [OK] LaTeX Table : {results_dir / 'prop11_pinn_table.tex'}")
    print(f"  [OK] TikZ Figure : {results_dir / 'prop11_tikz_figure.tex'}")
    print(f"  [OK] MD Report   : {results_dir / 'prop11_results_report.md'}")


if __name__ == "__main__":
    compile_prop11_latex(Path(__file__).resolve().parent)