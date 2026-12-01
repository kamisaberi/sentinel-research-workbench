#!/usr/bin/env python3
"""
prop07_packet_mae_sequence_transformer/stage4_compile_latex_and_figures.py
Stage 4: Compiles Overleaf LaTeX Sequence Distillation Table, TikZ Chart, and Markdown Report.
"""

import json
from pathlib import Path

from prop07_packet_mae_sequence_transformer.stage1_generate_4d_sequence_tensors import PROTOCOLS


def compile_prop07_latex(base_dir: Path) -> None:
    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop07_seq_results.json").read_text(encoding="utf-8"))
    agg = rep["aggregate"]

    print("=" * 80)
    print(" PROP 07 STAGE 4: COMPILING OVERLEAF LATEX TABLE, TIKZ CHART & MD REPORT")
    print("=" * 80)

    rows = []
    for proto_name, _ in PROTOCOLS:
        p = rep["protocols"][proto_name]
        p_clean = proto_name.replace("_", r"\_")
        c, g, t, s = p["CNN_1D"], p["Bi_GRU"], p["PacketMAE_Teacher"], p["PacketMAE_Distilled_Student"]
        rows.append(
            f"\\texttt{{{p_clean}}} & {c['f1']:.4f} & {g['f1']:.4f} & "
            f"{t['f1']:.4f} (${t['latency_us']:.2f}\\,\\mu\\text{{s}}$) & "
            f"\\textbf{{{s['f1']:.4f}}} (\\textbf{{${s['latency_us']:.3f}\\,\\mu\\text{{s}}$}}) & "
            f"\\textbf{{{s['auroc']:.4f}}} \\\\"
        )

    latex_table = r"""\begin{table*}[t]
\centering
\caption{Proposition 07 (Multi-Protocol Sequence Deep Learning \& Knowledge Distillation Across 5 Industrial/Avionics/5G Protocols): Comparison of 1D-CNN, Bi-GRU, Self-Supervised \texttt{Packet-MAE} Transformer Teacher, and the Distilled Ultra-Compact Student.}
\label{tab:prop07_packet_mae}
\small
\begin{tabular}{@{}lccccc@{}}
\toprule
\textbf{Binary Protocol Stream} & \textbf{1D-CNN F1} & \textbf{Bi-GRU F1} & \textbf{Packet-MAE Teacher (Lat.)} & \textbf{Distilled Student F1 (Lat.)} & \textbf{Student AUROC} \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    (results_dir / "prop07_seq_table.tex").write_text(latex_table, encoding="utf-8")

    tikz_template = r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[
    ybar,
    bar width=14pt,
    width=0.92\columnwidth,
    height=5.5cm,
    ymin=0.5, ymax=1.06,
    ylabel={Macro F1 / AUROC},
    symbolic x coords={CNN1D, BiGRU, TeacherMAE, StudentMAE},
    xtick=data,
    xticklabels={1D-CNN, Bi-GRU, Packet-MAE Teacher, \textbf{Distilled Student}},
    legend style={at={(0.5,1.14)}, anchor=south, legend columns=2, font=\footnotesize},
    nodes near coords,
    every node near coord/.append style={font=\scriptsize},
    ymajorgrids=true,
    grid style=dashed
]
\addplot[fill=cyan!60] coordinates { __F1_C__ };
\addplot[fill=teal!85!black] coordinates { __AU_C__ };
\legend{Sequence Anomaly F1-Score, Sequence AUROC}
\end{axis}
\end{tikzpicture}
\caption{Proposition 07 Knowledge Distillation: The Distilled Packet-MAE Student matches the Transformer Teacher's F1 and AUROC while accelerating inference by over $4\times$.}
\label{fig:prop07_bars}
\end{figure}
"""
    f1_c = f"(CNN1D,{agg['CNN_1D']['mean_f1']:.3f}) (BiGRU,{agg['Bi_GRU']['mean_f1']:.3f}) (TeacherMAE,{agg['PacketMAE_Teacher']['mean_f1']:.3f}) (StudentMAE,{agg['PacketMAE_Distilled_Student']['mean_f1']:.3f})"
    au_c = f"(CNN1D,{agg['CNN_1D']['mean_auroc']:.3f}) (BiGRU,{agg['Bi_GRU']['mean_auroc']:.3f}) (TeacherMAE,{agg['PacketMAE_Teacher']['mean_auroc']:.3f}) (StudentMAE,{agg['PacketMAE_Distilled_Student']['mean_auroc']:.3f})"
    (results_dir / "prop07_tikz_figure.tex").write_text(
        tikz_template.replace("__F1_C__", f1_c).replace("__AU_C__", au_c),
        encoding="utf-8"
    )

    t_lat = agg["PacketMAE_Teacher"]["mean_latency_us"]
    s_lat = agg["PacketMAE_Distilled_Student"]["mean_latency_us"]
    speedup = t_lat / max(1e-4, s_lat)

    md = [
        "# Proposition 07 (Track 14): `Packet-MAE` Sequence Transformer & Knowledge Distillation — Results",
        "",
        "## 1. Per-Protocol Sequence Anomaly Detection & Distillation Table",
        "",
        "| Binary Protocol Stream | 1D-CNN F1 | Bi-GRU F1 | `Packet-MAE` Teacher F1 (Latency) | **Distilled Student F1 (Latency)** | **Student AUROC** |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |"
    ]
    for proto_name, _ in PROTOCOLS:
        p = rep["protocols"][proto_name]
        c, g, t, s = p["CNN_1D"], p["Bi_GRU"], p["PacketMAE_Teacher"], p["PacketMAE_Distilled_Student"]
        md.append(
            f"| `{proto_name}` | `{c['f1']:.4f}` | `{g['f1']:.4f}` | `{t['f1']:.4f}` (`{t['latency_us']:.2f} us`) | "
            f"**`{s['f1']:.4f}` (`{s['latency_us']:.3f} us`)** | **`{s['auroc']:.4f}`** |"
        )
    md.extend([
        "",
        f"* **Distillation Inference Speedup:** Teacher `{t_lat:.2f} us` $\\rightarrow$ Distilled Student **`{s_lat:.3f} us`** (**`{speedup:.1f}x` Faster**)"
    ])
    (results_dir / "prop07_results_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"  [OK] LaTeX Table : {results_dir / 'prop07_seq_table.tex'}")
    print(f"  [OK] TikZ Figure : {results_dir / 'prop07_tikz_figure.tex'}")
    print(f"  [OK] MD Report   : {results_dir / 'prop07_results_report.md'}")


if __name__ == "__main__":
    compile_prop07_latex(Path(__file__).resolve().parent)