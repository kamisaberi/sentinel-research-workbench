#!/usr/bin/env python3
"""
prop05_shannon_ood_honeynet_scada/stage4_compile_latex_and_figures.py
Derived from: Proposition 05 (Track 23: Normalized Shannon Entropy OOD Zero-Day Triage)
Stage 4: Compiles Overleaf LaTeX OOD table, TikZ bar figure, and Markdown report.
"""

import json
import time
from pathlib import Path

from core.terminal_logger import ExecutiveLogger


def compile_prop05_live_artifacts(base_dir: Path) -> None:
    logger = ExecutiveLogger(
        "CANDIDATE F (PROP 05 LIVE TWIN): PUBLICATION ARTIFACT COMPILER",
        "Overleaf LaTeX Table + TikZ Figure + Executive Markdown Report"
    )
    logger.stage(4, "LATEX & REPORT COMPILATION", "Generating publication-grade deliverables")
    t0 = time.perf_counter()

    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop05_live_ood_results.json").read_text(encoding="utf-8"))
    agg = rep["aggregate"]
    hn = rep["honeynet_triage"]
    wilc = rep["wilcoxon_auroc_vs_msp"]

    msp = agg["MSP_MaxSoftmax"]
    mc = agg["MC_Dropout_10Pass"]
    en = agg["Energy_OOD"]
    pr = agg["Proposed_Shannon_Entropy_XDR"]

    latex_table = rf"""\begin{{table*}}[t]
\centering
\caption{{Candidate F / Live Digital Twin Proposition 05 (Scenario \texttt{{58\_dl\_shannon\_ood\_honeynet}}, \texttt{{ics-guard}}, 4,000 Open-Set HV Substation Frames): Zero-Day OOD Triage vs.\ Triton/Stuxnet Payloads.}}
\label{{tab:prop05_live_ood}}
\small
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
\textbf{{Uncertainty Method}} & \textbf{{OOD AUROC ($\uparrow$)}} & \textbf{{OOD AUPR ($\uparrow$)}} & \textbf{{FPR95 ($\downarrow$)}} & \textbf{{ECE ($\downarrow$)}} & \textbf{{Latency/Frame}} \\ \midrule
Max-Softmax Probability (MSP) & {msp['auroc_ood']:.4f} & {msp['aupr_ood']:.4f} & {msp['fpr95_pct']:.2f}\% & {msp['ece']:.4f} & ${msp['latency_us']:.3f}\,\mu\text{{s}}$ \\
Monte-Carlo Dropout (10 Passes) & {mc['auroc_ood']:.4f} & {mc['aupr_ood']:.4f} & {mc['fpr95_pct']:.2f}\% & {mc['ece']:.4f} & ${mc['latency_us']:.3f}\,\mu\text{{s}}$ \\
Energy-Based OOD Score ($T=1.5$) & {en['auroc_ood']:.4f} & {en['aupr_ood']:.4f} & {en['fpr95_pct']:.2f}\% & {en['ece']:.4f} & ${en['latency_us']:.3f}\,\mu\text{{s}}$ \\
\textbf{{Proposed Shannon Entropy XDR}} & \textbf{{{pr['auroc_ood']:.4f}}} & \textbf{{{pr['aupr_ood']:.4f}}} & \textbf{{{pr['fpr95_pct']:.2f}\%}} & \textbf{{{pr['ece']:.4f}}} & \textbf{{${pr['latency_us']:.3f}\,\mu\text{{s}}$}} \\
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    tex_table_path = results_dir / "prop05_live_ood_table.tex"
    tex_table_path.write_text(latex_table, encoding="utf-8")

    tikz_template = r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[
    ybar,
    bar width=14pt,
    width=0.92\columnwidth,
    height=5.6cm,
    ymin=0, ymax=105,
    ylabel={Metric Percentage (\%)},
    symbolic x coords={MSP, MCDropout, EnergyOOD, ProposedShannon},
    xtick=data,
    xticklabels={Max-Softmax, MC-Dropout (10x), Energy-OOD, \textbf{Proposed Shannon-XDR}},
    legend style={at={(0.5,1.14)}, anchor=south, legend columns=2, font=\footnotesize},
    nodes near coords,
    every node near coord/.append style={font=\scriptsize},
    ymajorgrids=true,
    grid style=dashed
]
\addplot[fill=teal!85!black] coordinates { __AUROC_COORDS__ };
\addplot[fill=red!75!black] coordinates { __FPR_COORDS__ };
\legend{OOD Zero-Day AUROC ($\times 100\% \uparrow$), FPR95 ($\downarrow$)}
\end{axis}
\end{tikzpicture}
\caption{Candidate F (Scenario 58 Live Digital Twin) Open-Set Zero-Day Triage & HoneyNet Isolation.}
\label{fig:prop05_live_ood_bars}
\end{figure}
"""
    auroc_c = f"(MSP,{msp['auroc_ood']*100:.1f}) (MCDropout,{mc['auroc_ood']*100:.1f}) (EnergyOOD,{en['auroc_ood']*100:.1f}) (ProposedShannon,{pr['auroc_ood']*100:.1f})"
    fpr_c = f"(MSP,{msp['fpr95_pct']:.1f}) (MCDropout,{mc['fpr95_pct']:.1f}) (EnergyOOD,{en['fpr95_pct']:.1f}) (ProposedShannon,{pr['fpr95_pct']:.1f})"
    tex_fig_path = results_dir / "prop05_live_ood_tikz.tex"
    tex_fig_path.write_text(tikz_template.replace("__AUROC_COORDS__", auroc_c).replace("__FPR_COORDS__", fpr_c), encoding="utf-8")

    p_val = wilc.get("wilcoxon_p_value", wilc.get("p_value", 0.0))
    md_lines = [
        "# Candidate F (`prop05_shannon_ood_honeynet_scada`): Live Digital Twin Shannon Entropy OOD & HoneyNet Triage",
        "",
        "- **Parent Baseline:** Proposition 05 (Track 23 — Normalized Shannon Entropy OOD Zero-Day Triage)",
        "- **Live Docker Scenario:** `58_dl_shannon_ood_honeynet` (`10.240.158.0/24`, `ics-guard`)",
        f"- **HoneyNet Zero-Day Capture Recall:** `{hn['zeroday_capture_recall_pct']:.2f}%` (`{hn['triton_stuxnet_isolated']}/{hn['total_zerodays']}` Triton/Stuxnet zero-days isolated)",
        f"- **Benign False-Redirection Rate:** `{hn['benign_false_redirect_pct']:.2f}%`",
        f"- **Wilcoxon AUROC Significance (10 Folds, vs. MSP):** `p = {p_val:.3e}`",
        "",
        "## 1. Open-Set Zero-Day OOD Detection & Calibration Comparison",
        "",
        "| Uncertainty Method | OOD AUROC ($\\uparrow$) | OOD AUPR ($\\uparrow$) | FPR95 ($\\downarrow$) | Calibration ECE ($\\downarrow$) | Latency/Frame |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| **Proposed Shannon Entropy XDR** | **`{pr['auroc_ood']:.4f}`** | **`{pr['aupr_ood']:.4f}`** | **`{pr['fpr95_pct']:.2f}%`** | **`{pr['ece']:.4f}`** | **`{pr['latency_us']:.3f} us`** |",
        f"| Energy-Based OOD Score ($T=1.5$) | `{en['auroc_ood']:.4f}` | `{en['aupr_ood']:.4f}` | `{en['fpr95_pct']:.2f}%` | `{en['ece']:.4f}` | `{en['latency_us']:.3f} us` |",
        f"| Monte-Carlo Dropout (10 Passes) | `{mc['auroc_ood']:.4f}` | `{mc['aupr_ood']:.4f}` | `{mc['fpr95_pct']:.2f}%` | `{mc['ece']:.4f}` | `{mc['latency_us']:.3f} us` |",
        f"| Max-Softmax Probability (MSP) | `{msp['auroc_ood']:.4f}` | `{msp['aupr_ood']:.4f}` | `{msp['fpr95_pct']:.2f}%` | `{msp['ece']:.4f}` | `{msp['latency_us']:.3f} us` |",
    ]
    md_path = results_dir / "prop05_live_results_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", f"Compiled {tex_table_path.name}, {tex_fig_path.name}, and {md_path.name}", elapsed_ms=elapsed)


if __name__ == "__main__":
    compile_prop05_live_artifacts(Path(__file__).resolve().parent)