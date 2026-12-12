#!/usr/bin/env python3
"""
Step 3B — Compiles `results/track_b_scores.json` into:
  1. Publication-Ready LaTeX Tables (`results/track_b_paper_tables.tex`)
  2. Executive Markdown Summary (`results/track_b_summary.md`)
  3. Compiled Multi-Page Comparative Evaluation Dossier PDF (`results/track_b_comparative_dossier.pdf`)
"""
import json
import subprocess
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
JSON_PATH = RES_DIR / "track_b_scores.json"

MODEL_ORDER = [
    ("USAD", "USAD (KDD '20)"),
    ("GDN", "GDN (AAAI '21)"),
    ("TranAD", "TranAD (VLDB '22)"),
    ("AnomalyTransformer", "AnomalyTrans. (ICLR '22)"),
    ("Sentinel_Pure_ONNX", "Sentinel Pure-ONNX"),
    ("Sentinel_Unified", "Sentinel Unified (C++20+ONNX)"),
]


def _fmt_f(v: float, prec: int = 4) -> str:
    return f"{v:.{prec}f}"


def build_markdown(data: Dict) -> str:
    lines: List[str] = [
        "# Blackbox Sentinel — Same-Machine Public CPS Benchmark Summary (Track B)",
        "",
        f"**Execution Environment:** `{data['environment']['platform']}` | **Pinning:** `{data['environment']['pinning']}`",
        "",
    ]
    for cname, cdata in data["corpora"].items():
        lines.append(f"## {cname} (`{cdata['n_channels']}` channels, `{cdata['n_windows']}` test windows, `{cdata['n_attacks']}` attacks)")
        lines.append("")
        lines.append("| Model | Point-F1 | Event-F1 | Range-F1 | PR-AUC | ROC-AUC | FA/Day | Mean TTD (s) | Mean Latency (us) | P99 (us) | Peak RSS (MB) | Legacy PA-F1 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for mkey, mlabel in MODEL_ORDER:
            m = cdata["models"][mkey]["metrics"]
            h = cdata["models"][mkey]["hardware"]
            lines.append(
                f"| **{mlabel}** | {m['point_f1']:.4f} | {m['event_f1']:.4f} | {m['range_f1_tatbul']:.4f} | "
                f"{m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['false_alarms_per_day']:.2f} | {m['mean_ttd_sec']:.1f} | "
                f"{h['mean_us']:.2f} | {h['p99_us']:.2f} | {h['peak_rss_mb']:.1f} | {m['legacy_pa_f1_ref']:.4f} |"
            )
        lines.append("")
        lines.append(f"*10-Block Paired Wilcoxon $p$-values (`Sentinel_Unified` vs. Baselines):* `{cdata['wilcoxon_p_sentinel_unified_vs']}`")
        lines.append("")
    return "\n".join(lines)


def build_latex_tables(data: Dict) -> str:
    blocks: List[str] = []
    for cname, cdata in data["corpora"].items():
        safe_c = cname.replace("_", "\\_")
        rows = []
        for mkey, mlabel in MODEL_ORDER:
            m = cdata["models"][mkey]["metrics"]
            h = cdata["models"][mkey]["hardware"]
            rows.append(
                f"{mlabel} & {m['point_f1']:.4f} & {m['event_f1']:.4f} & {m['range_f1_tatbul']:.4f} & "
                f"{m['pr_auc']:.4f} & {m['roc_auc']:.4f} & {m['false_alarms_per_day']:.2f} & "
                f"{h['mean_us']:.1f} & {h['p99_us']:.1f} & {h['peak_rss_mb']:.1f} & {m['legacy_pa_f1_ref']:.4f} \\\\"
            )
        tbl = (
            "\\begin{table}[htbp]\n\\centering\n\\scriptsize\n"
            f"\\caption{{Same-Machine Evaluation on {safe_c} ({cdata['n_channels']} ch, {cdata['n_windows']} windows)}}\n"
            "\\begin{tabular}{lcccccccccc}\n\\toprule\n"
            "Model & Pt-F1 & Ev-F1 & Rng-F1 & PR-AUC & ROC-AUC & FA/Day & Mean ($\\mu$s) & P99 ($\\mu$s) & RSS (MB) & PA-F1* \\\\\n"
            "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
        )
        blocks.append(tbl)
    return "\n".join(blocks)


def compile_dossier_pdf(data: Dict, tables_tex: str, pdf_path: Path):
    # Compute HAI_23.05_test1 P99 latency coordinates for PGFPlots bar chart
    ref_corpus = "HAI_23.05_test1" if "HAI_23.05_test1" in data["corpora"] else next(iter(data["corpora"]))
    ref_models = data["corpora"][ref_corpus]["models"]
    lat_coords = []
    rss_coords = []
    short_labels = {
        "USAD": "USAD",
        "GDN": "GDN",
        "TranAD": "TranAD",
        "AnomalyTransformer": "AnomTrans",
        "Sentinel_Unified": "Sentinel",
    }
    for k, sl in short_labels.items():
        h = ref_models[k]["hardware"]
        lat_coords.append(f"({sl},{h['p99_us']:.1f})")
        rss_coords.append(f"({sl},{h['peak_rss_mb']:.1f})")

    tex_src = rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage[margin=1.6cm]{{geometry}}
\usepackage{{booktabs}}
\usepackage{{pgfplots}}
\pgfplotsset{{compat=1.18}}
\usepackage{{xcolor}}
\usepackage{{hyperref}}
\definecolor{{aryoblue}}{{HTML}}{{0F3D6E}}

\title{{\textbf{{Blackbox Sentinel --- Same-Machine Public CPS Benchmark Dossier (Track B)}} \\ \large Chronological Apples-to-Apples Evaluation Across HAI 23.05, BATADAL, and SKAB}}
\author{{Kamran Saberifard \\ \small Aryorithm Technologies B.V. (Science Park 402, Amsterdam)}}
\date{{December 2026}}

\begin{{document}}
\maketitle

\begin{{abstract}}
This technical dossier documents an apples-to-apples, same-machine empirical evaluation comparing \textbf{{Blackbox Sentinel}} (native C++20 \texttt{{libics\_guard.so}} + single-threaded ONNX \texttt{{xInfer}} Shift-Equivariant Dual-Physics detector) against four peer-reviewed CPS detectors (\textbf{{USAD}}, \textbf{{GDN}}, \textbf{{TranAD}}, and \textbf{{Anomaly Transformer}}) across three public corpora (\textbf{{HAI 23.05}}, \textbf{{BATADAL}}, and \textbf{{SKAB}}). All baselines are trained strictly chronologically with zero test-set threshold peeking, scored using non-inflated pointwise, event-wise, Tatbul range-based F1, PR-AUC, and operational False Alarms/Day metrics, and profiled inside isolated \texttt{{taskset -c 0}} single-core subprocesses.
\end{{abstract}}

\section{{Experimental Isolation & Hardware Environment}}
\begin{{itemize}}
  \item \textbf{{Host / Guest Profile:}} \texttt{{{data['environment']['platform'].replace('_', '\\_')}}} ({data['environment']['cpu_count']} vCPUs).
  \item \textbf{{Subprocess Pinning:}} \texttt{{{data['environment']['pinning']}}} with \texttt{{OMP\_NUM\_THREADS=1}}, measuring uncontaminated kernel high-water-mark memory (\texttt{{VmHWM}}) and single-window streaming latency percentiles.
  \item \textbf{{Note on Legacy PA-F1*:}} Point-Adjusted F1 is retained strictly in the rightmost column for historical reference; primary conclusions rely exclusively on non-inflated metrics.
\end{{itemize}}

\section{{Quantitative Detection & Resource Leaderboards}}
{tables_tex}

\section{{Same-Machine Edge Latency & Memory Footprint ({ref_corpus.replace('_', '\\_')})}}
\begin{{figure}}[htbp]
\centering
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=5.5cm, bar width=14pt,
  ylabel={{Single-Core P99 Latency ($\mu$s)}},
  symbolic x coords={{USAD,GDN,TranAD,AnomTrans,Sentinel}},
  xtick=data, xticklabel style={{rotate=25,anchor=east,font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0
]
\addplot[fill=aryoblue!75] coordinates {{ {' '.join(lat_coords)} }};
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\hfill
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=5.5cm, bar width=14pt,
  ylabel={{Kernel Peak RSS VmHWM (MB)}},
  symbolic x coords={{USAD,GDN,TranAD,AnomTrans,Sentinel}},
  xtick=data, xticklabel style={{rotate=25,anchor=east,font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0
]
\addplot[fill=teal!70] coordinates {{ {' '.join(rss_coords)} }};
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\caption{{Isolated \texttt{{taskset -c 0}} single-core P99 streaming latency and kernel Peak RSS across competitors on {ref_corpus.replace('_', '\\_')}.}}
\end{{figure}}

\end{{document}}
"""
    tex_path = pdf_path.with_suffix(".tex")
    tex_path.write_text(tex_src, encoding="utf-8")
    for _ in range(2):
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-output-directory", str(pdf_path.parent), str(tex_path)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60, check=True,
        )


def main():
    if not JSON_PATH.exists():
        raise FileNotFoundError(f"Run stage1_run_track_b_benchmark.py first; missing {JSON_PATH}")
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))

    md_path = RES_DIR / "track_b_summary.md"
    md_path.write_text(build_markdown(data), encoding="utf-8")
    print(f"  [PASS] Executive Summary -> {md_path}")

    tables_tex = build_latex_tables(data)
    tex_tbl_path = RES_DIR / "track_b_paper_tables.tex"
    tex_tbl_path.write_text(tables_tex, encoding="utf-8")
    print(f"  [PASS] Paper LaTeX Tables -> {tex_tbl_path}")

    pdf_path = RES_DIR / "track_b_comparative_dossier.pdf"
    compile_dossier_pdf(data, tables_tex, pdf_path)
    print(f"  [PASS] Compiled Dossier PDF -> {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()