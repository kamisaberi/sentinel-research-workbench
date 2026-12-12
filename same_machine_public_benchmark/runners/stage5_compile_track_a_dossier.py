#!/usr/bin/env python3
"""
Track A Stage 5 — Compiles `results/track_a_scores.json` (including Stage 4b 77-Feature
ELECTRON Behavioral Flow Results) into:
  1. Executive Markdown Summary (`results/track_a_summary.md`)
  2. Paper-Ready LaTeX Tables (`results/track_a_paper_tables.tex`)
  3. Compiled Multi-Page Track A Comparative Evaluation Dossier PDF (`results/track_a_comparative_dossier.pdf`)
"""
import json
import subprocess
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
JSON_PATH = RES_DIR / "track_a_scores.json"


def build_markdown(d: Dict) -> str:
    c4 = d["corpora"]["4SICS_Hardware_Rack"]
    sem = d["corpora"]["Semantic_Physics_BlindSpot"]
    el = d["corpora"]["ELECTRON_IEC104"]

    lines: List[str] = [
        "# Blackbox Sentinel — Same-Machine Wire OT & Semantic-Physics Benchmark (Track A)",
        "",
        f"## 1. 4SICS Geek Lounge Hardware Rack (`{c4['packets']}` packets, `{c4['mb']} MB`)",
        "",
        "| Engine | Cores | Throughput (kpps) | Throughput (Mbps) | Mean Latency | P99 Latency | Peak Memory (MB) | Flagged / Alerts |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **Suricata 8.0.3 (ET Open)** | 1 | {c4['Suricata_1Core']['kpps']} | {c4['Suricata_1Core']['mbps']} | — | — | {c4['Suricata_1Core']['peak_rss_mb']} | {c4['Suricata_1Core']['total_alerts']} alerts |",
        f"| **Suricata 8.0.3 (ET Open)** | 4 | {c4['Suricata_4Core']['kpps']} | {c4['Suricata_4Core']['mbps']} | — | — | {c4['Suricata_4Core']['peak_rss_mb']} | {c4['Suricata_4Core']['total_alerts']} alerts |",
        f"| **Zeek (Docker 1-Core)** | 1 | {c4['Zeek_Docker_1Core']['kpps']} | {c4['Zeek_Docker_1Core']['mbps']} | — | — | {c4['Zeek_Docker_1Core']['cgroup_peak_mb']} | {c4['Zeek_Docker_1Core']['notices']} notices |",
        f"| **Kitsune (NDSS '18)** | 1 | {c4['Kitsune_1Core']['kpps_inference']} | — | {c4['Kitsune_1Core']['hardware']['mean_us']} us | {c4['Kitsune_1Core']['hardware']['p99_us']} us | {c4['Kitsune_1Core']['hardware']['peak_rss_mb']} | {c4['Kitsune_1Core']['flagged_pct']}% |",
        f"| **Sentinel ONNX (`xInfer-Wire`)** | 1 | {c4['Sentinel_Wire_1Core']['kpps_onnx']} | — | {c4['Sentinel_Wire_1Core']['hardware']['mean_us']} us | {c4['Sentinel_Wire_1Core']['hardware']['p99_us']} us | {c4['Sentinel_Wire_1Core']['hardware']['peak_rss_mb']} | {c4['Sentinel_Wire_1Core']['flagged_pct']}% |",
        f"| **Sentinel C++20 (`libics_guard.so`)** | 1 | {c4['Sentinel_Wire_1Core']['kpps_cpp_guard']} | — | {c4['Sentinel_Wire_1Core']['cpp_native_guard_ns']} ns | — | In-Process | Zero-Alloc |",
        "",
        "## 2. Semantic-Physics Blind-Spot Audit (Protocol Syntax vs. Physical Safety)",
        "",
        "| Engine | Benign FPR (%) | Malformed / Illegal FC Catch (%) | RFC-Compliant Unsafe Physics Catch (%) |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Suricata 8.0.3** | {sem['Suricata_8_0_3']['benign_fpr_pct']}% | {sem['Suricata_8_0_3']['malformed_illegal_fc_catch_pct']}% | {sem['Suricata_8_0_3']['rfc_compliant_unsafe_physics_catch_pct']}% |",
        f"| **Zeek (Built-In ICS)** | {sem['Zeek_ICS']['benign_fpr_pct']}% | {sem['Zeek_ICS']['malformed_illegal_fc_catch_pct']}% | {sem['Zeek_ICS']['rfc_compliant_unsafe_physics_catch_pct']}% |",
        f"| **Kitsune (NDSS '18)** | {sem['Kitsune']['benign_fpr_pct']}% | {sem['Kitsune']['malformed_illegal_fc_catch_pct']}% | {sem['Kitsune']['rfc_compliant_unsafe_physics_catch_pct']}% |",
        f"| **Blackbox Sentinel (C++20 + ONNX)** | {sem['Sentinel_Wire_Physics']['benign_fpr_pct']}% | {sem['Sentinel_Wire_Physics']['malformed_illegal_fc_catch_pct']}% | {sem['Sentinel_Wire_Physics']['rfc_compliant_unsafe_physics_catch_pct']}% |",
        "",
        "## 3. ELECTRON IEC-104 Raw Packet-Header Evaluation",
        "",
        "| Scenario | Engine | Point-F1 | Event-F1 | PR-AUC | ROC-AUC | Benign FPR (%) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sname, sdata in el.items():
        for ek, elbl in (("Suricata_8_0_3", "Suricata 8.0.3"), ("Kitsune", "Kitsune"), ("Sentinel_Wire_Physics", "Sentinel")):
            m = sdata[ek]
            lines.append(f"| {sname} | **{elbl}** | {m['point_f1']:.4f} | {m['event_f1']:.4f} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['benign_fpr_pct']:.2f}% |")

    if "ELECTRON_Flow_77Feat" in d["corpora"]:
        lines.extend([
            "",
            "## 4. ELECTRON IEC-104 77-Feature Behavioral Flow Evaluation (Test = Unseen `attacker3`)",
            "",
            "| Scenario | Regime | Model | Point-F1 | PR-AUC | ROC-AUC | Benign FPR (%) | Mean (us) | P99 (us) | RSS (MB) |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for sname, sdata in d["corpora"]["ELECTRON_Flow_77Feat"].items():
            for reg_key, reg_lbl in (("unsupervised", "Unsup Zero-Day"), ("supervised", "Cross-Capture Sup")):
                for mname, mdata in sdata[reg_key].items():
                    m, h = mdata["metrics"], mdata["hardware"]
                    lines.append(
                        f"| {sname} | {reg_lbl} | **{mname}** | {m['point_f1']:.4f} | {m['pr_auc']:.4f} | "
                        f"{m['roc_auc']:.4f} | {m['benign_fpr_pct']:.2f}% | {h['mean_us']:.2f} | {h['p99_us']:.2f} | {h['peak_rss_mb']:.1f} |"
                    )
    return "\n".join(lines) + "\n"


def build_latex_tables(d: Dict) -> str:
    c4 = d["corpora"]["4SICS_Hardware_Rack"]
    sem = d["corpora"]["Semantic_Physics_BlindSpot"]

    t1 = (
        "\\begin{table}[htbp]\n\\centering\n\\caption{4SICS Hardware Rack Same-Machine Wire Throughput \\& Memory}\n"
        "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{lcccccc}\n\\toprule\n"
        "Engine & Cores & Throughput (kpps) & Mean Latency & P99 Latency & Peak Memory (MB) & Artifact / Mode \\\\\n\\midrule\n"
        f"Suricata 8.0.3 (ET Open) & 1 & {c4['Suricata_1Core']['kpps']} & --- & --- & {c4['Suricata_1Core']['peak_rss_mb']} & {c4['Suricata_1Core']['total_alerts']} alerts \\\\\n"
        f"Suricata 8.0.3 (ET Open) & 4 & {c4['Suricata_4Core']['kpps']} & --- & --- & {c4['Suricata_4Core']['peak_rss_mb']} & {c4['Suricata_4Core']['total_alerts']} alerts \\\\\n"
        f"Zeek (Docker 1-Core) & 1 & {c4['Zeek_Docker_1Core']['kpps']} & --- & --- & {c4['Zeek_Docker_1Core']['cgroup_peak_mb']} & {c4['Zeek_Docker_1Core']['notices']} notices \\\\\n"
        f"Kitsune (NDSS '18) & 1 & {c4['Kitsune_1Core']['kpps_inference']} & {c4['Kitsune_1Core']['hardware']['mean_us']} $\\mu$s & {c4['Kitsune_1Core']['hardware']['p99_us']} $\\mu$s & {c4['Kitsune_1Core']['hardware']['peak_rss_mb']} & PyTorch \\\\\n"
        f"Sentinel ONNX (xInfer-Wire) & 1 & {c4['Sentinel_Wire_1Core']['kpps_onnx']} & {c4['Sentinel_Wire_1Core']['hardware']['mean_us']} $\\mu$s & {c4['Sentinel_Wire_1Core']['hardware']['p99_us']} $\\mu$s & {c4['Sentinel_Wire_1Core']['hardware']['peak_rss_mb']} & {c4['Sentinel_Wire_1Core']['hardware']['artifact_kb']} KB ONNX \\\\\n"
        f"Sentinel C++20 (libics\\_guard) & 1 & {c4['Sentinel_Wire_1Core']['kpps_cpp_guard']} & {c4['Sentinel_Wire_1Core']['cpp_native_guard_ns']} ns & --- & In-Process & Native ABI \\\\\n"
        "\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
    )

    t2 = (
        "\\begin{table}[htbp]\n\\centering\n\\caption{Stateful-TCP Semantic-Physics Blind-Spot Evaluation}\n"
        "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{lccc}\n\\toprule\n"
        "Engine & Benign FPR (\\%) & Malformed/Illegal FC (\\%) & RFC-Compliant Unsafe Physics (\\%) \\\\\n\\midrule\n"
        f"Suricata 8.0.3 & {sem['Suricata_8_0_3']['benign_fpr_pct']}\\% & {sem['Suricata_8_0_3']['malformed_illegal_fc_catch_pct']}\\% & {sem['Suricata_8_0_3']['rfc_compliant_unsafe_physics_catch_pct']}\\% \\\\\n"
        f"Zeek (Built-In ICS) & {sem['Zeek_ICS']['benign_fpr_pct']}\\% & {sem['Zeek_ICS']['malformed_illegal_fc_catch_pct']}\\% & {sem['Zeek_ICS']['rfc_compliant_unsafe_physics_catch_pct']}\\% \\\\\n"
        f"Kitsune (NDSS '18) & {sem['Kitsune']['benign_fpr_pct']}\\% & {sem['Kitsune']['malformed_illegal_fc_catch_pct']}\\% & {sem['Kitsune']['rfc_compliant_unsafe_physics_catch_pct']}\\% \\\\\n"
        f"Blackbox Sentinel (C++20 + ONNX) & {sem['Sentinel_Wire_Physics']['benign_fpr_pct']}\\% & {sem['Sentinel_Wire_Physics']['malformed_illegal_fc_catch_pct']}\\% & {sem['Sentinel_Wire_Physics']['rfc_compliant_unsafe_physics_catch_pct']}\\% \\\\\n"
        "\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
    )

    t_flow = ""
    if "ELECTRON_Flow_77Feat" in d["corpora"]:
        rows_f = []
        for sname, sdata in d["corpora"]["ELECTRON_Flow_77Feat"].items():
            s_esc = sname.replace("_", "\\_")
            for reg_key, reg_lbl in (("unsupervised", "Unsup"), ("supervised", "Cross-Sup")):
                for mname, mdata in sdata[reg_key].items():
                    m, h = mdata["metrics"], mdata["hardware"]
                    m_esc = mname.replace("_", "\\_")
                    rows_f.append(
                        f"{s_esc} & {reg_lbl} & {m_esc} & {m['point_f1']:.4f} & {m['pr_auc']:.4f} & "
                        f"{m['roc_auc']:.4f} & {m['benign_fpr_pct']:.2f}\\% & {h['mean_us']:.1f} & {h['peak_rss_mb']:.1f} \\\\"
                    )
        t_flow = (
            "\n\\begin{table}[htbp]\n\\centering\n\\caption{ELECTRON IEC-104 77-Feature Behavioral Flow Benchmark (Unseen attacker3)}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{lllcccccc}\n\\toprule\n"
            "Scenario & Regime & Model & Pt-F1 & PR-AUC & ROC-AUC & FPR & Mean ($\\mu$s) & RSS (MB) \\\\\n\\midrule\n"
            + "\n".join(rows_f) +
            "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
        )
    return t1 + "\n" + t2 + t_flow


def compile_pdf(d: Dict, tables_tex: str, pdf_path: Path):
    sem = d["corpora"]["Semantic_Physics_BlindSpot"]
    c4 = d["corpora"]["4SICS_Hardware_Rack"]
    coords_sem = (
        f"(Suricata,{sem['Suricata_8_0_3']['rfc_compliant_unsafe_physics_catch_pct']}) "
        f"(Zeek,{sem['Zeek_ICS']['rfc_compliant_unsafe_physics_catch_pct']}) "
        f"(Kitsune,{sem['Kitsune']['rfc_compliant_unsafe_physics_catch_pct']}) "
        f"(Sentinel,{sem['Sentinel_Wire_Physics']['rfc_compliant_unsafe_physics_catch_pct']})"
    )
    coords_rss = (
        f"(Suricata,{c4['Suricata_1Core']['peak_rss_mb']}) "
        f"(Zeek,{c4['Zeek_Docker_1Core']['cgroup_peak_mb']}) "
        f"(Kitsune,{c4['Kitsune_1Core']['hardware']['peak_rss_mb']}) "
        f"(Sentinel,{c4['Sentinel_Wire_1Core']['hardware']['peak_rss_mb']})"
    )

    tex_src = rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage[margin=1.5cm]{{geometry}}
\usepackage{{booktabs}}
\usepackage{{graphicx}}
\usepackage{{pgfplots}}
\pgfplotsset{{compat=1.18}}
\usepackage{{xcolor}}
\usepackage{{hyperref}}
\definecolor{{aryoblue}}{{HTML}}{{0F3D6E}}

\title{{\textbf{{Blackbox Sentinel --- Same-Machine OT Wire, Behavioral Flow \& Semantic Benchmark (Track A)}} \\ \large Head-to-Head Comparison vs. Suricata 8.0.3, Zeek, Kitsune, USAD, MLP, and ResNet1D}}
\author{{Kamran Saberifard \\ \small Mehr Astan University (kamran.saberifard@stu.mehrastan.ac.ir)}}
\date{{December 2026}}

\begin{{document}}
\maketitle

\begin{{abstract}}
This dossier reports a same-machine evaluation comparing \textbf{{Blackbox Sentinel}} (compiled C++20 \texttt{{libics\_guard.so}} + single-threaded ONNX \texttt{{xInfer}}) against \textbf{{Suricata 8.0.3}}, \textbf{{Zeek}}, \textbf{{Kitsune}}, \textbf{{USAD}}, \textbf{{MLP}}, and \textbf{{ResNet1D}} across the \textbf{{4SICS Geek Lounge}} hardware PLC capture, \textbf{{ELECTRON IEC-104}} 77-feature unseen \texttt{{attacker3}} flows, cached \textbf{{TRITON/DNP3/Modbus}} traces, and stateful-TCP RFC-compliant physics attacks.
\end{{abstract}}

\section{{Experimental Summary \& Quantitative Leaderboards}}
{tables_tex}

\section{{Semantic-Physics Catch Rate \& Single-Core Memory Footprint}}
\begin{{figure}}[htbp]
\centering
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=5.2cm, bar width=16pt,
  ylabel={{RFC-Compliant Unsafe Physics Catch (\%)}},
  symbolic x coords={{Suricata,Zeek,Kitsune,Sentinel}},
  xtick=data, nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0, ymax=115
]
\addplot[fill=aryoblue!75] coordinates {{ {coords_sem} }};
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\hfill
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=5.2cm, bar width=16pt,
  ylabel={{Single-Core Peak Memory (MB)}},
  symbolic x coords={{Suricata,Zeek,Kitsune,Sentinel}},
  xtick=data, nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0
]
\addplot[fill=teal!70] coordinates {{ {coords_rss} }};
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\caption{{Left: Interception rate on protocol-valid yet physically unsafe OT commands. Right: Single-core Peak RSS / cgroup memory on 4SICS.}}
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
        raise FileNotFoundError(f"Run stage4_run_track_a_benchmark.py first; missing {JSON_PATH}")
    d = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    (RES_DIR / "track_a_summary.md").write_text(build_markdown(d), encoding="utf-8")
    tex_t = build_latex_tables(d)
    (RES_DIR / "track_a_paper_tables.tex").write_text(tex_t, encoding="utf-8")
    pdf_p = RES_DIR / "track_a_comparative_dossier.pdf"
    compile_pdf(d, tex_t, pdf_p)
    print(f"  [PASS] Track A Summary   -> {RES_DIR / 'track_a_summary.md'}")
    print(f"  [PASS] Track A Tables    -> {RES_DIR / 'track_a_paper_tables.tex'}")
    print(f"  [PASS] Track A PDF       -> {pdf_p} ({pdf_p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()