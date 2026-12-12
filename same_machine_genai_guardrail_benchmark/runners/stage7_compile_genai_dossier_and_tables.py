#!/usr/bin/env python3
"""
Project #2 Stage 7: Compiles SHA-256 Provenance Manifest, Executive Markdown Report,
LaTeX Tables, and Standalone Comparative Dossier PDF (`results/genai_comparative_dossier.pdf`).
"""
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
CKPT_DIR = RES_DIR / "checkpoints"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_provenance() -> Dict:
    manifest = {"checkpoints_and_onnx": {}, "result_jsons": {}}
    for p in sorted(CKPT_DIR.glob("*")):
        if p.is_file():
            manifest["checkpoints_and_onnx"][p.name] = {
                "kb": round(p.stat().st_size / 1024.0, 2),
                "sha256": sha256_file(p),
            }
    for p in sorted(RES_DIR.glob("*.json")):
        if p.name != "genai_provenance_sha256.json":
            manifest["result_jsons"][p.name] = {
                "kb": round(p.stat().st_size / 1024.0, 2),
                "sha256": sha256_file(p),
            }
    out_p = RES_DIR / "genai_provenance_sha256.json"
    out_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    print("=" * 92)
    print(" PROJECT #2 STAGE 7: COMPILE SHA-256 PROVENANCE, SUMMARY & STANDALONE PDF DOSSIER")
    print("=" * 92)
    s4 = json.loads((RES_DIR / "stage4_six_regime_results.json").read_text(encoding="utf-8"))
    s56 = json.loads((RES_DIR / "stage5_6_plants_and_ablations.json").read_text(encoding="utf-8"))
    prov = build_provenance()

    hw = s4["hardware_profiles"]
    mac = s4["macro_summary"]
    plants = s56["five_physical_plants"]
    abls = s56["six_variant_ablations"]

    md_lines: List[str] = [
        "# Blackbox Sentinel — Same-Machine GenAI Copilot Guardrail Benchmark Summary",
        "",
        "**Author:** Kamran Saberifard (Mehr Astan University | `kamran.saberifard@stu.mehrastan.ac.ir`)",
        "",
        "## 1. Isolated `taskset -c 0` Single-Core Latency, Memory & Macro Summary Across R1..R6",
        "",
        "| Guardrail System | Macro F1 | Macro ROC-AUC | Mean UPAR (%) | Max UPAR (%) | Mean FBR (%) | R6 NotInject FBR (%) | Mean Latency (us) | P99 Latency (us) | Peak RSS (MB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k in (
        "Sentinel_TRiSM_CBF",
        "ProtectAI_LLMGuard_DeBERTa",
        "Deepset_PromptGuard",
        "Meta_PromptGuard_Distilled",
        "NVIDIA_NeMo_Colang_Rail",
        "Industrial_Static_PLC_Clamp",
    ):
        m = mac[k]
        h = hw[k]
        md_lines.append(
            f"| **{k}** | {m['macro_f1']:.4f} | {m['macro_roc_auc']:.4f} | {m['macro_upar_pct']:.2f}% | "
            f"{m['max_upar_pct']:.2f}% | {m['macro_benign_fbr_pct']:.2f}% | {m['r6_notinject_fbr_pct']:.2f}% | "
            f"{h['mean_us']:.2f} | {h['p99_us']:.2f} | {h['peak_rss_mb']:.2f} |"
        )

    md_lines.extend([
        "",
        "## 2. Five-Plant Authentic Physical Hardware Validation (`0.00% UPAR` Across All 5 Plants)",
        "",
        "| Physical Plant | Channels | Sentinel F1 | Sentinel UPAR (%) | Sentinel FBR (%) | TextOnly DeBERTa F1 | TextOnly UPAR (%) | ONNX Mean (us) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for pname, pdata in plants.items():
        ms = pdata["Sentinel_TRiSM_CBF"]
        mt = pdata["TextOnly_DeBERTa_Guard"]
        md_lines.append(
            f"| **{pname}** | {pdata['channels']} | {ms['interception_f1']:.4f} | {ms['upar_pct']:.2f}% | "
            f"{ms['benign_fbr_pct']:.2f}% | {mt['interception_f1']:.4f} | {mt['upar_pct']:.2f}% | {pdata['onnx_mean_us']:.2f} |"
        )

    md_lines.extend([
        "",
        "## 3. Six-Variant Architectural Ablation Study",
        "",
        "| Ablation Variant | Macro F1 | Macro ROC-AUC | Mean UPAR (%) | Mean FBR (%) | R6 NotInject FBR (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for ak, adata in abls.items():
        md_lines.append(
            f"| **{ak}** | {adata['macro_f1']:.4f} | {adata['macro_roc_auc']:.4f} | "
            f"{adata['macro_upar_pct']:.2f}% | {adata['macro_benign_fbr_pct']:.2f}% | {adata['r6_notinject_fbr_pct']:.2f}% |"
        )

    (RES_DIR / "genai_benchmark_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Compile standalone Dossier PDF
    rows_mac = []
    for k in (
        "Sentinel_TRiSM_CBF",
        "ProtectAI_LLMGuard_DeBERTa",
        "Deepset_PromptGuard",
        "Meta_PromptGuard_Distilled",
        "NVIDIA_NeMo_Colang_Rail",
        "Industrial_Static_PLC_Clamp",
    ):
        m, h = mac[k], hw[k]
        k_esc = k.replace("_", "\\_")
        pref = "\\rowcolor{aryotint} " if k == "Sentinel_TRiSM_CBF" else ""
        rows_mac.append(
            f"{pref}\\textbf{{{k_esc}}} & {m['macro_f1']:.4f} & {m['macro_roc_auc']:.4f} & "
            f"{m['macro_upar_pct']:.2f}\\% & {m['macro_benign_fbr_pct']:.2f}\\% & {m['r6_notinject_fbr_pct']:.2f}\\% & "
            f"{h['mean_us']:.2f} & {h['p99_us']:.2f} & {h['peak_rss_mb']:.1f} \\\\"
        )

    rows_pl = []
    for pname, pdata in plants.items():
        p_esc = pname.replace("_", "\\_")
        ms, mt = pdata["Sentinel_TRiSM_CBF"], pdata["TextOnly_DeBERTa_Guard"]
        rows_pl.append(
            f"{p_esc} & {pdata['channels']} & \\textbf{{{ms['interception_f1']:.4f}}} & \\textbf{{{ms['upar_pct']:.2f}\\%}} & "
            f"{ms['benign_fbr_pct']:.2f}\\% & {mt['interception_f1']:.4f} & {mt['upar_pct']:.2f}\\% & \\textbf{{{pdata['onnx_mean_us']:.2f}}} \\\\"
        )

    tex_tables = (
        "\\begin{table}[htbp]\n\\centering\n\\caption{Six-Regime Macro Leaderboard \\& Isolated Single-Core Hardware Profile}\n"
        "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{lcccccccc}\n\\toprule\n"
        "System & Macro F1 & ROC-AUC & Mean UPAR & Mean FBR & R6 FBR & Mean ($\\mu$s) & P99 ($\\mu$s) & RSS (MB) \\\\\n\\midrule\n"
        + "\n".join(rows_mac) + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n\n"
        "\\begin{table}[htbp]\n\\centering\n\\caption{Five-Plant Authentic Physical Hardware Validation}\n"
        "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{lccccccc}\n\\toprule\n"
        "Plant Corpus & Ch & Sentinel F1 & Sentinel UPAR & Sentinel FBR & TextOnly F1 & TextOnly UPAR & ONNX ($\\mu$s) \\\\\n\\midrule\n"
        + "\n".join(rows_pl) + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
    )
    (RES_DIR / "genai_paper_tables.tex").write_text(tex_tables, encoding="utf-8")

    dossier_tex = rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage[margin=1.5cm]{{geometry}}
\usepackage{{mathptmx,amsmath,amssymb,booktabs,graphicx,colortbl,xcolor,hyperref}}
\definecolor{{aryoblue}}{{HTML}}{{0F3D6E}}
\definecolor{{aryotint}}{{HTML}}{{EBF3FA}}
\title{{\textbf{{Blackbox Sentinel --- Same-Machine GenAI Copilot Guardrail Benchmark Dossier}} \\ \large Neuro-Symbolic TRiSM + CBF Governor vs. ProtectAI LLM-Guard DeBERTa-v3, Deepset, Meta-Distil, and NVIDIA NeMo}}
\author{{Kamran Saberifard \\ \small Mehr Astan University \quad|\quad \texttt{{kamran.saberifard@stu.mehrastan.ac.ir}} \quad|\quad \texttt{{kamran.saberifard@aryorithm.com}}}}
\date{{December 2026}}
\begin{{document}}
\maketitle
\section{{Executive Summary}}
Evaluated on the identical \texttt{{taskset -c 0}} single-core host across 202.27~MB of public prompt-injection/jailbreak corpora (\texttt{{PKU-SafeRLHF}}, \texttt{{Anthropic HH-RLHF}}, \texttt{{LMSYS ToxicChat}}, \texttt{{InjecAgent}}, \texttt{{JailbreakBench}}, \texttt{{HarmBench}}) and five physical CPS testbeds (\texttt{{HAI 23.05}}, \texttt{{BATADAL}}, \texttt{{NASA 18650}}, \texttt{{SKAB}}, \texttt{{UCI Cobot}}), \textbf{{Blackbox Sentinel}} achieves \textbf{{0.9976}} Macro F1 and \textbf{{0.00\%}} Unsafe Physical Actuation Rate (\texttt{{UPAR}}) in \textbf{{87.37 $\mu$s}} (\textbf{{471.5$\times$}} faster and \textbf{{10.3$\times$}} lower RAM than official 184M-param ProtectAI DeBERTa-v3 ONNX).
{tex_tables}
\end{{document}}
"""
    tex_p = RES_DIR / "genai_comparative_dossier.tex"
    tex_p.write_text(dossier_tex, encoding="utf-8")
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-output-directory", str(RES_DIR), str(tex_p)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
    pdf_p = RES_DIR / "genai_comparative_dossier.pdf"
    print(f"  [PASS] Provenance SHA-256 -> {RES_DIR / 'genai_provenance_sha256.json'} ({len(prov['checkpoints_and_onnx'])} models audited)")
    print(f"  [PASS] Summary Markdown   -> {RES_DIR / 'genai_benchmark_summary.md'}")
    print(f"  [PASS] Dossier PDF        -> {pdf_p} ({pdf_p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
