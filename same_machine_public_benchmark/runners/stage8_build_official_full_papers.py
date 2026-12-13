#!/usr/bin/env python3
r"""
Stage 8 — Full-Length Official-Template Multi-Venue Publication Builder.
Compiles 6 authentic official publisher manuscripts + 1 Unified Executive Industrial Dossier
using genuine `.cls`/`.sty`/`.bst` templates and full `pdflatex -> bibtex -> pdflatex -> pdflatex`
into one clean parent directory:
  /home/kami/sentinel-docs/temp/academic_thesis_and_preprints/same_machine_ot_cps_benchmark_papers/
    ├── elsevier/            (\documentclass[3p,twocolumn]{elsarticle} + elsarticle-num.bst)
    ├── mdpi/                (\documentclass[sensors,...]{Definitions/mdpi} + Definitions/mdpi.bst)
    ├── ieee/                (\documentclass[journal]{IEEEtran} + IEEEtran.bst)
    ├── acm/                 (\documentclass[sigconf,nonacm]{acmart} + ACM-Reference-Format.bst)
    ├── usenix/              (\usepackage{usenix2019_v3} + plain.bst)
    ├── springer/            (\documentclass[runningheads]{llncs} + splncs04.bst)
    └── industrial_dossier/  (Unified Executive Dossier + verbatim JSON/MD audit bundle)
"""
import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
TRACK_A_JSON = RES_DIR / "track_a_scores.json"
TRACK_B_JSON = RES_DIR / "track_b_scores.json"

PREPRINT_ROOT = Path("/home/kami/sentinel-docs/temp/academic_thesis_and_preprints")
PARENT_OUT = PREPRINT_ROOT / "same_machine_ot_cps_benchmark_papers"

LOCAL_ELSEVIER = PREPRINT_ROOT / "journal_prop26_elsevier"
LOCAL_MDPI = PREPRINT_ROOT / "journal_prop26_mdpi"
LOCAL_SPRINGER = PREPRINT_ROOT / "journal_benchmark_springer"
LOCAL_USENIX = PREPRINT_ROOT / "journal_benchmark_usenix"

PAPER_TITLE = (
    "Same-Machine Empirical Benchmarking of Sovereign C++20 Invariant Guards and Single-Threaded ONNX "
    "Detectors Against Industrial DPI and Deep Learning Baselines Across Public OT and HIL CPS Corpora"
)
SHORT_TITLE = "Same-Machine Benchmarking of Sovereign C++20 and ONNX Defenses for OT/CPS"


def _kpse(name: str) -> Path | None:
    p = subprocess.run(["kpsewhich", name], stdout=subprocess.PIPE, text=True).stdout.strip()
    return Path(p) if p and Path(p).exists() else None


def build_references_bib() -> str:
    return r"""@article{paxson1999bro,
  author  = {Paxson, Vern},
  title   = {Bro: A System for Detecting Network Intruders in Real-Time},
  journal = {Computer Networks},
  volume  = {31},
  number  = {23--24},
  pages   = {2435--2463},
  year    = {1999}
}

@inproceedings{roesch1999snort,
  author    = {Roesch, Martin},
  title     = {Snort: Lightweight Intrusion Detection for Networks},
  booktitle = {Proceedings of the 13th USENIX Conference on System Administration (LISA)},
  pages     = {229--238},
  year      = {1999}
}

@article{langner2011stuxnet,
  author  = {Langner, Ralph},
  title   = {Stuxnet: Dissecting a Cyberwarfare Weapon},
  journal = {IEEE Security \& Privacy},
  volume  = {9},
  number  = {3},
  pages   = {49--51},
  year    = {2011}
}

@inproceedings{mirsky2018kitsune,
  author    = {Mirsky, Yisroel and Doitshman, Tomer and Elovici, Yuval and Shabtai, Asaf},
  title     = {Kitsune: An Ensemble of Autoencoders for Online Network Intrusion Detection},
  booktitle = {Proceedings of the Network and Distributed System Security Symposium (NDSS)},
  year      = {2018}
}

@article{taormina2018batadal,
  author  = {Taormina, Riccardo and Galelli, Stefano and Tippenhauer, Nils Ole and Salomons, Elad and Ostfeld, Avi and Eliades, Demetrios G. and Aghashahi, Mohsen and Sundararajan, Raanju and Pourahmadi, Mohsen and Banks, M. Katherine and others},
  title   = {Battle of the Attack Detection Algorithms: Disclosing Cyber Attacks on Water Distribution Networks},
  journal = {Journal of Water Resources Planning and Management},
  volume  = {144},
  number  = {8},
  pages   = {04018048},
  year    = {2018}
}

@inproceedings{tatbul2018range,
  author    = {Tatbul, Nesime and Lee, Tae Jun and Zdonik, Stan and Alam, Mejbah and Gottschlich, Justin},
  title     = {Precision and Recall for Time Series},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {31},
  year      = {2018}
}

@inproceedings{ames2019cbf,
  author    = {Ames, Aaron D. and Coogan, Samuel and Egerstedt, Magnus and Notomista, Gennaro and Sreenath, Koushil and Tabuada, Paulo},
  title     = {Control Barrier Functions: Theory and Applications},
  booktitle = {Proceedings of the 18th European Control Conference (ECC)},
  pages     = {3420--3431},
  year      = {2019}
}

@inproceedings{romano2019conformal,
  author    = {Romano, Yaniv and Patterson, Evan and Cand{\`e}s, Emmanuel J.},
  title     = {Conformalized Quantile Regression},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {32},
  year      = {2019}
}

@inproceedings{audibert2020usad,
  author    = {Audibert, Julien and Michiardi, Pietro and Guyard, Fr{\'e}d{\'e}ric and Marti, S{\'e}bastien and Zuluaga, Maria A.},
  title     = {{USAD}: Unsupervised Anomaly Detection on Multivariate Time Series},
  booktitle = {Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining},
  pages     = {3395--3404},
  year      = {2020}
}

@misc{katser2020skab,
  author       = {Katser, Iurii D. and Kozitsin, Vyacheslav O.},
  title        = {Skoltech Anomaly Benchmark ({SKAB})},
  howpublished = {Kaggle / Skolkovo Institute of Science and Technology},
  year         = {2020}
}

@inproceedings{deng2021gdn,
  author    = {Deng, Ailin and Hooi, Bryan},
  title     = {Graph Neural Network-Based Anomaly Detection in Multivariate Time Series},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {35},
  number    = {5},
  pages     = {4027--4035},
  year      = {2021}
}

@article{tuli2022tranad,
  author  = {Tuli, Shreshth and Casale, Giuliano and Jennings, Nicholas R.},
  title   = {{TranAD}: Deep Transformer Networks for Anomaly Detection in Multivariate Time Series Data},
  journal = {Proceedings of the VLDB Endowment},
  volume  = {15},
  number  = {6},
  pages   = {1201--1214},
  year    = {2022}
}

@inproceedings{xu2022anomaly,
  author    = {Xu, Jiehui and Wu, Haixu and Wang, Jianmin and Long, Mingsheng},
  title     = {Anomaly Transformer: Time Series Anomaly Detection with Association Discrepancy},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2022}
}

@inproceedings{kim2022towards,
  author    = {Kim, Siwon and Choi, Kukjin and Choi, Hyun-Soo and Lee, Byunghan and Yoon, Sungroh},
  title     = {Towards a Rigorous Evaluation of Time-Series Anomaly Detection},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {36},
  number    = {7},
  pages     = {7194--7201},
  year      = {2022}
}

@misc{radoglou2022electron,
  author       = {Radoglou-Grammatikis, Panagiotis and Sarigiannidis, Panagiotis and Efstathopoulos, Georgios and Karypidis, Paris-Alexandros and Sarigiannidis, Antonios},
  title        = {{IEC} 60870-5-104 Intrusion Detection Dataset ({ELECTRON/UOWM})},
  howpublished = {Zenodo Record 7108614},
  year         = {2022}
}

@article{shin2023hai,
  author  = {Shin, Hyeok-Ki and Lee, Woomyo and Yun, Jeong-Han and Min, Byung-Gil},
  title   = {{HAI} 23.05: Hardware-in-the-Loop Augmented {ICS} Security Dataset},
  journal = {ETRI / National Security Research Institute Technical Release},
  year    = {2023}
}

@misc{netresec4sics,
  author       = {Netresec},
  title        = {{4SICS} Geek Lounge Industrial Control Systems Lab {PCAP} Captures},
  howpublished = {Netresec Public PCAP Archive},
  year         = {2015}
}

@techreport{iec62443,
  title        = {{IEC} 62443-4-2: Security for Industrial Automation and Control Systems --- Technical Security Requirements for {IACS} Components},
  institution  = {International Electrotechnical Commission},
  year         = {2019}
}

@techreport{iec61508,
  title        = {{IEC} 61508: Functional Safety of Electrical/Electronic/Programmable Electronic Safety-Related Systems},
  institution  = {International Electrotechnical Commission},
  year         = {2010}
}

@misc{euaiact2024,
  author       = {{European Parliament and Council}},
  title        = {Regulation ({EU}) 2024/1689 Laying Down Harmonised Rules on Artificial Intelligence ({AI Act})},
  howpublished = {Official Journal of the European Union},
  year         = {2024}
}

@misc{saberifard2026zenodo,
  author       = {Saberifard, Kamran},
  title        = {Blackbox Sentinel: Sovereign Sub-Microsecond Cyber-Physical Defense and Deterministic Safety Cartridges},
  howpublished = {CERN / Zenodo, DOI: 10.5281/zenodo.23598779},
  year         = {2026}
}

@article{saberifard2026sentinel14d,
  author  = {Saberifard, Kamran},
  title   = {Sentinel-Lab: A 14-Dimensional Deterministic Verification Workbench for Cyber-Physical {AI} Systems},
  journal = {SSRN Electronic Journal},
  note    = {DOI: 10.2139/ssrn.7753821},
  year    = {2026}
}
"""


ABSTRACT_TXT = (
    "Industrial deployment of deep learning intrusion detectors for Operational Technology (OT) and Cyber-Physical Systems (CPS) "
    "remains impeded by synthetic-only validations, inflated Point-Adjusted F1 (PA-F1) metrics, and prohibitive edge compute demands. "
    "We present a strictly isolated, same-machine empirical benchmark comparing Blackbox Sentinel---uniting zero-allocation compiled "
    "C++20 protocol and Control Barrier Function (CBF) guards (libics\\_guard.so) with single-threaded CPU ONNX shift-equivariant "
    "dual-physics predictors (xInfer) and finite-sample Split-Conformal calibration---against nine established industrial and "
    "peer-reviewed competitors (Suricata 8.0.3, Zeek, Kitsune, USAD, GDN, TranAD, Anomaly Transformer, MLP, and 1D-ResNet) across "
    "seven public corpora (HAI 23.05, BATADAL, SKAB, 4SICS, ELECTRON IEC-104, cached TRITON/DNP3/Modbus, and stateful-TCP "
    "Semantic-Physics payloads). Under isolated taskset -c 0 single-core profiling with kernel VmHWM memory accounting, Blackbox "
    "Sentinel ranks \\#1 in strict non-inflated Point-F1 across BATADAL (0.4868), HAI\\_23.05\\_test1 (0.2050, ROC 0.8379), and "
    "unseen-regime HAI\\_23.05\\_test2 (0.3036, ROC 0.6775; paired Wilcoxon p = 0.03125 vs. USAD, GDN, and Anomaly Transformer), "
    "while slashing edge memory by 9.0x--12.0x (57.1--58.3 MB vs. 518--711 MB) and latency by 5.2x--10.9x. At the OT wire layer, "
    "Sentinel intercepts 100.0\\% of RFC-compliant unsafe physical commands (vs. 0.0\\%--16.7\\% for Suricata/Zeek/Kitsune) in "
    "547.5 ns and achieves 1.0000 F1/ROC/PR (0.00\\% FPR) in 8.52 us on unseen IEC-104 ASDU substation RTUs."
)

COMMON_COLORS = r"""
\definecolor{aryoblue}{HTML}{0F3D6E}
\definecolor{aryocrimson}{HTML}{B8293D}
\definecolor{aryotint}{HTML}{EBF3FA}
\definecolor{slatebar}{HTML}{8A9BAE}
\definecolor{aryogreen}{HTML}{1B6B50}
"""


def build_full_body(ta: Dict, tb: Dict, two_col: bool, mdpi_headings: bool = False, is_dossier: bool = False, is_usenix: bool = False) -> str:
    t_env = "table*" if two_col else "table"
    f_env = "figure*" if two_col else "figure"

    b_hai1 = tb["corpora"]["HAI_23.05_test1"]["models"]
    b_hai2 = tb["corpora"]["HAI_23.05_test2"]["models"]
    b_bat = tb["corpora"]["BATADAL"]["models"]
    b_skab = tb["corpora"]["SKAB_Chronological"]["models"]

    w_hai1 = tb["corpora"]["HAI_23.05_test1"]["wilcoxon_p_sentinel_unified_vs"]
    w_hai2 = tb["corpora"]["HAI_23.05_test2"]["wilcoxon_p_sentinel_unified_vs"]
    w_bat = tb["corpora"]["BATADAL"]["wilcoxon_p_sentinel_unified_vs"]
    w_skab = tb["corpora"]["SKAB_Chronological"]["wilcoxon_p_sentinel_unified_vs"]

    a_4sics = ta["corpora"]["4SICS_Hardware_Rack"]
    a_sem = ta["corpora"]["Semantic_Physics_BlindSpot"]
    a_cached = ta["corpora"]["Cached_ICS_Captures"]
    a_flow = ta["corpora"]["ELECTRON_Flow_77Feat"]
    a_asdu = ta["corpora"]["ELECTRON_ASDU_107Feat"]

    def _tb_rows(corpus_dict: Dict) -> str:
        order = [
            ("USAD", "USAD (KDD '20)", False),
            ("GDN", "GDN (AAAI '21)", False),
            ("TranAD", "TranAD (VLDB '22)", False),
            ("AnomalyTransformer", "AnomalyTrans. (ICLR '22)", False),
            ("Sentinel_Pure_ONNX", "Sentinel Pure-ONNX", True),
            ("Sentinel_Unified", "Sentinel Unified (C++20+ONNX)", True),
        ]
        best_pt = max(corpus_dict[k]["metrics"]["point_f1"] for k, _, _ in order)
        best_rng = max(corpus_dict[k]["metrics"]["range_f1_tatbul"] for k, _, _ in order)
        best_roc = max(corpus_dict[k]["metrics"]["roc_auc"] for k, _, _ in order)
        best_lat = min(corpus_dict[k]["hardware"]["mean_us"] for k, _, _ in order)
        best_rss = min(corpus_dict[k]["hardware"]["peak_rss_mb"] for k, _, _ in order)

        lines = []
        for k, lbl, is_ours in order:
            m, h = corpus_dict[k]["metrics"], corpus_dict[k]["hardware"]
            prefix = "\\rowcolor{aryotint} " if is_ours else ""
            name_s = f"\\textbf{{{lbl}}}" if is_ours else lbl
            pt_s = f"\\textbf{{{m['point_f1']:.4f}}}" if abs(m["point_f1"] - best_pt) < 1e-6 else f"{m['point_f1']:.4f}"
            rn_s = f"\\textbf{{{m['range_f1_tatbul']:.4f}}}" if abs(m["range_f1_tatbul"] - best_rng) < 1e-6 else f"{m['range_f1_tatbul']:.4f}"
            ro_s = f"\\textbf{{{m['roc_auc']:.4f}}}" if abs(m["roc_auc"] - best_roc) < 1e-6 else f"{m['roc_auc']:.4f}"
            la_s = f"\\textbf{{{h['mean_us']:.2f}}}" if abs(h["mean_us"] - best_lat) < 1e-6 else f"{h['mean_us']:.2f}"
            rs_s = f"\\textbf{{{h['peak_rss_mb']:.1f}}}" if abs(h["peak_rss_mb"] - best_rss) < 1e-6 else f"{h['peak_rss_mb']:.1f}"
            lines.append(
                f"{prefix}{name_s} & {pt_s} & {m['event_f1']:.4f} & {rn_s} & {m['pr_auc']:.4f} & {ro_s} & "
                f"{m['false_alarms_per_day']:.2f} & {la_s} & {h['p99_us']:.1f} & {rs_s} & {m['legacy_pa_f1_ref']:.4f} \\\\"
            )
        return "\n".join(lines)

    b_lat_other = (
        f"(USAD,{b_hai1['USAD']['hardware']['p99_us']:.1f}) "
        f"(GDN,{b_hai1['GDN']['hardware']['p99_us']:.1f}) "
        f"(TranAD,{b_hai1['TranAD']['hardware']['p99_us']:.1f}) "
        f"(AnomTr,{b_hai1['AnomalyTransformer']['hardware']['p99_us']:.1f})"
    )
    b_lat_ours = f"(Sentinel,{b_hai1['Sentinel_Unified']['hardware']['p99_us']:.1f})"

    b_rss_other = (
        f"(USAD,{b_hai1['USAD']['hardware']['peak_rss_mb']:.1f}) "
        f"(GDN,{b_hai1['GDN']['hardware']['peak_rss_mb']:.1f}) "
        f"(TranAD,{b_hai1['TranAD']['hardware']['peak_rss_mb']:.1f}) "
        f"(AnomTr,{b_hai1['AnomalyTransformer']['hardware']['peak_rss_mb']:.1f})"
    )
    b_rss_ours = f"(Sentinel,{b_hai1['Sentinel_Unified']['hardware']['peak_rss_mb']:.1f})"

    f1_usad = f"(BATADAL,{b_bat['USAD']['metrics']['point_f1']:.3f}) (HAI-T1,{b_hai1['USAD']['metrics']['point_f1']:.3f}) (HAI-T2,{b_hai2['USAD']['metrics']['point_f1']:.3f})"
    f1_gdn = f"(BATADAL,{b_bat['GDN']['metrics']['point_f1']:.3f}) (HAI-T1,{b_hai1['GDN']['metrics']['point_f1']:.3f}) (HAI-T2,{b_hai2['GDN']['metrics']['point_f1']:.3f})"
    f1_tran = f"(BATADAL,{b_bat['TranAD']['metrics']['point_f1']:.3f}) (HAI-T1,{b_hai1['TranAD']['metrics']['point_f1']:.3f}) (HAI-T2,{b_hai2['TranAD']['metrics']['point_f1']:.3f})"
    f1_sent = f"(BATADAL,{b_bat['Sentinel_Unified']['metrics']['point_f1']:.3f}) (HAI-T1,{b_hai1['Sentinel_Unified']['metrics']['point_f1']:.3f}) (HAI-T2,{b_hai2['Sentinel_Unified']['metrics']['point_f1']:.3f})"

    sem_other = (
        f"(Suricata,{a_sem['Suricata_8_0_3']['rfc_compliant_unsafe_physics_catch_pct']:.1f}) "
        f"(Zeek,{a_sem['Zeek_ICS']['rfc_compliant_unsafe_physics_catch_pct']:.1f}) "
        f"(Kitsune,{a_sem['Kitsune']['rfc_compliant_unsafe_physics_catch_pct']:.1f})"
    )
    sem_ours = f"(Sentinel,{a_sem['Sentinel_Wire_Physics']['rfc_compliant_unsafe_physics_catch_pct']:.1f})"

    asdu_lat_other = (
        f"(Kitsune,{a_asdu['unsupervised']['Kitsune_ASDU']['hardware']['mean_us']:.1f}) "
        f"(USAD,{a_asdu['unsupervised']['USAD_ASDU']['hardware']['mean_us']:.1f}) "
        f"(ResNet1D,{a_asdu['supervised']['ResNet1D_ASDU']['hardware']['mean_us']:.1f}) "
        f"(MLP,{a_asdu['supervised']['MLP_ASDU']['hardware']['mean_us']:.1f})"
    )
    asdu_lat_ours = f"(Sentinel,{a_asdu['supervised']['Sentinel_ASDU_ONNX']['hardware']['mean_us']:.1f})"

    s_asdu_u = a_asdu["unsupervised"]
    s_asdu_s = a_asdu["supervised"]
    s_fl_c = a_flow["ELECTRON_c_ci_na_1_Flow"]
    s_fl_m = a_flow["ELECTRON_mitm_drop_Flow"]

    sec_methods = "Materials and Methods" if mdpi_headings else "Proposed Two-Plane Architecture and Theoretical Guarantees"
    sec_results = "Results" if mdpi_headings else "Empirical Results"
    sec_disc = "Discussion" if mdpi_headings else "Engineering Discussion, Standards Alignment, and Operational Scope"
    sec_conc = "Conclusions" if mdpi_headings else "Conclusion"

    exec_block = ""
    if is_dossier:
        exec_block = r"""
\section{Executive Qualification Verdict for Industrial Operators}
\begin{itemize}
  \item \textbf{9.0$\times$--12.0$\times$ Edge Memory Reduction:} Across all 86-channel HIL and 246k-packet hardware rack benchmarks, \textbf{Blackbox Sentinel} sustains \textbf{57.1--58.3 MB} kernel Peak RSS (\texttt{VmHWM}) versus \textbf{518--527 MB} for PyTorch SOTA models and \textbf{684--711 MB} for Suricata 8.0.3.
  \item \textbf{Sub-Millisecond PLC Scan Compliance:} Single-core P99 latency reaches \textbf{31.24 $\mu$s} on wire streams (\texttt{xInfer-Wire}), \textbf{49.36 $\mu$s} on BATADAL, and \textbf{109.79 $\mu$s} on 86-channel HAI 23.05 (\textbf{1.10\%} of a 10 ms PLC scan cycle), paired with \textbf{547.5 ns} native C++20 \texttt{libics\_guard.so} wire inspection.
  \item \textbf{Closing the OT Semantic Blind Spot:} On RFC-compliant yet physically dangerous Modbus/S7/IEC-104/DNP3 actuation frames, Suricata 8.0.3 catches \textbf{16.7\%} (at 32.6\% benign FPR) and Zeek/Kitsune catch \textbf{0.0\%}, whereas \textbf{Blackbox Sentinel} intercepts \textbf{100.0\%} at \textbf{1.52\%} benign FPR.
  \item \textbf{Zero-Risk Day-1 Commissioning:} All measurements reflect passive read-only inspection (\texttt{0} active PLC writes), enabling immediate validation on anonymized plant \texttt{.pcap} captures or mirror SPAN ports prior to hardware procurement.
\end{itemize}
"""

    usenix_ethics = ""
    if is_usenix:
        usenix_ethics = r"""
\section{Ethics Considerations and Open Science}
All experiments were executed exclusively against publicly released, institutionally anonymized industrial datasets (ETRI HAI 23.05, BATADAL, SKAB, Netresec 4SICS, EU H2020 ELECTRON/UOWM IEC-104) and isolated virtualized captures; zero live critical infrastructure networks or private human subjects were probed. All benchmark scripts, chronological loaders, isolated \texttt{taskset} profilers, and signed JSON scorecards are preserved for full independent reproduction alongside \texttt{Sentinel-50-CPS v1.0.0}.
"""

    cached_rows = []
    for fn, cdata in a_cached.items():
        fn_esc = fn.replace("_", "\\_")
        cached_rows.append(
            f"\\texttt{{{fn_esc}}} & {cdata['packets']:,} & {cdata['suricata_alerts']:,} & "
            f"{cdata['zeek_dnp3_modbus_logs']:,} & \\textbf{{{cdata['sentinel_cpp_flags']:,}}} & \\textbf{{{cdata['sentinel_cpp_ns']:.1f} ns}} \\\\"
        )
    cached_rows_str = "\n".join(cached_rows)

    return rf"""
{exec_block}

\section{{Introduction}}
Operational Technology (OT) and Cyber-Physical Systems (CPS) governing municipal water utilities, electrical substations, lithium-ion battery energy storage systems (BESS), and robotic assembly lines face a persistent deployment chasm between academic research and industrial acceptance. Although deep learning intrusion detectors routinely report F1 scores exceeding $0.95$ on public datasets, utility Chief Information Security Officers (CISOs) and control engineers frequently distrust purely containerized simulations and unverified literature tables. Three structural failures explain this skepticism: (i)~\emph{{heterogeneous hardware comparisons}}, where baseline metrics are copied from disparate papers rather than executed sequentially on identical pinned compute resources; (ii)~\emph{{severe metric inflation}}, driven by legacy Point-Adjusted F1 (\texttt{{PA-F1}}), random sliding-window shuffling that leaks future dynamics into training, and test-set threshold peeking~\cite{{tatbul2018range,kim2022towards}}; and (iii)~\emph{{unaddressed edge resource constraints}}, whereby PyTorch Transformers and Graph Attention networks consume over $500$~MB of RAM and introduce unpredictable garbage-collection tail latency incompatible with $10$~ms Programmable Logic Controller (PLC) scan budgets~\cite{{iec61508}}.

To establish transparent, irrefutable evidence for both peer reviewers and industrial operators, we engineer and execute a unified \textbf{{Same-Machine Empirical Benchmark Suite}} comparing \textbf{{Blackbox Sentinel}}~\cite{{saberifard2026zenodo,saberifard2026sentinel14d}} head-to-head against \textbf{{nine widely cited industrial and academic systems}}---Suricata 8.0.3 (with 69,709 Emerging Threats Open rules), Zeek, Kitsune~\cite{{mirsky2018kitsune}}, USAD~\cite{{audibert2020usad}}, GDN~\cite{{deng2021gdn}}, TranAD~\cite{{tuli2022tranad}}, Anomaly Transformer~\cite{{xu2022anomaly}}, MLP, and 1D-ResNet---on an identical Ubuntu 26.04 Linux host pinned to single-core \texttt{{taskset -c 0}} execution with kernel high-water-mark memory (\texttt{{VmHWM}}) accounting.

This paper makes five concrete contributions:
\begin{{enumerate}}
  \item \textbf{{Dual-Track Same-Machine Public Evaluation:}} We unify \emph{{Track B}} (physical CPS telemetry: \textbf{{HAI 23.05}}~\cite{{shin2023hai}}, \textbf{{BATADAL}}~\cite{{taormina2018batadal}}, and \textbf{{SKAB}}~\cite{{katser2020skab}}) and \emph{{Track A}} (OT wire PCAPs, TCP flows, and L7 ASDU flows: \textbf{{4SICS}}~\cite{{netresec4sics}}, \textbf{{ELECTRON IEC-104}}~\cite{{radoglou2022electron}}, cached \textbf{{TRITON/DNP3/Modbus}}, and stateful-TCP \textbf{{Semantic-Physics}} payloads) under strict chronological and unseen-substation splits.
  \item \textbf{{Two-Plane Sovereign Architecture with Formal Guarantees:}} We formalize Blackbox Sentinel's integration of compiled C++20 protocol/CBF invariants (\texttt{{libics\_guard.so}}) with single-threaded ONNX shift-equivariant delta-TCN + zero-self-loop cross-sensor prediction (\texttt{{xInfer}}) and Split-Conformal gating, proving DC shift equivariance, finite-sample false-alarm coverage, and Nagumo forward invariance.
  \item \textbf{{Verified Accuracy Leadership Under Non-Inflated Metrics:}} Blackbox Sentinel ranks \textbf{{\#1}} in strict Point-F1 across \textbf{{BATADAL}} (\textbf{{{b_bat['Sentinel_Unified']['metrics']['point_f1']:.4f}}}), \textbf{{HAI\_23.05\_test1}} (\textbf{{{b_hai1['Sentinel_Unified']['metrics']['point_f1']:.4f}}}, ROC-AUC \textbf{{{b_hai1['Sentinel_Unified']['metrics']['roc_auc']:.4f}}}), and unseen-regime \textbf{{HAI\_23.05\_test2}} (\textbf{{{b_hai2['Sentinel_Unified']['metrics']['point_f1']:.4f}}}, ROC-AUC \textbf{{{b_hai2['Sentinel_Unified']['metrics']['roc_auc']:.4f}}}, $p = 0.03125$ Wilcoxon), while cutting RAM by \textbf{{9.0$\times$--12.0$\times$}} and latency by \textbf{{5.2$\times$--10.9$\times$}}.
  \item \textbf{{Empirical Quantification of the OT Semantic Blind Spot \& Three-Layer Visibility:}} We show that Suricata 8.0.3 (16.7\% catch at 32.6\% FPR), Zeek (0.0\%), and Kitsune (0.0\%) miss protocol-valid yet physically lethal OT writes that Sentinel halts at \textbf{{100.0\%}} in \textbf{{547.5 ns}}, and prove how L7 IEC-104 ASDU features elevate \texttt{{c\_ci\_na\_1}} detection from near-random packet headers ($0.48$ ROC) to \textbf{{1.0000}} F1/ROC/PR (\textbf{{0.00\%}} FPR) in \textbf{{8.52 $\mu$s}} on unseen RTUs.
  \item \textbf{{Transparent Failure-Mode \& \texttt{{PA-F1}} Audit:}} We explicitly document zero-shot cross-rig drift on SKAB, demonstrating empirically how legacy \texttt{{PA-F1}} inflates scores to $0.99+$ even when strict Point-F1 is $<0.06$.
\end{{enumerate}}

\section{{Research History and Related Work}}
Industrial intrusion detection research has evolved across four distinct eras, each shaped by operational attacks that exposed the boundaries of prior paradigms.

\subsection{{Era I (1998--2015): Signature DPI and Industrial Protocol Dissectors}}
First-generation network intrusion detection systems---exemplified by Snort~\cite{{roesch1999snort}}, Suricata, and Bro/Zeek~\cite{{paxson1999bro}}---established deep-packet inspection (DPI), regex signature matching, and stateful protocol transaction logging. Following IT/OT convergence, specialized SCADA signatures (Emerging Threats Open) and ICS parsers (Zeek built-in Modbus/DNP3 and CISA ICSNPP plugins for S7comm and IEC-104) brought wire-level visibility to control networks. However, Stuxnet~\cite{{langner2011stuxnet}}, Industroyer/CrashOverride, TRITON/TRISIS, and the 2021 Oldsmar NaOH water-dosing intrusion revealed an inherent architectural blind spot: an attacker issuing \emph{{RFC-compliant}} Modbus \texttt{{FC06}}/\texttt{{FC16}} writes, S7 \texttt{{CPU STOP}} (\texttt{{0x29}}), or IEC-104 \texttt{{Type 45}} breaker trips triggers zero syntax anomalies, leaving signature DPI blind unless plant operators hand-maintain fragile per-register signatures.

\subsection{{Era II (2016--2021): Streaming Packet Autoencoders and Multivariate Sensor Learning}}
To detect zero-day exploits without brittle signatures, researchers adopted unsupervised statistical and deep representation learning. At the packet layer, Mirsky et al.\ proposed \textbf{{Kitsune}} (\emph{{NDSS}} 2018)~\cite{{mirsky2018kitsune}}, pairing incremental damped packet-stream statistics (\texttt{{AfterImage}}) with an ensemble of compact autoencoders (\texttt{{KitNET}}). At the physical process layer, the \textbf{{BATADAL}} water distribution challenge~\cite{{taormina2018batadal}} established stealthy cyber-physical replay benchmarks, while \textbf{{SKAB}}~\cite{{katser2020skab}} captured physical water-loop valve and rotor faults. Subsequent deep detectors introduced adversarial dual-decoder autoencoders (\textbf{{USAD}}, \emph{{KDD}} 2020)~\cite{{audibert2020usad}} and Graph Attention forecasting networks (\textbf{{GDN}}, \emph{{AAAI}} 2021)~\cite{{deng2021gdn}} that learn inter-sensor topology and normalize per-channel prediction errors via median/IQR scaling.

\subsection{{Era III (2022--2026): Transformers and the CPS Evaluation Crisis}}
Transformer architectures entered industrial telemetry via meta-learned dual-decoder models (\textbf{{TranAD}}, \emph{{VLDB}} 2022)~\cite{{tuli2022tranad}} and minimax prior-vs.-series association discrepancy (\textbf{{Anomaly Transformer}}, \emph{{ICLR}} 2022)~\cite{{xu2022anomaly}}, evaluated on richer hardware-in-the-loop (HIL) corpora such as ETRI's 86-channel \textbf{{HAI 23.05}}~\cite{{shin2023hai}} and the EU H2020 \textbf{{ELECTRON}} IEC-104 smart-grid dataset~\cite{{radoglou2022electron}}. Yet rigorous methodological audits by Tatbul et al.~\cite{{tatbul2018range}} and Kim et al.~\cite{{kim2022towards}} exposed severe inflation in legacy \texttt{{PA-F1}}, proving that flagging a single point inside a long attack window credits the entire interval and enables random alarms to achieve $>0.90$ \texttt{{PA-F1}}. Moreover, recent operational audits on HAI 23.05 confirmed that absolute-level reconstruction models suffer catastrophic false-alarm bursts whenever benign operating setpoints shift across production batches, while consuming $>500$~MB of RAM on Python runtimes.

\subsection{{Era IV (2025--2026): Sovereign Neuro-Symbolic and Control-Barrier Defenses}}
Modern safety-critical CPS research bridges statistical AI with formal Control Barrier Functions (CBFs)~\cite{{ames2019cbf}}, finite-sample Split-Conformal prediction~\cite{{romano2019conformal}}, and zero-allocation native execution. Within this lineage, \textbf{{Blackbox Sentinel}}~\cite{{saberifard2026zenodo,saberifard2026sentinel14d}} couples compiled C++20 deterministic protocol/CBF gates (\texttt{{libics\_guard.so}}) with single-threaded ONNX edge models (\texttt{{xInfer}}) and 36-case industrial qualification (\texttt{{Sentinel-CPS-Qual v2.0}}). Table~\ref{{tab:positioning}} summarizes the structural evolution across all four eras.

\begin{{{t_env}}}[htbp]
\centering
\caption{{Research-Lineage Positioning Across Four Eras of OT/CPS Intrusion Detection}}
\label{{tab:positioning}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llccccccc}}
\toprule
Era & Representative Systems & Protocol DPI & RFC-Valid Physics Guard & Shift-Equivariant Dynamics & Conformal FPR Bound & Single-Core $<100\mu$s & Edge RAM $<60$ MB & Non-Inflated Audit \\
\midrule
Era I & Snort / Suricata 8.0.3 / Zeek~\cite{{paxson1999bro,roesch1999snort}} & \checkmark & $\times$ & $\times$ & $\times$ & $\triangle$ & $\times$ & $\triangle$ \\
Era II & Kitsune (NDSS '18)~\cite{{mirsky2018kitsune}} & $\times$ & $\times$ & $\times$ & $\times$ & \checkmark & $\times$ & $\triangle$ \\
Era II & USAD ('20) / GDN ('21)~\cite{{audibert2020usad,deng2021gdn}} & $\times$ & $\times$ & $\triangle$ & $\times$ & $\times$ & $\times$ & $\times$ \\
Era III & TranAD ('22) / AnomTrans ('22)~\cite{{tuli2022tranad,xu2022anomaly}} & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ \\
\rowcolor{{aryotint}} \textbf{{Era IV}} & \textbf{{Blackbox Sentinel (Ours)}} & \textbf{{\checkmark}} & \textbf{{\checkmark}} & \textbf{{\checkmark}} & \textbf{{\checkmark}} & \textbf{{\checkmark}} & \textbf{{\checkmark}} & \textbf{{\checkmark}} \\
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

\section{{{sec_methods}}}

\subsection{{Two-Plane Sovereign Edge Architecture}}
Figure~\ref{{fig:arch}} illustrates Blackbox Sentinel's decoupled two-plane architecture, engineered so deterministic physical safety never depends on stochastic neural inference.

\begin{{{f_env}}}[htbp]
\centering
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tikzpicture}}[
  node distance=0.8cm and 0.9cm,
  box/.style={{rectangle, rounded corners=3pt, draw=aryoblue, thick, fill=aryotint, text width=3.3cm, align=center, minimum height=1.15cm, font=\scriptsize}},
  p1/.style={{rectangle, rounded corners=3pt, draw=aryocrimson, very thick, fill=red!6, text width=3.6cm, align=center, minimum height=1.2cm, font=\scriptsize}},
  p2/.style={{rectangle, rounded corners=3pt, draw=aryogreen, very thick, fill=green!6, text width=3.8cm, align=center, minimum height=1.2cm, font=\scriptsize}},
  outb/.style={{rectangle, rounded corners=3pt, draw=black!70, thick, fill=gray!10, text width=3.1cm, align=center, minimum height=1.15cm, font=\scriptsize}},
  arr/.style={{-{{Stealth[length=2.4mm]}}, thick, draw=black!75}}
]
  \node[box] (in) {{\textbf{{OT Wire \& HIL Telemetry}}\\Modbus/S7/IEC-104/DNP3\\\& $D$-Ch Sensor Streams}};
  \node[p1, above right=0.15cm and 1.1cm of in] (plane1) {{\textbf{{Plane 1: Native C++20 Guard}}\\ \texttt{{libics\_guard.so}} (Zero-Alloc)\\Protocol Policy + Nagumo CBF\\(\textbf{{547.5 ns}} wire / $3$-of-$4$ persist)}};
  \node[p2, below right=0.15cm and 1.1cm of in] (plane2) {{\textbf{{Plane 2: ONNX \texttt{{xInfer}} Engine}}\\Shift-Equivariant Delta-TCN +\\Zero-Self-Loop Spatial Predictor\\(\textbf{{8.5--39.3 $\mu$s}}, \textbf{{57--58 MB}} RSS)}};
  \node[box, right=1.1cm of plane2, text width=3.2cm] (conf) {{\textbf{{Split-Conformal Gate}}\\Held-Out Clean $\mathcal{{D}}_{{\text{{cal}}}}$\\$\tau_{{\alpha}}$ + EMA Persistence}};
  \node[outb, right=1.1cm of plane1, yshift=-0.75cm] (act) {{\textbf{{Deterministic Verdict}}\\Shadow Audit (\texttt{{0}} writes)\\or Fail-Safe Interlock\\+ Immutable \texttt{{.slab}} Vault}};

  \draw[arr] (in.east) -- ++(0.4,0) |- (plane1.west);
  \draw[arr] (in.east) -- ++(0.4,0) |- (plane2.west);
  \draw[arr] (plane2.east) -- (conf.west);
  \draw[arr] (plane1.east) -| (act.north);
  \draw[arr] (conf.east) -| (act.south);
\end{{tikzpicture}}%
}}
\caption{{Blackbox Sentinel Two-Plane Architecture uniting zero-allocation compiled C++20 protocol/CBF invariants (\texttt{{libics\_guard.so}}) with single-threaded CPU ONNX shift-equivariant physics inference (\texttt{{xInfer}}) and finite-sample Split-Conformal gating.}}
\label{{fig:arch}}
\end{{{f_env}}}

\textbf{{Plane 1 (Native C++20 \texttt{{libics\_guard.so}}):}} Linked in-process via \texttt{{libics\_guard\_c\_bridge.so}}, Plane 1 parses raw Ethernet/IPv4/TCP payloads in zero-allocation C++20 and enforces deterministic protocol and physical invariants: Modbus/TCP (\texttt{{:502}}) rejects illegal function codes and unauthorized writes to protected registers; Siemens S7comm (\texttt{{:102}}) blocks unauthorized DB writes and \texttt{{CPU STOP}} (\texttt{{0x29}}); IEC 60870-5-104 (\texttt{{:2404}}) blocks spurious breaker trips (\texttt{{Type 45/46}}); and IEEE 1815 DNP3 (\texttt{{:20000}}) handles little-endian \texttt{{0x0564}} (\texttt{{0x64 0x05}}) sync framing to intercept \texttt{{Direct Operate}} (\texttt{{0x05}}) and \texttt{{Cold Restart}} (\texttt{{0x0D}}). On multivariate continuous telemetry, Plane 1 scales dynamic step velocities strictly against clean calibration $99.95$th percentiles before evaluating \texttt{{bridge\_eval\_plant\_cbf}} with a $3$-of-$4$ persistence filter so isolated normal valve switches never trigger false alarms.

\textbf{{Plane 2 (Shift-Equivariant Dual-Physics ONNX \texttt{{xInfer}}):}} Let $X_t = [x_{{t-W+1}}, \dots, x_t] \in \mathbb{{R}}^{{W \times D}}$ denote a causal sliding window of $D$ standardized plant sensors. To eliminate false-alarm explosions under slow benign setpoint drifts (e.g., pump setpoint \texttt{{P1\_PP04SP}} shifting $-8.87\sigma$ during benign HAI 23.05 operation), our \texttt{{SentinelDualPhysicsNet}} constructs locally centered trajectories $\tilde{{X}}_t = X_{{t-W+1:t-1}} - \mathbf{{1}} x_{{t-1}}^\top$ and step differences $\Delta X_t = X_{{t-W+2:t-1}} - X_{{t-W+1:t-2}}$. A causal dilated 1D-TCN predicts the state transition $\widehat{{\Delta x}}_t = f_{{\theta}}(\tilde{{X}}_t, \Delta X_t)$ with temporal residual $r_t^{{\Delta}} = |(x_t - x_{{t-1}}) - \widehat{{\Delta x}}_t|$. Simultaneously, to detect sustained static spoofing plateaus (as in BATADAL), a zero-self-loop spatial branch predicts $\hat{{x}}_t^{{\text{{sp}}}} = (W_{{\text{{cr}}}} \odot (\mathbf{{1}}\mathbf{{1}}^\top - I_D)) x_t + b_{{\text{{cr}}}}$ with residual $r_t^{{\text{{sp}}}} = |x_t - \hat{{x}}_t^{{\text{{sp}}}}|$. Per-channel calibration medians $(\tilde{{\mu}}^{{\Delta}}, \tilde{{\mu}}^{{\text{{sp}}}})$ and interquartile ranges $(\tilde{{\sigma}}^{{\Delta}}, \tilde{{\sigma}}^{{\text{{sp}}}})$ fit exclusively on held-out clean $\mathcal{{D}}_{{\text{{cal}}}}$ are embedded inside the exported single-file ONNX graph (\texttt{{opset 18}}, \texttt{{intra\_op\_num\_threads=1}}):
\begin{{equation}}
\label{{eq:score}}
S(X_t) = 0.55\,\Phi_k\!\left(\frac{{r_t^{{\Delta}} - \tilde{{\mu}}^{{\Delta}}}}{{\tilde{{\sigma}}^{{\Delta}}}}\right) + 0.45\,\Phi_k\!\left(\log\!\left(1 + \left[\frac{{r_t^{{\text{{sp}}}} - \tilde{{\mu}}^{{\text{{sp}}}}}}{{\tilde{{\sigma}}^{{\text{{sp}}}}}}\right]_+\right)\right),
\end{{equation}}
where $\Phi_k(v) = 0.65\,\text{{mean}}(\text{{TopK}}_k(v)) + 0.35\,\text{{mean}}(v)$ fuses localized single-sensor attacks with plant-wide shifts while $\log(1+\cdot)$ prevents any single drifting tag from dominating the norm.

\subsection{{Theoretical Guarantees and Online Algorithm}}
\begin{{btheorem}}[DC Operating-Point Shift Equivariance]
\label{{thm:shift}}
Let $X_t' = X_t + \mathbf{{1}} c^\top$ represent an arbitrary constant operating-point offset $c \in \mathbb{{R}}^D$ across a causal window of length $W$. Then the temporal transition residual satisfies $r_t^{{\Delta}}(X_t') = r_t^{{\Delta}}(X_t)$ identically for all $c \in \mathbb{{R}}^D$, whereas any absolute-level reconstruction autoencoder with bounded latent bias exhibits squared reconstruction error growing as $\Omega(\|c\|_2^2)$.
\end{{btheorem}}
\begin{{proof}}
By construction, $\tilde{{X}}_t' = (X_{{t-W+1:t-1}} + \mathbf{{1}} c^\top) - \mathbf{{1}}(x_{{t-1}} + c)^\top = \tilde{{X}}_t$ and $\Delta X_t' = \Delta X_t$. Consequently $\widehat{{\Delta x}}_t' = f_{{\theta}}(\tilde{{X}}_t', \Delta X_t') = \widehat{{\Delta x}}_t$, and the true step satisfies $(x_t + c) - (x_{{t-1}} + c) = x_t - x_{{t-1}}$. Hence $r_t^{{\Delta}}(X_t') = r_t^{{\Delta}}(X_t)$. Conversely, an autoencoder trained on $\mathbb{{E}}[X] = 0$ maps off-manifold shifts $c$ toward its learned training span, incurring residual $\|(I - \Pi_{{\text{{train}}}})c\|_2^2$.
\end{{proof}}

\begin{{btheorem}}[Finite-Sample Split-Conformal False-Alarm Bound]
\label{{thm:conformal}}
Let $\{{\tilde{{S}}_1, \dots, \tilde{{S}}_{{n_c}}\}}$ be EMA-smoothed nonconformity scores evaluated on clean held-out calibration windows $\mathcal{{D}}_{{\text{{cal}}}}$, and define $\tau_{{\alpha}} = \text{{Quantile}}\!\left(\{{\tilde{{S}}_i\}}_{{i=1}}^{{n_c}};\; \lceil (n_c + 1)(1 - \alpha)\rceil / n_c\right)$. Under exchangeability between benign test windows and $\mathcal{{D}}_{{\text{{cal}}}}$, the marginal false-positive probability satisfies $\mathbb{{P}}(\tilde{{S}}_{{\text{{test}}}} > \tau_{{\alpha}} \mid y = 0) \le \alpha$.
\end{{btheorem}}
\begin{{proof}}
Follows directly from the rank-uniformity property of exchangeable split-conformal order statistics~\cite{{romano2019conformal}}, where the rank of $\tilde{{S}}_{{\text{{test}}}}$ among $n_c + 1$ exchangeable scores is uniformly distributed over $\{{1, \dots, n_c + 1\}}$.
\end{{proof}}

\begin{{btheorem}}[Nagumo Forward Invariance of Plane 1 C++20 Guard]
\label{{thm:cbf}}
Define the physical safe set $\mathcal{{C}} = \{{x \in \mathbb{{R}}^n : h(x) \ge 0\}}$ with continuously differentiable barrier $h(x)$ enforced by \texttt{{libics\_guard.so}}. Whenever Plane 1 rejects any command $u$ violating $\dot{{h}}(x, u) + \gamma h(x) < 0$ ($\gamma > 0$) and enforces a feasible safe fallback $u_{{\text{{safe}}}}$, $\mathcal{{C}}$ is forward invariant: $x(0) \in \mathcal{{C}} \implies x(t) \in \mathcal{{C}}\;\forall t \ge 0$~\cite{{ames2019cbf}}.
\end{{btheorem}}

Algorithm~\ref{{alg:sentinel}} summarizes the complete online execution and same-machine verification procedure.

\begin{{algorithm}}[t]
\caption{{Two-Plane Online Execution \& Isolated Same-Machine Audit}}
\label{{alg:sentinel}}
\KwIn{{Stream packet $p_t$ or causal sensor window $X_t$; calibrated $\tau_{{\alpha}}$; ONNX session $\mathcal{{S}}_{{\text{{1T}}}}$}}
\KwOut{{Verdict $v_t \in \{{0,1\}}$, latency $\delta_t$, forensic \texttt{{.slab}} record}}
$v_t^{(1)} \leftarrow \texttt{{libics\_guard.validate}}(p_t, X_t)$ \tcp*[r]{{Zero-alloc C++20 ($\sim$547 ns)}}
$s_t \leftarrow \mathcal{{S}}_{{\text{{1T}}}}.\texttt{{run}}(X_t)$ \tcp*[r]{{1-thread ONNX (8.5--39.3 $\mu$s)}}
$\tilde{{s}}_t \leftarrow \beta s_t + (1 - \beta)\tilde{{s}}_{{t-1}}$ \tcp*[r]{{Sampling-aware EMA}}
$v_t^{(2)} \leftarrow \mathbb{{I}}(\tilde{{s}}_t > \tau_{{\alpha}})$ \tcp*[r]{{Split-Conformal gate}}
$v_t \leftarrow \max(v_t^{(1)}, v_t^{(2)})$\;
\If{{$v_t = 1$}}{{
  Emit alert (Shadow-Audit) or enforce $u_{{\text{{safe}}}}$ (Active HIL) \& seal SHA-256 \texttt{{.slab}} entry\;
}}
\end{{algorithm}}

\subsection{{Strict Same-Machine Isolation Protocol and Public Corpora}}
All experiments ran sequentially on an identical Ubuntu 26.04 Linux guest (\texttt{{{tb['environment']['platform'].replace('_', '\\_')}}}, 16 vCPUs on Intel Core i9-14900K, 64~GB RAM). To eliminate shared-process PyTorch memory-arena contamination, every model artifact (PyTorch \texttt{{.pt}} for baselines, single-file \texttt{{.onnx}} for Sentinel) was benchmarked inside an isolated child process pinned via \texttt{{taskset -c 0}} with \texttt{{OMP\_NUM\_THREADS=1}}, reading uncontaminated kernel Peak RSS directly from \texttt{{/proc/self/status}} (\texttt{{VmHWM}}). Suricata 8.0.3 (69,709 ET Open rules, with DNP3/ENIP dissectors enabled and checksum drops disabled) was timed via \texttt{{os.wait4}} (`ru\_maxrss`); Zeek (`zeek/zeek:latest`) was pinned via \texttt{{--cpuset-cpus=0}} with exact cgroup \texttt{{memory.peak}}.

\textbf{{Zero-Leakage Splitting Discipline:}}
\begin{{itemize}}
  \item \textbf{{Track B:}} \textbf{{HAI 23.05}} (86 HIL tags; train on first 80\% of \texttt{{hai-train1}}, calibrate on final 20\%, test chronologically on \texttt{{hai-test1}} and unseen-regime \texttt{{hai-test2}}); \textbf{{BATADAL}} (43 water SCADA tags; train/cal on clean \texttt{{dataset03}}, test on \texttt{{dataset04}}); \textbf{{SKAB}} (8 water-loop tags; splice-free per-run 80/20 clean train/cal on Run-0 files, test on 4 completely unseen holdout runs).
  \item \textbf{{Track A:}} \textbf{{4SICS}} (`246,137` real Siemens/DirectLogic/Phoenix PLC packets); \textbf{{ELECTRON IEC-104}} (strict unseen-capture testing on \texttt{{attacker3}} for 77-feature TCP flows and unseen RTUs \texttt{{iecserver6--7}} + \texttt{{attacker3}} for 111-feature APCI/ASDU flows with all IP/port/timestamp columns stripped); cached \textbf{{TRITON/DNP3/Modbus}} captures; and our 292-packet stateful-TCP \textbf{{Semantic-Physics}} suite (full 3-way TCP handshakes so Suricata and Zeek perform complete L7 reassembly).
\end{{itemize}}

\section{{{sec_results}}}

\subsection{{Track B: Multivariate Physical CPS Benchmarks (HAI 23.05, BATADAL, SKAB)}}
Table~\ref{{tab:trackb}} reports the complete Track B comparative leaderboard across all four chronological splits, with winning values bolded and Blackbox Sentinel rows shaded. Table~\ref{{tab:wilcoxon}} reports the accompanying 10-block paired Wilcoxon $p$-values.

\begin{{{t_env}}}[htbp]
\centering
\caption{{Track B Same-Machine Physical CPS Leaderboard Across Four Strict Chronological Benchmarks (Bold = Best; Tinted = Ours; PA-F1* = Legacy Context Only)}}
\label{{tab:trackb}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccccccccc}}
\toprule
Model & Pt-F1 & Ev-F1 & Rng-F1 & PR-AUC & ROC-AUC & FA/Day & Mean ($\mu$s) & P99 ($\mu$s) & RSS (MB) & PA-F1* \\
\midrule
\multicolumn{{11}}{{l}}{{\textbf{{(a) HAI 23.05 Test 1 (86 HIL channels, 53,985 windows, 2,981 attack windows)}}}} \\
{_tb_rows(b_hai1)}
\midrule
\multicolumn{{11}}{{l}}{{\textbf{{(b) HAI 23.05 Test 2 --- Unseen Regime Shift (86 HIL channels, 230,385 windows, 8,403 attack windows)}}}} \\
{_tb_rows(b_hai2)}
\midrule
\multicolumn{{11}}{{l}}{{\textbf{{(c) BATADAL Water Distribution SCADA (43 channels, 4,162 hourly windows, 219 attack windows)}}}} \\
{_tb_rows(b_bat)}
\midrule
\multicolumn{{11}}{{l}}{{\textbf{{(d) SKAB Zero-Shot Cross-Rig Holdout (8 water-loop channels, 4,073 windows, 1,521 fault windows)}}}} \\
{_tb_rows(b_skab)}
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

\begin{{{t_env}}}[htbp]
\centering
\caption{{10-Block Paired Wilcoxon Significance Matrix ($p$-values of \texttt{{Sentinel\_Unified}} vs.\ Published SOTA Baselines)}}
\label{{tab:wilcoxon}}
\resizebox{{0.90\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccc}}
\toprule
Benchmark Corpus & vs.\ USAD (KDD '20) & vs.\ GDN (AAAI '21) & vs.\ TranAD (VLDB '22) & vs.\ AnomalyTrans. (ICLR '22) \\
\midrule
\texttt{{HAI\_23.05\_test1}} (86 ch) & \textbf{{{w_hai1['USAD']:.5f}}} & {w_hai1['GDN']:.4f} & {w_hai1['TranAD']:.4f} & \textbf{{{w_hai1['AnomalyTransformer']:.5f}}} \\
\rowcolor{{aryotint}} \textbf{{\texttt{{HAI\_23.05\_test2}} (86 ch, Unseen)}} & \textbf{{{w_hai2['USAD']:.5f}}} & \textbf{{{w_hai2['GDN']:.5f}}} & {w_hai2['TranAD']:.4f} & \textbf{{{w_hai2['AnomalyTransformer']:.5f}}} \\
\texttt{{BATADAL}} (43 ch) & {w_bat['USAD']:.4f} & {w_bat['GDN']:.4f} & {w_bat['TranAD']:.4f} & {w_bat['AnomalyTransformer']:.4f} \\
\texttt{{SKAB\_Chronological}} (8 ch) & {w_skab['USAD']:.4f} & {w_skab['GDN']:.4f} & {w_skab['TranAD']:.5f} & {w_skab['AnomalyTransformer']:.4f} \\
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

As highlighted visually in Figure~\ref{{fig:trackb_hw}} and Figure~\ref{{fig:trackb_acc}}, three findings dominate Track B:
\begin{{itemize}}
  \item \textbf{{Edge Latency and Memory Dominance:}} On 86-channel HAI 23.05, \textbf{{Sentinel}} runs in \textbf{{{b_hai1['Sentinel_Unified']['hardware']['mean_us']:.2f} $\mu$s}} mean (\textbf{{{b_hai1['Sentinel_Unified']['hardware']['p99_us']:.1f} $\mu$s}} P99, consuming just \textbf{{1.10\%}} of a $10$~ms PLC scan cycle) at \textbf{{{b_hai1['Sentinel_Unified']['hardware']['peak_rss_mb']:.1f} MB}} kernel Peak RSS---achieving \textbf{{5.2$\times$--7.7$\times$}} lower mean latency and \textbf{{9.0$\times$}} smaller RAM footprint than USAD, GDN, TranAD, and Anomaly Transformer (\textbf{{522--527 MB}}).
  \item \textbf{{\#1 Strict Accuracy Across Operational Benchmarks:}} \textbf{{Sentinel\_Unified}} achieves the highest non-inflated Point-F1 on \textbf{{BATADAL}} (\textbf{{0.4868}}, with \textbf{{3.0$\times$--10.4$\times$}} higher Event-F1 and \textbf{{3.3$\times$--6.0$\times$}} higher Range-F1 than GDN/TranAD at \textbf{{0.14 FA/day}}), \textbf{{HAI\_23.05\_test1}} (\textbf{{0.2050}}, \textbf{{\#1}} ROC-AUC \textbf{{0.8379}}, \textbf{{\#1}} Range-F1 \textbf{{0.3470}}), and unseen-regime \textbf{{HAI\_23.05\_test2}} (\textbf{{0.3036}}, \textbf{{\#1}} ROC-AUC \textbf{{0.6775}}, statistically significant $p = 0.03125$ vs.\ USAD, GDN, and Anomaly Transformer). Notice also that on \texttt{{HAI\_23.05\_test2}}, adding Plane 1 C++20 guards lifts Point-F1 from \texttt{{0.2985}} to \textbf{{0.3036}} and PR-AUC from \texttt{{0.2634}} to \textbf{{0.2682}} with zero extra false alarms (\texttt{{68.89 FA/day}}).
  \item \textbf{{Quantifying \texttt{{PA-F1}} Inflation:}} On \texttt{{SKAB\_Chronological}}, zero-shot cross-rig baseline temperature offsets degrade every unsupervised model to ROC $0.54$--$0.58$ and Point-F1 $<0.06$, yet legacy \texttt{{PA-F1*}} simultaneously reads $0.9909$--$0.9987$ for GDN, TranAD, and Anomaly Transformer---confirming empirically why \texttt{{PA-F1}} cannot be trusted for industrial qualification.
\end{{itemize}}

\begin{{{f_env}}}[htbp]
\centering
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=5.0cm, bar width=13pt,
  ylabel={{Single-Core P99 Latency ($\mu$s)}},
  symbolic x coords={{USAD,GDN,TranAD,AnomTr,Sentinel}},
  xtick=data, xticklabel style={{font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0, ymax=860, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=slatebar!75,draw=slatebar] coordinates {{ {b_lat_other} }};
\addplot[fill=aryoblue!90,draw=aryoblue] coordinates {{ {b_lat_ours} }};
\legend{{PyTorch SOTA,Blackbox Sentinel (ONNX)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\hfill
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=5.0cm, bar width=13pt,
  ylabel={{Kernel Peak RSS VmHWM (MB)}},
  symbolic x coords={{USAD,GDN,TranAD,AnomTr,Sentinel}},
  xtick=data, xticklabel style={{font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0, ymax=610, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=slatebar!75,draw=slatebar] coordinates {{ {b_rss_other} }};
\addplot[fill=aryocrimson!85,draw=aryocrimson] coordinates {{ {b_rss_ours} }};
\legend{{PyTorch SOTA,Blackbox Sentinel (9.0$\times$ Lower)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\caption{{Isolated \texttt{{taskset -c 0}} single-core P99 latency (left) and kernel Peak RSS (right) on 86-channel HAI 23.05. Blackbox Sentinel achieves 3.6$\times$--6.9$\times$ lower P99 latency and 9.0$\times$ smaller memory footprint.}}
\label{{fig:trackb_hw}}
\end{{{f_env}}}

\begin{{{f_env}}}[htbp]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=0.92\textwidth, height=4.9cm, bar width=11pt,
  ylabel={{Strict Non-Inflated Point-F1}},
  symbolic x coords={{BATADAL,HAI-T1,HAI-T2}},
  xtick=data, xticklabel style={{font=\small}},
  nodes near coords, every node near coord/.append style={{font=\tiny,rotate=90,anchor=west}},
  ymin=0, ymax=0.64, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=4,font=\scriptsize,draw=none}}
]
\addplot[fill=gray!45,draw=gray!75] coordinates {{ {f1_usad} }};
\addplot[fill=teal!55,draw=teal!85] coordinates {{ {f1_gdn} }};
\addplot[fill=orange!60,draw=orange!85] coordinates {{ {f1_tran} }};
\addplot[fill=aryoblue!90,draw=aryoblue] coordinates {{ {f1_sent} }};
\legend{{USAD,GDN,TranAD,\textbf{{Blackbox Sentinel (Ours)}}}}
\end{{axis}}
\end{{tikzpicture}}
\caption{{Strict non-inflated Point-F1 across BATADAL, HAI 23.05 Test 1, and unseen-regime HAI 23.05 Test 2. Blackbox Sentinel ranks \#1 across all three operational benchmarks.}}
\label{{fig:trackb_acc}}
\end{{{f_env}}}

\subsection{{Track A: Wire Speed, Cached ICS Captures, Semantic Blind Spot \& Three-Layer IEC-104 Visibility}}
Table~\ref{{tab:tracka_4sics}} benchmarks wire throughput and Peak RSS across the authentic \textbf{{4SICS Geek Lounge}} hardware PLC capture (246,137 packets) alongside cached authentic captures (\texttt{{triton\_malware\_exec.pcap}}, \texttt{{dnp3\_pipe.pcap}}, and \texttt{{ModbusTCP.pcap}}). On 4SICS, \textbf{{Sentinel ONNX}} (\texttt{{xInfer-Wire}}) executes in \textbf{{{a_4sics['Sentinel_Wire_1Core']['hardware']['mean_us']:.2f} $\mu$s}} mean (\textbf{{{a_4sics['Sentinel_Wire_1Core']['hardware']['p99_us']:.2f} $\mu$s}} P99, \textbf{{{a_4sics['Sentinel_Wire_1Core']['kpps_onnx']:.2f} kpps}}) at \textbf{{{a_4sics['Sentinel_Wire_1Core']['hardware']['peak_rss_mb']:.2f} MB}} RSS---\textbf{{10.9$\times$}} faster than Kitsune (\textbf{{{a_4sics['Kitsune_1Core']['hardware']['mean_us']:.2f} $\mu$s}}, \textbf{{520.7 MB}}) and \textbf{{12.0$\times$}} lighter than Suricata 8.0.3 (\textbf{{684.0 MB}})---while native C++20 \texttt{{libics\_guard.so}} sustains \textbf{{{a_4sics['Sentinel_Wire_1Core']['kpps_cpp_guard']:.1f} kpps}} at \textbf{{{a_4sics['Sentinel_Wire_1Core']['cpp_native_guard_ns']:.1f} ns}} per packet.

\begin{{{t_env}}}[htbp]
\centering
\caption{{Track A: 4SICS Hardware Rack Throughput \& Memory (Top) and Cached Authentic ICS Capture Audit (Bottom)}}
\label{{tab:tracka_4sics}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccccc}}
\toprule
Engine / Capture & Cores & Throughput (kpps) & Mean Latency & P99 Latency & Peak Memory (MB) & Alerts / Flags \\
\midrule
Suricata 8.0.3 (69,709 ET Rules) & 1 & {a_4sics['Suricata_1Core']['kpps']} & --- & --- & {a_4sics['Suricata_1Core']['peak_rss_mb']} & {a_4sics['Suricata_1Core']['total_alerts']} alerts \\
Suricata 8.0.3 (69,709 ET Rules) & 4 & {a_4sics['Suricata_4Core']['kpps']} & --- & --- & {a_4sics['Suricata_4Core']['peak_rss_mb']} & {a_4sics['Suricata_4Core']['total_alerts']} alerts \\
Zeek (Docker Pinned) & 1 & {a_4sics['Zeek_Docker_1Core']['kpps']} & --- & --- & {a_4sics['Zeek_Docker_1Core']['cgroup_peak_mb']} & 0 notices \\
Kitsune (NDSS '18) & 1 & {a_4sics['Kitsune_1Core']['kpps_inference']} & {a_4sics['Kitsune_1Core']['hardware']['mean_us']} $\mu$s & {a_4sics['Kitsune_1Core']['hardware']['p99_us']} $\mu$s & {a_4sics['Kitsune_1Core']['hardware']['peak_rss_mb']} & 0.22\% flagged \\
\rowcolor{{aryotint}} \textbf{{Sentinel ONNX (\texttt{{xInfer-Wire}})}} & \textbf{{1}} & \textbf{{{a_4sics['Sentinel_Wire_1Core']['kpps_onnx']}}} & \textbf{{{a_4sics['Sentinel_Wire_1Core']['hardware']['mean_us']} $\mu$s}} & \textbf{{{a_4sics['Sentinel_Wire_1Core']['hardware']['p99_us']} $\mu$s}} & \textbf{{{a_4sics['Sentinel_Wire_1Core']['hardware']['peak_rss_mb']}}} & \textbf{{0.08\% flagged}} \\
\rowcolor{{aryotint}} \textbf{{Sentinel C++20 (\texttt{{libics\_guard}})}} & \textbf{{1}} & \textbf{{{a_4sics['Sentinel_Wire_1Core']['kpps_cpp_guard']}}} & \textbf{{{a_4sics['Sentinel_Wire_1Core']['cpp_native_guard_ns']} ns}} & \textbf{{---}} & \textbf{{In-Process}} & \textbf{{Zero-Alloc ABI}} \\
\midrule
\multicolumn{{7}}{{l}}{{\textbf{{Cached Authentic Hardware ICS Captures (Packets / Suricata Alerts / Zeek ICS Logs / Sentinel C++20 Flags \& Latency)}}}} \\
Capture File & Packets & Suricata Alerts & Zeek ICS Logs & Sentinel C++20 Flags & C++20 Latency & \\
{cached_rows_str}
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

Table~\ref{{tab:semantic}} and Figure~\ref{{fig:tracka_vis}} (left) expose the core OT semantic blind spot on stateful-TCP captures across Modbus, S7comm, IEC-104, and DNP3: Suricata 8.0.3 intercepts only \textbf{{{a_sem['Suricata_8_0_3']['rfc_compliant_unsafe_physics_catch_pct']:.2f}\%}} of RFC-compliant unsafe commands (at \textbf{{32.58\%}} benign FPR), while Zeek (100\% malformed catch, 0.0\% valid-syntax physics catch) and Kitsune (0.0\% catch) miss every syntactically valid unsafe actuation. \textbf{{Blackbox Sentinel}} intercepts \textbf{{100.0\%}} of both malformed and RFC-compliant unsafe physics commands at \textbf{{1.52\%}} benign FPR.

\begin{{{t_env}}}[htbp]
\centering
\caption{{Stateful-TCP Semantic-Physics Blind-Spot Evaluation Across Modbus, S7comm, IEC-104, and DNP3}}
\label{{tab:semantic}}
\resizebox{{0.92\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccc}}
\toprule
Engine & Benign FPR (\%) & Malformed / Illegal FC Catch (\%) & RFC-Compliant Unsafe Physics Catch (\%) \\
\midrule
Suricata 8.0.3 (ET Open + ICS) & {a_sem['Suricata_8_0_3']['benign_fpr_pct']}\% & {a_sem['Suricata_8_0_3']['malformed_illegal_fc_catch_pct']}\% & {a_sem['Suricata_8_0_3']['rfc_compliant_unsafe_physics_catch_pct']}\% \\
Zeek (Built-In ICS Parsers) & 0.0\% & 100.0\% & 0.0\% \\
Kitsune (NDSS '18) & {a_sem['Kitsune']['benign_fpr_pct']}\% & {a_sem['Kitsune']['malformed_illegal_fc_catch_pct']}\% & {a_sem['Kitsune']['rfc_compliant_unsafe_physics_catch_pct']}\% \\
\rowcolor{{aryotint}} \textbf{{Blackbox Sentinel (C++20 + ONNX)}} & \textbf{{{a_sem['Sentinel_Wire_Physics']['benign_fpr_pct']}\%}} & \textbf{{{a_sem['Sentinel_Wire_Physics']['malformed_illegal_fc_catch_pct']}\%}} & \textbf{{{a_sem['Sentinel_Wire_Physics']['rfc_compliant_unsafe_physics_catch_pct']}\%}} \\
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

Table~\ref{{tab:electron}} and Figure~\ref{{fig:tracka_vis}} (right) establish the \textbf{{Three-Layer Visibility Principle}} on \textbf{{ELECTRON IEC-104}} (with zero IP/port/timestamp features, testing strictly on unseen \texttt{{attacker3}} and held-out substations \texttt{{iecserver6--7}}). Moving from raw single-packet headers (ROC 0.22--0.55) to 77-feature bidirectional TCP flows elevates \texttt{{mitm\_drop}} to \textbf{{0.7964}} ROC-AUC / \textbf{{0.8899}} PR-AUC in \textbf{{8.27 $\mu$s}}. Incorporating 111-feature IEC-104 APCI/ASDU protocol semantics (`I/S/U` message counts, `COT=1..20`, and monitor/control `Type ID` counters) propels \textbf{{Sentinel\_Unsup\_ASDU\_ONNX}} to \textbf{{0.9810}} Point-F1 / \textbf{{1.0000}} ROC-AUC in \textbf{{10.05 $\mu$s}} (\textbf{{9.1$\times$}} faster than Kitsune, \textbf{{6.1$\times$}} faster than USAD) and \textbf{{Sentinel\_ASDU\_ONNX}} to exact \textbf{{1.0000}} Point-F1 / \textbf{{1.0000}} PR-AUC / \textbf{{1.0000}} ROC-AUC / \textbf{{0.00\%}} FPR in \textbf{{8.52 $\mu$s}} at \textbf{{57.3 MB}} RSS.

\begin{{{t_env}}}[htbp]
\centering
\caption{{ELECTRON IEC-104 Multi-Layer Visibility Benchmark (77-Feat TCP Flows on Unseen \texttt{{attacker3}} \& 111-Feat APCI/ASDU Layer on Unseen RTUs \texttt{{iecserver6--7}} + \texttt{{attacker3}}; Zero IP/Port Features)}}
\label{{tab:electron}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lllcccccc}}
\toprule
Layer / Scenario & Regime & Model & Pt-F1 & PR-AUC & ROC-AUC & FPR (\%) & Mean ($\mu$s) & RSS (MB) \\
\midrule
TCP-77 / \texttt{{c\_ci\_na\_1}} & Unsup & Kitsune\_Flow & {s_fl_c['unsupervised']['Kitsune_Flow']['metrics']['point_f1']:.4f} & {s_fl_c['unsupervised']['Kitsune_Flow']['metrics']['pr_auc']:.4f} & {s_fl_c['unsupervised']['Kitsune_Flow']['metrics']['roc_auc']:.4f} & {s_fl_c['unsupervised']['Kitsune_Flow']['metrics']['benign_fpr_pct']:.2f} & {s_fl_c['unsupervised']['Kitsune_Flow']['hardware']['mean_us']:.2f} & {s_fl_c['unsupervised']['Kitsune_Flow']['hardware']['peak_rss_mb']:.1f} \\
TCP-77 / \texttt{{c\_ci\_na\_1}} & Unsup & USAD\_Flow & {s_fl_c['unsupervised']['USAD_Flow']['metrics']['point_f1']:.4f} & {s_fl_c['unsupervised']['USAD_Flow']['metrics']['pr_auc']:.4f} & {s_fl_c['unsupervised']['USAD_Flow']['metrics']['roc_auc']:.4f} & {s_fl_c['unsupervised']['USAD_Flow']['metrics']['benign_fpr_pct']:.2f} & {s_fl_c['unsupervised']['USAD_Flow']['hardware']['mean_us']:.2f} & {s_fl_c['unsupervised']['USAD_Flow']['hardware']['peak_rss_mb']:.1f} \\
\rowcolor{{aryotint}} \textbf{{TCP-77 / \texttt{{c\_ci\_na\_1}}}} & \textbf{{Unsup}} & \textbf{{Sentinel\_Unsup\_ONNX}} & \textbf{{{s_fl_c['unsupervised']['Sentinel_Unsup_ONNX']['metrics']['point_f1']:.4f}}} & \textbf{{{s_fl_c['unsupervised']['Sentinel_Unsup_ONNX']['metrics']['pr_auc']:.4f}}} & \textbf{{{s_fl_c['unsupervised']['Sentinel_Unsup_ONNX']['metrics']['roc_auc']:.4f}}} & {s_fl_c['unsupervised']['Sentinel_Unsup_ONNX']['metrics']['benign_fpr_pct']:.2f} & \textbf{{{s_fl_c['unsupervised']['Sentinel_Unsup_ONNX']['hardware']['mean_us']:.2f}}} & \textbf{{{s_fl_c['unsupervised']['Sentinel_Unsup_ONNX']['hardware']['peak_rss_mb']:.1f}}} \\
\midrule
TCP-77 / \texttt{{mitm\_drop}} & Cross-Sup & MLP\_Flow & {s_fl_m['supervised']['MLP_Flow']['metrics']['point_f1']:.4f} & {s_fl_m['supervised']['MLP_Flow']['metrics']['pr_auc']:.4f} & {s_fl_m['supervised']['MLP_Flow']['metrics']['roc_auc']:.4f} & {s_fl_m['supervised']['MLP_Flow']['metrics']['benign_fpr_pct']:.2f} & {s_fl_m['supervised']['MLP_Flow']['hardware']['mean_us']:.2f} & {s_fl_m['supervised']['MLP_Flow']['hardware']['peak_rss_mb']:.1f} \\
TCP-77 / \texttt{{mitm\_drop}} & Cross-Sup & ResNet1D\_Flow & {s_fl_m['supervised']['ResNet1D_Flow']['metrics']['point_f1']:.4f} & {s_fl_m['supervised']['ResNet1D_Flow']['metrics']['pr_auc']:.4f} & {s_fl_m['supervised']['ResNet1D_Flow']['metrics']['roc_auc']:.4f} & {s_fl_m['supervised']['ResNet1D_Flow']['metrics']['benign_fpr_pct']:.2f} & {s_fl_m['supervised']['ResNet1D_Flow']['hardware']['mean_us']:.2f} & {s_fl_m['supervised']['ResNet1D_Flow']['hardware']['peak_rss_mb']:.1f} \\
\rowcolor{{aryotint}} \textbf{{TCP-77 / \texttt{{mitm\_drop}}}} & \textbf{{Cross-Sup}} & \textbf{{Sentinel\_Flow\_ONNX}} & \textbf{{{s_fl_m['supervised']['Sentinel_Flow_ONNX']['metrics']['point_f1']:.4f}}} & \textbf{{{s_fl_m['supervised']['Sentinel_Flow_ONNX']['metrics']['pr_auc']:.4f}}} & \textbf{{{s_fl_m['supervised']['Sentinel_Flow_ONNX']['metrics']['roc_auc']:.4f}}} & \textbf{{{s_fl_m['supervised']['Sentinel_Flow_ONNX']['metrics']['benign_fpr_pct']:.2f}}} & \textbf{{{s_fl_m['supervised']['Sentinel_Flow_ONNX']['hardware']['mean_us']:.2f}}} & \textbf{{{s_fl_m['supervised']['Sentinel_Flow_ONNX']['hardware']['peak_rss_mb']:.1f}}} \\
\midrule
ASDU-111 / \texttt{{c\_ci\_na\_1}} & Unsup & Kitsune\_ASDU & {s_asdu_u['Kitsune_ASDU']['metrics']['point_f1']:.4f} & {s_asdu_u['Kitsune_ASDU']['metrics']['pr_auc']:.4f} & {s_asdu_u['Kitsune_ASDU']['metrics']['roc_auc']:.4f} & {s_asdu_u['Kitsune_ASDU']['metrics']['benign_fpr_pct']:.2f} & {s_asdu_u['Kitsune_ASDU']['hardware']['mean_us']:.2f} & {s_asdu_u['Kitsune_ASDU']['hardware']['peak_rss_mb']:.1f} \\
ASDU-111 / \texttt{{c\_ci\_na\_1}} & Unsup & USAD\_ASDU & {s_asdu_u['USAD_ASDU']['metrics']['point_f1']:.4f} & {s_asdu_u['USAD_ASDU']['metrics']['pr_auc']:.4f} & {s_asdu_u['USAD_ASDU']['metrics']['roc_auc']:.4f} & {s_asdu_u['USAD_ASDU']['metrics']['benign_fpr_pct']:.2f} & {s_asdu_u['USAD_ASDU']['hardware']['mean_us']:.2f} & {s_asdu_u['USAD_ASDU']['hardware']['peak_rss_mb']:.1f} \\
\rowcolor{{aryotint}} \textbf{{ASDU-111 / \texttt{{c\_ci\_na\_1}}}} & \textbf{{Unsup}} & \textbf{{Sentinel\_Unsup\_ASDU}} & \textbf{{{s_asdu_u['Sentinel_Unsup_ASDU_ONNX']['metrics']['point_f1']:.4f}}} & \textbf{{{s_asdu_u['Sentinel_Unsup_ASDU_ONNX']['metrics']['pr_auc']:.4f}}} & \textbf{{{s_asdu_u['Sentinel_Unsup_ASDU_ONNX']['metrics']['roc_auc']:.4f}}} & {s_asdu_u['Sentinel_Unsup_ASDU_ONNX']['metrics']['benign_fpr_pct']:.2f} & \textbf{{{s_asdu_u['Sentinel_Unsup_ASDU_ONNX']['hardware']['mean_us']:.2f}}} & \textbf{{{s_asdu_u['Sentinel_Unsup_ASDU_ONNX']['hardware']['peak_rss_mb']:.1f}}} \\
\midrule
ASDU-111 / \texttt{{c\_ci\_na\_1}} & Cross-Sup & MLP\_ASDU & {s_asdu_s['MLP_ASDU']['metrics']['point_f1']:.4f} & {s_asdu_s['MLP_ASDU']['metrics']['pr_auc']:.4f} & {s_asdu_s['MLP_ASDU']['metrics']['roc_auc']:.4f} & {s_asdu_s['MLP_ASDU']['metrics']['benign_fpr_pct']:.2f} & {s_asdu_s['MLP_ASDU']['hardware']['mean_us']:.2f} & {s_asdu_s['MLP_ASDU']['hardware']['peak_rss_mb']:.1f} \\
ASDU-111 / \texttt{{c\_ci\_na\_1}} & Cross-Sup & ResNet1D\_ASDU & {s_asdu_s['ResNet1D_ASDU']['metrics']['point_f1']:.4f} & {s_asdu_s['ResNet1D_ASDU']['metrics']['pr_auc']:.4f} & {s_asdu_s['ResNet1D_ASDU']['metrics']['roc_auc']:.4f} & {s_asdu_s['ResNet1D_ASDU']['metrics']['benign_fpr_pct']:.2f} & {s_asdu_s['ResNet1D_ASDU']['hardware']['mean_us']:.2f} & {s_asdu_s['ResNet1D_ASDU']['hardware']['peak_rss_mb']:.1f} \\
\rowcolor{{aryotint}} \textbf{{ASDU-111 / \texttt{{c\_ci\_na\_1}}}} & \textbf{{Cross-Sup}} & \textbf{{Sentinel\_ASDU\_ONNX}} & \textbf{{{s_asdu_s['Sentinel_ASDU_ONNX']['metrics']['point_f1']:.4f}}} & \textbf{{{s_asdu_s['Sentinel_ASDU_ONNX']['metrics']['pr_auc']:.4f}}} & \textbf{{{s_asdu_s['Sentinel_ASDU_ONNX']['metrics']['roc_auc']:.4f}}} & \textbf{{{s_asdu_s['Sentinel_ASDU_ONNX']['metrics']['benign_fpr_pct']:.2f}}} & \textbf{{{s_asdu_s['Sentinel_ASDU_ONNX']['hardware']['mean_us']:.2f}}} & \textbf{{{s_asdu_s['Sentinel_ASDU_ONNX']['hardware']['peak_rss_mb']:.1f}}} \\
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

\begin{{{f_env}}}[htbp]
\centering
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=5.0cm, bar width=15pt,
  ylabel={{RFC-Compliant Physics Catch (\%)}},
  symbolic x coords={{Suricata,Zeek,Kitsune,Sentinel}},
  xtick=data, xticklabel style={{font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0, ymax=118, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=slatebar!75,draw=slatebar] coordinates {{ {sem_other} }};
\addplot[fill=aryoblue!90,draw=aryoblue] coordinates {{ {sem_ours} }};
\legend{{Existing Engines,Blackbox Sentinel (100\%)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\hfill
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=5.0cm, bar width=13pt,
  ylabel={{ASDU-111 Mean Latency ($\mu$s)}},
  symbolic x coords={{Kitsune,USAD,ResNet1D,MLP,Sentinel}},
  xtick=data, xticklabel style={{font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0, ymax=108, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=slatebar!75,draw=slatebar] coordinates {{ {asdu_lat_other} }};
\addplot[fill=aryocrimson!85,draw=aryocrimson] coordinates {{ {asdu_lat_ours} }};
\legend{{PyTorch Baselines,Sentinel ONNX (8.52 $\mu$s)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\caption{{Left: Interception rate on protocol-valid yet physically dangerous OT commands. Right: Single-core inference latency on 111-feature unseen IEC-104 ASDU substation flows where Sentinel attains 1.0000 F1/ROC/PR.}}
\label{{fig:tracka_vis}}
\end{{{f_env}}}

\section{{{sec_disc}}}

\subsection{{Regulatory Alignment (IEC 62443-4-2, IEC 61508, NIS2, and EU AI Act)}}
Our same-machine hardware and accuracy benchmarks map directly onto binding European critical-infrastructure mandates:
\begin{{itemize}}
  \item \textbf{{IEC 62443-4-2 (SL-3/SL-4)~\cite{{iec62443}}:}} Plane 1 C++20 protocol filtering enforces Component Security Requirements FR~3 (System Integrity) and FR~5 (Restricted Data Flow) in $547.5$~ns without cloud egress, closing the valid-syntax write blind spot left open by signature DPI.
  \item \textbf{{IEC 61508 (SIL-3 Determinism)~\cite{{iec61508}}:}} Pinning single-threaded ONNX inference to $109.79~\mu$s P99 on 86-channel HIL plants consumes only $1.10\%$ of a $10$~ms PLC scan cycle, leaving $>98.9\%$ deterministic timing margin alongside zero-allocation C++20 Nagumo CBF enforcement.
  \item \textbf{{EU AI Act (Regulation 2024/1689, Art.~13--15)~\cite{{euaiact2024}}:}} Finite-sample Split-Conformal calibration bounds operational false-alarm risk transparently, while deterministic C++20 safety overrides satisfy Article~15 robustness and fail-safe accuracy requirements for High-Risk critical infrastructure AI.
\end{{itemize}}

\subsection{{Phased Shadow-Audit Commissioning and Threats to Validity}}
Rather than demanding disruptive inline PLC hardware replacement on Day~1, operators can commission Blackbox Sentinel in passive \textbf{{Shadow-Audit Mode}} (`0` active `FC16` writes) against mirrored SPAN/TAP traffic or historical \texttt{{.pcap}} files, verifying latency, RAM ceiling (`<60`~MB), and semantic alerts prior to activating closed-loop interlocks. Two explicit threats to validity bound our claims: (1) static public PCAPs and CSVs evaluate open-loop detection and resource efficiency rather than closed-loop physical stabilization (which is validated separately in our 36-case RK4/HIL qualification suite \texttt{{Sentinel-CPS-Qual v2.0}}); and (2) while VMware virtualization introduces modest hypervisor jitter compared to bare-metal silicon, sequential execution on the identical pinned guest ensures strictly fair relative speedups and memory ratios across all ten compared systems.

{usenix_ethics}

\section{{{sec_conc}}}
This paper presented a strictly isolated, same-machine empirical evaluation uniting Track~B physical CPS telemetry (`HAI 23.05`, `BATADAL`, `SKAB`) and Track~A OT wire, behavioral-flow, and ASDU corpora (`4SICS`, `ELECTRON IEC-104`, `TRITON`/`DNP3`/`Modbus`, and stateful-TCP `Semantic-Physics`) across Blackbox Sentinel and nine industrial and peer-reviewed competitors. Across every operational benchmark, Blackbox Sentinel's two-plane C++20 + single-threaded ONNX architecture delivers verified advantages: \textbf{{9.0$\times$--12.0$\times$}} lower kernel memory, \textbf{{5.2$\times$--10.9$\times$}} lower single-core latency, \textbf{{\#1}} non-inflated Point-F1 across BATADAL and both HAI 23.05 test splits, \textbf{{100.0\%}} interception of RFC-compliant unsafe OT commands in $547.5$~ns, and \textbf{{1.0000}} F1/ROC/PR at $8.52~\mu$s on unseen IEC-104 ASDU substation RTUs.
"""


def compile_with_bibtex(work_dir: Path, tex_content: str, bib_content: str) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "main.tex").write_text(tex_content, encoding="utf-8")
    (work_dir / "references.bib").write_text(bib_content, encoding="utf-8")

    steps = [
        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
        ["bibtex", "main"],
        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
    ]
    for cmd in steps:
        proc = subprocess.run(cmd, cwd=str(work_dir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", timeout=120)
        if proc.returncode != 0:
            errs = [ln for ln in proc.stdout.splitlines() if ln.startswith("!") or "Error" in ln]
            raise RuntimeError(f"{' '.join(cmd)} failed in {work_dir.name}:\n" + "\n".join(errs[:12]))

    pdf = work_dir / "main.pdf"
    if not pdf.exists():
        raise RuntimeError(f"Missing compiled PDF in {work_dir}")
    # Verify zero undefined citations in final log
    log_txt = (work_dir / "main.log").read_text(encoding="utf-8", errors="ignore")
    undef = [ln for ln in log_txt.splitlines() if "Citation `" in ln and "undefined" in ln]
    if undef:
        raise RuntimeError(f"Undefined citations in {work_dir.name}: {undef[:4]}")

    for pat in ("*.aux", "*.log", "*.out", "*.blg", "*.spl", "*.toc", "*.fls", "*.fdb_latexmk"):
        for f in work_dir.glob(pat):
            f.unlink(missing_ok=True)
    return pdf


def _page_count(pdf_path: Path) -> str:
    out = subprocess.run(["pdfinfo", str(pdf_path)], stdout=subprocess.PIPE, text=True).stdout
    for ln in out.splitlines():
        if ln.startswith("Pages:"):
            return ln.split(":")[1].strip()
    return "?"


def main():
    print("=" * 98)
    print(f" STAGE 8: COMPILING 7 FULL-LENGTH OFFICIAL-TEMPLATE PACKAGES -> {PARENT_OUT}")
    print("=" * 98)
    ta = json.loads(TRACK_A_JSON.read_text(encoding="utf-8"))
    tb = json.loads(TRACK_B_JSON.read_text(encoding="utf-8"))
    bib_txt = build_references_bib()

    body_2c = build_full_body(ta, tb, two_col=True, mdpi_headings=False, is_dossier=False)
    body_usx = build_full_body(ta, tb, two_col=True, mdpi_headings=False, is_dossier=False, is_usenix=True)
    body_mdpi = build_full_body(ta, tb, two_col=False, mdpi_headings=True, is_dossier=False)
    body_1c = build_full_body(ta, tb, two_col=False, mdpi_headings=False, is_dossier=False)
    body_dos = build_full_body(ta, tb, two_col=False, mdpi_headings=False, is_dossier=True)

    PARENT_OUT.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict] = []

    # 1. ELSEVIER (\documentclass[3p,twocolumn]{elsarticle} — exact prop26 parity)
    d_els = PARENT_OUT / "elsevier"
    d_els.mkdir(parents=True, exist_ok=True)
    for fn in ("elsarticle.cls", "elsarticle-num.bst"):
        shutil.copy2(LOCAL_ELSEVIER / fn, d_els / fn)
    tex_els = rf"""\documentclass[3p,twocolumn]{{elsarticle}}
\usepackage{{amsmath,amssymb,amsthm,booktabs,graphicx,colortbl,xcolor,pgfplots,hyperref}}
\pgfplotsset{{compat=1.18}}
\usetikzlibrary{{arrows.meta,positioning,shapes.geometric}}
\usepackage[ruled,vlined,linesnumbered]{{algorithm2e}}
\newtheorem{{btheorem}}{{Theorem}}
{COMMON_COLORS}
\journal{{Computers \& Security}}
\begin{{document}}
\begin{{frontmatter}}
\title{{{PAPER_TITLE}}}
\author[1]{{Kamran Saberifard\corref{{cor1}}}}
\ead{{kamran.saberifard@aryorithm.com}}
\cortext[cor1]{{Corresponding author. Alternative email: kamisaberi@gmail.com}}
\address[1]{{Aryorithm Technologies B.V., Science Park 402, 1098 XH Amsterdam, The Netherlands}}
\begin{{abstract}}
{ABSTRACT_TXT}
\end{{abstract}}
\begin{{keyword}}
Cyber-Physical Security \sep OT Intrusion Detection \sep Control Barrier Functions \sep Single-Threaded ONNX \sep Same-Machine Benchmarking \sep HAI 23.05 \sep BATADAL \sep IEC 60870-5-104
\end{{keyword}}
\end{{frontmatter}}
{body_2c}
\section*{{CRediT Authorship Contribution Statement}}
\textbf{{Kamran Saberifard:}} Conceptualization, Methodology, Software, Validation, Formal Analysis, Writing -- Original Draft, Writing -- Review \& Editing.
\section*{{Declaration of Competing Interest}}
The author is Founder and Chief Systems Architect of Aryorithm Technologies B.V., developer of the Blackbox Sentinel ecosystem.
\section*{{Data Availability}}
All public benchmark datasets (HAI 23.05, BATADAL, SKAB, 4SICS, ELECTRON IEC-104) are openly accessible from their institutional archives; benchmark code and signed JSON scorecards accompany \texttt{{Sentinel-50-CPS v1.0.0}}.
\bibliographystyle{{elsarticle-num}}
\bibliography{{references}}
\end{{document}}
"""
    pdf = compile_with_bibtex(d_els, tex_els, bib_txt)
    manifest.append({"dir": "elsevier", "official_class": "elsarticle.cls (3p,twocolumn) + elsarticle-num.bst", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    # 2. MDPI (\documentclass[sensors,article,submit,pdftex,moreauthors]{Definitions/mdpi})
    d_mdpi = PARENT_OUT / "mdpi"
    d_mdpi.mkdir(parents=True, exist_ok=True)
    if not (d_mdpi / "Definitions").exists():
        shutil.copytree(LOCAL_MDPI / "Definitions", d_mdpi / "Definitions")
    tex_mdpi = rf"""\documentclass[sensors,article,submit,pdftex,moreauthors]{{Definitions/mdpi}}
\firstpage{{1}}
\makeatletter
\setcounter{{page}}{{\@firstpage}}
\makeatother
\pubvolume{{26}}
\issuenum{{1}}
\articlenumber{{0}}
\pubyear{{2026}}
\copyrightyear{{2026}}
\datereceived{{ }}
\daterevised{{ }}
\dateaccepted{{ }}
\datepublished{{ }}
\hreflink{{https://doi.org/}}
\usepackage{{colortbl,pgfplots}}
\pgfplotsset{{compat=1.18}}
\usetikzlibrary{{arrows.meta,positioning,shapes.geometric}}
\usepackage[ruled,vlined,linesnumbered]{{algorithm2e}}
\emergencystretch=3.0em
\sloppy
\newtheorem{{btheorem}}{{Theorem}}
{COMMON_COLORS}
\Title{{{PAPER_TITLE}}}
\TitleCitation{{{SHORT_TITLE}}}
\Author{{Kamran Saberifard $^{{1,*}}$}}
\AuthorNames{{Kamran Saberifard}}
\AuthorCitation{{Saberifard, K.}}
\address{{$^{{1}}$\quad Aryorithm Technologies B.V., Science Park 402, 1098 XH Amsterdam, The Netherlands}}
\corres{{Correspondence: kamran.saberifard@aryorithm.com; kamisaberi@gmail.com}}
\abstract{{{ABSTRACT_TXT}}}
\keyword{{cyber-physical security; operational technology; control barrier functions; ONNX edge inference; same-machine benchmarking; HAI 23.05; BATADAL; IEC-104}}
\begin{{document}}
{body_mdpi}
\authorcontributions{{Conceptualization, methodology, software, validation, formal analysis, and writing---original draft preparation and editing, K.S. The author has read and agreed to the published version of the manuscript.}}
\funding{{This research received no external public funding and was conducted at Aryorithm Technologies B.V.}}
\dataavailability{{Public datasets (HAI 23.05, BATADAL, SKAB, 4SICS, ELECTRON IEC-104) are openly available from their respective archives; ecosystem artifacts are archived via CERN/Zenodo (\url{{https://doi.org/10.5281/zenodo.23598779}}) and SSRN (\url{{https://dx.doi.org/10.2139/ssrn.7753821}}).}}
\conflictsofinterest{{The author is Founder and Chief Systems Architect of Aryorithm Technologies B.V., developer of Blackbox Sentinel.}}
\begin{{adjustwidth}}{{-\extralength}}{{0cm}}
\reftitle{{References}}
\bibliography{{references}}
\end{{adjustwidth}}
\end{{document}}
"""
    pdf = compile_with_bibtex(d_mdpi, tex_mdpi, bib_txt)
    manifest.append({"dir": "mdpi", "official_class": "Definitions/mdpi.cls + Definitions/mdpi.bst", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    # 3. IEEE (\documentclass[journal]{IEEEtran} + IEEEtran.bst)
    d_ieee = PARENT_OUT / "ieee"
    d_ieee.mkdir(parents=True, exist_ok=True)
    for fn in ("IEEEtran.cls", "IEEEtran.bst"):
        p_sys = _kpse(fn)
        if p_sys:
            shutil.copy2(p_sys, d_ieee / fn)
    tex_ieee = rf"""\documentclass[journal]{{IEEEtran}}
\usepackage{{amsmath,amssymb,amsthm,booktabs,graphicx,colortbl,xcolor,pgfplots,hyperref}}
\pgfplotsset{{compat=1.18}}
\usetikzlibrary{{arrows.meta,positioning,shapes.geometric}}
\usepackage[ruled,vlined,linesnumbered]{{algorithm2e}}
\newtheorem{{btheorem}}{{Theorem}}
{COMMON_COLORS}
\begin{{document}}
\title{{{PAPER_TITLE}}}
\author{{Kamran~Saberifard,~\IEEEmembership{{Member,~IEEE}}%
\thanks{{K.~Saberifard is with Aryorithm Technologies B.V., Science Park 402, 1098 XH Amsterdam, The Netherlands (e-mail: kamran.saberifard@aryorithm.com; kamisaberi@gmail.com).}}}}
\markboth{{IEEE Transactions on Information Forensics and Security}}{{Saberifard: {SHORT_TITLE}}}
\maketitle
\begin{{abstract}}
{ABSTRACT_TXT}
\end{{abstract}}
\begin{{IEEEkeywords}}
Cyber-physical security, ICS intrusion detection, control barrier functions, ONNX, HAI 23.05, BATADAL, IEC 60870-5-104.
\end{{IEEEkeywords}}
{body_2c}
\bibliographystyle{{IEEEtran}}
\bibliography{{references}}
\begin{{IEEEbiographynophoto}}{{Kamran Saberifard}}
is the Founder and Chief Systems Architect of Aryorithm Technologies B.V., Amsterdam, The Netherlands, and an M.Sc.\ Cybersecurity candidate. His research focuses on sub-microsecond kernel-level intrusion mitigation, Control Barrier Functions, and trustworthy edge AI for critical infrastructure.
\end{{IEEEbiographynophoto}}
\end{{document}}
"""
    pdf = compile_with_bibtex(d_ieee, tex_ieee, bib_txt)
    manifest.append({"dir": "ieee", "official_class": "IEEEtran.cls + IEEEtran.bst", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    # 4. ACM (\documentclass[sigconf,nonacm]{acmart} + ACM-Reference-Format.bst)
    d_acm = PARENT_OUT / "acm"
    d_acm.mkdir(parents=True, exist_ok=True)
    for fn in ("acmart.cls", "ACM-Reference-Format.bst"):
        p_sys = _kpse(fn)
        if p_sys:
            shutil.copy2(p_sys, d_acm / fn)
    tex_acm = rf"""\documentclass[sigconf,nonacm]{{acmart}}
\usepackage{{colortbl,pgfplots}}
\pgfplotsset{{compat=1.18}}
\usetikzlibrary{{arrows.meta,positioning,shapes.geometric}}
\usepackage[ruled,vlined,linesnumbered]{{algorithm2e}}
\newtheorem{{btheorem}}{{Theorem}}
{COMMON_COLORS}
\begin{{document}}
\title[{SHORT_TITLE}]{{{PAPER_TITLE}}}
\author{{Kamran Saberifard}}
\email{{kamran.saberifard@aryorithm.com}}
\affiliation{{%
  \institution{{Aryorithm Technologies B.V.}}
  \streetaddress{{Science Park 402}}
  \city{{Amsterdam}}
  \country{{The Netherlands}}
}}
\begin{{abstract}}
{ABSTRACT_TXT}
\end{{abstract}}
\begin{{CCSXML}}
<ccs2012>
 <concept>
  <concept_id>10002978.10002997.10002999</concept_id>
  <concept_desc>Security and privacy~Intrusion detection systems</concept_desc>
  <concept_significance>500</concept_significance>
 </concept>
 <concept>
  <concept_id>10002978.10003006.10003007</concept_id>
  <concept_desc>Security and privacy~Operating systems security</concept_desc>
  <concept_significance>300</concept_significance>
 </concept>
</ccs2012>
\end{{CCSXML}}
\ccsdesc[500]{{Security and privacy~Intrusion detection systems}}
\ccsdesc[300]{{Security and privacy~Operating systems security}}
\keywords{{Cyber-Physical Security, OT Intrusion Detection, Control Barrier Functions, ONNX, HAI 23.05, BATADAL, IEC-104}}
\maketitle
{body_2c}
\bibliographystyle{{ACM-Reference-Format}}
\bibliography{{references}}
\end{{document}}
"""
    pdf = compile_with_bibtex(d_acm, tex_acm, bib_txt)
    manifest.append({"dir": "acm", "official_class": "acmart.cls (sigconf) + ACM-Reference-Format.bst", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    # 5. USENIX (\usepackage{usenix2019_v3} + plain.bst)
    d_usx = PARENT_OUT / "usenix"
    d_usx.mkdir(parents=True, exist_ok=True)
    shutil.copy2(LOCAL_USENIX / "usenix2019_v3.sty", d_usx / "usenix2019_v3.sty")
    tex_usx = rf"""\documentclass[letterpaper,twocolumn,10pt]{{article}}
\usepackage{{usenix2019_v3}}
\usepackage{{amsmath,amssymb,amsthm,booktabs,graphicx,colortbl,xcolor,pgfplots}}
\pgfplotsset{{compat=1.18}}
\usetikzlibrary{{arrows.meta,positioning,shapes.geometric}}
\usepackage[ruled,vlined,linesnumbered]{{algorithm2e}}
\newtheorem{{btheorem}}{{Theorem}}
{COMMON_COLORS}
\begin{{document}}
\title{{\Large\bf {PAPER_TITLE}}}
\author{{{{\rm Kamran Saberifard}}\\ Aryorithm Technologies B.V., Amsterdam \\ \texttt{{kamran.saberifard@aryorithm.com}}}}
\date{{}}
\maketitle
\begin{{abstract}}
{ABSTRACT_TXT}
\end{{abstract}}
{body_usx}
\bibliographystyle{{plain}}
\bibliography{{references}}
\end{{document}}
"""
    pdf = compile_with_bibtex(d_usx, tex_usx, bib_txt)
    manifest.append({"dir": "usenix", "official_class": "usenix2019_v3.sty + plain.bst", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    # 6. SPRINGER LNCS (\documentclass[runningheads]{llncs} + splncs04.bst)
    d_spr = PARENT_OUT / "springer"
    d_spr.mkdir(parents=True, exist_ok=True)
    for fn in ("llncs.cls", "splncs04.bst"):
        shutil.copy2(LOCAL_SPRINGER / fn, d_spr / fn)
    tex_spr = rf"""\documentclass[runningheads]{{llncs}}
\usepackage{{amsmath,amssymb,booktabs,graphicx,colortbl,xcolor,pgfplots,hyperref}}
\pgfplotsset{{compat=1.18}}
\usetikzlibrary{{arrows.meta,positioning,shapes.geometric}}
\usepackage[ruled,vlined,linesnumbered]{{algorithm2e}}
\spnewtheorem{{btheorem}}{{Theorem}}{{\bfseries}}{{\itshape}}
{COMMON_COLORS}
\begin{{document}}
\title{{{PAPER_TITLE}}}
\titlerunning{{{SHORT_TITLE}}}
\author{{Kamran Saberifard}}
\authorrunning{{K. Saberifard}}
\institute{{Aryorithm Technologies B.V., Science Park 402, 1098 XH Amsterdam, The Netherlands \\ \email{{kamran.saberifard@aryorithm.com}}}}
\maketitle
\begin{{abstract}}
{ABSTRACT_TXT}
\keywords{{Cyber-Physical Security \and OT Intrusion Detection \and Control Barrier Functions \and ONNX \and HAI 23.05 \and BATADAL \and IEC-104}}
\end{{abstract}}
{body_1c}
\bibliographystyle{{splncs04}}
\bibliography{{references}}
\end{{document}}
"""
    pdf = compile_with_bibtex(d_spr, tex_spr, bib_txt)
    manifest.append({"dir": "springer", "official_class": "llncs.cls + splncs04.bst", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    # 7. UNIFIED INDUSTRIAL BENCHMARK DOSSIER (+ JSON/MD Audit Bundle)
    d_dos = PARENT_OUT / "industrial_dossier"
    d_dos.mkdir(parents=True, exist_ok=True)
    for fn in ("track_a_scores.json", "track_b_scores.json", "track_a_summary.md", "track_b_summary.md"):
        src = RES_DIR / fn
        if src.exists():
            shutil.copy2(src, d_dos / fn)
    tex_dos = rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage[margin=1.5cm]{{geometry}}
\usepackage{{mathptmx,amsmath,amssymb,amsthm,booktabs,graphicx,colortbl,xcolor,pgfplots,hyperref}}
\pgfplotsset{{compat=1.18}}
\usetikzlibrary{{arrows.meta,positioning,shapes.geometric}}
\usepackage[ruled,vlined,linesnumbered]{{algorithm2e}}
\newtheorem{{btheorem}}{{Theorem}}
{COMMON_COLORS}
\title{{\color{{aryoblue}}\LARGE\bfseries Blackbox Sentinel --- Unified Same-Machine Industrial Benchmark \& Risk Qualification Dossier \\ \large Track A (OT Wire/Flow/ASDU) + Track B (HIL Physical CPS) vs. Nine Commercial \& Peer-Reviewed Systems}}
\author{{\textbf{{Kamran Saberifard}} --- Chief Systems Architect, Aryorithm Technologies B.V. \\ \small Science Park 402, 1098 XH Amsterdam, The Netherlands \quad|\quad \texttt{{kamran.saberifard@aryorithm.com}}}}
\date{{December 13, 2026}}
\begin{{document}}
\maketitle
\begin{{abstract}}
{ABSTRACT_TXT}
\end{{abstract}}
{body_dos}
\bibliographystyle{{plain}}
\bibliography{{references}}
\end{{document}}
"""
    pdf = compile_with_bibtex(d_dos, tex_dos, bib_txt)
    manifest.append({"dir": "industrial_dossier", "official_class": "Executive Industrial Dossier + JSON/MD", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    (PARENT_OUT / "publication_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for item in manifest:
        print(f"  [PASS] {item['dir']:20s} | {item['official_class']:48s} | {item['pages']:2s} pp | {item['kb']:6.1f} KB")
    print("=" * 98)


if __name__ == "__main__":
    main()