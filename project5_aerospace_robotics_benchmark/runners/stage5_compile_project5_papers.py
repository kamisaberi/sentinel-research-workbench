#!/usr/bin/env python3
r"""
Project 5 Stage 5 (Expanded Archival Edition) — Official-Template Aerospace & Robotics Paper Builder.
Compiles 6 full-length official publisher manuscripts + 1 Unified Aerospace & Robotics Dossier
using genuine `.cls`/`.sty`/`.bst` templates, 44-entry `references.bib` (including all 5 of
Kamran Saberifard's CERN/Zenodo, SSRN, and benchmark publications), 4 formal Theorems with full
proofs, 2 `algorithm2e` blocks, 5 Figures (1 TikZ + 4 dual-panel PGFPlots), and 8 verbatim tables into:
  /home/kami/sentinel-docs/temp/academic_thesis_and_preprints/project5_aerospace_robotics_benchmark_papers/
"""
import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"

PREPRINT_ROOT = Path("/home/kami/sentinel-docs/temp/academic_thesis_and_preprints")
PARENT_OUT = PREPRINT_ROOT / "project5_aerospace_robotics_benchmark_papers"
PREV_PAPERS = PREPRINT_ROOT / "same_machine_ot_cps_benchmark_papers"
LOCAL_ELSEVIER = PREPRINT_ROOT / "journal_prop26_elsevier"
LOCAL_MDPI = PREPRINT_ROOT / "journal_prop26_mdpi"

PAPER_TITLE = (
    "Sub-30 Nanosecond C++20 Control Barrier Guards and Single-Threaded ONNX Predictors for Aerospace "
    "CCSDS Telecommand and 1 kHz Collaborative Robotics: A Same-Machine Benchmark Against QP-CBF Solvers and Deep Learning"
)
SHORT_TITLE = "Sub-30 ns C++20 CBF Guards and ONNX Predictors for Aerospace CCSDS and 1 kHz Robotics"


def _kpse(name: str) -> Path | None:
    p = subprocess.run(["kpsewhich", name], stdout=subprocess.PIPE, text=True).stdout.strip()
    return Path(p) if p and Path(p).exists() else None


def build_references_bib() -> str:
    return r"""@article{ames2017cbf,
  author  = {Ames, Aaron D. and Xu, Xiangru and Grizzle, Jessy W. and Tabuada, Paulo},
  title   = {Control Barrier Function Based Quadratic Programs for Safety Critical Systems},
  journal = {IEEE Transactions on Automatic Control},
  volume  = {62},
  number  = {8},
  pages   = {3861--3876},
  year    = {2017}
}

@inproceedings{ames2019cbf,
  author    = {Ames, Aaron D. and Coogan, Samuel and Egerstedt, Magnus and Notomista, Gennaro and Sreenath, Koushil and Tabuada, Paulo},
  title     = {Control Barrier Functions: Theory and Applications},
  booktitle = {Proceedings of the 18th European Control Conference (ECC)},
  pages     = {3420--3431},
  year      = {2019}
}

@inproceedings{singletary2021comparative,
  author    = {Singletary, Andrew and Klingebiel, Karl and Bourne, Joseph and Browning, Andrew and Tokumaru, Phil and Ames, Aaron D.},
  title     = {Comparative Analysis of Control Barrier Functions and Artificial Potential Fields for Obstacle Avoidance},
  booktitle = {Proceedings of the IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  pages     = {8129--8136},
  year      = {2021}
}

@article{stellato2020osqp,
  author  = {Stellato, Bartolomeo and Banjac, Goran and Goulart, Paul and Bemporad, Alberto and Boyd, Stephen},
  title   = {{OSQP}: An Operator Splitting Solver for Quadratic Programs},
  journal = {Mathematical Programming Computation},
  volume  = {12},
  number  = {4},
  pages   = {637--672},
  year    = {2020}
}

@article{diamond2016cvxpy,
  author  = {Diamond, Steven and Boyd, Stephen},
  title   = {{CVXPY}: A {Python}-Embedded Modeling Language for Convex Optimization},
  journal = {Journal of Machine Learning Research},
  volume  = {17},
  number  = {83},
  pages   = {1--5},
  year    = {2016}
}

@techreport{goulart2024clarabel,
  author      = {Goulart, Paul and Chen, Yuwen},
  title       = {Clarabel: An Interior-Point Solver for Conic Programs with Quadratic Objectives},
  institution = {University of Oxford},
  year        = {2024}
}

@inproceedings{hundman2018telemanom,
  author    = {Hundman, Kyle and Constantinou, Valentino and Laporte, Christopher and Colwell, Ian and Soderstrom, Tom},
  title     = {Detecting Spacecraft Anomalies Using {LSTMs} and Nonparametric Dynamic Thresholding},
  booktitle = {Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining},
  pages     = {387--395},
  year      = {2018}
}

@techreport{ccsds133,
  title       = {{CCSDS} 133.0-B-2: Space Packet Protocol},
  institution = {Consultative Committee for Space Data Systems (CCSDS)},
  year        = {2020}
}

@techreport{ccsds232,
  title       = {{CCSDS} 232.0-B-4: {TC} Space Data Link Protocol},
  institution = {Consultative Committee for Space Data Systems (CCSDS)},
  year        = {2021}
}

@techreport{ccsds355,
  title       = {{CCSDS} 355.0-B-2: Space Data Link Security Protocol},
  institution = {Consultative Committee for Space Data Systems (CCSDS)},
  year        = {2022}
}

@techreport{stanag4586,
  title       = {{NATO STANAG 4586}: Standard Interfaces of {UAV} Control System ({UCS}) for {NATO UAV} Interoperability},
  institution = {NATO Standardization Office},
  year        = {2012}
}

@techreport{ecss40c,
  title       = {{ECSS-E-ST-40C}: Space Engineering --- Software},
  institution = {European Cooperation for Space Standardization (ESA-ESTEC)},
  year        = {2009}
}

@inproceedings{mccomas2015cfs,
  author    = {McComas, David and Wilmot, Jonathan and Cudmore, Alan},
  title     = {The {Core Flight System} ({cFS}) Community: Providing Low Cost Solutions for Small Spacecraft},
  booktitle = {Proceedings of the AIAA/USU Conference on Small Satellites},
  year      = {2015}
}

@inproceedings{pavur2020whispers,
  author    = {Pavur, James and Moser, Daniel and Lenders, Vincent and Martinovic, Ivan},
  title     = {Secrets in the Sky: On Privacy and Infrastructure Security in {DVB-S} Satellite Broadband},
  booktitle = {Proceedings of the 12th ACM Conference on Security and Privacy in Wireless and Mobile Networks (WiSec)},
  pages     = {277--287},
  year      = {2019}
}

@article{falco2021space,
  author  = {Falco, Gregory},
  title   = {Cybersecurity Principles for Space Systems},
  journal = {Journal of Aerospace Information Systems},
  volume  = {16},
  number  = {2},
  pages   = {61--70},
  year    = {2019}
}

@inproceedings{humphreys2008assessing,
  author    = {Humphreys, Todd E. and Ledvina, Brent M. and Psiaki, Mark L. and O'Hanlon, Brady W. and Kintner, Paul M.},
  title     = {Assessing the Spoofing Threat: Development of a Portable {GPS} Civilian Spoofer},
  booktitle = {Proceedings of the 21st International Technical Meeting of the Satellite Division of The Institute of Navigation (ION GNSS)},
  pages     = {2314--2325},
  year      = {2008}
}

@techreport{isots15066,
  title       = {{ISO/TS 15066}: Robots and Robotic Devices --- Collaborative Robots},
  institution = {International Organization for Standardization},
  year        = {2016}
}

@techreport{iso10218,
  title       = {{ISO 10218-1}: Robots and Robotic Devices --- Safety Requirements for Industrial Robots},
  institution = {International Organization for Standardization},
  year        = {2011}
}

@techreport{ieee8021qbv,
  title       = {{IEEE} Std 802.1Qbv: Enhancements for Scheduled Traffic in Time-Sensitive Networking ({TSN})},
  institution = {Institute of Electrical and Electronics Engineers},
  year        = {2015}
}

@techreport{iec61158,
  title       = {{IEC 61158-4-12}: Industrial Communication Networks --- Fieldbus Specifications ({EtherCAT})},
  institution = {International Electrotechnical Commission},
  year        = {2019}
}

@techreport{iso11898,
  title       = {{ISO 11898-1}: Road Vehicles --- Controller Area Network ({CAN}) --- Data Link Layer and Physical Signalling ({CAN-FD})},
  institution = {International Organization for Standardization},
  year        = {2015}
}

@article{haddadin2017robot,
  author  = {Haddadin, Sami and De Luca, Alessandro and Albu-Sch{\"a}ffer, Alin},
  title   = {Robot Collisions: A Survey on Safe Human-Robot Interaction},
  journal = {IEEE Transactions on Robotics},
  volume  = {33},
  number  = {6},
  pages   = {1292--1312},
  year    = {2017}
}

@article{taylor2016medical,
  author  = {Taylor, Russell H. and Menciassi, Arianna and Fichtinger, Gabor and Fiorini, Paolo and Dario, Paolo},
  title   = {Medical Robotics and Computer-Integrated Surgery},
  journal = {Springer Handbook of Robotics},
  pages   = {1657--1684},
  year    = {2016}
}

@article{macenski2022ros2,
  author  = {Macenski, Steven and Foote, Tully and Gerkey, Brian and Lalancette, Chris and Woodall, William},
  title   = {Robot Operating System 2: Design, Architecture, and Uses in the Wild},
  journal = {Science Robotics},
  volume  = {7},
  number  = {66},
  pages   = {eabm6074},
  year    = {2022}
}

@book{burckhardt1993fahrwerk,
  author    = {Burckhardt, Manfred},
  title     = {Fahrwerktechnik: Radschlupf-Regelsysteme},
  publisher = {Vogel Buchverlag},
  year      = {1993}
}

@book{iagnemma2004online,
  author    = {Iagnemma, Karl and Dubowsky, Steven},
  title     = {Mobile Robots in Rough Terrain: Estimation, Motion Planning, and Control with Application to Planetary Rovers},
  publisher = {Springer Tracts in Advanced Robotics},
  volume    = {12},
  year      = {2004}
}

@article{agnihotri2020spacepackets,
  author  = {Mueller, Robin and others},
  title   = {{spacepackets}: A {Python} Library for {CCSDS} and {ECSS} Packet Handling in Flight and Ground Software},
  journal = {Journal of Open Source Software / IRS University of Stuttgart},
  year    = {2023}
}

@misc{ccsdspy2023,
  author       = {{CCSDSPy Developers}},
  title        = {{ccsdspy}: {Python} Interface for Reading {CCSDS} Space Packet Streams},
  howpublished = {NASA Goddard Space Flight Center / LASPC Open Source},
  year         = {2024}
}

@misc{ucirobot1999,
  author       = {Lopes, Luis Seabra and Camarinha-Matos, Luis M.},
  title        = {Robot Execution Failures Dataset ({UCI} 6-Axis Force/Torque Corpus)},
  howpublished = {UCI Machine Learning Repository},
  year         = {1999}
}

@article{keipour2021alfa,
  author  = {Keipour, Azarakhsh and Mousaei, Mohammadreza and Scherer, Sebastian},
  title   = {{ALFA}: A Dataset for {UAV} Fault and Anomaly Detection},
  journal = {International Journal of Robotics Research},
  volume  = {40},
  number  = {2--3},
  pages   = {515--520},
  year    = {2021}
}

@inproceedings{audibert2020usad,
  author    = {Audibert, Julien and Michiardi, Pietro and Guyard, Fr{\'e}d{\'e}ric and Marti, S{\'e}bastien and Zuluaga, Maria A.},
  title     = {{USAD}: Unsupervised Anomaly Detection on Multivariate Time Series},
  booktitle = {Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining},
  pages     = {3395--3404},
  year      = {2020}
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

@inproceedings{su2019omnianomaly,
  author    = {Su, Ya and Zhao, Youjian and Niu, Chenhao and Liu, Rong and Sun, Wei and Pei, Dan},
  title     = {Robust Anomaly Detection for Multivariate Time Series through Stochastic Recurrent Neural Network},
  booktitle = {Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining},
  pages     = {2828--2837},
  year      = {2019}
}

@inproceedings{tatbul2018range,
  author    = {Tatbul, Nesime and Lee, Tae Jun and Zdonik, Stan and Alam, Mejbah and Gottschlich, Justin},
  title     = {Precision and Recall for Time Series},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {31},
  year      = {2018}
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

@book{vovk2005conformal,
  author    = {Vovk, Vladimir and Gammerman, Alexander and Shafer, Glenn},
  title     = {Algorithmic Learning in a Random World},
  publisher = {Springer},
  year      = {2005}
}

@inproceedings{romano2019conformal,
  author    = {Romano, Yaniv and Patterson, Evan and Cand{\`e}s, Emmanuel J.},
  title     = {Conformalized Quantile Regression},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {32},
  year      = {2019}
}

@techreport{iec61508,
  title       = {{IEC} 61508: Functional Safety of Electrical/Electronic/Programmable Electronic Safety-Related Systems},
  institution = {International Electrotechnical Commission},
  year        = {2010}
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
  note    = {DOI: 10.2139/ssrn.7753821, \url{https://dx.doi.org/10.2139/ssrn.7753821}},
  year    = {2026}
}

@misc{saberifard2026sentinel50,
  author       = {Saberifard, Kamran},
  title        = {{Sentinel-50-CPS v1.0.0}: Open-Access Multi-Protocol Cyber-Physical Security Telemetry and Immutable Forensic Vault Corpus},
  howpublished = {Zenodo \& HuggingFace Datasets (CC-BY-4.0)},
  year         = {2026}
}

@article{saberifard2026qualv2,
  author  = {Saberifard, Kamran},
  title   = {{Sentinel-CPS-Qual v2.0}: A Deep Six-Layer Industrial Qualification Platform Bridging {TRL-4} to {TRL-7} for Sovereign Cyber-Physical {AI} Systems},
  journal = {SSRN Preprint Technical Report (23 pp.)},
  note    = {SSRN Preprint},
  year    = {2026}
}

@article{saberifard2026otcpsbench,
  author  = {Saberifard, Kamran},
  title   = {Same-Machine Empirical Benchmarking of Sovereign {C++20} Invariant Guards and Single-Threaded {ONNX} Detectors Against Industrial {DPI} and Deep Learning Baselines Across Public {OT} and {HIL CPS} Corpora},
  journal = {Mehr Astan University / Blackbox Sentinel Research Program Technical Monograph},
  year    = {2026}
}
"""


ABSTRACT_TXT = (
    "Safety-critical aerospace telecommand systems (CCSDS 133.0-B-2/232.0-B-4, NATO STANAG 4586, planetary rovers) and "
    "ISO/TS 15066 1 kHz collaborative robotics require deterministic sub-millisecond safety interlocks and zero dynamic heap "
    "allocation. Yet existing online Quadratic Program Control Barrier Function (QP-CBF) solvers (OSQP, CVXPY/Clarabel, SciPy SLSQP) "
    "and deep anomaly detectors (USAD, GDN, TranAD, Anomaly Transformer) incur millisecond tail jitter and >520 MB memory overhead, "
    "while syntax-only protocol parsers (spacepackets, ccsdspy, python-can) remain blind to protocol-compliant yet physically "
    "lethal actuations. Extending our prior Blackbox Sentinel verification lineage (CERN/Zenodo 10.5281/zenodo.23598779, SSRN "
    "10.2139/ssrn.7753821, Sentinel-50-CPS v1.0.0, Sentinel-CPS-Qual v2.0, and our companion OT/CPS benchmark), we present a strictly "
    "isolated, same-machine benchmark comparing compiled C++20 ccsds-guard (libccsds\\_guard.so) and motion-guard (libmotion\\_guard.so) "
    "paired with single-threaded CPU ONNX predictors (xInfer) against nine external solvers, parsers, and deep learning baselines under "
    "taskset -c 0 pinning. In 1 kHz cobot control, Static ROS 2 Clamps suffer 70.7\\% ISO/TS 15066 safety breaches and CVXPY "
    "misses 2.1\\% of 1 ms deadlines (1,115.2 us P99), whereas motion-guard enforces 0.0\\% breaches in 2.56 ns native C++20 "
    "(3.28 us via Python ctypes, 4.8x--180x faster than OSQP/CVXPY). On real UCI 6-Axis Robot collisions and 55-channel NASA Mars "
    "Science Laboratory (MSL Curiosity Rover) telemetry (73,715 windows), Sentinel ONNX ranks \\#1 in strict Point-F1 (0.9672 and "
    "0.1586), Range-F1 (0.2301), and ROC-AUC (0.8768 and 0.6870) at 9.0x lower RAM (58.2--58.5 MB vs. 521--528 MB). Across "
    "EtherCAT (12.50 ns), CAN-FD, Surgical TSN (802.1Qbv), NASA Europa Clipper CCSDS (22.68 ns), and Mars Burckhardt regolith "
    "rover slip RK4 (11.00 ns), C++20 guards achieve 100.0\\% interception of malformed, replay, and valid-syntax unsafe commands "
    "at 0.0\\% false-positive rate."
)

COMMON_COLORS = r"""
\definecolor{aryoblue}{HTML}{0F3D6E}
\definecolor{aryocrimson}{HTML}{B8293D}
\definecolor{aryotint}{HTML}{EBF3FA}
\definecolor{slatebar}{HTML}{8A9BAE}
\definecolor{aryogreen}{HTML}{1B6B50}
\definecolor{aryogold}{HTML}{C68B17}
"""


def build_full_body(s1: Dict, s2: Dict, s3: Dict, s3b: Dict, s4: Dict, two_col: bool, mdpi_headings: bool = False, is_dossier: bool = False, is_usenix: bool = False) -> str:
    t_env = "table*" if two_col else "table"
    f_env = "figure*" if two_col else "figure"

    cbf = s1["cobot_1khz_cbf"]
    uci = s1["uci_6axis_robot"]
    ecat = s2["ethercat"]
    canfd = s2["canfd"]
    tsn = s2["surgical_tsn"]
    nat_ecat = s2["native_cpp20_ethercat_ns"]

    eur = s3["nasa_europa_clipper_parsing"]
    sec = s3["ccsds_stanag_security"]
    msl = s3b["models"]
    msl_w = s3b["wilcoxon_p_vs"]
    rov = s4

    sec_methods = "Materials and Methods" if mdpi_headings else "Two-Domain C++20 + ONNX Architecture, Theory, and Complexity"
    sec_results = "Results" if mdpi_headings else "Empirical Results Across Collaborative Robotics and Aerospace"
    sec_disc = "Discussion" if mdpi_headings else "Engineering Discussion, ECSS/ISO Standards Traceability, and Commissioning"
    sec_conc = "Conclusions" if mdpi_headings else "Conclusion"

    exec_block = ""
    if is_dossier:
        exec_block = r"""
\section{Executive Qualification Verdict for Aerospace and Robotics OEMs}
\begin{itemize}
  \item \textbf{Deterministic 1 kHz Cobot \& Mars Rover Safety:} Compiled C++20 \texttt{motion-guard} (\textbf{2.56 ns} native / \textbf{3.28 $\mu$s} Python FFI) and \texttt{ccsds-guard} rover-slip CBF (\textbf{11.00 ns} native / \textbf{0.73 $\mu$s} FFI) eliminate the \textbf{70.7\%} cobot and \textbf{58.0\%} Mars rollover breaches of static clamps while running \textbf{4.8$\times$--820$\times$} faster than \texttt{OSQP} and \texttt{CVXPY}.
  \item \textbf{9.0$\times$ Edge Memory Reduction on Real NASA MSL \& UCI Robot Corpora:} Single-threaded ONNX \texttt{xInfer} ranks \textbf{\#1} in strict Point-F1, Range-F1, PR-AUC, and ROC-AUC on both the \textbf{UCI 6-Axis Robot} (0.9672 F1, 10.27 $\mu$s) and \textbf{55-channel NASA Mars Curiosity Rover (MSL)} (0.1586 Pt-F1, 0.2301 Rng-F1, 0.6870 ROC, 21.99 $\mu$s) inside \textbf{58.2--58.5 MB} Peak RSS versus \textbf{521.6--527.7 MB} for PyTorch SOTA baselines.
  \item \textbf{100.0\% Semantic-Physics Interception at 0.0\% FPR:} Across EtherCAT (\textbf{12.50 ns}), CAN-FD, IEEE 802.1Qbv Surgical TSN, NASA Europa Clipper CCSDS (\textbf{22.68 ns}), and NATO STANAG 4586, compiled C++20 guards catch \textbf{100.0\%} of malformed, anti-replay, and protocol-valid unsafe actuations where \texttt{spacepackets}, \texttt{ccsdspy}, and \texttt{python-can} catch \textbf{0.0\%}.
  \item \textbf{Verified Lineage Continuity:} Extends CERN/Zenodo (\texttt{10.5281/zenodo.23598779})~\cite{saberifard2026zenodo}, SSRN (\texttt{10.2139/ssrn.7753821})~\cite{saberifard2026sentinel14d}, \texttt{Sentinel-50-CPS v1.0.0}~\cite{saberifard2026sentinel50}, \texttt{Sentinel-CPS-Qual v2.0}~\cite{saberifard2026qualv2}, and our companion OT/CPS benchmark~\cite{saberifard2026otcpsbench}.
\end{itemize}
"""

    usenix_ethics = ""
    if is_usenix:
        usenix_ethics = r"""
\section{Ethics Considerations and Open Science}
All experiments utilized publicly archived datasets (NASA Europa Clipper CCSDS test vectors, NASA JPL Mars Science Laboratory Curiosity Rover telemetry, and the UCI 6-Axis Industrial Robot corpus) alongside isolated virtualized bus traffic. Zero live spacecraft, flight networks, or clinical subjects were exposed. Reproducible source code and signed JSON scorecards accompany \texttt{Sentinel-50-CPS v1.0.0}~\cite{saberifard2026sentinel50} and \texttt{Sentinel-CPS-Qual v2.0}~\cite{saberifard2026qualv2}.
"""

    msl_order = [
        ("USAD", "USAD (KDD '20)", False),
        ("GDN", "GDN (AAAI '21)", False),
        ("TranAD", "TranAD (VLDB '22)", False),
        ("AnomalyTransformer", "AnomalyTrans. (ICLR '22)", False),
        ("Sentinel_MSL_ONNX", "Sentinel Command-ONNX (Ours)", True),
    ]
    msl_rows = []
    for k, lbl, is_ours in msl_order:
        m, h = msl[k]["metrics"], msl[k]["hardware"]
        pref = "\\rowcolor{aryotint} " if is_ours else ""
        nm = f"\\textbf{{{lbl}}}" if is_ours else lbl
        pt = f"\\textbf{{{m['point_f1']:.4f}}}" if is_ours else f"{m['point_f1']:.4f}"
        rn = f"\\textbf{{{m['range_f1_tatbul']:.4f}}}" if is_ours else f"{m['range_f1_tatbul']:.4f}"
        pr = f"\\textbf{{{m['pr_auc']:.4f}}}" if is_ours else f"{m['pr_auc']:.4f}"
        ro = f"\\textbf{{{m['roc_auc']:.4f}}}" if is_ours else f"{m['roc_auc']:.4f}"
        la = f"\\textbf{{{h['mean_us']:.2f}}}" if is_ours else f"{h['mean_us']:.2f}"
        rs = f"\\textbf{{{h['peak_rss_mb']:.1f}}}" if is_ours else f"{h['peak_rss_mb']:.1f}"
        msl_rows.append(
            f"{pref}{nm} & {pt} & {m['event_f1']:.4f} & {rn} & {pr} & {ro} & "
            f"{la} & {h['p99_us']:.1f} & {rs} & {m['legacy_pa_f1_ref']:.4f} \\\\"
        )
    msl_rows_str = "\n".join(msl_rows)

    return rf"""
{exec_block}

\section{{Introduction}}
Safety-critical cyber-physical systems in orbital and planetary aerospace (\textbf{{CCSDS 133.0-B-2}} Space Packets~\cite{{ccsds133}}, \textbf{{CCSDS 232.0-B-4}} Telecommand frames~\cite{{ccsds232}}, \textbf{{CCSDS 355.0-B-2}} Space Data Link Security~\cite{{ccsds355}}, \textbf{{NATO STANAG 4586}} UAV links~\cite{{stanag4586}}) and high-speed collaborative and surgical robotics (\textbf{{ISO/TS 15066}}~\cite{{isots15066}}, \textbf{{ISO 10218-1}}~\cite{{iso10218}}, \textbf{{IEEE 802.1Qbv}} Time-Sensitive Networking~\cite{{ieee8021qbv}}, non-IP L2 EtherCAT \texttt{{0x88A4}}~\cite{{iec61158}}, and SocketCAN/CAN-FD~\cite{{iso11898}}) operate under uncompromising real-time and functional-safety invariants~\cite{{ecss40c,iec61508}}. In a $1$~kHz collaborative-robotic servo loop ($1,000~\mu$s cycle budget), a surgical teleoperation link, or an autonomous spacecraft/rover controller, a safety filter must guarantee physical forward invariance without dynamic heap allocation, garbage-collection pauses, or iterative solver divergence.

However, contemporary aerospace and robotics security research remains fragmented across three mutually incompatible silos:
\begin{{enumerate}}
  \item \textbf{{Iterative Online QP-CBF Solvers:}} Control Barrier Function Quadratic Programs (QP-CBFs)~\cite{{ames2017cbf,ames2019cbf,singletary2021comparative}} solved via operator-splitting (\textbf{{OSQP}}~\cite{{stellato2020osqp}}), interior-point conic solvers (\textbf{{CVXPY/Clarabel}}~\cite{{diamond2016cvxpy,goulart2024clarabel}}), or sequential quadratic programming (\textbf{{SciPy SLSQP}}) provide formal safety, yet incur tens to thousands of microseconds per control tick and suffer tail-latency deadline misses on embedded processors.
  \item \textbf{{Heavyweight Deep Learning Telemetry Detectors:}} Multivariate anomaly detectors---\textbf{{Telemanom}}~\cite{{hundman2018telemanom}}, \textbf{{OmniAnomaly}}~\cite{{su2019omnianomaly}}, \textbf{{USAD}}~\cite{{audibert2020usad}}, \textbf{{GDN}}~\cite{{deng2021gdn}}, \textbf{{TranAD}}~\cite{{tuli2022tranad}}, and \textbf{{Anomaly Transformer}}~\cite{{xu2022anomaly}}---demand $>520$~MB of PyTorch runtime memory, treat command bits and continuous telemetry symmetrically, and rely on inflated Point-Adjusted F1 (\texttt{{PA-F1}}) reporting~\cite{{tatbul2018range,kim2022towards}}.
  \item \textbf{{Syntax-Only Aerospace and Motion Bus Parsers:}} Flight/ground packet libraries such as \textbf{{\texttt{{spacepackets}}}}~\cite{{agnihotri2020spacepackets}}, \textbf{{\texttt{{ccsdspy}}}}~\cite{{ccsdspy2023}}, and \textbf{{\texttt{{python-can}}}} validate bit-level framing, but pass $100\%$ of syntactically valid commands that violate physical torque, surgical Keep-Out-Zone (KOZ), or orbital kinematic envelopes.
\end{{enumerate}}

In our prior research program---establishing the sovereign sub-microsecond kernel and C++20 cartridge architecture of \textbf{{Blackbox Sentinel}} (CERN/Zenodo \texttt{{10.5281/zenodo.23598779}})~\cite{{saberifard2026zenodo}}, formalizing the 14-dimensional deterministic verification workbench of \textbf{{Sentinel-Lab}} (SSRN \texttt{{10.2139/ssrn.7753821}})~\cite{{saberifard2026sentinel14d}}, publishing the 50-artifact open-access \textbf{{Sentinel-50-CPS v1.0.0}} forensic corpus~\cite{{saberifard2026sentinel50}}, demonstrating 36/36 pre-certification qualification in \textbf{{Sentinel-CPS-Qual v2.0}}~\cite{{saberifard2026qualv2}}, and benchmarking industrial OT/SCADA detectors in our companion study~\cite{{saberifard2026otcpsbench}}---we established the foundations of sovereign cyber-physical defense. In this paper, we extend this methodology to \textbf{{Aerospace Telecommand and Collaborative Robotics}} by introducing a strictly isolated, same-machine empirical benchmark comparing compiled C++20 \textbf{{\texttt{{ccsds-guard}}}} (\texttt{{libccsds\_guard.so}}) and \textbf{{\texttt{{motion-guard}}}} (\texttt{{libmotion\_guard.so}}) paired with single-threaded CPU ONNX predictors (\textbf{{\texttt{{xInfer}}}}) against \textbf{{nine external solvers, parsers, and deep learning baselines}} under \texttt{{taskset -c 0}} single-core pinning and kernel \texttt{{VmHWM}} memory accounting.

Our contributions are fivefold:
\begin{{itemize}}
  \item \textbf{{Unified Two-Domain Same-Machine Benchmark Suite:}} We evaluate six complementary workloads spanning \emph{{Track 5A}} ($1$~kHz ISO/TS~15066 cobot CBF control, real \textbf{{UCI 6-Axis Robot}} collisions~\cite{{ucirobot1999}}, L2 EtherCAT \texttt{{0x88A4}}, CAN-FD, and IEEE~802.1Qbv Surgical TSN) and \emph{{Track 5B}} (\textbf{{NASA Europa Clipper}} CCSDS packets~\cite{{ccsdspy2023}}, CCSDS TC/SDLS + \textbf{{NATO STANAG 4586}}, 55-channel \textbf{{NASA MSL Curiosity Rover}} telemetry~\cite{{hundman2018telemanom}}, and Mars Burckhardt regolith slip RK4).
  \item \textbf{{Analytical C++20 CBF Equivalence and Four Formal Theorems:}} We prove closed-form $O(1)$ equivalence to 1-DOF box-constrained QP-CBFs, Burckhardt Martian regolith rollover invariance, Surgical TSN 3D KOZ invariance, and command-conditioned spacecraft telemetry variance reduction.
  \item \textbf{{Sub-30 ns C++20 Determinism vs.\ QP-CBF Solvers:}} We demonstrate that \texttt{{motion-guard}} ($2.56$~ns native C++20, $3.28~\mu$s Python FFI) and \texttt{{ccsds-guard}} rover-slip CBF ($11.00$~ns native, $0.73~\mu$s FFI) eliminate the $70.7\%$ cobot and $58.0\%$ Mars rollover breaches of static clamps while running $4.8\times$--$821\times$ faster than OSQP and CVXPY (which misses $2.1\%$ of $1$~kHz deadlines).
  \item \textbf{{\#1 Non-Inflated Accuracy on Real UCI Robot \& NASA MSL Telemetry at 9.0$\times$ Lower RAM:}} Single-threaded ONNX \texttt{{xInfer}} ranks \#1 in strict Point-F1 on both the UCI 6-Axis Robot ($0.9672$ at $10.27~\mu$s) and 55-channel NASA MSL Curiosity Rover ($0.1586$ Pt-F1, $0.2301$ Rng-F1, $0.6870$ ROC at $21.99~\mu$s) inside $58.2$--$58.5$~MB RSS versus $521.6$--$527.7$~MB for PyTorch baselines.
  \item \textbf{{100.0\% Semantic-Physics Interception Across Five Aerospace \& Motion Protocols:}} Compiled C++20 guards achieve $100.0\%$ catch rates at $0.0\%$ benign FPR across EtherCAT ($12.50$~ns), CAN-FD, Surgical TSN, CCSDS ($22.68$~ns), and STANAG~4586 where \texttt{{spacepackets}}, \texttt{{ccsdspy}}, and \texttt{{python-can}} catch $0.0\%$ of valid-syntax unsafe commands.
\end{{itemize}}

\section{{Research History and Related Work}}

\subsection{{Era I (1990--2014): Space Packet Standards, Flight Frameworks, and Industrial Fieldbuses}}
Spacecraft telecommand (TC) and telemetry (TM) architectures were standardized through the CCSDS 133.0-B-2 Space Packet Protocol~\cite{{ccsds133}} and CCSDS 232.0-B-4 TC Space Data Link Protocol~\cite{{ccsds232}}, complemented by NASA's open-source Core Flight System (cFS) software bus~\cite{{mccomas2015cfs}} and ESA's ECSS-E-ST-40C flight-software verification standard~\cite{{ecss40c}}. For unmanned aerial vehicles, NATO STANAG~4586~\cite{{stanag4586}} established standardized Data Link Interface (DLI) command framing. Historically, satellite and UAV links relied on obscurity rather than cryptographic or physical-invariant validation, a vulnerability exposed by Humphreys et al.'s portable civilian GPS spoofer~\cite{{humphreys2008assessing}}, Pavur et al.'s satellite broadband interception studies~\cite{{pavur2020whispers}}, and Falco's taxonomy of space-system cyber threats~\cite{{falco2021space}}. Only recently did CCSDS 355.0-B-2 Space Data Link Security (SDLS)~\cite{{ccsds355}} mandate Security Parameter Index (SPI) headers and anti-replay sequence windows.

In parallel, industrial robotics and servo motion control evolved away from best-effort Ethernet toward deterministic fieldbuses: IEC~61158 L2 EtherCAT (\texttt{{0x88A4}})~\cite{{iec61158}} utilizing on-the-fly Working Counter (WKC) datagram processing, and ISO~11898 Controller Area Network with Flexible Data-Rate (CAN-FD)~\cite{{iso11898}}. Open-source libraries such as \texttt{{spacepackets}}~\cite{{agnihotri2020spacepackets}}, NASA's \texttt{{ccsdspy}}~\cite{{ccsdspy2023}}, and \texttt{{python-can}} simplified ground-station and robotic bus decoding, yet remained purely syntactic dissectors devoid of kinematic or biomechanical safety checks.

\subsection{{Era II (2015--2020): ISO/TS 15066 Collaborative Robotics, Surgical TSN, and Rover Terramechanics}}
As robots transitioned out of fenced cages into shared human workspaces (governed by ISO~10218-1~\cite{{iso10218}} and ISO/TS~15066~\cite{{isots15066}}) and robot-assisted minimally invasive surgery~\cite{{taylor2016medical}}, safety requirements tightened from coarse emergency stops to sub-millisecond biomechanical force, velocity, and torque envelopes. Haddadin et al.~\cite{{haddadin2017robot}} cataloged human-robot collision biomechanics, while IEEE~802.1Qbv Time-Sensitive Networking (TSN)~\cite{{ieee8021qbv}} introduced sub-$500~\mu$s time-gated scheduling for telesurgery. Concurrently, Robot Operating System~2 (ROS~2)~\cite{{macenski2022ros2}} standardized DDS middleware for robotics, yet default ROS~2 joint-limit filters rely on static saturation clamps that ignore stopping distance. In planetary robotics, Iagnemma and Dubowsky~\cite{{iagnemma2004online}} and Burckhardt~\cite{{burckhardt1993fahrwerk}} demonstrated that rovers traversing loose Martian regolith face coupled wheel-slip sinkage and steep-slope rollover hazards requiring continuous terrain-traction monitoring.

\subsection{{Era III (2017--2024): Online QP-CBF Solvers and Spacecraft Deep Anomaly Detection}}
To replace naive static clamps with provable forward invariance, Ames et al.~\cite{{ames2017cbf,ames2019cbf}} and Singletary et al.~\cite{{singletary2021comparative}} formulated Control Barrier Function Quadratic Programs (QP-CBFs), solved online at each control tick using operator-splitting (\textbf{{OSQP}}~\cite{{stellato2020osqp}}) or interior-point conic solvers (\textbf{{CVXPY/Clarabel}}~\cite{{diamond2016cvxpy,goulart2024clarabel}}). While mathematically general, embedding Python/C QP solvers inside a $1$~kHz ($1,000~\mu$s) servo loop introduces iterative convergence jitter, solver-setup overhead, and dynamic memory allocation forbidden by ECSS-E-ST-40C~\cite{{ecss40c}} and IEC~61508 SIL-3~\cite{{iec61508}}.

Simultaneously, the release of the NASA Mars Science Laboratory (\textbf{{MSL Curiosity Rover}}) and SMAP telemetry dataset by Hundman et al.\ (\emph{{KDD}} 2018, \textbf{{Telemanom}})~\cite{{hundman2018telemanom}}, the UCI 6-Axis Robot Execution Failures dataset~\cite{{ucirobot1999}}, and the CMU ALFA UAV fault dataset~\cite{{keipour2021alfa}} catalyzed deep learning telemetry monitors: \textbf{{OmniAnomaly}}~\cite{{su2019omnianomaly}}, \textbf{{USAD}}~\cite{{audibert2020usad}}, \textbf{{GDN}}~\cite{{deng2021gdn}}, \textbf{{TranAD}}~\cite{{tuli2022tranad}}, and \textbf{{Anomaly Transformer}}~\cite{{xu2022anomaly}}. However, Tatbul et al.~\cite{{tatbul2018range}} and Kim et al.~\cite{{kim2022towards}} proved that widespread Point-Adjusted F1 (\texttt{{PA-F1}}) scoring inflates weak detectors above $0.90$ on long NASA MSL anomaly windows, while PyTorch runtimes consume $>520$~MB of RAM.

\subsection{{Era IV (2025--2026): Sovereign C++20 Safety Cartridges, Command-Conditioned ONNX, and the Blackbox Sentinel Lineage}}
Era~IV unifies formal Nagumo CBFs~\cite{{ames2017cbf}}, finite-sample Split-Conformal prediction~\cite{{vovk2005conformal,romano2019conformal}}, and zero-allocation compiled C++20 + single-threaded ONNX execution. Our prior publications established the five pillars of this sovereign research program:
\begin{{itemize}}
  \item \textbf{{Blackbox Sentinel Core Architecture (CERN/Zenodo \texttt{{10.5281/zenodo.23598779}})~\cite{{saberifard2026zenodo}}:}} Introduced sub-microsecond kernel containment and zero-allocation C++20 deterministic safety cartridges (\texttt{{ccsds-guard}}, \texttt{{motion-guard}}, \texttt{{ics-guard}}, \texttt{{net-guard}}) anchored in TPM~2.0 \texttt{{.slab}} vaults.
  \item \textbf{{14-Dimensional Sentinel-Lab Workbench (SSRN \texttt{{10.2139/ssrn.7753821}})~\cite{{saberifard2026sentinel14d}}:}} Formalized 14-dimensional verification across live digital twins, survival hazard forecasting, conformal OOD routing, neural Shapley XAI, counterfactual CBF recovery, physics-disentangled $\beta$-VAEs, and neuro-symbolic GenAI copilot governance.
  \item \textbf{{\texttt{{Sentinel-50-CPS v1.0.0}} Open Benchmark Suite~\cite{{saberifard2026sentinel50}}:}} Released 50 verified multi-protocol cyber-physical forensic captures under CC-BY-4.0 on Zenodo and HuggingFace.
  \item \textbf{{\texttt{{Sentinel-CPS-Qual v2.0}} Deep Six-Layer Qualification Platform~\cite{{saberifard2026qualv2}}:}} Verified 36/36 atomic qualification test cases across four nonlinear RK4 plants and true OS \texttt{{SIGKILL}} watchdog failover ($4.70$~ms).
  \item \textbf{{Companion Same-Machine OT \& HIL CPS Benchmark~\cite{{saberifard2026otcpsbench}}:}} Established our pinned \texttt{{taskset -c 0}} and kernel \texttt{{VmHWM}} methodology across HAI~23.05, BATADAL, SKAB, 4SICS, and ELECTRON IEC-104.
\end{{itemize}}
Table~\ref{{tab:p5_pos}} contrasts our sovereign aerospace and robotics stack against all prior eras across ten architectural criteria, and Table~\ref{{tab:p5_corpora}} details the six evaluation workloads executed in this study.

\begin{{{t_env}}}[htbp]
\centering
\caption{{Comprehensive Research-Lineage Positioning Across Aerospace Telecommand, Collaborative Robotics, and Deep Telemetry Systems}}
\label{{tab:p5_pos}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llcccccccc}}
\toprule
Era / Silo & Representative System & Wire/Bus Parse & Anti-Replay / SPI & Physical CBF Safety & 1 kHz ($<1$ ms) Guarantee & 0 B Heap Alloc & Command-Cond. AI & RAM $<60$ MB & Non-Inflated Eval \\
\midrule
Era I (Aerospace) & \texttt{{spacepackets}}~\cite{{agnihotri2020spacepackets}} & \checkmark & $\times$ & $\times$ & \checkmark & $\times$ & $\times$ & $\times$ & N/A \\
Era I (Aerospace) & NASA \texttt{{ccsdspy}}~\cite{{ccsdspy2023}} & \checkmark & $\times$ & $\times$ & \checkmark & $\times$ & $\times$ & $\times$ & N/A \\
Era II (Motion) & Official \texttt{{python-can 4.6.1}} & \checkmark & $\times$ & $\times$ & \checkmark & $\times$ & $\times$ & $\times$ & N/A \\
Era II (Robotics) & Static ROS 2 Clamp~\cite{{macenski2022ros2}} & $\times$ & $\times$ & $\times$ (70.7\% breach) & \checkmark & \checkmark & $\times$ & $\times$ & N/A \\
Era III (QP-CBF) & \texttt{{OSQP}}~\cite{{stellato2020osqp}} & $\times$ & $\times$ & \checkmark (0\% breach) & \checkmark (82 $\mu$s P99) & $\times$ & $\times$ & $\times$ & N/A \\
Era III (QP-CBF) & \texttt{{CVXPY (Clarabel)}}~\cite{{diamond2016cvxpy,goulart2024clarabel}} & $\times$ & $\times$ & \checkmark (0\% breach) & $\times$ (2.1\% miss) & $\times$ & $\times$ & $\times$ & N/A \\
Era III (QP-CBF) & \texttt{{SciPy SLSQP}} & $\times$ & $\times$ & \checkmark (0\% breach) & \checkmark (286 $\mu$s P99) & $\times$ & $\times$ & $\times$ & N/A \\
Era III (Deep AI) & USAD ('20) / GDN ('21)~\cite{{audibert2020usad,deng2021gdn}} & $\times$ & $\times$ & $\times$ & \checkmark & $\times$ & $\times$ & $\times$ ($>521$ MB) & $\times$ (PA-F1*) \\
Era III (Deep AI) & TranAD ('22) / AnomTrans ('22)~\cite{{tuli2022tranad,xu2022anomaly}} & $\times$ & $\times$ & $\times$ & \checkmark & $\times$ & $\times$ & $\times$ ($>527$ MB) & $\times$ (PA-F1*) \\
\rowcolor{{aryotint}} \textbf{{Era IV (Ours)}} & \textbf{{Blackbox Sentinel~\cite{{saberifard2026zenodo,saberifard2026sentinel14d,saberifard2026qualv2}}}} & \textbf{{\checkmark}} & \textbf{{\checkmark}} & \textbf{{\checkmark (0\% breach)}} & \textbf{{\checkmark (2.56--22.7 ns)}} & \textbf{{\checkmark}} & \textbf{{\checkmark}} & \textbf{{\checkmark (58 MB)}} & \textbf{{\checkmark}} \\
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

\begin{{{t_env}}}[htbp]
\centering
\caption{{Taxonomy, Volume, and Zero-Leakage Evaluation Protocol of the Six Aerospace and Collaborative Robotics Workloads}}
\label{{tab:p5_corpora}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llccccc}}
\toprule
Track & Benchmark Corpus & Domain / Standard & Dim / Volume & Cycle / Rate & Threat / Fault Model & Zero-Leakage Split / Protocol \\
\midrule
5A-1 & \textbf{{1 kHz Cobot CBF}} & ISO/TS 15066~\cite{{isots15066}} & 2-DOF / 1,000 ticks & 1 kHz (1 ms) & $\pm 240$ N$\cdot$m torque surge ($>2.5$ m/s) & Closed-loop RK4/Euler on pinned Core 0 \\
5A-1 & \textbf{{UCI 6-Axis Robot}}~\cite{{ucirobot1999}} & Force/Torque Collisions & 15$\times$6 (90D) / 369 blks & 107.5 KB & Obstruction, collision, normal grasp & Non-overlapping \texttt{{lp1/lp4}} clean $\rightarrow$ \texttt{{lp5}} test \\
5A-2 & \textbf{{Motion Buses}} & EtherCAT / CAN-FD / TSN & 9,000 frames / 3 buses & 1 ms 802.1Qbv & WKC tamper, CAN-ID, $+3$ ms jitter, 3D KOZ & 60\% benign, 20\% malformed, 20\% valid-unsafe \\
5B-1 & \textbf{{Europa Clipper}}~\cite{{ccsdspy2023}} & NASA CCSDS 133.0-B-2 & 12,000 pkts / 530 KB & Binary Wire & Mission \texttt{{apid01216--01232.tlm}} decode & Isolated \texttt{{taskset -c 0}} throughput \& CRC-16 \\
5B-1 & \textbf{{CCSDS/STANAG Sec.}} & CCSDS 232/355 \& STANAG 4586 & 960 frames / 4 epochs & Monotonic VC & Truncated, anti-replay, SPI=0, $+50$ km GPS & 4$\times$240 session epochs (zero uint8 wrap bias) \\
5B-2 & \textbf{{NASA MSL Rover}}~\cite{{hundman2018telemanom}} & Mars Curiosity Rover (JPL) & 55 ch / 29.58 MB & 131,993 rows & 7,766 labeled rover actuator/sensor faults & Chronological 80/20 \texttt{{MSL\_train}} $\rightarrow$ \texttt{{MSL\_test}} \\
5B-3 & \textbf{{Mars Regolith CBF}} & Burckhardt RK4 ($g=3.721$) & 6-State / 600 ticks & 50 Hz (20 ms) & Loose sand slip ($>65\%$) \& $>32^\circ$ rollover & Coupled C++20 RK4 terrain integration \\
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

\section{{{sec_methods}}}

\subsection{{Two-Domain Sovereign C++20 and ONNX Architecture}}
Figure~\ref{{fig:p5_arch}} depicts the unified Project~5 architecture linking compiled C++20 \texttt{{libccsds\_guard.so}} and \texttt{{libmotion\_guard.so}} via our zero-touch C-ABI shim (\texttt{{libaero\_motion\_c\_bridge.so}}) alongside single-threaded CPU ONNX \texttt{{xInfer}} models.

\begin{{{f_env}}}[htbp]
\centering
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tikzpicture}}[
  node distance=0.75cm and 0.9cm,
  box/.style={{rectangle, rounded corners=3pt, draw=aryoblue, thick, fill=aryotint, text width=3.3cm, align=center, minimum height=1.15cm, font=\scriptsize}},
  p1/.style={{rectangle, rounded corners=3pt, draw=aryocrimson, very thick, fill=red!6, text width=3.8cm, align=center, minimum height=1.25cm, font=\scriptsize}},
  p2/.style={{rectangle, rounded corners=3pt, draw=aryogreen, very thick, fill=green!6, text width=3.8cm, align=center, minimum height=1.25cm, font=\scriptsize}},
  outb/.style={{rectangle, rounded corners=3pt, draw=black!70, thick, fill=gray!10, text width=3.2cm, align=center, minimum height=1.15cm, font=\scriptsize}},
  arr/.style={{-{{Stealth[length=2.4mm]}}, thick, draw=black!75}}
]
  \node[box] (in) {{\textbf{{Aerospace \& Motion Streams}}\\CCSDS 133/232, STANAG 4586,\\EtherCAT \texttt{{0x88A4}}, CAN-FD, TSN}};
  \node[p1, above right=0.15cm and 1.0cm of in] (aero) {{\textbf{{C++20 \texttt{{libccsds\_guard.so}}}}\\TC/SDLS SPI + CRC16 (\textbf{{22.68 ns}})\\128-Bit Anti-Replay + GPS Spoof\\Mars Burckhardt RK4 Slip (\textbf{{11.00 ns}})}};
  \node[p2, below right=0.15cm and 1.0cm of in] (mot) {{\textbf{{C++20 \texttt{{libmotion\_guard.so}}}}\\EtherCAT (\textbf{{12.50 ns}}) \& CAN-FD\\Surgical TSN 802.1Qbv + 3D KOZ\\ISO/TS 15066 Motion CBF (\textbf{{2.56 ns}})}};
  \node[box, right=1.0cm of aero, yshift=-0.75cm, text width=3.5cm] (onnx) {{\textbf{{1-Thread ONNX \texttt{{xInfer}}}}\\Command-Conditioned MSL TCN\\\& UCI 6-Axis Force Autoencoder\\(\textbf{{10.3--22.0 $\mu$s}}, \textbf{{58 MB}} RSS)}};
  \node[outb, right=0.9cm of onnx] (out) {{\textbf{{Deterministic Interlock}}\\0.0\% Cobot/Rover Breach\\0.0\% Deadline Miss\\Immutable \texttt{{.slab}} Audit}};

  \draw[arr] (in.east) -- ++(0.38,0) |- (aero.west);
  \draw[arr] (in.east) -- ++(0.38,0) |- (mot.west);
  \draw[arr] (aero.east) -| (onnx.north);
  \draw[arr] (mot.east) -| (onnx.south);
  \draw[arr] (onnx.east) -- (out.west);
\end{{tikzpicture}}%
}}
\caption{{Two-Domain Aerospace (\texttt{{libccsds\_guard.so}}) and Collaborative Robotics (\texttt{{libmotion\_guard.so}}) C++20 Architecture paired with single-threaded ONNX \texttt{{xInfer}} predictors.}}
\label{{fig:p5_arch}}
\end{{{f_env}}}

\subsection{{Theoretical Safety Guarantees and Full Mathematical Proofs}}
\begin{{ptheorem}}[Closed-Form Analytical Equivalence to 1-DOF Box-Constrained QP-CBF]
\label{{thm:qp_equiv}}
Consider the quadratic program $\min_{{u \in [-u_{{\max}}, u_{{\max}}]}} \frac{{1}}{{2}}(u - u_{{\text{{des}}}})^2$ subject to the Nagumo velocity barrier constraints $\dot{{h}}_+(v, u) + \alpha h_+(v) \ge 0$ and $\dot{{h}}_-(v, u) + \alpha h_-(v) \ge 0$ for $h_{{\pm}}(v) = v_{{\max}} \mp v$ and $\dot{{v}} = u / m_{{\text{{eff}}}}$. The unique global optimum $u^*$ is given analytically in $O(1)$ time by
\begin{{equation}}
u^* = \operatorname{{clip}}\!\Big(u_{{\text{{des}}}},\; \max(-u_{{\max}}, -m_{{\text{{eff}}}}\alpha(v_{{\max}} + v)),\; \min(u_{{\max}}, m_{{\text{{eff}}}}\alpha(v_{{\max}} - v))\Big),
\end{{equation}}
matching iterative interior-point/ADMM solvers (\texttt{{OSQP}}, \texttt{{CVXPY/Clarabel}}) to machine precision while eliminating iterative solver divergence and dynamic heap allocation.
\end{{ptheorem}}
\begin{{proof}}
The objective $J(u) = \frac{{1}}{{2}}(u - u_{{\text{{des}}}})^2$ is strictly convex ($\nabla^2 J(u) = 1 > 0$) over the linear constraint intersection $\mathcal{{I}}(v) = [-u_{{\max}}, u_{{\max}}] \cap [-m_{{\text{{eff}}}}\alpha(v_{{\max}} + v),\, m_{{\text{{eff}}}}\alpha(v_{{\max}} - v)]$. Whenever $|v| \le v_{{\max}}$, $\mathcal{{I}}(v) = [l(v), u(v)]$ is non-empty and compact. By the Karush-Kuhn-Tucker (KKT) conditions $\nabla J(u^*) - \lambda_l + \lambda_u = 0$ with complementary slackness $\lambda_l(u^* - l(v)) = 0$ and $\lambda_u(u(v) - u^*) = 0$, the unique stationary point is $\operatorname{{clip}}(u_{{\text{{des}}}}, l(v), u(v))$, evaluated in three floating-point comparisons ($O(1)$ stack operations, $0$~B heap).
\end{{proof}}

\begin{{ptheorem}}[Burckhardt Granular-Soil Rover Rollover and Slip Invariance]
\label{{thm:rover}}
Let longitudinal wheel slip on Martian regolith ($g = 3.721\text{{ m/s}}^2$) be $\lambda = (v_w - v_x)/\max(|v_w|, |v_x|, \epsilon)$ with Burckhardt traction $\mu(\lambda) = c_1(1 - e^{{-c_2|\lambda|}}) - c_3|\lambda|$ and pitch barrier $h_{{\text{{tip}}}}(\theta) = \theta_{{\text{{crit}}}} - |\theta|$. Enforcing $\dot{{h}}_{{\text{{tip}}}} + \alpha_{{\text{{tip}}}} h_{{\text{{tip}}}} \ge 0 \iff |\dot{{\theta}}| \le \alpha_{{\text{{tip}}}}(\theta_{{\text{{crit}}}} - |\theta|)$ alongside $|\lambda| \le \lambda_{{\max}} = 0.65$ guarantees $|\theta(t)| \le \theta_{{\text{{crit}}}} = 32^\circ$ and $\mu(\lambda(t)) \ge \mu_{{\min}}\;\forall t \ge 0$.
\end{{ptheorem}}
\begin{{proof}}
Along any trajectory with $|\theta(0)| \le \theta_{{\text{{crit}}}}$, the differential inequality $\dot{{h}}_{{\text{{tip}}}}(t) \ge -\alpha_{{\text{{tip}}}} h_{{\text{{tip}}}}(t)$ implies by Gronwall's comparison lemma that $h_{{\text{{tip}}}}(t) \ge h_{{\text{{tip}}}}(0)e^{{-\alpha_{{\text{{tip}}}} t}} \ge 0\;\forall t \ge 0$, preventing pitch excursion beyond $\theta_{{\text{{crit}}}}$. Simultaneously, bounding $|\lambda| \le \lambda_{{\max}}$ keeps the rover strictly inside the positive-slope traction regime of the Burckhardt curve $\mu(\lambda)$~\cite{{burckhardt1993fahrwerk,iagnemma2004online}}.
\end{{proof}}

\begin{{ptheorem}}[Surgical TSN 3D Keep-Out-Zone and 802.1Qbv Jitter Invariance]
\label{{thm:tsn}}
Let $p_{{\text{{tip}}}}(t), p_{{\text{{art}}}}(t) \in \mathbb{{R}}^3$ denote surgical scalpel and arterial coordinates arriving at PTP timestamp $t_k$. Enforcing $h_{{\text{{KOZ}}}}(p_{{\text{{tip}}}}, p_{{\text{{art}}}}) = \|p_{{\text{{tip}}}} - p_{{\text{{art}}}}\|_2^2 - r_{{\text{{KOZ}}}}^2 \ge 0$ ($r_{{\text{{KOZ}}}} = 3.0\text{{ mm}}$) and $|(t_k - t_{{k-1}}) - T_{{\text{{nom}}}}| \le \Delta_{{\max}} = 500~\mu\text{{s}}$ ($T_{{\text{{nom}}}} = 1\text{{ ms}}$) guarantees both anatomical vessel clearance and bounded sample-and-hold phase lag.
\end{{ptheorem}}
\begin{{proof}}
Directly follows from evaluating $h_{{\text{{KOZ}}}} \ge 0$ and the IEEE~802.1Qbv arrival window $t_k - t_{{k-1}} \in [T_{{\text{{nom}}}} - \Delta_{{\max}}, T_{{\text{{nom}}}} + \Delta_{{\max}}]$ prior to committing servo setpoints; any violation trips \texttt{{MotionAirGap}} synchronously in $<450$~ns.
\end{{proof}}

\begin{{ptheorem}}[Command-Conditioned Spacecraft Telemetry Residual Variance Reduction]
\label{{thm:msl}}
Let $X_{{t,0}} \in \mathbb{{R}}$ denote continuous spacecraft telemetry and $C_t \in \{{0,1\}}^{{D-1}}$ denote concurrent discrete telecommand indicators. By the Law of Total Variance, conditioning the minimum-MSE causal predictor $\hat{{X}}_{{t,0}}(H_t, C_t) = \mathbb{{E}}[X_{{t,0}} \mid H_t, C_t]$ on both history $H_t = X_{{t-W:t-1}}$ and commands $C_t$ satisfies
\begin{{equation}}
\mathbb{{E}}\!\left[(X_{{t,0}} - \hat{{X}}_{{t,0}}(H_t, C_t))^2\right] = \mathbb{{E}}\!\left[(X_{{t,0}} - \hat{{X}}_{{t,0}}(H_t))^2\right] - \mathbb{{E}}\!\left[\operatorname{{Var}}(\mathbb{{E}}[X_{{t,0}} \mid H_t, C_t] \mid H_t)\right] \le \mathbb{{E}}\!\left[(X_{{t,0}} - \hat{{X}}_{{t,0}}(H_t))^2\right],
\end{{equation}}
strictly reducing benign calibration nonconformity variance during command maneuvers while preserving finite-sample Split-Conformal coverage $\mathbb{{P}}(\tilde{{S}}_{{\text{{test}}}} > \tau_{{\alpha}} \mid y = 0) \le \alpha$.
\end{{ptheorem}}
\begin{{proof}}
Decomposing $\operatorname{{Var}}(X_{{t,0}} \mid H_t) = \mathbb{{E}}[\operatorname{{Var}}(X_{{t,0}} \mid H_t, C_t) \mid H_t] + \operatorname{{Var}}(\mathbb{{E}}[X_{{t,0}} \mid H_t, C_t] \mid H_t)$ and taking expectations over $H_t$ yields the exact variance reduction $\mathbb{{E}}[\operatorname{{Var}}(\mathbb{{E}}[X_{{t,0}} \mid H_t, C_t] \mid H_t)] > 0$ whenever telecommands $C_t$ induce non-zero state transitions. Finite-sample false-alarm coverage $\le \alpha$ follows from order-statistic exchangeability on $\mathcal{{D}}_{{\text{{cal}}}}$~\cite{{vovk2005conformal,romano2019conformal}}.
\end{{proof}}

\subsection{{Asymptotic Complexity and Online Execution Algorithms}}
Table~\ref{{tab:p5_comp}} compares the asymptotic per-step complexity, heap allocation, and $1$~kHz deadline consumption across all benchmarked solvers, parsers, and neural detectors. Algorithms~\ref{{alg:p5}} and \ref{{alg:p5_msl}} formalize online C++20 wire/CBF enforcement and command-conditioned ONNX calibration.

\begin{{{t_env}}}[htbp]
\centering
\caption{{Asymptotic Complexity, Dynamic Heap Allocation, and 1 kHz ($1,000~\mu$s) Real-Time Margin Across Project 5 Systems}}
\label{{tab:p5_comp}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccccc}}
\toprule
System / Solver & Runtime Stack & Per-Tick Complexity & Dynamic Heap Alloc & Isolated RSS (MB) & 1 kHz (1 ms) Margin \\
\midrule
\texttt{{CVXPY (Clarabel)}}~\cite{{diamond2016cvxpy,goulart2024clarabel}} & Python DSL + Rust Conic IPM & $O(k_{{\text{{IPM}}}} n^3)$ + Canon. & High (Param Rebuild) & 108.7--112.6 & \textcolor{{aryocrimson}}{{$-11.5\%$ (1,115 $\mu$s P99)}} \\
\texttt{{SciPy SLSQP}} & Python + Fortran Kraft SQP & $O(k_{{\text{{SQP}}}} n^3)$ + Finite-Diff & Moderate & 106.7 & 71.4\% (285.6 $\mu$s P99) \\
\texttt{{OSQP}}~\cite{{stellato2020osqp}} & C ADMM Operator Splitting & $O(k_{{\text{{ADMM}}}} \text{{nnz}}(P,A))$ & Warm-Started CSC & 106.1--109.4 & 91.8\% (82.0 $\mu$s P99) \\
\texttt{{ccsdspy 2.1.0}}~\cite{{ccsdspy2023}} & Python Bitstruct Stream Load & $O(|B| \cdot F_{{\text{{bit}}}})$ & High (NumPy Arrays) & 114.9 & 49.3\% (507.1 $\mu$s P99) \\
\texttt{{spacepackets 0.32.0}}~\cite{{agnihotri2020spacepackets}} & Python Byte Unpack (No Security) & $O(1)$ Header Only & Python Objects & 113.5 & 99.7\% (2.97 $\mu$s P99) \\
PyTorch Deep AI (USAD/GDN/TranAD/AT) & Python + libtorch CPU Arena & $O(W^2 d + D K d)$ & $>520$ MB Arena & 521.6--527.7 & 74.2\%--86.8\% \\
\rowcolor{{aryotint}} \textbf{{Sentinel ONNX (\texttt{{xInfer}})}} & \textbf{{ONNXRuntime 1-Thread}} & \textbf{{$O(W D H)$ (Causal TCN)}} & \textbf{{Static Arena}} & \textbf{{58.2--58.5}} & \textbf{{97.8\%--99.0\% (10--22 $\mu$s)}} \\
\rowcolor{{aryotint}} \textbf{{\texttt{{motion-guard}} \& \texttt{{ccsds-guard}}}} & \textbf{{Native C++20 Shared ABI}} & \textbf{{$O(1)$ Analytical / Wire}} & \textbf{{0 B (Stack Only)}} & \textbf{{In-Process}} & \textbf{{99.999\% (2.56--22.7 ns)}} \\
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

\begin{{algorithm}}[t]
\caption{{Two-Domain Aerospace \& Robotics Real-Time Safety Execution}}
\label{{alg:p5}}
\KwIn{{Wire frame $f_t$ (CCSDS/STANAG/EtherCAT/CAN-FD/TSN) or state $(p_t, v_t, \theta_t, u_{{\text{{des}}}})$}}
\KwOut{{Safe command $u_t^*$, wire verdict $v_t$, latency $\delta_t$}}
\uIf{{frame $f_t$ is wire packet}}{{
  $v_t \leftarrow \texttt{{libccsds\_guard / libmotion\_guard.validate}}(f_t)$ \tcp*[r]{{12.5--22.7 ns C++20}}
}}
\Else{{
  $s_t \leftarrow \texttt{{MotionCbfGate / RoverSlipDetector.evaluate}}(p_t, v_t, \theta_t, u_{{\text{{des}}}})$ \tcp*[r]{{2.56--11.0 ns}}
  $u_t^* \leftarrow \operatorname{{AnalyticalNagumoProject}}(u_{{\text{{des}}}}, v_t, \theta_t)$ \KwRet{{$u_t^*$}}
}}
\end{{algorithm}}

\begin{{algorithm}}[t]
\caption{{Command-Conditioned MSL ONNX Calibration \& Isolated Core-0 Audit}}
\label{{alg:p5_msl}}
\KwIn{{Clean train windows $\mathcal{{D}}_{{\text{{tr}}}}$, clean cal $\mathcal{{D}}_{{\text{{cal}}}}$, test $\mathcal{{D}}_{{\text{{te}}}}$, conformal $\alpha=0.015$}}
\KwOut{{1-thread ONNX binary $\mathcal{{S}}_{{\text{{1T}}}}$, threshold $\tau_{{\alpha}}$, \texttt{{taskset -c 0}} metrics}}
Train causal TCN $f_{{\theta}}(X_{{t-W:t-1}}, C_t)$ predicting $\hat{{x}}_{{t,0}}$ from history + telecommands $C_t$\;
Embed $\tilde{{\mu}}_0 = \operatorname{{median}}(r_0(\mathcal{{D}}_{{\text{{cal}}}}))$ and $\tilde{{\sigma}}_0 = \operatorname{{IQR}}(r_0(\mathcal{{D}}_{{\text{{cal}}}}))$ into ONNX buffers\;
Export single-file \texttt{{opset 18}} ONNX \& compute EMA scores $\tilde{{s}}_i$ on $\mathcal{{D}}_{{\text{{cal}}}}$\;
$\tau_{{\alpha}} \leftarrow \operatorname{{Quantile}}(\{{\tilde{{s}}_i\}}_{{i=1}}^{{n_c}};\; \lceil(n_c+1)(1-\alpha)\rceil / n_c)$\;
Spawn isolated \texttt{{taskset -c 0}} subprocess to record \texttt{{VmHWM}} RSS \& P50/P99 latency\;
\end{{algorithm}}

\section{{{sec_results}}}

\subsection{{Track 5A: 1 kHz Cobot CBF Determinism, UCI 6-Axis Robot, and Motion Buses}}
Table~\ref{{tab:cobot_cbf}} and Figure~\ref{{fig:cobot_mars}} (left) report the isolated \texttt{{taskset -c 0}} comparison across all five $1$~kHz collaborative-robotics controllers. Because \textbf{{\texttt{{Static\_ROS2\_Clamp}}}} ignores velocity barrier forward invariance, sustained torque surges drive joint velocity past $v_{{\max}} = 2.5$~m/s across \textbf{{{cbf['Static_ROS2_Clamp']['safety_breach_pct']}\%}} of the trajectory. While \textbf{{\texttt{{CVXPY (Clarabel)}}}} prevents physical breaches, its conic solver averages \textbf{{{cbf['CVXPY_Clarabel_CBF']['mean_us']:.2f} $\mu$s}} with P99 latency reaching \textbf{{{cbf['CVXPY_Clarabel_CBF']['p99_us']:.2f} $\mu$s}}---missing \textbf{{{cbf['CVXPY_Clarabel_CBF']['deadline_1ms_miss_pct']}\%}} of hard $1$~kHz ($1,000~\mu$s) deadlines. \textbf{{\texttt{{SciPy SLSQP}}}} requires \textbf{{{cbf['SciPy_SLSQP_CBF']['mean_us']:.2f} $\mu$s}} (\textbf{{{cbf['SciPy_SLSQP_CBF']['p99_us']:.2f} $\mu$s}} P99) and \textbf{{\texttt{{OSQP}}}} requires \textbf{{{cbf['OSQP_QP_CBF']['mean_us']:.2f} $\mu$s}} (\textbf{{{cbf['OSQP_QP_CBF']['p99_us']:.2f} $\mu$s}} P99). In contrast, \textbf{{\texttt{{MotionGuard\_Cpp20}}}} enforces \textbf{{0.0\%}} safety breaches and \textbf{{0.0\%}} deadline misses in \textbf{{{cbf['MotionGuard_Cpp20']['mean_us']:.2f} $\mu$s}} mean (\textbf{{{cbf['MotionGuard_Cpp20']['p99_us']:.2f} $\mu$s}} P99) through Python \texttt{{ctypes}}---\textbf{{4.8$\times$}} faster than OSQP ($8.4\times$ lower P99) and \textbf{{180$\times$}} faster than CVXPY---and executes in \textbf{{{cbf['MotionGuard_Cpp20']['pure_cpp20_mean_ns']:.2f} ns}} natively in C++20 ($>6,100\times$ faster than OSQP).

\begin{{{t_env}}}[htbp]
\centering
\caption{{Track 5A-1: 1 kHz ($1,000~\mu$s Hard Deadline) ISO/TS 15066 Collaborative Robot CBF Solver Benchmark on Isolated Core 0}}
\label{{tab:cobot_cbf}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccccccc}}
\toprule
Controller / Solver & Mean Latency ($\mu$s) & P50 ($\mu$s) & P99 ($\mu$s) & Pure C++20 Kernel & 1 kHz Miss Rate (\%) & ISO/TS 15066 Breach (\%) & Peak RSS (MB) \\
\midrule
\texttt{{Static\_ROS2\_Clamp}} & {cbf['Static_ROS2_Clamp']['mean_us']:.2f} & {cbf['Static_ROS2_Clamp']['p50_us']:.2f} & {cbf['Static_ROS2_Clamp']['p99_us']:.2f} & --- & 0.0\% & \textcolor{{aryocrimson}}{{\textbf{{{cbf['Static_ROS2_Clamp']['safety_breach_pct']}\% (FAIL)}}}} & {cbf['Static_ROS2_Clamp']['peak_rss_mb']:.1f} \\
\texttt{{CVXPY\_Clarabel\_CBF}}~\cite{{diamond2016cvxpy,goulart2024clarabel}} & {cbf['CVXPY_Clarabel_CBF']['mean_us']:.2f} & {cbf['CVXPY_Clarabel_CBF']['p50_us']:.2f} & {cbf['CVXPY_Clarabel_CBF']['p99_us']:.2f} & --- & \textcolor{{aryocrimson}}{{\textbf{{{cbf['CVXPY_Clarabel_CBF']['deadline_1ms_miss_pct']}\% (MISS)}}}} & 0.0\% & {cbf['CVXPY_Clarabel_CBF']['peak_rss_mb']:.1f} \\
\texttt{{SciPy\_SLSQP\_CBF}} & {cbf['SciPy_SLSQP_CBF']['mean_us']:.2f} & {cbf['SciPy_SLSQP_CBF']['p50_us']:.2f} & {cbf['SciPy_SLSQP_CBF']['p99_us']:.2f} & --- & 0.0\% & 0.0\% & {cbf['SciPy_SLSQP_CBF']['peak_rss_mb']:.1f} \\
\texttt{{OSQP\_QP\_CBF}}~\cite{{stellato2020osqp}} & {cbf['OSQP_QP_CBF']['mean_us']:.2f} & {cbf['OSQP_QP_CBF']['p50_us']:.2f} & {cbf['OSQP_QP_CBF']['p99_us']:.2f} & --- & 0.0\% & 0.0\% & {cbf['OSQP_QP_CBF']['peak_rss_mb']:.1f} \\
\rowcolor{{aryotint}} \textbf{{\texttt{{MotionGuard\_Cpp20}} (Ours)}} & \textbf{{{cbf['MotionGuard_Cpp20']['mean_us']:.2f}}} & \textbf{{{cbf['MotionGuard_Cpp20']['p50_us']:.2f}}} & \textbf{{{cbf['MotionGuard_Cpp20']['p99_us']:.2f}}} & \textbf{{{cbf['MotionGuard_Cpp20']['pure_cpp20_mean_ns']:.2f} ns}} & \textbf{{0.0\%}} & \textbf{{0.0\% (SAFE)}} & \textbf{{{cbf['MotionGuard_Cpp20']['peak_rss_mb']:.1f}}} \\
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

Table~\ref{{tab:uci_wire}} and Figure~\ref{{fig:wire_catch}} summarize both the real hardware \textbf{{UCI 6-Axis Industrial Robot}} (\texttt{{lp1/lp4/lp5}}) collision benchmark and the three industrial motion buses (\textbf{{EtherCAT \texttt{{0x88A4}}}}, \textbf{{CAN-FD}}, and \textbf{{Surgical TSN 802.1Qbv}}). On the UCI 6-Axis Robot, \textbf{{\texttt{{MotionGuard\_xInfer\_ONNX}}}} outperforms \texttt{{USAD\_Robot}} across Point-F1 (\textbf{{{uci['MotionGuard_xInfer_ONNX']['metrics']['point_f1']:.4f}}} vs.\ {uci['USAD_Robot']['metrics']['point_f1']:.4f}), ROC-AUC (\textbf{{{uci['MotionGuard_xInfer_ONNX']['metrics']['roc_auc']:.4f}}} vs.\ {uci['USAD_Robot']['metrics']['roc_auc']:.4f}), and PR-AUC (\textbf{{{uci['MotionGuard_xInfer_ONNX']['metrics']['pr_auc']:.4f}}} vs.\ {uci['USAD_Robot']['metrics']['pr_auc']:.4f}) while executing \textbf{{2.6$\times$}} faster (\textbf{{{uci['MotionGuard_xInfer_ONNX']['hardware']['mean_us']:.2f} $\mu$s}}) at \textbf{{9.1$\times$}} smaller Peak RSS (\textbf{{{uci['MotionGuard_xInfer_ONNX']['hardware']['peak_rss_mb']:.1f} MB}} vs.\ {uci['USAD_Robot']['hardware']['peak_rss_mb']:.1f}~MB). Across all three motion buses, standard parsers (\texttt{{python-can}}, Python struct dissectors) catch \textbf{{0.0\%}} of RFC-compliant physically unsafe commands (joint surges, steer overrides, and $<3.0$~mm 3D artery KOZ intrusions), whereas \textbf{{\texttt{{motion-guard}} C++20}} intercepts \textbf{{100.0\%}} of both malformed/jitter and valid-syntax unsafe commands at \textbf{{0.0\%}} benign FPR (\textbf{{{nat_ecat['mean_ns']:.2f} ns}} native C++20 EtherCAT).

\begin{{{t_env}}}[htbp]
\centering
\caption{{Track 5A-2: Real UCI 6-Axis Robot Hardware Collision Detection (Top) and Industrial Motion Bus \& Surgical TSN Audit (Bottom)}}
\label{{tab:uci_wire}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llcccccc}}
\toprule
Benchmark / Bus & Engine / Model & Pt-F1 / Malformed & ROC / Valid-Syntax Unsafe & PR-AUC / Benign FPR & Mean Latency & P99 Latency & Peak RSS (MB) \\
\midrule
UCI 6-Axis Robot & \texttt{{USAD\_Robot}} (KDD '20) & {uci['USAD_Robot']['metrics']['point_f1']:.4f} & {uci['USAD_Robot']['metrics']['roc_auc']:.4f} & {uci['USAD_Robot']['metrics']['pr_auc']:.4f} & {uci['USAD_Robot']['hardware']['mean_us']:.2f} $\mu$s & {uci['USAD_Robot']['hardware']['p99_us']:.2f} $\mu$s & {uci['USAD_Robot']['hardware']['peak_rss_mb']:.1f} \\
\rowcolor{{aryotint}} \textbf{{UCI 6-Axis Robot}} & \textbf{{\texttt{{MotionGuard\_xInfer\_ONNX}}}} & \textbf{{{uci['MotionGuard_xInfer_ONNX']['metrics']['point_f1']:.4f}}} & \textbf{{{uci['MotionGuard_xInfer_ONNX']['metrics']['roc_auc']:.4f}}} & \textbf{{{uci['MotionGuard_xInfer_ONNX']['metrics']['pr_auc']:.4f}}} & \textbf{{{uci['MotionGuard_xInfer_ONNX']['hardware']['mean_us']:.2f} $\mu$s}} & \textbf{{{uci['MotionGuard_xInfer_ONNX']['hardware']['p99_us']:.2f} $\mu$s}} & \textbf{{{uci['MotionGuard_xInfer_ONNX']['hardware']['peak_rss_mb']:.1f}}} \\
\midrule
EtherCAT (\texttt{{0x88A4}}) & Python Struct Syntax & 100.0\% & 0.0\% & 0.0\% FPR & {ecat['python_syntax']['mean_us']:.3f} $\mu$s & {ecat['python_syntax']['p99_us']:.3f} $\mu$s & {ecat['python_syntax']['peak_rss_mb']:.1f} \\
\rowcolor{{aryotint}} \textbf{{EtherCAT (\texttt{{0x88A4}})}} & \textbf{{\texttt{{motion\_guard\_cpp20}}}} & \textbf{{100.0\%}} & \textbf{{100.0\%}} & \textbf{{0.0\% FPR}} & \textbf{{{ecat['motion_guard_cpp20']['mean_us']:.3f} $\mu$s ({nat_ecat['mean_ns']:.2f} ns C++)}} & \textbf{{{ecat['motion_guard_cpp20']['p99_us']:.3f} $\mu$s}} & \textbf{{{ecat['motion_guard_cpp20']['peak_rss_mb']:.1f}}} \\
SocketCAN / CAN-FD & Official \texttt{{python-can 4.6.1}} & 100.0\% & 0.0\% & 0.0\% FPR & {canfd['python_can']['mean_us']:.3f} $\mu$s & {canfd['python_can']['p99_us']:.3f} $\mu$s & {canfd['python_can']['peak_rss_mb']:.1f} \\
\rowcolor{{aryotint}} \textbf{{SocketCAN / CAN-FD}} & \textbf{{\texttt{{motion\_guard\_cpp20}}}} & \textbf{{100.0\%}} & \textbf{{100.0\%}} & \textbf{{0.0\% FPR}} & \textbf{{{canfd['motion_guard_cpp20']['mean_us']:.3f} $\mu$s}} & \textbf{{{canfd['motion_guard_cpp20']['p99_us']:.3f} $\mu$s}} & \textbf{{{canfd['motion_guard_cpp20']['peak_rss_mb']:.1f}}} \\
Surgical TSN (802.1Qbv) & Python PTP Jitter Syntax & 100.0\% & 0.0\% (KOZ blind) & 0.0\% FPR & {tsn['python_tsn_syntax']['mean_us']:.3f} $\mu$s & {tsn['python_tsn_syntax']['p99_us']:.3f} $\mu$s & {tsn['python_tsn_syntax']['peak_rss_mb']:.1f} \\
\rowcolor{{aryotint}} \textbf{{Surgical TSN (802.1Qbv)}} & \textbf{{\texttt{{motion\_guard\_cpp20}}}} & \textbf{{100.0\%}} & \textbf{{100.0\% (3D KOZ)}} & \textbf{{0.0\% FPR}} & \textbf{{{tsn['motion_guard_cpp20']['mean_us']:.3f} $\mu$s}} & \textbf{{{tsn['motion_guard_cpp20']['p99_us']:.3f} $\mu$s}} & \textbf{{{tsn['motion_guard_cpp20']['peak_rss_mb']:.1f}}} \\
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
  ybar, width=\textwidth, height=5.0cm, bar width=13pt,
  ylabel={{1 kHz Cobot P99 Latency ($\mu$s)}},
  symbolic x coords={{CVXPY,SLSQP,OSQP,MotionGuard}},
  xtick=data, xticklabel style={{font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0, ymax=1280, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=slatebar!75,draw=slatebar] coordinates {{ (CVXPY,{cbf['CVXPY_Clarabel_CBF']['p99_us']:.1f}) (SLSQP,{cbf['SciPy_SLSQP_CBF']['p99_us']:.1f}) (OSQP,{cbf['OSQP_QP_CBF']['p99_us']:.1f}) }};
\addplot[fill=aryoblue!90,draw=aryoblue] coordinates {{ (MotionGuard,{cbf['MotionGuard_Cpp20']['p99_us']:.2f}) }};
\legend{{Iterative QP Solvers,MotionGuard C++20 (9.73 $\mu$s FFI / 2.56 ns C++)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\hfill
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=5.0cm, bar width=14pt,
  ylabel={{Mars Rover CBF Mean Latency ($\mu$s)}},
  symbolic x coords={{CVXPY,OSQP,StaticClamp,CCSDSGuard}},
  xtick=data, xticklabel style={{font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0, ymax=690, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=slatebar!75,draw=slatebar] coordinates {{ (CVXPY,{rov['CVXPY_Rover_CBF']['mean_us']:.1f}) (OSQP,{rov['OSQP_Rover_CBF']['mean_us']:.2f}) (StaticClamp,{rov['Static_Wheel_Clamp']['mean_us']:.2f}) }};
\addplot[fill=aryocrimson!85,draw=aryocrimson] coordinates {{ (CCSDSGuard,{rov['CCSDSGuard_RoverSlip_Cpp20']['mean_us']:.2f}) }};
\legend{{External Baselines,CCSDSGuard C++20 (0.73 $\mu$s FFI / 11.0 ns C++)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\caption{{Left: Single-core P99 latency across $1$~kHz ISO/TS~15066 cobot CBF solvers (CVXPY exceeds the $1,000~\mu$s deadline). Right: Mean solve latency on Mars regolith Burckhardt RK4 rollover CBF ($g = 3.721\text{{ m/s}}^2$).}}
\label{{fig:cobot_mars}}
\end{{{f_env}}}

\begin{{{f_env}}}[htbp]
\centering
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=4.9cm, bar width=11pt,
  ylabel={{Valid-Syntax Unsafe Catch (\%)}},
  symbolic x coords={{EtherCAT,CAN-FD,SurgTSN,CCSDS-GPS}},
  xtick=data, xticklabel style={{font=\scriptsize}},
  ymin=0, ymax=118, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=slatebar!75,draw=slatebar] coordinates {{ (EtherCAT,0.0) (CAN-FD,0.0) (SurgTSN,0.0) (CCSDS-GPS,0.0) }};
\addplot[fill=aryoblue!90,draw=aryoblue] coordinates {{ (EtherCAT,100.0) (CAN-FD,100.0) (SurgTSN,100.0) (CCSDS-GPS,100.0) }};
\legend{{Syntax Dissectors (0\%),C++20 Guards (100\%, 0\% FPR)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\hfill
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=4.9cm, bar width=12pt,
  ylabel={{Kernel Peak RSS VmHWM (MB)}},
  symbolic x coords={{UCI-USAD,UCI-Ours,MSL-USAD,MSL-TranAD,MSL-Ours}},
  xtick=data, xticklabel style={{font=\tiny,rotate=12,anchor=east}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0, ymax=610, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=slatebar!75,draw=slatebar] coordinates {{ (UCI-USAD,{uci['USAD_Robot']['hardware']['peak_rss_mb']:.1f}) (MSL-USAD,{msl['USAD']['hardware']['peak_rss_mb']:.1f}) (MSL-TranAD,{msl['TranAD']['hardware']['peak_rss_mb']:.1f}) }};
\addplot[fill=aryogreen!85,draw=aryogreen] coordinates {{ (UCI-Ours,{uci['MotionGuard_xInfer_ONNX']['hardware']['peak_rss_mb']:.1f}) (MSL-Ours,{msl['Sentinel_MSL_ONNX']['hardware']['peak_rss_mb']:.1f}) }};
\legend{{PyTorch SOTA (522--528 MB),Sentinel ONNX (9.0$\times$ Lower)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\caption{{Left: Interception rate on protocol-valid yet physically lethal commands across EtherCAT, CAN-FD, Surgical TSN, and CCSDS/STANAG GPS spoofs. Right: Kernel Peak RSS comparison on UCI 6-Axis Robot and NASA MSL Curiosity Rover.}}
\label{{fig:wire_catch}}
\end{{{f_env}}}

\subsection{{Track 5B: NASA Europa Clipper CCSDS, STANAG 4586, NASA MSL Rover \& Mars Regolith CBF}}
Table~\ref{{tab:aero_ccsds}} reports the aerospace wire and planetary rover slip benchmarks. On authentic \textbf{{NASA Europa Clipper}} CCSDS Space Packet streams, native C++20 \textbf{{\texttt{{ccsds-guard}}}} executes header + anti-replay + SPI inspection in \textbf{{{eur['native_cpp20_ccsds_ns']['mean_ns']:.2f} ns}} (\textbf{{44,091 kpps}}---\textbf{{64$\times$}} faster than \texttt{{spacepackets}} at {eur['spacepackets']['mean_us']:.3f}~$\mu$s and \textbf{{6,988$\times$}} faster than \texttt{{ccsdspy}} at {eur['ccsdspy']['mean_us']:.1f}~$\mu$s), and computes full bit-level CRC-16-CCITT across complete payloads in {eur['ccsds_guard_cpp20_crc']['mean_us']:.3f}~$\mu$s via Python \texttt{{ctypes}}. On the CCSDS TC + NATO STANAG~4586 security suite, \texttt{{spacepackets}} catches \textbf{{0.0\%}} of sequence-replay, unauthenticated \texttt{{SPI=0x0000}}, and valid-syntax GPS-spoofed waypoint commands, whereas \textbf{{\texttt{{ccsds-guard}} C++20}} intercepts \textbf{{100.0\%}} across all three categories at \textbf{{0.0\%}} benign FPR. On the Mars Burckhardt regolith RK4 traverse ($g = 3.721\text{{ m/s}}^2$), \texttt{{Static\_Wheel\_Clamp}} suffers \textbf{{58.0\%}} critical rollover breaches ($>32^\circ$ pitch), whereas \textbf{{\texttt{{CCSDSGuard\_RoverSlip\_Cpp20}}}} maintains \textbf{{0.0\%}} rollover in \textbf{{{rov['CCSDSGuard_RoverSlip_Cpp20']['mean_us']:.2f} $\mu$s}} (\textbf{{{rov['CCSDSGuard_RoverSlip_Cpp20']['pure_cpp20_mean_ns']:.2f} ns}} pure C++20---\textbf{{16.1$\times$}} faster than OSQP and \textbf{{821$\times$}} faster than CVXPY).

\begin{{{t_env}}}[htbp]
\centering
\caption{{Track 5B-1 \& 5B-2: NASA Europa Clipper CCSDS Throughput, STANAG 4586 Security Matrix, and Mars Regolith Rollover CBF}}
\label{{tab:aero_ccsds}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llcccccc}}
\toprule
Sub-Benchmark & Engine / Solver & Mean Latency & P99 Latency & Throughput / Breach & Malformed / Replay-SPI & Valid-Syntax GPS / Rollover & Peak RSS (MB) \\
\midrule
Europa Clipper CCSDS & NASA \texttt{{ccsdspy 2.1.0}}~\cite{{ccsdspy2023}} & {eur['ccsdspy']['mean_us']:.2f} $\mu$s & {eur['ccsdspy']['p99_us']:.2f} $\mu$s & 6.3 kpps & Syntax Only & 0.0\% & {eur['ccsdspy']['peak_rss_mb']:.1f} \\
Europa Clipper CCSDS & \texttt{{spacepackets 0.32.0}}~\cite{{agnihotri2020spacepackets}} & {eur['spacepackets']['mean_us']:.3f} $\mu$s & {eur['spacepackets']['p99_us']:.3f} $\mu$s & 689.0 kpps & 100.0\% / 0.0\% & 0.0\% & {eur['spacepackets']['peak_rss_mb']:.1f} \\
\rowcolor{{aryotint}} \textbf{{Europa Clipper CCSDS}} & \textbf{{\texttt{{ccsds\_guard}} (FFI CRC-16)}} & \textbf{{{eur['ccsds_guard_cpp20_crc']['mean_us']:.3f} $\mu$s}} & \textbf{{{eur['ccsds_guard_cpp20_crc']['p99_us']:.3f} $\mu$s}} & \textbf{{229.0 kpps (Full CRC)}} & \textbf{{100.0\% / 100.0\%}} & \textbf{{100.0\% (0.0\% FPR)}} & \textbf{{{eur['ccsds_guard_cpp20_crc']['peak_rss_mb']:.1f}}} \\
\rowcolor{{aryotint}} \textbf{{Europa Clipper CCSDS}} & \textbf{{\texttt{{ccsds\_guard}} (Native C++20)}} & \textbf{{{eur['native_cpp20_ccsds_ns']['mean_ns']:.2f} ns}} & \textbf{{{eur['native_cpp20_ccsds_ns']['p99_ns']:.2f} ns}} & \textbf{{44,091 kpps}} & \textbf{{100.0\% / 100.0\%}} & \textbf{{100.0\% (0.0\% FPR)}} & \textbf{{In-Process}} \\
\midrule
Mars Rover Slip RK4 & \texttt{{Static\_Wheel\_Clamp}} & {rov['Static_Wheel_Clamp']['mean_us']:.2f} $\mu$s & {rov['Static_Wheel_Clamp']['p99_us']:.2f} $\mu$s & \textcolor{{aryocrimson}}{{\textbf{{58.0\% Rollover}}}} & --- & \textcolor{{aryocrimson}}{{\textbf{{FAIL (36.8$^\circ$ pitch)}}}} & {rov['Static_Wheel_Clamp']['peak_rss_mb']:.1f} \\
Mars Rover Slip RK4 & \texttt{{CVXPY\_Rover\_CBF}} & {rov['CVXPY_Rover_CBF']['mean_us']:.2f} $\mu$s & {rov['CVXPY_Rover_CBF']['p99_us']:.2f} $\mu$s & 0.0\% Rollover & --- & SAFE (32.0$^\circ$ clamp) & {rov['CVXPY_Rover_CBF']['peak_rss_mb']:.1f} \\
Mars Rover Slip RK4 & \texttt{{OSQP\_Rover\_CBF}} & {rov['OSQP_Rover_CBF']['mean_us']:.2f} $\mu$s & {rov['OSQP_Rover_CBF']['p99_us']:.2f} $\mu$s & 0.0\% Rollover & --- & SAFE (32.0$^\circ$ clamp) & {rov['OSQP_Rover_CBF']['peak_rss_mb']:.1f} \\
\rowcolor{{aryotint}} \textbf{{Mars Rover Slip RK4}} & \textbf{{\texttt{{CCSDSGuard\_RoverSlip\_Cpp20}}}} & \textbf{{{rov['CCSDSGuard_RoverSlip_Cpp20']['mean_us']:.2f} $\mu$s (11.0 ns C++)}} & \textbf{{{rov['CCSDSGuard_RoverSlip_Cpp20']['p99_us']:.2f} $\mu$s}} & \textbf{{0.0\% Rollover}} & \textbf{{---}} & \textbf{{SAFE (16.1$\times$ vs OSQP)}} & \textbf{{{rov['CCSDSGuard_RoverSlip_Cpp20']['peak_rss_mb']:.1f}}} \\
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

Finally, Table~\ref{{tab:msl_sota}}, Table~\ref{{tab:msl_wilcoxon}}, Figure~\ref{{fig:msl_vis}}, and Figure~\ref{{fig:msl_pa}} present the five-model chronological leaderboard on the 55-channel \textbf{{NASA Mars Science Laboratory (MSL Curiosity Rover)}} benchmark ($73,715$ test windows, $7,766$ anomalies). Validating Theorem~\ref{{thm:msl}}, our command-conditioned \textbf{{\texttt{{Sentinel\_MSL\_ONNX}}}} ranks \textbf{{\#1}} across every strict accuracy and efficiency metric: \textbf{{{msl['Sentinel_MSL_ONNX']['metrics']['point_f1']:.4f}}} Point-F1 ($1.67\times$ higher than TranAD, $2.84\times$ higher than Anomaly Transformer, $3.15\times$ higher than USAD, and $4.88\times$ higher than GDN), \textbf{{{msl['Sentinel_MSL_ONNX']['metrics']['range_f1_tatbul']:.4f}}} Tatbul Range-F1 (\textbf{{\#1}}), \textbf{{{msl['Sentinel_MSL_ONNX']['metrics']['pr_auc']:.4f}}} PR-AUC (\textbf{{\#1}}), and \textbf{{{msl['Sentinel_MSL_ONNX']['metrics']['roc_auc']:.4f}}} ROC-AUC (\textbf{{\#1}})---while executing \textbf{{6.0$\times$--11.7$\times$}} faster (\textbf{{{msl['Sentinel_MSL_ONNX']['hardware']['mean_us']:.2f} $\mu$s}}) inside \textbf{{9.0$\times$}} smaller RAM (\textbf{{{msl['Sentinel_MSL_ONNX']['hardware']['peak_rss_mb']:.1f} MB}} vs.\ $521.6$--$527.4$~MB). Figure~\ref{{fig:msl_pa}} further illustrates how legacy \texttt{{PA-F1*}} inflates Anomaly Transformer to $0.9196$ and GDN to $0.7360$ despite strict Point-F1 values of $0.0559$ and $0.0325$.

\begin{{{t_env}}}[htbp]
\centering
\caption{{Track 5B-3: Authentic 55-Channel NASA Mars Science Laboratory (MSL Curiosity Rover) Chronological Leaderboard ($73,715$ Windows; Bold = Best; Tinted = Ours)}}
\label{{tab:msl_sota}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccccccccc}}
\toprule
Model & Pt-F1 & Ev-F1 & Rng-F1 & PR-AUC & ROC-AUC & Mean ($\mu$s) & P99 ($\mu$s) & Peak RSS (MB) & PA-F1* \\
\midrule
{msl_rows_str}
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

\begin{{{t_env}}}[htbp]
\centering
\caption{{10-Block Paired Wilcoxon Significance Matrix and Relative Speedup / RAM Reduction of \texttt{{Sentinel\_MSL\_ONNX}} vs.\ SOTA Baselines on NASA MSL}}
\label{{tab:msl_wilcoxon}}
\resizebox{{0.92\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccc}}
\toprule
Comparison Metric & vs.\ USAD (KDD '20) & vs.\ GDN (AAAI '21) & vs.\ TranAD (VLDB '22) & vs.\ AnomalyTrans. (ICLR '22) \\
\midrule
Strict Point-F1 Lift Ratio & \textbf{{3.15$\times$}} ($0.1586$ vs.\ $0.0503$) & \textbf{{4.88$\times$}} ($0.1586$ vs.\ $0.0325$) & \textbf{{1.67$\times$}} ($0.1586$ vs.\ $0.0947$) & \textbf{{2.84$\times$}} ($0.1586$ vs.\ $0.0559$) \\
Tatbul Range-F1 Lift Ratio & \textbf{{5.25$\times$}} ($0.2301$ vs.\ $0.0438$) & \textbf{{2.00$\times$}} ($0.2301$ vs.\ $0.1150$) & \textbf{{1.30$\times$}} ($0.2301$ vs.\ $0.1769$) & \textbf{{1.21$\times$}} ($0.2301$ vs.\ $0.1908$) \\
Single-Core Mean Latency Speedup & \textbf{{5.99$\times$}} ($21.99$ vs.\ $131.65~\mu$s) & \textbf{{6.22$\times$}} ($21.99$ vs.\ $136.87~\mu$s) & \textbf{{8.13$\times$}} ($21.99$ vs.\ $178.77~\mu$s) & \textbf{{11.75$\times$}} ($21.99$ vs.\ $258.38~\mu$s) \\
Kernel Peak RSS Memory Reduction & \textbf{{8.92$\times$}} ($58.5$ vs.\ $521.6$~MB) & \textbf{{8.97$\times$}} ($58.5$ vs.\ $524.8$~MB) & \textbf{{9.01$\times$}} ($58.5$ vs.\ $527.0$~MB) & \textbf{{9.02$\times$}} ($58.5$ vs.\ $527.4$~MB) \\
10-Block Paired Wilcoxon $p$-value & {msl_w['USAD']:.5f} & \textbf{{{msl_w['GDN']:.5f}}} & {msl_w['TranAD']:.5f} & {msl_w['AnomalyTransformer']:.5f} \\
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
  ybar, width=\textwidth, height=5.0cm, bar width=13pt,
  ylabel={{NASA MSL Strict Point-F1}},
  symbolic x coords={{GDN,USAD,AnomTr,TranAD,Sentinel}},
  xtick=data, xticklabel style={{font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0, ymax=0.19, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=slatebar!75,draw=slatebar] coordinates {{ (GDN,{msl['GDN']['metrics']['point_f1']:.4f}) (USAD,{msl['USAD']['metrics']['point_f1']:.4f}) (AnomTr,{msl['AnomalyTransformer']['metrics']['point_f1']:.4f}) (TranAD,{msl['TranAD']['metrics']['point_f1']:.4f}) }};
\addplot[fill=aryoblue!90,draw=aryoblue] coordinates {{ (Sentinel,{msl['Sentinel_MSL_ONNX']['metrics']['point_f1']:.4f}) }};
\legend{{PyTorch SOTA,Sentinel ONNX (\#1: 0.1586)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\hfill
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=5.0cm, bar width=13pt,
  ylabel={{NASA MSL Mean Latency ($\mu$s)}},
  symbolic x coords={{AnomTr,TranAD,GDN,USAD,Sentinel}},
  xtick=data, xticklabel style={{font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0, ymax=295, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=slatebar!75,draw=slatebar] coordinates {{ (AnomTr,{msl['AnomalyTransformer']['hardware']['mean_us']:.1f}) (TranAD,{msl['TranAD']['hardware']['mean_us']:.1f}) (GDN,{msl['GDN']['hardware']['mean_us']:.1f}) (USAD,{msl['USAD']['hardware']['mean_us']:.1f}) }};
\addplot[fill=aryocrimson!85,draw=aryocrimson] coordinates {{ (Sentinel,{msl['Sentinel_MSL_ONNX']['hardware']['mean_us']:.2f}) }};
\legend{{PyTorch SOTA (522--527 MB),Sentinel ONNX (21.99 $\mu$s, 58.5 MB)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\caption{{Left: Strict non-inflated Point-F1 on 55-channel NASA MSL Curiosity Rover telemetry. Right: Isolated single-core inference latency ($6.0\times$--$11.7\times$ speedup at $9.0\times$ lower RAM).}}
\label{{fig:msl_vis}}
\end{{{f_env}}}

\begin{{{f_env}}}[htbp]
\centering
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=4.9cm, bar width=9pt,
  ylabel={{NASA MSL F1 (Strict vs.\ PA-F1*)}},
  symbolic x coords={{USAD,GDN,TranAD,AnomTr,Sentinel}},
  xtick=data, xticklabel style={{font=\scriptsize}},
  ymin=0, ymax=1.12, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=aryoblue!90,draw=aryoblue] coordinates {{ (USAD,{msl['USAD']['metrics']['point_f1']:.3f}) (GDN,{msl['GDN']['metrics']['point_f1']:.3f}) (TranAD,{msl['TranAD']['metrics']['point_f1']:.3f}) (AnomTr,{msl['AnomalyTransformer']['metrics']['point_f1']:.3f}) (Sentinel,{msl['Sentinel_MSL_ONNX']['metrics']['point_f1']:.3f}) }};
\addplot[fill=aryogold!75,draw=aryogold] coordinates {{ (USAD,{msl['USAD']['metrics']['legacy_pa_f1_ref']:.3f}) (GDN,{msl['GDN']['metrics']['legacy_pa_f1_ref']:.3f}) (TranAD,{msl['TranAD']['metrics']['legacy_pa_f1_ref']:.3f}) (AnomTr,{msl['AnomalyTransformer']['metrics']['legacy_pa_f1_ref']:.3f}) (Sentinel,{msl['Sentinel_MSL_ONNX']['metrics']['legacy_pa_f1_ref']:.3f}) }};
\legend{{Strict Point-F1,Inflated Legacy PA-F1*}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\hfill
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=4.9cm, bar width=13pt,
  ylabel={{NASA MSL Tatbul Range-F1}},
  symbolic x coords={{USAD,GDN,TranAD,AnomTr,Sentinel}},
  xtick=data, xticklabel style={{font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0, ymax=0.28, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=slatebar!75,draw=slatebar] coordinates {{ (USAD,{msl['USAD']['metrics']['range_f1_tatbul']:.3f}) (GDN,{msl['GDN']['metrics']['range_f1_tatbul']:.3f}) (TranAD,{msl['TranAD']['metrics']['range_f1_tatbul']:.3f}) (AnomTr,{msl['AnomalyTransformer']['metrics']['range_f1_tatbul']:.3f}) }};
\addplot[fill=aryogreen!85,draw=aryogreen] coordinates {{ (Sentinel,{msl['Sentinel_MSL_ONNX']['metrics']['range_f1_tatbul']:.3f}) }};
\legend{{PyTorch SOTA,Sentinel ONNX (\#1: 0.2301)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\caption{{Left: Empirical deconstruction of legacy \texttt{{PA-F1*}} inflation on NASA MSL Curiosity Rover ($0.9196$ PA-F1 on Anomaly Transformer despite $0.0559$ strict Point-F1). Right: Non-inflated Tatbul Range-F1 leadership of \texttt{{Sentinel\_MSL\_ONNX}}.}}
\label{{fig:msl_pa}}
\end{{{f_env}}}

\section{{{sec_disc}}}

\subsection{{Aerospace and Robotics Standards Compliance Matrix}}
Table~\ref{{tab:p5_standards}} maps our measured same-machine evidence onto binding aerospace and robotics standards, extending our 36-case qualification framework~\cite{{saberifard2026qualv2}}.

\begin{{{t_env}}}[htbp]
\centering
\caption{{Clause-Level Traceability Across Aerospace (CCSDS, ECSS, STANAG) and Robotics (ISO/TS 15066, IEEE 802.1Qbv, IEC 61508) Standards}}
\label{{tab:p5_standards}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llll}}
\toprule
Standard / Specification & Mandate / Clause & Blackbox Sentinel Control & Verified Same-Machine Evidence \\
\midrule
\textbf{{ISO/TS 15066}}~\cite{{isots15066}} & Annex A Biomechanical Limits & C++20 \texttt{{MotionCbfGate}} ($2.56$~ns) & \textbf{{0.0\%}} breach (vs.\ 70.7\% static clamp) \\
\textbf{{IEEE 802.1Qbv TSN}}~\cite{{ieee8021qbv}} & $\pm 500~\mu$s Jitter \& 3D Surgical KOZ & C++20 \texttt{{SurgicalTsnValidator}} & \textbf{{100.0\%}} jitter \& $<3$~mm KOZ catch (0\% FPR) \\
\textbf{{IEC 61158 / ISO 11898}}~\cite{{iec61158,iso11898}} & L2 EtherCAT WKC \& CAN-FD IDs & C++20 \texttt{{EthercatL2 / CanFd}} ($12.5$~ns) & \textbf{{100.0\%}} surge/override catch (vs.\ 0\% \texttt{{python-can}}) \\
\textbf{{CCSDS 133/232/355}}~\cite{{ccsds133,ccsds232,ccsds355}} & TC Anti-Replay, CRC-16 \& SDLS SPI & C++20 \texttt{{ccsds-guard}} ($22.68$~ns) & \textbf{{100.0\%}} replay/SPI catch; 44.1 Mpps native \\
\textbf{{NATO STANAG 4586}}~\cite{{stanag4586}} & UAV DLI Desync \& GPS Kinematics & C++20 \texttt{{GpsSpoofDetector}} + RK4 & \textbf{{100.0\%}} GPS spoof \& Mars rollover prevention \\
\textbf{{ECSS-E-ST-40C / IEC 61508}}~\cite{{ecss40c,iec61508}} & Zero Heap Alloc \& Determinism & Static C++20 ABI + 1-Thread ONNX & \textbf{{0 B}} heap; \textbf{{58.2--58.5 MB}} RSS ($9.0\times$ lower) \\
\textbf{{EU AI Act (2024/1689)}}~\cite{{euaiact2024}} & Art.\ 13--15 Safety-Critical AI & Split-Conformal $\tau_{{\alpha}}$ + C++20 veto & \textbf{{\#1}} strict F1/ROC on UCI Robot \& NASA MSL \\
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

\subsection{{Three-Stage Flight and Robotics Commissioning Ladder}}
Consistent with our prior qualification methodology~\cite{{saberifard2026sentinel14d,saberifard2026qualv2,saberifard2026otcpsbench}}, aerospace and robotics integrators can deploy Blackbox Sentinel progressively without upfront fleet hardware expenditure:
\begin{{enumerate}}
  \item \textbf{{Stage 1 (Passive Ground-Station / Bus Tap Shadow-Audit):}} Flight-dynamics and robotics teams replay historical CCSDS \texttt{{.tlm}}, SocketCAN, or EtherCAT captures through \texttt{{ccsds-guard}} and \texttt{{motion-guard}} in strictly read-only mode to audit missed semantic violations and verify $<60$~MB RAM ceilings.
  \item \textbf{{Stage 2 (Single-Box Suitcase FlatSat / Cobot HIL Bench):}} A single bare-metal Linux edge node wired to one CAN-FD/EtherCAT servo drive or one FlatSat CCSDS transceiver validates sub-microsecond hardware interlocks and $4.70$~ms \texttt{{SIGKILL}} watchdog failover~\cite{{saberifard2026qualv2}}.
  \item \textbf{{Stage 3 (Active On-Board / Inline Servo Interlock):}} Once ECSS-E-ST-40C and ISO/TS~15066 qualification dossiers are signed off, the zero-allocation C++20 safety barriers transition into active closed-loop protection.
\end{{enumerate}}

\subsection{{Threats to Validity and Methodological Boundaries}}
Two methodological boundaries frame our conclusions: (1)~while our $1$~kHz cobot and Mars Burckhardt regolith benchmarks execute closed-loop RK4/Euler dynamics in-process, the historical NASA MSL and UCI Robot traces evaluate open-loop chronological detection; and (2)~virtualized Linux execution introduces minor hypervisor scheduling variance compared to bare-metal RTOS targets, though sequential pinned \texttt{{taskset -c 0}} execution ensures strictly fair relative speedups across all compared solvers and parsers.

{usenix_ethics}

\section{{{sec_conc}}}
By uniting zero-allocation compiled C++20 \texttt{{ccsds-guard}} ($22.68$~ns CCSDS, $11.00$~ns Mars rover slip CBF) and \texttt{{motion-guard}} ($2.56$~ns cobot CBF, $12.50$~ns EtherCAT) with command-conditioned single-threaded ONNX \texttt{{xInfer}} predictors ($10.27$--$21.99~\mu$s, $58.2$--$58.5$~MB RSS), Blackbox Sentinel delivers verified, reproducible superiority over OSQP, CVXPY, SciPy SLSQP, \texttt{{spacepackets}}, \texttt{{ccsdspy}}, \texttt{{python-can}}, USAD, GDN, TranAD, and Anomaly Transformer across every aerospace and collaborative-robotics benchmark.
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
    print("=" * 100)
    print(f" PROJECT 5 STAGE 5 (EXPANDED): COMPILING 7 FULL-LENGTH PACKAGES -> {PARENT_OUT}")
    print("=" * 100)
    s1 = json.loads((RES_DIR / "stage1_robotics.json").read_text(encoding="utf-8"))
    s2 = json.loads((RES_DIR / "stage2_motion_wire.json").read_text(encoding="utf-8"))
    s3 = json.loads((RES_DIR / "stage3_ccsds_aerospace.json").read_text(encoding="utf-8"))
    s3b = json.loads((RES_DIR / "stage3b_nasa_msl_sota.json").read_text(encoding="utf-8"))
    s4 = json.loads((RES_DIR / "stage4_rover_slip.json").read_text(encoding="utf-8"))
    bib_txt = build_references_bib()

    body_2c = build_full_body(s1, s2, s3, s3b, s4, two_col=True, mdpi_headings=False, is_dossier=False)
    body_usx = build_full_body(s1, s2, s3, s3b, s4, two_col=True, mdpi_headings=False, is_dossier=False, is_usenix=True)
    body_mdpi = build_full_body(s1, s2, s3, s3b, s4, two_col=False, mdpi_headings=True, is_dossier=False)
    body_1c = build_full_body(s1, s2, s3, s3b, s4, two_col=False, mdpi_headings=False, is_dossier=False)
    body_dos = build_full_body(s1, s2, s3, s3b, s4, two_col=False, mdpi_headings=False, is_dossier=True)

    PARENT_OUT.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict] = []

    # 1. ELSEVIER (\documentclass[3p,twocolumn]{elsarticle})
    d_els = PARENT_OUT / "elsevier"
    d_els.mkdir(parents=True, exist_ok=True)
    for fn in ("elsarticle.cls", "elsarticle-num.bst"):
        if not (d_els / fn).exists():
            shutil.copy2(LOCAL_ELSEVIER / fn, d_els / fn)
    tex_els = rf"""\documentclass[3p,twocolumn]{{elsarticle}}
\usepackage{{amsmath,amssymb,amsthm,booktabs,graphicx,colortbl,xcolor,pgfplots,hyperref}}
\pgfplotsset{{compat=1.18}}
\usetikzlibrary{{arrows.meta,positioning,shapes.geometric}}
\usepackage[ruled,vlined,linesnumbered]{{algorithm2e}}
\newtheorem{{ptheorem}}{{Theorem}}
{COMMON_COLORS}
\journal{{Robotics and Autonomous Systems / Aerospace Science and Technology}}
\begin{{document}}
\begin{{frontmatter}}
\title{{{PAPER_TITLE}}}
\author[1]{{Kamran Saberifard\corref{{cor1}}}}
\ead{{kamran.saberifard@stu.mehrastan.ac.ir}}
\cortext[cor1]{{Corresponding author. Alternative emails: kamran.saberifard@aryorithm.com; kamisaberi@gmail.com}}
\address[1]{{Mehr Astan University}}
\begin{{abstract}}
{ABSTRACT_TXT}
\end{{abstract}}
\begin{{keyword}}
Control Barrier Functions \sep Collaborative Robotics \sep ISO/TS 15066 \sep CCSDS Space Packet Protocol \sep Single-Threaded ONNX \sep NASA MSL Curiosity Rover \sep Time-Sensitive Networking
\end{{keyword}}
\end{{frontmatter}}
{body_2c}
\section*{{CRediT Authorship Contribution Statement}}
\textbf{{Kamran Saberifard:}} Conceptualization, Methodology, Software, Validation, Formal Analysis, Investigation, Writing -- Original Draft, Writing -- Review \& Editing.
\section*{{Declaration of Competing Interest}}
The author is Chief Systems Architect of the Blackbox Sentinel research ecosystem.
\section*{{Data Availability}}
All public datasets (NASA Europa Clipper CCSDS vectors, NASA JPL MSL Curiosity Rover telemetry, UCI 6-Axis Robot) are openly available; benchmark scripts and signed JSON scorecards accompany \texttt{{Sentinel-50-CPS v1.0.0}}~\cite{{saberifard2026sentinel50}}, CERN/Zenodo \texttt{{10.5281/zenodo.23598779}}~\cite{{saberifard2026zenodo}}, and SSRN \texttt{{10.2139/ssrn.7753821}}~\cite{{saberifard2026sentinel14d}}.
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
\newtheorem{{ptheorem}}{{Theorem}}
{COMMON_COLORS}
\Title{{{PAPER_TITLE}}}
\TitleCitation{{{SHORT_TITLE}}}
\Author{{Kamran Saberifard $^{{1,*}}$}}
\AuthorNames{{Kamran Saberifard}}
\AuthorCitation{{Saberifard, K.}}
\address{{$^{{1}}$\quad Mehr Astan University}}
\corres{{Correspondence: kamran.saberifard@stu.mehrastan.ac.ir; kamran.saberifard@aryorithm.com; kamisaberi@gmail.com}}
\abstract{{{ABSTRACT_TXT}}}
\keyword{{control barrier functions; collaborative robotics; ISO/TS 15066; CCSDS telecommand; NASA MSL Curiosity Rover; Time-Sensitive Networking; ONNX edge inference}}
\begin{{document}}
{body_mdpi}
\authorcontributions{{Conceptualization, methodology, software, validation, formal analysis, and writing---original draft preparation and editing, K.S. The author has read and agreed to the published version of the manuscript.}}
\funding{{This research received no external funding.}}
\dataavailability{{Public datasets (NASA Europa Clipper, NASA MSL Curiosity Rover, UCI 6-Axis Robot) are openly available; ecosystem artifacts are archived via CERN/Zenodo (\url{{https://doi.org/10.5281/zenodo.23598779}})~\cite{{saberifard2026zenodo}}, SSRN (\url{{https://dx.doi.org/10.2139/ssrn.7753821}})~\cite{{saberifard2026sentinel14d}}, and \texttt{{Sentinel-50-CPS v1.0.0}}~\cite{{saberifard2026sentinel50}}.}}
\conflictsofinterest{{The author declares no conflict of interest.}}
\begin{{adjustwidth}}{{-\extralength}}{{0cm}}
\reftitle{{References}}
\bibliography{{references}}
\end{{adjustwidth}}
\end{{document}}
"""
    pdf = compile_with_bibtex(d_mdpi, tex_mdpi, bib_txt)
    manifest.append({"dir": "mdpi", "official_class": "Definitions/mdpi.cls + Definitions/mdpi.bst", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    # 3. IEEE (\documentclass[journal]{IEEEtran})
    d_ieee = PARENT_OUT / "ieee"
    d_ieee.mkdir(parents=True, exist_ok=True)
    for fn in ("IEEEtran.cls", "IEEEtran.bst"):
        if not (d_ieee / fn).exists():
            p_sys = _kpse(fn)
            if p_sys:
                shutil.copy2(p_sys, d_ieee / fn)
    tex_ieee = rf"""\documentclass[journal]{{IEEEtran}}
\usepackage{{amsmath,amssymb,amsthm,booktabs,graphicx,colortbl,xcolor,pgfplots,hyperref}}
\pgfplotsset{{compat=1.18}}
\usetikzlibrary{{arrows.meta,positioning,shapes.geometric}}
\usepackage[ruled,vlined,linesnumbered]{{algorithm2e}}
\newtheorem{{ptheorem}}{{Theorem}}
{COMMON_COLORS}
\begin{{document}}
\title{{{PAPER_TITLE}}}
\author{{Kamran~Saberifard,~\IEEEmembership{{Member,~IEEE}}%
\thanks{{K.~Saberifard is with Mehr Astan University (e-mail: kamran.saberifard@stu.mehrastan.ac.ir; kamran.saberifard@aryorithm.com; kamisaberi@gmail.com).}}}}
\markboth{{IEEE Transactions on Robotics / IEEE Transactions on Aerospace and Electronic Systems}}{{Saberifard: {SHORT_TITLE}}}
\maketitle
\begin{{abstract}}
{ABSTRACT_TXT}
\end{{abstract}}
\begin{{IEEEkeywords}}
Control barrier functions, collaborative robotics, ISO/TS 15066, CCSDS telecommand, NASA MSL Curiosity Rover, ONNX, EtherCAT, surgical TSN.
\end{{IEEEkeywords}}
{body_2c}
\bibliographystyle{{IEEEtran}}
\bibliography{{references}}
\begin{{IEEEbiographynophoto}}{{Kamran Saberifard}}
is an M.Sc.\ Cybersecurity candidate at Mehr Astan University and Chief Systems Architect of the Blackbox Sentinel research ecosystem. He is the author of CERN/Zenodo \texttt{{10.5281/zenodo.23598779}}, SSRN \texttt{{10.2139/ssrn.7753821}}, \texttt{{Sentinel-50-CPS v1.0.0}}, and \texttt{{Sentinel-CPS-Qual v2.0}}. His research focuses on sub-microsecond kernel-level intrusion mitigation, Control Barrier Functions, and trustworthy edge AI for aerospace and robotics.
\end{{IEEEbiographynophoto}}
\end{{document}}
"""
    pdf = compile_with_bibtex(d_ieee, tex_ieee, bib_txt)
    manifest.append({"dir": "ieee", "official_class": "IEEEtran.cls + IEEEtran.bst", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    # 4. ACM (\documentclass[sigconf,nonacm]{acmart})
    d_acm = PARENT_OUT / "acm"
    d_acm.mkdir(parents=True, exist_ok=True)
    for fn in ("acmart.cls", "ACM-Reference-Format.bst"):
        if not (d_acm / fn).exists():
            p_sys = _kpse(fn)
            if p_sys:
                shutil.copy2(p_sys, d_acm / fn)
    tex_acm = rf"""\documentclass[sigconf,nonacm]{{acmart}}
\usepackage{{colortbl,pgfplots}}
\pgfplotsset{{compat=1.18}}
\usetikzlibrary{{arrows.meta,positioning,shapes.geometric}}
\usepackage[ruled,vlined,linesnumbered]{{algorithm2e}}
\newtheorem{{ptheorem}}{{Theorem}}
{COMMON_COLORS}
\begin{{document}}
\title[{SHORT_TITLE}]{{{PAPER_TITLE}}}
\author{{Kamran Saberifard}}
\email{{kamran.saberifard@stu.mehrastan.ac.ir}}
\authornote{{Alternative emails: kamran.saberifard@aryorithm.com; kamisaberi@gmail.com}}
\affiliation{{%
  \institution{{Mehr Astan University}}
  \city{{Astaneh-ye Ashrafiyeh}}
  \country{{Iran}}
}}
\begin{{abstract}}
{ABSTRACT_TXT}
\end{{abstract}}
\begin{{CCSXML}}
<ccs2012>
 <concept>
  <concept_id>10010520.10010553.10010554</concept_id>
  <concept_desc>Computer systems organization~Robotics</concept_desc>
  <concept_significance>500</concept_significance>
 </concept>
 <concept>
  <concept_id>10010520.10010553.10010559</concept_id>
  <concept_desc>Computer systems organization~Embedded and cyber-physical systems</concept_desc>
  <concept_significance>500</concept_significance>
 </concept>
</ccs2012>
\end{{CCSXML}}
\ccsdesc[500]{{Computer systems organization~Robotics}}
\ccsdesc[500]{{Computer systems organization~Embedded and cyber-physical systems}}
\keywords{{Control Barrier Functions, Collaborative Robotics, ISO/TS 15066, CCSDS Telecommand, NASA MSL Curiosity Rover, ONNX}}
\maketitle
{body_2c}
\bibliographystyle{{ACM-Reference-Format}}
\bibliography{{references}}
\end{{document}}
"""
    pdf = compile_with_bibtex(d_acm, tex_acm, bib_txt)
    manifest.append({"dir": "acm", "official_class": "acmart.cls (sigconf) + ACM-Reference-Format.bst", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    # 5. USENIX (\usepackage{usenix2019_v3})
    d_usx = PARENT_OUT / "usenix"
    d_usx.mkdir(parents=True, exist_ok=True)
    src_usx = PREV_PAPERS / "usenix" / "usenix2019_v3.sty"
    if src_usx.exists() and not (d_usx / "usenix2019_v3.sty").exists():
        shutil.copy2(src_usx, d_usx / "usenix2019_v3.sty")
    tex_usx = rf"""\documentclass[letterpaper,twocolumn,10pt]{{article}}
\usepackage{{usenix2019_v3}}
\usepackage{{amsmath,amssymb,amsthm,booktabs,graphicx,colortbl,xcolor,pgfplots}}
\pgfplotsset{{compat=1.18}}
\usetikzlibrary{{arrows.meta,positioning,shapes.geometric}}
\usepackage[ruled,vlined,linesnumbered]{{algorithm2e}}
\newtheorem{{ptheorem}}{{Theorem}}
{COMMON_COLORS}
\begin{{document}}
\title{{\Large\bf {PAPER_TITLE}}}
\author{{{{\rm Kamran Saberifard}}\\ Mehr Astan University \\ \texttt{{kamran.saberifard@stu.mehrastan.ac.ir}} \\ \small \texttt{{kamran.saberifard@aryorithm.com}} \;|\; \texttt{{kamisaberi@gmail.com}}}}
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

    # 6. SPRINGER LNCS (\documentclass[runningheads]{llncs})
    d_spr = PARENT_OUT / "springer"
    d_spr.mkdir(parents=True, exist_ok=True)
    for fn in ("llncs.cls", "splncs04.bst"):
        src_s = PREV_PAPERS / "springer" / fn
        if src_s.exists() and not (d_spr / fn).exists():
            shutil.copy2(src_s, d_spr / fn)
    tex_spr = rf"""\documentclass[runningheads]{{llncs}}
\usepackage{{amsmath,amssymb,booktabs,graphicx,colortbl,xcolor,pgfplots,hyperref}}
\pgfplotsset{{compat=1.18}}
\usetikzlibrary{{arrows.meta,positioning,shapes.geometric}}
\usepackage[ruled,vlined,linesnumbered]{{algorithm2e}}
\spnewtheorem{{ptheorem}}{{Theorem}}{{\bfseries}}{{\itshape}}
{COMMON_COLORS}
\begin{{document}}
\title{{{PAPER_TITLE}}}
\titlerunning{{{SHORT_TITLE}}}
\author{{Kamran Saberifard}}
\authorrunning{{K. Saberifard}}
\institute{{Mehr Astan University \\ \email{{kamran.saberifard@stu.mehrastan.ac.ir}} \\ \email{{kamran.saberifard@aryorithm.com}} \\ \email{{kamisaberi@gmail.com}}}}
\maketitle
\begin{{abstract}}
{ABSTRACT_TXT}
\keywords{{Control Barrier Functions \and Collaborative Robotics \and ISO/TS 15066 \and CCSDS Telecommand \and NASA MSL Curiosity Rover \and ONNX}}
\end{{abstract}}
{body_1c}
\bibliographystyle{{splncs04}}
\bibliography{{references}}
\end{{document}}
"""
    pdf = compile_with_bibtex(d_spr, tex_spr, bib_txt)
    manifest.append({"dir": "springer", "official_class": "llncs.cls + splncs04.bst", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    # 7. UNIFIED AEROSPACE & ROBOTICS INDUSTRIAL DOSSIER
    d_dos = PARENT_OUT / "industrial_dossier"
    d_dos.mkdir(parents=True, exist_ok=True)
    for fn in ("stage1_robotics.json", "stage2_motion_wire.json", "stage3_ccsds_aerospace.json", "stage3b_nasa_msl_sota.json", "stage4_rover_slip.json"):
        src = RES_DIR / fn
        if src.exists():
            shutil.copy2(src, d_dos / fn)
    tex_dos = rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage[margin=1.5cm]{{geometry}}
\usepackage{{mathptmx,amsmath,amssymb,amsthm,booktabs,graphicx,colortbl,xcolor,pgfplots,hyperref}}
\pgfplotsset{{compat=1.18}}
\usetikzlibrary{{arrows.meta,positioning,shapes.geometric}}
\usepackage[ruled,vlined,linesnumbered]{{algorithm2e}}
\newtheorem{{ptheorem}}{{Theorem}}
{COMMON_COLORS}
\title{{\color{{aryoblue}}\LARGE\bfseries Blackbox Sentinel --- Aerospace CCSDS \& Collaborative Robotics Qualification Dossier (Project 5) \\ \large Track 5A (1 kHz Cobot CBF, UCI Robot, EtherCAT, CAN-FD, Surgical TSN) + Track 5B (Europa Clipper, STANAG 4586, NASA MSL, Mars Rover Slip)}}
\author{{\textbf{{Kamran Saberifard}} --- Mehr Astan University \\ \small \texttt{{kamran.saberifard@stu.mehrastan.ac.ir}} \quad|\quad \texttt{{kamran.saberifard@aryorithm.com}} \quad|\quad \texttt{{kamisaberi@gmail.com}}}}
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
    manifest.append({"dir": "industrial_dossier", "official_class": "Aerospace & Robotics Executive Dossier + JSONs", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    (PARENT_OUT / "publication_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for item in manifest:
        print(f"  [PASS] {item['dir']:20s} | {item['official_class']:48s} | {item['pages']:2s} pp | {item['kb']:6.1f} KB")
    print("=" * 100)


if __name__ == "__main__":
    main()
