#!/usr/bin/env python3
r"""
Stage 8 (Expanded Full-Length Edition) — Official-Template Multi-Venue Publication Builder.
Compiles 6 full-length official publisher manuscripts + 1 Unified Executive Industrial Dossier
using genuine `.cls`/`.sty`/`.bst` templates, 42-entry `references.bib` (including all 4 of
Kamran Saberifard's CERN/Zenodo, SSRN, and open-benchmark publications), 4 formal Theorems,
5 Figures (1 TikZ architecture + 4 dual-panel PGFPlots), and 8 highlighted verbatim tables into:
  /home/kami/sentinel-docs/temp/academic_thesis_and_preprints/same_machine_ot_cps_benchmark_papers/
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

@inproceedings{albin2012suricata,
  author    = {Albin, Eugene and Rowe, Neil C.},
  title     = {A Realistic Experimental Comparison of the {Suricata} and {Snort} Intrusion-Detection Systems},
  booktitle = {Proceedings of the 26th International Conference on Advanced Information Networking and Applications Workshops (WAINA)},
  pages     = {122--127},
  year      = {2012}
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

@inproceedings{cardenas2011attacks,
  author    = {C{{\'a}}rdenas, Alvaro A. and Amin, Saurabh and Lin, Zong-Syun and Huang, Yu-Lun and Huang, Chi-Yen and Sastry, Shankar},
  title     = {Attacks Against Process Control Systems: Risk Assessment, Detection, and Response},
  booktitle = {Proceedings of the 6th ACM Symposium on Information, Computer and Communications Security (ASIACCS)},
  pages     = {355--366},
  year      = {2011}
}

@article{goldenberg2013modbus,
  author  = {Goldenberg, Niv and Wool, Avishai},
  title   = {Accurate Modeling of {Modbus/TCP} for Intrusion Detection in {SCADA} Systems},
  journal = {International Journal of Critical Infrastructure Protection},
  volume  = {6},
  number  = {2},
  pages   = {63--75},
  year    = {2013}
}

@inproceedings{krotofil2013ics,
  author    = {Krotofil, Marina and Gollmann, Dieter},
  title     = {Industrial Control Systems Security: What Is Happening?},
  booktitle = {Proceedings of the 11th IEEE International Conference on Industrial Informatics (INDIN)},
  pages     = {670--675},
  year      = {2013}
}

@inproceedings{urbina2016limiting,
  author    = {Urbina, David I. and Giraldo, Jairo A. and Cardenas, Alvaro A. and Tippenhauer, Nils Ole and Valente, Junia and Faisal, Mustafa and Ruths, Justin and Candell, Richard and Sandberg, Henrik},
  title     = {Limiting the Impact of Stealthy Attacks on Industrial Control Systems},
  booktitle = {Proceedings of the 2016 ACM SIGSAC Conference on Computer and Communications Security (CCS)},
  pages     = {1092--1105},
  year      = {2016}
}

@techreport{lee2016ukraine,
  author      = {Lee, Robert M. and Assante, Michael J. and Conway, Tim},
  title       = {Analysis of the Cyber Attack on the {Ukrainian} Power Grid},
  institution = {E-ISAC / SANS Industrial Control Systems},
  year        = {2016}
}

@techreport{cherepanov2017industroyer,
  author      = {Cherepanov, Anton},
  title       = {{Win32/Industroyer}: A New Threat for Industrial Control Systems},
  institution = {ESET Research White Paper},
  year        = {2017}
}

@article{kleinmann2017s7,
  author  = {Kleinmann, Amit and Wool, Avishai},
  title   = {Automatic Construction of Statechart-Based Anomaly Detection Models for Multi-Threaded Industrial Control Systems},
  journal = {ACM Transactions on Intelligent Systems and Technology},
  volume  = {8},
  number  = {4},
  pages   = {1--21},
  year    = {2017}
}

@techreport{dipinto2018triton,
  author      = {Di Pinto, Alessandro and Dragoni, Younes and Carcano, Andrea},
  title       = {{TRITON}: The First {ICS} Cyber Attack on Safety Instrument Systems},
  institution = {Black Hat USA / Nozomi Networks},
  year        = {2018}
}

@inproceedings{goh2016swat,
  author    = {Goh, Jonathan and Adepu, Sridhar and Junejo, Khurum Nazir and Mathur, Aditya},
  title     = {A Dataset to Support Research in the Design of Secure Water Treatment Systems},
  booktitle = {Proceedings of the 11th International Conference on Critical Information Infrastructures Security (CRITIS)},
  pages     = {88--99},
  year      = {2016}
}

@inproceedings{lemay2016modbus,
  author    = {Lemay, Antoine and Fernandez, Jos{\'e} M.},
  title     = {Providing {SCADA} Network Data Sets for Intrusion Detection Research},
  booktitle = {Proceedings of the 9th USENIX Workshop on Cyber Security Experimentation and Test (CSET)},
  year      = {2016}
}

@inproceedings{ahmed2017wadi,
  author    = {Ahmed, Chuadhry Mujeeb and Palleti, Venkata Reddy and Mathur, Aditya P.},
  title     = {{WADI}: A Water Distribution Testbed for Research in the Design of Secure Cyber Physical Systems},
  booktitle = {Proceedings of the 3rd International Workshop on Cyber-Physical Systems for Smart Water Networks (CySWATER)},
  pages     = {25--28},
  year      = {2017}
}

@inproceedings{mirsky2018kitsune,
  author    = {Mirsky, Yisroel and Doitshman, Tomer and Elovici, Yuval and Shabtai, Asaf},
  title     = {Kitsune: An Ensemble of Autoencoders for Online Network Intrusion Detection},
  booktitle = {Proceedings of the Network and Distributed System Security Symposium (NDSS)},
  year      = {2018}
}

@inproceedings{hundman2018telemanom,
  author    = {Hundman, Kyle and Constantinou, Valentino and Laporte, Christopher and Colwell, Ian and Soderstrom, Tom},
  title     = {Detecting Spacecraft Anomalies Using {LSTMs} and Nonparametric Dynamic Thresholding},
  booktitle = {Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining},
  pages     = {387--395},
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

@inproceedings{hoiland2018xdp,
  author    = {H{\o}iland-J{\o}rgensen, Toke and Brouer, Jesper Dangaard and Borkmann, Daniel and Fastabend, John and Herbert, Tom and Ahern, David and Miller, David},
  title     = {The {eXpress Data Path}: Fast Programmable Packet Processing in the Operating System Kernel},
  booktitle = {Proceedings of the 14th International Conference on Emerging Networking EXperiments and Technologies (CoNEXT)},
  pages     = {54--66},
  year      = {2018}
}

@inproceedings{su2019omnianomaly,
  author    = {Su, Ya and Zhao, Youjian and Niu, Chenhao and Liu, Rong and Sun, Wei and Pei, Dan},
  title     = {Robust Anomaly Detection for Multivariate Time Series through Stochastic Recurrent Neural Network},
  booktitle = {Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining},
  pages     = {2828--2837},
  year      = {2019}
}

@inproceedings{li2019madgan,
  author    = {Li, Dan and Chen, Dacheng and Jin, Baihong and Shi, Lei and Goh, Jonathan and Ng, See-Kiong},
  title     = {{MAD-GAN}: Multivariate Anomaly Detection for Time Series Data with Generative Adversarial Networks},
  booktitle = {Proceedings of the 28th International Conference on Artificial Neural Networks (ICANN)},
  pages     = {703--716},
  year      = {2019}
}

@article{ames2017cbf,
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

@article{paparrizos2022vus,
  author  = {Paparrizos, John and Boniol, Paul and Palpanas, Themis and Tsay, Ruey S. and Elmore, Aaron and Franklin, Michael J.},
  title   = {Volume Under the Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly Detection},
  journal = {Proceedings of the VLDB Endowment},
  volume  = {15},
  number  = {11},
  pages   = {2774--2787},
  year    = {2022}
}

@article{ferrag2022edgeiiot,
  author  = {Ferrag, Mohamed Amine and Friha, Othmane and Hamouda, Djallel and Maglaras, Leandros and Janicke, Helge},
  title   = {{Edge-IIoTset}: A New Comprehensive Realistic Cyber Security Dataset of {IoT} and {IIoT} Applications},
  journal = {IEEE Access},
  volume  = {10},
  pages   = {40281--40306},
  year    = {2022}
}

@misc{radoglou2022electron,
  author       = {Radoglou-Grammatikis, Panagiotis and Sarigiannidis, Panagiotis and Efstathopoulos, Georgios and Karypidis, Paris-Alexandros and Sarigiannidis, Antonios},
  title        = {{IEC} 60870-5-104 Intrusion Detection Dataset ({ELECTRON/UOWM})},
  howpublished = {Zenodo Record 7108614},
  year         = {2022}
}

@inproceedings{wu2023timesnet,
  author    = {Wu, Haixu and Hu, Tengge and Liu, Yong and Zhou, Hang and Wang, Jianmin and Long, Mingsheng},
  title     = {{TimesNet}: Temporal 2D-Variation Modeling for General Time Series Analysis},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023}
}

@article{neto2023ciciot,
  author  = {Neto, Euclides Carlos Pinto and Dadkhah, Sajjad and Ferreira, Raphael and Zohourian, Alireza and Lu, Rongxing and Ghorbani, Ali A.},
  title   = {{CICIoT2023}: A Real-Time Dataset and Benchmark for Large-Scale Attacks in {IoT} Environment},
  journal = {Sensors},
  volume  = {23},
  number  = {13},
  pages   = {5941},
  year    = {2023}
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
  title       = {{IEC} 62443-4-2: Security for Industrial Automation and Control Systems --- Technical Security Requirements for {IACS} Components},
  institution = {International Electrotechnical Commission},
  year        = {2019}
}

@techreport{iec61508,
  title       = {{IEC} 61508: Functional Safety of Electrical/Electronic/Programmable Electronic Safety-Related Systems},
  institution = {International Electrotechnical Commission},
  year        = {2010}
}

@misc{eunis2,
  author       = {{European Parliament and Council}},
  title        = {Directive ({EU}) 2022/2555 on Measures for a High Common Level of Cybersecurity Across the Union ({NIS2})},
  howpublished = {Official Journal of the European Union},
  year         = {2022}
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
  howpublished = {Zenodo \& HuggingFace Datasets (CC-BY-4.0), Aryorithm Technologies B.V.},
  year         = {2026}
}

@article{saberifard2026qualv2,
  author  = {Saberifard, Kamran},
  title   = {{Sentinel-CPS-Qual v2.0}: A Deep Six-Layer Industrial Qualification Platform Bridging {TRL-4} to {TRL-7} for Sovereign Cyber-Physical {AI} Systems},
  journal = {SSRN Preprint Technical Report (23 pp.)},
  note    = {SSRN Preprint},
  year    = {2026}
}
"""


ABSTRACT_TXT = (
    "Industrial adoption of deep learning intrusion detectors for Operational Technology (OT) and Cyber-Physical Systems (CPS) "
    "remains impeded by synthetic-only validations, inflated Point-Adjusted F1 (PA-F1) metrics, and prohibitive edge compute demands. "
    "Extending our prior sovereign verification lineage (CERN/Zenodo 10.5281/zenodo.23598779, SSRN 10.2139/ssrn.7753821, "
    "Sentinel-50-CPS v1.0.0, and Sentinel-CPS-Qual v2.0), we present a strictly isolated, same-machine empirical benchmark comparing "
    "Blackbox Sentinel---uniting zero-allocation compiled C++20 protocol and Control Barrier Function (CBF) guards (libics\\_guard.so) "
    "with single-threaded CPU ONNX shift-equivariant dual-physics predictors (xInfer) and finite-sample Split-Conformal calibration---"
    "against nine established industrial and peer-reviewed systems (Suricata 8.0.3, Zeek, Kitsune, USAD, GDN, TranAD, Anomaly "
    "Transformer, MLP, and 1D-ResNet) across seven public corpora (HAI 23.05, BATADAL, SKAB, 4SICS, ELECTRON IEC-104, cached "
    "TRITON/DNP3/Modbus, and stateful-TCP Semantic-Physics payloads). Under isolated taskset -c 0 single-core profiling with kernel "
    "VmHWM memory accounting, Blackbox Sentinel ranks \\#1 in strict non-inflated Point-F1 across BATADAL (0.4868), HAI\\_23.05\\_test1 "
    "(0.2050, ROC 0.8379), and unseen-regime HAI\\_23.05\\_test2 (0.3036, ROC 0.6775; paired Wilcoxon p = 0.03125 vs. USAD, GDN, and "
    "Anomaly Transformer), while slashing edge memory by 9.0x--12.0x (57.1--58.3 MB vs. 518--711 MB) and latency by 5.2x--10.9x. At "
    "the OT wire layer, Sentinel intercepts 100.0\\% of RFC-compliant unsafe physical commands (vs. 0.0\\%--16.7\\% for "
    "Suricata/Zeek/Kitsune) in 547.5 ns and achieves 1.0000 F1/ROC/PR (0.00\\% FPR) in 8.52 us on unseen IEC-104 ASDU substation RTUs."
)

COMMON_COLORS = r"""
\definecolor{aryoblue}{HTML}{0F3D6E}
\definecolor{aryocrimson}{HTML}{B8293D}
\definecolor{aryotint}{HTML}{EBF3FA}
\definecolor{slatebar}{HTML}{8A9BAE}
\definecolor{aryogreen}{HTML}{1B6B50}
\definecolor{aryogold}{HTML}{C68B17}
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

    # Figure 5 coordinates: PA-F1 Inflation Gap on SKAB & BATADAL FA/Day vs Event-F1
    skab_pt_coords = (
        f"(USAD,{b_skab['USAD']['metrics']['point_f1']:.3f}) "
        f"(GDN,{b_skab['GDN']['metrics']['point_f1']:.3f}) "
        f"(TranAD,{b_skab['TranAD']['metrics']['point_f1']:.3f}) "
        f"(AnomTr,{b_skab['AnomalyTransformer']['metrics']['point_f1']:.3f}) "
        f"(Sentinel,{b_skab['Sentinel_Unified']['metrics']['point_f1']:.3f})"
    )
    skab_pa_coords = (
        f"(USAD,{b_skab['USAD']['metrics']['legacy_pa_f1_ref']:.3f}) "
        f"(GDN,{b_skab['GDN']['metrics']['legacy_pa_f1_ref']:.3f}) "
        f"(TranAD,{b_skab['TranAD']['metrics']['legacy_pa_f1_ref']:.3f}) "
        f"(AnomTr,{b_skab['AnomalyTransformer']['metrics']['legacy_pa_f1_ref']:.3f}) "
        f"(Sentinel,{b_skab['Sentinel_Unified']['metrics']['legacy_pa_f1_ref']:.3f})"
    )
    bat_ev_other = (
        f"(USAD,{b_bat['USAD']['metrics']['event_f1']:.3f}) "
        f"(GDN,{b_bat['GDN']['metrics']['event_f1']:.3f}) "
        f"(TranAD,{b_bat['TranAD']['metrics']['event_f1']:.3f}) "
        f"(AnomTr,{b_bat['AnomalyTransformer']['metrics']['event_f1']:.3f})"
    )
    bat_ev_ours = f"(Sentinel,{b_bat['Sentinel_Unified']['metrics']['event_f1']:.3f})"

    s_asdu_u = a_asdu["unsupervised"]
    s_asdu_s = a_asdu["supervised"]
    s_fl_c = a_flow["ELECTRON_c_ci_na_1_Flow"]
    s_fl_m = a_flow["ELECTRON_mitm_drop_Flow"]

    sec_methods = "Materials and Methods" if mdpi_headings else "Proposed Two-Plane Architecture, Theory, and Complexity"
    sec_results = "Results" if mdpi_headings else "Empirical Results"
    sec_disc = "Discussion" if mdpi_headings else "Engineering Discussion, Standards Alignment, and Commissioning"
    sec_conc = "Conclusions" if mdpi_headings else "Conclusion"

    exec_block = ""
    if is_dossier:
        exec_block = r"""
\section{Executive Qualification Verdict for Industrial Operators}
\begin{itemize}
  \item \textbf{9.0$\times$--12.0$\times$ Edge Memory Reduction:} Across all 86-channel HIL and 246k-packet hardware rack benchmarks, \textbf{Blackbox Sentinel} sustains \textbf{57.1--58.3 MB} kernel Peak RSS (\texttt{VmHWM}) versus \textbf{518--527 MB} for PyTorch SOTA models and \textbf{684--711 MB} for Suricata 8.0.3.
  \item \textbf{Sub-Millisecond PLC Scan Compliance:} Single-core P99 latency reaches \textbf{31.24 $\mu$s} on wire streams (\texttt{xInfer-Wire}), \textbf{49.36 $\mu$s} on BATADAL, and \textbf{109.79 $\mu$s} on 86-channel HAI 23.05 (\textbf{1.10\%} of a 10 ms PLC scan cycle), paired with \textbf{547.5 ns} native C++20 \texttt{libics\_guard.so} wire inspection.
  \item \textbf{Closing the OT Semantic Blind Spot:} On RFC-compliant yet physically dangerous Modbus/S7/IEC-104/DNP3 actuation frames, Suricata 8.0.3 catches \textbf{16.7\%} (at 32.6\% benign FPR) and Zeek/Kitsune catch \textbf{0.0\%}, whereas \textbf{Blackbox Sentinel} intercepts \textbf{100.0\%} at \textbf{1.52\%} benign FPR.
  \item \textbf{Lineage Anchored in Open Reproducibility:} Directly extends our published CERN/Zenodo (\texttt{10.5281/zenodo.23598779})~\cite{saberifard2026zenodo}, SSRN (\texttt{10.2139/ssrn.7753821})~\cite{saberifard2026sentinel14d}, \texttt{Sentinel-50-CPS v1.0.0}~\cite{saberifard2026sentinel50}, and 36-case \texttt{Sentinel-CPS-Qual v2.0}~\cite{saberifard2026qualv2} qualification artifacts onto external third-party public benchmarks.
\end{itemize}
"""

    usenix_ethics = ""
    if is_usenix:
        usenix_ethics = r"""
\section{Ethics Considerations and Open Science}
All experiments were executed exclusively against publicly released, institutionally anonymized industrial datasets (ETRI HAI 23.05, BATADAL, SKAB, Netresec 4SICS, EU H2020 ELECTRON/UOWM IEC-104) and isolated virtualized captures; zero live critical infrastructure networks or private human subjects were probed. All benchmark code, chronological loaders, isolated \texttt{taskset} profilers, and signed JSON scorecards are preserved for independent reproduction alongside \texttt{Sentinel-50-CPS v1.0.0}~\cite{saberifard2026sentinel50} and \texttt{Sentinel-CPS-Qual v2.0}~\cite{saberifard2026qualv2}.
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
Operational Technology (OT) and Cyber-Physical Systems (CPS) governing municipal water utilities, electrical substations, grid-scale lithium-ion battery energy storage systems (BESS), and ISO/TS~15066 collaborative robotics operate under stringent determinism and safety invariants~\cite{{iec61508,iec62443}}. Yet a wide credibility chasm persists between academic intrusion-detection publications and industrial commissioning. Although modern deep learning anomaly detectors frequently report F1 scores exceeding $0.95$, utility Chief Information Security Officers (CISOs) and plant automation engineers routinely reject purely containerized simulations and synthetic benchmark figures.

Four structural pathologies explain this skepticism:
\begin{{enumerate}}
  \item \textbf{{Heterogeneous Comparison Bias:}} Competing baselines are routinely transcribed from separate papers evaluated on incompatible GPUs, sampling rates, and feature scalers rather than executed sequentially under identical pinned CPU cores and memory caps.
  \item \textbf{{Severe Metric Inflation:}} Legacy Point-Adjusted F1 (\texttt{{PA-F1}}) credits an entire multi-minute attack campaign whenever a detector flags a single point inside it, allowing near-random alert sequences to score $>0.90$~\cite{{tatbul2018range,kim2022towards,paparrizos2022vus}}, while random sliding-window permutation leaks future trajectories into training and test-set threshold peeking inflates recall artificially.
  \item \textbf{{Unaccounted Edge Resource Ceilings:}} PyTorch Transformers and Graph Attention networks frequently require $>500$~MB of Resident Set Size (RSS) RAM and suffer Python garbage-collection tail spikes incompatible with $10$~ms Programmable Logic Controller (PLC) scan cycles.
  \item \textbf{{Decoupled Wire-vs.-Physics Defenses:}} Network deep-packet inspection (DPI) engines such as Suricata and Zeek parse protocol syntax without physical process awareness, leaving RFC-compliant yet physically lethal PLC commands unchallenged~\cite{{urbina2016limiting,langner2011stuxnet}}.
\end{{enumerate}}

In our prior research program---establishing the sovereign sub-microsecond kernel/CBF architecture of \textbf{{Blackbox Sentinel}} (CERN/Zenodo \texttt{{10.5281/zenodo.23598779}})~\cite{{saberifard2026zenodo}}, formalizing the 14-dimensional deterministic verification methodology of \textbf{{Sentinel-Lab}} (SSRN \texttt{{10.2139/ssrn.7753821}})~\cite{{saberifard2026sentinel14d}}, releasing the 50-artifact open-access \textbf{{Sentinel-50-CPS v1.0.0}} forensic corpus~\cite{{saberifard2026sentinel50}}, and demonstrating 36/36 closed-loop qualification across four RK4 nonlinear plants in \textbf{{Sentinel-CPS-Qual v2.0}}~\cite{{saberifard2026qualv2}}---we proved deterministic safety across controlled hardware-in-the-loop twins. To answer the critical industrial question of how our stack performs head-to-head against established commercial and academic detectors on \emph{{external, third-party public benchmarks}}, this paper introduces a unified \textbf{{Same-Machine Empirical Benchmark Suite}} evaluating \textbf{{Blackbox Sentinel}} alongside \textbf{{nine renowned competitors}}---Suricata~8.0.3, Zeek, Kitsune~\cite{{mirsky2018kitsune}}, USAD~\cite{{audibert2020usad}}, GDN~\cite{{deng2021gdn}}, TranAD~\cite{{tuli2022tranad}}, Anomaly Transformer~\cite{{xu2022anomaly}}, MLP, and 1D-ResNet---under identical isolated \texttt{{taskset -c 0}} single-core pinning and uncontaminated kernel \texttt{{VmHWM}} accounting.

Our work delivers five foundational contributions:
\begin{{itemize}}
  \item \textbf{{Dual-Track Public Evaluation Harness:}} Unites \emph{{Track B}} (physical CPS telemetry: \textbf{{HAI 23.05}}~\cite{{shin2023hai}}, \textbf{{BATADAL}}~\cite{{taormina2018batadal}}, \textbf{{SKAB}}~\cite{{katser2020skab}}) and \emph{{Track A}} (OT wire PCAPs, TCP flows, and L7 ASDU flows: \textbf{{4SICS}}~\cite{{netresec4sics}}, \textbf{{ELECTRON IEC-104}}~\cite{{radoglou2022electron}}, cached \textbf{{TRITON/DNP3/Modbus}}, and stateful-TCP \textbf{{Semantic-Physics}}) with strict chronological and unseen-substation separation.
  \item \textbf{{Shift-Equivariant Two-Plane Architecture with Four Formal Theorems:}} Proves DC operating-point shift equivariance, finite-sample Split-Conformal false-alarm coverage, zero-allocation Nagumo CBF forward invariance, and three-layer information-theoretic protocol separability.
  \item \textbf{{\#1 Non-Inflated Accuracy at 9.0$\times$--12.0$\times$ Lower Memory:}} Ranks \#1 in strict Point-F1 across \textbf{{BATADAL}} ({b_bat['Sentinel_Unified']['metrics']['point_f1']:.4f}), \textbf{{HAI\_23.05\_test1}} ({b_hai1['Sentinel_Unified']['metrics']['point_f1']:.4f}, ROC {b_hai1['Sentinel_Unified']['metrics']['roc_auc']:.4f}), and unseen-regime \textbf{{HAI\_23.05\_test2}} ({b_hai2['Sentinel_Unified']['metrics']['point_f1']:.4f}, ROC {b_hai2['Sentinel_Unified']['metrics']['roc_auc']:.4f}, $p = 0.03125$ Wilcoxon) inside \textbf{{57.1--58.3 MB}} RAM and \textbf{{8.5--39.3 $\mu$s}} single-core latency.
  \item \textbf{{Closing the Semantic Blind Spot \& Proving L7 ASDU Lift:}} Intercepts \textbf{{100.0\%}} of protocol-valid unsafe OT writes in \textbf{{547.5 ns}} (vs.\ 0.0\%--16.7\% for Suricata/Zeek/Kitsune) and achieves \textbf{{1.0000}} F1/ROC/PR (\textbf{{0.00\%}} FPR) in \textbf{{8.52 $\mu$s}} on unseen IEC-104 ASDU substation RTUs.
  \item \textbf{{Transparent Failure-Mode \& Regulatory Audit:}} Exposes how \texttt{{PA-F1}} ($0.99+$) conceals cross-rig drift on SKAB and maps every measured metric directly onto IEC~62443-4-2, IEC~61508, EU~NIS2, and the EU~AI~Act.
\end{{itemize}}

\section{{Research History and Related Work}}
The scientific evolution of cyber-physical and industrial intrusion detection spans nearly three decades and four major architectural eras, each catalyzed by real-world industrial compromises that exposed structural limitations in prevailing defenses.

\subsection{{Era I (1998--2015): Signature DPI, Protocol Automata, and Historic ICS Cyberweapons}}
Network intrusion detection originated in enterprise IT through signature-matching engines such as Snort~\cite{{roesch1999snort}}, multithreaded Suricata~\cite{{albin2012suricata}}, and stateful protocol-scripting analyzers pioneered by Bro/Zeek~\cite{{paxson1999bro}}. As industrial facilities connected legacy serial PLCs over Ethernet via Modbus/TCP, Siemens S7comm, DNP3, and IEC 60870-5-104, researchers recognized that Purdue-model air gaps no longer guaranteed isolation~\cite{{krotofil2013ics}}. Early OT-specific defenses modeled industrial polling periodicity via deterministic finite automata (DFA), notably Goldenberg and Wool's Modbus/TCP DFA~\cite{{goldenberg2013modbus}} and Kleinmann and Wool's statechart models for multi-threaded S7comm PLCs~\cite{{kleinmann2017s7}}, complemented by community Emerging Threats SCADA signatures and CISA ICSNPP parsers.

However, four watershed cyber-physical incidents proved that wire-grammar verification alone is fundamentally insufficient. \textbf{{Stuxnet}} (2010)~\cite{{langner2011stuxnet}} compromised Siemens Step~7 controllers by issuing syntactically authentic frequency-converter commands while replaying benign sensor recordings to operator HMIs. The \textbf{{2015--2016 Ukrainian power grid attacks}}~\cite{{lee2016ukraine}} and \textbf{{Win32/Industroyer}}~\cite{{cherepanov2017industroyer}} weaponized legitimate IEC-104 and IEC-61850 substation control commands to open circuit breakers remotely. In 2017, \textbf{{TRITON/TRISIS}}~\cite{{dipinto2018triton}} targeted Triconex Safety Instrumented Systems (SIS) over TriStation UDP payloads, attempting to disable plant safety interlocks directly. In 2021, the Oldsmar municipal water intrusion demonstrated that even an authorized HMI setpoint change (raising NaOH dosing $100\times$) can cause catastrophic physical harm without violating a single network packet rule. C{{\'a}}rdenas et al.~\cite{{cardenas2011attacks}} and Urbina et al.\ (\emph{{ACM CCS}} 2016)~\cite{{urbina2016limiting}} formalized this physics-vs.-syntax dichotomy, proving that stealthy attackers can shift physical states indefinitely inside static alarm bounds unless process dynamics and actuation invariants are enforced jointly.

\subsection{{Era II (2016--2021): Public Physical Testbeds, Streaming Wire ML, and Graph Detectors}}
To move beyond hand-crafted signatures and synthetic toys, the CPS security community invested in realistic physical and hardware-in-the-loop (HIL) benchmark corpora. iTrust released the six-stage water-treatment \textbf{{SWaT}}~\cite{{goh2016swat}} and distribution \textbf{{WADI}}~\cite{{ahmed2017wadi}} testbeds; Lemay and Fernandez~\cite{{lemay2016modbus}} contributed labeled SCADA Modbus PCAPs; Netresec archived the authentic \textbf{{4SICS Geek Lounge}} physical PLC rack captures~\cite{{netresec4sics}}; Taormina et al.\ organized the \textbf{{BATADAL}} water-distribution attack detection competition~\cite{{taormina2018batadal}}; and Katser and Kozitsin published the physical water-loop \textbf{{SKAB}} corpus~\cite{{katser2020skab}}.

On the algorithmic front, Era~II shifted decisively toward unsupervised deep representation learning. At the packet layer, Mirsky et al.\ introduced \textbf{{Kitsune}} (\emph{{NDSS}} 2018)~\cite{{mirsky2018kitsune}}, pairing incremental damped packet-stream statistics (\texttt{{AfterImage}}) with an ensemble of compact autoencoders (\texttt{{KitNET}}) for online edge deployment. At the sensor-telemetry layer, Hundman et al.\ (\emph{{KDD}} 2018)~\cite{{hundman2018telemanom}} applied LSTM forecasting with nonparametric dynamic thresholding to NASA spacecraft telemetry; Su et al.\ (\emph{{KDD}} 2019)~\cite{{su2019omnianomaly}} modeled stochastic latent transitions in \textbf{{OmniAnomaly}}; Li et al.\ (\emph{{ICANN}} 2019)~\cite{{li2019madgan}} introduced GAN-based reconstruction in \textbf{{MAD-GAN}}; Audibert et al.\ (\emph{{KDD}} 2020)~\cite{{audibert2020usad}} accelerated adversarial training through dual-decoder autoencoders in \textbf{{USAD}}; and Deng and Hooi (\emph{{AAAI}} 2021)~\cite{{deng2021gdn}} pioneered \textbf{{GDN}}, learning directed inter-sensor attention graphs and normalizing per-channel errors via calibration median/IQR scaling. Despite strong headline accuracy, Era~II detectors remained decoupled from wire-protocol enforcement and relied on heavyweight Python/PyTorch runtimes ($>500$~MB RSS).

\subsection{{Era III (2022--2026): Transformers, Next-Gen HIL Corpora, and the Evaluation Crisis}}
Era~III brought self-attention architectures and large-scale IIoT/HIL benchmarks into CPS security. Tuli et al.\ (\emph{{VLDB}} 2022)~\cite{{tuli2022tranad}} proposed \textbf{{TranAD}}, combining positional Transformers with focus-conditioned adversarial dual decoders; Xu et al.\ (\emph{{ICLR}} 2022)~\cite{{xu2022anomaly}} introduced \textbf{{Anomaly Transformer}}, contrasting learnable series-association with Gaussian prior-association via minimax KL optimization; and Wu et al.\ (\emph{{ICLR}} 2023)~\cite{{wu2023timesnet}} reshaped multi-period 1D signals into 2D tensors in \textbf{{TimesNet}}. Concurrently, richer datasets expanded threat coverage, including \textbf{{Edge-IIoTset}}~\cite{{ferrag2022edgeiiot}}, \textbf{{CICIoT2023}}~\cite{{neto2023ciciot}}, the EU H2020 \textbf{{ELECTRON}} IEC-104 smart-grid suite~\cite{{radoglou2022electron}}, and ETRI's 86-channel HIL \textbf{{HAI 23.05}} corpus uniting real GE turbine, Emerson boiler, and FESTO water controllers~\cite{{shin2023hai}}.

Simultaneously, however, a series of landmark evaluation critiques exposed deep methodological flaws across published CPS benchmarks. Tatbul et al.\ (\emph{{NeurIPS}} 2018)~\cite{{tatbul2018range}} proved that standard point-based F1 ignores temporal range structure and introduced range-based precision/recall. Kim et al.\ (\emph{{AAAI}} 2022)~\cite{{kim2022towards}} demonstrated that the ubiquitous Point-Adjusted F1 (\texttt{{PA-F1}}) heuristic inflates even random-guessing baselines above $0.90$ on long attack windows. Paparrizos et al.\ (\emph{{VLDB}} 2022)~\cite{{paparrizos2022vus}} proposed threshold-free Volume Under the Surface (VUS) metrics to counter threshold-peeking bias. Furthermore, recent 2026 empirical audits on HAI~23.05 documented that pure reconstruction networks suffer severe false-alarm fatigue ($>1$ false alarm/day) whenever benign plant setpoints transition across multi-hour operating schedules.

\subsection{{Era IV (2025--2026): Kernel Fast-Paths, Control Barrier Functions, Conformal Bounds, and the Blackbox Sentinel Lineage}}
Era~IV addresses both the safety-determinism gap and the evaluation crisis by uniting four complementary disciplines: (1)~in-kernel programmable packet filtering via Linux eBPF/XDP~\cite{{hoiland2018xdp}}; (2)~formal \textbf{{Control Barrier Functions (CBFs)}}~\cite{{ames2017cbf,ames2019cbf}}, guaranteeing forward invariance of physical safe sets independently of neural network errors; (3)~distribution-free finite-sample \textbf{{Split-Conformal Prediction}}~\cite{{vovk2005conformal,romano2019conformal}}, bounding operational false-alarm rates without parametric assumptions; and (4)~zero-allocation native C++20 and single-threaded ONNX runtimes engineered for deterministic edge appliances.

Our prior research established the complete foundation of this sovereign Era~IV architecture:
\begin{{itemize}}
  \item \textbf{{Blackbox Sentinel Core Architecture (CERN/Zenodo \texttt{{10.5281/zenodo.23598779}})~\cite{{saberifard2026zenodo}}:}} Introduced sub-microsecond eBPF/XDP drops ($<0.84~\mu$s), W\textasciicircum X containment, line-rate AF\_XDP ingestion ($10.25$M--$41.84$M~EPS), zero-allocation C++20 telecontrol/physical CBF cartridges (\texttt{{ics-guard}}, \texttt{{motion-guard}}, \texttt{{net-guard}}), and TPM~2.0 silicon-rooted \texttt{{.slab}} forensic vaults at \$0.00 cloud egress.
  \item \textbf{{14-Dimensional Sentinel-Lab Workbench (SSRN \texttt{{10.2139/ssrn.7753821}})~\cite{{saberifard2026sentinel14d}}:}} Formalized deterministic 14-dimensional verification across live Docker digital twins and six advanced neural-safety pillars (Deep Survival Time-to-Breach, Shannon-Entropy OOD HoneyNet, Amortized Neural Shapley XAI, ISS-Conformal Counterfactual CBF, Physics-Disentangled Temporal $\beta$-VAE, and Neuro-Symbolic AI TRiSM + CBF GenAI Copilots).
  \item \textbf{{\texttt{{Sentinel-50-CPS v1.0.0}} Open Benchmark Corpus~\cite{{saberifard2026sentinel50}}:}} Published 50 cryptographically verified \texttt{{.slab}}/\texttt{{.pcap}}/\texttt{{.csv}} captures under CC-BY-4.0 across Zenodo and HuggingFace Datasets to foster reproducible CPS auditing.
  \item \textbf{{\texttt{{Sentinel-CPS-Qual v2.0}} Deep Six-Layer Industrial Qualification (SSRN Preprint)~\cite{{saberifard2026qualv2}}:}} Demonstrated 36/36 atomic pass qualification across 8 Red-Team APT campaigns, 4 stateful RK4 continuous-time nonlinear plants, 5 binary OT protocols, live TCP MITM/impairment proxies, and true OS \texttt{{SIGKILL}} failover ($4.70$~ms).
\end{{itemize}}
Whereas those four works validated internal closed-loop physical twins and deterministic fault injection, \textbf{{the present paper completes the external credibility bridge}} by benchmarking our compiled C++20 + ONNX defense directly against nine external industry and academic competitors on seven independent public datasets under identical same-machine constraints. Table~\ref{{tab:positioning}} positions all four eras across nine architectural criteria, and Table~\ref{{tab:corpora}} summarizes our seven public benchmark corpora.

\begin{{{t_env}}}[htbp]
\centering
\caption{{Comprehensive Research-Lineage Positioning Across Four Eras of OT and CPS Intrusion Detection}}
\label{{tab:positioning}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llccccccccc}}
\toprule
Era & System / Reference & Wire DPI & RFC-Valid Physics & Shift Equiv. & Conformal Bound & 1-Core $<100\mu$s & RAM $<60$ MB & Non-Inflated Eval & Multi-Layer L7 & Closed-Loop CBF \\
\midrule
Era I & Snort / Suricata 8.0.3~\cite{{roesch1999snort,albin2012suricata}} & \checkmark & $\times$ & $\times$ & $\times$ & $\triangle$ & $\times$ & $\triangle$ & $\triangle$ & $\times$ \\
Era I & Bro / Zeek + ICSNPP~\cite{{paxson1999bro}} & \checkmark & $\times$ & $\times$ & $\times$ & \checkmark & $\times$ & $\triangle$ & \checkmark & $\times$ \\
Era I & Modbus/S7 DFA~\cite{{goldenberg2013modbus,kleinmann2017s7}} & \checkmark & $\triangle$ & $\times$ & $\times$ & \checkmark & \checkmark & $\triangle$ & $\triangle$ & $\times$ \\
Era II & Kitsune (NDSS '18)~\cite{{mirsky2018kitsune}} & $\times$ & $\times$ & $\times$ & $\times$ & \checkmark & $\times$ & $\triangle$ & $\times$ & $\times$ \\
Era II & OmniAnomaly / MAD-GAN~\cite{{su2019omnianomaly,li2019madgan}} & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ \\
Era II & USAD (KDD '20)~\cite{{audibert2020usad}} & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ \\
Era II & GDN (AAAI '21)~\cite{{deng2021gdn}} & $\times$ & $\times$ & $\triangle$ & $\times$ & $\times$ & $\times$ & $\triangle$ & $\times$ & $\times$ \\
Era III & TranAD (VLDB '22)~\cite{{tuli2022tranad}} & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ \\
Era III & Anomaly Transformer ('22)~\cite{{xu2022anomaly}} & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ \\
\rowcolor{{aryotint}} \textbf{{Era IV}} & \textbf{{Blackbox Sentinel~\cite{{saberifard2026zenodo,saberifard2026sentinel14d,saberifard2026qualv2}}}} & \textbf{{\checkmark}} & \textbf{{\checkmark}} & \textbf{{\checkmark}} & \textbf{{\checkmark}} & \textbf{{\checkmark}} & \textbf{{\checkmark}} & \textbf{{\checkmark}} & \textbf{{\checkmark}} & \textbf{{\checkmark}} \\
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

\begin{{{t_env}}}[htbp]
\centering
\caption{{Taxonomy and Zero-Leakage Split Protocol of the Seven Public OT and CPS Benchmark Corpora}}
\label{{tab:corpora}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llccccc}}
\toprule
Track & Public Corpus & Origin / Domain & Dim / Volume & Sampling & Threat Model / Attacks & Zero-Leakage Evaluation Split \\
\midrule
Track B & \textbf{{HAI 23.05}}~\cite{{shin2023hai}} & ETRI GE/Emerson/FESTO HIL & 86 ch / 316 MB & 1 Hz & 52 DCS/PLC attacks; regime shift in \texttt{{test2}} & 80/20 clean \texttt{{train1}} $\rightarrow$ unseen \texttt{{test1}}, \texttt{{test2}} \\
Track B & \textbf{{BATADAL}}~\cite{{taormina2018batadal}} & C-Town Water SCADA & 43 ch / 4.0 MB & 1 hr & 14 stealthy replay \& SCADA concealments & 80/20 clean \texttt{{dataset03}} $\rightarrow$ unseen \texttt{{dataset04}} \\
Track B & \textbf{{SKAB}}~\cite{{katser2020skab}} & Skoltech Physical Water Loop & 8 ch / 0.8 MB & 1 Hz & Valve, cavitation, rotor imbalance, drift & Splice-free 80/20 Run-0 $\rightarrow$ 4 unseen holdout runs \\
Track A & \textbf{{4SICS Lab}}~\cite{{netresec4sics}} & Physical Siemens/Phoenix Rack & 246,137 pkts / 24.5 MB & Live Wire & Mixed IT/OT rack noise, scans, Modbus/S7 & Chronological 50/15/35 + full 1C/4C throughput \\
Track A & \textbf{{ELECTRON}}~\cite{{radoglou2022electron}} & UOWM IEC-104 Substation & 165 MB (.7z) / 111 ASDU & Wire/Flow & \texttt{{c\_ci\_na\_1}} counter-interrogation, \texttt{{mitm\_drop}} & IP/port stripped; unseen \texttt{{attacker3}} \& \texttt{{iecserver6--7}} \\
Track A & \textbf{{Cached ICS}}~\cite{{saberifard2026sentinel50}} & TRITON, DNP3, ModbusTCP & 16,497 pkts / 11 MB & Live Wire & TriStation SIS exploit, DNP3 pipe, Modbus & Full-capture cross-engine alert \& latency audit \\
Track A & \textbf{{Semantic-Physics}} & Stateful-TCP 4-Protocol Suite & 292 pkts / 4 Protocols & Stateful TCP & Malformed FCs vs.\ RFC-valid unsafe writes & Full 3-way TCP handshakes; zero-cheat L7 parsing \\
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

\section{{{sec_methods}}}

\subsection{{Two-Plane Sovereign Edge Architecture}}
Figure~\ref{{fig:arch}} illustrates Blackbox Sentinel's decoupled two-plane architecture, engineered so deterministic physical safety never relies on stochastic neural convergence or cloud connectivity~\cite{{saberifard2026zenodo,saberifard2026qualv2}}.

\begin{{{f_env}}}[htbp]
\centering
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tikzpicture}}[
  node distance=0.8cm and 0.9cm,
  box/.style={{rectangle, rounded corners=3pt, draw=aryoblue, thick, fill=aryotint, text width=3.3cm, align=center, minimum height=1.15cm, font=\scriptsize}},
  p1/.style={{rectangle, rounded corners=3pt, draw=aryocrimson, very thick, fill=red!6, text width=3.7cm, align=center, minimum height=1.25cm, font=\scriptsize}},
  p2/.style={{rectangle, rounded corners=3pt, draw=aryogreen, very thick, fill=green!6, text width=3.9cm, align=center, minimum height=1.25cm, font=\scriptsize}},
  outb/.style={{rectangle, rounded corners=3pt, draw=black!70, thick, fill=gray!10, text width=3.2cm, align=center, minimum height=1.15cm, font=\scriptsize}},
  arr/.style={{-{{Stealth[length=2.4mm]}}, thick, draw=black!75}}
]
  \node[box] (in) {{\textbf{{OT Wire \& HIL Telemetry}}\\Modbus/S7/IEC-104/DNP3\\\& $D$-Ch Sensor Streams}};
  \node[p1, above right=0.15cm and 1.0cm of in] (plane1) {{\textbf{{Plane 1: Native C++20 Guard}}\\ \texttt{{libics\_guard.so}} (Zero-Alloc)\\Protocol Policy + Nagumo CBF\\(\textbf{{547.5 ns}} wire / $3$-of-$4$ persist)}};
  \node[p2, below right=0.15cm and 1.0cm of in] (plane2) {{\textbf{{Plane 2: ONNX \texttt{{xInfer}} Engine}}\\Shift-Equivariant Delta-TCN +\\Zero-Self-Loop Spatial Predictor\\(\textbf{{8.5--39.3 $\mu$s}}, \textbf{{57--58 MB}} RSS)}};
  \node[box, right=1.0cm of plane2, text width=3.2cm] (conf) {{\textbf{{Split-Conformal Gate}}\\Held-Out Clean $\mathcal{{D}}_{{\text{{cal}}}}$\\$\tau_{{\alpha}}$ + EMA Persistence}};
  \node[outb, right=1.0cm of plane1, yshift=-0.75cm] (act) {{\textbf{{Deterministic Verdict}}\\Shadow Audit (\texttt{{0}} writes)\\or Fail-Safe Interlock\\+ Immutable \texttt{{.slab}} Vault}};

  \draw[arr] (in.east) -- ++(0.38,0) |- (plane1.west);
  \draw[arr] (in.east) -- ++(0.38,0) |- (plane2.west);
  \draw[arr] (plane2.east) -- (conf.west);
  \draw[arr] (plane1.east) -| (act.north);
  \draw[arr] (conf.east) -| (act.south);
\end{{tikzpicture}}%
}}
\caption{{Blackbox Sentinel Two-Plane Architecture uniting zero-allocation compiled C++20 protocol/CBF invariants (\texttt{{libics\_guard.so}}) with single-threaded CPU ONNX shift-equivariant physics inference (\texttt{{xInfer}}) and finite-sample Split-Conformal gating.}}
\label{{fig:arch}}
\end{{{f_env}}}

\textbf{{Plane 1 (Native C++20 \texttt{{libics\_guard.so}}):}} Linked directly in-process via \texttt{{libics\_guard\_c\_bridge.so}}, Plane~1 inspects raw Ethernet/IPv4/TCP payloads in zero-allocation C++20: Modbus/TCP (\texttt{{:502}}) rejects illegal function codes and unauthorized safety-register writes; Siemens S7comm (\texttt{{:102}}) blocks unauthorized DB writes and \texttt{{CPU STOP}} (\texttt{{0x29}}); IEC 60870-5-104 (\texttt{{:2404}}) intercepts spurious breaker trips (\texttt{{Type 45/46}}); and IEEE~1815 DNP3 (\texttt{{:20000}}) handles little-endian \texttt{{0x0564}} (\texttt{{0x64 0x05}}) sync framing to halt \texttt{{Direct Operate}} (\texttt{{0x05}}) and \texttt{{Cold Restart}} (\texttt{{0x0D}}). On multivariate continuous telemetry, Plane~1 normalizes dynamic step velocities against clean calibration $99.95$th percentiles before invoking \texttt{{bridge\_eval\_plant\_cbf}} with a $3$-of-$4$ persistence filter so isolated benign PLC setpoint toggles never generate spurious alarms.

\textbf{{Plane 2 (Shift-Equivariant Dual-Physics ONNX \texttt{{xInfer}}):}} Let $X_t = [x_{{t-W+1}}, \dots, x_t] \in \mathbb{{R}}^{{W \times D}}$ denote a causal sliding window of $D$ standardized sensors. To prevent false-alarm cascades under slow benign setpoint transitions (for instance, pump setpoint \texttt{{P1\_PP04SP}} shifting $-8.87\sigma$ during benign HAI~23.05 operation), \texttt{{SentinelDualPhysicsNet}} forms locally centered histories $\tilde{{X}}_t = X_{{t-W+1:t-1}} - \mathbf{{1}} x_{{t-1}}^\top$ and step differences $\Delta X_t = X_{{t-W+2:t-1}} - X_{{t-W+1:t-2}}$. A causal dilated 1D-TCN predicts the physical transition $\widehat{{\Delta x}}_t = f_{{\theta}}(\tilde{{X}}_t, \Delta X_t)$ with temporal residual $r_t^{{\Delta}} = |(x_t - x_{{t-1}}) - \widehat{{\Delta x}}_t|$. Simultaneously, to catch sustained static spoofing plateaus (as in BATADAL), a zero-self-loop cross-sensor branch predicts $\hat{{x}}_t^{{\text{{sp}}}} = (W_{{\text{{cr}}}} \odot (\mathbf{{1}}\mathbf{{1}}^\top - I_D)) x_t + b_{{\text{{cr}}}}$ with residual $r_t^{{\text{{sp}}}} = |x_t - \hat{{x}}_t^{{\text{{sp}}}}|$. Per-channel calibration medians $(\tilde{{\mu}}^{{\Delta}}, \tilde{{\mu}}^{{\text{{sp}}}})$ and interquartile ranges $(\tilde{{\sigma}}^{{\Delta}}, \tilde{{\sigma}}^{{\text{{sp}}}})$ fit exclusively on held-out clean $\mathcal{{D}}_{{\text{{cal}}}}$ are baked directly inside the exported single-file ONNX graph (\texttt{{opset 18}}, \texttt{{intra\_op\_num\_threads=1}}):
\begin{{equation}}
\label{{eq:score}}
S(X_t) = 0.55\,\Phi_k\!\left(\frac{{r_t^{{\Delta}} - \tilde{{\mu}}^{{\Delta}}}}{{\tilde{{\sigma}}^{{\Delta}}}}\right) + 0.45\,\Phi_k\!\left(\log\!\left(1 + \left[\frac{{r_t^{{\text{{sp}}}} - \tilde{{\mu}}^{{\text{{sp}}}}}}{{\tilde{{\sigma}}^{{\text{{sp}}}}}}\right]_+\right)\right),
\end{{equation}}
where $\Phi_k(v) = 0.65\,\text{{mean}}(\text{{TopK}}_k(v)) + 0.35\,\text{{mean}}(v)$ fuses localized single-sensor anomalies with global plant shifts while $\log(1+\cdot)$ prevents any single drifting setpoint from hijacking the score.

\subsection{{Theoretical Guarantees and Online Execution Algorithm}}
\begin{{btheorem}}[DC Operating-Point Shift Equivariance]
\label{{thm:shift}}
Let $X_t' = X_t + \mathbf{{1}} c^\top$ denote an arbitrary constant operating-point offset $c \in \mathbb{{R}}^D$ across a causal window of length $W$. Then the temporal transition residual satisfies $r_t^{{\Delta}}(X_t') = r_t^{{\Delta}}(X_t)$ identically for all $c \in \mathbb{{R}}^D$, whereas any absolute-level reconstruction autoencoder with bounded latent bias incurs squared error growing as $\Omega(\|(I - \Pi_{{\text{{train}}}})c\|_2^2)$.
\end{{btheorem}}
\begin{{proof}}
By construction, $\tilde{{X}}_t' = (X_{{t-W+1:t-1}} + \mathbf{{1}} c^\top) - \mathbf{{1}}(x_{{t-1}} + c)^\top = \tilde{{X}}_t$ and $\Delta X_t' = \Delta X_t$. Consequently $\widehat{{\Delta x}}_t' = f_{{\theta}}(\tilde{{X}}_t', \Delta X_t') = \widehat{{\Delta x}}_t$, and the true transition satisfies $(x_t + c) - (x_{{t-1}} + c) = x_t - x_{{t-1}}$. Hence $r_t^{{\Delta}}(X_t') = r_t^{{\Delta}}(X_t)$. Conversely, an autoencoder trained on centered baseline trajectories maps off-manifold shifts $c$ toward its training subspace $\Pi_{{\text{{train}}}}$, yielding residual energy $\|(I - \Pi_{{\text{{train}}}})c\|_2^2$.
\end{{proof}}

\begin{{btheorem}}[Finite-Sample Split-Conformal False-Alarm Coverage]
\label{{thm:conformal}}
Let $\{{\tilde{{S}}_1, \dots, \tilde{{S}}_{{n_c}}\}}$ be EMA-smoothed nonconformity scores evaluated on clean held-out calibration windows $\mathcal{{D}}_{{\text{{cal}}}}$, and set $\tau_{{\alpha}} = \text{{Quantile}}\!\left(\{{\tilde{{S}}_i\}}_{{i=1}}^{{n_c}};\; \lceil (n_c + 1)(1 - \alpha)\rceil / n_c\right)$. Under exchangeability between benign test windows and $\mathcal{{D}}_{{\text{{cal}}}}$, the marginal false-positive probability satisfies $\mathbb{{P}}(\tilde{{S}}_{{\text{{test}}}} > \tau_{{\alpha}} \mid y = 0) \le \alpha$.
\end{{btheorem}}
\begin{{proof}}
Follows directly from the rank-uniformity property of exchangeable split-conformal order statistics~\cite{{vovk2005conformal,romano2019conformal}}, whereby the rank of $\tilde{{S}}_{{\text{{test}}}}$ among $n_c + 1$ exchangeable scores is uniformly distributed over $\{{1, \dots, n_c + 1\}}$.
\end{{proof}}

\begin{{btheorem}}[Nagumo Forward Invariance of Plane 1 C++20 Guard]
\label{{thm:cbf}}
Define the physical safe set $\mathcal{{C}} = \{{x \in \mathbb{{R}}^n : h(x) \ge 0\}}$ with continuously differentiable barrier $h(x)$ enforced natively by \texttt{{libics\_guard.so}}. Whenever Plane~1 vetoes any command $u$ violating $\dot{{h}}(x, u) + \gamma h(x) < 0$ ($\gamma > 0$) and projects onto a feasible safe fallback $u_{{\text{{safe}}}}$, $\mathcal{{C}}$ is forward invariant: $x(0) \in \mathcal{{C}} \implies x(t) \in \mathcal{{C}}\;\forall t \ge 0$~\cite{{ames2017cbf,ames2019cbf}}.
\end{{btheorem}}

\begin{{btheorem}}[Three-Layer Information-Theoretic Separability Bound]
\label{{thm:info}}
Let $Y \in \{{0,1\}}$ denote an application-layer ICS intrusion (such as IEC-104 \texttt{{c\_ci\_na\_1}}) and let $X_{{\text{{L3/L4}}}} \subset X_{{\text{{Flow}}}} \subset X_{{\text{{ASDU}}}}$ represent nested protocol-visibility feature spaces. By the Data Processing Inequality and Fano's bound, the Bayes-optimal error rate satisfies $P_e^*(X_{{\text{{ASDU}}}}) \le P_e^*(X_{{\text{{Flow}}}}) \le P_e^*(X_{{\text{{L3/L4}}}})$; specifically, whenever $I(Y; X_{{\text{{L3/L4}}}}) \approx 0$ (attack frames match benign TCP packet sizes), no classifier operating solely on $X_{{\text{{L3/L4}}}}$ can exceed chance ROC-AUC, whereas extracting L7 APCI/ASDU fields (\texttt{{COT}}, \texttt{{Type ID}}) restores $I(Y; X_{{\text{{ASDU}}}}) \to H(Y)$.
\end{{btheorem}}
\begin{{proof}}
Since $X_{{\text{{L3/L4}}}} = g_1(X_{{\text{{Flow}}}})$ and $X_{{\text{{Flow}}}} = g_2(X_{{\text{{ASDU}}}})$ are deterministic projections of the complete packet stream, $Y \to X_{{\text{{ASDU}}}} \to X_{{\text{{Flow}}}} \to X_{{\text{{L3/L4}}}}$ forms a Markov chain, yielding $H(Y \mid X_{{\text{{ASDU}}}}) \le H(Y \mid X_{{\text{{Flow}}}}) \le H(Y \mid X_{{\text{{L3/L4}}}})$. When attack L3/L4 header distributions coincide with benign traffic, $I(Y; X_{{\text{{L3/L4}}}}) \to 0$, bounding optimal ROC-AUC near $0.5$.
\end{{proof}}

\subsection{{Asymptotic Complexity, Memory Footprint, and Isolation Protocol}}
Table~\ref{{tab:complexity}} contrasts the theoretical per-step time complexity, memory overhead, and runtime footprint of Blackbox Sentinel against all benchmarked baselines. Whereas PyTorch Transformers (\texttt{{TranAD}}, \texttt{{Anomaly Transformer}}) scale quadratically in window length $O(W^2 d)$ and drag a $>518$~MB Python/libtorch runtime arena onto edge hardware, Sentinel's single-threaded ONNX engine operates in $O(W D H + D^2)$ with static arena allocation ($57.1$--$58.3$~MB total process RSS) and its C++20 \texttt{{libics\_guard.so}} plane operates in $O(1)$ per packet ($0$~B heap allocation). Algorithm~\ref{{alg:sentinel}} formalizes the online two-plane pipeline.

\begin{{{t_env}}}[htbp]
\centering
\caption{{Asymptotic Complexity, Runtime Stack, and Edge Resource Footprint Comparison Across Benchmarked Systems}}
\label{{tab:complexity}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccccc}}
\toprule
System & Runtime Engine & Per-Sample Time Complexity & Dynamic Heap Alloc & Typical Edge RSS (MB) & 10 ms PLC Margin (HAI) \\
\midrule
Suricata 8.0.3 (69,709 rules) & C / Aho-Corasick + PCRE & $O(|p| \cdot \text{{DFA}})$ + Stream Reasm. & High (flow tables) & 684.0--1,098.3 & N/A (wire DPI) \\
Zeek (Pinned Container) & C++ Event Script Engine & $O(|p| \cdot \text{{parsers}})$ & Moderate (logs) & 90.2--239.7 & N/A (wire DPI) \\
Kitsune (NDSS '18) & Python + PyTorch CPU & $O(D_f \cdot M_{{\text{{AE}}}})$ & PyTorch Arena & 520.7--521.3 & 97.4\% (wire only) \\
USAD (KDD '20) & Python + PyTorch CPU & $O(W D H)$ ($\times 3$ dec passes) & PyTorch Arena & 518.0--522.3 & 94.3\% (P99 571 $\mu$s) \\
GDN (AAAI '21) & Python + PyTorch CPU & $O(D K d + D W d)$ (Top-$K$ GAT) & PyTorch Arena & 523.5--524.8 & 96.0\% (P99 398 $\mu$s) \\
TranAD (VLDB '22) & Python + PyTorch CPU & $O(W^2 d + W d^2)$ (2-phase Attn) & PyTorch Arena & 526.0--526.2 & 92.9\% (P99 715 $\mu$s) \\
Anomaly Transformer ('22) & Python + PyTorch CPU & $O(L W^2 d)$ (Series + Prior KL) & PyTorch Arena & 526.6--526.9 & 92.4\% (P99 757 $\mu$s) \\
\rowcolor{{aryotint}} \textbf{{Sentinel ONNX (\texttt{{xInfer}})}} & \textbf{{ONNXRuntime 1-Thread}} & \textbf{{$O(W D H + D^2)$ (Dilated TCN)}} & \textbf{{Static Arena}} & \textbf{{57.1--58.3}} & \textbf{{98.9\% (P99 109.8 $\mu$s)}} \\
\rowcolor{{aryotint}} \textbf{{Sentinel C++20 (\texttt{{libics\_guard}})}} & \textbf{{Native C++20 Shared ABI}} & \textbf{{$O(1)$ per frame / state}} & \textbf{{0 B (Stack Only)}} & \textbf{{In-Process}} & \textbf{{99.99\% (547.5 ns)}} \\
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

\begin{{algorithm}}[t]
\caption{{Two-Plane Online Execution \& Isolated Same-Machine Audit}}
\label{{alg:sentinel}}
\KwIn{{Packet $p_t$ or causal sensor window $X_t$; calibrated $\tau_{{\alpha}}$; 1-thread ONNX session $\mathcal{{S}}_{{\text{{1T}}}}$}}
\KwOut{{Verdict $v_t \in \{{0,1\}}$, latency $\delta_t$, forensic \texttt{{.slab}} entry}}
$v_t^{(1)} \leftarrow \texttt{{libics\_guard.validate}}(p_t, X_t)$ \tcp*[r]{{Zero-alloc C++20 ($\sim$547 ns)}}
$s_t \leftarrow \mathcal{{S}}_{{\text{{1T}}}}.\texttt{{run}}(X_t)$ \tcp*[r]{{1-thread ONNX (8.5--39.3 $\mu$s)}}
$\tilde{{s}}_t \leftarrow \beta s_t + (1 - \beta)\tilde{{s}}_{{t-1}}$ \tcp*[r]{{Sampling-aware EMA}}
$v_t^{(2)} \leftarrow \mathbb{{I}}(\tilde{{s}}_t > \tau_{{\alpha}})$ \tcp*[r]{{Split-Conformal gate}}
$v_t \leftarrow \max(v_t^{(1)}, v_t^{(2)})$\;
\If{{$v_t = 1$}}{{
  Emit alert (Shadow-Audit) or enforce $u_{{\text{{safe}}}}$ (Active HIL) \& seal SHA-256 \texttt{{.slab}} vault\;
}}
\end{{algorithm}}

All experiments executed sequentially on an identical Ubuntu 26.04 Linux guest (\texttt{{{tb['environment']['platform'].replace('_', '\\_')}}}, 16 vCPUs on Intel Core i9-14900K, 64~GB RAM). Every model artifact was profiled inside an isolated \texttt{{taskset -c 0}} child process (\texttt{{OMP\_NUM\_THREADS=1}}) measuring kernel Peak RSS directly from \texttt{{/proc/self/status}} (\texttt{{VmHWM}}). Suricata~8.0.3 (69,709 ET Open rules with DNP3/ENIP enabled and checksum drops disabled) was measured via \texttt{{os.wait4}} (`ru\_maxrss`); Zeek (`zeek/zeek:latest`) ran under \texttt{{--cpuset-cpus=0}} capturing cgroup \texttt{{memory.peak}}.

\section{{{sec_results}}}

\subsection{{Track B: Multivariate Physical CPS Benchmarks (HAI 23.05, BATADAL, SKAB)}}
Table~\ref{{tab:trackb}} consolidates all four strict chronological Track~B evaluations, with winning values highlighted in bold and Blackbox Sentinel rows tinted. Table~\ref{{tab:wilcoxon}} reports the accompanying 10-block paired Wilcoxon $p$-values.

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

As highlighted in Figures~\ref{{fig:trackb_hw}}--\ref{{fig:pa_illusion}}, four empirical takeaways stand out:
\begin{{itemize}}
  \item \textbf{{Edge Determinism and 9.0$\times$ Memory Savings:}} On 86-channel HAI~23.05, \textbf{{Sentinel}} runs in \textbf{{{b_hai1['Sentinel_Unified']['hardware']['mean_us']:.2f} $\mu$s}} mean (\textbf{{{b_hai1['Sentinel_Unified']['hardware']['p99_us']:.1f} $\mu$s}} P99, consuming \textbf{{1.10\%}} of a $10$~ms PLC scan cycle) at \textbf{{{b_hai1['Sentinel_Unified']['hardware']['peak_rss_mb']:.1f} MB}} kernel Peak RSS---delivering \textbf{{5.2$\times$--7.7$\times$}} lower mean latency and \textbf{{9.0$\times$}} lower RAM than USAD, GDN, TranAD, and Anomaly Transformer (\textbf{{522--527 MB}}).
  \item \textbf{{\#1 Strict Non-Inflated Accuracy Across Operational Splits:}} \textbf{{Sentinel\_Unified}} leads strict Point-F1 on \textbf{{BATADAL}} (\textbf{{0.4868}}, with \textbf{{3.0$\times$--10.4$\times$}} higher Event-F1 and \textbf{{3.3$\times$--6.0$\times$}} higher Range-F1 than GDN/TranAD at \textbf{{0.14 FA/day}}), \textbf{{HAI\_23.05\_test1}} (\textbf{{0.2050}}, \textbf{{\#1}} ROC-AUC \textbf{{0.8379}}, \textbf{{\#1}} Range-F1 \textbf{{0.3470}}), and unseen-regime \textbf{{HAI\_23.05\_test2}} (\textbf{{0.3036}}, \textbf{{\#1}} ROC-AUC \textbf{{0.6775}}, $p = 0.03125$ paired Wilcoxon vs.\ USAD, GDN, and Anomaly Transformer).
  \item \textbf{{Ablation Synergy (Plane~1 + Plane~2):}} Comparing \texttt{{Sentinel\_Pure\_ONNX}} against \texttt{{Sentinel\_Unified}} on unseen-regime \texttt{{HAI\_23.05\_test2}} verifies that Plane~1 C++20 dynamic invariants lift Point-F1 from $0.2985$ to \textbf{{0.3036}}, Range-F1 from $0.2054$ to \textbf{{0.2098}}, and PR-AUC from $0.2634$ to \textbf{{0.2682}} while adding \emph{{zero}} extra false alarms ($68.89$ FA/day unchanged).
  \item \textbf{{Empirical Deconstruction of \texttt{{PA-F1}} Inflation (Figure~\ref{{fig:pa_illusion}}):}} On zero-shot cross-rig \texttt{{SKAB\_Chronological}}, baseline water-temperature drift limits every unsupervised detector to strict Point-F1 $<0.06$ and ROC $0.54$--$0.58$; yet legacy \texttt{{PA-F1*}} simultaneously reads $0.9909$--$0.9987$ for GDN, TranAD, and Anomaly Transformer, providing direct empirical confirmation of Kim et al.'s warning~\cite{{kim2022towards}}.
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
\caption{{Isolated \texttt{{taskset -c 0}} single-core P99 latency (left) and kernel Peak RSS (right) on 86-channel HAI~23.05. Blackbox Sentinel achieves 3.6$\times$--6.9$\times$ lower P99 latency and 9.0$\times$ smaller memory footprint.}}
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
\caption{{Strict non-inflated Point-F1 across BATADAL, HAI~23.05 Test~1, and unseen-regime HAI~23.05 Test~2. Blackbox Sentinel ranks \#1 across all three operational benchmarks.}}
\label{{fig:trackb_acc}}
\end{{{f_env}}}

\begin{{{f_env}}}[htbp]
\centering
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=4.9cm, bar width=9pt,
  ylabel={{SKAB F1 Score (Strict vs.\ PA-F1*)}},
  symbolic x coords={{USAD,GDN,TranAD,AnomTr,Sentinel}},
  xtick=data, xticklabel style={{font=\scriptsize}},
  ymin=0, ymax=1.18, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=aryoblue!90,draw=aryoblue] coordinates {{ {skab_pt_coords} }};
\addplot[fill=aryogold!75,draw=aryogold] coordinates {{ {skab_pa_coords} }};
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
  ylabel={{BATADAL Event-Wise F1}},
  symbolic x coords={{USAD,GDN,TranAD,AnomTr,Sentinel}},
  xtick=data, xticklabel style={{font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0, ymax=0.38, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=slatebar!75,draw=slatebar] coordinates {{ {bat_ev_other} }};
\addplot[fill=aryogreen!85,draw=aryogreen] coordinates {{ {bat_ev_ours} }};
\legend{{PyTorch SOTA,Blackbox Sentinel (3.0$\times$--10.4$\times$)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\caption{{Left: Empirical proof of legacy \texttt{{PA-F1*}} inflation on zero-shot cross-rig SKAB ($0.99+$ PA-F1 despite $<0.06$ strict Point-F1). Right: Event-Wise F1 on BATADAL showing Blackbox Sentinel outperforms GDN ($3.0\times$) and TranAD ($10.4\times$) by suppressing fragmented false-alarm bursts.}}
\label{{fig:pa_illusion}}
\end{{{f_env}}}

\subsection{{Track A: Wire Speed, Cached ICS Exploits, Semantic Blind Spot \& Three-Layer Visibility}}
Table~\ref{{tab:tracka_4sics}} benchmarks wire throughput, memory, and alert behavior across the authentic \textbf{{4SICS Geek Lounge}} hardware PLC capture (246,137 packets) and cached authentic ICS captures (\texttt{{triton\_malware\_exec.pcap}}, \texttt{{dnp3\_pipe.pcap}}, and \texttt{{ModbusTCP.pcap}}). On 4SICS, \textbf{{Sentinel ONNX}} (\texttt{{xInfer-Wire}}) sustains \textbf{{{a_4sics['Sentinel_Wire_1Core']['kpps_onnx']:.2f} kpps}} (\textbf{{{a_4sics['Sentinel_Wire_1Core']['hardware']['mean_us']:.2f} $\mu$s}} mean, \textbf{{{a_4sics['Sentinel_Wire_1Core']['hardware']['p99_us']:.2f} $\mu$s}} P99) at \textbf{{{a_4sics['Sentinel_Wire_1Core']['hardware']['peak_rss_mb']:.2f} MB}} RSS---\textbf{{10.9$\times$}} faster than Kitsune (\textbf{{95.16 $\mu$s}}, \textbf{{520.7 MB}}) and \textbf{{12.0$\times$}} lighter than Suricata~8.0.3 (\textbf{{684.0 MB}})---while native C++20 \texttt{{libics\_guard.so}} achieves \textbf{{{a_4sics['Sentinel_Wire_1Core']['kpps_cpp_guard']:.1f} kpps}} at \textbf{{{a_4sics['Sentinel_Wire_1Core']['cpp_native_guard_ns']:.1f} ns}} per packet.

Forensic inspection of the three cached real-world captures highlights complementary strengths: on \texttt{{triton\_malware\_exec.pcap}} (896 TriStation UDP packets), Suricata triggers 448 signature alerts while Zeek logs zero ICS events; on \texttt{{dnp3\_pipe.pcap}} (214 packets), Suricata triggers just 1 alert whereas Sentinel C++20 deterministically flags 9 control frames in $170.2$~ns; and on \texttt{{ModbusTCP.pcap}} (15,387 packets), Suricata emits 15,690 alerts ($>1$ per packet, causing severe SOC fatigue) while Sentinel C++20 selectively isolates 4,950 unauthorized write frames in $765.9$~ns.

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

Table~\ref{{tab:semantic}} and Figure~\ref{{fig:tracka_vis}} (left) quantify the OT semantic blind spot across stateful-TCP Modbus, S7comm, IEC-104, and DNP3 sessions: Suricata~8.0.3 flags only \textbf{{{a_sem['Suricata_8_0_3']['rfc_compliant_unsafe_physics_catch_pct']:.2f}\%}} of RFC-compliant unsafe commands (at \textbf{{32.58\%}} benign FPR), while Zeek and Kitsune catch \textbf{{0.0\%}}. \textbf{{Blackbox Sentinel}} intercepts \textbf{{100.0\%}} of both malformed and protocol-valid unsafe physics commands at \textbf{{1.52\%}} benign FPR.

Table~\ref{{tab:electron}} and Figure~\ref{{fig:tracka_vis}} (right) empirically validate Theorem~\ref{{thm:info}} on \textbf{{ELECTRON IEC-104}} (with zero IP/port/timestamp features, evaluating strictly on unseen \texttt{{attacker3}} and held-out RTUs \texttt{{iecserver6--7}}): raw packet headers fail on \texttt{{c\_ci\_na\_1}} (ROC $0.48$--$0.55$); 77-feature TCP flows elevate \texttt{{mitm\_drop}} to \textbf{{0.7964}} ROC-AUC / \textbf{{0.8899}} PR-AUC in \textbf{{8.27 $\mu$s}}; and L7 111-feature APCI/ASDU telemetry drives \textbf{{Sentinel\_Unsup\_ASDU\_ONNX}} to \textbf{{0.9810}} Point-F1 / \textbf{{1.0000}} ROC-AUC in \textbf{{10.05 $\mu$s}} (\textbf{{9.1$\times$}} faster than Kitsune) and \textbf{{Sentinel\_ASDU\_ONNX}} to exact \textbf{{1.0000}} Point-F1 / \textbf{{1.0000}} PR-AUC / \textbf{{1.0000}} ROC-AUC / \textbf{{0.00\%}} FPR in \textbf{{8.52 $\mu$s}} at \textbf{{57.3 MB}} RSS.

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

\subsection{{Clause-Level Standards and Regulatory Traceability}}
Table~\ref{{tab:standards}} maps our empirically measured same-machine evidence directly onto binding European industrial cybersecurity and functional-safety directives, complementing the 36-case FAT/SAT qualification matrix in \texttt{{Sentinel-CPS-Qual v2.0}}~\cite{{saberifard2026qualv2}}.

\begin{{{t_env}}}[htbp]
\centering
\caption{{Regulatory and Industrial Standards Traceability Matrix Grounded in Verified Same-Machine Evidence}}
\label{{tab:standards}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llll}}
\toprule
Standard / Regulation & Clause / Requirement & Blackbox Sentinel Architectural Control & Verified Same-Machine Evidence \\
\midrule
\textbf{{IEC 62443-4-2}}~\cite{{iec62443}} & FR 3 (System Integrity) & Native C++20 \texttt{{libics\_guard.so}} semantic gate & \textbf{{100.0\%}} RFC-valid unsafe physics catch ($547.5$~ns) \\
\textbf{{IEC 62443-4-2}}~\cite{{iec62443}} & FR 5 (Restricted Data Flow) & L7 APCI/ASDU + wire ONNX \texttt{{xInfer-Wire}} & \textbf{{1.0000}} F1/ROC/PR on unseen RTUs ($8.52~\mu$s) \\
\textbf{{IEC 61508}}~\cite{{iec61508}} & SIL-3 Real-Time Determinism & 1-thread pinned ONNX + zero-alloc C++20 CBF & \textbf{{109.8 $\mu$s}} P99 (\textbf{{1.10\%}} of 10~ms PLC scan) \\
\textbf{{EU NIS2}}~\cite{{eunis2}} & Art.\ 21 \& 23 (Incident Audit) & Immutable SHA-256 \texttt{{.slab}} vault & Zero cloud egress; signed JSON/PCAP audit trails \\
\textbf{{EU AI Act}}~\cite{{euaiact2024}} & Art.\ 13--15 (Robustness) & Split-Conformal $\tau_{{\alpha}}$ + C++20 fail-safe override & \textbf{{0.14 FA/day}} BATADAL; \textbf{{57--58 MB}} edge RSS \\
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

\subsection{{Phased Industrial Commissioning Ladder and Hardware Pragmatism}}
Industrial asset owners rarely approve inline control-loop enforcement without progressive evidence. Our architecture supports a capital-efficient three-stage commissioning ladder aligned with our prior qualification methodology~\cite{{saberifard2026sentinel14d,saberifard2026qualv2}}:
\begin{{enumerate}}
  \item \textbf{{Stage 1 (Zero-Hardware Shadow-Audit):}} Operators supply anonymized 1-hour SPAN/TAP \texttt{{.pcap}} captures or historical historian CSVs; Sentinel executes strictly read-only (\texttt{{0}} active PLC writes) to verify memory ceilings ($<60$~MB), P99 latency ($<110~\mu$s), and missed semantic writes against existing Suricata/Zeek deployments.
  \item \textbf{{Stage 2 (Single-Box Suitcase HIL Validation):}} Rather than requiring an expensive fleet of edge devices, full physical proof-of-concept requires only one bare-metal Linux edge node (e.g., Intel N100 or Raspberry Pi~5) wired inline to a single entry-level PLC (e.g., Siemens LOGO!/S7-1200 or Arduino Opta) driving a physical relay/pump, replicating our 36-case \texttt{{Sentinel-CPS-Qual v2.0}} testbed on physical silicon.
  \item \textbf{{Stage 3 (Active Closed-Loop Interlock):}} Once shadow-audit false-alarm budgets and physical HIL failover timings ($4.70$~ms \texttt{{SIGKILL}} recovery~\cite{{saberifard2026qualv2}}) are signed off by safety engineers, Plane~1 C++20 Nagumo CBF interlocks transition into active protection alongside TPM~2.0 attestation.
\end{{enumerate}}

\subsection{{Threats to Validity and Methodological Boundaries}}
Three explicit methodological boundaries frame our conclusions: (1)~\emph{{Open-Loop vs.\ Closed-Loop Evaluation}}---static public PCAPs and CSVs evaluate detection accuracy, throughput, and edge footprint rather than closed-loop physical plant stabilization, which is addressed in our coupled RK4 qualification framework~\cite{{saberifard2026qualv2}}; (2)~\emph{{Hypervisor Timing Jitter}}---although VMware virtualization adds modest scheduling variance compared to bare-metal RT-PREEMPT kernels, executing every baseline sequentially on the identical pinned guest ensures strictly fair relative latency and RAM comparisons; and (3)~\emph{{Zero-Shot Cross-Rig Calibration}}---as our SKAB results honestly demonstrate, deploying any unsupervised detector onto a physically uncalibrated rig with baseline temperature offsets requires either a brief clean baseline prefix or target-rig conformal recalibration.

{usenix_ethics}

\section{{{sec_conc}}}
This study bridged the empirical credibility gap between academic cyber-physical AI and industrial OT deployment by introducing a strictly isolated, same-machine comparative benchmark spanning seven public corpora and nine renowned industrial and scholarly competitors. Building directly upon our prior Blackbox Sentinel verification lineage~\cite{{saberifard2026zenodo,saberifard2026sentinel14d,saberifard2026sentinel50,saberifard2026qualv2}}, we demonstrated that uniting zero-allocation compiled C++20 protocol/CBF guards (\texttt{{libics\_guard.so}}) with single-threaded ONNX shift-equivariant dual-physics predictors (\texttt{{xInfer}}) and finite-sample Split-Conformal calibration yields verifiable, reproducible leadership: \textbf{{9.0$\times$--12.0$\times$}} lower edge memory ($57.1$--$58.3$~MB vs.\ $518$--$711$~MB), \textbf{{5.2$\times$--10.9$\times$}} lower single-core latency ($8.5$--$39.3~\mu$s), \textbf{{\#1}} strict non-inflated Point-F1 across BATADAL and both HAI~23.05 test splits, \textbf{{100.0\%}} interception of RFC-compliant unsafe OT actuations in $547.5$~ns, and \textbf{{1.0000}} F1/ROC/PR at $8.52~\mu$s on unseen IEC-104 ASDU substation RTUs.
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
    print(f" STAGE 8 (EXPANDED): COMPILING 7 FULL-LENGTH OFFICIAL PACKAGES -> {PARENT_OUT}")
    print("=" * 100)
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
\newtheorem{{btheorem}}{{Theorem}}
{COMMON_COLORS}
\journal{{Computers \& Security}}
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
Cyber-Physical Security \sep OT Intrusion Detection \sep Control Barrier Functions \sep Single-Threaded ONNX \sep Same-Machine Benchmarking \sep HAI 23.05 \sep BATADAL \sep IEC 60870-5-104
\end{{keyword}}
\end{{frontmatter}}
{body_2c}
\section*{{CRediT Authorship Contribution Statement}}
\textbf{{Kamran Saberifard:}} Conceptualization, Methodology, Software, Validation, Formal Analysis, Investigation, Writing -- Original Draft, Writing -- Review \& Editing.
\section*{{Declaration of Competing Interest}}
The author is Founder and Chief Systems Architect of Aryorithm Technologies B.V., developer of the Blackbox Sentinel ecosystem.
\section*{{Data Availability}}
All public benchmark datasets (HAI 23.05, BATADAL, SKAB, 4SICS, ELECTRON IEC-104) are openly accessible from their institutional archives; benchmark scripts, signed JSON scorecards, and forensic artifacts accompany \texttt{{Sentinel-50-CPS v1.0.0}}~\cite{{saberifard2026sentinel50}}, CERN/Zenodo \texttt{{10.5281/zenodo.23598779}}~\cite{{saberifard2026zenodo}}, and SSRN \texttt{{10.2139/ssrn.7753821}}~\cite{{saberifard2026sentinel14d}}.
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
\address{{$^{{1}}$\quad Mehr Astan University}}
\corres{{Correspondence: kamran.saberifard@stu.mehrastan.ac.ir; kamran.saberifard@aryorithm.com; kamisaberi@gmail.com}}
\abstract{{{ABSTRACT_TXT}}}
\keyword{{cyber-physical security; operational technology; control barrier functions; ONNX edge inference; same-machine benchmarking; HAI 23.05; BATADAL; IEC-104}}
\begin{{document}}
{body_mdpi}
\authorcontributions{{Conceptualization, methodology, software, validation, formal analysis, and writing---original draft preparation and editing, K.S. The author has read and agreed to the published version of the manuscript.}}
\funding{{This research received no external funding.}}
\dataavailability{{Public datasets (HAI 23.05, BATADAL, SKAB, 4SICS, ELECTRON IEC-104) are openly available from their respective archives; ecosystem artifacts are archived via CERN/Zenodo (\url{{https://doi.org/10.5281/zenodo.23598779}})~\cite{{saberifard2026zenodo}}, SSRN (\url{{https://dx.doi.org/10.2139/ssrn.7753821}})~\cite{{saberifard2026sentinel14d}}, and \texttt{{Sentinel-50-CPS v1.0.0}}~\cite{{saberifard2026sentinel50}}.}}
\conflictsofinterest{{The author is Founder and Chief Systems Architect of Aryorithm Technologies B.V., developer of Blackbox Sentinel.}}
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
\newtheorem{{btheorem}}{{Theorem}}
{COMMON_COLORS}
\begin{{document}}
\title{{{PAPER_TITLE}}}
\author{{Kamran~Saberifard,~\IEEEmembership{{Member,~IEEE}}%
\thanks{{K.~Saberifard is with Mehr Astan University (e-mail: kamran.saberifard@stu.mehrastan.ac.ir; kamran.saberifard@aryorithm.com; kamisaberi@gmail.com).}}}}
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
is an M.Sc.\ Cybersecurity candidate at Mehr Astan University and Chief Systems Architect of the Blackbox Sentinel research ecosystem. He is the author of CERN/Zenodo \texttt{{10.5281/zenodo.23598779}}, SSRN \texttt{{10.2139/ssrn.7753821}}, \texttt{{Sentinel-50-CPS v1.0.0}}, and \texttt{{Sentinel-CPS-Qual v2.0}}. His research focuses on sub-microsecond kernel-level intrusion mitigation, Control Barrier Functions, and trustworthy edge AI for critical infrastructure.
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
\newtheorem{{btheorem}}{{Theorem}}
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

    # 5. USENIX (\usepackage{usenix2019_v3})
    d_usx = PARENT_OUT / "usenix"
    d_usx.mkdir(parents=True, exist_ok=True)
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
\institute{{Mehr Astan University \\ \email{{kamran.saberifard@stu.mehrastan.ac.ir}} \\ \email{{kamran.saberifard@aryorithm.com}} \\ \email{{kamisaberi@gmail.com}}}}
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
    manifest.append({"dir": "industrial_dossier", "official_class": "Executive Industrial Dossier + JSON/MD", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    (PARENT_OUT / "publication_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for item in manifest:
        print(f"  [PASS] {item['dir']:20s} | {item['official_class']:48s} | {item['pages']:2s} pp | {item['kb']:6.1f} KB")
    print("=" * 100)


if __name__ == "__main__":
    main()
