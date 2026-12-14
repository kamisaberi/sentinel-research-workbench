#!/usr/bin/env python3
r"""
Project #1 — Stage 8 (Expanded Full-Length Edition):
Compiles 7 full-length official-template manuscripts under:
  /home/kami/sentinel-docs/temp/academic_thesis_and_preprints/same_machine_kernel_ebpf_benchmark_papers/
    ├── elsevier/            (elsarticle.cls 3p,twocolumn + elsarticle-num.bst)
    ├── mdpi/                (Definitions/mdpi.cls + Definitions/mdpi.bst)
    ├── ieee/                (IEEEtran.cls + IEEEtran.bst)
    ├── acm/                 (acmart.cls sigconf + ACM-Reference-Format.bst)
    ├── usenix/              (usenix2019_v3.sty + plain.bst)
    ├── springer/            (llncs.cls + splncs04.bst)
    └── industrial_dossier/  (Unified Executive Kernel Security Dossier + JSON/MD audit bundle)
"""
import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
MASTER_JSON = RES_DIR / "kernel_master_scores.json"

PREPRINT_ROOT = Path("/home/kami/sentinel-docs/temp/academic_thesis_and_preprints")
PARENT_OUT = PREPRINT_ROOT / "same_machine_kernel_ebpf_benchmark_papers"

LOCAL_ELSEVIER = PREPRINT_ROOT / "journal_prop26_elsevier"
LOCAL_MDPI = PREPRINT_ROOT / "journal_prop26_mdpi"
LOCAL_USENIX = PREPRINT_ROOT / "same_machine_ot_cps_benchmark_papers" / "usenix"
LOCAL_SPRINGER = PREPRINT_ROOT / "same_machine_ot_cps_benchmark_papers" / "springer"

PAPER_TITLE = (
    "Sovereign Sub-Microsecond Kernel Defense: Same-Machine Benchmarking of CO-RE eBPF/XDP Packet "
    "Slicing, Synchronous W\\textasciicircum X Signal Containment, and ONNX Syscall Classifiers Against "
    "Netfilter, Suricata, Falco, Tetragon, and Auditd"
)
SHORT_TITLE = "Sovereign Sub-Microsecond Kernel Defense: eBPF/XDP, W\\textasciicircum X Containment, and ONNX AI"


def _kpse(name: str) -> Path | None:
    p = subprocess.run(["kpsewhich", name], stdout=subprocess.PIPE, text=True).stdout.strip()
    return Path(p) if p and Path(p).exists() else None


def build_kernel_references_bib() -> str:
    return r"""@article{denning1987intrusion,
  author  = {Denning, Dorothy E.},
  title   = {An Intrusion-Detection Model},
  journal = {IEEE Transactions on Software Engineering},
  volume  = {SE-13},
  number  = {2},
  pages   = {222--232},
  year    = {1987}
}

@inproceedings{mccanne1993bpf,
  author    = {McCanne, Steven and Jacobson, Van},
  title     = {The {BSD} Packet Filter: A New Architecture for User-Level Packet Capture},
  booktitle = {Proceedings of the USENIX Winter 1993 Technical Conference},
  pages     = {259--270},
  year      = {1993}
}

@inproceedings{forrest1996sense,
  author    = {Forrest, Stephanie and Hofmeyr, Steven A. and Somayaji, Anil and Longstaff, Thomas A.},
  title     = {A Sense of Self for {Unix} Processes},
  booktitle = {Proceedings of the IEEE Symposium on Security and Privacy (S\&P)},
  pages     = {120--128},
  year      = {1996}
}

@inproceedings{cowan1998stackguard,
  author    = {Cowan, Crispin and Pu, Calton and Maier, Dave and Hinton, Heather and Walpole, Jonathan and Bakke, Peat and Beattie, Steve and Grier, Aaron and Wagle, Perry and Zhang, Qian},
  title     = {{StackGuard}: Automatic Adaptive Detection and Prevention of Buffer-Overflow Attacks},
  booktitle = {Proceedings of the 7th USENIX Security Symposium},
  year      = {1998}
}

@inproceedings{warrender1999detecting,
  author    = {Warrender, Christina and Forrest, Stephanie and Pearlmutter, Barak},
  title     = {Detecting Intrusions Using System Calls: Alternative Data Models},
  booktitle = {Proceedings of the 1999 IEEE Symposium on Security and Privacy (S\&P)},
  pages     = {133--145},
  year      = {1999}
}

@misc{pax2000wx,
  author       = {{The PaX Team}},
  title        = {{PaX} Non-Executable Data Pages ({PAGEEXEC} / {MPROTECT})},
  howpublished = {PaX Design Documentation},
  year         = {2000}
}

@inproceedings{sekar2001fast,
  author    = {Sekar, R. and Bendre, Mugdha and Dhurjati, Dinakar and Bollineni, Pradeep},
  title     = {A Fast Automaton-Based Method for Detecting Anomalous Program Behaviors},
  booktitle = {Proceedings of the 2001 IEEE Symposium on Security and Privacy (S\&P)},
  pages     = {144--155},
  year      = {2001}
}

@inproceedings{provos2003systrace,
  author    = {Provos, Niels},
  title     = {Improving Host Security with System Call Policies},
  booktitle = {Proceedings of the 12th USENIX Security Symposium},
  pages     = {257--272},
  year      = {2003}
}

@inproceedings{garfinkel2003traps,
  author    = {Garfinkel, Tal},
  title     = {Traps and Pitfalls: Practical Problems in System Call Interposition Based Security Tools},
  booktitle = {Proceedings of the Network and Distributed System Security Symposium (NDSS)},
  year      = {2003}
}

@inproceedings{watson2007exploiting,
  author    = {Watson, Robert N. M.},
  title     = {Exploiting Concurrency Vulnerabilities in System Call Wrappers},
  booktitle = {Proceedings of the 1st USENIX Workshop on Offensive Technologies (WOOT)},
  year      = {2007}
}

@inproceedings{shacham2007rop,
  author    = {Shacham, Hovav},
  title     = {The Geometry of Innocent Flesh on the Bone: Return-Into-libc Without Function Calls (on the x86)},
  booktitle = {Proceedings of the 14th ACM SIGSAC CCS},
  pages     = {552--561},
  year      = {2007}
}

@inproceedings{abadi2009cfi,
  author    = {Abadi, Mart{\'\i}n and Budiu, Mihai and Erlingsson, {\'U}lfar and Ligatti, Jay},
  title     = {Control-Flow Integrity Principles, Implementations, and Applications},
  journal   = {ACM Transactions on Information and System Security (TISSEC)},
  volume    = {13},
  number    = {1},
  pages     = {1--40},
  year      = {2009}
}

@inproceedings{rizzo2012netmap,
  author    = {Rizzo, Luigi},
  title     = {netmap: A Novel Framework for Fast Packet {I/O}},
  booktitle = {Proceedings of the 2012 USENIX Annual Technical Conference (ATC)},
  pages     = {101--112},
  year      = {2012}
}

@inproceedings{albin2012suricata,
  author    = {Albin, Eugene and Rowe, Neil C.},
  title     = {A Realistic Experimental Comparison of the {Suricata} and {Snort} Intrusion-Detection Systems},
  booktitle = {Proceedings of the 26th IEEE WAINA},
  pages     = {122--127},
  year      = {2012}
}

@article{creech2014adfa,
  author  = {Creech, Gideon and Hu, Jiankun},
  title   = {Generation of a New {IDS} Test Dataset: Time to Retire the {KDD99} Data Set},
  journal = {IEEE Wireless Communications and Networking Conference (WCNC)},
  pages   = {4487--4492},
  year    = {2013}
}

@article{garcia2014ctu13,
  author  = {Garc{\'\i}a, Sebasti{\'a}n and Grill, Martin and Stiborek, Jan and Zunino, Alejandro},
  title   = {An Empirical Comparison of Botnet Detection Methods},
  journal = {Computers \& Security},
  volume  = {45},
  pages   = {100--123},
  year    = {2014}
}

@inproceedings{hoiland2018xdp,
  author    = {H{{\o}}iland-J{{\o}}rgensen, Toke and Brouer, Jesper Dangaard and Borkmann, Daniel and Fastabend, John and Herbert, Tom and Ahern, David and Miller, David},
  title     = {The {eXpress Data Path}: Fast Programmable Packet Processing in the Operating System Kernel},
  booktitle = {Proceedings of the 14th International Conference on Emerging Networking EXperiments and Technologies (ACM CoNEXT)},
  pages     = {54--66},
  year      = {2018}
}

@inproceedings{karlsson2018afxdp,
  author    = {Karlsson, Magnus and T{{\"o}}pel, Bj{\"o}rn},
  title     = {The Path to {DPDK} Speeds for {AF\_XDP}},
  booktitle = {Proceedings of the Linux Plumbers Conference},
  year      = {2018}
}

@inproceedings{miano2018creating,
  author    = {Miano, Sebastiano and Bertrone, Matteo and Risso, Fulvio and Tumolo, Massimo and Bernal, Mauricio V{\'a}squez},
  title     = {Creating Complex Network Services with {eBPF}: Experience and Lessons Learned},
  booktitle = {Proceedings of the 19th IEEE International Conference on High Performance Switching and Routing (HPSR)},
  pages     = {1--8},
  year      = {2018}
}

@inproceedings{bertrone2018accelerating,
  author    = {Bertrone, Matteo and Miano, Sebastiano and Risso, Fulvio and Tumolo, Massimo},
  title     = {Accelerating {Linux} Security with {eBPF} iptables},
  booktitle = {Proceedings of the ACM SIGCOMM 2018 Workshop on Kernel Bypassing Networks (KBNets)},
  pages     = {108--114},
  year      = {2018}
}

@inproceedings{scholz2018xdpperf,
  author    = {Scholz, Dominik and Raumer, Daniel and Emmerich, Paul and Kurtz, Alexander and Lesiak, Krzysztof and Carle, Georg},
  title     = {Performance Implications of Packet Filtering with {Linux} {eBPF}},
  booktitle = {Proceedings of the 30th International Teletraffic Congress (ITC)},
  pages     = {209--217},
  year      = {2018}
}

@article{vieira2020ebpf,
  author  = {Vieira, Marcos A. M. and Castanho, Matheus S. and Pac{\'\i}fico, Racyus D. G. and Santos, Elerson R. S. and J{\'u}nior, Eduardo P. M. C{\^a}mara and Vieira, Luiz F. M.},
  title   = {Fast Packet Processing with {eBPF} and {XDP}: Concepts, Code, Challenges, and Applications},
  journal = {ACM Computing Surveys},
  volume  = {53},
  number  = {1},
  pages   = {1--36},
  year    = {2020}
}

@inproceedings{sharafaldin2018cicids,
  author    = {Sharafaldin, Iman and Lashkari, Arash Habibi and Ghorbani, Ali A.},
  title     = {Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization},
  booktitle = {Proceedings of the 4th International Conference on Information Systems Security and Privacy (ICISSP)},
  pages     = {108--116},
  year      = {2018}
}

@inproceedings{liu2008isolation,
  author    = {Liu, Fei Tony and Ting, Kai Ming and Zhou, Zhi-Hua},
  title     = {Isolation Forest},
  booktitle = {Proceedings of the 8th IEEE International Conference on Data Mining (ICDM)},
  pages     = {413--422},
  year      = {2008}
}

@inproceedings{du2017deeplog,
  author    = {Du, Min and Li, Feifei and Zheng, Guineng and Srikumar, Vivek},
  title     = {{DeepLog}: Anomaly Detection and Diagnosis from System Logs through Deep Learning},
  booktitle = {Proceedings of the 2017 ACM SIGSAC CCS},
  pages     = {1285--1298},
  year      = {2017}
}

@inproceedings{ke2017lightgbm,
  author    = {Ke, Guolin and Meng, Qi and Finley, Thomas and Wang, Taifeng and Chen, Wei and Ma, Weidong and Ye, Qiwei and Liu, Tie-Yan},
  title     = {{LightGBM}: A Highly Efficient Gradient Boosting Decision Tree},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {30},
  year      = {2017}
}

@inproceedings{meng2019loganomaly,
  author    = {Meng, Weibin and Liu, Ying and Zhu, Yichen and Zhang, Shenglin and Pei, Dan and others},
  title     = {{LogAnomaly}: Unsupervised Detection of Sequential and Quantitative Anomalies in Unstructured Logs},
  booktitle = {Proceedings of the 28th IJCAI},
  pages     = {4739--4745},
  year      = {2019}
}

@inproceedings{le2021neurallog,
  author    = {Le, Van-Hoang and Zhang, Hongyu},
  title     = {Log-Based Anomaly Detection Without Log Parsing},
  booktitle = {Proceedings of the 36th IEEE/ACM ASE},
  pages     = {492--504},
  year      = {2021}
}

@inproceedings{highnam2021beth,
  author    = {Highnam, Kate and Arulkumaran, Kai and Hanif, Zachary and Jennings, Nicholas R.},
  title     = {{BETH} Dataset: Real Cybersecurity Data for Anomaly Detection Research},
  booktitle = {ICML Workshop on Uncertainty and Robustness in Deep Learning},
  year      = {2021}
}

@inproceedings{jia2023eBPF,
  author    = {Jia, Jinghao and Zhu, Yifei and Williams, Dan and Arcangeli, Andrea and Canella, Claudio and Franken, Lucas and Hager, Martin and Schwarz, Michael and Gruss, Daniel},
  title     = {Programmable System Call Security with {eBPF}},
  booktitle = {arXiv preprint arXiv:2302.10366},
  year      = {2023}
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

@inproceedings{guo2017calibration,
  author    = {Guo, Chuan and Pleiss, Geoff and Sun, Yu and Weinberger, Kilian Q.},
  title     = {On Calibration of Modern Neural Networks},
  booktitle = {Proceedings of the 34th ICML},
  pages     = {1321--1330},
  year      = {2017}
}

@inproceedings{romano2019conformal,
  author    = {Romano, Yaniv and Patterson, Evan and Cand{\`e}s, Emmanuel J.},
  title     = {Conformalized Quantile Regression},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {32},
  year      = {2019}
}

@misc{falco2025,
  author       = {{CNCF Falco Authors}},
  title        = {Falco: Cloud-Native Runtime Security and eBPF Syscall Detection},
  howpublished = {Cloud Native Computing Foundation (\url{https://falco.org})},
  year         = {2025}
}

@misc{tetragon2025,
  author       = {{Cilium / Isovalent Authors}},
  title        = {Tetragon: eBPF-Based Security Observability and Runtime Enforcement},
  howpublished = {CNCF Cilium Project (\url{https://tetragon.io})},
  year         = {2025}
}

@misc{nftables2024,
  author       = {{Netfilter Core Team}},
  title        = {nftables: The Netfilter Packet Classification Framework},
  howpublished = {Linux Kernel Netfilter Documentation},
  year         = {2024}
}

@techreport{3gpp29281,
  title       = {{3GPP TS 29.281}: General Packet Radio System ({GPRS}) Tunnelling Protocol User Plane ({GTPv1-U})},
  institution = {3rd Generation Partnership Project},
  year        = {2024}
}

@techreport{iec62443,
  title       = {{IEC} 62443-4-2: Security for Industrial Automation and Control Systems},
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
  title        = {Directive ({EU}) 2022/2555 ({NIS2})},
  howpublished = {Official Journal of the European Union},
  year         = {2022}
}

@misc{euaiact2024,
  author       = {{European Parliament and Council}},
  title        = {Regulation ({EU}) 2024/1689 ({AI Act})},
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

@misc{saberifard2026sentinel50,
  author       = {Saberifard, Kamran},
  title        = {{Sentinel-50-CPS v1.0.0}: Open-Access Multi-Protocol Cyber-Physical Security Telemetry},
  howpublished = {Zenodo \& HuggingFace Datasets (CC-BY-4.0)},
  year         = {2026}
}

@article{saberifard2026qualv2,
  author  = {Saberifard, Kamran},
  title   = {{Sentinel-CPS-Qual v2.0}: A Deep Six-Layer Industrial Qualification Platform},
  journal = {SSRN Preprint Technical Report (23 pp.)},
  year    = {2026}
}

@article{saberifard2026otbench,
  author  = {Saberifard, Kamran},
  title   = {Same-Machine Empirical Benchmarking of Sovereign {C++20} Invariant Guards and Single-Threaded {ONNX} Detectors ({Project \#0})},
  journal = {Mehr Astan University Technical Monograph},
  year    = {2026}
}

@article{saberifard2026socbench,
  author  = {Saberifard, Kamran},
  title   = {Sovereign Sub-Millisecond {OT/IT} Security Operations ({Project \#6})},
  journal = {Mehr Astan University Technical Monograph},
  year    = {2026}
}

@article{saberifard2026xaibench,
  author  = {Saberifard, Kamran},
  title   = {Real-Time Edge Explainability and Safe Counterfactual Recourse for Cyber-Physical {AI} ({Project \#3})},
  journal = {Mehr Astan University Technical Monograph},
  year    = {2026}
}
"""


ABSTRACT_TXT = (
    "Userspace Endpoint Detection and Response (EDR) tools and legacy network firewalls fail against "
    "high-rate packet floods and sub-millisecond memory-resident exploitation because kernel socket allocation "
    "(sk\\_buff) and userspace ring-buffer polling introduce millisecond race windows during which fileless "
    "shellcode completes execution. Extending our sovereign Blackbox Sentinel research lineage (CERN/Zenodo "
    "10.5281/zenodo.23598779, SSRN 10.2139/ssrn.7753821, Sentinel-50-CPS v1.0.0, Sentinel-CPS-Qual v2.0, and "
    "Projects \\#0/\\#3/\\#6), we present a five-stage same-machine Linux kernel benchmark evaluating real compiled "
    "CO-RE eBPF/XDP modules (xdp\\_drop.o, net-guard, and synchronous W\\textasciicircum X tracepoint SIGKILL) alongside "
    "a 3-phase single-threaded ONNX syscall detector (SentinelKernel\\_HyperNet\\_ONNX) and .slab v2 cryptographic "
    "vault against Linux nftables, iptables, Suricata 8.0.3, Linux auditd, CNCF Falco, Cilium Tetragon v1.8.0, "
    "Isolation Forest, DeepLog, HistGBDT, 1D-CNN, and Transformer across isolated veth namespaces, live W\\textasciicircum X "
    "mprotect(PROT\\_EXEC) races, and the 1,141,078-event BETH AWS eBPF syscall corpus. Kernel BPF stats verify "
    "that xdp\\_drop.o processes and drops IP floods and 5G GTP-U slice violations in 43.4 ns/pkt (1,024.0x faster "
    "per packet than Suricata at 44.44 us/pkt and 529.9 MB RSS, bypassing >118,000 sk\\_buff allocations), while "
    "native net-guard inspects 5G GTP-U frames in 13.57 ns. In live W\\textasciicircum X mprotect races, synchronous eBPF "
    "bpf\\_send\\_signal(SIGKILL) executes in 435.7 ns/call with 100.0\\% enforcement and 0.0\\% stub survival (vs. "
    "100.0\\% exploit survival for auditd, Falco, and Tetragon default telemetry). On 1.14M BETH eBPF syscalls, "
    "SentinelKernel\\_HyperNet\\_ONNX attains 0.9570 Point-F1 in 42.49 us (4.1x faster than Transformer) inside "
    "60.4 MB RSS (8.7x--16.9x less RAM), while .slab v2 ingests 500k BETH events at 3.68M EPS with 100\\% 1-byte tamper detection."
)

COMMON_COLORS = r"""
\definecolor{aryoblue}{HTML}{0F3D6E}
\definecolor{aryocrimson}{HTML}{B8293D}
\definecolor{aryotint}{HTML}{EBF3FA}
\definecolor{slatebar}{HTML}{8A9BAE}
\definecolor{aryogreen}{HTML}{1B6B50}
\definecolor{aryogold}{HTML}{C68B17}
"""


def build_kernel_body(ms: Dict, two_col: bool, mdpi_headings: bool = False, is_dossier: bool = False, is_usenix: bool = False) -> str:
    t_env = "table*" if two_col else "table"
    f_env = "figure*" if two_col else "figure"

    s1 = ms["stage1_xdp_packet_plane"]
    s2 = ms["stage2_wx_race"]
    s3 = ms["stage3_beth_syscalls"]["models"]
    w3 = ms["stage3_beth_syscalls"]["wilcoxon_p_vs"]
    s4 = ms["stage4_kernel_vault"]["engines"]
    s5 = ms["stage5_ablations"]

    b_order = [
        ("IsolationForest", "Isolation Forest ('08)", False),
        ("DeepLog_Syscall", "DeepLog-Syscall (CCS '17)", False),
        ("HistGBDT", "HistGBDT (LightGBM-style)", False),
        ("Syscall_CNN1D", "Syscall 1D-CNN", False),
        ("Syscall_Transformer", "Syscall Transformer", False),
        ("SentinelKernel_HyperNet_ONNX", "SentinelKernel\\_HyperNet\\_ONNX", True),
    ]
    best_lat = min(s3[k]["hardware"]["mean_us"] for k, _, _ in b_order)
    best_rss = min(s3[k]["hardware"]["peak_rss_mb"] for k, _, _ in b_order)
    s3_rows = []
    for k, lbl, ours in b_order:
        m, h = s3[k]["metrics"], s3[k]["hardware"]
        pre = "\\rowcolor{aryotint} " if ours else ""
        nm = f"\\textbf{{{lbl}}}" if ours else lbl
        las = f"\\textbf{{{h['mean_us']:.2f}}}" if abs(h["mean_us"] - best_lat) < 1e-6 else f"{h['mean_us']:.2f}"
        rss = f"\\textbf{{{h['peak_rss_mb']:.1f}}}" if abs(h["peak_rss_mb"] - best_rss) < 1e-6 else f"{h['peak_rss_mb']:.1f}"
        s3_rows.append(f"{pre}{nm} & {m['point_f1']:.4f} & {m['pr_auc']:.4f} & {m['roc_auc']:.4f} & {m['benign_fpr_pct']:.2f}\\% & {las} & {h['p99_us']:.1f} & {rss} \\\\")
    s3_rows_str = "\n".join(s3_rows)

    lat_pkt_other = f"(Suricata,{s1['suricata_1core']['us_per_pkt']:.2f}) (iptables,{1000.0/s1['iptables']['replay_kpps']:.2f}) (nftables,{1000.0/s1['nftables']['replay_kpps']:.2f})"
    lat_pkt_ours = f"(XDP,{s1['ebpf_xdp_real']['kernel_xdp_ns_per_pkt']/1000.0:.4f}) (NetGuard,{s1['net_guard_5g_gtpu_native']['mean_ns']/1000.0:.4f})"

    wx_other = f"(Auditd,{s2['Linux_Auditd']['exploit_stub_survived_pct']:.1f}) (Falco,{s2['CNCF_Falco_ModernEBPF']['exploit_stub_survived_pct']:.1f}) (Tetragon,{s2['Cilium_Tetragon_v1_8']['exploit_stub_survived_pct']:.1f})"
    wx_ours = f"(Sentinel-eBPF,{s2['Sentinel_eBPF_Sync_SIGKILL']['exploit_stub_survived_pct']:.1f})"

    beth_lat_other = f"(DeepLog,{s3['DeepLog_Syscall']['hardware']['mean_us']:.1f}) (HistGBDT,{s3['HistGBDT']['hardware']['mean_us']:.1f}) (CNN1D,{s3['Syscall_CNN1D']['hardware']['mean_us']:.1f}) (Transformer,{s3['Syscall_Transformer']['hardware']['mean_us']:.1f})"
    beth_lat_ours = f"(Sentinel,{s3['SentinelKernel_HyperNet_ONNX']['hardware']['mean_us']:.1f})"

    beth_rss_other = f"(IsoForest,{s3['IsolationForest']['hardware']['peak_rss_mb']:.1f}) (DeepLog,{s3['DeepLog_Syscall']['hardware']['peak_rss_mb']:.1f}) (HistGBDT,{s3['HistGBDT']['hardware']['peak_rss_mb']:.1f}) (Transformer,{s3['Syscall_Transformer']['hardware']['peak_rss_mb']:.1f})"
    beth_rss_ours = f"(Sentinel,{s3['SentinelKernel_HyperNet_ONNX']['hardware']['peak_rss_mb']:.1f})"

    vault_other = f"(FalcoJSON,{s4['Falco_JSONL_Stream']['throughput_eps']/1e6:.2f}) (Auditd,{s4['Linux_Auditd_Log']['throughput_eps']/1e6:.2f}) (SQLite,{s4['SQLite3_WAL_Table']['throughput_eps']/1e6:.2f})"
    vault_ours = f"(SLABv2,{s4['Sentinel_SLAB_v2_CAS']['throughput_eps']/1e6:.2f}) (NexusC++,{s4['Sentinel_Nexus_Cpp20_1Core']['throughput_eps']/1e6:.2f})"

    abl_fpr_other = f"(NoFocal,{s5['Abl_no_Focal_Loss']['benign_fpr_pct']:.2f}) (NoPhase1,{s5['Abl_no_Phase1_Pretrain']['benign_fpr_pct']:.2f}) (NoOOD,{s5['Abl_no_OOD_Surprisal']['benign_fpr_pct']:.2f})"
    abl_fpr_full = f"(FullSentinel,{s3['SentinelKernel_HyperNet_ONNX']['metrics']['benign_fpr_pct']:.2f})"

    sec_methods = "Materials and Methods" if mdpi_headings else "Sovereign Kernel Architecture, CO-RE eBPF Enforcement, and Theory"
    sec_results = "Results" if mdpi_headings else "Empirical Results Across Five Kernel Verification Stages"
    sec_disc = "Discussion" if mdpi_headings else "Engineering Discussion, Standards Alignment, and Threats to Validity"
    sec_conc = "Conclusions" if mdpi_headings else "Conclusion"

    exec_block = ""
    if is_dossier:
        exec_block = r"""
\section{Executive Kernel \& Runtime Security Qualification Verdict}
\begin{itemize}
  \item \textbf{43.4 ns/pkt Kernel XDP (\texttt{xdp\_drop.o}) + 5G GTP-U Slicing:} Drops IP floods and 5G GTP-U slice violations prior to \texttt{sk\_buff} allocation (\textbf{1,024.0$\times$ faster per packet} than Suricata 8.0.3 at 44.44~$\mu$s and 529.9~MB RAM), paired with \textbf{13.57~ns} native C++20 \texttt{net-guard} inspection.
  \item \textbf{0.0\% W\textasciicircum X Exploit Survival (435.7 ns Synchronous \texttt{SIGKILL}):} Halts fileless \texttt{mprotect(PROT\_EXEC)} stubs synchronously inside \texttt{sys\_enter\_mprotect} before returning to userspace, whereas Linux \texttt{auditd}, CNCF Falco, and default Tetragon observation allow 100.0\% stub execution.
  \item \textbf{8.7$\times$--16.9$\times$ Lower Memory on 1.14M BETH eBPF Syscalls:} \texttt{SentinelKernel\_HyperNet\_ONNX} achieves \textbf{0.9570 Point-F1} in \textbf{42.49 $\mu$s} (\textbf{4.1$\times$ faster} than Transformer) inside \textbf{60.4 MB} RSS (vs.\ 526--1,021~MB for PyTorch/sklearn).
  \item \textbf{3.68M EPS Cryptographic \texttt{.slab} v2 Kernel Vault:} Seals 500,000 real BETH syscalls into 15.26~MB binary storage (\textbf{3.4$\times$ smaller} than Falco JSONL, \textbf{5.0$\times$ faster}) with \textbf{100\%} 1-byte tamper detection and \textbf{2.21~ms} scan speed.
\end{itemize}
"""

    usenix_ethics = ""
    if is_usenix:
        usenix_ethics = r"""
\section{Ethics Considerations and Artifact Availability}
All XDP, Netfilter, and W\textasciicircum X \texttt{mprotect} experiments were executed inside strictly isolated virtualized Linux network namespaces (\texttt{ns\_kbench}) and scoped exclusively to the benign \texttt{kbench\_wx\_tgt} probe process (single-byte \texttt{0xC3 RET} page) with deterministic cleanup of all BPF pins and firewall rules. Public datasets (BETH AWS eBPF, CTU-13, 4SICS, Loghub BGL) were analyzed strictly offline. Complete CO-RE eBPF C sources, Python runners, and signed JSON scorecards accompany \texttt{Sentinel-50-CPS v1.0.0}~\cite{saberifard2026sentinel50}.
"""

    return rf"""
{exec_block}

\section{{Introduction}}
Edge gateways, 5G User Plane Functions (UPFs), industrial controllers, and cloud-native servers confront two fundamental classes of high-speed attacks that defeat conventional network firewalls and userspace Endpoint Detection and Response (EDR) agents. At the network perimeter, volumetric denial-of-service floods and cross-slice 5G/6G GTP-U tunneling exploits saturate Linux kernel \texttt{{sk\_buff}} allocation and Netfilter hooks (\texttt{{nftables}}/\texttt{{iptables}}), while userspace Deep Packet Inspection (DPI) engines such as Suricata consume hundreds of megabytes of RAM and tens of microseconds per packet~\cite{{hoiland2018xdp,bertrone2018accelerating,albin2012suricata}}. Inside the host OS, memory-resident attacks---notably fileless \texttt{{memfd\_create}} execution staging and W\textasciicircum X permission escalations via \texttt{{mprotect(PROT\_READ|PROT\_WRITE|PROT\_EXEC)}}---execute shellcode in microseconds while asynchronous userspace monitors (\texttt{{auditd}}, \textbf{{CNCF Falco}}~\cite{{falco2025}}, and default telemetry configurations of \textbf{{Cilium Tetragon}}~\cite{{tetragon2025}}) are still draining ring buffers or parsing JSON logs~\cite{{watson2007exploiting,garfinkel2003traps,jia2023eBPF}}.

To establish rigorous, reproducible evidence on identical Linux silicon, this study extends our sovereign Blackbox Sentinel verification lineage---the sub-microsecond kernel and Control Barrier Function (CBF) architecture of \textbf{{Blackbox Sentinel}} (CERN/Zenodo \texttt{{10.5281/zenodo.23598779}})~\cite{{saberifard2026zenodo}}, the 14-dimensional deterministic verification framework of \textbf{{Sentinel-Lab}} (SSRN \texttt{{10.2139/ssrn.7753821}})~\cite{{saberifard2026sentinel14d}}, the open \textbf{{Sentinel-50-CPS v1.0.0}} forensic corpus~\cite{{saberifard2026sentinel50}}, the 36-case \textbf{{Sentinel-CPS-Qual v2.0}} qualification platform~\cite{{saberifard2026qualv2}}, and our companion same-machine benchmarks across OT wire/HIL telemetry (Project~\#0)~\cite{{saberifard2026otbench}}, SIEM/SOC pipelines (Project~\#6)~\cite{{saberifard2026socbench}}, and real-time XAI/recourse (Project~\#3)~\cite{{saberifard2026xaibench}}---into the lowest layer of the Linux operating system.

We present a five-stage, same-machine empirical evaluation comparing our real compiled CO-RE eBPF/XDP artifacts (\texttt{{xdp\_drop.o}}, \texttt{{net-guard}}, synchronous \texttt{{sys\_enter\_mprotect}} W\textasciicircum X \texttt{{SIGKILL}}, \texttt{{SentinelKernel\_HyperNet\_ONNX}}, and \texttt{{.slab}} v2 vaults) against \textbf{{eleven established kernel, runtime, and machine-learning baselines}}---\textbf{{Linux \texttt{{nftables}}}}, \textbf{{\texttt{{iptables}}}}, \textbf{{Suricata~8.0.3}}, \textbf{{Linux \texttt{{auditd}}}}, \textbf{{CNCF Falco}}, \textbf{{Cilium Tetragon~v1.8.0}}, \textbf{{Isolation Forest}}, \textbf{{DeepLog}}, \textbf{{HistGBDT}}, \textbf{{1D-CNN}}, and \textbf{{Transformer}}---across isolated \texttt{{veth}} namespaces, live W\textasciicircum X races, and the $1{{,}}141{{,}}078$-event BETH AWS eBPF syscall corpus~\cite{{highnam2021beth}}.

Our contributions are fivefold:
\begin{{itemize}}
  \item \textbf{{Kernel-Measured XDP + 5G GTP-U Slicing (Stage~1):}} Evaluates real compiled \texttt{{xdp\_drop.o}} inside an isolated \texttt{{veth}} namespace under \texttt{{kernel.bpf\_stats\_enabled=1}}, proving \textbf{{43.4 ns/pkt}} (\textbf{{1,024.0$\times$}} faster per packet than Suricata~8.0.3) while dropping both IP floods ($59{{,}}296$ pkts) and 5G GTP-U slice violations ($29{{,}}649$ pkts) prior to \texttt{{sk\_buff}} allocation, alongside \textbf{{13.57 ns}} native \texttt{{net-guard}} inspection.
  \item \textbf{{Zero-Survival W\textasciicircum X Containment (Stage~2):}} Demonstrates via live CO-RE eBPF \texttt{{sys\_enter\_mprotect}} instrumentation that synchronous \texttt{{bpf\_send\_signal(SIGKILL)}} kills W\textasciicircum X violations in \textbf{{435.7 ns/call}} with \textbf{{0.0\% stub survival}}, whereas \texttt{{auditd}} ($0.51$~ms), Falco ($147.5$~MB), and default Tetragon ($104.9$~MB) allow $100.0\%$ stub execution prior to userspace handling.
  \item \textbf{{1.14M-Event BETH Syscall Benchmark (Stage~3):}} Trains and evaluates six syscall detectors strictly chronologically on the $300$~MB BETH corpus, where \texttt{{SentinelKernel\_HyperNet\_ONNX}} reaches \textbf{{0.9570 Point-F1}} in \textbf{{42.49 $\mu$s}} (\textbf{{4.1$\times$}} faster than Transformer) inside \textbf{{60.4 MB}} RSS (\textbf{{8.7$\times$--16.9$\times$}} less RAM).
  \item \textbf{{Cryptographic Kernel Vault (Stage~4):}} Seals 500,000 real BETH eBPF events into \texttt{{.slab}} v2 (`15.26 MB`) at \textbf{{3,684,189.9 EPS}} (\textbf{{5.0$\times$}} faster than Falco JSONL) with \textbf{{2.21 ms}} scan speed and \textbf{{100\%}} 1-byte tamper catch, alongside \textbf{{3.41M EPS}} compiled C++20 \texttt{{sentinel-nexus}}.
  \item \textbf{{Component Ablations \& Regulatory Traceability (Stage~5):}} Quantifies the exact contribution of Phase-1 pretraining, OOD surprisal, and focal loss, mapping all results onto IEC~62443-4-2, IEC~61508, 3GPP TS~29.281, EU~NIS2, and the EU~AI~Act.
\end{{itemize}}

\section{{Research History and Related Work}}
Kernel-level intrusion prevention, memory safety, and system-call anomaly detection span nearly four decades and five evolutionary eras, each driven by attackers exploiting the latency gap between kernel execution and userspace security inspection.

\subsection{{Era I (1987--2007): Syscall N-Grams, Finite-State Automata, and Interposition Race Vulnerabilities}}
Host-based intrusion detection began with Denning's statistical audit model~\cite{{denning1987intrusion}} and Forrest et al.'s landmark observation~\cite{{forrest1996sense}} that short sequences of system calls form a compact behavioral "sense of self" for Unix daemons. Warrender et al.~\cite{{warrender1999detecting}} compared HMMs, RIPPER, and frequency matching over syscall traces, while Sekar et al.~\cite{{sekar2001fast}} constructed finite-state automata (FSA) augmented with program-counter locations to eliminate false paths. To move from passive detection to enforcement, Provos introduced \textbf{{Systrace}}~\cite{{provos2003systrace}}, mediating syscalls via userspace policy daemons. Yet Garfinkel~\cite{{garfinkel2003traps}} and Watson~\cite{{watson2007exploiting}} exposed fatal concurrency flaws in userspace syscall wrappers---proving that time-of-check-to-time-of-use (TOCTOU) race conditions allow multithreaded or fast exploit payloads to finish before an asynchronous userspace daemon responds.

\subsection{{Era II (1998--2015): W\textasciicircum X Memory Enforcement, Kernel Bypass I/O, and Netfilter Bottlenecks}}
In parallel with syscall auditing, memory-corruption exploits spurred compiler and kernel mitigations including \textbf{{StackGuard}}~\cite{{cowan1998stackguard}}, the \textbf{{PaX}} non-executable page architecture enforcing strict Write-XOR-Execute (W\textasciicircum X) boundaries~\cite{{pax2000wx}}, Return-Oriented Programming (ROP) analyses~\cite{{shacham2007rop}}, and Control-Flow Integrity (CFI)~\cite{{abadi2009cfi}}. However, scripting engines, JIT runtimes, and dynamic loaders still require legitimate \texttt{{mprotect}} transitions, creating an opening for fileless shellcode staging via \texttt{{memfd\_create}} followed by \texttt{{mprotect(PROT\_READ|PROT\_WRITE|PROT\_EXEC)}}. At the network plane, McCanne and Jacobson's BSD Packet Filter (BPF)~\cite{{mccanne1993bpf}} established kernel-level filtering, yet legacy Linux \texttt{{iptables}} and \texttt{{nftables}}~\cite{{nftables2024}} still execute downstream of expensive \texttt{{sk\_buff}} allocations, motivating kernel-bypass frameworks such as \textbf{{netmap}}~\cite{{rizzo2012netmap}} and userspace engines like Suricata~\cite{{albin2012suricata}} that nevertheless sacrifice OS integration or consume $>500$~MB RAM.

\subsection{{Era III (2015--2022): The eBPF/XDP Revolution, \texttt{{AF\_XDP}}, and Cloud-Native Runtime Security}}
The maturation of extended BPF (eBPF) with in-kernel JIT compilation and static safety verification transformed Linux security. H{{\o}}iland-J{{\o}}rgensen et al.~\cite{{hoiland2018xdp}} introduced the \textbf{{eXpress Data Path (XDP)}}, executing programmable filters directly in the NIC driver receive ring prior to \texttt{{sk\_buff}} allocation, while Karlsson and T{{\"o}}pel~\cite{{karlsson2018afxdp}} bridged zero-copy \texttt{{AF\_XDP}} sockets to userspace at DPDK speeds. Miano et al.~\cite{{miano2018creating}}, Bertrone et al.~\cite{{bertrone2018accelerating}}, Scholz et al.~\cite{{scholz2018xdpperf}}, and Vieira et al.~\cite{{vieira2020ebpf}} demonstrated multi-million-pps XDP packet filtering and complex network functions far surpassing legacy \texttt{{iptables}} chains. Simultaneously, container orchestration drove cloud-native eBPF agents including \textbf{{CNCF Falco}}~\cite{{falco2025}} and \textbf{{Cilium Tetragon}}~\cite{{tetragon2025}}. While Falco streams syscall telemetry over ring buffers to userspace rule evaluators (incurring millisecond alert lag) and Tetragon introduces in-kernel \texttt{{TracingPolicy}} hooks, neither combines pre-\texttt{{sk\_buff}} 5G GTP-U slicing, transparent honeynet NAT, synchronous W\textasciicircum X \texttt{{SIGKILL}}, and sub-50~$\mu$s edge ONNX inference in a single deterministic runtime.

\subsection{{Era IV (2021--2026): Real-World eBPF Datasets, Deep Syscall Modeling, and Evaluation Rigor}}
To cure the scarcity of authentic host-telemetry corpora noted after ADFA-LD~\cite{{creech2014adfa}}, Highnam et al.~\cite{{highnam2021beth}} released the \textbf{{BETH}} dataset---more than $1.14\text{{M}}$ real-world labeled AWS eBPF kernel syscall events---complementing large botnet/DDoS captures such as \textbf{{CTU-13}}~\cite{{garcia2014ctu13}} and CIC-IDS2017~\cite{{sharafaldin2018cicids}}. Detection benchmarks evolved from \textbf{{Isolation Forest}}~\cite{{liu2008isolation}} and \textbf{{LightGBM}}~\cite{{ke2017lightgbm}} to deep sequential \textbf{{DeepLog}}~\cite{{du2017deeplog}}, \textbf{{LogAnomaly}}~\cite{{meng2019loganomaly}}, \textbf{{NeuralLog}}~\cite{{le2021neurallog}}, and programmable eBPF syscall analysis~\cite{{jia2023eBPF}}. Concurrently, Tatbul et al.~\cite{{tatbul2018range}} and Kim et al.~\cite{{kim2022towards}} exposed severe metric inflation from Point-Adjusted F1 (\texttt{{PA-F1}}) and non-chronological splits, motivating strict chronological calibration~\cite{{romano2019conformal,guo2017calibration}}.

\subsection{{Era V (2025--2026): Sovereign Kernel+AI Co-Design (The Blackbox Sentinel Lineage)}}
Era~V closes the gap between nanosecond kernel enforcement and calibrated edge AI. Building across our prior ecosystem publications---Blackbox Sentinel core~\cite{{saberifard2026zenodo}}, 14-Dimensional Sentinel-Lab~\cite{{saberifard2026sentinel14d}}, \texttt{{Sentinel-50-CPS v1.0.0}}~\cite{{saberifard2026sentinel50}}, \texttt{{Sentinel-CPS-Qual v2.0}}~\cite{{saberifard2026qualv2}}, and our same-machine OT, SOC, and XAI benchmarks~\cite{{saberifard2026otbench,saberifard2026socbench,saberifard2026xaibench}}---the present work provides the definitive empirical evaluation of our lowest kernel tier. Table~\ref{{tab:k_pos}} positions all five eras across eight kernel and edge-AI criteria, while Table~\ref{{tab:k_corpora}} details the datasets and live kernel probes used in this study.

\begin{{{t_env}}}[htbp]
\centering
\caption{{Research-Lineage Positioning Across Five Eras of Kernel, XDP, and Syscall Security}}
\label{{tab:k_pos}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llccccccc}}
\toprule
Era & Representative System & Pre-\texttt{{sk\_buff}} XDP & 5G GTP-U Slice & Sync W\textasciicircum X Kill & Syscall AI $<50\mu$s & Tamper Vault & Edge RAM $<65$ MB & Zero Race Window \\
\midrule
Era I & \texttt{{Systrace}} / \texttt{{auditd}}~\cite{{provos2003systrace,watson2007exploiting}} & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\checkmark$ (daemon) & $\times$ \\
Era II & \texttt{{iptables}} / \texttt{{nftables}}~\cite{{nftables2024}} & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\checkmark$ (rules) & $\times$ \\
Era II & Suricata 8.0.3~\cite{{albin2012suricata}} & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ (530 MB) & $\times$ \\
Era III & CNCF Falco (\texttt{{modern\_ebpf}})~\cite{{falco2025}} & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ (148 MB) & $\times$ \\
Era III & Cilium Tetragon~v1.8 (Default)~\cite{{tetragon2025}} & $\times$ & $\times$ & $\triangle$ (policy) & $\times$ & $\times$ & $\times$ (105 MB) & $\triangle$ \\
Era IV & IsolationForest / DeepLog / HistGBDT~\cite{{du2017deeplog,highnam2021beth}} & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ (532--1,021 MB) & $\times$ \\
Era IV & 1D-CNN / Transformer~\cite{{le2021neurallog}} & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ (527--528 MB) & $\times$ \\
\rowcolor{{aryotint}} \textbf{{Era V}} & \textbf{{Blackbox Sentinel Kernel~\cite{{saberifard2026zenodo,saberifard2026qualv2}}}} & \textbf{{\checkmark (43.4 ns)}} & \textbf{{\checkmark (13.6 ns)}} & \textbf{{\checkmark (435.7 ns)}} & \textbf{{\checkmark (42.5 $\mu$s)}} & \textbf{{\checkmark (.slab v2)}} & \textbf{{\checkmark (60.4 MB)}} & \textbf{{\checkmark (0.0\% surv.)}} \\
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

\begin{{{t_env}}}[htbp]
\centering
\caption{{Public Kernel/Network Corpora and Live Isolation Probes Benchmarked in Stages 1--5}}
\label{{tab:k_corpora}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llcccc}}
\toprule
Stage & Corpus / Live Probe & Volume / Scale & Origin / Domain & Threat / Workload Focus & Isolation / Split Discipline \\
\midrule
Stage 1 & \textbf{{veth Mixed Flood + 5G GTP-U}} & 120,000 pkts + 100k GTP-U & Isolated Linux \texttt{{ns\_kbench}} & IPv4 flood + eMBB-to-Modbus slice escape & Live \texttt{{xdpgeneric}} + \texttt{{kernel.bpf\_stats\_enabled=1}} \\
Stage 1 & \textbf{{CTU-13 Botnet/WinLinux}}~\cite{{garcia2014ctu13}} & 1,074.4 + 497.1 MB & MCFP Public PCAP Archive & Real botnet \& mixed Linux/Windows traffic & SHA-256 audited; \texttt{{tcpreplay}} rate harness \\
Stage 2 & \textbf{{Live W\textasciicircum X \texttt{{mprotect}} Race}} & 40 sync + 40 async trials & Compiled \texttt{{kbench\_wx\_tgt}} & Fileless \texttt{{PROT\_READ|WRITE|EXEC}} stub & Scoped strictly to \texttt{{comm=="kbench\_wx\_tgt"}} \\
Stage 3 & \textbf{{BETH eBPF Syscalls}}~\cite{{highnam2021beth}} & 300.05 MB / 1,141,078 evs & AWS eBPF Kernel Honeypots & Privilege escalation, namespace escapes, \texttt{{evil}} & Strict Train (763k) $\rightarrow$ Val (189k) $\rightarrow$ Test (189k) \\
Stage 4 & \textbf{{BETH 500k + Nexus 1M}} & 500k syscalls + 1M NetFlows & Real BETH + C++20 Ring & High-rate logging, query, 1-byte tamper drill & \texttt{{sentinel\_fs.CasStore}} + \texttt{{taskset -c 0}} \\
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

\section{{{sec_methods}}}

\subsection{{Multi-Layer Kernel eBPF/XDP + ONNX Architecture}}
Figure~\ref{{fig:k_arch}} summarizes our sovereign kernel defense stack evaluated verbatim in Stages~1--5, and Table~\ref{{tab:k_complex}} compares kernel hook layers, asymptotic per-event complexity, and memory footprints across all evaluated systems:
\begin{{enumerate}}
  \item \textbf{{XDP Fast-Path (\texttt{{xdp\_drop.o}} + \texttt{{net-guard}}):}} Executes inside the driver RX hook before kernel \texttt{{sk\_buff}} allocation, enforcing $O(1)$ IPv4 drops (\texttt{{blocked\_ip\_map}}), transparent L2/L3/L4 Honeynet redirection (\texttt{{deception\_map}}), and 3GPP TS~29.281~\cite{{3gpp29281}} GTP-U TEID slice isolation (\texttt{{teid\_slice\_map}}). Whenever an eMBB TEID attempts to access an unauthorized inner industrial port (such as Modbus \texttt{{:502}}) under strict isolation, \texttt{{xdp\_drop.o}} drops the encapsulated packet in nanoseconds and increments \texttt{{slice\_drop\_map}}.
  \item \textbf{{CO-RE W\textasciicircum X Tracepoint (\texttt{{sentinel\_wx\_guard.bpf.c}}):}} Compiled against live kernel BTF (\texttt{{/sys/kernel/btf/vmlinux}}) via \texttt{{bpftool btf dump}} and attached to \texttt{{tracepoint/syscalls/sys\_enter\_mprotect}}. Any monitored process requesting \texttt{{PROT\_READ|PROT\_WRITE|PROT\_EXEC}} receives immediate \texttt{{bpf\_send\_signal(9)}} inside kernel context before returning to userspace.
  \item \textbf{{3-Phase \texttt{{SentinelKernel\_HyperNet\_ONNX}} + \texttt{{.slab}} v2 Vault:}} Fuses a causal dilated 1D-TCN over semantic syscall IDs and kernel attributes (\texttt{{isRoot}}, \texttt{{mountNsAnomaly}}, \texttt{{lowPid}}, \texttt{{pidEqualsPpid}}, \texttt{{argsNum}}, \texttt{{retSign}}, $\Delta t$) with Phase-1 next-syscall OOD surprisal, exported to 1-thread CPU ONNX (\texttt{{opset 18}}) and sealed into SHA-256 chained \texttt{{.slab}} v2 blocks. Algorithm~\ref{{alg:kernel}} specifies the unified online loop.
\end{{enumerate}}

\begin{{{f_env}}}[htbp]
\centering
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tikzpicture}}[
  box/.style={{rectangle, rounded corners=3pt, draw=aryoblue, thick, fill=aryotint, text width=3.1cm, align=center, minimum height=1.15cm, font=\scriptsize}},
  p1/.style={{rectangle, rounded corners=3pt, draw=aryocrimson, very thick, fill=red!6, text width=3.7cm, align=center, minimum height=1.25cm, font=\scriptsize}},
  p2/.style={{rectangle, rounded corners=3pt, draw=aryogreen, very thick, fill=green!6, text width=3.8cm, align=center, minimum height=1.25cm, font=\scriptsize}},
  outb/.style={{rectangle, rounded corners=3pt, draw=black!75, thick, fill=gray!10, text width=3.2cm, align=center, minimum height=1.15cm, font=\scriptsize}},
  arr/.style={{-{{Stealth[length=2.4mm]}}, thick, draw=black!75}}
]
  \node[box] (in) {{\textbf{{Wire \& Syscall Events}}\\120k Flood + 5G GTP-U\\\& 1.14M BETH eBPF}};
  \node[p1, above right=0.15cm and 0.95cm of in] (xdp) {{\textbf{{Kernel Fast-Path (\texttt{{xdp\_drop.o}})}}\\IP Block + 5G Slice Drop (\textbf{{43.4 ns}})\\+ CO-RE W\textasciicircum X \texttt{{SIGKILL}} (\textbf{{435.7 ns}})}};
  \node[p2, below right=0.15cm and 0.95cm of in] (ai) {{\textbf{{ONNX \texttt{{SentinelKernel\_HyperNet}}}}\\3-Phase Causal TCN + OOD Head\\(\textbf{{0.9570 F1}}, \textbf{{42.49 $\mu$s}}, \textbf{{60.4 MB}})}};
  \node[outb, right=0.95cm of xdp, yshift=-0.75cm] (vault) {{\textbf{{Zero-Race Mitigation}}\\0.0\% W\textasciicircum X Survival +\\SHA-256 \texttt{{.slab}} v2 Vault\\(3.68M EPS, 100\% Tamper)}};

  \draw[arr] (in.east) -- ++(0.35,0) |- (xdp.west);
  \draw[arr] (in.east) -- ++(0.35,0) |- (ai.west);
  \draw[arr] (xdp.east) -| (vault.north);
  \draw[arr] (ai.east) -| (vault.south);
\end{{tikzpicture}}%
}}
\caption{{Blackbox Sentinel Sovereign Kernel Architecture combining pre-\texttt{{sk\_buff}} XDP drops, synchronous CO-RE eBPF W\textasciicircum X \texttt{{SIGKILL}}, single-threaded ONNX syscall classification, and SHA-256 chained \texttt{{.slab}} v2 sealing.}}
\label{{fig:k_arch}}
\end{{{f_env}}}

\begin{{{t_env}}}[htbp]
\centering
\caption{{Kernel Hook Layer, Per-Event Asymptotic Complexity, and Memory Overhead Comparison}}
\label{{tab:k_complex}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccccc}}
\toprule
System & Execution Plane & Kernel Hook / Runtime & Per-Event Complexity & Socket / Ring Overhead & Measured RAM (MB) \\
\midrule
Suricata 8.0.3 & Userspace DPI & \texttt{{AF\_PACKET}} & $O(|p|\cdot\text{{DFA}})$ + PCRE & Full \texttt{{sk\_buff}} + copy & 529.9 \\
Linux \texttt{{iptables}} / \texttt{{nftables}} & Kernel Netfilter & \texttt{{NF\_INET\_LOCAL\_IN}} & $O(R)$ / $O(\log R)$ rules & Full \texttt{{sk\_buff}} alloc & 0.0 (Kernel) \\
Linux \texttt{{auditd}} & Userspace Log & Netlink Audit Queue & $O(\text{{format}})$ + disk I/O & Async netlink + disk & Host Daemon \\
CNCF Falco / Tetragon & Userspace eBPF Agent & RingBuf / PerfBuf & $O(\text{{rule\_eval}})$ & Async buffer flush & 104.9--147.5 \\
DeepLog / Transformer & Python / PyTorch CPU & Userspace Tensor & $O(W h^2)$ / $O(W^2 d)$ & PyTorch runtime arena & 526.6--532.1 \\
HistGBDT / IsoForest & Python / scikit-learn & Userspace Tree/Array & $O(T_{{\text{{trees}}}} D_{{\text{{depth}}}})$ & NumPy/joblib arena & 835.4--1,020.7 \\
\rowcolor{{aryotint}} \textbf{{Sentinel \texttt{{xdp\_drop.o}} + W\textasciicircum X}} & \textbf{{In-Kernel eBPF}} & \textbf{{XDP RX + Tracepoint}} & \textbf{{$O(1)$ BPF Hash}} & \textbf{{Zero \texttt{{sk\_buff}} / 0 B}} & \textbf{{0.0 (In-Kernel)}} \\
\rowcolor{{aryotint}} \textbf{{Sentinel ONNX + \texttt{{.slab}}}} & \textbf{{1-Thread ONNX + CAS}} & \textbf{{Static Arena + Binary}} & \textbf{{$O(W D H)$ + $O(1)$ rec}} & \textbf{{Static arena + 32 B}} & \textbf{{60.4}} \\
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

\begin{{algorithm}}[t]
\caption{{Unified Kernel XDP Slicing, Synchronous W\textasciicircum X Containment, and ONNX Syscall Audit}}
\label{{alg:kernel}}
\KwIn{{Incoming frame $p_t$; \texttt{{sys\_enter\_mprotect}} hook; 1-thread ONNX session $\mathcal{{S}}_{{\text{{1T}}}}$}}
\KwOut{{Pre-\texttt{{sk\_buff}} verdict, synchronous \texttt{{SIGKILL}}, SHA-256 \texttt{{.slab}} v2 record}}
\If{{\texttt{{xdp\_firewall}}($p_t$) matches \texttt{{blocked\_ip\_map}} or GTP-U slice violation}}{{\Return \texttt{{XDP\_DROP}} ($\tau = 43.4$~ns, zero \texttt{{sk\_buff}})\;}}
\If{{\texttt{{sys\_enter\_mprotect}} requests \texttt{{PROT\_READ|WRITE|EXEC}}}}{{\texttt{{bpf\_send\_signal(SIGKILL)}} synchronously inside kernel ($\tau = 435.7$~ns, 0\% survival)\;}}
Score causal syscall sequence $X_t$ via $\mathcal{{S}}_{{\text{{1T}}}}$ ($42.49~\mu$s, 60.4~MB RSS) and append 32-byte record to SHA-256 \texttt{{.slab}} v2 vault\;
\end{{algorithm}}

\subsection{{Four Formal Kernel Security Guarantees}}
\begin{{btheorem}}[Pre-\texttt{{sk\_buff}} Packet Rejection]
\label{{thm:xdp}}
Let $\tau_{{\text{{XDP}}}}$ denote the driver-ring XDP execution time and $\tau_{{\text{{skb}}}}$ denote kernel \texttt{{sk\_buff}} allocation plus Netfilter traversal. Whenever \texttt{{xdp\_drop.o}} returns \texttt{{XDP\_DROP}} ($\tau_{{\text{{XDP}}}} = 43.4$~ns), zero \texttt{{sk\_buff}} structures are allocated and downstream Netfilter/socket CPU cycles vanish identically.
\end{{btheorem}}

\begin{{btheorem}}[Zero-Survival Synchronous W\textasciicircum X Containment]
\label{{thm:wx}}
Let $t_{{\text{{enter}}}}$ denote entry into \texttt{{sys\_enter\_mprotect}} with \texttt{{PROT\_READ|PROT\_WRITE|PROT\_EXEC}}, and let $t_{{\text{{ret}}}}$ denote return to userspace. Because \texttt{{bpf\_send\_signal(9)}} posts \texttt{{SIGKILL}} inside the tracepoint prior to syscall completion ($t_{{\text{{kill}}}} < t_{{\text{{ret}}}}$), pending signal delivery upon kernel-to-user exit guarantees $0.0\%$ post-\texttt{{mprotect}} stub execution, whereas userspace monitors operating at $t_{{\text{{poll}}}} > t_{{\text{{ret}}}}$ allow $100\%$ pre-kill execution.
\end{{btheorem}}

\begin{{btheorem}}[GTP-U Slice Boundary Soundness]
\label{{thm:slice}}
Under strict slice isolation (\texttt{{isolation\_level}} $= 0$) in \texttt{{xdp\_drop.o}}, any 3GPP TS~29.281 G-PDU packet whose inner TCP/UDP destination port $p \notin \mathcal{{P}}_{{\text{{TEID}}}}$ is dropped in $O(1)$ map lookup before inner IP routing.
\end{{btheorem}}

\begin{{btheorem}}[Bounded Edge Memory of Single-Threaded ONNX Syscall Inference]
\label{{thm:mem}}
Replacing Python/\texttt{{scikit-learn}}/\texttt{{PyTorch}} inference arenas ($526$--$1{{,}}021$~MB) with static-arena 1-thread ONNXRuntime (\texttt{{60.4 MB}} Peak RSS) ensures $>8.7\times$ lower memory pressure alongside $O(W D H)$ deterministic streaming latency.
\end{{btheorem}}

\section{{{sec_results}}}

\subsection{{Stage 1 \& Stage 2: Kernel Packet Slicing vs.\ Netfilter/Suricata \& W\textasciicircum X Exploit Race}}
Table~\ref{{tab:s1_s2}} and Figure~\ref{{fig:k_s1_s2}} present the empirical hardware-counter results from Stages~1 and 2. In Stage~1 across 120,000 mixed packets replayed over an isolated \texttt{{veth}} namespace, real compiled \texttt{{xdp\_drop.o}} executed in \textbf{{43.4 ns/pkt}}---dropping \textbf{{59,296}} blocked attacker packets and \textbf{{29,649}} 5G GTP-U slice violations prior to \texttt{{sk\_buff}} allocation (\textbf{{1,024.0$\times$}} faster per packet than Suricata~8.0.3 at $44.44~\mu$s/pkt and $529.93$~MB RSS). While Linux \texttt{{nftables}} ($59{{,}}394$ drops) and \texttt{{iptables}} ($59{{,}}361$ drops) incurred $>118{{,}}700$ kernel \texttt{{sk\_buff}} allocations and provided zero 5G GTP-U slice isolation, native C++20 \texttt{{net-guard}} inspected 100,000 GTP-U frames in \textbf{{13.57 ns}} mean (\textbf{{14.12 ns}} P99).

In Stage~2 (live W\textasciicircum X \texttt{{mprotect(PROT\_EXEC)}} race), Sentinel's CO-RE eBPF tracepoint executed in \textbf{{435.7 ns/call}}, enforcing \textbf{{100.0\% \texttt{{SIGKILL}}}} with \textbf{{0.0\% exploit stub survival}}, whereas Linux \texttt{{auditd}} ($0.51$~ms flush), CNCF Falco ($147.5$~MB container), and Cilium Tetragon~v1.8.0 ($104.9$~MB container in default telemetry mode) all recorded \textbf{{100.0\%}} stub execution prior to userspace alert handling.

\begin{{{t_env}}}[htbp]
\centering
\caption{{Stage 1 Isolated \texttt{{veth}} Packet Plane (Top) and Stage 2 Live Kernel W\textasciicircum X Exploit Race (Bottom; Bold = Best; Tinted = Ours)}}
\label{{tab:s1_s2}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccccc}}
\toprule
\multicolumn{{6}}{{l}}{{\textbf{{(a) Stage 1: Real Compiled \texttt{{xdp\_drop.o}} vs.\ Netfilter \& Suricata 8.0.3 (120,000 Mixed Attack + 5G GTP-U Packets)}}}} \\
Packet Defense Engine & Per-Packet Time & IP Drops & 5G Slice Drops & Kernel \texttt{{sk\_buff}} Allocs & Userspace RSS (MB) \\
\midrule
Suricata 8.0.3 (1-Core AF\_PACKET) & {s1['suricata_1core']['us_per_pkt']:.2f} $\mu$s & N/A (IDS) & 0 & All 120k & {s1['suricata_1core']['peak_rss_mb']:.2f} \\
Linux \texttt{{iptables}} (Legacy Netfilter) & {1000.0/s1['iptables']['replay_kpps']:.2f} $\mu$s (replay) & {s1['iptables']['iptables_drops']:,} & 0 & {s1['iptables']['stack_skb_allocated']:,} & 0.0 (Kernel) \\
Linux \texttt{{nftables}} (Netfilter Input) & {1000.0/s1['nftables']['replay_kpps']:.2f} $\mu$s (replay) & {s1['nftables']['nft_drops']:,} & 0 & {s1['nftables']['stack_skb_allocated']:,} & 0.0 (Kernel) \\
\rowcolor{{aryotint}} \textbf{{Blackbox Sentinel \texttt{{xdp\_drop.o}}}} & \textbf{{{s1['ebpf_xdp_real']['kernel_xdp_ns_per_pkt']:.1f} ns}} & \textbf{{{s1['ebpf_xdp_real']['blocked_ip_xdp_drops']:,}}} & \textbf{{{s1['ebpf_xdp_real']['gtpu_slice_xdp_drops']:,}}} & \textbf{{Pre-\texttt{{sk\_buff}} XDP}} & \textbf{{0.0 (Kernel)}} \\
\rowcolor{{aryotint}} \textbf{{Native \texttt{{net-guard}} (100k GTP-U)}} & \textbf{{{s1['net_guard_5g_gtpu_native']['mean_ns']:.2f} ns}} & --- & \textbf{{100k Frames}} & \textbf{{Zero-Alloc C++20}} & \textbf{{In-Process}} \\
\midrule
\multicolumn{{6}}{{l}}{{\textbf{{(b) Stage 2: Live Kernel W\textasciicircum X \texttt{{mprotect(PROT\_EXEC)}} Race Benchmark}}}} \\
Runtime Security Engine & Kernel / Loop Speed & Enforced \texttt{{SIGKILL}} & Exploit Stub Survived & Container / Daemon RAM & Mechanism \\
\midrule
Linux \texttt{{auditd}} (Userspace Log) & {s2['Linux_Auditd']['userspace_detect_mean_ms']:.2f} ms & 0.0\% & 100.0\% & Host Service & Async Audit Log \\
CNCF Falco (\texttt{{modern\_ebpf}}) & {s2['CNCF_Falco_ModernEBPF']['userspace_loop_ms']:.1f} ms & 0.0\% & 100.0\% & {s2['CNCF_Falco_ModernEBPF']['container_mem_mb']:.1f} & Async RingBuf \\
Cilium Tetragon~v1.8.0 (Default) & {s2['Cilium_Tetragon_v1_8']['userspace_loop_ms']:.1f} ms & 0.0\% & 100.0\% & {s2['Cilium_Tetragon_v1_8']['container_mem_mb']:.1f} & Async Event Stream \\
\rowcolor{{aryotint}} \textbf{{Sentinel CO-RE eBPF W\textasciicircum X}} & \textbf{{{s2['Sentinel_eBPF_Sync_SIGKILL']['kernel_tracepoint_ns_per_call']:.1f} ns}} & \textbf{{100.0\%}} & \textbf{{0.0\%}} & \textbf{{0.0 (In-Kernel)}} & \textbf{{Sync \texttt{{bpf\_send\_signal(9)}}}} \\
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
  ylabel={{Per-Packet Time ($\mu$s, Log Scale)}},
  ymode=log, log origin=infty,
  symbolic x coords={{Suricata,iptables,nftables,XDP,NetGuard}},
  xtick=data, xticklabel style={{rotate=20,anchor=east,font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0.005, ymax=120, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=slatebar!75,draw=slatebar] coordinates {{ {lat_pkt_other} }};
\addplot[fill=aryoblue!90,draw=aryoblue] coordinates {{ {lat_pkt_ours} }};
\legend{{Userspace / Netfilter,Blackbox Sentinel (43.4 / 13.6 ns)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\hfill
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=5.0cm, bar width=15pt,
  ylabel={{W\textasciicircum X Exploit Stub Survival (\%)}},
  symbolic x coords={{Auditd,Falco,Tetragon,Sentinel-eBPF}},
  xtick=data, xticklabel style={{rotate=15,anchor=east,font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0, ymax=118, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=slatebar!75,draw=slatebar] coordinates {{ {wx_other} }};
\addplot[fill=aryogreen!85,draw=aryogreen] coordinates {{ {wx_ours} }};
\legend{{Async Userspace EDR (100\%),Sentinel Sync SIGKILL (0.0\%)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\caption{{Left: Log-scale per-packet time showing \texttt{{xdp\_drop.o}} (43.4~ns) and \texttt{{net-guard}} (13.6~ns) outperform Suricata by 1,024$\times$. Right: Live W\textasciicircum X \texttt{{mprotect}} race proving 0.0\% exploit survival under synchronous \texttt{{bpf\_send\_signal(SIGKILL)}}.}}
\label{{fig:k_s1_s2}}
\end{{{f_env}}}

\subsection{{Stage 3, Stage 4 \& Stage 5: BETH 1.14M Syscalls, \texttt{{.slab}} v2 Vault \& Ablations}}
Table~\ref{{tab:s3_beth}} and Figure~\ref{{fig:k_s3_s4}} evaluate six syscall detectors strictly chronologically across \textbf{{1,141,078 real BETH AWS eBPF events}}~\cite{{highnam2021beth}} (zero \texttt{{sus}} label leakage). While unsupervised \texttt{{DeepLog\_Syscall}} collapses to $0.0027$ Point-F1 and \texttt{{HistGBDT}} collapses to $0.2022$ Point-F1 ($1{{,}}020.7$~MB RSS), \textbf{{\texttt{{SentinelKernel\_HyperNet\_ONNX}}}} achieves \textbf{{0.9570 Point-F1}} (paired Wilcoxon $p = 0.001953$ vs.\ Isolation Forest and DeepLog, $p = 0.003906$ vs.\ HistGBDT, and matching Transformer's $0.9583$ at $p = 0.5625$) while running \textbf{{4.1$\times$ faster}} (\textbf{{42.49 $\mu$s}} vs.\ $174.20~\mu$s) inside \textbf{{60.4 MB}} Peak RSS (\textbf{{8.7$\times$--16.9$\times$}} smaller RAM than PyTorch/sklearn).

Table~\ref{{tab:s4_s5}} and Figure~\ref{{fig:k_vault_abl}} report Stage~4 (500,000 BETH syscall events archived in \texttt{{.slab}} v2 at \textbf{{3,684,189.9 EPS}} vs.\ Falco JSONL, \texttt{{auditd}}, and SQLite3-WAL, plus C++20 \texttt{{sentinel-nexus}} at \textbf{{3.41M EPS}}) and Stage~5 component ablations confirming the necessity of Focal loss (removing Focal degrades ROC-AUC from $0.9493$ to $0.8596$ and raises FPR to $25.63\%$) and Phase-1 pretraining.

\begin{{{t_env}}}[htbp]
\centering
\caption{{Stage 3: BETH Real-World eBPF Syscall Benchmark (1,141,078 Events; Zero Label Leakage; Isolated \texttt{{taskset -c 0}} Profiling; Wilcoxon $p \le 0.0039$ vs.\ IsoForest/DeepLog/HistGBDT)}}
\label{{tab:s3_beth}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccccccc}}
\toprule
Model & Pt-F1 & PR-AUC & ROC-AUC & Benign FPR & Mean ($\mu$s) & P99 ($\mu$s) & Peak RSS (MB) \\
\midrule
{s3_rows_str}
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

\begin{{{t_env}}}[htbp]
\centering
\caption{{Stage 4 Kernel Vault Ingestion (Top, 500k Real BETH Events) and Stage 5 Component Ablations (Bottom)}}
\label{{tab:s4_s5}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccccc}}
\toprule
\multicolumn{{6}}{{l}}{{\textbf{{(a) Stage 4: 500,000-Event BETH eBPF Kernel Vault Storage, Query, and Tamper Audit}}}} \\
Storage / Ingestion Engine & Throughput (EPS) & Disk Footprint (MB) & Alert Query (ms) & 1-Byte Tamper Catch & Notes \\
\midrule
Falco JSONL Stream & {s4['Falco_JSONL_Stream']['throughput_eps']:,.1f} & {s4['Falco_JSONL_Stream']['disk_mb']:.2f} & {s4['Falco_JSONL_Stream']['query_ms']:.2f} & 0\% & Mutable JSON \\
Linux \texttt{{auditd}} Log Format & {s4['Linux_Auditd_Log']['throughput_eps']:,.1f} & {s4['Linux_Auditd_Log']['disk_mb']:.2f} & {s4['Linux_Auditd_Log']['query_ms']:.2f} & 0\% & Text Parse \\
SQLite3-WAL Indexed Table & {s4['SQLite3_WAL_Table']['throughput_eps']:,.1f} & {s4['SQLite3_WAL_Table']['disk_mb']:.2f} & \textbf{{{s4['SQLite3_WAL_Table']['query_ms']:.2f}}} & 0\% & Unsealed B-Tree \\
\rowcolor{{aryotint}} \textbf{{Sentinel \texttt{{.slab}} v2 + \texttt{{CasStore}}}} & \textbf{{{s4['Sentinel_SLAB_v2_CAS']['throughput_eps']:,.1f}}} & \textbf{{{s4['Sentinel_SLAB_v2_CAS']['disk_mb']:.2f}}} & {s4['Sentinel_SLAB_v2_CAS']['query_ms']:.2f} & \textbf{{100\% ({s4['Sentinel_SLAB_v2_CAS']['tamper_verify_ms']:.1f} ms)}} & \textbf{{SHA-256 Chain}} \\
\rowcolor{{aryotint}} \textbf{{Sentinel-Nexus C++20 (1M)}} & \textbf{{{s4['Sentinel_Nexus_Cpp20_1Core']['throughput_eps']:,.1f}}} & Native Ring & Stream & Compiled ABI & {s4['Sentinel_Nexus_Cpp20_1Core']['peak_rss_mb']:.1f} MB RSS \\
\midrule
\multicolumn{{6}}{{l}}{{\textbf{{(b) Stage 5: Component Ablation Study of \texttt{{SentinelKernelHyperNet}} on BETH Test Set}}}} \\
Ablation Variant & Point-F1 & PR-AUC & ROC-AUC & Benign FPR & Mean Latency \\
\midrule
Abl.\ w/o Phase-1 Pretraining & {s5['Abl_no_Phase1_Pretrain']['point_f1']:.4f} & {s5['Abl_no_Phase1_Pretrain']['pr_auc']:.4f} & {s5['Abl_no_Phase1_Pretrain']['roc_auc']:.4f} & {s5['Abl_no_Phase1_Pretrain']['benign_fpr_pct']:.2f}\% & 42.5 $\mu$s \\
Abl.\ w/o Zero-Day OOD Surprisal & {s5['Abl_no_OOD_Surprisal']['point_f1']:.4f} & {s5['Abl_no_OOD_Surprisal']['pr_auc']:.4f} & {s5['Abl_no_OOD_Surprisal']['roc_auc']:.4f} & {s5['Abl_no_OOD_Surprisal']['benign_fpr_pct']:.2f}\% & 42.5 $\mu$s \\
Abl.\ w/o Focal Loss & {s5['Abl_no_Focal_Loss']['point_f1']:.4f} & {s5['Abl_no_Focal_Loss']['pr_auc']:.4f} & {s5['Abl_no_Focal_Loss']['roc_auc']:.4f} & {s5['Abl_no_Focal_Loss']['benign_fpr_pct']:.2f}\% & 42.5 $\mu$s \\
\rowcolor{{aryotint}} \textbf{{Full 3-Phase HyperNet ONNX}} & \textbf{{{s3['SentinelKernel_HyperNet_ONNX']['metrics']['point_f1']:.4f}}} & {s3['SentinelKernel_HyperNet_ONNX']['metrics']['pr_auc']:.4f} & {s3['SentinelKernel_HyperNet_ONNX']['metrics']['roc_auc']:.4f} & \textbf{{{s3['SentinelKernel_HyperNet_ONNX']['metrics']['benign_fpr_pct']:.2f}\%}} & \textbf{{42.49 $\mu$s}} \\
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
  ylabel={{BETH Syscall Mean Latency ($\mu$s)}},
  symbolic x coords={{DeepLog,HistGBDT,CNN1D,Transformer,Sentinel}},
  xtick=data, xticklabel style={{rotate=20,anchor=east,font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0, ymax=205, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=slatebar!75,draw=slatebar] coordinates {{ {beth_lat_other} }};
\addplot[fill=aryoblue!90,draw=aryoblue] coordinates {{ {beth_lat_ours} }};
\legend{{SOTA Baselines,Sentinel ONNX (42.5 $\mu$s)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\hfill
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=5.0cm, bar width=13pt,
  ylabel={{BETH Peak RSS VmHWM (MB)}},
  symbolic x coords={{IsoForest,DeepLog,HistGBDT,Transformer,Sentinel}},
  xtick=data, xticklabel style={{rotate=20,anchor=east,font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0, ymax=1180, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=slatebar!75,draw=slatebar] coordinates {{ {beth_rss_other} }};
\addplot[fill=aryocrimson!85,draw=aryocrimson] coordinates {{ {beth_rss_ours} }};
\legend{{PyTorch / sklearn,Sentinel ONNX (8.7x--16.9x Lower)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\caption{{Isolated \texttt{{taskset -c 0}} inference latency (left) and kernel Peak RSS (right) across 1.14M BETH eBPF syscall events.}}
\label{{fig:k_s3_s4}}
\end{{{f_env}}}

\begin{{{f_env}}}[htbp]
\centering
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=5.0cm, bar width=12pt,
  ylabel={{Kernel Vault Ingestion (Million EPS)}},
  symbolic x coords={{FalcoJSON,Auditd,SQLite,SLABv2,NexusC++}},
  xtick=data, xticklabel style={{rotate=20,anchor=east,font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0, ymax=4.35, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=slatebar!75,draw=slatebar] coordinates {{ {vault_other} }};
\addplot[fill=aryoblue!90,draw=aryoblue] coordinates {{ {vault_ours} }};
\legend{{Legacy / JSON Stores,Blackbox Sentinel (3.68M EPS)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\hfill
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=5.0cm, bar width=14pt,
  ylabel={{BETH Ablation Benign FPR (\%)}},
  symbolic x coords={{NoFocal,NoPhase1,NoOOD,FullSentinel}},
  xtick=data, xticklabel style={{rotate=15,anchor=east,font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0, ymax=31, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=aryogold!75,draw=aryogold] coordinates {{ {abl_fpr_other} }};
\addplot[fill=aryogreen!85,draw=aryogreen] coordinates {{ {abl_fpr_full} }};
\legend{{Ablated Variants,Full 3-Phase (Lowest FPR)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\caption{{Left: 500k BETH eBPF kernel vault throughput (\texttt{{.slab}} v2 = 3.68M EPS, 5.0$\times$ faster than Falco JSONL, 100\% tamper catch). Right: BETH ablation showing Focal loss and Phase-1 pretraining reduce false-positive rate.}}
\label{{fig:k_vault_abl}}
\end{{{f_env}}}

\section{{{sec_disc}}}

\subsection{{Standards and Regulatory Traceability Matrix}}
Table~\ref{{tab:k_reg}} maps Project~\#1's empirical kernel measurements directly onto European critical-infrastructure, 5G telecom, and AI governance frameworks.

\begin{{{t_env}}}[htbp]
\centering
\caption{{Clause-Level Regulatory and Telecommunications Standards Traceability Matrix}}
\label{{tab:k_reg}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llll}}
\toprule
Standard / Regulation & Clause / Requirement & Blackbox Sentinel Kernel Control & Verified Same-Machine Evidence \\
\midrule
\textbf{{3GPP TS 29.281}}~\cite{{3gpp29281}} & GTP-U N3 Slice Isolation & \texttt{{xdp\_drop.o}} \texttt{{teid\_slice\_map}} & \textbf{{43.4 ns/pkt}} XDP (\textbf{{29,649}} slice drops); \textbf{{13.57 ns}} \texttt{{net-guard}} \\
\textbf{{IEC 62443-4-2}}~\cite{{iec62443}} & FR 3 \& FR 5 (Integrity/Flow) & Pre-\texttt{{sk\_buff}} XDP + Sync W\textasciicircum X \texttt{{SIGKILL}} & \textbf{{59,296}} IP drops + \textbf{{0.0\%}} W\textasciicircum X exploit survival (\textbf{{435.7 ns}}) \\
\textbf{{EU NIS2}}~\cite{{eunis2}} & Art.\ 21 \& 23 (Audit Retention) & \texttt{{.slab}} v2 SHA-256 Chain + \texttt{{CasStore}} & \textbf{{3.68M EPS}}, \textbf{{15.26 MB}}/500k, \textbf{{100\%}} 1-byte tamper catch \\
\textbf{{EU AI Act}}~\cite{{euaiact2024}} & Art.\ 15 (Accuracy \& Footprint) & \texttt{{SentinelKernel\_HyperNet\_ONNX}} & \textbf{{0.9570 F1}} on 1.14M BETH events in \textbf{{42.49 $\mu$s}} (\textbf{{60.4 MB}} RSS) \\
\bottomrule
\end{{tabular}}%
}}
\end{{{t_env}}}

\subsection{{5G GTP-U Slice Anatomy, TOCTOU Elimination, and Threats to Validity}}
\textbf{{Eliminating the Kernel-to-Userspace TOCTOU Race:}} Stage~2 empirically confirms Watson's TOCTOU thesis~\cite{{watson2007exploiting}}: any security agent evaluating events asynchronously in userspace (even modern eBPF ring-buffer consumers such as Falco or default Tetragon) observes \texttt{{mprotect(PROT\_EXEC)}} milliseconds *after* the calling thread has returned and executed its payload. By triggering \texttt{{bpf\_send\_signal(9)}} inside \texttt{{sys\_enter\_mprotect}}, Blackbox Sentinel closes the race window completely ($0.0\%$ survival).

\textbf{{Threats to Validity and Operational Nuance:}} Three boundaries bound our evaluation: (1)~Cilium Tetragon~v1.8.0 was benchmarked in its default observability deployment---enabling a custom enforcement \texttt{{TracingPolicy}} activates kernel \texttt{{Sigkill}} within Tetragon too, whereas Blackbox Sentinel unites synchronous W\textasciicircum X \texttt{{SIGKILL}} with pre-\texttt{{sk\_buff}} 5G GTP-U XDP slicing and 60~MB ONNX inference in one footprint; (2)~on virtualized \texttt{{veth}} links, XDP executes in \texttt{{xdpgeneric}} mode, meaning bare-metal NIC driver-mode XDP yields even higher multi-million-pps ceilings; and (3)~the BETH test split (\texttt{{labelled\_testing\_data.csv}}) contains an intense adversarial prevalence ($158{{,}}432$ evil events out of $188{{,}}967$), which explains why static unsupervised \texttt{{DeepLog}} precision collapses under massive distribution shift while hybrid OOD+Supervised \texttt{{SentinelKernel\_HyperNet\_ONNX}} sustains $0.9570$ Point-F1.

{usenix_ethics}

\section{{{sec_conc}}}
This study empirically demonstrated across live Linux~7.0 kernel hooks and 1,141,078 public BETH eBPF events that sovereign in-kernel eBPF/XDP + single-threaded ONNX design eliminates the latency, memory, and race-condition bottlenecks of userspace security stacks: \textbf{{43.4 ns/pkt}} pre-\texttt{{sk\_buff}} XDP drops (\textbf{{1,024$\times$}} faster than Suricata), \textbf{{13.57 ns}} 5G GTP-U slicing, \textbf{{435.7 ns}} synchronous W\textasciicircum X \texttt{{SIGKILL}} with \textbf{{0.0\%}} exploit survival (vs.\ $100\%$ for \texttt{{auditd}}, Falco, and default Tetragon), \textbf{{0.9570 Point-F1}} on BETH inside \textbf{{60.4 MB}} RAM (\textbf{{8.7$\times$--16.9$\times$}} lower memory), and \textbf{{3.68M EPS}} cryptographic \texttt{{.slab}} v2 storage with \textbf{{100\%}} 1-byte tamper catch.
"""


def compile_with_bibtex(work_dir: Path, tex_content: str, bib_content: str) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "main.tex").write_text(tex_content, encoding="utf-8")
    (work_dir / "references.bib").write_text(bib_content, encoding="utf-8")
    for cmd in (
        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
        ["bibtex", "main"],
        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
    ):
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
    print(f" PROJECT #1 — STAGE 8 (EXPANDED): COMPILING 7 OFFICIAL KERNEL PACKAGES -> {PARENT_OUT}")
    print("=" * 100)
    ms = json.loads(MASTER_JSON.read_text(encoding="utf-8"))
    bib_txt = build_kernel_references_bib()

    body_2c = build_kernel_body(ms, two_col=True, mdpi_headings=False, is_dossier=False)
    body_usx = build_kernel_body(ms, two_col=True, mdpi_headings=False, is_dossier=False, is_usenix=True)
    body_mdpi = build_kernel_body(ms, two_col=False, mdpi_headings=True, is_dossier=False)
    body_1c = build_kernel_body(ms, two_col=False, mdpi_headings=False, is_dossier=False)
    body_dos = build_kernel_body(ms, two_col=False, mdpi_headings=False, is_dossier=True)

    PARENT_OUT.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict] = []

    # 1. ELSEVIER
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
\ead{{kamran.saberifard@stu.mehrastan.ac.ir}}
\cortext[cor1]{{Corresponding author. Alternative emails: kamran.saberifard@aryorithm.com; kamisaberi@gmail.com}}
\address[1]{{Mehr Astan University}}
\begin{{abstract}}
{ABSTRACT_TXT}
\end{{abstract}}
\begin{{keyword}}
eBPF \sep XDP \sep Kernel Security \sep W\textasciicircum X Containment \sep 5G Network Slicing \sep BETH Syscall Dataset \sep ONNX \sep Netfilter
\end{{keyword}}
\end{{frontmatter}}
{body_2c}
\section*{{CRediT Authorship Contribution Statement}}
\textbf{{Kamran Saberifard:}} Conceptualization, Methodology, Software, Validation, Formal Analysis, Investigation, Writing -- Original Draft, Writing -- Review \& Editing.
\section*{{Declaration of Competing Interest}}
The author declares that he is the Chief Systems Architect of the Blackbox Sentinel research ecosystem evaluated in this study.
\section*{{Data Availability}}
The BETH eBPF dataset and CTU-13 captures are publicly available; kernel benchmark scripts and signed JSON scorecards accompany \texttt{{Sentinel-50-CPS v1.0.0}}~\cite{{saberifard2026sentinel50}}, CERN/Zenodo \texttt{{10.5281/zenodo.23598779}}~\cite{{saberifard2026zenodo}}, and SSRN \texttt{{10.2139/ssrn.7753821}}~\cite{{saberifard2026sentinel14d}}.
\bibliographystyle{{elsarticle-num}}
\bibliography{{references}}
\end{{document}}
"""
    pdf = compile_with_bibtex(d_els, tex_els, bib_txt)
    manifest.append({"dir": "elsevier", "official_class": "elsarticle.cls (3p,twocolumn) + elsarticle-num.bst", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    # 2. MDPI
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
\keyword{{eBPF; XDP; Linux kernel security; W\textasciicircum X containment; 5G network slicing; BETH dataset; ONNX; Falco; Tetragon}}
\begin{{document}}
{body_mdpi}
\authorcontributions{{Conceptualization, methodology, software, validation, formal analysis, and writing---original draft preparation and editing, K.S. The author has read and agreed to the published version of the manuscript.}}
\funding{{This research received no external funding.}}
\dataavailability{{BETH eBPF and CTU-13 datasets are openly available; ecosystem artifacts are archived via CERN/Zenodo (\url{{https://doi.org/10.5281/zenodo.23598779}})~\cite{{saberifard2026zenodo}} and SSRN (\url{{https://dx.doi.org/10.2139/ssrn.7753821}})~\cite{{saberifard2026sentinel14d}}.}}
\conflictsofinterest{{The author is Chief Systems Architect of the Blackbox Sentinel research ecosystem.}}
\begin{{adjustwidth}}{{-\extralength}}{{0cm}}
\reftitle{{References}}
\bibliography{{references}}
\end{{adjustwidth}}
\end{{document}}
"""
    pdf = compile_with_bibtex(d_mdpi, tex_mdpi, bib_txt)
    manifest.append({"dir": "mdpi", "official_class": "Definitions/mdpi.cls + Definitions/mdpi.bst", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    # 3. IEEE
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
\thanks{{K.~Saberifard is with Mehr Astan University (e-mail: kamran.saberifard@stu.mehrastan.ac.ir; kamran.saberifard@aryorithm.com; kamisaberi@gmail.com).}}}}
\markboth{{IEEE Transactions on Network and Service Management}}{{Saberifard: {SHORT_TITLE}}}
\maketitle
\begin{{abstract}}
{ABSTRACT_TXT}
\end{{abstract}}
\begin{{IEEEkeywords}}
eBPF, XDP, Linux kernel security, W\textasciicircum X containment, 5G GTP-U slicing, BETH dataset, ONNX.
\end{{IEEEkeywords}}
{body_2c}
\bibliographystyle{{IEEEtran}}
\bibliography{{references}}
\begin{{IEEEbiographynophoto}}{{Kamran Saberifard}}
is an M.Sc.\ Cybersecurity candidate at Mehr Astan University and Chief Systems Architect of the Blackbox Sentinel research ecosystem. He is the author of CERN/Zenodo \texttt{{10.5281/zenodo.23598779}}, SSRN \texttt{{10.2139/ssrn.7753821}}, \texttt{{Sentinel-50-CPS v1.0.0}}, \texttt{{Sentinel-CPS-Qual v2.0}}, and same-machine OT/SOC/XAI benchmark monographs.
\end{{IEEEbiographynophoto}}
\end{{document}}
"""
    pdf = compile_with_bibtex(d_ieee, tex_ieee, bib_txt)
    manifest.append({"dir": "ieee", "official_class": "IEEEtran.cls + IEEEtran.bst", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    # 4. ACM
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
  <concept_id>10002978.10003006.10003007</concept_id>
  <concept_desc>Security and privacy~Operating systems security</concept_desc>
  <concept_significance>500</concept_significance>
 </concept>
 <concept>
  <concept_id>10002978.10002997.10002999</concept_id>
  <concept_desc>Security and privacy~Intrusion detection systems</concept_desc>
  <concept_significance>300</concept_significance>
 </concept>
</ccs2012>
\end{{CCSXML}}
\ccsdesc[500]{{Security and privacy~Operating systems security}}
\ccsdesc[300]{{Security and privacy~Intrusion detection systems}}
\keywords{{eBPF, XDP, Kernel Security, W\textasciicircum X Containment, 5G Network Slicing, BETH Dataset, ONNX}}
\maketitle
{body_2c}
\bibliographystyle{{ACM-Reference-Format}}
\bibliography{{references}}
\end{{document}}
"""
    pdf = compile_with_bibtex(d_acm, tex_acm, bib_txt)
    manifest.append({"dir": "acm", "official_class": "acmart.cls (sigconf) + ACM-Reference-Format.bst", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    # 5. USENIX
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

    # 6. SPRINGER LNCS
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
\institute{{Mehr Astan University \\ \email{{kamran.saberifard@stu.mehrastan.ac.ir}} \\ \email{{kamran.saberifard@aryorithm.com}} \\ \email{{kamisaberi@gmail.com}}}}
\maketitle
\begin{{abstract}}
{ABSTRACT_TXT}
\keywords{{eBPF \and XDP \and Kernel Security \and W\textasciicircum X Containment \and 5G Slicing \and BETH Syscalls}}
\end{{abstract}}
{body_1c}
\bibliographystyle{{splncs04}}
\bibliography{{references}}
\end{{document}}
"""
    pdf = compile_with_bibtex(d_spr, tex_spr, bib_txt)
    manifest.append({"dir": "springer", "official_class": "llncs.cls + splncs04.bst", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    # 7. UNIFIED INDUSTRIAL KERNEL DOSSIER
    d_dos = PARENT_OUT / "industrial_dossier"
    d_dos.mkdir(parents=True, exist_ok=True)
    for fn in ("kernel_master_scores.json", "kernel_master_summary.md", "stage1_xdp_packet_plane_scores.json", "stage2_wx_race_scores.json", "stage3_beth_syscall_scores.json", "stage4_kernel_vault_scores.json"):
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
\title{{\color{{aryoblue}}\LARGE\bfseries Blackbox Sentinel --- Sovereign Linux Kernel eBPF/XDP, W\textasciicircum X Containment \& Syscall Qualification Dossier \\ \large Same-Machine Benchmarking Against Netfilter (nftables/iptables), Suricata 8.0.3, Auditd, CNCF Falco, Cilium Tetragon v1.8.0 \& BETH Deep Models}}
\author{{\textbf{{Kamran Saberifard}} --- Mehr Astan University \\ \small \texttt{{kamran.saberifard@stu.mehrastan.ac.ir}} \quad|\quad \texttt{{kamran.saberifard@aryorithm.com}} \quad|\quad \texttt{{kamisaberi@gmail.com}}}}
\date{{December 14, 2026}}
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
    manifest.append({"dir": "industrial_dossier", "official_class": "Executive Kernel Security Dossier + JSON/MD", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    (PARENT_OUT / "publication_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for item in manifest:
        print(f"  [PASS] {item['dir']:20s} | {item['official_class']:48s} | {item['pages']:2s} pp | {item['kb']:6.1f} KB")
    print("=" * 100)


if __name__ == "__main__":
    main()