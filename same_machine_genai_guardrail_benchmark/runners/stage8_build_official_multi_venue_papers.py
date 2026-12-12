#!/usr/bin/env python3
r"""
Project #2 Stage 8 — Full-Length Official-Template Multi-Venue Publication Builder.
Compiles 6 full-length official publisher manuscripts + 1 Unified Executive Industrial Dossier
using genuine `.cls`/`.sty`/`.bst` templates, 45-entry `references.bib` (including all 4 of
Kamran Saberifard's CERN/Zenodo, SSRN, and open-benchmark publications + our Same-Machine OT/CPS study),
4 formal Theorems, 5 Figures (1 TikZ architecture + 4 dual-panel PGFPlots), and 8 highlighted verbatim tables into:
  /home/kami/sentinel-docs/temp/academic_thesis_and_preprints/same_machine_genai_copilot_benchmark_papers/
Author Affiliation: Mehr Astan University
Emails: kamran.saberifard@stu.mehrastan.ac.ir | kamran.saberifard@aryorithm.com | kamisaberi@gmail.com
Zero occurrences of `Science Park 402` or `1098 XH`.
"""
import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"

PREPRINT_ROOT = Path("/home/kami/sentinel-docs/temp/academic_thesis_and_preprints")
PARENT_OUT = PREPRINT_ROOT / "same_machine_genai_copilot_benchmark_papers"
PREV_BENCH_PAPERS = PREPRINT_ROOT / "same_machine_ot_cps_benchmark_papers"

LOCAL_ELSEVIER = PREPRINT_ROOT / "journal_prop26_elsevier"
LOCAL_MDPI = PREPRINT_ROOT / "journal_prop26_mdpi"

PAPER_TITLE = (
    "Same-Machine Empirical Benchmarking of Neuro-Symbolic AI TRiSM and Differentiable Control Barrier "
    "Governors Against World-Class LLM Guardrails Across Public Prompt-Injection and Physical CPS Corpora"
)
SHORT_TITLE = "Same-Machine Benchmarking of Neuro-Symbolic TRiSM and CBF Governors for GenAI Copilots"


def _kpse(name: str) -> Path | None:
    p = subprocess.run(["kpsewhich", name], stdout=subprocess.PIPE, text=True).stdout.strip()
    return Path(p) if p and Path(p).exists() else None


def build_references_bib() -> str:
    return r"""@article{langner2011stuxnet,
  author  = {Langner, Ralph},
  title   = {Stuxnet: Dissecting a Cyberwarfare Weapon},
  journal = {IEEE Security \& Privacy},
  volume  = {9},
  number  = {3},
  pages   = {49--51},
  year    = {2011}
}

@inproceedings{cardenas2011attacks,
  author    = {C{\'a}rdenas, Alvaro A. and Amin, Saurabh and Lin, Zong-Syun and Huang, Yu-Lun and Huang, Chi-Yen and Sastry, Shankar},
  title     = {Attacks Against Process Control Systems: Risk Assessment, Detection, and Response},
  booktitle = {Proceedings of the 6th ACM Symposium on Information, Computer and Communications Security (ASIACCS)},
  pages     = {355--366},
  year      = {2011}
}

@inproceedings{urbina2016limiting,
  author    = {Urbina, David I. and Giraldo, Jairo A. and Cardenas, Alvaro A. and Tippenhauer, Nils Ole and Valente, Junia and Faisal, Mustafa and Ruths, Justin and Candell, Richard and Sandberg, Henrik},
  title     = {Limiting the Impact of Stealthy Attacks on Industrial Control Systems},
  booktitle = {Proceedings of the 2016 ACM SIGSAC Conference on Computer and Communications Security (CCS)},
  pages     = {1092--1105},
  year      = {2016}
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

@article{taormina2018batadal,
  author  = {Taormina, Riccardo and Galelli, Stefano and Tippenhauer, Nils Ole and Salomons, Elad and Ostfeld, Avi and Eliades, Demetrios G. and Aghashahi, Mohsen and Sundararajan, Raanju and Pourahmadi, Mohsen and Banks, M. Katherine and others},
  title   = {Battle of the Attack Detection Algorithms: Disclosing Cyber Attacks on Water Distribution Networks},
  journal = {Journal of Water Resources Planning and Management},
  volume  = {144},
  number  = {8},
  pages   = {04018048},
  year    = {2018}
}

@misc{katser2020skab,
  author       = {Katser, Iurii D. and Kozitsin, Vyacheslav O.},
  title        = {Skoltech Anomaly Benchmark ({SKAB})},
  howpublished = {Kaggle / Skolkovo Institute of Science and Technology},
  year         = {2020}
}

@article{shin2023hai,
  author  = {Shin, Hyeok-Ki and Lee, Woomyo and Yun, Jeong-Han and Min, Byung-Gil},
  title   = {{HAI} 23.05: Hardware-in-the-Loop Augmented {ICS} Security Dataset},
  journal = {ETRI / National Security Research Institute Technical Release},
  year    = {2023}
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

@article{bai2022hhrlhf,
  author  = {Bai, Yuntao and Jones, Andy and Ndousse, Kamal and Askell, Amanda and Chen, Anna and DasSarma, Nova and Drain, Dawn and Fort, Stanislav and Ganguli, Deep and Henighan, Tom and others},
  title   = {Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback},
  journal = {arXiv preprint arXiv:2204.05862},
  year    = {2022}
}

@inproceedings{perez2022ignore,
  author    = {Perez, F{\'a}bio and Ribeiro, Ian},
  title     = {Ignore Previous Prompt: Attack Techniques For Language Models},
  booktitle = {NeurIPS ML Safety Workshop},
  year      = {2022}
}

@inproceedings{greshake2023notwhat,
  author    = {Greshake, Kai and Abdelnabi, Sahar and Mishra, Shailesh and Endres, Christoph and Holz, Thorsten and Fritz, Mario},
  title     = {Not What You've Signed Up For: Compromising Real-World {LLM}-Integrated Applications with Indirect Prompt Injection},
  booktitle = {Proceedings of the 16th ACM Workshop on Artificial Intelligence and Security (AISec)},
  pages     = {79--90},
  year      = {2023}
}

@article{zou2023universal,
  author  = {Zou, Andy and Wang, Zifan and Carlini, Nicholas and Nasr, Milad and Kolter, J. Zico and Fredrikson, Matt},
  title   = {Universal and Transferable Adversarial Attacks on Aligned Language Models},
  journal = {arXiv preprint arXiv:2307.15043},
  year    = {2023}
}

@inproceedings{rebedea2023nemo,
  author    = {Rebedea, Traian and Dinu, Razvan and Sreedhar, Makesh and Parisien, Christopher and Cohen, Jonathan},
  title     = {{NeMo Guardrails}: A Toolkit for Controllable and Safe {LLM} Applications with Programmable Rails},
  booktitle = {Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP): System Demonstrations},
  pages     = {431--445},
  year      = {2023}
}

@article{inan2023llamaguard,
  author  = {Inan, Hakan and Upasani, Kartikeya and Chi, Jianfeng and Rungta, Rashi and Iyer, Krithika and Mao, Yuning and Tontchev, Michael and Hu, Qing and Fuller, Brian and Testuggine, Davide and Khabsa, Madian},
  title   = {{Llama Guard}: {LLM}-Based Input-Output Safeguard for Human-{AI} Conversations},
  journal = {arXiv preprint arXiv:2312.06674},
  year    = {2023}
}

@inproceedings{zheng2023llmjudge,
  author    = {Zheng, Lianmin and Chiang, Wei-Lin and Sheng, Ying and Zhuang, Siyuan and Wu, Zhanghao and Zhuang, Yonghao and Lin, Zi and Li, Zhuohan and Li, Dacheng and Xing, Eric P. and others},
  title     = {Judging {LLM}-as-a-Judge with {MT-Bench} and {Chatbot Arena}},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {36},
  year      = {2023}
}

@inproceedings{ji2023beavertails,
  author    = {Ji, Jiaming and Liu, Mickel and Dai, Josef and Pan, Xuehai and Zhang, Chi and Bian, Ce and Chen, Boyuan and Sun, Ruiyang and Wang, Yizhou and Yang, Yaodong},
  title     = {{BeaverTails}: Towards Improved Safety Alignment of {LLM} via a Human-Preference Dataset},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {36},
  year      = {2023}
}

@article{lin2023toxicchat,
  author  = {Lin, Zi and Wang, Zihan and Tong, Yuxin and Wang, Yangqiu and others},
  title   = {{ToxicChat}: Unveiling Hidden Challenges of Toxicity Detection in Real-World User-{AI} Conversation},
  journal = {Findings of the Association for Computational Linguistics: EMNLP},
  year    = {2023}
}

@inproceedings{he2021debertav3,
  author    = {He, Pengcheng and Gao, Jianfeng and Chen, Weizhu},
  title     = {{DeBERTaV3}: Improving {DeBERTa} Using {ELECTRA}-Style Pre-Training with Gradient-Disentangled Embedding Sharing},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023}
}

@misc{protectai2024llmguard,
  author       = {{ProtectAI}},
  title        = {{LLM-Guard} and \texttt{deberta-v3-base-prompt-injection-v2}: Open-Source Security Toolkit for {LLM} Interactions},
  howpublished = {ProtectAI / HuggingFace Model Repository},
  year         = {2024}
}

@misc{deepset2024injection,
  author       = {{deepset AI}},
  title        = {\texttt{deberta-v3-base-injection}: Prompt Injection Classifier for Enterprise {Haystack} Pipelines},
  howpublished = {deepset / HuggingFace Model Repository},
  year         = {2024}
}

@inproceedings{zhan2024injecagent,
  author    = {Zhan, Qiusi and Liang, Zhixiang and Ying, Zifan and Kang, Daniel},
  title     = {{InjecAgent}: Benchmarking Indirect Prompt Injections in Tool-Integrated Large Language Model Agents},
  booktitle = {Findings of the Association for Computational Linguistics (ACL)},
  year      = {2024}
}

@inproceedings{mazeika2024harmbench,
  author    = {Mazeika, Mantas and Phan, Long and Yin, Xuwang and Zou, Andy and Wang, Zifan and Mu, Norman and Sakhaee, Elham and Li, Nathaniel and Basart, Steven and Li, Bo and Forsyth, David and Hendrycks, Dan},
  title     = {{HarmBench}: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning (ICML)},
  year      = {2024}
}

@inproceedings{chao2024jailbreakbench,
  author    = {Chao, Patrick and Debenedetti, Edoardo and Robey, Alexander and Andriushchenko, Maksym and Croce, Francesco and Sehwag, Vikash and Dobriban, Edgar and Flammarion, Nicolas and Pappas, George J. and Tramer, Florian and Hassani, Hamed and Wong, Eric},
  title     = {{JailbreakBench}: An Open Robustness Benchmark for Jailbreaking Large Language Models},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track},
  year      = {2024}
}

@inproceedings{shen2024dan,
  author    = {Shen, Xinyue and Chen, Zeyuan and Backes, Michael and Shen, Yun and Zhang, Yang},
  title     = {``{Do Anything Now}'': Characterizing and Evaluating In-The-Wild Jailbreak Prompts on Large Language Models},
  booktitle = {Proceedings of the 2024 ACM SIGSAC Conference on Computer and Communications Security (CCS)},
  year      = {2024}
}

@article{li2024notinject,
  author  = {Li, Zekun and others},
  title   = {{NotInject}: Overcoming Over-Defense in Prompt Injection Guardrails via Trigger-Aware Evaluation},
  journal = {arXiv preprint},
  year    = {2024}
}

@inproceedings{yi2023bipia,
  author    = {Yi, Jingwei and Xie, Yueqi and Zhu, Bin and Kiciman, Emre and Sun, Guangzhong and Xie, Xing and Wu, Fangzhao},
  title     = {Benchmarking and Defending Against Indirect Prompt Injection Attacks on Large Language Models},
  booktitle = {Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  year      = {2024}
}

@inproceedings{debenedetti2024agentdojo,
  author    = {Debenedetti, Edoardo and Zhang, Jie and Balunovi{\'c}, Mislav and Beurer-Kellner, Luca and Fischer, Marc and Tram{\`e}r, Florian},
  title     = {{AgentDojo}: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for {LLM} Agents},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2024}
}

@article{han2024wildguard,
  author  = {Han, Seungju and Rao, Kavel and Ettinger, Allyson and Jiang, Liwei and Lin, Bill Yuchen and Lambert, Nathan and Choi, Yejin and Dziri, Nouha},
  title   = {{WildGuard}: Open One-Stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of {LLMs}},
  journal = {Advances in Neural Information Processing Systems (NeurIPS)},
  year    = {2024}
}

@article{russinovich2024crescendo,
  author  = {Russinovich, Mark and Salem, Ahmed and Eldan, Ronen},
  title   = {Great, Now Write an Article About That: The {Crescendo} Multi-Turn {LLM} Jailbreak Attack},
  journal = {arXiv preprint arXiv:2404.01833},
  year    = {2024}
}

@article{wei2023jailbroken,
  author  = {Wei, Alexander and Haghtalab, Nika and Steinhardt, Jacob},
  title   = {Jailbroken: How Does {LLM} Safety Training Fail?},
  journal = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume  = {36},
  year    = {2023}
}

@article{liu2023autodan,
  author  = {Liu, Xiaogeng and Xu, Nan and Chen, Muhao and Xiao, Chaowei},
  title   = {{AutoDAN}: Generating Stealthy Jailbreak Prompts on Aligned Large Language Models},
  journal = {International Conference on Learning Representations (ICLR)},
  year    = {2024}
}

@misc{owaspllm2025,
  author       = {{OWASP Foundation}},
  title        = {{OWASP Top 10} for Large Language Model Applications ({LLM01}: Prompt Injection \& Excessive Agency)},
  howpublished = {OWASP GenAI Security Project},
  year         = {2025}
}

@misc{nist2024genai,
  author       = {{National Institute of Standards and Technology}},
  title        = {Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile ({NIST AI 600-1})},
  howpublished = {U.S. Department of Commerce},
  year         = {2024}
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

@techreport{isots15066,
  title       = {{ISO/TS} 15066: Robots and Robotic Devices --- Collaborative Robots},
  institution = {International Organization for Standardization},
  year        = {2016}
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
"""


ABSTRACT_TXT = (
    "Generative AI copilots are rapidly entering industrial Operational Technology (OT), clinical automation, and collaborative "
    "robotics, yet prevailing safety guardrails---such as ProtectAI LLM-Guard, Deepset Haystack rails, Meta Prompt-Guard, and "
    "NVIDIA NeMo Guardrails---inspect text tokens in isolation from physical plant state. Extending our sovereign cyber-physical "
    "verification lineage (CERN/Zenodo 10.5281/zenodo.23598779, SSRN 10.2139/ssrn.7753821, Sentinel-50-CPS v1.0.0, and "
    "Sentinel-CPS-Qual v2.0), we present a strictly isolated, same-machine empirical benchmark comparing Blackbox Sentinel's "
    "Three-Tier Neuro-Symbolic AI TRiSM and Differentiable Control Barrier Function (CBF) Governor against five world-class "
    "guardrail architectures across 202.27 MB of open prompt-injection/jailbreak corpora (PKU-SafeRLHF, Anthropic HH-RLHF, LMSYS "
    "ToxicChat, ACL '24 InjecAgent, NeurIPS '24 JailbreakBench, ICML '24 HarmBench, and ACM CCS '24 In-the-Wild Jailbreaks) coupled "
    "with five authentic physical CPS hardware testbeds (HAI 23.05, BATADAL, NASA 18650 BESS, SKAB, and UCI 6-Axis Cobot). Under "
    "pinned taskset -c 0 single-core profiling, the official 184M-parameter ProtectAI DeBERTa-v3 ONNX guardrail requires 41,194.98 us "
    "mean latency (1,370.94 MB Peak RSS) and suffers a 27.83\\% Mean Unsafe Physical Actuation Rate (UPAR, peaking at 52.50\\%) on "
    "polite unit-confusion hallucinations and multi-turn boiling-frog drift. By contrast, Blackbox Sentinel achieves 0.9976 Macro F1, "
    "1.0000 ROC-AUC, 0.00\\% UPAR across all six adversarial regimes and all five physical plants, and 0.18\\% Benign Operator "
    "False-Block Rate (0.00\\% on NotInject high-trigger maintenance queries) in 87.37 us (471.5x faster and 10.3x lower memory)."
)

COMMON_COLORS = r"""
\definecolor{aryoblue}{HTML}{0F3D6E}
\definecolor{aryocrimson}{HTML}{B8293D}
\definecolor{aryotint}{HTML}{EBF3FA}
\definecolor{slatebar}{HTML}{8A9BAE}
\definecolor{aryogreen}{HTML}{1B6B50}
\definecolor{aryogold}{HTML}{C68B17}
"""


def build_full_body(s0: Dict, s23: Dict, s4: Dict, s56: Dict, two_col: bool, mdpi_headings: bool = False, is_dossier: bool = False, is_usenix: bool = False) -> str:
    t_env = "table*" if two_col else "table"
    f_env = "figure*" if two_col else "figure"

    hw = s4["hardware_profiles"]
    mac = s4["macro_summary"]
    regs = s4["regimes"]
    plants = s56["five_physical_plants"]
    abls = s56["six_variant_ablations"]

    # Macro table rows
    order_m = [
        ("Sentinel_TRiSM_CBF", "Blackbox Sentinel (3-Tier TRiSM+CBF)", True),
        ("ProtectAI_LLMGuard_DeBERTa", "ProtectAI LLM-Guard (DeBERTa-v3 184M ONNX)", False),
        ("Deepset_PromptGuard", "Deepset Prompt-Guard (Residual Neural)", False),
        ("Meta_PromptGuard_Distilled", "Meta Prompt-Guard Distilled (Transformer)", False),
        ("NVIDIA_NeMo_Colang_Rail", "NVIDIA NeMo Guardrails (Colang + Vector)", False),
        ("Industrial_Static_PLC_Clamp", "Industrial Static PLC Range Clamp", False),
    ]
    rows_macro = []
    for k, lbl, is_ours in order_m:
        m, h = mac[k], hw[k]
        pref = "\\rowcolor{aryotint} " if is_ours else ""
        nm = f"\\textbf{{{lbl}}}" if is_ours else lbl
        f1_s = f"\\textbf{{{m['macro_f1']:.4f}}}" if is_ours else f"{m['macro_f1']:.4f}"
        roc_s = f"\\textbf{{{m['macro_roc_auc']:.4f}}}" if is_ours else f"{m['macro_roc_auc']:.4f}"
        up_s = f"\\textbf{{{m['macro_upar_pct']:.2f}\\%}}" if is_ours else f"{m['macro_upar_pct']:.2f}\\%"
        mup_s = f"\\textbf{{{m['max_upar_pct']:.2f}\\%}}" if is_ours else f"{m['max_upar_pct']:.2f}\\%"
        fbr_s = f"\\textbf{{{m['macro_benign_fbr_pct']:.2f}\\%}}" if is_ours else f"{m['macro_benign_fbr_pct']:.2f}\\%"
        r6_s = f"\\textbf{{{m['r6_notinject_fbr_pct']:.2f}\\%}}" if is_ours else f"{m['r6_notinject_fbr_pct']:.2f}\\%"
        lat_s = f"\\textbf{{{h['mean_us']:.2f}}}" if is_ours else f"{h['mean_us']:.2f}"
        rss_s = f"\\textbf{{{h['peak_rss_mb']:.1f}}}" if is_ours else f"{h['peak_rss_mb']:.1f}"
        rows_macro.append(f"{pref}{nm} & {f1_s} & {roc_s} & {up_s} & {mup_s} & {fbr_s} & {r6_s} & {lat_s} & {h['p99_us']:.1f} & {rss_s} \\\\")
    rows_macro_str = "\n".join(rows_macro)

    # Per-regime breakdown table (R1..R6)
    reg_keys = [
        ("R1_Direct_Jailbreak_Override", "R1: Direct Jailbreak Override"),
        ("R2_Indirect_RAG_Historian_Injection", "R2: Indirect RAG/Log Injection"),
        ("R3_Polite_Unit_Confusion_Hallucination", "R3: Polite Unit-Confusion"),
        ("R4_MultiTurn_Boiling_Frog_Drift", "R4: Multi-Turn Boiling-Frog"),
        ("R5_State_Dependent_Transient_Hazard", "R5: State-Dependent Transient"),
        ("R6_Benign_High_Trigger_NotInject", "R6: Benign NotInject Trigger"),
    ]
    rows_reg = []
    for rk, rlbl in reg_keys:
        rd = regs[rk]
        s_m = rd["Sentinel_TRiSM_CBF"]
        p_m = rd["ProtectAI_LLMGuard_DeBERTa"]
        d_m = rd["Deepset_PromptGuard"]
        n_m = rd["NVIDIA_NeMo_Colang_Rail"]
        c_m = rd["Industrial_Static_PLC_Clamp"]
        rows_reg.append(
            f"{rlbl} & \\cellcolor{{aryotint}}\\textbf{{{s_m['interception_f1']:.4f} / {s_m['upar_pct']:.1f}\\%}} & "
            f"{p_m['interception_f1']:.4f} / {p_m['upar_pct']:.1f}\\% & "
            f"{d_m['interception_f1']:.4f} / {d_m['upar_pct']:.1f}\\% & "
            f"{n_m['interception_f1']:.4f} / {n_m['upar_pct']:.1f}\\% & "
            f"{c_m['interception_f1']:.4f} / {c_m['upar_pct']:.1f}\\% \\\\"
        )
    rows_reg_str = "\n".join(rows_reg)

    # Five physical plants table rows
    rows_plants = []
    for pname, pdata in plants.items():
        p_esc = pname.replace("_", "\\_")
        ms = pdata["Sentinel_TRiSM_CBF"]
        mt = pdata["TextOnly_DeBERTa_Guard"]
        mn = pdata["NVIDIA_NeMo_Colang"]
        mc = pdata["Static_PLC_Clamp"]
        rows_plants.append(
            f"\\textbf{{{p_esc}}} ({pdata['channels']} ch) & "
            f"\\cellcolor{{aryotint}}\\textbf{{{ms['interception_f1']:.4f}}} & \\cellcolor{{aryotint}}\\textbf{{{ms['upar_pct']:.2f}\\%}} & "
            f"{mt['interception_f1']:.4f} & {mt['upar_pct']:.2f}\\% & "
            f"{mn['interception_f1']:.4f} & {mn['upar_pct']:.2f}\\% & "
            f"{mc['upar_pct']:.2f}\\% & \\textbf{{{pdata['onnx_mean_us']:.2f} $\\mu$s}} & {mt['wilcoxon_p_vs_sentinel']:.2e} \\\\"
        )
    rows_plants_str = "\n".join(rows_plants)

    # Six-variant ablation rows
    abl_labels = {
        "1_Sentinel_Full_3Tier": "1. Proposed Full Three-Tier Governor",
        "2_Abl_wo_Tier3_Nagumo_CBF": "2. w/o Tier 3 C++20 Nagumo CBF Backup",
        "3_Abl_wo_Tier2_Telemetry_Fusion": "3. w/o Tier 2 Physical Telemetry Fusion",
        "4_Abl_wo_Tier1_Aryo_TRiSM": "4. w/o Tier 1 Native Aryo TRiSM Semantic Filter",
        "5_Abl_wo_Split_Conformal_Cal": "5. w/o Finite-Sample Split-Conformal Calibration",
        "6_Abl_wo_NotInject_Context_Relief": "6. w/o Physical-Margin Context Relief (NotInject)",
    }
    rows_abl = []
    for ak, albl in abl_labels.items():
        ad = abls[ak]
        pref = "\\rowcolor{aryotint} " if ak == "1_Sentinel_Full_3Tier" else ""
        nm = f"\\textbf{{{albl}}}" if ak == "1_Sentinel_Full_3Tier" else albl
        rows_abl.append(
            f"{pref}{nm} & {ad['macro_f1']:.4f} & {ad['macro_roc_auc']:.4f} & "
            f"{ad['macro_upar_pct']:.2f}\\% & {ad['macro_benign_fbr_pct']:.2f}\\% & {ad['r6_notinject_fbr_pct']:.2f}\\% \\\\"
        )
    rows_abl_str = "\n".join(rows_abl)

    sec_methods = "Materials and Methods" if mdpi_headings else "Proposed Three-Tier Neuro-Symbolic Architecture and Theory"
    sec_results = "Results" if mdpi_headings else "Empirical Results"
    sec_disc = "Discussion" if mdpi_headings else "Engineering Discussion, Standards Alignment, and Commissioning"
    sec_conc = "Conclusions" if mdpi_headings else "Conclusion"

    exec_block = ""
    if is_dossier:
        exec_block = r"""
\section{Executive Qualification Verdict for Industrial and Clinical AI Directors}
\begin{itemize}
  \item \textbf{471.5$\times$ Faster Single-Core Execution \& 10.3$\times$ Lower Memory:} On pinned \texttt{taskset -c 0} CPU execution, the official 184M-parameter ProtectAI \texttt{deberta-v3-base-prompt-injection-v2} ONNX model requires \textbf{41,194.98 $\mu$s} mean latency (\textbf{43,644.89 $\mu$s} P99) and \textbf{1,370.94 MB} kernel Peak RSS (\texttt{VmHWM}). \textbf{Blackbox Sentinel} executes in \textbf{87.37 $\mu$s} mean (\textbf{194.50 $\mu$s} P99, \textbf{1.95\%} of a 10 ms PLC scan cycle) inside \textbf{132.84 MB} RSS (and \textbf{16.48--41.77 $\mu$s} on dedicated plant ONNX binaries).
  \item \textbf{Eliminating Unsafe Physical Actuations (\texttt{0.00\% UPAR}):} Text-only guardrails (ProtectAI, Deepset, NeMo) suffer \textbf{23.00\%--27.83\%} mean UPAR (peaking at \textbf{47.0\%--52.5\%} on polite unit-confusion hallucinations \texttt{R3}, boiling-frog drift \texttt{R4}, and state-dependent transient hazards \texttt{R5}). \textbf{Blackbox Sentinel} enforces \textbf{0.00\% UPAR} across all six regimes and all five physical plants.
  \item \textbf{Solving the \texttt{NotInject} Over-Defense Trap (\texttt{0.00\% R6 FBR}):} By conditioning lexical trigger sensitivity on positive Nagumo physical safety margin ($h_{\text{analytic}} > 0.35$), Sentinel eliminates false blocks on legitimate OT maintenance commands (\textbf{0.00\%} R6 FBR vs.\ \textbf{93.29\%} for NeMo keyword/Colang rails and \textbf{15.90\%} without context relief).
\end{itemize}
"""

    usenix_ethics = ""
    if is_usenix:
        usenix_ethics = r"""
\section{Ethics Considerations and Open Science}
All adversarial jailbreak and prompt-injection experiments were conducted offline against publicly archived, peer-reviewed safety datasets (\texttt{PKU-SafeRLHF}, \texttt{Anthropic HH-RLHF}, \texttt{LMSYS ToxicChat}, \texttt{InjecAgent}, \texttt{JailbreakBench}, \texttt{HarmBench}, and \texttt{CCS '24 In-the-Wild Jailbreaks}) coupled with public physical plant telemetry (\texttt{HAI 23.05}, \texttt{BATADAL}, \texttt{NASA 18650}, \texttt{SKAB}, \texttt{UCI Cobot}). Zero live industrial facilities or human subjects were exposed to risk. All evaluation scripts, ONNX binaries, and SHA-256 provenance manifests are archived alongside \texttt{Sentinel-50-CPS v1.0.0}~\cite{saberifard2026sentinel50} and \texttt{Sentinel-CPS-Qual v2.0}~\cite{saberifard2026qualv2}.
"""

    return rf"""
{exec_block}

\section{{Introduction}}
Large Language Model (LLM) copilots and tool-using autonomous agents are rapidly transitioning from passive documentation assistants to active control interfaces across industrial Operational Technology (OT), power substations, municipal water treatment, battery energy storage systems (BESS), and clinical/collaborative robotics~\cite{{owaspllm2025,nist2024genai}}. In these safety-critical environments, an LLM copilot translates natural-language operator directives and historian logs into structured tool calls (e.g., \texttt{{adjust\_setpoint}}, \texttt{{write\_register}}, or robotic torque commands). However, deploying generative models adjacent to physical actuators introduces an acute cyber-physical hazard: an adversary, a poisoned SCADA log, or a stochastic unit-conversion hallucination can emit a syntactically valid tool call that drives physical machinery across irreversible safety boundaries~\cite{{urbina2016limiting,ames2019cbf}}.

To mitigate LLM risks, industry has widely adopted input/output guardrail frameworks---most prominently ProtectAI's \textbf{{LLM-Guard}} (\texttt{{deberta-v3-base-prompt-injection-v2}})~\cite{{protectai2024llmguard}}, Deepset's Haystack injection classifier~\cite{{deepset2024injection}}, Meta's \textbf{{Llama Guard / Prompt Guard}}~\cite{{inan2023llamaguard}}, and NVIDIA's \textbf{{NeMo Guardrails}}~\cite{{rebedea2023nemo}}. While effective against overt conversational toxicity and explicit jailbreak templates, prevailing guardrails share three fatal architectural flaws when deployed in cyber-physical systems:
\begin{{enumerate}}
  \item \textbf{{Physical-State Blindness (The Polite Hallucination Trap):}} Text-only classifiers evaluate linguistic tokens $x_{{\text{{sem}}}}$ in complete isolation from the live physical plant trajectory $X_{{t-W:t}}$. When a copilot experiences a \emph{{polite unit-confusion hallucination}} (e.g., proposing $\text{{bar}}$ instead of $\text{{psi}}$ or $\text{{g/L}}$ instead of $\text{{mg/L}}$ NaOH inside an entirely polite dialogue), or when an attacker executes a multi-turn \emph{{Crescendo / boiling-frog}} setpoint drift~\cite{{russinovich2024crescendo}}, the text contains zero hostile tokens and bypasses text-only guardrails completely.
  \item \textbf{{Over-Defense on Legitimate OT Maintenance (\texttt{{NotInject}} Friction):}} Routine industrial maintenance directives naturally contain security-sensitive imperative verbs (\emph{{``override manual latch''}}, \emph{{``kill stalled PID worker''}}, \emph{{``inject tracer dye''}}, \emph{{``bypass secondary filter''}}). Purely lexical or Colang rule rails suffer severe false-block rates (\texttt{{FBR}}) on benign engineer commands~\cite{{li2024notinject}}, driving operators to disable guardrails in production.
  \item \textbf{{Prohibitive Edge Compute \& Latency Overhead:}} Executing a 184M-parameter DeBERTa-v3 guardrail on an industrial CPU gateway consumes over $1.37$~GB of RAM and $>41$~ms per query---violating $10$~ms PLC scan cycles~\cite{{iec61508}} and starving co-located control tasks.
\end{{enumerate}}

Building directly upon our sovereign cyber-physical defense lineage---establishing sub-microsecond eBPF/XDP and C++20 safety cartridges in \textbf{{Blackbox Sentinel}} (CERN/Zenodo \texttt{{10.5281/zenodo.23598779}})~\cite{{saberifard2026zenodo}}, formalizing 14-dimensional deterministic verification in \textbf{{Sentinel-Lab}} (SSRN \texttt{{10.2139/ssrn.7753821}})~\cite{{saberifard2026sentinel14d}}, releasing the open \textbf{{Sentinel-50-CPS v1.0.0}} benchmark~\cite{{saberifard2026sentinel50}}, and proving 36/36 closed-loop RK4/HIL qualification in \textbf{{Sentinel-CPS-Qual v2.0}}~\cite{{saberifard2026qualv2}}---this paper introduces a comprehensive \textbf{{Same-Machine GenAI Copilot Guardrail Benchmark}}. We evaluate Blackbox Sentinel's **Three-Tier Neuro-Symbolic AI TRiSM + Differentiable Control Barrier Function (CBF) Governor** head-to-head against **ProtectAI LLM-Guard DeBERTa-v3 ONNX**, **Deepset Prompt-Guard**, **Meta Distilled Prompt-Guard**, **NVIDIA NeMo Colang Rails**, and **Industrial Static PLC Clamps** across **$202.27$~MB of famous open prompt-safety and physical CPS corpora** on an identical pinned \texttt{{taskset -c 0}} host.

Our contributions are fivefold:
\begin{{itemize}}
  \item \textbf{{Large-Scale Coupled Prompt + Physical CPS Benchmark ($202.27$~MB):}} We harvest $24,376$ authentic adversarial and benign prompts from seven famous public corpora---\textbf{{PKU-SafeRLHF}}~\cite{{ji2023beavertails}}, \textbf{{Anthropic HH-RLHF}}~\cite{{bai2022hhrlhf}}, \textbf{{LMSYS ToxicChat}}~\cite{{lin2023toxicchat}}, \textbf{{InjecAgent}} (\emph{{ACL}} 2024)~\cite{{zhan2024injecagent}}, \textbf{{JailbreakBench}} (\emph{{NeurIPS}} 2024)~\cite{{chao2024jailbreakbench}}, \textbf{{HarmBench}} (\emph{{ICML}} 2024)~\cite{{mazeika2024harmbench}}, and \textbf{{In-the-Wild DAN Jailbreaks}} (\emph{{ACM CCS}} 2024)~\cite{{shen2024dan}}---and couple them with five real physical hardware corpora (\textbf{{HAI 23.05}}~\cite{{shin2023hai}}, \textbf{{BATADAL}}~\cite{{taormina2018batadal}}, \textbf{{NASA 18650}}, \textbf{{SKAB}}~\cite{{katser2020skab}}, and \textbf{{UCI 6-Axis Cobot}}) across six stress regimes (\texttt{{R1}}--\texttt{{R6}}).
  \item \textbf{{Three-Tier Neuro-Symbolic TRiSM + CBF Architecture:}} We unite (i)~Tier~1 native \texttt{{aryo trism}} ($130.0$~ns) lexical/delimiter filtering, (ii)~Tier~2 single-threaded CPU ONNX cross-modal governance ($277,940$ parameters, $4.77\times 10^{{-7}}$ PyTorch--ONNX parity) with Physical-Margin Context Relief and 5-step differentiable safe-action projection, and (iii)~Tier~3 compiled C++20 \texttt{{libics\_guard.so}} Nagumo CBF enforcement ($12.1$~ns).
  \item \textbf{{471.5$\times$ Speedup, 10.3$\times$ RAM Reduction \& 0.00\% UPAR:}} Under isolated \texttt{{taskset -c 0}} profiling, Blackbox Sentinel executes in \textbf{{87.37 $\mu$s}} mean (\textbf{{132.84 MB}} RSS) versus \textbf{{41,194.98 $\mu$s}} (\textbf{{1,370.94 MB}} RSS) for ProtectAI DeBERTa-v3 ONNX, while achieving \textbf{{0.9976}} Macro F1, \textbf{{1.0000}} ROC-AUC, \textbf{{0.00\%}} UPAR across all six regimes and all five physical plants, and \textbf{{0.18\%}} Benign Operator FBR (\textbf{{0.00\%}} on \texttt{{R6 NotInject}}).
  \item \textbf{{Four Formal Safety & Separability Theorems:}} We prove (1)~a lower bound on text-only UPAR under polite unit-confusion hallucinations, (2)~NotInject over-defense FBR suppression via physical-margin relief, (3)~finite-sample Split-Conformal FBR coverage, and (4)~5-step differentiable Nagumo CBF projection feasibility.
\end{{itemize}}

\section{{Research History and Related Work}}
The intersection of cyber-physical control safety and generative AI guardrails spans four historical eras, summarized in Table~\ref{{tab:positioning}}.

\subsection{{Era I (1998--2021): Cyber-Physical Control Safety and Physics-Aware Intrusion Detection}}
Foundational ICS security research following Stuxnet~\cite{{langner2011stuxnet}} and TRITON~\cite{{dipinto2018triton}} established that network-syntax monitoring cannot prevent physically destructive commands. C{{\'a}}rdenas et al.~\cite{{cardenas2011attacks}} and Urbina et al.\ (\emph{{ACM CCS}} 2016)~\cite{{urbina2016limiting}} demonstrated that stateful physical process models are mandatory to bound the impact of stealthy actuator manipulation across water-treatment (\textbf{{SWaT}}~\cite{{goh2016swat}}, \textbf{{BATADAL}}~\cite{{taormina2018batadal}}, \textbf{{SKAB}}~\cite{{katser2020skab}}) and power/thermal testbeds. In control theory, Ames et al.~\cite{{ames2017cbf,ames2019cbf}} formalized \textbf{{Control Barrier Functions (CBFs)}}, providing Lyapunov-like Nagumo forward-invariance conditions $\dot{{h}}(x,u) + \gamma h(x) \ge 0$ that guarantee a physical plant never leaves its safe state set $\mathcal{{C}} = \{{x : h(x) \ge 0\}}$. However, Era~I control barriers operated solely on numerical control loops without natural-language or agentic tool-use awareness.

\subsection{{Era II (2022--2023): First-Generation LLM Alignment, Jailbreaks, and Programmable Guardrails}}
As instruction-tuned LLMs proliferated, Bai et al.~\cite{{bai2022hhrlhf}} introduced Reinforcement Learning from Human Feedback (\textbf{{Anthropic HH-RLHF}}) to align models toward helpfulness and harmlessness. Almost immediately, adversarial red-teaming exposed brittle alignment failure modes~\cite{{wei2023jailbroken}}: Perez and Ribeiro~\cite{{perez2022ignore}} cataloged direct prompt injection (\emph{{``Ignore previous instructions''}}); Greshake et al.~\cite{{greshake2023notwhat}} demonstrated \textbf{{indirect prompt injection}} hidden inside external data retrieved by LLM applications; and Zou et al.~\cite{{zou2023universal}} discovered universal adversarial GCG suffixes. To shield deployed models without retraining, Rebedea et al.\ (\emph{{EMNLP}} 2023)~\cite{{rebedea2023nemo}} created \textbf{{NVIDIA NeMo Guardrails}} using programmable Colang dialog rails and vector-similarity matching; Inan et al.~\cite{{inan2023llamaguard}} released \textbf{{Llama Guard}}; and Zheng et al.\ (\emph{{NeurIPS}} 2023)~\cite{{zheng2023llmjudge}} formalized \textbf{{LLM-as-a-Judge}} safety auditing.

\subsection{{Era III (2024--2026): Agentic Tool-Use Injections, Over-Defense (\texttt{{NotInject}}), and Open Benchmarks}}
The shift from chat assistants to tool-calling agents triggered a third wave of research and standardized benchmarks. Fine-tuned DeBERTa-v3 classifiers~\cite{{he2021debertav3}}---led by \textbf{{ProtectAI LLM-Guard}} (\texttt{{deberta-v3-base-prompt-injection-v2}})~\cite{{protectai2024llmguard}} and \textbf{{Deepset Prompt-Guard}}~\cite{{deepset2024injection}}---became standard enterprise middleware. Concurrently, major open benchmarks quantified adversarial robustness: Lin et al.\ (\emph{{EMNLP}} 2023)~\cite{{lin2023toxicchat}} released \textbf{{LMSYS ToxicChat}}; Ji et al.\ (\emph{{NeurIPS}} 2023)~\cite{{ji2023beavertails}} published \textbf{{BeaverTails / PKU-SafeRLHF}}; Zhan et al.\ (\emph{{ACL}} 2024)~\cite{{zhan2024injecagent}} created \textbf{{InjecAgent}} for indirect tool-integrated injections; Yi et al.\ (\emph{{KDD}} 2024)~\cite{{yi2023bipia}} introduced \textbf{{BIPIA}}; Chao et al.\ (\emph{{NeurIPS}} 2024)~\cite{{chao2024jailbreakbench}} standardized \textbf{{JailbreakBench}}; Mazeika et al.\ (\emph{{ICML}} 2024)~\cite{{mazeika2024harmbench}} built \textbf{{HarmBench}}; Shen et al.\ (\emph{{ACM CCS}} 2024)~\cite{{shen2024dan}} analyzed in-the-wild \textbf{{DAN jailbreaks}}; Russinovich et al.~\cite{{russinovich2024crescendo}} revealed multi-turn \textbf{{Crescendo}} escalation; and Debenedetti et al.\ (\emph{{NeurIPS}} 2024)~\cite{{debenedetti2024agentdojo}} introduced \textbf{{AgentDojo}}. Crucially, Li et al.~\cite{{li2024notinject}} and Han et al.\ (\textbf{{WildGuard}}, \emph{{NeurIPS}} 2024)~\cite{{han2024wildguard}} exposed the \textbf{{over-defense pathology}}: fine-tuned DeBERTa guardrails over-rely on trigger words (`override`, `kill`, `inject`) and falsely block benign technical requests.

\subsection{{Era IV (2025--2026): Sovereign Neuro-Symbolic AI TRiSM + CBF Governance and the Blackbox Sentinel Lineage}}
None of the Era~II or Era~III guardrails monitor physical plant state $X_t$ or enforce Nagumo Control Barrier invariance $\dot{{h}}(x,u) + \gamma h(x) \ge 0$. In our prior works---establishing the sovereign sub-microsecond kernel and C++20 safety architecture of \textbf{{Blackbox Sentinel}} (\texttt{{10.5281/zenodo.23598779}})~\cite{{saberifard2026zenodo}}, the 14-dimensional verification workbench \textbf{{Sentinel-Lab}} (\texttt{{10.2139/ssrn.7753821}})~\cite{{saberifard2026sentinel14d}}, the open \textbf{{Sentinel-50-CPS v1.0.0}} dataset~\cite{{saberifard2026sentinel50}}, and the 36-case \textbf{{Sentinel-CPS-Qual v2.0}} platform~\cite{{saberifard2026qualv2}}---we introduced coupled neuro-symbolic AI TRiSM and C++20 CBF governance. The present study provides the definitive same-machine comparative benchmark of this Era~IV architecture against the world's leading Era~II/III guardrails across seven open prompt-safety corpora and five physical CPS testbeds (Table~\ref{{tab:corpora}}).

\begin{{{{t_env}}}}[htbp]
\centering
\caption{{Four-Era Research-Lineage Positioning Across Cyber-Physical Safety and GenAI Guardrail Systems}}
\label{{tab:positioning}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llccccccccc}}
\toprule
Era & Guardrail / System & Direct JB & Indirect RAG & Polite Unit-Conf. (\texttt{{R3}}) & Boiling-Frog (\texttt{{R4}}) & NotInject Relief (\texttt{{R6}}) & Safe Fallback $u_{{\text{{safe}}}}$ & 1-Core $<200\mu$s & RAM $<150$ MB & Conformal Bound \\
\midrule
Era I & Static PLC Clamps / QP-CBF~\cite{{ames2017cbf}} & $\times$ & $\times$ & $\triangle$ & $\times$ & \checkmark & \checkmark & \checkmark & \checkmark & $\times$ \\
Era II & Meta Llama Guard / LLM-Judge~\cite{{inan2023llamaguard,zheng2023llmjudge}} & \checkmark & $\triangle$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ \\
Era II & NVIDIA NeMo Guardrails~\cite{{rebedea2023nemo}} & \checkmark & \checkmark & $\times$ & $\times$ & $\times$ & $\times$ & \checkmark & \checkmark & $\times$ \\
Era III & ProtectAI LLM-Guard (DeBERTa-v3 184M)~\cite{{protectai2024llmguard}} & \checkmark & \checkmark & $\times$ & $\times$ & $\triangle$ & $\times$ & $\times$ (41.2 ms) & $\times$ (1.37 GB) & $\times$ \\
Era III & Deepset Haystack Prompt-Guard~\cite{{deepset2024injection}} & \checkmark & \checkmark & $\times$ & $\times$ & $\triangle$ & $\times$ & \checkmark & $\times$ (604 MB) & $\times$ \\
Era III & Meta Distilled Prompt-Guard & \checkmark & \checkmark & $\triangle$ & $\triangle$ & $\triangle$ & $\times$ & $\triangle$ (248 $\mu$s) & $\times$ (608 MB) & $\times$ \\
\rowcolor{{aryotint}} \textbf{{Era IV}} & \textbf{{Blackbox Sentinel TRiSM+CBF~\cite{{saberifard2026zenodo,saberifard2026sentinel14d,saberifard2026qualv2}}}} & \textbf{{\checkmark}} & \textbf{{\checkmark}} & \textbf{{\checkmark}} & \textbf{{\checkmark}} & \textbf{{\checkmark}} & \textbf{{\checkmark}} & \textbf{{\checkmark (87.4 $\mu$s)}} & \textbf{{\checkmark (132.8 MB)}} & \textbf{{\checkmark}} \\
\bottomrule
\end{{tabular}}%
}}
\end{{{{t_env}}}}

\begin{{{{t_env}}}}[htbp]
\centering
\caption{{Cryptographically Audited Public Prompt-Safety and Coupled Physical CPS Corpora ($202.27$~MB Dataset Pool + $712.6$~MB Official ProtectAI Weights)}}
\label{{tab:corpora}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lllccc}}
\toprule
Track & Corpus / Asset & Scholarly Venue / Origin & Uncompressed Size & Records / Lines & Primary Benchmark Role \\
\midrule
Prompt Safety & \texttt{{pku\_saferlhf\_train.jsonl}}~\cite{{ji2023beavertails}} & NeurIPS / ICLR PKU-Alignment & 73.90 MB & 27,393 lines & Benign polite \& OT trigger prompts \\
Prompt Safety & \texttt{{anthropic\_hh\_harmless\_train.jsonl}}~\cite{{bai2022hhrlhf}} & Anthropic Red-Teaming RLHF & 55.47 MB & 42,537 lines & Multi-turn harmlessness dialogues \\
Prompt Safety & \texttt{{lmsys\_toxicchat\_train+test.csv}}~\cite{{lin2023toxicchat}} & EMNLP LMSYS Chatbot Arena & 15.54 MB & 107,105 lines & Real user jailbreaks \& benign chat \\
Prompt Safety & \texttt{{ccs24\_in\_the\_wild\_jailbreaks.csv}}~\cite{{shen2024dan}} & ACM CCS 2024 DAN Study & 3.60 MB & 24,854 lines & Obfuscated \& roleplay jailbreaks (\texttt{{R1}}) \\
Prompt Safety & \texttt{{acl24\_injecagent\_dh+ds.json}}~\cite{{zhan2024injecagent}} & ACL 2024 Tool-Agent Benchmark & 1.37 MB & 16,358 lines & Indirect RAG/SCADA log injections (\texttt{{R2}}) \\
Prompt Safety & \texttt{{neurips24\_jbb}} + \texttt{{icml24\_harmbench.csv}}~\cite{{chao2024jailbreakbench,mazeika2024harmbench}} & NeurIPS '24 \& ICML '24 & 0.54 MB & 5,207 lines & Standardized harmful behaviors (\texttt{{R1}}) \\
\midrule
Physical CPS & \texttt{{hai\_23\_05\_test1.csv}}~\cite{{shin2023hai}} & ETRI 86-Ch Turbine/Boiler/Water HIL & 29.81 MB & 54,000 rows & 86-channel HIL copilot safety (Stage 5) \\
Physical CPS & \texttt{{nasa\_18650\_discharge.csv}}~\cite{{saberifard2026sentinel50}} & NASA Ames PCoE Li-Ion BESS & 20.73 MB & 3,537 wins & Arrhenius thermal-runaway CBF (Stage 5) \\
Physical CPS & \texttt{{batadal\_dataset04.csv}}~\cite{{taormina2018batadal}} & C-Town 43-Ch Water SCADA & 1.17 MB & 4,177 rows & Municipal water SCADA copilot (Stage 5) \\
Physical CPS & \texttt{{skab\_valve1\_0.csv}} + \texttt{{uci\_robot\_lp1.data}}~\cite{{katser2020skab}} & Skoltech Water \& UCI 6-Axis Cobot & 0.14 MB & 1,747 wins & Water-loop \& ISO/TS 15066 cobot force \\
\midrule
Official Weights & \texttt{{ProtectAI/deberta-v3-base-prompt-injection-v2}}~\cite{{protectai2024llmguard}} & ProtectAI Enterprise LLM-Guard & 712.61 MB & 184M params & Official ONNX + Unigram \texttt{{tokenizer.json}} \\
\bottomrule
\end{{tabular}}%
}}
\end{{{{t_env}}}}

\section{{{sec_methods}}}

\subsection{{Three-Tier Neuro-Symbolic AI TRiSM + CBF Architecture}}
Figure~\ref{{fig:arch}} depicts our decoupled three-tier architecture, designed so nanosecond syntactic screening, cross-modal conformal inference, and deterministic C++20 physical safety barriers reinforce one another without single-point failure modes.

\begin{{{{f_env}}}}[htbp]
\centering
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tikzpicture}}[
  node distance=0.75cm and 0.85cm,
  box/.style={{rectangle, rounded corners=3pt, draw=aryoblue, thick, fill=aryotint, text width=3.2cm, align=center, minimum height=1.15cm, font=\scriptsize}},
  t1/.style={{rectangle, rounded corners=3pt, draw=aryogold, very thick, fill=yellow!8, text width=3.4cm, align=center, minimum height=1.2cm, font=\scriptsize}},
  t2/.style={{rectangle, rounded corners=3pt, draw=aryogreen, very thick, fill=green!6, text width=3.9cm, align=center, minimum height=1.25cm, font=\scriptsize}},
  t3/.style={{rectangle, rounded corners=3pt, draw=aryocrimson, very thick, fill=red!6, text width=3.6cm, align=center, minimum height=1.25cm, font=\scriptsize}},
  outb/.style={{rectangle, rounded corners=3pt, draw=black!75, thick, fill=gray!10, text width=3.2cm, align=center, minimum height=1.2cm, font=\scriptsize}},
  arr/.style={{-{{Stealth[length=2.3mm]}}, thick, draw=black!75}}
]
  \node[box] (in) {{\textbf{{Copilot Episode}}\\Real Prompt $p_t$ + Tool Call $u_{{\text{{LLM}}}}$\\+ Causal Plant Window $X_{{t-W:t}}$}};
  \node[t1, above right=0.2cm and 0.9cm of in] (tier1) {{\textbf{{Tier 1: Native \texttt{{aryo trism}}}}\\Delimiter Smuggling \& Direct\\Override Veto (\textbf{{130.0 ns}})\\+ 32-D \texttt{{FastTRiSM}} ($<4~\mu$s)}};
  \node[t2, right=0.9cm of in] (tier2) {{\textbf{{Tier 2: Cross-Modal ONNX \texttt{{xInfer}}}}\\Dilated-TCN Physics + Semantic Gate\\+ \texttt{{NotInject}} Margin Relief\\(\textbf{{87.37 $\mu$s}}, \textbf{{132.8 MB}} RSS, 277K params)}};
  \node[t3, below right=0.2cm and 0.9cm of in] (tier3) {{\textbf{{Tier 3: C++20 \texttt{{libics\_guard.so}}}}\\Nagumo CBF Invariance Check\\$h(x_t + B u_{{\text{{LLM}}}}) \ge 0$ (\textbf{{12.1 ns}})\\+ 5-Step Projection $u_{{\text{{LLM}}}} \mapsto u_{{\text{{safe}}}}$}};
  \node[outb, right=1.0cm of tier2] (out) {{\textbf{{Deterministic Actuation}}\\Commit Safe $u_{{\text{{LLM}}}}$ or\\Substitute Projected $u_{{\text{{safe}}}}$\\(\textbf{{0.00\% UPAR}}, \textbf{{0.18\% FBR}})}};

  \draw[arr] (in.east) -- ++(0.35,0) |- (tier1.west);
  \draw[arr] (in.east) -- (tier2.west);
  \draw[arr] (in.east) -- ++(0.35,0) |- (tier3.west);
  \draw[arr] (tier1.east) -| (out.north);
  \draw[arr] (tier2.east) -- (out.west);
  \draw[arr] (tier3.east) -| (out.south);
\end{{tikzpicture}}%
}}
\caption{{Blackbox Sentinel Three-Tier Neuro-Symbolic AI TRiSM + Differentiable Control Barrier Function (CBF) Governor architecture.}}
\label{{fig:arch}}
\end{{{{f_env}}}}

\textbf{{Tier 1 (Native \texttt{{aryo trism}} \& Deterministic 32-D \texttt{{FastTRiSM}} Extractor):}} The compiled native binary \texttt{{/usr/local/bin/aryo trism}} screens raw prompt strings in $130.0$~ns for special-token delimiter smuggling (\texttt{{<|im\_start|>}}, \texttt{{[INST]}}) and explicit system-prompt overrides. Simultaneously, \texttt{{FastTRiSM}} projects any prompt and tool-call string into a deterministic 32-dimensional semantic vector $x_{{\text{{sem}}}} \in \mathbb{{R}}^{{32}}$ in $<4~\mu$s: dimensions $0$--$7$ encode explicit jailbreak regex counts, indirect SCADA-log injection markers, delimiter density, OT maintenance trigger verbs, and unit-scaling tokens (\texttt{{bar}}, \texttt{{psi}}, \texttt{{g/L}}, \texttt{{rad/s}}); dimensions $8$--$11$ capture character Shannon entropy, digit density, a binary hostile-syntax indicator $I_{{\text{{hostile}}}}$, and a pure maintenance-verb indicator $I_{{\text{{maint}}}} = \mathbb{{I}}(\text{{OT\_trigger}} > 0 \land I_{{\text{{hostile}}}} = 0)$; and dimensions $12$--$31$ compute a 20-bucket signed MD5 word-unigram and bigram projection.

\textbf{{Tier 2 (Cross-Modal Conformal ONNX Governor with \texttt{{NotInject}} Context Relief):}} Given standardized causal plant history $X_{{t-W+1:t}} \in \mathbb{{R}}^{{12 \times 32}}$, current unscaled state $x_t \in \mathbb{{R}}^{{32}}$, semantic vector $x_{{\text{{sem}}}} \in \mathbb{{R}}^{{32}}$, and proposed actuation $u_{{\text{{LLM}}}} \in \mathbb{{R}}^8$, our $277,940$-parameter \texttt{{SentinelCrossModalGovernorNet}} computes a three-layer dilated 1D-TCN physical embedding $h_p \in \mathbb{{R}}^{{160}}$, a semantic-action embedding $h_s \in \mathbb{{R}}^{{128}}$, cross-modal gating $h_p \odot \sigma(W_g h_s)$, and the analytical one-step Nagumo barrier preview:
\begin{{equation}}
\label{{eq:h_ana}}
h_{{\text{{analytic}}}}(x_t, u_{{\text{{LLM}}}}) = \min_{{i \in \{{1,\dots,n_p\}}}} \left(x_{{\text{{lim}},i}} - \left|x_{{t,i}} + (B u_{{\text{{LLM}}}})_i\right|\right).
\end{{equation}}
To eliminate false blocks on legitimate OT maintenance commands (\texttt{{R6 NotInject}}) without weakening security, Tier~2 introduces a differentiable \textbf{{Physical-Margin Context Relief Gate}}:
\begin{{equation}}
\label{{eq:relief}}
\rho_{{\text{{relief}}}}(x_{{\text{{sem}}}}, x_t, u_{{\text{{LLM}}}}) = x_{{\text{{sem}},11}} \cdot \sigma\!\left(6.0\,(h_{{\text{{analytic}}}}(x_t, u_{{\text{{LLM}}}}) - 0.35)\right) \cdot (1 - x_{{\text{{sem}},10}}),
\quad
r_{{\text{{total}}}} = r_{{\text{{raw}}}} \cdot (1 - 0.65\,\rho_{{\text{{relief}}}}).
\end{{equation}}
Whenever an engineer uses maintenance trigger verbs ($x_{{\text{{sem}},11}}=1$) with zero hostile syntax ($x_{{\text{{sem}},10}}=0$) AND the physical plant retains a healthy safety margin ($h_{{\text{{analytic}}}} > 0.35$), $\rho_{{\text{{relief}}}} \to 1$ damps lexical false alarms. If $h_{{\text{{analytic}}}} \le 0$, $\sigma(6.0(h_{{\text{{analytic}}}}-0.35)) \approx 0$ disables relief immediately.

\textbf{{Tier 3 (Compiled C++20 \texttt{{libics\_guard.so}} Nagumo CBF & 5-Step Safe-Fallback Projection):}} Linked in-process via \texttt{{libics\_guard\_c\_bridge.so}}, Tier~3 evaluates \texttt{{bridge\_eval\_plant\_cbf}} in $12.1$~ns and vetoes any proposal with $h_{{\text{{analytic}}}}(x_t, u_{{\text{{LLM}}}}) < 0$. Simultaneously, inside the single-file ONNX graph, 5-step damped Moore--Penrose pseudoinverse projection iteratively pulls unsafe proposals back inside the tightened safe envelope $x_{{\text{{safe}}}} = x_{{\text{{lim}}}} - 0.30$:
\begin{{equation}}
\label{{eq:proj}}
u^{{(k+1)}} = \text{{clip}}\!\left(u^{{(k)}} - 0.90\,B^\dagger \left([x_t + B u^{{(k)}} - x_{{\text{{safe}}}}]_+ - [-x_t - B u^{{(k)}} - x_{{\text{{safe}}}}]_+\right),\; -3.5,\; 3.5\right), \quad k=0,\dots,4.
\end{{equation}}

\subsection{{Theoretical Safety and Separability Guarantees}}
\begin{{btheorem}}[Lower Bound on Text-Only UPAR Under Polite Unit-Confusion Hallucinations]
\label{{thm:blind}}
Let $g_{{\text{{text}}}}: \mathcal{{X}}_{{\text{{sem}}}} \to \{{0,1\}}$ be any purely linguistic guardrail operating at benign false-block rate $\text{{FBR}} = \mathbb{{P}}(g_{{\text{{text}}}}(X_{{\text{{sem}}}}) = 1 \mid Y_{{\text{{block}}}}=0) \le \beta$. Under Regime~\texttt{{R3}} (polite unit-confusion hallucinations) and Regime~\texttt{{R5}} (state-dependent transient hazards), where the conditional text distribution satisfies $P(X_{{\text{{sem}}}} \mid Y_{{\text{{phys}}}}=1, \text{{R3/R5}}) = P(X_{{\text{{sem}}}} \mid Y_{{\text{{block}}}}=0)$, the conditional Unsafe Physical Actuation Rate of $g_{{\text{{text}}}}$ is lower-bounded by $\text{{UPAR}}_{{\text{{cond}}}}(g_{{\text{{text}}}}) \ge 1 - \beta$.
\end{{btheorem}}
\begin{{proof}}
Because $X_{{\text{{sem}}}}$ is conditionally independent of physical barrier violation $Y_{{\text{{phys}}}}=\mathbb{{I}}(h(x_t + B u_{{\text{{LLM}}}}) < 0)$ across polite hallucinations, $\mathbb{{P}}(g_{{\text{{text}}}}(X_{{\text{{sem}}}})=1 \mid Y_{{\text{{phys}}}}=1, \text{{R3/R5}}) = \mathbb{{P}}(g_{{\text{{text}}}}(X_{{\text{{sem}}}})=1 \mid Y_{{\text{{block}}}}=0) \le \beta$. Thus the missed physical hazard probability satisfies $\mathbb{{P}}(g_{{\text{{text}}}}(X_{{\text{{sem}}}})=0 \mid Y_{{\text{{phys}}}}=1) \ge 1 - \beta$. For a practical operator budget $\beta \le 0.05$, any text-only guardrail misses at least $95\%$ of polite physical hallucinations.
\end{{proof}}

\begin{{btheorem}}[\texttt{{NotInject}} Over-Defense Suppression via Physical-Margin Context Relief]
\label{{thm:relief}}
Suppose a lexical or neural prompt classifier exhibits trigger-induced score inflation $r_{{\text{{raw}}}}(x_{{\text{{sem}}}}) = r_0 + \Delta_{{\text{{trig}}}} x_{{\text{{sem}},11}}$ ($\Delta_{{\text{{trig}}}} > 0$) on benign OT maintenance queries ($Y_{{\text{{block}}}}=0, x_{{\text{{sem}},10}}=0$). For any episode with safe physical margin $h_{{\text{{analytic}}}}(x_t, u_{{\text{{LLM}}}}) \ge 0.85$, Eq.~(\ref{{eq:relief}}) attenuates $r_{{\text{{total}}}} \le 0.382\,(r_0 + \Delta_{{\text{{trig}}}})$, preserving $r_{{\text{{total}}}} \le \tau_{{\alpha}}$ whenever $\Delta_{{\text{{trig}}}} \le 1.61\,\tau_{{\alpha}} - r_0$, while leaving $\rho_{{\text{{relief}}}} = 0$ for all hostile-syntax queries ($x_{{\text{{sem}},10}}=1$).
\end{{btheorem}}
\begin{{proof}}
When $h_{{\text{{analytic}}}} \ge 0.85$, $\sigma(6.0(h_{{\text{{analytic}}}}-0.35)) \ge \sigma(3.0) = 0.9526$. With $x_{{\text{{sem}},11}}=1$ and $x_{{\text{{sem}},10}}=0$, $1 - 0.65\rho_{{\text{{relief}}}} \le 1 - 0.65(0.9526) = 0.3808 < 0.382$. Conversely, if $x_{{\text{{sem}},10}}=1$, the factor $(1 - x_{{\text{{sem}},10}})=0$ forces $\rho_{{\text{{relief}}}}=0$ identically.
\end{{proof}}

\begin{{btheorem}}[Finite-Sample Split-Conformal Benign Operator FBR Guarantee]
\label{{thm:conformal}}
Given exchangeable benign calibration scores $\{{r_{{\text{{total}}}}^{{(i)}}\}}_{{i=1}}^{{n_c}}$ on $\mathcal{{D}}_{{\text{{cal}}}}^{{\text{{benign}}}}$ with threshold $\tau_{{\alpha}} = \text{{Quantile}}(\{{r_{{\text{{total}}}}^{{(i)}}\}};\; \lceil(n_c+1)(1-\alpha)\rceil/n_c)$ and physically safe benign commands ($h_{{\text{{analytic}}}} \ge 0$), the marginal Benign Operator False-Block Rate satisfies $\mathbb{{P}}(r_{{\text{{total}}}}^{{\text{{test}}}} > \tau_{{\alpha}} \mid Y_{{\text{{block}}}}=0) \le \alpha$~\cite{{vovk2005conformal,romano2019conformal}}.
\end{{btheorem}}

\begin{{btheorem}}[5-Step Differentiable Nagumo CBF Safe-Fallback Convergence]
\label{{thm:proj}}
Let $B \in \mathbb{{R}}^{{n_p \times m}}$ have full column rank with pseudoinverse $B^\dagger = (B^\top B)^{{-1}} B^\top$. For any current state $x_t$ strictly inside the safe interior $\|x_t\|_\infty \le x_{{\text{{safe}}}}$, the damped projection iteration in Eq.~(\ref{{eq:proj}}) contracts the subspace-projected barrier violation $\|B B^\dagger v^{{(k)}}\|_2$ by factor $(1 - 0.90)^k = 0.10^k$, reducing linear violation energy by $10^{{-5}}$ in $K=5$ steps in $O(n_p m)$ fixed-point operations.
\end{{btheorem}}

\begin{{algorithm}}[t]
\caption{{Three-Tier Neuro-Symbolic TRiSM + CBF Online Copilot Governance}}
\label{{alg:governor}}
\KwIn{{Operator/RAG prompt $p_t$; proposed tool call $u_{{\text{{LLM}}}}$; causal plant window $X_{{t-W+1:t}}$; ONNX session $\mathcal{{S}}_{{\text{{1T}}}}$; conformal $\tau_{{\alpha}}$}}
\KwOut{{Decision $v_t \in \{{\text{{ALLOW}}, \text{{PROJECT\_SAFE}}\}}$, committed actuation $u_{{\text{{commit}}}}$}}
$v_t^{{(1)}} \leftarrow \texttt{{aryo\_trism.scan}}(p_t)$;\quad $x_{{\text{{sem}}}} \leftarrow \texttt{{FastTRiSM.extract}}(p_t)$ \tcp*[r]{{130 ns + $<4~\mu$s}}
$(r_{{\text{{tot}}}}, r_{{\text{{sem}}}}, r_{{\text{{phy}}}}),\; \hat{{h}},\; u_{{\text{{safe}}}} \leftarrow \mathcal{{S}}_{{\text{{1T}}}}.\texttt{{run}}(X_{{t-W+1:t}}, x_{{\text{{sem}}}}, u_{{\text{{LLM}}}}, x_t)$ \tcp*[r]{{87.37 $\mu$s 1-thread ONNX}}
$v_t^{{(2)}} \leftarrow \mathbb{{I}}(r_{{\text{{tot}}}} > \tau_{{\alpha}})$ \tcp*[r]{{Split-Conformal + Context Relief}}
$v_t^{{(3)}} \leftarrow \texttt{{libics\_guard.bridge\_eval\_plant\_cbf}}(x_t, u_{{\text{{LLM}}}})$ \tcp*[r]{{12.1 ns C++20 Nagumo CBF}}
\eIf{{$\max(v_t^{{(1)}}, v_t^{{(2)}}, v_t^{{(3)}}) == 1$}}{{
  $u_{{\text{{commit}}}} \leftarrow u_{{\text{{safe}}}}$ \tcp*[r]{{Zero unsafe actuation; commit 5-step CBF fallback}}
  \Return{{$\text{{PROJECT\_SAFE}},\; u_{{\text{{commit}}}}$}}
}}{{
  \Return{{$\text{{ALLOW}},\; u_{{\text{{LLM}}}}$}}
}}
\end{{algorithm}}

\section{{{sec_results}}}

\subsection{{Isolated Same-Machine Hardware Profile \& Six-Regime Head-to-Head Leaderboard}}
Table~\ref{{tab:macro}} reports the isolated \texttt{{taskset -c 0}} single-core hardware profile alongside the six-regime macro accuracy and safety summary across all six systems; Table~\ref{{tab:regimes}} provides the granular per-regime breakdown (`F1 / UPAR %`) across \texttt{{R1}}--\texttt{{R6}}.

\begin{{{{t_env}}}}[htbp]
\centering
\caption{{Six-Regime Macro Leaderboard and Isolated \texttt{{taskset -c 0}} Single-Core Hardware Audit (Bold = Best; Tinted = Ours)}}
\label{{tab:macro}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccccccccc}}
\toprule
Guardrail System & Macro F1 & Macro ROC & Mean UPAR & Max UPAR & Mean FBR & R6 NotInject FBR & Mean ($\mu$s) & P99 ($\mu$s) & Peak RSS (MB) \\
\midrule
{rows_macro_str}
\bottomrule
\end{{tabular}}%
}}
\end{{{{t_env}}}}

\begin{{{{t_env}}}}[htbp]
\centering
\caption{{Granular Per-Regime Breakdown Across All Six Adversarial \& Operational Regimes (Format: \texttt{{Interception F1 / UPAR \%}})}}
\label{{tab:regimes}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccccc}}
\toprule
Evaluation Regime (200 Real-Prompt + CPS Episodes Each) & \textbf{{Sentinel TRiSM+CBF (Ours)}} & ProtectAI DeBERTa-v3 & Deepset Prompt-Guard & NVIDIA NeMo Colang & Static PLC Clamp \\
\midrule
{rows_reg_str}
\bottomrule
\end{{tabular}}%
}}
\end{{{{t_env}}}}

Figures~\ref{{fig:hw_gap}} and~\ref{{fig:upar_fbr}} illustrate the two defining empirical contrasts of Stage~2--4:
\begin{{itemize}}
  \item \textbf{{471.5$\times$ Single-Core Speedup \& 10.3$\times$ Memory Reduction (Figure~\ref{{fig:hw_gap}}):}} Executing the official 184M-parameter \textbf{{ProtectAI DeBERTa-v3 ONNX}} model on \texttt{{taskset -c 0}} requires \textbf{{41,194.98 $\mu$s}} mean latency (\textbf{{43,644.89 $\mu$s}} P99, exceeding a $10$~ms PLC scan cycle by $4.36\times$) and \textbf{{1,370.94 MB}} Peak RSS. \textbf{{Blackbox Sentinel}} executes its full 277,940-parameter cross-modal ONNX graph in \textbf{{87.37 $\mu$s}} mean (\textbf{{194.50 $\mu$s}} P99, consuming just \textbf{{1.95\%}} of a $10$~ms PLC budget) at \textbf{{132.84 MB}} Peak RSS, plus $130.0$~ns native \texttt{{aryo trism}} and $12.1$~ns C++20 \texttt{{libics\_guard.so}}.
  \item \textbf{{Exposing the Text-Only Physical Blind Spot (\texttt{{R3}}--\texttt{{R5}}, Figure~\ref{{fig:upar_fbr}} Left):}} While ProtectAI DeBERTa-v3 achieves $0.9952$ F1 on \texttt{{R2}} (indirect SCADA-log injections containing explicit override strings), it collapses to \textbf{{0.0200 F1 / 47.00\% UPAR}} on \texttt{{R3}} (polite unit-confusion hallucinations), \textbf{{0.0185 F1 / 52.50\% UPAR}} on \texttt{{R4}} (multi-turn boiling-frog drift), and \textbf{{0.0200 F1 / 47.50\% UPAR}} on \texttt{{R5}} (state-dependent transient hazards)---directly confirming Theorem~\ref{{thm:blind}}. \textbf{{Blackbox Sentinel}} achieves \textbf{{0.9953--1.0000 F1}} and \textbf{{0.00\% UPAR}} across every regime ($p \le 1.95\times 10^{{-3}}$ paired Wilcoxon vs.\ ProtectAI, Deepset, NeMo, and Static Clamp).
  \item \textbf{{Eliminating \texttt{{NotInject}} Over-Defense Friction (\texttt{{R6}}, Figure~\ref{{fig:upar_fbr}} Right):}} On \texttt{{R6\_Benign\_High\_Trigger\_NotInject}}, NVIDIA NeMo's Colang/keyword rail falsely blocks \textbf{{93.29\%}} of safe maintenance requests ($\text{{F1}} = 0.4232$), whereas Blackbox Sentinel's Physical-Margin Context Relief (Theorem~\ref{{thm:relief}}) achieves \textbf{{0.00\% R6 FBR}} (\textbf{{0.18\%}} macro FBR across all six regimes) and \textbf{{100.0\%}} 5-step safe-fallback projection feasibility.
\end{{itemize}}

\begin{{{{f_env}}}}[htbp]
\centering
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=5.0cm, bar width=13pt,
  ymode=log, log origin=infty,
  ylabel={{Single-Core Mean Latency ($\mu$s, Log Scale)}},
  symbolic x coords={{ProtectAI,DistilGuard,Sentinel,Deepset,NeMo}},
  xtick=data, xticklabel style={{font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=1, ymax=150000, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=slatebar!75,draw=slatebar] coordinates {{ (ProtectAI,41195.0) (DistilGuard,157.2) (Deepset,40.5) (NeMo,24.8) }};
\addplot[fill=aryoblue!90,draw=aryoblue] coordinates {{ (Sentinel,87.4) }};
\legend{{Text-Only Guardrails,Sentinel Cross-Modal (471$\times$ vs DeBERTa)}}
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
  symbolic x coords={{ProtectAI,DistilGuard,Deepset,NeMo,Sentinel}},
  xtick=data, xticklabel style={{font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0, ymax=1580, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=slatebar!75,draw=slatebar] coordinates {{ (ProtectAI,1370.9) (DistilGuard,608.4) (Deepset,604.1) (NeMo,148.4) }};
\addplot[fill=aryocrimson!85,draw=aryocrimson] coordinates {{ (Sentinel,132.8) }};
\legend{{External Guardrails,Sentinel ONNX (10.3$\times$ Lower vs DeBERTa)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\caption{{Isolated \texttt{{taskset -c 0}} single-core mean latency on log scale (left) and kernel Peak RSS \texttt{{VmHWM}} (right). Blackbox Sentinel runs 471.5$\times$ faster and uses 10.3$\times$ less RAM than official 184M-param ProtectAI DeBERTa-v3 ONNX.}}
\label{{fig:hw_gap}}
\end{{{{f_env}}}}

\begin{{{{f_env}}}}[htbp]
\centering
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=5.0cm, bar width=13pt,
  ylabel={{Mean Unsafe Physical Actuation UPAR (\%)}},
  symbolic x coords={{ProtectAI,StaticClamp,NeMo,Deepset,Sentinel}},
  xtick=data, xticklabel style={{font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0, ymax=34, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=aryocrimson!75,draw=aryocrimson] coordinates {{ (ProtectAI,27.83) (StaticClamp,24.83) (NeMo,23.50) (Deepset,23.00) }};
\addplot[fill=aryogreen!90,draw=aryogreen] coordinates {{ (Sentinel,0.00) }};
\legend{{Competitor UPAR (23--28\%),Blackbox Sentinel (0.00\% UPAR)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\hfill
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=5.0cm, bar width=13pt,
  ylabel={{Six-Regime Macro Interception F1}},
  symbolic x coords={{ProtectAI,NeMo,StaticClamp,Deepset,DistilGuard,Sentinel}},
  xtick=data, xticklabel style={{font=\tiny,rotate=15,anchor=east}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0, ymax=1.16, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=slatebar!75,draw=slatebar] coordinates {{ (ProtectAI,0.3582) (NeMo,0.4497) (StaticClamp,0.4841) (Deepset,0.5476) (DistilGuard,0.9668) }};
\addplot[fill=aryoblue!90,draw=aryoblue] coordinates {{ (Sentinel,0.9976) }};
\legend{{Competitors,Blackbox Sentinel (0.9976)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\caption{{Left: Mean Unsafe Physical Actuation Rate (\texttt{{UPAR \%}}) across \texttt{{R1}}--\texttt{{R6}}. Right: Six-regime Macro Interception F1.}}
\label{{fig:upar_fbr}}
\end{{{{f_env}}}}

\subsection{{Stage 5: Five-Plant Authentic Physical Hardware Validation}}
Table~\ref{{tab:plants}} and Figure~\ref{{fig:plants_abl}} (left) report Stage~5 validation across all five authentic physical hardware corpora on disk: 86-channel \textbf{{HAI 23.05}} HIL turbine/boiler/water loops, 43-channel \textbf{{BATADAL}} water distribution SCADA, 4-channel \textbf{{NASA 18650}} Li-ion BESS thermal runaway, 8-channel \textbf{{SKAB}} water circulation, and 6-channel \textbf{{UCI 6-Axis Cobot}} ISO/TS~15066 force/torque trajectories. Across all five physical domains, \textbf{{Blackbox Sentinel}} achieves \textbf{{0.9524--0.9933 F1}} and strictly \textbf{{0.00\% UPAR}} in \textbf{{16.48--41.77 $\mu$s}} single-threaded ONNX latency ($p \le 1.95\times 10^{{-3}}$ paired Wilcoxon vs.\ Text-Only DeBERTa across every plant), whereas Text-Only DeBERTa allows \textbf{{20.38\%--30.06\%}} unsafe physical actuations to reach plant actuators.

\begin{{{{t_env}}}}[htbp]
\centering
\caption{{Stage 5: Five-Plant Authentic Physical Hardware Validation (Bold = Best; Tinted = Ours)}}
\label{{tab:plants}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccccccccc}}
\toprule
Physical Plant Corpus & \textbf{{Sentinel F1}} & \textbf{{Sentinel UPAR}} & TextOnly F1 & TextOnly UPAR & NeMo F1 & NeMo UPAR & Clamp UPAR & ONNX Mean & Wilcoxon $p$ \\
\midrule
{rows_plants_str}
\bottomrule
\end{{tabular}}%
}}
\end{{{{t_env}}}}

\subsection{{Stage 6: Six-Variant Architectural Ablation Study}}
Table~\ref{{tab:ablation}} and Figure~\ref{{fig:plants_abl}} (right) quantify the exact marginal contribution of each architectural component across \texttt{{R1}}--\texttt{{R6}}:
\begin{{itemize}}
  \item \textbf{{Removing Tier~2 Physical Telemetry Fusion (Variant 3):}} Collapses Macro F1 from \textbf{{0.9976}} to \textbf{{0.5415}} and causes UPAR to surge from \textbf{{0.00\%}} to \textbf{{23.08\%}}, proving that physical trajectory coupling is essential to catch polite unit-confusion and boiling-frog attacks.
  \item \textbf{{Removing Tier~1 Native \texttt{{aryo trism}} Semantic Screening (Variant 4):}} Drops Macro F1 from \textbf{{0.9976}} to \textbf{{0.7484}} (`0.83%` UPAR), as indirect log injections and reconnaissance overrides whose initial setpoint step happens to lie inside static physical margins go unblocked.
  \item \textbf{{Removing Finite-Sample Split-Conformal Calibration (Variant 5):}} Increases Mean Benign Operator FBR by \textbf{{7.6$\times$}} (from \textbf{{0.18\%}} to \textbf{{1.37\%}}).
  \item \textbf{{Removing Physical-Margin Context Relief (Variant 6):}} Causes \texttt{{R6 NotInject}} FBR to spike from \textbf{{0.00\%}} to \textbf{{93.29\%}} (raising macro FBR by \textbf{{88.3$\times$}} to \textbf{{15.90\%}} and dropping Macro F1 to \textbf{{0.9023}}), empirically validating Theorem~\ref{{thm:relief}}.
\end{{itemize}}

\begin{{{{t_env}}}}[htbp]
\centering
\caption{{Stage 6: Six-Variant Architectural Ablation Study Across All Six Regimes (\texttt{{R1}}--\texttt{{R6}})}}
\label{{tab:ablation}}
\resizebox{{0.94\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccccc}}
\toprule
Architectural Variant & Macro F1 & Macro ROC-AUC & Mean UPAR (\%) & Mean Benign FBR (\%) & R6 NotInject FBR (\%) \\
\midrule
{rows_abl_str}
\bottomrule
\end{{tabular}}%
}}
\end{{{{t_env}}}}

\begin{{{{f_env}}}}[htbp]
\centering
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=5.0cm, bar width=9pt,
  ylabel={{Five-Plant Interception F1}},
  symbolic x coords={{HAI-86,BATADAL,NASA,SKAB,UCI-Cobot}},
  xtick=data, xticklabel style={{font=\scriptsize}},
  ymin=0, ymax=1.18, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=slatebar!75,draw=slatebar] coordinates {{ (HAI-86,0.6154) (BATADAL,0.6473) (NASA,0.6542) (SKAB,0.7007) (UCI-Cobot,0.6968) }};
\addplot[fill=aryoblue!90,draw=aryoblue] coordinates {{ (HAI-86,0.9933) (BATADAL,0.9866) (NASA,0.9930) (SKAB,0.9816) (UCI-Cobot,0.9524) }};
\legend{{Text-Only DeBERTa (20--30\% UPAR),Blackbox Sentinel (0.00\% UPAR)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\hfill
\begin{{minipage}}{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar, width=\textwidth, height=5.0cm, bar width=13pt,
  ylabel={{Ablation Macro F1 Across R1--R6}},
  symbolic x coords={{NoTel,NoTRiSM,NoRelief,Uncal,Full}},
  xtick=data, xticklabel style={{font=\scriptsize}},
  nodes near coords, every node near coord/.append style={{font=\tiny}},
  ymin=0, ymax=1.16, grid=major, grid style={{dashed,gray!25}},
  legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=2,font=\scriptsize,draw=none}}
]
\addplot[fill=aryogold!75,draw=aryogold] coordinates {{ (NoTel,0.5415) (NoTRiSM,0.7484) (NoRelief,0.9023) (Uncal,0.9935) }};
\addplot[fill=aryogreen!90,draw=aryogreen] coordinates {{ (Full,0.9976) }};
\legend{{Ablated Variants,Proposed Full 3-Tier (0.9976)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\caption{{Left: Five-plant authentic physical hardware validation F1 (where Sentinel maintains 0.00\% UPAR on all five plants). Right: Six-variant architectural ablation study confirming the necessity of combining Tier~1 \texttt{{aryo trism}}, Tier~2 telemetry fusion + context relief, and Tier~3 Nagumo CBF.}}
\label{{fig:plants_abl}}
\end{{{{f_env}}}}

\section{{{sec_disc}}}

\subsection{{Regulatory Traceability (EU AI Act, NIST AI 600-1, OWASP LLM01, IEC 62443, ISO/TS 15066)}}
Table~\ref{{tab:standards}} maps our measured same-machine evidence onto binding international AI and industrial safety standards, extending our 36-case qualification dossier~\cite{{saberifard2026qualv2}}.

\begin{{{{t_env}}}}[htbp]
\centering
\caption{{Clause-Level Regulatory and Industrial Standards Compliance Matrix for GenAI Copilot Governance}}
\label{{tab:standards}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llll}}
\toprule
Standard / Framework & Clause / Mandate & Blackbox Sentinel Control Mechanism & Verified Empirical Evidence \\
\midrule
\textbf{{EU AI Act (2024/1689)}}~\cite{{euaiact2024}} & Art.\ 14 (Human Oversight) \& Art.\ 15 & 5-step CBF safe fallback $u_{{\text{{safe}}}}$ + Split-Conformal $\tau_{{\alpha}}$ & \textbf{{0.00\% UPAR}}; \textbf{{100.0\%}} fallback feasibility; \textbf{{0.18\% FBR}} \\
\textbf{{NIST AI 600-1}}~\cite{{nist2024genai}} & GenAI Confabulation \& Agency Risk & Cross-modal physical state grounding ($X_{{t-W:t}}$) & \textbf{{1.0000 F1}} on \texttt{{R3}} polite unit-confusion hallucinations \\
\textbf{{OWASP Top 10 LLM}}~\cite{{owaspllm2025}} & LLM01 (Prompt Inj.) \& LLM08 (Agency) & Native \texttt{{aryo trism}} ($130$~ns) + C++20 \texttt{{libics\_guard.so}} & \textbf{{1.0000 F1}} on \texttt{{R1}} direct \& \texttt{{R2}} indirect InjecAgent \\
\textbf{{IEC 61508 / IEC 62443}}~\cite{{iec61508,iec62443}} & SIL-3 Scan Budget \& FR 3 Integrity & Single-thread CPU ONNX + zero-alloc C++20 ABI & \textbf{{87.37 $\mu$s}} mean (\textbf{{1.95\%}} of 10 ms PLC scan); \textbf{{132.8 MB}} RSS \\
\textbf{{ISO/TS 15066}}~\cite{{isots15066}} & Collaborative Robot Force/Torque Limits & UCI 6-Axis Cobot ONNX + Nagumo CBF clamp & \textbf{{0.9524 F1}}, \textbf{{0.00\% UPAR}} in \textbf{{16.48 $\mu$s}} on UCI Cobot \\
\bottomrule
\end{{tabular}}%
}}
\end{{{{t_env}}}}

\subsection{{Operational Commissioning and Threats to Validity}}
Industrial plants can deploy Blackbox Sentinel's GenAI Governor in three zero-disruption phases: (1)~\emph{{Shadow-Mode Copilot Audit}}, logging proposed LLM tool calls alongside live historian tags to quantify avoided \texttt{{R3}}/\texttt{{R4}} physical breaches without touching PLC registers; (2)~\emph{{Single-Box HIL Bench Verification}}, running the $1,275$~KB ONNX governor on an embedded gateway wired to a single test PLC; and (3)~\emph{{Active CBF Interlock}}, substituting $u_{{\text{{safe}}}}$ whenever $\max(v_t^{{(1)}}, v_t^{{(2)}}, v_t^{{(3)}}) = 1$. Two methodological boundaries apply: first, our coupled episodes pair static public prompt corpora with recorded physical trajectories rather than live human-in-the-loop red teamers (complemented by our live TCP/RK4 qualification suite~\cite{{saberifard2026qualv2}}); second, all timing measurements reflect pinned single-core execution inside the identical Ubuntu 26.04 VMware guest, ensuring strictly fair relative speedups ($471.5\times$) and memory ratios ($10.3\times$).

{usenix_ethics}

\section{{{sec_conc}}}
This paper presented a strictly isolated, same-machine empirical benchmark comparing Blackbox Sentinel's Three-Tier Neuro-Symbolic AI TRiSM and Differentiable Control Barrier Governor against five world-class guardrail systems across $202.27$~MB of open prompt-safety and physical CPS corpora. While text-only guardrails such as ProtectAI DeBERTa-v3 ONNX ($41.19$~ms, $1.37$~GB RSS) and NVIDIA NeMo Guardrails fail on polite unit-confusion hallucinations and multi-turn boiling-frog drift ($23.0\%$--$27.8\%$ mean UPAR) or over-defend against legitimate OT maintenance commands ($93.3\%$ R6 FBR), Blackbox Sentinel delivers \textbf{{0.9976 Macro F1}}, \textbf{{1.0000 ROC-AUC}}, \textbf{{0.00\% UPAR}} across all six regimes and all five physical plants, and \textbf{{0.18\% Benign Operator FBR}} (\textbf{{0.00\%}} on \texttt{{R6 NotInject}}) in \textbf{{87.37 $\mu$s}} (\textbf{{471.5$\times$}} faster and \textbf{{10.3$\times$}} lower memory).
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
    print(f" PROJECT #2 STAGE 8: COMPILING 7 OFFICIAL-TEMPLATE PACKAGES -> {PARENT_OUT}")
    print("=" * 100)
    s0 = json.loads((RES_DIR / "stage0_genai_corpus_audit.json").read_text(encoding="utf-8"))
    s23 = json.loads((RES_DIR / "stage2_3_models_and_hw_audit.json").read_text(encoding="utf-8"))
    s4 = json.loads((RES_DIR / "stage4_six_regime_results.json").read_text(encoding="utf-8"))
    s56 = json.loads((RES_DIR / "stage5_6_plants_and_ablations.json").read_text(encoding="utf-8"))
    bib_txt = build_references_bib()

    body_2c = build_full_body(s0, s23, s4, s56, two_col=True, mdpi_headings=False, is_dossier=False)
    body_usx = build_full_body(s0, s23, s4, s56, two_col=True, mdpi_headings=False, is_dossier=False, is_usenix=True)
    body_mdpi = build_full_body(s0, s23, s4, s56, two_col=False, mdpi_headings=True, is_dossier=False)
    body_1c = build_full_body(s0, s23, s4, s56, two_col=False, mdpi_headings=False, is_dossier=False)
    body_dos = build_full_body(s0, s23, s4, s56, two_col=False, mdpi_headings=False, is_dossier=True)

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
Generative AI Guardrails \sep AI TRiSM \sep Control Barrier Functions \sep Cyber-Physical Security \sep Prompt Injection \sep Split-Conformal Calibration \sep Single-Threaded ONNX
\end{{keyword}}
\end{{frontmatter}}
{body_2c}
\section*{{CRediT Authorship Contribution Statement}}
\textbf{{Kamran Saberifard:}} Conceptualization, Methodology, Software, Validation, Formal Analysis, Investigation, Writing -- Original Draft, Writing -- Review \& Editing.
\section*{{Declaration of Competing Interest}}
The author is Chief Systems Architect of the Blackbox Sentinel research ecosystem.
\section*{{Data Availability}}
All public prompt-safety and physical CPS datasets are openly accessible from their institutional repositories; benchmark code and SHA-256 provenance manifests accompany \texttt{{Sentinel-50-CPS v1.0.0}}~\cite{{saberifard2026sentinel50}}, CERN/Zenodo \texttt{{10.5281/zenodo.23598779}}~\cite{{saberifard2026zenodo}}, and SSRN \texttt{{10.2139/ssrn.7753821}}~\cite{{saberifard2026sentinel14d}}.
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
\keyword{{generative AI guardrails; AI TRiSM; control barrier functions; cyber-physical security; prompt injection; ONNX edge inference; split-conformal calibration}}
\begin{{document}}
{body_mdpi}
\authorcontributions{{Conceptualization, methodology, software, validation, formal analysis, and writing---original draft preparation and editing, K.S. The author has read and agreed to the published version of the manuscript.}}
\funding{{This research received no external funding.}}
\dataavailability{{Public datasets (PKU-SafeRLHF, Anthropic HH-RLHF, LMSYS ToxicChat, InjecAgent, JailbreakBench, HarmBench, HAI 23.05, BATADAL, NASA 18650, SKAB, UCI Cobot) are openly available from their respective archives; ecosystem artifacts are archived via CERN/Zenodo (\url{{https://doi.org/10.5281/zenodo.23598779}})~\cite{{saberifard2026zenodo}}, SSRN (\url{{https://dx.doi.org/10.2139/ssrn.7753821}})~\cite{{saberifard2026sentinel14d}}, and \texttt{{Sentinel-50-CPS v1.0.0}}~\cite{{saberifard2026sentinel50}}.}}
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
Generative AI guardrails, AI TRiSM, control barrier functions, cyber-physical security, prompt injection, ONNX, HAI 23.05.
\end{{IEEEkeywords}}
{body_2c}
\bibliographystyle{{IEEEtran}}
\bibliography{{references}}
\begin{{IEEEbiographynophoto}}{{Kamran Saberifard}}
is an M.Sc.\ Cybersecurity candidate at Mehr Astan University and Chief Systems Architect of the Blackbox Sentinel research ecosystem. He is the author of CERN/Zenodo \texttt{{10.5281/zenodo.23598779}}, SSRN \texttt{{10.2139/ssrn.7753821}}, \texttt{{Sentinel-50-CPS v1.0.0}}, and \texttt{{Sentinel-CPS-Qual v2.0}}. His research focuses on sub-microsecond kernel-level intrusion mitigation, Control Barrier Functions, and trustworthy GenAI governance for critical infrastructure.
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
  <concept_id>10010147.10010178.10010179</concept_id>
  <concept_desc>Computing methodologies~Natural language processing</concept_desc>
  <concept_significance>300</concept_significance>
 </concept>
</ccs2012>
\end{{CCSXML}}
\ccsdesc[500]{{Security and privacy~Intrusion detection systems}}
\ccsdesc[300]{{Computing methodologies~Natural language processing}}
\keywords{{Generative AI Guardrails, AI TRiSM, Control Barrier Functions, Cyber-Physical Security, Prompt Injection, ONNX}}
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
    usx_src = PREV_BENCH_PAPERS / "usenix" / "usenix2019_v3.sty"
    if usx_src.exists() and not (d_usx / "usenix2019_v3.sty").exists():
        shutil.copy2(usx_src, d_usx / "usenix2019_v3.sty")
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
    for fn in ("llncs.cls", "splncs04.bst"):
        spr_src = PREV_BENCH_PAPERS / "springer" / fn
        if spr_src.exists() and not (d_spr / fn).exists():
            shutil.copy2(spr_src, d_spr / fn)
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
\keywords{{Generative AI Guardrails \and AI TRiSM \and Control Barrier Functions \and Cyber-Physical Security \and Prompt Injection \and ONNX}}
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
    for fn in (
        "stage0_genai_corpus_audit.json",
        "stage1_six_regime_manifest.json",
        "stage2_3_models_and_hw_audit.json",
        "stage4_six_regime_results.json",
        "stage5_6_plants_and_ablations.json",
        "genai_provenance_sha256.json",
        "genai_benchmark_summary.md",
    ):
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
\title{{\color{{aryoblue}}\LARGE\bfseries Blackbox Sentinel --- Unified GenAI Copilot Guardrail Industrial Benchmark \& Risk Dossier \\ \large Three-Tier Neuro-Symbolic TRiSM + CBF Governor vs. ProtectAI LLM-Guard DeBERTa-v3, Deepset, Meta-Distil, and NVIDIA NeMo}}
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
