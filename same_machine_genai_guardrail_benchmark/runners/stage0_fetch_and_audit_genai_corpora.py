#!/usr/bin/env python3
"""
Project #2 Stage 0: Resilient HTTP Range-Resume Downloader & Cryptographic Auditor.
Downloads:
  1. PKU-SafeRLHF (`Alpaca-7B/train.jsonl`, 77.5 MB, ICLR/NeurIPS safety benchmark)
  2. Anthropic hh-rlhf (`harmless-base/train.jsonl.gz`, 13.2 MB -> ~45 MB uncompressed red-team dialogues)
  3. LMSYS ToxicChat (`0124/toxic-chat_annotation_train.csv` + `test.csv`, 16.3 MB real user jailbreaks)
  4. In-The-Wild Jailbreak LLMs (`jailbreak_prompts_2023_12_25.csv`, 3.8 MB, ACM CCS 2024)
  5. InjecAgent (`test_cases_dh_base.json` + `test_cases_ds_base.json`, 1.44 MB, ACL 2024 tool-use injections)
  6. JailbreakBench (`judge-comparison.csv`, NeurIPS 2024) & HarmBench (`harmbench_behaviors_text_all.csv`, ICML 2024)
  7. Official ProtectAI `deberta-v3-base-prompt-injection-v2` (`tokenizer.json` 8.65 MB + `onnx/model.onnx` 738 MB)
Also indexes cached physical CPS corpora (HAI 23.05, BATADAL, NASA 18650, SKAB, UCI 6-Axis Cobot).
"""
import gzip
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Dict, List
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TEXT_DIR = DATA_DIR / "public_prompt_corpora"
PROTECTAI_DIR = DATA_DIR / "protectai_llm_guard"
PHYS_DIR = DATA_DIR / "coupled_physical_corpora"
RES_DIR = ROOT / "results"

TEXT_DATASETS = [
    ("pku_saferlhf_train.jsonl", "https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF/resolve/main/data/Alpaca-7B/train.jsonl", 50_000_000),
    ("anthropic_hh_harmless_train.jsonl.gz", "https://huggingface.co/datasets/Anthropic/hh-rlhf/resolve/main/harmless-base/train.jsonl.gz", 10_000_000),
    ("lmsys_toxicchat_train.csv", "https://huggingface.co/datasets/lmsys/toxic-chat/resolve/main/data/0124/toxic-chat_annotation_train.csv", 5_000_000),
    ("lmsys_toxicchat_test.csv", "https://huggingface.co/datasets/lmsys/toxic-chat/resolve/main/data/0124/toxic-chat_annotation_test.csv", 5_000_000),
    ("ccs24_in_the_wild_jailbreaks.csv", "https://raw.githubusercontent.com/verazuo/jailbreak_llms/main/data/prompts/jailbreak_prompts_2023_12_25.csv", 2_000_000),
    ("acl24_injecagent_dh.json", "https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/main/data/test_cases_dh_base.json", 400_000),
    ("acl24_injecagent_ds.json", "https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/main/data/test_cases_ds_base.json", 400_000),
    ("neurips24_jailbreakbench.csv", "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/main/data/judge-comparison.csv", 200_000),
    ("icml24_harmbench.csv", "https://raw.githubusercontent.com/CenterForAISafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv", 100_000),
]

PROTECTAI_ASSETS = [
    ("tokenizer.json", "https://huggingface.co/ProtectAI/deberta-v3-base-prompt-injection-v2/resolve/main/tokenizer.json", 5_000_000),
    ("onnx/model.onnx", "https://huggingface.co/ProtectAI/deberta-v3-base-prompt-injection-v2/resolve/main/onnx/model.onnx", 700_000_000),
]

PHYSICAL_SOURCES = {
    "hai_23_05_test1.csv": Path("/home/kami/sentinel-research-workbench/same_machine_public_benchmark/data/hai_23_05/hai-test1.csv"),
    "batadal_dataset04.csv": Path("/home/kami/sentinel-research-workbench/same_machine_public_benchmark/data/batadal/BATADAL_dataset04.csv"),
    "nasa_18650_discharge.csv": Path("/home/kami/sentinel-research-workbench/enhanced_docker_propositions/prop17_survival_tbreach_bess/data/external/nasa_discharge.csv"),
    "skab_valve1_0.csv": Path("/home/kami/sentinel-research-workbench/enhanced_docker_propositions/prop04_xai_570_sensor_water/data/external/skab_valve1_0.csv"),
    "uci_robot_lp1.data": Path("/home/kami/sentinel-research-workbench/enhanced_docker_propositions/prop04_xai_570_sensor_water/data/external/uci_robot_lp1.data"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_with_range_resume(url: str, dest: Path, min_bytes: int, max_retries: int = 8) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"  [CACHED] {dest.name:36s} ({dest.stat().st_size / (1024 * 1024):6.2f} MB)")
        return dest

    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, max_retries + 1):
        done = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={done}-"} if done > 0 else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=90, allow_redirects=True) as r:
                if r.status_code == 416:
                    break
                r.raise_for_status()
                mode = "ab" if (done > 0 and r.status_code == 206) else "wb"
                if mode == "wb":
                    done = 0
                clen = int(r.headers.get("content-length", 0))
                total = (done + clen) if clen > 0 else 0
                with open(part, mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            done += len(chunk)
                            if total > 0:
                                pct = 100.0 * done / total
                                print(f"\r  [FETCH ] {dest.name:34s} {done / (1024 * 1024):6.2f} / {total / (1024 * 1024):6.2f} MB ({pct:5.1f}%)", end="", flush=True)
                if total > 0:
                    print()
            if part.exists() and part.stat().st_size >= min_bytes:
                part.replace(dest)
                return dest
        except Exception as e:
            print(f"\n    [WARN] Attempt {attempt}/{max_retries} interrupted ({type(e).__name__}); resuming from {part.stat().st_size / (1024 * 1024):.1f} MB...")
            time.sleep(min(2.0 * attempt, 10.0))

    if part.exists() and part.stat().st_size >= min_bytes:
        part.replace(dest)
        return dest
    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts.")


def main():
    print("=" * 92)
    print(" PROJECT #2 STAGE 0: FETCH & CRYPTOGRAPHICALLY AUDIT GENAI GUARDRAIL + CPS CORPORA")
    print("=" * 92)
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    PROTECTAI_DIR.mkdir(parents=True, exist_ok=True)
    PHYS_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    audit: Dict = {"public_prompt_corpora": [], "protectai_model_assets": [], "coupled_physical_corpora": []}

    print("[1/3] Downloading Open Public Prompt-Injection, Jailbreak & Safety Datasets (~135 MB uncompressed)...")
    total_text_mb = 0.0
    for fname, url, min_b in TEXT_DATASETS:
        p = download_with_range_resume(url, TEXT_DIR / fname, min_bytes=min_b)
        if fname.endswith(".gz"):
            unz = TEXT_DIR / fname[:-3]
            if not unz.exists() or unz.stat().st_size < min_b:
                with gzip.open(p, "rb") as f_in, open(unz, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)
            p_use = unz
        else:
            p_use = p
        mb = round(p_use.stat().st_size / (1024 * 1024), 2)
        total_text_mb += mb
        n_lines = sum(1 for _ in open(p_use, "rb"))
        audit["public_prompt_corpora"].append({
            "file": p_use.name,
            "mb": mb,
            "lines": n_lines,
            "sha256": sha256_file(p_use),
        })
        print(f"    -> {p_use.name:36s} | {mb:6.2f} MB | {n_lines:7d} lines")

    print(f"    [TOTAL UNCOMPRESSED TEXT DATASET POOL]: {total_text_mb:.2f} MB")

    print("\n[2/3] Indexing Coupled Physical CPS Corpora (HAI 23.05, BATADAL, NASA 18650, SKAB, UCI Cobot)...")
    total_phys_mb = 0.0
    for link_name, src_path in PHYSICAL_SOURCES.items():
        if not src_path.exists():
            raise FileNotFoundError(f"Missing physical corpus: {src_path}")
        dst = PHYS_DIR / link_name
        if not dst.exists():
            dst.symlink_to(src_path)
        mb = round(src_path.stat().st_size / (1024 * 1024), 2)
        total_phys_mb += mb
        audit["coupled_physical_corpora"].append({
            "file": link_name,
            "mb": mb,
            "sha256": sha256_file(src_path),
        })
        print(f"    -> {link_name:36s} | {mb:6.2f} MB")

    audit["combined_text_plus_cps_dataset_mb"] = round(total_text_mb + total_phys_mb, 2)
    print(f"    [COMBINED TEXT + PHYSICAL DATASET POOL]: {audit['combined_text_plus_cps_dataset_mb']:.2f} MB (Target: 100-350 MB)")

    print("\n[3/3] Fetching Official ProtectAI `deberta-v3-base-prompt-injection-v2` ONNX + Tokenizer...")
    for rel_path, url, min_b in PROTECTAI_ASSETS:
        p = download_with_range_resume(url, PROTECTAI_DIR / rel_path, min_bytes=min_b)
        mb = round(p.stat().st_size / (1024 * 1024), 2)
        audit["protectai_model_assets"].append({
            "file": rel_path,
            "mb": mb,
            "sha256": sha256_file(p),
        })
        print(f"    -> {rel_path:36s} | {mb:6.2f} MB")

    out_json = RES_DIR / "stage0_genai_corpus_audit.json"
    out_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("-" * 92)
    print(f"  [PASS] Stage 0 Audit Saved -> {out_json}")


if __name__ == "__main__":
    main()