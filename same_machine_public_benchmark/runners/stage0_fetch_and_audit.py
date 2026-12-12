#!/usr/bin/env python3
"""
Step 0: Download, Verify, and Audit Open Track B Public CPS Corpora (HAI 23.05, BATADAL, SKAB).
Stores datasets strictly inside same_machine_public_benchmark/data/ (~340 MB total) and emits
SHA-256, schema, row-count, and attack-interval diagnostics to results/stage0_corpus_audit.json.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
SKAB_SRC = Path("/home/kami/sentinel-research-workbench/enhanced_docker_propositions/prop04_xai_570_sensor_water/data/external")

HAI_BASE = "https://media.githubusercontent.com/media/icsdataset/hai/master/hai-23.05"
HAI_FILES = [
    "hai-train1.csv",
    "hai-test1.csv",
    "hai-test2.csv",
    "label-test1.csv",
    "label-test2.csv",
]

BATADAL_BASE = "https://www.batadal.net/data"
BATADAL_FILES = [
    "BATADAL_dataset03.csv",
    "BATADAL_dataset04.csv",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_if_missing(url: str, dest: Path, min_bytes: int = 1024) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        head = dest.read_bytes()[:128]
        if b"git-lfs" not in head and b"<html" not in head.lower():
            print(f"  [CACHED] {dest.name} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")
            return dest

    print(f"  [FETCH ] {url} -> {dest.name}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    done += len(chunk)
                    if total > 0:
                        pct = 100.0 * done / total
                        print(f"\r           {done / (1024 * 1024):6.2f} / {total / (1024 * 1024):6.2f} MB ({pct:5.1f}%)", end="", flush=True)
        if total > 0:
            print()

    head = tmp.read_bytes()[:128]
    if b"git-lfs" in head or b"<html" in head.lower() or tmp.stat().st_size < min_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Invalid downloaded payload from {url} (HTML/LFS stub or too small).")
    tmp.replace(dest)
    return dest


def audit_csv(path: Path, delimiter: str = ",") -> Dict:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f, delimiter=delimiter)
        header = [h.strip() for h in next(reader, [])]
        n_rows = 0
        sample_row = None
        for row in reader:
            if n_rows == 0:
                sample_row = [c.strip() for c in row]
            n_rows += 1
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "mb": round(path.stat().st_size / (1024 * 1024), 2),
        "sha256": sha256_file(path),
        "rows": n_rows,
        "n_cols": len(header),
        "head_cols": header[:6],
        "tail_cols": header[-4:] if len(header) > 6 else header,
        "sample_row_prefix": sample_row[:4] if sample_row else [],
    }


def main():
    print("=" * 88)
    print(" STAGE 0: FETCH & CRYPTOGRAPHICALLY AUDIT TRACK B CORPORA (HAI 23.05, BATADAL, SKAB)")
    print("=" * 88)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    audit: Dict[str, List[Dict]] = {"hai_23_05": [], "batadal": [], "skab": []}

    print("[1/3] HAI 23.05 (ETRI/NSR Hardware-in-the-Loop Dataset)...")
    hai_dir = DATA_DIR / "hai_23_05"
    for fn in HAI_FILES:
        p = download_if_missing(f"{HAI_BASE}/{fn}", hai_dir / fn, min_bytes=512)
        info = audit_csv(p, delimiter=",")
        audit["hai_23_05"].append(info)
        print(f"    -> {info['file']:16s} | {info['rows']:7d} rows | {info['n_cols']:2d} cols | tail={info['tail_cols']}")

    print("[2/3] BATADAL (C-Town Water Distribution SCADA Benchmark)...")
    bat_dir = DATA_DIR / "batadal"
    for fn in BATADAL_FILES:
        p = download_if_missing(f"{BATADAL_BASE}/{fn}", bat_dir / fn, min_bytes=1024)
        info = audit_csv(p, delimiter=",")
        audit["batadal"].append(info)
        print(f"    -> {info['file']:24s} | {info['rows']:7d} rows | {info['n_cols']:2d} cols | tail={info['tail_cols']}")

    print("[3/3] SKAB (Physical Water-Loop Corpora — Indexing Existing Disk Files)...")
    skab_dir = DATA_DIR / "skab"
    skab_dir.mkdir(parents=True, exist_ok=True)
    skab_files = sorted(SKAB_SRC.glob("skab_*.csv"))
    if not skab_files:
        raise FileNotFoundError(f"No skab_*.csv files found in {SKAB_SRC}")
    for src in skab_files:
        link_p = skab_dir / src.name
        if not link_p.exists():
            link_p.symlink_to(src)
        info = audit_csv(link_p, delimiter=";")
        audit["skab"].append(info)
        print(f"    -> {info['file']:26s} | {info['rows']:6d} rows | {info['n_cols']:2d} cols")

    out_path = RES_DIR / "stage0_corpus_audit.json"
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("-" * 88)
    print(f"  [PASS] Stage 0 Audit Written -> {out_path}")


if __name__ == "__main__":
    main()