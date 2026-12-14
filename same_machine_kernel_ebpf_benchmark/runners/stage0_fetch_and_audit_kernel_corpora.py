#!/usr/bin/env python3
"""
Project #1 — Stage 0: Fetch, Verify, and Cryptographically Audit >=100 MB Kernel & Network Corpora:
  1. BETH AWS eBPF Syscall Honeypot Dataset (HuggingFace `peytonjoyce/beth-dataset`:
     labelled_training_data.csv 197.3 MB + validation 45.4 MB + testing 57.3 MB = 300.05 MB)
  2. CTU-13 Real Network Botnet/Exploit PCAP (`botnet-capture-20110817-bot.pcap` / `2015-09-10_winlinux.pcap`)
  3. Symlinks existing disk corpora (`4SICS`, `ELECTRON`, `Loghub BGL` 708 MB) with zero duplication
"""
import csv
import hashlib
import json
from pathlib import Path
from typing import Dict
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
PROJ0_PCAPS = Path("/home/kami/sentinel-research-workbench/same_machine_public_benchmark/data/track_a_pcaps")
PROJ6_BGL = Path("/home/kami/sentinel-research-workbench/same_machine_soc_siem_benchmark/data/bgl")

BETH_BASE = "https://huggingface.co/datasets/peytonjoyce/beth-dataset/resolve/main"
BETH_FILES = [
    "labelled_training_data.csv",
    "labelled_validation_data.csv",
    "labelled_testing_data.csv",
]
CTU_CANDIDATES = [
    ("CTU-13-Botnet50", "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-50/botnet-capture-20110817-bot.pcap"),
    ("CTU-WinLinux", "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-135-1/2015-09-10_winlinux.pcap"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_with_bar(url: str, dest: Path, min_bytes: int = 1_000_000) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"  [CACHED] {dest.name} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")
        return dest

    print(f"  [FETCH ] {url} -> {dest.name}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=300, allow_redirects=True) as r:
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
                        bar = "#" * int(pct // 4) + "-" * (25 - int(pct // 4))
                        print(f"\r           [{bar}] {done / (1024 * 1024):6.2f}/{total / (1024 * 1024):6.2f} MB ({pct:5.1f}%)", end="", flush=True)
        if total > 0:
            print()

    if tmp.stat().st_size < min_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Truncated or invalid payload from {url}")
    tmp.replace(dest)
    return dest


def audit_beth_csv(path: Path) -> Dict:
    rows, sus_cnt, evil_cnt = 0, 0, 0
    header = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        r = csv.DictReader(f)
        header = list(r.fieldnames or [])
        for row in r:
            rows += 1
            if str(row.get("sus", "0")).strip() == "1":
                sus_cnt += 1
            if str(row.get("evil", "0")).strip() == "1":
                evil_cnt += 1
            if rows % 200_000 == 0:
                print(f"\r    [AUDIT BETH] {path.name}: {rows:,} events...", end="", flush=True)
    print(f"\r    -> {path.name:28s} | {path.stat().st_size/(1024*1024):6.2f} MB | rows={rows:7,d} | sus={sus_cnt:7,d} | evil={evil_cnt:7,d}")
    return {
        "file": path.name,
        "mb": round(path.stat().st_size / (1024 * 1024), 2),
        "sha256": sha256_file(path),
        "cols": header,
        "rows": rows,
        "sus": sus_cnt,
        "evil": evil_cnt,
    }


def main():
    print("=" * 94)
    print(" PROJECT #1 — STAGE 0: FETCH & AUDIT >=100 MB BETH eBPF SYSCALL & CTU-13 NETWORK CORPORA")
    print("=" * 94)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    audit: Dict = {"beth_ebpf": [], "network_pcaps": [], "linked_corpora": {}}

    print("\n[1/3] BETH Real-World eBPF Kernel Syscall Corpus (300.05 MB Total)...")
    beth_dir = DATA_DIR / "beth"
    for fn in BETH_FILES:
        p = fetch_with_bar(f"{BETH_BASE}/{fn}", beth_dir / fn, min_bytes=10_000_000)
        audit["beth_ebpf"].append(audit_beth_csv(p))

    print("\n[2/3] CTU-13 Public Network Capture (Packet-Plane Corpus)...")
    pcap_dir = DATA_DIR / "pcaps"
    for tag, url in CTU_CANDIDATES:
        fname = url.split("/")[-1]
        p = fetch_with_bar(url, pcap_dir / fname, min_bytes=5_000_000)
        audit["network_pcaps"].append({
            "tag": tag,
            "file": p.name,
            "mb": round(p.stat().st_size / (1024 * 1024), 2),
            "sha256": sha256_file(p),
        })
        print(f"    -> {p.name:34s} | {p.stat().st_size/(1024*1024):6.2f} MB")

    print("\n[3/3] Linking Cached Disk Corpora (4SICS, ELECTRON, Loghub BGL 708 MB)...")
    link_dir = DATA_DIR / "linked"
    link_dir.mkdir(parents=True, exist_ok=True)
    for name, src in (
        ("4sics", PROJ0_PCAPS / "4sics"),
        ("electron_iec104", PROJ0_PCAPS / "electron_iec104"),
        ("cached_ics", PROJ0_PCAPS / "cached_ics"),
        ("bgl", PROJ6_BGL),
    ):
        dst = link_dir / name
        if src.exists() and not dst.exists():
            dst.symlink_to(src)
        audit["linked_corpora"][name] = str(src) if src.exists() else "MISSING"
        print(f"    -> {name:18s} -> {audit['linked_corpora'][name]}")

    out_p = RES_DIR / "stage0_kernel_corpus_audit.json"
    out_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("\n" + "=" * 94)
    print(f" [PASS] STAGE 0 KERNEL CORPUS AUDIT SAVED -> {out_p}")
    print("=" * 94)


if __name__ == "__main__":
    main()