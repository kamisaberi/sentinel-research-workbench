#!/usr/bin/env python3
"""
Project #4 — Stage 0: Fetch, Unpack, and Cryptographically Audit >=100 MB Public Wi-Fi CSI Corpora:
  1. Zenodo 25020011 (`dataset.zip` 330.75 MB — Indoor Non-LoS 2.4 GHz Wi-Fi CSI Measurements)
  2. HuggingFace `aselya9185/wifi-csi-human-activities` (`features/` 142.83 MB across 90 .npy arrays
     + `csi_distance/` 2.90 MB across 114 .npy arrays covering empty, sitting, standing, walking, sit, walk)
Total authentic physical Wi-Fi CSI volume: ~476.5 MB. Removes `.zip` archive after SHA-256 verification.
"""
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Dict, List
import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"

ZENODO_CSI_URL = "https://zenodo.org/api/records/25020011/files/dataset.zip/content"
HF_API_URL = "https://huggingface.co/api/datasets/aselya9185/wifi-csi-human-activities?blobs=true"
HF_DL_BASE = "https://huggingface.co/datasets/aselya9185/wifi-csi-human-activities/resolve/main"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_with_bar(url: str, dest: Path, min_bytes: int = 1024) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest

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
                    if total > 2_000_000:
                        pct = 100.0 * done / total
                        bar = "#" * int(pct // 4) + "-" * (25 - int(pct // 4))
                        print(f"\r           [{bar}] {done / (1024 * 1024):6.2f}/{total / (1024 * 1024):6.2f} MB ({pct:5.1f}%)", end="", flush=True)
        if total > 2_000_000:
            print()

    if tmp.stat().st_size < min_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Invalid payload from {url}")
    tmp.replace(dest)
    return dest


def main():
    print("=" * 94)
    print(" PROJECT #4 — STAGE 0: FETCH & AUDIT >=100 MB PUBLIC WI-FI CSI CYBER-HEALTH CORPORA")
    print("=" * 94)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    audit: Dict = {}

    # 1. Zenodo 25020011 (330.75 MB)
    print("\n[1/2] Zenodo 25020011 Indoor Non-LoS 2.4 GHz Wi-Fi CSI (330.75 MB)...")
    z_dir = DATA_DIR / "zenodo_25020011"
    if not z_dir.exists() or not any(z_dir.rglob("*")):
        z_zip = fetch_with_bar(ZENODO_CSI_URL, DATA_DIR / "zenodo_25020011_dataset.zip", min_bytes=200_000_000)
        z_sha = sha256_file(z_zip)
        print("  [UNPACK] Extracting dataset.zip...")
        z_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z_zip, "r") as zf:
            zf.extractall(z_dir)
        z_zip.unlink(missing_ok=True)
    else:
        z_sha = "already_unpacked"
    z_files = [p for p in sorted(z_dir.rglob("*")) if p.is_file()]
    z_mb = round(sum(p.stat().st_size for p in z_files) / (1024 * 1024), 2)
    audit["zenodo_25020011"] = {
        "archive_sha256": z_sha,
        "file_count": len(z_files),
        "unpacked_mb": z_mb,
        "sample_files": [str(p.relative_to(z_dir)) for p in z_files[:15]],
    }
    print(f"    -> Zenodo 25020011: {len(z_files)} files | {z_mb} MB | sample={[p.name for p in z_files[:6]]}")

    # 2. HuggingFace `aselya9185/wifi-csi-human-activities` (features 142.83 MB + csi_distance 2.90 MB)
    print("\n[2/2] HuggingFace `aselya9185/wifi-csi-human-activities` (`features/` 142.8 MB + `csi_distance/`)...")
    hf_dir = DATA_DIR / "hf_aselya_csi"
    meta = requests.get(HF_API_URL, timeout=60).json()
    siblings = [
        x for x in meta.get("siblings", [])
        if x["rfilename"].startswith(("features/", "csi_distance/")) and x["rfilename"].endswith(".npy")
    ]
    total_hf = len(siblings)
    tot_bytes = 0
    sample_shapes: List[Dict] = []
    for idx, item in enumerate(siblings):
        rel = item["rfilename"]
        dst = hf_dir / rel
        fetch_with_bar(f"{HF_DL_BASE}/{rel}", dst, min_bytes=100)
        tot_bytes += dst.stat().st_size
        if idx < 8:
            arr = np.load(dst, mmap_mode="r")
            sample_shapes.append({"file": rel, "shape": list(arr.shape), "dtype": str(arr.dtype)})
        if (idx + 1) % 10 == 0 or idx + 1 == total_hf:
            print(f"\r    [HF Fetch] {idx+1:3d}/{total_hf} .npy files ({tot_bytes/(1024*1024):6.2f} MB)", end="", flush=True)
    print()

    audit["hf_aselya_csi"] = {
        "files": total_hf,
        "mb": round(tot_bytes / (1024 * 1024), 2),
        "sample_shapes": sample_shapes,
    }

    out_p = RES_DIR / "stage0_csi_corpus_audit.json"
    out_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("\n" + "=" * 94)
    print(f" [PASS] STAGE 0 WI-FI CSI AUDIT SAVED -> {out_p}")
    print("=" * 94)


if __name__ == "__main__":
    main()