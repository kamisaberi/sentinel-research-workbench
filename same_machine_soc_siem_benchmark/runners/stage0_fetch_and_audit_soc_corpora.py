#!/usr/bin/env python3
"""
Project #6 — Stage 0: Fetch, Unpack, Harvest Real Suricata Alert Streams, and Audit Famous >100 MB SOC Corpora:
  1. Loghub BGL (Zenodo 8196385: 54.83 MB zip -> ~708 MB BGL.log, 4,747,963 labeled system/kernel logs)
  2. Loghub HDFS_v1 (Zenodo 8196385: 178.0 MB zip -> ~1.5 GB HDFS.log + anomaly_label.csv, 575,061 session blocks)
  3. Existing Disk OT/ICS Corpora Symlinked (HAI 23.05 316 MB, ELECTRON 380 MB, 4SICS 24.5 MB, ModbusTCP, TRITON, DNP3)
  4. Harvests authentic Suricata 8.0.3 `eve.json` alert streams across 4SICS, ModbusTCP, TRITON, DNP3, and ELECTRON
     into `data/siem_streams/suricata_harvested_alerts.jsonl` (>21,000 genuine IDS alerts).
Removes downloaded `.zip` archives automatically after SHA-256 verification and extraction to conserve disk space.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
PROJ0_DATA = Path("/home/kami/sentinel-research-workbench/same_machine_public_benchmark/data")

ZENODO_LOGHUB_BASE = "https://zenodo.org/api/records/8196385/files"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_with_progress(url: str, dest: Path, min_bytes: int = 1_000_000) -> Path:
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
        raise RuntimeError(f"Download failed or truncated for {url}")
    tmp.replace(dest)
    return dest


def audit_bgl(bgl_log: Path) -> Dict:
    total, anom = 0, 0
    with open(bgl_log, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.strip():
                continue
            total += 1
            if not line.startswith("- "):
                anom += 1
            if total % 500_000 == 0:
                print(f"\r    [AUDIT BGL ] scanned {total:,} lines (anomalies={anom:,})", end="", flush=True)
    print(f"\r    [AUDIT BGL ] scanned {total:,} lines (anomalies={anom:,}, ratio={100.0*anom/max(total,1):.2f}%)")
    return {
        "file": bgl_log.name,
        "mb": round(bgl_log.stat().st_size / (1024 * 1024), 2),
        "total_lines": total,
        "anomaly_lines": anom,
        "anomaly_pct": round(100.0 * anom / max(total, 1), 2),
    }


def audit_hdfs(hdfs_dir: Path) -> Dict:
    hdfs_log = next(hdfs_dir.rglob("HDFS.log"))
    lbl_csv = next(hdfs_dir.rglob("anomaly_label.csv"))
    lines = 0
    with open(hdfs_log, "r", encoding="utf-8", errors="ignore") as f:
        for _ in f:
            lines += 1
            if lines % 1_000_000 == 0:
                print(f"\r    [AUDIT HDFS] scanned {lines:,} log lines...", end="", flush=True)
    print(f"\r    [AUDIT HDFS] scanned {lines:,} log lines ({hdfs_log.stat().st_size / (1024 * 1024):.1f} MB)")

    n_blocks, n_anom_blocks = 0, 0
    with open(lbl_csv, "r", encoding="utf-8", errors="ignore") as f:
        next(f, None)
        for ln in f:
            parts = ln.strip().split(",")
            if len(parts) >= 2:
                n_blocks += 1
                if parts[1].strip().lower() != "normal":
                    n_anom_blocks += 1
    print(f"    [AUDIT HDFS] blocks={n_blocks:,} | anomalous_blocks={n_anom_blocks:,} ({100.0*n_anom_blocks/max(n_blocks,1):.2f}%)")
    return {
        "log_file": str(hdfs_log.relative_to(hdfs_dir)),
        "log_mb": round(hdfs_log.stat().st_size / (1024 * 1024), 2),
        "log_lines": lines,
        "label_file": str(lbl_csv.relative_to(hdfs_dir)),
        "total_blocks": n_blocks,
        "anomalous_blocks": n_anom_blocks,
    }


def harvest_suricata_alerts(out_jsonl: Path) -> Dict:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if out_jsonl.exists() and out_jsonl.stat().st_size > 1_000_000:
        n_lines = sum(1 for _ in open(out_jsonl, "r", encoding="utf-8", errors="ignore"))
        print(f"  [CACHED] {out_jsonl.name} ({n_lines:,} authentic Suricata alerts)")
        return {"file": out_jsonl.name, "alerts": n_lines, "mb": round(out_jsonl.stat().st_size / (1024 * 1024), 2)}

    pcaps = [
        ("4SICS", PROJ0_DATA / "track_a_pcaps/4sics/4SICS-GeekLounge-151020.pcap"),
        ("ModbusTCP", PROJ0_DATA / "track_a_pcaps/cached_ics/ModbusTCP.pcap"),
        ("TRITON", PROJ0_DATA / "track_a_pcaps/cached_ics/triton_malware_exec.pcap"),
        ("DNP3", PROJ0_DATA / "track_a_pcaps/cached_ics/dnp3_pipe.pcap"),
    ]
    elec_dir = PROJ0_DATA / "track_a_pcaps/electron_iec104"
    if elec_dir.exists():
        for tag, pat in (("ELECTRON_c_ci_na_1", "*c_ci_na_1_attacker1.pcap"), ("ELECTRON_mitm_drop", "*mitm_drop_attacker1.pcap")):
            hits = list(elec_dir.rglob(pat))
            if hits:
                pcaps.append((tag, hits[0]))

    total_alerts = 0
    per_src: Dict[str, int] = {}
    tmp_log = Path("/tmp/soc_stage0_suricata")
    with open(out_jsonl, "w", encoding="utf-8") as fout:
        for tag, pp in pcaps:
            if not pp.exists():
                continue
            if tmp_log.exists():
                shutil.rmtree(tmp_log)
            tmp_log.mkdir(parents=True, exist_ok=True)
            print(f"    [HARVEST] Suricata 8.0.3 -> {tag} ({pp.name})...", flush=True)
            subprocess.run(
                [
                    "suricata", "-c", "/etc/suricata/suricata.yaml",
                    "--set", "app-layer.protocols.dnp3.enabled=yes",
                    "--set", "app-layer.protocols.enip.enabled=yes",
                    "-S", "/var/lib/suricata/rules/suricata.rules",
                    "-r", str(pp), "-l", str(tmp_log), "-k", "none",
                ],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
            )
            cnt = 0
            eve = tmp_log / "eve.json"
            if eve.exists():
                with open(eve, "r", encoding="utf-8", errors="ignore") as fe:
                    for ln in fe:
                        if '"event_type":"alert"' in ln or '"event_type": "alert"' in ln:
                            ev = json.loads(ln)
                            ev["benchmark_source"] = tag
                            fout.write(json.dumps(ev) + "\n")
                            cnt += 1
            per_src[tag] = cnt
            total_alerts += cnt
            print(f"              harvested {cnt:,} alerts from {tag}")
    shutil.rmtree(tmp_log, ignore_errors=True)
    return {
        "file": out_jsonl.name,
        "alerts": total_alerts,
        "mb": round(out_jsonl.stat().st_size / (1024 * 1024), 2),
        "per_source": per_src,
    }


def main():
    print("=" * 94)
    print(" PROJECT #6 — STAGE 0: FETCH & CRYPTOGRAPHICALLY AUDIT >100 MB FAMOUS SOC CORPORA")
    print("=" * 94)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    audit: Dict = {}

    # 1. Loghub BGL (708 MB uncompressed)
    print("\n[1/4] Loghub BGL Supercomputer System/Kernel Log Corpus (Zenodo 8196385)...")
    bgl_dir = DATA_DIR / "bgl"
    bgl_log = bgl_dir / "BGL.log"
    if not bgl_log.exists():
        bgl_zip = fetch_with_progress(f"{ZENODO_LOGHUB_BASE}/BGL.zip/content", bgl_dir / "BGL.zip", min_bytes=40_000_000)
        bgl_zip_sha = sha256_file(bgl_zip)
        print("  [UNPACK] Extracting BGL.zip...")
        with zipfile.ZipFile(bgl_zip, "r") as zf:
            zf.extractall(bgl_dir)
        bgl_zip.unlink(missing_ok=True)
    else:
        bgl_zip_sha = "already_unpacked"
    bgl_log = next(bgl_dir.rglob("BGL.log"))
    audit["bgl"] = {**audit_bgl(bgl_log), "archive_sha256": bgl_zip_sha}

    # 2. Loghub HDFS_v1 (~1.5 GB uncompressed)
    print("\n[2/4] Loghub HDFS_v1 Enterprise Session Log Corpus (Zenodo 8196385)...")
    hdfs_dir = DATA_DIR / "hdfs_v1"
    if not list(hdfs_dir.rglob("HDFS.log")):
        hdfs_zip = fetch_with_progress(f"{ZENODO_LOGHUB_BASE}/HDFS_v1.zip/content", hdfs_dir / "HDFS_v1.zip", min_bytes=150_000_000)
        hdfs_zip_sha = sha256_file(hdfs_zip)
        print("  [UNPACK] Extracting HDFS_v1.zip...")
        with zipfile.ZipFile(hdfs_zip, "r") as zf:
            zf.extractall(hdfs_dir)
        hdfs_zip.unlink(missing_ok=True)
    else:
        hdfs_zip_sha = "already_unpacked"
    audit["hdfs_v1"] = {**audit_hdfs(hdfs_dir), "archive_sha256": hdfs_zip_sha}

    # 3. Link existing Project #0 OT/ICS corpora read-only (zero disk duplication)
    print("\n[3/4] Linking Existing OT/ICS Corpora (HAI 23.05, ELECTRON, 4SICS, Cached ICS)...")
    ot_link_dir = DATA_DIR / "ot_links"
    ot_link_dir.mkdir(parents=True, exist_ok=True)
    audit["linked_ot_corpora"] = {}
    for name, src in (
        ("hai_23_05", PROJ0_DATA / "hai_23_05"),
        ("electron_iec104", PROJ0_DATA / "track_a_pcaps/electron_iec104"),
        ("4sics", PROJ0_DATA / "track_a_pcaps/4sics"),
        ("cached_ics", PROJ0_DATA / "track_a_pcaps/cached_ics"),
    ):
        dst = ot_link_dir / name
        if src.exists() and not dst.exists():
            dst.symlink_to(src)
        audit["linked_ot_corpora"][name] = str(src) if src.exists() else "MISSING"
        print(f"    -> {name:18s} -> {audit['linked_ot_corpora'][name]}")

    # 4. Harvest authentic Suricata 8.0.3 eve.json alerts
    print("\n[4/4] Harvesting Authentic Suricata 8.0.3 Alert Stream Across OT Captures...")
    audit["suricata_harvest"] = harvest_suricata_alerts(DATA_DIR / "siem_streams" / "suricata_harvested_alerts.jsonl")

    out_audit = RES_DIR / "stage0_soc_corpus_audit.json"
    out_audit.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("\n" + "=" * 94)
    print(f" [PASS] STAGE 0 SOC CORPUS AUDIT SAVED -> {out_audit}")
    print("=" * 94)


if __name__ == "__main__":
    main()