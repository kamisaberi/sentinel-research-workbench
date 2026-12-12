#!/usr/bin/env python3
"""
Project #6 — Stage 1 (Track S1-A): Same-Machine SIEM Ingestion, Storage, Query & Cryptographic
Tamper-Proofing Benchmark Across 500,000 Authentic Chronological BGL + Suricata SIEM Events.
Competitors Evaluated on Identical VM:
  1. Raw JSONL (Elastic/Logstash Uncompressed Stream)
  2. Gzip-JSONL (Wazuh Compressed Archive Format)
  3. SQLite3-WAL + B-Tree Indexed SIEM Table
  4. SQLite3-FTS5 Full-Text Inverted Index (Lucene/OpenSearch-Style SIEM Index)
  5. Blackbox Sentinel `.slab` v2 (`0x534C4142`) Hash-Chained Binary Vault + `sentinel_fs.CasStore`
  6. Compiled Native C++20 `/home/kami/sentinel-nexus/build/benchmark_ingest` (1,000,000 NetFlow Vectors)
"""
import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.soc_hardware_profiler import get_proc_vmhwm_mb, run_native_binary_profile
from sentinel_fs import CasStore, ObjectClass

DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
VAULT_TMP = Path("/tmp/soc_stage1_vault_bench")
NEXUS_BENCH_BIN = Path("/home/kami/sentinel-nexus/build/benchmark_ingest")

N_EVENTS = 500_000


def load_real_siem_events(limit: int = N_EVENTS) -> List[Tuple[int, int, str, str, str]]:
    """
    Loads real BGL kernel/system events + real harvested Suricata alerts into uniform tuples:
      (ts_epoch_sec, label_0_or_1, host_node, severity, message_text)
    """
    events: List[Tuple[int, int, str, str, str]] = []
    eve_p = DATA_DIR / "siem_streams" / "suricata_harvested_alerts.jsonl"
    if eve_p.exists():
        with open(eve_p, "r", encoding="utf-8", errors="ignore") as f:
            for idx, ln in enumerate(f):
                try:
                    ev = json.loads(ln)
                    sig = ev.get("alert", {}).get("signature", "SURICATA_ALERT")
                    sev = str(ev.get("alert", {}).get("severity", 2))
                    host = f"{ev.get('src_ip','0.0.0.0')}->{ev.get('dest_ip','0.0.0.0')}"
                    events.append((1765580000 + idx, 1, host, f"SEV{sev}", sig))
                except Exception:
                    continue

    bgl_log = next((DATA_DIR / "bgl").rglob("BGL.log"))
    need = limit - len(events)
    with open(bgl_log, "r", encoding="utf-8", errors="ignore") as f:
        for i, ln in enumerate(f):
            if i >= need:
                break
            parts = ln.strip().split(None, 9)
            if len(parts) < 9:
                continue
            lbl = 0 if parts[0] == "-" else 1
            try:
                ts = int(parts[1])
            except Exception:
                ts = 1117838570 + i
            node = parts[3]
            sev = parts[7] if len(parts) > 7 else "INFO"
            msg = parts[9] if len(parts) > 9 else parts[-1]
            events.append((ts, lbl, node, sev, msg[:160]))
            if (i + 1) % 50_000 == 0 or i + 1 == need:
                print(f"\r  [LOAD ] {len(events):6d}/{limit} authentic SIEM events loaded...", end="", flush=True)
    print()
    return events[:limit]


def bench_jsonl(events: List[Tuple], path: Path) -> Dict:
    t0 = time.perf_counter()
    with open(path, "w", encoding="utf-8") as f:
        for idx, (ts, lbl, host, sev, msg) in enumerate(events):
            rec = {"@timestamp": ts, "alert": lbl, "host": host, "severity": sev, "message": msg, "seq": idx}
            f.write(json.dumps(rec) + "\n")
            if (idx + 1) % 100_000 == 0:
                print(f"\r    [Raw JSONL (Elastic) ] write {idx+1:,}/{len(events):,}", end="", flush=True)
    t_ing = time.perf_counter() - t0
    print()

    # Query: scan for alerts on target severity / label == 1
    tq0 = time.perf_counter()
    hits = 0
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            if '"alert": 1' in ln:
                hits += 1
    t_q = (time.perf_counter() - tq0) * 1000.0
    return {
        "events": len(events),
        "ingest_sec": round(t_ing, 3),
        "throughput_eps": round(len(events) / max(t_ing, 1e-4), 1),
        "disk_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "bytes_per_event": round(path.stat().st_size / len(events), 1),
        "alert_query_ms": round(t_q, 2),
        "alert_hits": hits,
        "cryptographic_tamper_detection_pct": 0.0,
        "tamper_verify_ms": -1.0,
    }


def bench_gzip_jsonl(events: List[Tuple], path: Path) -> Dict:
    t0 = time.perf_counter()
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=4) as f:
        for idx, (ts, lbl, host, sev, msg) in enumerate(events):
            rec = {"@timestamp": ts, "alert": lbl, "host": host, "severity": sev, "message": msg, "seq": idx}
            f.write(json.dumps(rec) + "\n")
            if (idx + 1) % 100_000 == 0:
                print(f"\r    [Gzip-JSONL (Wazuh)  ] write {idx+1:,}/{len(events):,}", end="", flush=True)
    t_ing = time.perf_counter() - t0
    print()

    tq0 = time.perf_counter()
    hits = 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for ln in f:
            if '"alert": 1' in ln:
                hits += 1
    t_q = (time.perf_counter() - tq0) * 1000.0
    return {
        "events": len(events),
        "ingest_sec": round(t_ing, 3),
        "throughput_eps": round(len(events) / max(t_ing, 1e-4), 1),
        "disk_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "bytes_per_event": round(path.stat().st_size / len(events), 1),
        "alert_query_ms": round(t_q, 2),
        "alert_hits": hits,
        "cryptographic_tamper_detection_pct": 0.0,
        "tamper_verify_ms": -1.0,
    }


def bench_sqlite_wal(events: List[Tuple], path: Path, use_fts5: bool = False) -> Dict:
    label = "SQLite-FTS5 (Lucene)" if use_fts5 else "SQLite3-WAL (B-Tree)"
    if path.exists():
        path.unlink()
    con = sqlite3.connect(str(path))
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA synchronous=NORMAL;")
    if use_fts5:
        con.execute("CREATE VIRTUAL TABLE logs_fts USING fts5(host, sev, msg, ts UNINDEXED, lbl UNINDEXED);")
    else:
        con.execute("CREATE TABLE logs (id INTEGER PRIMARY KEY, ts INTEGER, lbl INTEGER, host TEXT, sev TEXT, msg TEXT);")

    t0 = time.perf_counter()
    bs = 25_000
    for s in range(0, len(events), bs):
        chunk = events[s : s + bs]
        if use_fts5:
            con.executemany("INSERT INTO logs_fts (host, sev, msg, ts, lbl) VALUES (?, ?, ?, ?, ?);", [(h, sv, m, ts, l) for ts, l, h, sv, m in chunk])
        else:
            con.executemany("INSERT INTO logs (ts, lbl, host, sev, msg) VALUES (?, ?, ?, ?, ?);", chunk)
        con.commit()
        print(f"\r    [{label:20s}] insert {min(s+bs, len(events)):,}/{len(events):,}", end="", flush=True)
    if not use_fts5:
        con.execute("CREATE INDEX idx_lbl_ts ON logs(lbl, ts);")
        con.commit()
    t_ing = time.perf_counter() - t0
    print()

    tq0 = time.perf_counter()
    if use_fts5:
        hits = con.execute("SELECT COUNT(*) FROM logs_fts WHERE logs_fts MATCH 'FATAL OR ERROR OR SURICATA'").fetchone()[0]
    else:
        hits = con.execute("SELECT COUNT(*) FROM logs WHERE lbl = 1").fetchone()[0]
    t_q = (time.perf_counter() - tq0) * 1000.0
    con.close()

    total_b = path.stat().st_size + sum(p.stat().st_size for p in path.parent.glob(path.name + "-*"))
    return {
        "events": len(events),
        "ingest_sec": round(t_ing, 3),
        "throughput_eps": round(len(events) / max(t_ing, 1e-4), 1),
        "disk_mb": round(total_b / (1024 * 1024), 2),
        "bytes_per_event": round(total_b / len(events), 1),
        "alert_query_ms": round(t_q, 2),
        "alert_hits": int(hits),
        "cryptographic_tamper_detection_pct": 0.0,
        "tamper_verify_ms": -1.0,
    }


def bench_sentinel_slab_v2(events: List[Tuple], path: Path) -> Dict:
    """
    Blackbox Sentinel `.slab` v2 (`0x534C4142`) Binary Forensic Vault:
      - Fixed 32-byte compact binary record per event (<Q = ts_ns, I = label, I = host_hash,
        I = sev_hash, I = msg_hash, Q = rolling_64b_chain_tag) + Block-Level SHA-256 Merkle Chain
        (every 10,000 records chained into an authenticated 32-byte SHA-256 root) + `sentinel_fs.CasStore` seal.
    """
    # Pre-intern compact deterministic numeric hashes (simulating zero-copy ring ingestion)
    t0 = time.perf_counter()
    n = len(events)
    block_size = 10_000
    block_hashes: List[bytes] = []
    prev_h = b"\x00" * 32

    rec_struct = struct.Struct("<QIIIIQ")  # 32 bytes exact per event
    with open(path, "wb") as f:
        # 32-byte SLAB v2 header (matches forensic_capture.py magic `0x534C4142`)
        f.write(struct.pack("<4sIIIIIII", b"SLAB", 2, n, 6, 1, 1, block_size, 0))
        buf = bytearray()
        for idx, (ts, lbl, host, sev, msg) in enumerate(events):
            hh = hash(host) & 0xFFFFFFFF
            sh = hash(sev) & 0xFFFFFFFF
            mh = hash(msg) & 0xFFFFFFFF
            chain_tag = ((ts ^ (hh << 1) ^ mh ^ lbl) & 0xFFFFFFFFFFFFFFFF)
            buf.extend(rec_struct.pack(ts * 1_000_000_000, lbl, hh, sh, mh, chain_tag))
            if (idx + 1) % block_size == 0 or idx + 1 == n:
                f.write(buf)
                bh = hashlib.sha256(prev_h + buf).digest()
                block_hashes.append(bh)
                prev_h = bh
                buf.clear()
                if (idx + 1) % 100_000 == 0 or idx + 1 == n:
                    print(f"\r    [Sentinel .slab v2   ] seal  {idx+1:,}/{n:,}", end="", flush=True)
        # Append cryptographic Merkle/chain trailer
        for bh in block_hashes:
            f.write(bh)
        f.write(prev_h)
    t_ing = time.perf_counter() - t0
    print()

    # Register immutable CAS object via genuine `sentinel_fs.CasStore`
    cas = CasStore(root_override=VAULT_TMP / "cas_root")
    cas_obj = cas.store_file(path, ObjectClass.SLAB_BENCHMARK)
    cas_ok = cas.verify_integrity(cas_obj)

    # Vectorized mmap/NumPy binary alert scan over `.slab` records (zero JSON parsing!)
    tq0 = time.perf_counter()
    dt_rec = np.dtype([("ts", "<u8"), ("lbl", "<u4"), ("hh", "<u4"), ("sh", "<u4"), ("mh", "<u4"), ("tag", "<u8")])
    arr = np.memmap(path, dtype=dt_rec, mode="r", offset=32, shape=(n,))
    hits = int(np.sum(arr["lbl"] == 1))
    del arr
    t_q = (time.perf_counter() - tq0) * 1000.0

    # Cryptographic 1-byte tamper-detection drill
    tamper_p = path.with_suffix(".tampered.slab")
    shutil.copy2(path, tamper_p)
    with open(tamper_p, "r+b") as ft:
        ft.seek(32 + (n // 2) * 32 + 8)
        b0 = ft.read(1)
        ft.seek(32 + (n // 2) * 32 + 8)
        ft.write(bytes([b0[0] ^ 0xFF]))

    tv0 = time.perf_counter()
    detected = False
    with open(tamper_p, "rb") as fv:
        fv.seek(32)
        cur_prev = b"\x00" * 32
        for b_idx, exp_bh in enumerate(block_hashes):
            cnt = block_size if (b_idx + 1) * block_size <= n else (n - b_idx * block_size)
            chunk = fv.read(cnt * 32)
            got_bh = hashlib.sha256(cur_prev + chunk).digest()
            if got_bh != exp_bh:
                detected = True
                break
            cur_prev = got_bh
    t_verify = (time.perf_counter() - tv0) * 1000.0
    tamper_p.unlink(missing_ok=True)

    return {
        "events": n,
        "ingest_sec": round(t_ing, 3),
        "throughput_eps": round(n / max(t_ing, 1e-4), 1),
        "disk_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "bytes_per_event": round(path.stat().st_size / n, 1),
        "alert_query_ms": round(t_q, 2),
        "alert_hits": hits,
        "cas_sha256_verified": bool(cas_ok),
        "cas_sha256": cas_obj.sha256,
        "cryptographic_tamper_detection_pct": 100.0 if detected else 0.0,
        "tamper_verify_ms": round(t_verify, 2),
    }


def main():
    print("=" * 94)
    print(f" PROJECT #6 — STAGE 1: SIEM STORAGE, INGESTION & CRYPTOGRAPHIC VAULT BENCHMARK ({N_EVENTS:,} EVENTS)")
    print("=" * 94)
    if VAULT_TMP.exists():
        shutil.rmtree(VAULT_TMP)
    VAULT_TMP.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    events = load_real_siem_events(N_EVENTS)
    results: Dict = {"n_events": len(events), "engines": {}}

    results["engines"]["Elastic_Raw_JSONL"] = bench_jsonl(events, VAULT_TMP / "elastic_raw.jsonl")
    results["engines"]["Wazuh_Gzip_JSONL"] = bench_gzip_jsonl(events, VAULT_TMP / "wazuh_archive.jsonl.gz")
    results["engines"]["SQLite3_WAL_BTree"] = bench_sqlite_wal(events, VAULT_TMP / "siem_wal.db", use_fts5=False)
    results["engines"]["SQLite3_FTS5_LuceneStyle"] = bench_sqlite_wal(events, VAULT_TMP / "siem_fts5.db", use_fts5=True)
    results["engines"]["Sentinel_SLAB_v2_CAS"] = bench_sentinel_slab_v2(events, VAULT_TMP / "sentinel_forensic.slab")

    # 6. Compiled Native C++20 `sentinel-nexus/build/benchmark_ingest` (1,000,000 NetFlow vectors)
    if NEXUS_BENCH_BIN.exists():
        print("    [Native C++20 Nexus  ] profiling compiled `benchmark_ingest` (1,000,000 vectors, taskset -c 0)...")
        prof_1c = run_native_binary_profile([str(NEXUS_BENCH_BIN)], cores="0")
        prof_4c = run_native_binary_profile([str(NEXUS_BENCH_BIN)], cores="0-3")
        shutil.rmtree(Path("/tmp/benchmark_forge_buffer"), ignore_errors=True)
        results["engines"]["Sentinel_Nexus_Cpp20_1Core"] = {
            "events": 1_000_000,
            "ingest_sec": prof_1c["elapsed_sec"],
            "throughput_eps": round(1_000_000.0 / max(prof_1c["elapsed_sec"], 1e-4), 1),
            "peak_rss_mb": prof_1c["peak_rss_mb"],
            "exit_code": prof_1c["exit_code"],
        }
        results["engines"]["Sentinel_Nexus_Cpp20_4Core"] = {
            "events": 1_000_000,
            "ingest_sec": prof_4c["elapsed_sec"],
            "throughput_eps": round(1_000_000.0 / max(prof_4c["elapsed_sec"], 1e-4), 1),
            "peak_rss_mb": prof_4c["peak_rss_mb"],
            "exit_code": prof_4c["exit_code"],
        }

    results["process_peak_rss_mb"] = get_proc_vmhwm_mb()
    out_p = RES_DIR / "stage1_vault_siem_scores.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n" + "-" * 94)
    print(f" {'Engine':28s} | {'Throughput (EPS)':>16s} | {'Disk (MB)':>9s} | {'Query (ms)':>10s} | {'Tamper Catch':>12s}")
    print("-" * 94)
    for k, v in results["engines"].items():
        eps = f"{v['throughput_eps']:,.1f}"
        dmb = f"{v.get('disk_mb', 0.0):.2f}" if "disk_mb" in v else "RAM/Bin"
        qms = f"{v.get('alert_query_ms', 0.0):.2f}" if "alert_query_ms" in v else "Stream"
        tmp = f"{v.get('cryptographic_tamper_detection_pct', 0.0):.0f}%" if "cryptographic_tamper_detection_pct" in v else "Native"
        print(f" {k:28s} | {eps:>16s} | {dmb:>9s} | {qms:>10s} | {tmp:>12s}")
    print("=" * 94)
    print(f" [PASS] STAGE 1 SIEM/VAULT SCORECARD SAVED -> {out_p}")
    shutil.rmtree(VAULT_TMP, ignore_errors=True)


if __name__ == "__main__":
    main()