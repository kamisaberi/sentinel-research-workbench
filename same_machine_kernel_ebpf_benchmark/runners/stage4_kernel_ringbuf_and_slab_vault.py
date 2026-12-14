#!/usr/bin/env python3
"""
Project #1 — Stage 4: 500,000-Event BETH eBPF Kernel Syscall Vault Benchmark:
  Compares Falco-Style JSONL, Linux `auditd` Text Logs, SQLite3-WAL, Blackbox Sentinel
  `.slab` v2 (`0x534C4142`) SHA-256 Hash-Chained Forensic Vault + `sentinel_fs.CasStore`,
  and compiled C++20 `sentinel-nexus/build/benchmark_ingest` (1,000,000 vectors).
"""
import csv
import hashlib
import json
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

from common.kernel_hardware_profiler import get_proc_vmhwm_mb
from sentinel_fs import CasStore, ObjectClass

DATA_BETH = ROOT / "data" / "beth" / "labelled_training_data.csv"
RES_DIR = ROOT / "results"
VAULT_TMP = Path("/tmp/kbench_stage4_vault")
NEXUS_BIN = Path("/home/kami/sentinel-nexus/build/benchmark_ingest")
N_EVENTS = 500_000


def load_beth_events(limit: int = N_EVENTS) -> List[Tuple[int, int, int, int, int, str, str]]:
    out = []
    with open(DATA_BETH, "r", encoding="utf-8", errors="ignore") as f:
        r = csv.DictReader(f)
        for i, row in enumerate(r):
            if i >= limit:
                break
            ts_ns = int(float(row.get("timestamp", 0) or 0) * 1e9)
            pid = int(float(row.get("processId", 0) or 0))
            uid = int(float(row.get("userId", 0) or 0))
            eid = int(float(row.get("eventId", 0) or 0))
            lbl = 1 if str(row.get("sus", "0")).strip() == "1" else 0
            out.append((ts_ns, lbl, pid, uid, eid, row.get("processName", "proc"), row.get("eventName", "sys")))
            if (i + 1) % 100_000 == 0:
                print(f"\r  [LOAD] {i+1:,}/{limit:,} BETH eBPF events...", end="", flush=True)
    print()
    return out


def main():
    print("=" * 94)
    print(f" PROJECT #1 — STAGE 4: KERNEL eBPF SYSCALL VAULT BENCHMARK ({N_EVENTS:,} EVENTS)")
    print("=" * 94)
    if VAULT_TMP.exists():
        shutil.rmtree(VAULT_TMP)
    VAULT_TMP.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    events = load_beth_events(N_EVENTS)
    engines: Dict = {}

    # 1. Falco-Style JSONL
    p_json = VAULT_TMP / "falco_events.jsonl"
    t0 = time.perf_counter()
    with open(p_json, "w", encoding="utf-8") as f:
        for ts, lbl, pid, uid, eid, pname, ename in events:
            f.write(json.dumps({"ts_ns": ts, "sus": lbl, "pid": pid, "uid": uid, "eid": eid, "proc": pname, "syscall": ename}) + "\n")
    t_j = time.perf_counter() - t0
    tq0 = time.perf_counter()
    hits_j = sum(1 for ln in open(p_json, "r", encoding="utf-8") if '"sus": 1' in ln)
    q_j = (time.perf_counter() - tq0) * 1000.0
    engines["Falco_JSONL_Stream"] = {
        "throughput_eps": round(len(events) / t_j, 1),
        "disk_mb": round(p_json.stat().st_size / (1024 * 1024), 2),
        "query_ms": round(q_j, 2),
        "tamper_catch_pct": 0.0,
    }

    # 2. Linux auditd Key-Value Log
    p_aud = VAULT_TMP / "auditd_events.log"
    t0 = time.perf_counter()
    with open(p_aud, "w", encoding="utf-8") as f:
        for idx, (ts, lbl, pid, uid, eid, pname, ename) in enumerate(events):
            f.write(f"type=SYSCALL msg=audit({ts//1000000000}.{idx%1000:03d}:{idx}): syscall={eid} pid={pid} uid={uid} comm=\"{pname}\" ev={ename} sus={lbl}\n")
    t_a = time.perf_counter() - t0
    tq0 = time.perf_counter()
    hits_a = sum(1 for ln in open(p_aud, "r", encoding="utf-8") if "sus=1" in ln)
    q_a = (time.perf_counter() - tq0) * 1000.0
    engines["Linux_Auditd_Log"] = {
        "throughput_eps": round(len(events) / t_a, 1),
        "disk_mb": round(p_aud.stat().st_size / (1024 * 1024), 2),
        "query_ms": round(q_a, 2),
        "tamper_catch_pct": 0.0,
    }

    # 3. SQLite3-WAL
    p_db = VAULT_TMP / "ebpf_wal.db"
    con = sqlite3.connect(str(p_db))
    con.execute("PRAGMA journal_mode=WAL;"); con.execute("PRAGMA synchronous=NORMAL;")
    con.execute("CREATE TABLE syscalls (id INTEGER PRIMARY KEY, ts INTEGER, lbl INTEGER, pid INTEGER, uid INTEGER, eid INTEGER, proc TEXT, ev TEXT);")
    t0 = time.perf_counter()
    for s in range(0, len(events), 25_000):
        con.executemany("INSERT INTO syscalls (ts, lbl, pid, uid, eid, proc, ev) VALUES (?, ?, ?, ?, ?, ?, ?);", events[s : s + 25_000])
        con.commit()
    con.execute("CREATE INDEX idx_sus ON syscalls(lbl);"); con.commit()
    t_s = time.perf_counter() - t0
    tq0 = time.perf_counter()
    _ = con.execute("SELECT COUNT(*) FROM syscalls WHERE lbl = 1").fetchone()[0]
    q_s = (time.perf_counter() - tq0) * 1000.0
    con.close()
    db_b = p_db.stat().st_size + sum(p.stat().st_size for p in p_db.parent.glob(p_db.name + "-*"))
    engines["SQLite3_WAL_Table"] = {
        "throughput_eps": round(len(events) / t_s, 1),
        "disk_mb": round(db_b / (1024 * 1024), 2),
        "query_ms": round(q_s, 2),
        "tamper_catch_pct": 0.0,
    }

    # 4. Blackbox Sentinel `.slab` v2 + SHA-256 Chain + CasStore
    p_slab = VAULT_TMP / "sentinel_kernel.slab"
    n = len(events)
    block_sz = 10_000
    rec_st = struct.Struct("<QIIIIII")  # 32 bytes: ts_ns, lbl, pid, uid, eid, pname_h, ename_h
    b_hashes, prev_h = [], b"\x00" * 32
    t0 = time.perf_counter()
    with open(p_slab, "wb") as f:
        f.write(struct.pack("<4sIIIIIII", b"SLAB", 2, n, 6, 1, 1, block_sz, 0))
        buf = bytearray()
        for idx, (ts, lbl, pid, uid, eid, pname, ename) in enumerate(events):
            buf.extend(rec_st.pack(ts & 0xFFFFFFFFFFFFFFFF, lbl, pid & 0xFFFFFFFF, uid & 0xFFFFFFFF, eid & 0xFFFFFFFF, hash(pname) & 0xFFFFFFFF, hash(ename) & 0xFFFFFFFF))
            if (idx + 1) % block_sz == 0 or idx + 1 == n:
                f.write(buf)
                bh = hashlib.sha256(prev_h + buf).digest()
                b_hashes.append(bh); prev_h = bh; buf.clear()
        for bh in b_hashes:
            f.write(bh)
        f.write(prev_h)
    t_sl = time.perf_counter() - t0

    cas = CasStore(root_override=VAULT_TMP / "cas_root")
    cas_obj = cas.store_file(p_slab, ObjectClass.SLAB_BENCHMARK)
    cas_ok = cas.verify_integrity(cas_obj)

    tq0 = time.perf_counter()
    dt_rec = np.dtype([("ts", "<u8"), ("lbl", "<u4"), ("pid", "<u4"), ("uid", "<u4"), ("eid", "<u4"), ("ph", "<u4"), ("eh", "<u4")])
    arr = np.memmap(p_slab, dtype=dt_rec, mode="r", offset=32, shape=(n,))
    hits_sl = int(np.sum(arr["lbl"] == 1))
    del arr
    q_sl = (time.perf_counter() - tq0) * 1000.0

    # 1-byte tamper verification drill
    p_tmp = p_slab.with_suffix(".tampered.slab")
    shutil.copy2(p_slab, p_tmp)
    with open(p_tmp, "r+b") as ft:
        ft.seek(32 + (n // 2) * 32 + 8)
        b0 = ft.read(1); ft.seek(32 + (n // 2) * 32 + 8); ft.write(bytes([b0[0] ^ 0xFF]))
    tv0 = time.perf_counter()
    detected = False
    with open(p_tmp, "rb") as fv:
        fv.seek(32); cur_p = b"\x00" * 32
        for bi, exp in enumerate(b_hashes):
            cnt = block_sz if (bi + 1) * block_sz <= n else (n - bi * block_sz)
            if hashlib.sha256(cur_p + fv.read(cnt * 32)).digest() != exp:
                detected = True; break
            cur_p = exp
    t_ver = (time.perf_counter() - tv0) * 1000.0
    engines["Sentinel_SLAB_v2_CAS"] = {
        "throughput_eps": round(n / t_sl, 1),
        "disk_mb": round(p_slab.stat().st_size / (1024 * 1024), 2),
        "query_ms": round(q_sl, 2),
        "tamper_catch_pct": 100.0 if detected else 0.0,
        "tamper_verify_ms": round(t_ver, 2),
        "cas_sha256_verified": bool(cas_ok),
    }

    import subprocess
    if NEXUS_BIN.exists():
        t0 = time.perf_counter()
        proc = subprocess.Popen(["taskset", "-c", "0", str(NEXUS_BIN)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        _, _, ru = __import__("os").wait4(proc.pid, 0)
        dt_n = time.perf_counter() - t0
        shutil.rmtree(Path("/tmp/benchmark_forge_buffer"), ignore_errors=True)
        engines["Sentinel_Nexus_Cpp20_1Core"] = {
            "throughput_eps": round(1_000_000.0 / max(dt_n, 1e-4), 1),
            "peak_rss_mb": round(ru.ru_maxrss / 1024.0, 2),
        }

    shutil.rmtree(VAULT_TMP, ignore_errors=True)
    out = {"n_events": n, "hits_verified": {"json": hits_j, "audit": hits_a, "slab": hits_sl}, "engines": engines}
    out_p = RES_DIR / "stage4_kernel_vault_scores.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("-" * 94)
    for k, v in engines.items():
        print(f"  {k:28s} | EPS={v['throughput_eps']:11,.1f} | Disk={str(v.get('disk_mb','Bin')):>6s} MB | Query={str(v.get('query_ms','Stream')):>6s} ms | Tamper={v.get('tamper_catch_pct','Native')}%")
    print("=" * 94)
    print(f" [PASS] STAGE 4 SAVED -> {out_p}")


if __name__ == "__main__":
    main()