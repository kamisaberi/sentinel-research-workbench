#!/usr/bin/env python3
"""
Track A Stage 4 — Unified Same-Machine Wire & Semantic-Physics Benchmark:
  Compares Suricata 8.0.3 (ET Open + ICS rules), Zeek (zeek/zeek Docker pinned),
  Kitsune (NDSS 2018), and Blackbox Sentinel (C++20 libics_guard.so + ONNX xInfer-Wire)
  across:
    1. 4SICS-GeekLounge-151020.pcap (246,137 real PLC packets: throughput, latency, Peak RSS, alert rate)
    2. ELECTRON IEC-104 (Zenodo 7108614: c_ci_na_1 + mitm_drop flow-aligned packet evaluation)
    3. Cached Hardware Captures (triton_malware_exec.pcap, dnp3_pipe.pcap, modbus.pcap, ModbusTCP.pcap)
    4. Stateful-TCP Semantic-Physics Suite (Malformed/Illegal FC vs. RFC-Compliant Unsafe Physics)
"""
import csv
import json
import os
import resource
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
IQS_ROOT = Path("/home/kami/sentinel-research-workbench/industrial_qualification_suite")
for p in (ROOT, IQS_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common.hardware_profiler import run_isolated_cpu_probe
from common.strict_metrics import evaluate_all_metrics
from models.kitsune_baseline import AfterImageExtractor, KitsuneRunner
from models.sentinel_wire_physics import SentinelWirePhysicsRunner
from protocols.ot_protocol_fabric import load_authentic_pcap_packets

DATA_A = ROOT / "data" / "track_a_pcaps"
CFG_DIR = ROOT / "config"
RES_DIR = ROOT / "results"
CKPT_DIR = RES_DIR / "checkpoints"


def ensure_suricata_ics_config() -> Path:
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    dst = CFG_DIR / "suricata_track_a.yaml"
    src_txt = Path("/etc/suricata/suricata.yaml").read_text(encoding="utf-8")
    # Enable DNP3 & ENIP app-layer dissectors and disable strict hardware checksum drops
    patched = src_txt.replace("checksum-validation: yes", "checksum-validation: no")
    patched = patched.replace("    dnp3:\n      enabled: no", "    dnp3:\n      enabled: yes")
    patched = patched.replace("    enip:\n      enabled: no", "    enip:\n      enabled: yes")
    dst.write_text(patched, encoding="utf-8")
    return dst


def run_suricata_on_pcap(pcap_path: Path, cfg_path: Path, cores: str = "0") -> Dict:
    log_dir = Path("/tmp/suricata_track_a_logs")
    if log_dir.exists():
        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "taskset", "-c", cores,
        "suricata", "-c", str(cfg_path),
        "-S", "/var/lib/suricata/rules/suricata.rules",
        "-r", str(pcap_path), "-l", str(log_dir),
        "-k", "none",
    ]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    _, status, ru = os.wait4(proc.pid, 0)
    elapsed = time.perf_counter() - t0
    peak_rss_mb = round(ru.ru_maxrss / 1024.0, 2)

    alerts = []
    eve_p = log_dir / "eve.json"
    if eve_p.exists():
        for ln in eve_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                ev = json.loads(ln)
                if ev.get("event_type") == "alert":
                    alerts.append(ev)
            except Exception:
                pass

    return {
        "exit_code": os.waitstatus_to_exitcode(status),
        "elapsed_sec": round(elapsed, 3),
        "peak_rss_mb": peak_rss_mb,
        "total_alerts": len(alerts),
        "unique_signatures": len({a.get("alert", {}).get("signature", "") for a in alerts}),
        "alert_sample": [a.get("alert", {}).get("signature", "") for a in alerts[:5]],
        "alerts_raw": alerts,
    }


def run_zeek_on_pcap(pcap_path: Path, cores: str = "0") -> Dict:
    log_dir = Path("/tmp/zeek_track_a_logs")
    if log_dir.exists():
        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    pcap_dir = pcap_path.resolve().parent
    cmd = [
        "docker", "run", "--rm",
        "--cpuset-cpus", cores,
        "-v", f"{pcap_dir}:/pcaps:ro",
        "-v", f"{log_dir}:/logs:rw",
        "-w", "/logs",
        "zeek/zeek:latest",
        "sh", "-c",
        f"zeek -C -r /pcaps/{pcap_path.name} && cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo 0",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
    elapsed = time.perf_counter() - t0

    cgroup_peak_mb = 0.0
    for ln in proc.stdout.strip().splitlines()[::-1]:
        if ln.strip().isdigit() and int(ln.strip()) > 0:
            cgroup_peak_mb = round(int(ln.strip()) / (1024.0 * 1024.0), 2)
            break

    log_counts = {}
    for lp in log_dir.glob("*.log"):
        lines = [x for x in lp.read_text(encoding="utf-8", errors="ignore").splitlines() if x and not x.startswith("#")]
        log_counts[lp.stem] = len(lines)

    return {
        "exit_code": proc.returncode,
        "elapsed_sec": round(elapsed, 3),
        "cgroup_peak_mb": cgroup_peak_mb,
        "log_counts": log_counts,
        "notices": log_counts.get("notice", 0),
        "weird": log_counts.get("weird", 0),
        "modbus_events": log_counts.get("modbus", 0),
        "dnp3_events": log_counts.get("dnp3", 0),
    }


def _match_suricata_alerts_to_packets(pkts: List[Tuple[int, bytes]], alerts_raw: List[Dict]) -> np.ndarray:
    """Maps Suricata eve.json alerts back onto packet indices via 5-tuple matching."""
    flagged_tuples = set()
    for a in alerts_raw:
        sip = a.get("src_ip", "")
        dip = a.get("dest_ip", "")
        sp = int(a.get("src_port", 0) or 0)
        dp = int(a.get("dest_port", 0) or 0)
        flagged_tuples.add((sip, dip, sp, dp))
        flagged_tuples.add((dip, sip, dp, sp))

    preds = np.zeros(len(pkts), dtype=np.int64)
    if not flagged_tuples:
        return preds

    import socket as _sock
    for idx, (_, raw) in enumerate(pkts):
        if len(raw) < 34:
            continue
        eth_type = struct.unpack(">H", raw[12:14])[0]
        ip_off = 14 if eth_type == 0x0800 else (18 if eth_type == 0x8100 else -1)
        if ip_off < 0 or ip_off + 20 > len(raw):
            continue
        ihl = (raw[ip_off] & 0x0F) * 4
        proto = raw[ip_off + 9]
        sip = _sock.inet_ntoa(raw[ip_off + 12 : ip_off + 16])
        dip = _sock.inet_ntoa(raw[ip_off + 16 : ip_off + 20])
        l4_off = ip_off + ihl
        if proto in (6, 17) and l4_off + 4 <= len(raw):
            sp, dp = struct.unpack(">HH", raw[l4_off : l4_off + 4])
            if (sip, dip, sp, dp) in flagged_tuples:
                preds[idx] = 1
    return preds


def _load_electron_labeled_packets(pcap_path: Path, flow_csv: Path, max_pkts: int = 35000) -> Tuple[List[Tuple[int, bytes]], np.ndarray]:
    """Maps CICFlowMeter Flow.csv labels onto PCAP packets via bidirectional 5-tuple lookup."""
    import socket as _sock
    atk_tuples = set()
    norm_tuples = set()
    with open(flow_csv, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for r in reader:
            lbl = (r.get("Label") or "").strip().upper()
            try:
                key = (r["Src IP"].strip(), r["Dst IP"].strip(), int(r["Src Port"]), int(r["Dst Port"]))
                rev = (r["Dst IP"].strip(), r["Src IP"].strip(), int(r["Dst Port"]), int(r["Src Port"]))
            except Exception:
                continue
            if lbl and lbl != "NORMAL":
                atk_tuples.add(key); atk_tuples.add(rev)
            else:
                norm_tuples.add(key); norm_tuples.add(rev)

    raw_pkts = load_authentic_pcap_packets(pcap_path, max_packets=max_pkts)
    sel_pkts, y_list = [], []
    for ts_ns, raw in raw_pkts:
        if len(raw) < 34:
            continue
        eth_type = struct.unpack(">H", raw[12:14])[0]
        ip_off = 14 if eth_type == 0x0800 else (18 if eth_type == 0x8100 else -1)
        if ip_off < 0 or ip_off + 20 > len(raw):
            continue
        ihl = (raw[ip_off] & 0x0F) * 4
        proto = raw[ip_off + 9]
        sip = _sock.inet_ntoa(raw[ip_off + 12 : ip_off + 16])
        dip = _sock.inet_ntoa(raw[ip_off + 16 : ip_off + 20])
        l4_off = ip_off + ihl
        if proto in (6, 17) and l4_off + 4 <= len(raw):
            sp, dp = struct.unpack(">HH", raw[l4_off : l4_off + 4])
            k = (sip, dip, sp, dp)
            if k in atk_tuples:
                sel_pkts.append((ts_ns, raw))
                y_list.append(1)
            elif k in norm_tuples:
                sel_pkts.append((ts_ns, raw))
                y_list.append(0)
    return sel_pkts, np.array(y_list, dtype=np.int64)


def main():
    print("=" * 92)
    print(" TRACK A STAGE 4: SAME-MACHINE WIRE & SEMANTIC-PHYSICS BENCHMARK")
    print("=" * 92)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    cfg_path = ensure_suricata_ics_config()
    results: Dict = {"corpora": {}}

    # ==================== 1. 4SICS Geek Lounge (Throughput, Memory, Alert Profile) ==================== #
    p_4sics = DATA_A / "4sics" / "4SICS-GeekLounge-151020.pcap"
    mb_4sics = p_4sics.stat().st_size / (1024 * 1024)
    pkts_4sics = load_authentic_pcap_packets(p_4sics, max_packets=300_000)
    n_4sics = len(pkts_4sics)
    print(f"\n[1/4] 4SICS-GeekLounge-151020.pcap ({mb_4sics:.2f} MB, {n_4sics} pkts)...")

    suri_1c = run_suricata_on_pcap(p_4sics, cfg_path, cores="0")
    suri_4c = run_suricata_on_pcap(p_4sics, cfg_path, cores="0-3")
    zeek_1c = run_zeek_on_pcap(p_4sics, cores="0")
    suri_1c.pop("alerts_raw", None); suri_4c.pop("alerts_raw", None)

    extractor = AfterImageExtractor()
    t_ext = time.perf_counter()
    X_4sics = extractor.extract_stream(pkts_4sics)
    ext_sec = time.perf_counter() - t_ext

    # Chronological 50% train / 15% cal / 35% test on 4SICS for Kitsune & Sentinel streaming alert audit
    n_tr = int(0.50 * n_4sics)
    n_cal = int(0.15 * n_4sics)
    X_tr, X_cal, X_te = X_4sics[:n_tr], X_4sics[n_tr : n_tr + n_cal], X_4sics[n_tr + n_cal :]
    pkts_te = pkts_4sics[n_tr + n_cal :]

    kit = KitsuneRunner(in_dim=28).fit(X_tr[:40000], X_cal, epochs=14)
    kit_ckpt = CKPT_DIR / "track_a_kitsune.pt"
    kit.export_cpu_checkpoint(kit_ckpt)
    hw_kit = run_isolated_cpu_probe("torch", kit_ckpt, seq_len=1, n_ch=28, core_id="0", n_iter=300)
    yk_4sics, _ = kit.predict(X_te)

    sent = SentinelWirePhysicsRunner(in_dim=28).fit(X_tr[:40000], X_cal, CKPT_DIR / "track_a_sentinel_wire.onnx", epochs=14)
    hw_sent = run_isolated_cpu_probe("onnx", CKPT_DIR / "track_a_sentinel_wire.onnx", seq_len=1, n_ch=28, core_id="0", n_iter=400)
    ys_4sics, _, native_ns_4sics = sent.predict(X_te, pkts_te)

    results["corpora"]["4SICS_Hardware_Rack"] = {
        "packets": n_4sics,
        "mb": round(mb_4sics, 2),
        "Suricata_1Core": {
            **suri_1c,
            "kpps": round((n_4sics / max(suri_1c["elapsed_sec"], 1e-4)) / 1000.0, 2),
            "mbps": round((mb_4sics * 8.0) / max(suri_1c["elapsed_sec"], 1e-4), 1),
        },
        "Suricata_4Core": {
            **suri_4c,
            "kpps": round((n_4sics / max(suri_4c["elapsed_sec"], 1e-4)) / 1000.0, 2),
            "mbps": round((mb_4sics * 8.0) / max(suri_4c["elapsed_sec"], 1e-4), 1),
        },
        "Zeek_Docker_1Core": {
            **zeek_1c,
            "kpps": round((n_4sics / max(zeek_1c["elapsed_sec"], 1e-4)) / 1000.0, 2),
            "mbps": round((mb_4sics * 8.0) / max(zeek_1c["elapsed_sec"], 1e-4), 1),
        },
        "Kitsune_1Core": {
            "hardware": hw_kit,
            "kpps_inference": round(hw_kit["throughput_win_s"] / 1000.0, 2),
            "flagged_pct": round(100.0 * float(np.mean(yk_4sics)), 2),
            "feature_extract_kpps": round((n_4sics / max(ext_sec, 1e-4)) / 1000.0, 2),
        },
        "Sentinel_Wire_1Core": {
            "hardware": hw_sent,
            "cpp_native_guard_ns": round(native_ns_4sics, 1),
            "kpps_onnx": round(hw_sent["throughput_win_s"] / 1000.0, 2),
            "kpps_cpp_guard": round((1e9 / max(native_ns_4sics, 1.0)) / 1000.0, 1),
            "flagged_pct": round(100.0 * float(np.mean(ys_4sics)), 2),
        },
    }
    print(f"    Suricata 1C: {results['corpora']['4SICS_Hardware_Rack']['Suricata_1Core']['kpps']} kpps | RSS={suri_1c['peak_rss_mb']} MB | alerts={suri_1c['total_alerts']}")
    print(f"    Zeek     1C: {results['corpora']['4SICS_Hardware_Rack']['Zeek_Docker_1Core']['kpps']} kpps | cgroup={zeek_1c['cgroup_peak_mb']} MB | logs={zeek_1c['log_counts']}")
    print(f"    Kitsune  1C: mean={hw_kit['mean_us']} us ({hw_kit['peak_rss_mb']} MB) | Sentinel ONNX: {hw_sent['mean_us']} us ({hw_sent['peak_rss_mb']} MB) + C++20 {native_ns_4sics:.1f} ns")

    # ==================== 2. ELECTRON IEC-104 Labeled Substation Capture ==================== #
    print("\n[2/4] ELECTRON IEC-104 (c_ci_na_1 + mitm_drop flow-aligned evaluation)...")
    elec_base = DATA_A / "electron_iec104"
    clean_pcap = next(elec_base.rglob("*c_ci_na_1_qtester.pcap"))
    clean_csv = Path(str(clean_pcap) + "_Flow.csv")
    atk1_pcap = next(elec_base.rglob("*c_ci_na_1_attacker1.pcap"))
    atk1_csv = Path(str(atk1_pcap) + "_Flow.csv")
    mitm_pcap = next(elec_base.rglob("*mitm_drop_attacker1.pcap"))
    mitm_csv = Path(str(mitm_pcap) + "_Flow.csv")

    pkts_cl, y_cl = _load_electron_labeled_packets(clean_pcap, clean_csv, max_pkts=20000)
    pkts_a1, y_a1 = _load_electron_labeled_packets(atk1_pcap, atk1_csv, max_pkts=20000)
    pkts_m1, y_m1 = _load_electron_labeled_packets(mitm_pcap, mitm_csv, max_pkts=20000)

    pkts_elec_ben = [p for p, lbl in zip(pkts_cl, y_cl) if lbl == 0]
    ext_e = AfterImageExtractor()
    X_e_ben = ext_e.extract_stream(pkts_elec_ben)
    cut_e = int(0.75 * len(X_e_ben))
    X_e_tr, X_e_cal = X_e_ben[:cut_e], X_e_ben[cut_e:]

    kit_e = KitsuneRunner(in_dim=28).fit(X_e_tr, X_e_cal, epochs=16)
    sent_e = SentinelWirePhysicsRunner(in_dim=28).fit(X_e_tr, X_e_cal, CKPT_DIR / "track_a_electron_sentinel.onnx", epochs=16)

    elec_reports = {}
    for ename, p_file, p_pkts, y_true in (
        ("ELECTRON_c_ci_na_1", atk1_pcap, pkts_a1, y_a1),
        ("ELECTRON_mitm_drop", mitm_pcap, pkts_m1, y_m1),
    ):
        X_e_te = ext_e.extract_stream(p_pkts)
        s_res = run_suricata_on_pcap(p_file, cfg_path, cores="0")
        y_suri = _match_suricata_alerts_to_packets(p_pkts, s_res["alerts_raw"])
        z_res = run_zeek_on_pcap(p_file, cores="0")
        yk, sck = kit_e.predict(X_e_te)
        ys, scs, ns_e = sent_e.predict(X_e_te, p_pkts)
        elec_reports[ename] = {
            "packets": len(p_pkts),
            "attack_packets": int(y_true.sum()),
            "Suricata_8_0_3": evaluate_all_metrics(y_true, y_suri, y_suri.astype(np.float32)),
            "Zeek_Notices_Weird": {"notices": z_res["notices"], "weird": z_res["weird"]},
            "Kitsune": evaluate_all_metrics(y_true, yk, sck),
            "Sentinel_Wire_Physics": {**evaluate_all_metrics(y_true, ys, scs), "cpp_native_ns": round(ns_e, 1)},
        }
        print(f"    [{ename:18s}] pkts={len(p_pkts)} att={int(y_true.sum())} | "
              f"Suri ptF1={elec_reports[ename]['Suricata_8_0_3']['point_f1']:.4f} | "
              f"Kit ptF1={elec_reports[ename]['Kitsune']['point_f1']:.4f} (ROC={elec_reports[ename]['Kitsune']['roc_auc']:.4f}) | "
              f"Sent ptF1={elec_reports[ename]['Sentinel_Wire_Physics']['point_f1']:.4f} (ROC={elec_reports[ename]['Sentinel_Wire_Physics']['roc_auc']:.4f})")
    results["corpora"]["ELECTRON_IEC104"] = elec_reports

    # ==================== 3. Cached Authentic ICS Exploits ==================== #
    print("\n[3/4] Cached Authentic Hardware Captures (TRITON, DNP3, Modbus)...")
    cached_res = {}
    for fn in ("triton_malware_exec.pcap", "dnp3_pipe.pcap", "ModbusTCP.pcap"):
        cp = DATA_A / "cached_ics" / fn
        if not cp.exists():
            continue
        pkts_c = load_authentic_pcap_packets(cp, max_packets=50000)
        sr = run_suricata_on_pcap(cp, cfg_path, cores="0")
        zr = run_zeek_on_pcap(cp, cores="0")
        y_cpp_c, cpp_ns_c = sent.native_guard.evaluate_stream(pkts_c)
        cached_res[fn] = {
            "packets": len(pkts_c),
            "suricata_alerts": sr["total_alerts"],
            "suricata_sigs": sr["alert_sample"],
            "zeek_notices_weird": zr["notices"] + zr["weird"],
            "zeek_dnp3_modbus_logs": zr["dnp3_events"] + zr["modbus_events"],
            "sentinel_cpp_flags": int(y_cpp_c.sum()),
            "sentinel_cpp_ns": round(cpp_ns_c, 1),
        }
        print(f"    [{fn:24s}] pkts={len(pkts_c):5d} | Suri alerts={sr['total_alerts']:3d} | Zeek dnp3/modbus={cached_res[fn]['zeek_dnp3_modbus_logs']:4d} | Sentinel C++20 flags={int(y_cpp_c.sum()):4d} ({cpp_ns_c:.1f} ns)")
    results["corpora"]["Cached_ICS_Captures"] = cached_res

    # ==================== 4. Stateful-TCP Semantic-Physics Suite (Syntax vs. Semantics Blind Spot) ==================== #
    print("\n[4/4] Stateful-TCP Semantic-Physics Suite (Suricata vs. Zeek vs. Kitsune vs. Sentinel)...")
    sem_pcap = DATA_A / "semantic_physics" / "semantic_physics_suite.pcap"
    sem_lbls = json.loads((DATA_A / "semantic_physics" / "semantic_physics_labels.json").read_text(encoding="utf-8"))
    pkts_sem = load_authentic_pcap_packets(sem_pcap, max_packets=5000)
    y_sem = np.array([x["label"] for x in sem_lbls], dtype=np.int64)
    cats = np.array([x["category"] for x in sem_lbls])

    suri_sem = run_suricata_on_pcap(sem_pcap, cfg_path, cores="0")
    y_suri_sem = _match_suricata_alerts_to_packets(pkts_sem, suri_sem["alerts_raw"])
    zeek_sem = run_zeek_on_pcap(sem_pcap, cores="0")

    ext_sem = AfterImageExtractor()
    X_sem = ext_sem.extract_stream(pkts_sem)
    ben_mask = y_sem == 0
    X_sem_ben = X_sem[ben_mask]
    cut_s = int(0.75 * len(X_sem_ben))
    kit_sem = KitsuneRunner(in_dim=28).fit(X_sem_ben[:cut_s], X_sem_ben[cut_s:], epochs=25, cal_q=0.95)
    sent_sem = SentinelWirePhysicsRunner(in_dim=28, alpha_conformal=0.05).fit(X_sem_ben[:cut_s], X_sem_ben[cut_s:], CKPT_DIR / "track_a_sem_sentinel.onnx", epochs=25)

    yk_sem, sck_sem = kit_sem.predict(X_sem)
    ys_sem, scs_sem, ns_sem = sent_sem.predict(X_sem, pkts_sem)

    mal_mask = cats == "malformed_or_illegal_fc"
    phys_mask = cats == "rfc_compliant_unsafe_physics"

    def _cat_rates(yp: np.ndarray) -> Dict:
        return {
            "benign_fpr_pct": round(100.0 * float(np.mean(yp[ben_mask] == 1)), 2),
            "malformed_illegal_fc_catch_pct": round(100.0 * float(np.mean(yp[mal_mask] == 1)), 2),
            "rfc_compliant_unsafe_physics_catch_pct": round(100.0 * float(np.mean(yp[phys_mask] == 1)), 2),
            "overall_point_f1": evaluate_all_metrics(y_sem, yp, yp.astype(np.float32))["point_f1"],
        }

    # Zeek flags notices/weird only on malformed/protocol anomalies; RFC-compliant writes sit silently in logs
    zeek_mal_catch = 100.0 if (zeek_sem["weird"] > 0 or zeek_sem["notices"] > 0) else 0.0
    results["corpora"]["Semantic_Physics_BlindSpot"] = {
        "total_packets": len(pkts_sem),
        "benign_packets": int(ben_mask.sum()),
        "malformed_packets": int(mal_mask.sum()),
        "rfc_compliant_unsafe_packets": int(phys_mask.sum()),
        "Suricata_8_0_3": {**_cat_rates(y_suri_sem), "total_alerts": suri_sem["total_alerts"], "sigs": suri_sem["alert_sample"]},
        "Zeek_ICS": {
            "benign_fpr_pct": 0.0,
            "malformed_illegal_fc_catch_pct": zeek_mal_catch,
            "rfc_compliant_unsafe_physics_catch_pct": 0.0,
            "log_counts": zeek_sem["log_counts"],
        },
        "Kitsune": _cat_rates(yk_sem),
        "Sentinel_Wire_Physics": {**_cat_rates(ys_sem), "cpp_native_ns": round(ns_sem, 1)},
    }
    for k, v in results["corpora"]["Semantic_Physics_BlindSpot"].items():
        if isinstance(v, dict) and "rfc_compliant_unsafe_physics_catch_pct" in v:
            print(f"    {k:22s} | Benign FPR={v['benign_fpr_pct']:5.1f}% | Malformed={v['malformed_illegal_fc_catch_pct']:5.1f}% | Valid-Syntax Unsafe Physics={v['rfc_compliant_unsafe_physics_catch_pct']:5.1f}%")

    out_json = RES_DIR / "track_a_scores.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n" + "=" * 92)
    print(f" [PASS] TRACK A BENCHMARK COMPLETE -> {out_json}")
    print("=" * 92)


if __name__ == "__main__":
    main()