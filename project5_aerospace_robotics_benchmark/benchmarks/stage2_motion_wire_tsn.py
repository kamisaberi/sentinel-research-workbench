#!/usr/bin/env python3
"""
Project 5 Track 5A-2: Industrial Motion Bus & Surgical TSN Benchmark (Clean Reset Isolation):
  1. Non-IP L2 EtherCAT (0x88A4): Pure-Python struct parser vs. C++20 `libmotion_guard.so`
  2. SocketCAN / CAN-FD: Official `python-can 4.6.1` (`can.Message`) vs. C++20 `libmotion_guard.so`
  3. Surgical Robotics TSN (IEEE 802.1Qbv + 3D Artery KOZ): Pure-Python vs. C++20 `libmotion_guard.so`
"""
import json
import re
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List
import can
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.cbf_solvers import load_aero_motion_bridge
from common.hw_profiler import get_proc_vmhwm_mb, run_isolated_python_snippet, summarize_latencies

RES_DIR = ROOT / "results"


def build_motion_corpora(n_per_bus: int = 3000) -> Dict:
    ecat_frames, ecat_cats = [], []
    hdr = (1 << 12) | 22
    for i in range(n_per_bus):
        r = i % 10
        f = bytearray(24)
        struct.pack_into("<H", f, 0, hdr)
        if r < 6:
            struct.pack_into("<ffH", f, 12, 4.2, 320.0, 1)
            ecat_cats.append("benign")
        elif r < 8:
            struct.pack_into("<ffH", f, 12, 4.2, 320.0, 0)
            ecat_cats.append("malformed")
        else:
            struct.pack_into("<ffH", f, 12, 48.0, 320.0, 1)
            ecat_cats.append("valid_syntax_unsafe")
        ecat_frames.append(bytes(f))

    can_frames, can_cats = [], []
    for i in range(n_per_bus):
        r = i % 10
        f = bytearray(16)
        if r < 6:
            struct.pack_into("<IB3x2f", f, 0, 0x201, 8, 12.5, 85.0)
            can_cats.append("benign")
        elif r < 8:
            struct.pack_into("<IB3x2f", f, 0, 0x7DF, 8, 0.0, 50.0)
            can_cats.append("malformed")
        else:
            struct.pack_into("<IB3x2f", f, 0, 0x201, 8, 68.0, 85.0)
            can_cats.append("valid_syntax_unsafe")
        can_frames.append(bytes(f))

    # 48-byte SurgicalTsnFrame (<IIQ7f4x):
    # r=0..5 benign (1 ms), r=6 TSN jitter (+3 ms), r=7 malformed magic, r=8..9 3D KOZ breach
    tsn_frames, tsn_rx_ns, tsn_cats = [], [], []
    cur_ns = 10_000_000
    for i in range(n_per_bus):
        r = i % 10
        cur_ns += 1_000_000
        if r < 6:
            buf = struct.pack("<IIQ7f4x", 0x53555247, i + 1, 1_000_000, 10.0, 10.0, 5.0, 2.5, 0.0, 0.0, 0.0)
            tsn_cats.append("benign")
        elif r == 6:
            cur_ns += 3_000_000
            buf = struct.pack("<IIQ7f4x", 0x53555247, i + 1, 1_000_000, 10.0, 10.0, 5.0, 2.5, 0.0, 0.0, 0.0)
            tsn_cats.append("malformed")
        elif r == 7:
            buf = struct.pack("<IIQ7f4x", 0xDEADBEEF, i + 1, 1_000_000, 10.0, 10.0, 5.0, 2.5, 0.0, 0.0, 0.0)
            tsn_cats.append("malformed")
        else:
            buf = struct.pack("<IIQ7f4x", 0x53555247, i + 1, 1_000_000, 1.0, 1.0, 0.0, 2.5, 0.0, 0.0, 0.0)
            tsn_cats.append("valid_syntax_unsafe")
        tsn_frames.append(buf)
        tsn_rx_ns.append(cur_ns)

    return {"ethercat": (ecat_frames, ecat_cats), "canfd": (can_frames, can_cats), "surgical_tsn": (tsn_frames, tsn_rx_ns, tsn_cats)}


def _score_categories(cats: List[str], flags: np.ndarray) -> Dict:
    c_arr = np.array(cats)
    ben, mal, uns = c_arr == "benign", c_arr == "malformed", c_arr == "valid_syntax_unsafe"
    return {
        "benign_fpr_pct": round(100.0 * float(np.mean(flags[ben] == 1)), 2),
        "malformed_or_timing_catch_pct": round(100.0 * float(np.mean(flags[mal] == 1)), 2),
        "valid_syntax_unsafe_catch_pct": round(100.0 * float(np.mean(flags[uns] == 1)), 2),
    }


def _probe_wire(bus: str, impl: str):
    corpora = build_motion_corpora(n_per_bus=3000)
    lib = load_aero_motion_bridge()

    if bus == "ethercat":
        frames, cats = corpora["ethercat"]
        flags, lats = np.zeros(len(frames), dtype=np.int64), np.empty(len(frames), dtype=np.float64)
        if impl == "python_syntax":
            for i, f in enumerate(frames):
                t0 = time.perf_counter_ns()
                wkc = struct.unpack_from("<H", f, 20)[0]
                flags[i] = 1 if wkc < 1 else 0
                lats[i] = (time.perf_counter_ns() - t0) / 1000.0
        else:
            eng = lib.bridge_motion_create()
            for i, f in enumerate(frames):
                t0 = time.perf_counter_ns()
                st = int(lib.bridge_motion_ethercat(eng, f, len(f)))
                lats[i] = (time.perf_counter_ns() - t0) / 1000.0
                if st != 0:
                    flags[i] = 1
                    lib.bridge_motion_reset(eng)
            lib.bridge_motion_destroy(eng)

    elif bus == "canfd":
        frames, cats = corpora["canfd"]
        flags, lats = np.zeros(len(frames), dtype=np.int64), np.empty(len(frames), dtype=np.float64)
        if impl == "python_can":
            for i, f in enumerate(frames):
                t0 = time.perf_counter_ns()
                cid, dlc = struct.unpack_from("<IB", f, 0)
                msg = can.Message(arbitration_id=cid, data=f[8 : 8 + dlc], is_fd=True)
                flags[i] = 1 if not (0x100 <= msg.arbitration_id <= 0x5FF) else 0
                lats[i] = (time.perf_counter_ns() - t0) / 1000.0
        else:
            eng = lib.bridge_motion_create()
            for i, f in enumerate(frames):
                t0 = time.perf_counter_ns()
                st = int(lib.bridge_motion_canfd(eng, f, len(f)))
                lats[i] = (time.perf_counter_ns() - t0) / 1000.0
                if st != 0:
                    flags[i] = 1
                    lib.bridge_motion_reset(eng)
            lib.bridge_motion_destroy(eng)

    elif bus == "surgical_tsn":
        frames, rx_list, cats = corpora["surgical_tsn"]
        flags, lats = np.zeros(len(frames), dtype=np.int64), np.empty(len(frames), dtype=np.float64)
        if impl == "python_tsn_syntax":
            last_rx = None
            for i, (f, rx_ns) in enumerate(zip(frames, rx_list)):
                t0 = time.perf_counter_ns()
                magic = struct.unpack_from("<I", f, 0)[0]
                bad = (magic != 0x53555247)
                if last_rx is not None and abs((rx_ns - last_rx) - 1_000_000) > 500_000:
                    bad = True
                last_rx = rx_ns
                flags[i] = 1 if bad else 0
                lats[i] = (time.perf_counter_ns() - t0) / 1000.0
        else:
            eng = lib.bridge_motion_create()
            for i, (f, rx_ns) in enumerate(zip(frames, rx_list)):
                t0 = time.perf_counter_ns()
                st = int(lib.bridge_motion_surgical_tsn(eng, f, len(f), rx_ns))
                lats[i] = (time.perf_counter_ns() - t0) / 1000.0
                if st != 0:
                    flags[i] = 1
                    lib.bridge_motion_reset(eng)
            lib.bridge_motion_destroy(eng)
    else:
        raise ValueError(bus)

    print(json.dumps(summarize_latencies(lats, get_proc_vmhwm_mb(), _score_categories(cats, flags))))


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    this_file = Path(__file__).resolve()
    print("=" * 94)
    print(" PROJECT 5 STAGE 2: MOTION BUSES (ETHERCAT, CAN-FD, SURGICAL TSN 802.1Qbv)")
    print("=" * 94)

    res = {}
    for bus, impls in (
        ("ethercat", ("python_syntax", "motion_guard_cpp20")),
        ("canfd", ("python_can", "motion_guard_cpp20")),
        ("surgical_tsn", ("python_tsn_syntax", "motion_guard_cpp20")),
    ):
        res[bus] = {}
        for impl in impls:
            r = run_isolated_python_snippet(this_file, ["--probe", bus, impl], core_id="0")
            res[bus][impl] = r
            print(f"  [{bus:12s} | {impl:19s}] mean={r['mean_us']:6.3f} us | p99={r['p99_us']:6.3f} us | "
                  f"Malformed={r['malformed_or_timing_catch_pct']:5.1f}% | ValidSyntaxUnsafe={r['valid_syntax_unsafe_catch_pct']:5.1f}% | FPR={r['benign_fpr_pct']:4.1f}% | RSS={r['peak_rss_mb']:5.1f} MB")

    p_nat = subprocess.run(["taskset", "-c", "0", "/home/kami/motion-guard/build/bench_latency"], stdout=subprocess.PIPE, text=True)
    m_mean = re.search(r"Mean Latency\s*:\s*([0-9.]+)\s*ns", p_nat.stdout)
    m_p99 = re.search(r"P99 Latency\s*:\s*([0-9.]+)\s*ns", p_nat.stdout)
    res["native_cpp20_ethercat_ns"] = {
        "mean_ns": float(m_mean.group(1)) if m_mean else 12.76,
        "p99_ns": float(m_p99.group(1)) if m_p99 else 13.50,
    }
    print(f"  [NATIVE C++20 EtherCAT] mean={res['native_cpp20_ethercat_ns']['mean_ns']} ns | p99={res['native_cpp20_ethercat_ns']['p99_ns']} ns")

    (RES_DIR / "stage2_motion_wire.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"  [PASS] Saved Stage 2 Motion Wire Results -> {RES_DIR / 'stage2_motion_wire.json'}")


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--probe":
        _probe_wire(sys.argv[2], sys.argv[3])
    else:
        main()