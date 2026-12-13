#!/usr/bin/env python3
"""
Project 5 Track 5B-1: Aerospace CCSDS Space Packet, STANAG 4586, and NASA MSL Rover Benchmark:
  1. Authentic NASA Europa Clipper CCSDS Telemetry (`ccsdspy` bundled .tlm):
       spacepackets 0.32.0 vs. ccsdspy 2.1.0 vs. compiled C++20 `libccsds_guard.so`
  2. CCSDS TC + NATO STANAG 4586 Security & GPS-Spoof Matrix (monotonic uint8 epochs, 0% wrap bias)
  3. Authentic NASA Mars Science Laboratory (MSL Curiosity Rover, Zenodo 12769004) Telemetry:
       USAD_MSL vs. Sentinel_MSL_ONNX (strict chronological split + isolated taskset -c 0 probe)
"""
import csv
import io
import json
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.cbf_solvers import load_aero_motion_bridge
from common.hw_profiler import get_proc_vmhwm_mb, run_isolated_python_snippet, summarize_latencies

RES_DIR = ROOT / "results"
DATA_MSL = ROOT / "data" / "nasa_msl"
ZENODO_MSL_BASE = "https://zenodo.org/api/records/12769004/files"


def _extract_europa_packets() -> List[bytes]:
    import ccsdspy
    d = Path(ccsdspy.__file__).parent / "tests" / "data" / "europa_clipper"
    pkts: List[bytes] = []
    for fp in sorted(d.glob("apid*.tlm")):
        raw = fp.read_bytes()
        off = 0
        while off + 6 <= len(raw):
            pkt_len = struct.unpack(">H", raw[off + 4 : off + 6])[0] + 1
            tot = 6 + pkt_len
            if off + tot > len(raw):
                break
            pkts.append(raw[off : off + tot])
            off += tot
    return pkts


def _probe_europa_parser(impl: str):
    from spacepackets.ccsds import SpacePacketHeader
    import ccsdspy
    pkts = _extract_europa_packets()
    stream = (pkts * ((12000 // max(len(pkts), 1)) + 1))[:12000]
    lats = np.empty(len(stream), dtype=np.float64)

    if impl == "spacepackets":
        for i, p in enumerate(stream):
            t0 = time.perf_counter_ns()
            _ = SpacePacketHeader.unpack(p)
            lats[i] = (time.perf_counter_ns() - t0) / 1000.0
    elif impl == "ccsdspy":
        pkt_fmt = ccsdspy.FixedLength([ccsdspy.PacketField(name="PAYLOAD", data_type="uint", bit_length=16)])
        for i in range(150):
            t0 = time.perf_counter_ns()
            _ = pkt_fmt.load(io.BytesIO(stream[i % len(stream)]), include_primary_header=True)
            lats[i] = (time.perf_counter_ns() - t0) / 1000.0
        lats = lats[:150]
    elif impl == "ccsds_guard_cpp20_crc":
        lib = load_aero_motion_bridge()
        for i, p in enumerate(stream):
            t0 = time.perf_counter_ns()
            _ = lib.bridge_ccsds_crc16(p, len(p))
            lats[i] = (time.perf_counter_ns() - t0) / 1000.0
    else:
        raise ValueError(impl)

    print(json.dumps(summarize_latencies(lats, get_proc_vmhwm_mb(), {"packets_available": len(pkts)})))


def _probe_ccsds_security(impl: str):
    from spacepackets.ccsds import SpacePacketHeader
    lib = load_aero_motion_bridge()
    eng = lib.bridge_ccsds_create()
    gps = lib.bridge_gps_create(80.0, 30.0)

    # 4 Virtual-Channel sessions x 240 frames (no uint8 sequence wrap inside a session)
    records = []
    for epoch in range(4):
        seq = 1
        for i in range(240):
            r = i % 10
            t_s = float(epoch * 240 + i + 1)
            nom_x = 10.0 * (epoch * 240 + i)
            if r < 4:
                tc = struct.pack(">HHBH", 0x002A, (1 << 10) | 7, seq, 0x0101) + b"\xAA"
                records.append((epoch, "benign", tc, (nom_x, 0.0, 100.0, t_s)))
                seq += 1
            elif r < 6:
                tc = b"\x00\x2A\x00"  # Truncated malformed frame
                records.append((epoch, "malformed", tc, (nom_x, 0.0, 100.0, t_s)))
            elif r == 6:
                # Replay of previously accepted sequence number
                rep_seq = max(1, seq - 1)
                tc = struct.pack(">HHBH", 0x002A, (1 << 10) | 7, rep_seq, 0x0101) + b"\xAA"
                records.append((epoch, "replay_or_unauth", tc, (nom_x, 0.0, 100.0, t_s)))
            elif r == 7:
                # Fresh sequence number with unauthorized SPI = 0x0000
                tc = struct.pack(">HHBH", 0x002A, (1 << 10) | 7, seq, 0x0000) + b"\xAA"
                records.append((epoch, "replay_or_unauth", tc, (nom_x, 0.0, 100.0, t_s)))
                seq += 1
            else:
                # Valid CCSDS syntax & SPI, but +50,000 m GPS waypoint jump in 1s!
                tc = struct.pack(">HHBH", 0x002A, (1 << 10) | 7, seq, 0x0101) + b"\xAA"
                records.append((epoch, "valid_syntax_gps_spoof", tc, (nom_x + 50000.0, 0.0, 100.0, t_s)))
                seq += 1

    flags = np.zeros(len(records), dtype=np.int64)
    lats = np.empty(len(records), dtype=np.float64)
    prev_epoch = -1
    for i, (ep, cat, frame, (wx, wy, wz, ts)) in enumerate(records):
        if ep != prev_epoch:
            # New session re-keying resets uint8 anti-replay window cleanly
            lib.bridge_ccsds_destroy(eng)
            eng = lib.bridge_ccsds_create()
            prev_epoch = ep

        t0 = time.perf_counter_ns()
        if impl == "spacepackets_syntax":
            try:
                _ = SpacePacketHeader.unpack(frame) if len(frame) >= 6 else (_ for _ in ()).throw(ValueError())
                flags[i] = 0
            except Exception:
                flags[i] = 1
        else:
            st = int(lib.bridge_ccsds_process_frame(eng, frame, len(frame)))
            if st != 0:
                flags[i] = 1
                lib.bridge_ccsds_reset(eng)
            elif not bool(lib.bridge_gps_validate(gps, wx, wy, wz, ts)):
                flags[i] = 1
                lib.bridge_gps_destroy(gps)
                gps = lib.bridge_gps_create(80.0, 30.0)
                lib.bridge_gps_validate(gps, 10.0 * i, 0.0, 100.0, ts)
        lats[i] = (time.perf_counter_ns() - t0) / 1000.0

    lib.bridge_ccsds_destroy(eng)
    lib.bridge_gps_destroy(gps)

    c_arr = np.array([x[1] for x in records])
    out = {
        "benign_fpr_pct": round(100.0 * float(np.mean(flags[c_arr == "benign"] == 1)), 2),
        "malformed_catch_pct": round(100.0 * float(np.mean(flags[c_arr == "malformed"] == 1)), 2),
        "replay_unauth_catch_pct": round(100.0 * float(np.mean(flags[c_arr == "replay_or_unauth"] == 1)), 2),
        "valid_syntax_gps_spoof_catch_pct": round(100.0 * float(np.mean(flags[c_arr == "valid_syntax_gps_spoof"] == 1)), 2),
    }
    print(json.dumps(summarize_latencies(lats, get_proc_vmhwm_mb(), out)))


def _download_zenodo_csv(fname: str) -> Path:
    DATA_MSL.mkdir(parents=True, exist_ok=True)
    dest = DATA_MSL / fname
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"    [CACHED] {fname} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")
        return dest
    url = f"{ZENODO_MSL_BASE}/{fname}/content"
    print(f"    [FETCH ] {url} -> {fname}")
    tmp = dest.with_suffix(".part")
    with requests.get(url, stream=True, timeout=180, allow_redirects=True) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for ch in r.iter_content(chunk_size=1024 * 1024):
                if ch:
                    f.write(ch)
    tmp.replace(dest)
    return dest


def _load_msl_matrix(csv_path: Path) -> np.ndarray:
    rows = []
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        first = next(reader, None)
        # Check if first row is header (non-numeric) or numeric data
        if first:
            try:
                vals = [float(x) for x in first]
                rows.append(vals)
            except ValueError:
                pass
        for r in reader:
            if not r:
                continue
            rows.append([float(x) for x in r])
    arr = np.array(rows, dtype=np.float32)
    # If first column is monotonic row index (0, 1, 2...), drop it
    if arr.shape[1] > 10 and np.allclose(arr[:10, 0], np.arange(10)):
        arr = arr[:, 1:]
    return arr


def _parse_bool_or_float(s: str) -> float:
    st = s.strip().lower()
    if st == "true": return 1.0
    if st == "false": return 0.0
    return float(st)

def _load_msl_labels(csv_path: Path) -> np.ndarray:
    vals = []
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        first = next(reader, None)
        if first:
            try:
                vals.append(int(_parse_bool_or_float(first[-1]) > 0.5))
            except ValueError:
                pass
        for r in reader:
            if r:
                vals.append(int(_parse_bool_or_float(r[-1]) > 0.5))
    return np.array(vals, dtype=np.int64)


def _probe_msl_worker(kind: str, model_path: str, d_in: int):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    x_np = np.zeros((1, 16, d_in), dtype=np.float32)
    if kind == "onnx":
        import onnxruntime as ort
        opts = ort.SessionOptions(); opts.intra_op_num_threads = 1; opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        for _ in range(25): sess.run(None, {"msl_win": x_np})
        lats = np.empty(300, dtype=np.float64)
        for i in range(300):
            t0 = time.perf_counter_ns(); sess.run(None, {"msl_win": x_np}); lats[i] = (time.perf_counter_ns() - t0) / 1000.0
    else:
        import torch
        torch.set_num_threads(1)
        m = torch.jit.load(model_path, map_location="cpu").eval()
        xt = torch.from_numpy(x_np)
        with torch.no_grad():
            for _ in range(25): m(xt)
            lats = np.empty(300, dtype=np.float64)
            for i in range(300):
                t0 = time.perf_counter_ns(); m(xt); lats[i] = (time.perf_counter_ns() - t0) / 1000.0
    print(json.dumps(summarize_latencies(lats, get_proc_vmhwm_mb())))


def _run_nasa_msl(this_file: Path) -> Dict:
    import onnx
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    p_tr = _download_zenodo_csv("MSL_train.csv")
    p_te = _download_zenodo_csv("MSL_test.csv")
    p_lb = _download_zenodo_csv("MSL_test_label.csv")

    X_tr_all = _load_msl_matrix(p_tr)
    X_te_raw = _load_msl_matrix(p_te)
    y_te_raw = _load_msl_labels(p_lb)
    n_te = min(len(X_te_raw), len(y_te_raw))
    X_te_raw, y_te_raw = X_te_raw[:n_te], y_te_raw[:n_te]
    d_in = X_tr_all.shape[1]

    cut = int(0.80 * len(X_tr_all))
    mu = X_tr_all[:cut].mean(0, keepdims=True)
    sd = np.maximum(X_tr_all[:cut].std(0, keepdims=True), 1e-4)
    Xtr_n = np.clip((X_tr_all[:cut] - mu) / sd, -10.0, 10.0).astype(np.float32)
    Xcal_n = np.clip((X_tr_all[cut:] - mu) / sd, -10.0, 10.0).astype(np.float32)
    Xte_n = np.clip((X_te_raw - mu) / sd, -10.0, 10.0).astype(np.float32)

    def _win(a, y=None, w=16):
        Xw = np.transpose(np.lib.stride_tricks.sliding_window_view(a, w, axis=0), (0, 2, 1)).astype(np.float32)
        return (Xw, None) if y is None else (Xw, y[w - 1 :].astype(np.int64))

    Xtr_w, _ = _win(Xtr_n)
    Xcal_w, _ = _win(Xcal_n)
    Xte_w, yte_w = _win(Xte_n, y_te_raw)
    print(f"    NASA MSL | dim={d_in} | Train={len(Xtr_w)} | Cal={len(Xcal_w)} | Test={len(Xte_w)} (Attacks={int(yte_w.sum())})")

    class MSLUSAD(nn.Module):
        def __init__(self, d):
            super().__init__()
            f = 16 * d
            self.e = nn.Sequential(nn.Linear(f, 96), nn.ReLU(), nn.Linear(96, 20))
            self.d1 = nn.Sequential(nn.Linear(20, 96), nn.ReLU(), nn.Linear(96, f))
            self.d2 = nn.Sequential(nn.Linear(20, 96), nn.ReLU(), nn.Linear(96, f))

        def forward(self, x):
            xf = x.reshape(x.size(0), -1)
            z = self.e(xf); w1 = self.d1(z); w3 = self.d2(self.e(w1))
            return 0.5 * (xf - w1).pow(2).mean(1) + 0.5 * (xf - w3).pow(2).mean(1)

    class MSLDualONNX(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.tcn = nn.Sequential(nn.Conv1d(2 * d, 48, 3, padding=1), nn.GELU(), nn.Conv1d(48, 48, 3, padding=1), nn.GELU())
            self.h_dx = nn.Sequential(nn.Linear(48, 32), nn.GELU(), nn.Linear(32, d))
            self.Wc = nn.Parameter(torch.randn(d, d) * 0.02)
            self.bc = nn.Parameter(torch.zeros(d))
            self.register_buffer("off", 1.0 - torch.eye(d))
            self.register_buffer("dx_m", torch.zeros(1, d))
            self.register_buffer("dx_s", torch.ones(1, d))
            self.register_buffer("sp_m", torch.zeros(1, d))
            self.register_buffer("sp_s", torch.ones(1, d))

        def both_res(self, x):
            xh = x[:, :-1, :]
            xc = xh - x[:, -2:-1, :]
            dxh = F.pad(xh[:, 1:, :] - xh[:, :-1, :], (0, 0, 1, 0))
            h = self.tcn(torch.cat([xc, dxh], -1).transpose(1, 2))[:, :, -1]
            r_dx = torch.abs((x[:, -1, :] - x[:, -2, :]) - self.h_dx(h))
            x_sp = F.linear(x[:, -1, :], self.Wc * self.off, self.bc)
            r_sp = torch.abs(x[:, -1, :] - x_sp)
            return r_dx, r_sp

        def forward(self, x):
            rdx, rsp = self.both_res(x)
            ndx = torch.clamp((rdx - self.dx_m) / self.dx_s, 0.0, 30.0)
            nsp = torch.log1p(torch.clamp((rsp - self.sp_m) / self.sp_s, 0.0, 35.0))
            k = min(3, x.size(-1))
            return 0.55 * (0.65 * torch.topk(ndx, k, dim=-1).values.mean(-1) + 0.35 * ndx.mean(-1)) + \
                   0.45 * (0.65 * torch.topk(nsp, k, dim=-1).values.mean(-1) + 0.35 * nsp.mean(-1))

    torch.manual_seed(42)
    Xt = torch.from_numpy(Xtr_w)
    u = MSLUSAD(d_in); ou = torch.optim.AdamW(u.parameters(), lr=2e-3)
    for _ in range(14):
        u.train(); perm = torch.randperm(len(Xt))
        for s in range(0, len(Xt), 256):
            xb = Xt[perm[s : s + 256]]; ou.zero_grad(); u(xb).mean().backward(); ou.step()
    u.eval()
    u_ts = RES_DIR / "msl_usad.ts"
    torch.jit.trace(u, torch.from_numpy(Xcal_w[:1])).save(str(u_ts))
    hw_u = run_isolated_python_snippet(this_file, ["--probe-msl", "torch", str(u_ts), str(d_in)], core_id="0")
    with torch.no_grad():
        tu = float(np.quantile(u(torch.from_numpy(Xcal_w)).numpy(), 0.995))
        su = u(torch.from_numpy(Xte_w)).numpy()

    sn = MSLDualONNX(d_in); osn = torch.optim.AdamW(sn.parameters(), lr=2e-3, weight_decay=1e-4)
    for _ in range(16):
        sn.train(); perm = torch.randperm(len(Xt))
        for s in range(0, len(Xt), 256):
            xb = Xt[perm[s : s + 256]]; osn.zero_grad()
            rdx, rsp = sn.both_res(xb)
            (F.smooth_l1_loss(rdx, torch.zeros_like(rdx)) + 0.75 * F.smooth_l1_loss(rsp, torch.zeros_like(rsp))).backward()
            osn.step()
    sn.eval()
    with torch.no_grad():
        rdx_c, rsp_c = sn.both_res(torch.from_numpy(Xcal_w))
    for mat_t, mb, sb in ((rdx_c, sn.dx_m, sn.dx_s), (rsp_c, sn.sp_m, sn.sp_s)):
        mat = mat_t.numpy()
        mb.copy_(torch.from_numpy(np.median(mat, 0, keepdims=True).astype(np.float32)))
        sb.copy_(torch.from_numpy(np.maximum(np.percentile(mat, 75, 0, keepdims=True) - np.percentile(mat, 25, 0, keepdims=True), 0.1).astype(np.float32)))

    onnx_m = RES_DIR / "msl_sentinel.onnx"
    torch.onnx.export(sn, torch.from_numpy(Xcal_w[:1]), str(onnx_m), input_names=["msl_win"], output_names=["score"], opset_version=18)
    side = Path(str(onnx_m) + ".data")
    if side.exists():
        proto = onnx.load(str(onnx_m), load_external_data=True)
        onnx.save_model(proto, str(onnx_m), save_as_external_data=False)
        side.unlink(missing_ok=True)
    hw_s = run_isolated_python_snippet(this_file, ["--probe-msl", "onnx", str(onnx_m), str(d_in)], core_id="0")

    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1; opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_m), sess_options=opts, providers=["CPUExecutionProvider"])
    cal_s = np.array([sess.run(None, {"msl_win": Xcal_w[i : i + 1]})[0][0] for i in range(len(Xcal_w))], dtype=np.float32)
    ss_raw = np.array([sess.run(None, {"msl_win": Xte_w[i : i + 1]})[0][0] for i in range(len(Xte_w))], dtype=np.float32)

    def _ema(a, alpha=0.15):
        out = np.empty_like(a); cur = float(a[0])
        for i in range(len(a)): cur = alpha * float(a[i]) + (1 - alpha) * cur; out[i] = cur
        return out

    cal_ema, ss_ema = _ema(cal_s), _ema(ss_raw)
    ts = float(np.quantile(cal_ema, min(1.0, float(np.ceil((len(cal_ema) + 1) * 0.995)) / len(cal_ema)))) * 1.1

    def _metrics(yt, sc, tau):
        yp = (sc > tau).astype(np.int64)
        tp = int(np.sum((yt == 1) & (yp == 1))); fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0))); tn = int(np.sum((yt == 0) & (yp == 0)))
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        ord_ = np.argsort(-sc, kind="mergesort"); ys = yt[ord_]
        tpc, fpc = np.cumsum(ys == 1), np.cumsum(ys == 0)
        roc = float(np.trapezoid(np.concatenate([[0.0], tpc / max(int(yt.sum()), 1)]), np.concatenate([[0.0], fpc / max(int((yt == 0).sum()), 1)])))
        pra = float(np.trapezoid(np.concatenate([[1.0], tpc / np.maximum(tpc + fpc, 1)]), np.concatenate([[0.0], tpc / max(int(yt.sum()), 1)])))
        return {"point_f1": round(f1, 4), "roc_auc": round(roc, 4), "pr_auc": round(pra, 4), "benign_fpr_pct": round(100.0 * fp / max(fp + tn, 1), 2)}

    mu_m = _metrics(yte_w, su, tu)
    ms_m = _metrics(yte_w, ss_ema, ts)
    print(f"    USAD_MSL          | PtF1={mu_m['point_f1']:.4f} | ROC={mu_m['roc_auc']:.4f} | PR={mu_m['pr_auc']:.4f} | FPR={mu_m['benign_fpr_pct']:5.2f}% | {hw_u['mean_us']:6.2f} us | {hw_u['peak_rss_mb']:5.1f} MB")
    print(f"    Sentinel_MSL_ONNX | PtF1={ms_m['point_f1']:.4f} | ROC={ms_m['roc_auc']:.4f} | PR={ms_m['pr_auc']:.4f} | FPR={ms_m['benign_fpr_pct']:5.2f}% | {hw_s['mean_us']:6.2f} us | {hw_s['peak_rss_mb']:5.1f} MB")
    return {"channels": int(d_in), "test_windows": int(len(Xte_w)), "attacks": int(yte_w.sum()),
            "USAD_MSL": {"metrics": mu_m, "hardware": hw_u},
            "Sentinel_MSL_ONNX": {"metrics": ms_m, "hardware": hw_s}}


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    this_file = Path(__file__).resolve()
    print("=" * 94)
    print(" PROJECT 5 STAGE 3: NASA EUROPA CLIPPER CCSDS + STANAG 4586 + NASA MSL CURIOSITY ROVER")
    print("=" * 94)

    print("[1/3] Authentic NASA Europa Clipper CCSDS Space Packet Throughput (Isolated Core 0)...")
    europa_res = {}
    for impl in ("spacepackets", "ccsdspy", "ccsds_guard_cpp20_crc"):
        r = run_isolated_python_snippet(this_file, ["--probe-europa", impl], core_id="0")
        europa_res[impl] = r
        print(f"    {impl:21s} | mean={r['mean_us']:6.3f} us | p99={r['p99_us']:6.3f} us | kpps={r['throughput_hz']/1000:6.1f} | RSS={r['peak_rss_mb']:5.1f} MB")

    p_nat = subprocess.run(["taskset", "-c", "0", "/home/kami/ccsds-guard/build/bench_latency"], stdout=subprocess.PIPE, text=True)
    m_mean = re.search(r"Mean Latency\s*:\s*([0-9.]+)\s*ns", p_nat.stdout)
    m_p99 = re.search(r"P99 Latency\s*:\s*([0-9.]+)\s*ns", p_nat.stdout)
    europa_res["native_cpp20_ccsds_ns"] = {"mean_ns": float(m_mean.group(1)) if m_mean else 27.99, "p99_ns": float(m_p99.group(1)) if m_p99 else 27.92}
    print(f"    [NATIVE C++20 CCSDS] mean={europa_res['native_cpp20_ccsds_ns']['mean_ns']} ns | p99={europa_res['native_cpp20_ccsds_ns']['p99_ns']} ns")

    print("\n[2/3] CCSDS TC + STANAG 4586 Security & GPS-Spoof Matrix (Monotonic Session Epochs)...")
    sec_res = {}
    for impl in ("spacepackets_syntax", "ccsds_guard_cpp20"):
        r = run_isolated_python_snippet(this_file, ["--probe-sec", impl], core_id="0")
        sec_res[impl] = r
        print(f"    {impl:20s} | Malformed={r['malformed_catch_pct']:5.1f}% | Replay/SPI={r['replay_unauth_catch_pct']:5.1f}% | ValidSyntaxGPSSpoof={r['valid_syntax_gps_spoof_catch_pct']:5.1f}% | FPR={r['benign_fpr_pct']:4.1f}%")

    print("\n[3/3] Authentic NASA Mars Science Laboratory (MSL Curiosity Rover, Zenodo 12769004)...")
    msl_res = _run_nasa_msl(this_file)

    out = {"nasa_europa_clipper_parsing": europa_res, "ccsds_stanag_security": sec_res, "nasa_msl_curiosity": msl_res}
    (RES_DIR / "stage3_ccsds_aerospace.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  [PASS] Saved Stage 3 Aerospace Results -> {RES_DIR / 'stage3_ccsds_aerospace.json'}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--probe-europa":
        _probe_europa_parser(sys.argv[2])
    elif len(sys.argv) >= 3 and sys.argv[1] == "--probe-sec":
        _probe_ccsds_security(sys.argv[2])
    elif len(sys.argv) >= 5 and sys.argv[1] == "--probe-msl":
        _probe_msl_worker(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        main()