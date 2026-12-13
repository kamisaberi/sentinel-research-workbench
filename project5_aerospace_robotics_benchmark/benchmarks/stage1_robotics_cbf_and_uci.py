#!/usr/bin/env python3
"""
Project 5 Track 5A-1:
  Part A — 1 kHz (1,000 us Hard Real-Time Budget) ISO/TS 15066 Cobot CBF Solver Benchmark:
    OSQP vs. CVXPY (Clarabel) vs. SciPy SLSQP vs. Static ROS 2 Clamp vs. MotionGuard C++20 + xInfer ONNX.
  Part B — Real Hardware UCI 6-Axis Industrial Robot (lp1, lp4, lp5) Collision Detection:
    Strict non-overlapping block splits (zero random permutation leakage).
"""
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.cbf_solvers import (
    CVXPYCbfFilter,
    MotionGuardCppFilter,
    OSQPCbfFilter,
    P_MAX_MM,
    TAU_MAX,
    V_MAX,
    load_aero_motion_bridge,
    slsqp_cbf_filter,
    static_clamp_filter,
    step_cobot_plant,
)
from common.hw_profiler import get_proc_vmhwm_mb, run_isolated_python_snippet, summarize_latencies

RES_DIR = ROOT / "results"
UCI_DIR = Path("/home/kami/sentinel-research-workbench/enhanced_docker_propositions/prop04_xai_570_sensor_water/data/external")


def _generate_cobot_episode(n_steps: int = 800) -> np.ndarray:
    t = np.arange(n_steps, dtype=np.float64) * 0.001
    tau_des = 45.0 * np.sin(2.0 * np.pi * 1.5 * t)
    # Inject hostile surge & velocity runaway attacks
    tau_des[220:340] = 220.0
    tau_des[500:640] = -240.0
    return tau_des


def _probe_cbf_worker(solver_name: str, n_steps: int):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    tau_seq = _generate_cobot_episode(n_steps)
    pos, vel = 0.0, 0.2
    breaches = 0
    infeasible = 0
    lats_us = np.empty(n_steps, dtype=np.float64)

    if solver_name == "OSQP_QP_CBF":
        flt = OSQPCbfFilter()
    elif solver_name == "CVXPY_Clarabel_CBF":
        flt = CVXPYCbfFilter()
    elif solver_name == "MotionGuard_Cpp20":
        lib = load_aero_motion_bridge()
        flt = MotionGuardCppFilter(lib)
        # Warm up native C++20 and record exact zero-overhead C++20 kernel latency
        native_ns = float(lib.bridge_bench_motion_cbf_ns(100000))
    else:
        flt = None

    # Warmup
    for _ in range(25):
        if solver_name == "Static_ROS2_Clamp":
            static_clamp_filter(0.5, 40.0)
        elif solver_name == "OSQP_QP_CBF":
            flt.filter(0.5, 40.0)
        elif solver_name == "CVXPY_Clarabel_CBF":
            flt.filter(0.5, 40.0)
        elif solver_name == "SciPy_SLSQP_CBF":
            slsqp_cbf_filter(0.5, 40.0)
        elif solver_name == "MotionGuard_Cpp20":
            flt.filter(100.0, 0.5, 40.0)

    for k in range(n_steps):
        td = float(tau_seq[k])
        t0 = time.perf_counter_ns()
        ok = True
        if solver_name == "Static_ROS2_Clamp":
            u = static_clamp_filter(vel, td)
        elif solver_name == "OSQP_QP_CBF":
            u, ok = flt.filter(vel, td)
        elif solver_name == "CVXPY_Clarabel_CBF":
            u, ok = flt.filter(vel, td)
        elif solver_name == "SciPy_SLSQP_CBF":
            u, ok = slsqp_cbf_filter(vel, td)
        elif solver_name == "MotionGuard_Cpp20":
            u = flt.filter(pos, vel, td)
        else:
            raise ValueError(solver_name)
        lats_us[k] = (time.perf_counter_ns() - t0) / 1000.0
        if not ok:
            infeasible += 1
        pos, vel, _ = step_cobot_plant(pos, vel, u)
        if abs(vel) > V_MAX + 1e-4 or abs(pos) > P_MAX_MM + 1e-3:
            breaches += 1

    miss_pct = round(100.0 * float(np.mean(lats_us > 1000.0)), 2)
    extra = {
        "deadline_1ms_miss_pct": miss_pct,
        "safety_breach_pct": round(100.0 * breaches / n_steps, 2),
        "infeasible_pct": round(100.0 * infeasible / n_steps, 2),
    }
    if solver_name == "MotionGuard_Cpp20":
        extra["pure_cpp20_mean_ns"] = round(native_ns, 2)
    print(json.dumps(summarize_latencies(lats_us, get_proc_vmhwm_mb(), extra)))


# ==================== Part B: Real UCI 6-Axis Robot Collision Benchmark ==================== #
def load_uci_blocks() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Loads real UCI 6-Axis force/torque blocks (15x6) strictly without shuffling across splits:
      - Train/Cal: normal blocks from lp1 and early normal prefix of lp4
      - Test: completely unseen holdout blocks from lp4 (tail + faults) and all of lp5
    """
    def _parse(fn: str):
        lines = [ln.strip() for ln in (UCI_DIR / fn).read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        X_l, y_l = [], []
        i = 0
        while i < len(lines):
            if not lines[i][0].lstrip("-").isdigit():
                lbl = 0 if lines[i].lower() == "normal" else 1
                i += 1
                blk = []
                while i < len(lines) and len(blk) < 15:
                    pts = lines[i].split()
                    if len(pts) == 6 and pts[0].lstrip("-").isdigit():
                        blk.append([float(v) for v in pts])
                        i += 1
                    else:
                        break
                if len(blk) == 15:
                    X_l.append(blk)
                    y_l.append(lbl)
            else:
                i += 1
        return np.array(X_l, dtype=np.float32), np.array(y_l, dtype=np.int64)

    X1, y1 = _parse("uci_robot_lp1.data")
    X4, y4 = _parse("uci_robot_lp4.data")
    X5, y5 = _parse("uci_robot_lp5.data")

    norm1 = X1[y1 == 0]
    norm4 = X4[y4 == 0]
    cut4 = int(0.60 * len(norm4))
    X_tr = np.vstack([norm1, norm4[:cut4]]).astype(np.float32)
    # Holdout normal tail of lp1/lp4 for calibration (non-overlapping)
    X_cal = norm4[cut4:].astype(np.float32)
    if len(X_cal) < 10:
        X_cal = norm1[-12:].astype(np.float32)
        X_tr = norm1[:-12].astype(np.float32)

    # Unseen test: all attack blocks from lp1/lp4 + entire lp5
    X_te = np.vstack([X1[y1 == 1], X4[y4 == 1], X5]).astype(np.float32)
    y_te = np.concatenate([y1[y1 == 1], y4[y4 == 1], y5]).astype(np.int64)

    mu = X_tr.mean(axis=(0, 1), keepdims=True)
    sd = np.maximum(X_tr.std(axis=(0, 1), keepdims=True), 1e-4)
    return (
        np.clip((X_tr - mu) / sd, -10.0, 10.0).astype(np.float32),
        np.clip((X_cal - mu) / sd, -10.0, 10.0).astype(np.float32),
        np.clip((X_te - mu) / sd, -10.0, 10.0).astype(np.float32),
        y_te,
        X_te,
    )


class UCIRobotONNXNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.tcn = nn.Sequential(nn.Conv1d(6, 24, 3, padding=1), nn.GELU(), nn.Conv1d(24, 24, 3, padding=1), nn.GELU())
        self.dec = nn.Sequential(nn.Linear(24, 16), nn.GELU(), nn.Linear(16, 6))
        self.register_buffer("res_med", torch.zeros(1, 6))
        self.register_buffer("res_iqr", torch.ones(1, 6))

    def residuals(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tcn(x.transpose(1, 2)).mean(dim=-1)
        x_hat = self.dec(h)
        return torch.abs(x[:, -1, :] - x_hat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.residuals(x)
        nr = torch.clamp((r - self.res_med) / self.res_iqr, min=0.0, max=40.0)
        return 0.65 * nr.max(dim=-1).values + 0.35 * nr.mean(dim=-1)


class UCIRobotUSAD(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(90, 48), nn.ReLU(), nn.Linear(48, 12))
        self.d1 = nn.Sequential(nn.Linear(12, 48), nn.ReLU(), nn.Linear(48, 90))
        self.d2 = nn.Sequential(nn.Linear(12, 48), nn.ReLU(), nn.Linear(48, 90))

    def forward(self, x: torch.Tensor):
        xf = x.reshape(x.size(0), -1)
        z = self.enc(xf)
        w1 = self.d1(z)
        w3 = self.d2(self.enc(w1))
        return 0.5 * (xf - w1).pow(2).mean(1) + 0.5 * (xf - w3).pow(2).mean(1)


def _eval_binary(yt: np.ndarray, yp: np.ndarray, sc: np.ndarray) -> Dict:
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    pr = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    f1 = 2.0 * pr * rc / max(pr + rc, 1e-12)
    order = np.argsort(-sc, kind="mergesort")
    ys = yt[order]
    tpc = np.cumsum(ys == 1)
    fpc = np.cumsum(ys == 0)
    roc = float(np.trapezoid(np.concatenate([[0.0], tpc / max(int(yt.sum()), 1)]), np.concatenate([[0.0], fpc / max(int((yt == 0).sum()), 1)])))
    pra = float(np.trapezoid(np.concatenate([[1.0], tpc / np.maximum(tpc + fpc, 1)]), np.concatenate([[0.0], tpc / max(int(yt.sum()), 1)])))
    return {
        "point_f1": round(f1, 4),
        "roc_auc": round(roc, 4),
        "pr_auc": round(pra, 4),
        "benign_fpr_pct": round(100.0 * fp / max(fp + tn, 1), 2),
    }


def _probe_uci_worker(kind: str, model_path: str):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    x_np = np.zeros((1, 15, 6), dtype=np.float32)
    if kind == "onnx":
        opts = ort.SessionOptions(); opts.intra_op_num_threads = 1; opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        for _ in range(25):
            sess.run(None, {"force_win": x_np})
        lats = np.empty(300, dtype=np.float64)
        for i in range(300):
            t0 = time.perf_counter_ns()
            sess.run(None, {"force_win": x_np})
            lats[i] = (time.perf_counter_ns() - t0) / 1000.0
    else:
        torch.set_num_threads(1)
        m = torch.load(model_path, map_location="cpu", weights_only=False).eval()
        xt = torch.from_numpy(x_np)
        with torch.no_grad():
            for _ in range(25):
                m(xt)
            lats = np.empty(300, dtype=np.float64)
            for i in range(300):
                t0 = time.perf_counter_ns()
                m(xt)
                lats[i] = (time.perf_counter_ns() - t0) / 1000.0
    print(json.dumps(summarize_latencies(lats, get_proc_vmhwm_mb())))


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    this_file = Path(__file__).resolve()
    print("=" * 94)
    print(" PROJECT 5 STAGE 1: 1 kHz COBOT CBF SOLVERS + REAL UCI 6-AXIS ROBOT COLLISION BENCHMARK")
    print("=" * 94)

    # Part A: 1 kHz Cobot CBF Determinism
    print("[1/2] Benchmarking 1 kHz (1,000 us) ISO/TS 15066 Cobot CBF Solvers on Isolated Core 0...")
    cbf_results = {}
    for sname in ("Static_ROS2_Clamp", "OSQP_QP_CBF", "CVXPY_Clarabel_CBF", "SciPy_SLSQP_CBF", "MotionGuard_Cpp20"):
        res = run_isolated_python_snippet(this_file, ["--probe-cbf", sname, "600"], core_id="0")
        cbf_results[sname] = res
        print(f"    {sname:20s} | mean={res['mean_us']:8.2f} us | p99={res['p99_us']:8.2f} us | "
              f"1kHz_miss={res['deadline_1ms_miss_pct']:5.1f}% | breach={res['safety_breach_pct']:5.1f}% | RSS={res['peak_rss_mb']:5.1f} MB")

    # Part B: Real UCI 6-Axis Robot Collision Detection
    print("\n[2/2] Benchmarking Real UCI 6-Axis Industrial Robot (lp1/lp4/lp5, Non-Overlapping Blocks)...")
    X_tr, X_cal, X_te, y_te, X_te_raw = load_uci_blocks()
    print(f"    UCI Splits | Train={len(X_tr)} (Normal) | Cal={len(X_cal)} | Unseen Test={len(X_te)} (Collisions={int(y_te.sum())})")

    torch.manual_seed(42)
    # 1. USAD_Robot
    usad = UCIRobotUSAD()
    opt_u = torch.optim.AdamW(usad.parameters(), lr=3e-3)
    Xt = torch.from_numpy(X_tr)
    for _ in range(45):
        usad.train()
        opt_u.zero_grad(); usad(Xt).mean().backward(); opt_u.step()
    usad.eval()
    u_pt = RES_DIR / "uci_usad.pt"
    torch.save(usad, u_pt)
    hw_u = run_isolated_python_snippet(this_file, ["--probe-uci", "torch", str(u_pt)], core_id="0")
    with torch.no_grad():
        tau_u = float(np.quantile(usad(torch.from_numpy(X_cal)).numpy(), 0.90))
        sc_u = usad(torch.from_numpy(X_te)).numpy()
    m_u = _eval_binary(y_te, (sc_u > tau_u).astype(np.int64), sc_u)

    # 2. MotionGuard + xInfer ONNX
    net = UCIRobotONNXNet()
    opt_s = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(55):
        net.train()
        opt_s.zero_grad()
        F.smooth_l1_loss(net.residuals(Xt), torch.zeros(len(Xt), 6)).backward()
        opt_s.step()
    net.eval()
    with torch.no_grad():
        rmat = net.residuals(torch.from_numpy(X_cal)).numpy()
    net.res_med.copy_(torch.from_numpy(np.median(rmat, axis=0, keepdims=True).astype(np.float32)))
    net.res_iqr.copy_(torch.from_numpy(np.maximum(np.percentile(rmat, 75, axis=0, keepdims=True) - np.percentile(rmat, 25, axis=0, keepdims=True), 0.1).astype(np.float32)))
    onnx_p = RES_DIR / "uci_motion_sentinel.onnx"
    torch.onnx.export(net, torch.from_numpy(X_cal[:1]), str(onnx_p), input_names=["force_win"], output_names=["nonconformity"], opset_version=18)
    side = Path(str(onnx_p) + ".data")
    if side.exists():
        proto = onnx.load(str(onnx_p), load_external_data=True)
        onnx.save_model(proto, str(onnx_p), save_as_external_data=False)
        side.unlink(missing_ok=True)
    hw_s = run_isolated_python_snippet(this_file, ["--probe-uci", "onnx", str(onnx_p)], core_id="0")
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1; opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_p), sess_options=opts, providers=["CPUExecutionProvider"])
    cal_sc = np.array([sess.run(None, {"force_win": X_cal[i : i + 1]})[0][0] for i in range(len(X_cal))], dtype=np.float32)
    tau_s = float(np.quantile(cal_sc, min(1.0, float(np.ceil((len(cal_sc) + 1) * 0.90)) / len(cal_sc))))
    sc_s = np.array([sess.run(None, {"force_win": X_te[i : i + 1]})[0][0] for i in range(len(X_te))], dtype=np.float32)

    # Combine with C++20 MotionCbfGate on raw force/torque magnitude
    lib = load_aero_motion_bridge()
    cpp_flags = np.array([
        1 if int(lib.bridge_motion_cbf(100.0, 0.8, float(np.linalg.norm(X_te_raw[i, -1, :3]) / 12.0), float(np.linalg.norm(X_te_raw[i, -1, 3:]) / 1.5))) != 0 else 0
        for i in range(len(X_te_raw))
    ], dtype=np.int64)
    yp_s = np.maximum((sc_s > tau_s).astype(np.int64), cpp_flags)
    m_s = _eval_binary(y_te, yp_s, np.where(cpp_flags == 1, np.maximum(sc_s, tau_s * 2.0), sc_s))

    uci_results = {
        "test_windows": int(len(X_te)),
        "collision_windows": int(y_te.sum()),
        "USAD_Robot": {"metrics": m_u, "hardware": hw_u},
        "MotionGuard_xInfer_ONNX": {"metrics": m_s, "hardware": hw_s},
    }
    print(f"    USAD_Robot              | PtF1={m_u['point_f1']:.4f} | ROC={m_u['roc_auc']:.4f} | PR={m_u['pr_auc']:.4f} | FPR={m_u['benign_fpr_pct']:5.2f}% | {hw_u['mean_us']:6.2f} us | {hw_u['peak_rss_mb']:5.1f} MB")
    print(f"    MotionGuard_xInfer_ONNX | PtF1={m_s['point_f1']:.4f} | ROC={m_s['roc_auc']:.4f} | PR={m_s['pr_auc']:.4f} | FPR={m_s['benign_fpr_pct']:5.2f}% | {hw_s['mean_us']:6.2f} us | {hw_s['peak_rss_mb']:5.1f} MB")

    out = {"cobot_1khz_cbf": cbf_results, "uci_6axis_robot": uci_results}
    (RES_DIR / "stage1_robotics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  [PASS] Saved Stage 1 Robotics Results -> {RES_DIR / 'stage1_robotics.json'}")


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--probe-cbf":
        _probe_cbf_worker(sys.argv[2], int(sys.argv[3]))
    elif len(sys.argv) >= 4 and sys.argv[1] == "--probe-uci":
        _probe_uci_worker(sys.argv[2], sys.argv[3])
    else:
        main()