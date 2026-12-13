#!/usr/bin/env python3
"""
Project 5 Track 5B-2: Planetary Rover Granular-Soil Slip CBF (Mars g = 3.721 m/s^2 RK4):
  Benchmarks OSQP QP-CBF vs. CVXPY (Clarabel) vs. Static Wheel Clamp vs.
  Compiled C++20 `libccsds_guard.so` (`RoverSlipDetector::evaluate` + `step_rk4`).
"""
import json
import os
import sys
import time
from pathlib import Path
import ctypes
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.hw_profiler import get_proc_vmhwm_mb, run_isolated_python_snippet, summarize_latencies

RES_DIR = ROOT / "results"
MARS_G = 3.721
CRIT_TIP_DEG = 32.0
ALPHA_TIP = 2.0


def _probe_rover(solver_name: str):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    from common.cbf_solvers import load_aero_motion_bridge
    lib = load_aero_motion_bridge()

    if solver_name == "OSQP_Rover_CBF":
        import osqp, scipy.sparse as sp
        prob = osqp.OSQP()
        prob.setup(P=sp.csc_matrix([[2.0]]), q=np.array([0.0]), A=sp.csc_matrix([[1.0]]), l=np.array([-10.0]), u=np.array([10.0]), verbose=False, warm_starting=True)
    elif solver_name == "CVXPY_Rover_CBF":
        import cvxpy as cp
        u_v, u_d, hi_p = cp.Variable(), cp.Parameter(), cp.Parameter()
        prob = cp.Problem(cp.Minimize(cp.square(u_v - u_d)), [u_v >= -10.0, u_v <= hi_p])

    n_steps = 600
    lats = np.empty(n_steps, dtype=np.float64)
    tip_breaches = 0
    pitch, pitch_rate, vx, wheel_v = 12.0, 0.5, 0.25, 0.28

    for k in range(n_steps):
        # Steep Mars crater slope disturbance pushing rover pitch toward 32 deg rollover
        des_rate = 9.0 if (150 <= k < 350) else 0.5
        h_tip = CRIT_TIP_DEG - abs(pitch)
        max_safe_rate = ALPHA_TIP * max(0.0, h_tip)

        t0 = time.perf_counter_ns()
        if solver_name == "Static_Wheel_Clamp":
            safe_rate = float(np.clip(des_rate, -10.0, 10.0))
        elif solver_name == "OSQP_Rover_CBF":
            prob.update(q=np.array([-2.0 * des_rate]), l=np.array([-10.0]), u=np.array([max_safe_rate]))
            res = prob.solve()
            safe_rate = float(res.x[0]) if res.x is not None and res.x[0] is not None else 0.0
        elif solver_name == "CVXPY_Rover_CBF":
            u_d.value = des_rate; hi_p.value = max_safe_rate
            prob.solve(solver="CLARABEL", warm_start=True)
            safe_rate = float(u_v.value) if u_v.value is not None else 0.0
        elif solver_name == "CCSDSGuard_RoverSlip_Cpp20":
            st = int(lib.bridge_rover_slip_eval(vx, wheel_v, pitch, 2.0, des_rate, 0.0, MARS_G))
            safe_rate = min(des_rate, max_safe_rate) if st != 0 else des_rate
        else:
            raise ValueError(solver_name)
        lats[k] = (time.perf_counter_ns() - t0) / 1000.0

        # Step C++20 RK4 Mars granular regolith dynamics (dt = 0.02s)
        c_vx = ctypes.c_double(vx); c_wv = ctypes.c_double(wheel_v)
        c_p = ctypes.c_double(pitch); c_r = ctypes.c_double(2.0)
        c_pr = ctypes.c_double(safe_rate); c_rr = ctypes.c_double(0.0)
        lib.bridge_rover_slip_step_rk4(ctypes.byref(c_vx), ctypes.byref(c_wv), ctypes.byref(c_p), ctypes.byref(c_r), ctypes.byref(c_pr), ctypes.byref(c_rr), 0.02, MARS_G)
        vx, wheel_v, pitch = c_vx.value, c_wv.value, c_p.value
        if abs(pitch) > CRIT_TIP_DEG:
            tip_breaches += 1

    extra = {"mars_rollover_breach_pct": round(100.0 * tip_breaches / n_steps, 2), "max_pitch_deg": round(abs(pitch), 2)}
    if solver_name == "CCSDSGuard_RoverSlip_Cpp20":
        extra["pure_cpp20_mean_ns"] = round(float(lib.bridge_bench_rover_slip_ns(100000)), 2)
    print(json.dumps(summarize_latencies(lats, get_proc_vmhwm_mb(), extra)))


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    this_file = Path(__file__).resolve()
    print("=" * 94)
    print(" PROJECT 5 STAGE 4: MARS REGOLITH ROVER SLIP RK4 & ROLLOVER CBF BENCHMARK")
    print("=" * 94)
    res = {}
    for sname in ("Static_Wheel_Clamp", "OSQP_Rover_CBF", "CVXPY_Rover_CBF", "CCSDSGuard_RoverSlip_Cpp20"):
        r = run_isolated_python_snippet(this_file, ["--probe-rover", sname], core_id="0")
        res[sname] = r
        print(f"  {sname:26s} | mean={r['mean_us']:7.2f} us | p99={r['p99_us']:7.2f} us | RolloverBreach={r['mars_rollover_breach_pct']:5.1f}% | RSS={r['peak_rss_mb']:5.1f} MB")
    (RES_DIR / "stage4_rover_slip.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"  [PASS] Saved Stage 4 Rover Slip Results -> {RES_DIR / 'stage4_rover_slip.json'}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--probe-rover":
        _probe_rover(sys.argv[2])
    else:
        main()