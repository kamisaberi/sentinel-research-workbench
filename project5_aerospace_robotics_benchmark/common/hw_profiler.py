#!/usr/bin/env python3
"""
Isolated `taskset -c 0` Latency & Kernel Peak RSS (`VmHWM`) Profiler for Project 5:
  Supports nanosecond native C++20 probes, ONNX Runtime (1-thread), OSQP, CVXPY, SciPy,
  spacepackets, ccsdspy, and python-can without cross-process memory contamination.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def get_proc_vmhwm_mb() -> float:
    try:
        for ln in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if ln.startswith("VmHWM:"):
                return round(float(ln.split()[1]) / 1024.0, 2)
    except Exception:
        pass
    return 0.0


def summarize_latencies(lat_us: np.ndarray, rss_mb: float, extra: Dict | None = None) -> Dict:
    mean_us = float(np.mean(lat_us))
    out = {
        "mean_us": round(mean_us, 4),
        "p50_us": round(float(np.percentile(lat_us, 50)), 4),
        "p95_us": round(float(np.percentile(lat_us, 95)), 4),
        "p99_us": round(float(np.percentile(lat_us, 99)), 4),
        "p999_us": round(float(np.percentile(lat_us, 99.9)), 4),
        "throughput_hz": round(1_000_000.0 / max(mean_us, 1e-6), 1),
        "peak_rss_mb": round(rss_mb, 2),
    }
    if extra:
        out.update(extra)
    return out


def measure_in_process_us(fn: Callable, n_warmup: int = 25, n_iter: int = 500) -> Dict:
    for _ in range(n_warmup):
        fn()
    lats = np.empty(n_iter, dtype=np.float64)
    for i in range(n_iter):
        t0 = time.perf_counter_ns()
        fn()
        lats[i] = (time.perf_counter_ns() - t0) / 1000.0
    return summarize_latencies(lats, get_proc_vmhwm_mb())


def run_isolated_python_snippet(script_path: Path, args: list[str], core_id: str = "0") -> Dict:
    cmd = ["taskset", "-c", str(core_id), sys.executable, str(script_path)] + [str(a) for a in args]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = str(ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, timeout=240)
    if proc.returncode != 0:
        raise RuntimeError(f"Isolated probe failed ({script_path.name} {args}):\n{proc.stderr}")
    json_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    return json.loads(json_lines[-1])