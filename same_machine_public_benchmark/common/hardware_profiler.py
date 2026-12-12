#!/usr/bin/env python3
"""
True Same-Machine Hardware & Determinism Profiler:
  - Spawns isolated `taskset -c 0` (single-core) child processes to measure uncontaminated
    kernel Peak RSS (`VmHWM` from /proc/self/status) and P50/P95/P99/P99.9 streaming latency.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict
import numpy as np

PYTHON_BIN = sys.executable


def get_proc_vmhwm_mb() -> float:
    """Reads kernel high-water-mark RSS (`VmHWM`) directly from /proc/self/status."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                kb = float(line.split()[1])
                return round(kb / 1024.0, 2)
    except Exception:
        pass
    return 0.0


def _summarize_latencies(lat_us: np.ndarray, peak_rss_mb: float, artifact_kb: float) -> Dict:
    mean_us = float(np.mean(lat_us))
    p50_us = float(np.percentile(lat_us, 50))
    p95_us = float(np.percentile(lat_us, 95))
    p99_us = float(np.percentile(lat_us, 99))
    p999_us = float(np.percentile(lat_us, 99.9))
    wps = 1_000_000.0 / max(mean_us, 1e-3)
    plc_pct = 100.0 * (p99_us / 10_000.0)  # % of 10 ms (10,000 us) PLC scan budget
    return {
        "mean_us": round(mean_us, 2),
        "p50_us": round(p50_us, 2),
        "p95_us": round(p95_us, 2),
        "p99_us": round(p99_us, 2),
        "p999_us": round(p999_us, 2),
        "throughput_win_s": round(wps, 1),
        "plc_10ms_budget_p99_pct": round(plc_pct, 3),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "artifact_kb": round(artifact_kb, 2),
    }


def _probe_worker(kind: str, artifact_path: str, seq_len: int, n_ch: int, n_iter: int):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    x_np = np.zeros((1, seq_len, n_ch), dtype=np.float32)

    if kind == "onnx":
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(artifact_path, sess_options=opts, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        for _ in range(25):
            sess.run(None, {in_name: x_np})
        lats = []
        for _ in range(n_iter):
            t0 = time.perf_counter_ns()
            sess.run(None, {in_name: x_np})
            lats.append((time.perf_counter_ns() - t0) / 1000.0)
        p = Path(artifact_path)
        sz_b = p.stat().st_size + (Path(artifact_path + ".data").stat().st_size if Path(artifact_path + ".data").exists() else 0)
    elif kind == "torch":
        import torch
        torch.set_num_threads(1)
        model = torch.jit.load(artifact_path, map_location="cpu") if artifact_path.endswith(".ts") else torch.load(artifact_path, map_location="cpu", weights_only=False)
        model.eval()
        xt = torch.from_numpy(x_np)
        with torch.no_grad():
            for _ in range(25):
                model(xt)
            lats = []
            for _ in range(n_iter):
                t0 = time.perf_counter_ns()
                model(xt)
                lats.append((time.perf_counter_ns() - t0) / 1000.0)
        sz_b = Path(artifact_path).stat().st_size
    else:
        raise ValueError(f"Unknown probe kind: {kind}")

    res = _summarize_latencies(np.array(lats, dtype=np.float64), get_proc_vmhwm_mb(), sz_b / 1024.0)
    print(json.dumps(res))


def run_isolated_cpu_probe(
    kind: str,
    artifact_path: Path,
    seq_len: int,
    n_ch: int,
    core_id: str = "0",
    n_iter: int = 300,
) -> Dict:
    """
    Executes single-threaded streaming inference inside an isolated `taskset -c <core_id>`
    subprocess and returns uncontaminated latency percentiles & kernel Peak RSS (MB).
    """
    cmd = [
        "taskset", "-c", str(core_id),
        PYTHON_BIN, str(Path(__file__).resolve()),
        "--probe", kind, str(artifact_path), str(seq_len), str(n_ch), str(n_iter),
    ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"Isolated CPU probe failed for {artifact_path.name}:\n{proc.stderr}")
    last_line = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1]
    return json.loads(last_line)


if __name__ == "__main__":
    if len(sys.argv) >= 7 and sys.argv[1] == "--probe":
        _probe_worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]))