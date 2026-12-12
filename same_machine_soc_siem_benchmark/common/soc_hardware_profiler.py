#!/usr/bin/env python3
"""
Isolated Same-Machine SOC Hardware Profiler:
  - Spawns clean `taskset -c <core>` subprocesses to measure uncontaminated kernel
    Peak RSS (`VmHWM` from /proc/self/status) and P50/P95/P99/P99.9 latency.
  - Supports float32 (2D/3D) and int64 token-sequence models (DeepLog/LogAnomaly/LogRobust/NeuralLog),
    single-threaded CPU ONNX models, and native C++20 executables via os.wait4 (`ru_maxrss`).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PYTHON_BIN = sys.executable


def get_proc_vmhwm_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return round(float(line.split()[1]) / 1024.0, 2)
    except Exception:
        pass
    return 0.0


def summarize_latencies(lat_us: np.ndarray, peak_rss_mb: float, artifact_kb: float) -> Dict:
    mean_us = float(np.mean(lat_us))
    p50_us = float(np.percentile(lat_us, 50))
    p95_us = float(np.percentile(lat_us, 95))
    p99_us = float(np.percentile(lat_us, 99))
    p999_us = float(np.percentile(lat_us, 99.9))
    eps = 1_000_000.0 / max(mean_us, 1e-3)
    return {
        "mean_us": round(mean_us, 2),
        "p50_us": round(p50_us, 2),
        "p95_us": round(p95_us, 2),
        "p99_us": round(p99_us, 2),
        "p999_us": round(p999_us, 2),
        "throughput_eps": round(eps, 1),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "artifact_kb": round(artifact_kb, 2),
    }


def _make_dummy_input(shape: List[int], dtype_str: str):
    if dtype_str == "int64":
        return np.ones(shape, dtype=np.int64)
    return np.zeros(shape, dtype=np.float32)


def _probe_worker(kind: str, artifact_path: str, shape_json: str, dtype_str: str, n_iter: int):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    shape = json.loads(shape_json)
    x_np = _make_dummy_input(shape, dtype_str)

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
        model = torch.load(artifact_path, map_location="cpu", weights_only=False)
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

    print(json.dumps(summarize_latencies(np.array(lats, dtype=np.float64), get_proc_vmhwm_mb(), sz_b / 1024.0)))


def run_isolated_model_probe(
    kind: str,
    artifact_path: Path,
    input_shape: List[int],
    dtype_str: str = "float32",
    core_id: str = "0",
    n_iter: int = 300,
) -> Dict:
    cmd = [
        "taskset", "-c", str(core_id),
        PYTHON_BIN, str(Path(__file__).resolve()),
        "--probe", kind, str(artifact_path), json.dumps(input_shape), dtype_str, str(n_iter),
    ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = str(ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"Isolated model probe failed for {artifact_path.name}:\n{proc.stderr}")
    last = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1]
    return json.loads(last)


def run_native_binary_profile(cmd_args: List[str], cores: str = "0") -> Dict:
    """Profiles a compiled native binary under `taskset` and returns elapsed sec + kernel ru_maxrss MB."""
    full_cmd = ["taskset", "-c", str(cores)] + cmd_args
    t0 = time.perf_counter()
    proc = subprocess.Popen(full_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _, status, ru = os.wait4(proc.pid, 0)
    elapsed = time.perf_counter() - t0
    return {
        "exit_code": os.waitstatus_to_exitcode(status),
        "elapsed_sec": round(elapsed, 4),
        "peak_rss_mb": round(ru.ru_maxrss / 1024.0, 2),
    }


if __name__ == "__main__":
    if len(sys.argv) >= 7 and sys.argv[1] == "--probe":
        _probe_worker(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]))