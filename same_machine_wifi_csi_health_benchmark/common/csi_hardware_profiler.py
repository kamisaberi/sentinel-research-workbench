#!/usr/bin/env python3
"""
Isolated Same-Machine Wi-Fi CSI Hardware Profiler:
  Spawns `taskset -c 0` single-core child processes measuring uncontaminated kernel
  `VmHWM` Peak RSS (MB) and P50/P95/P99/P99.9 inference latency (us) for ONNX and PyTorch.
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


def _probe_worker(kind: str, artifact_path: str, shape_json: str, n_iter: int):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    shape = json.loads(shape_json)
    x_np = np.zeros(shape, dtype=np.float32)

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

    arr = np.array(lats, dtype=np.float64)
    p99 = float(np.percentile(arr, 99))
    print(json.dumps({
        "mean_us": round(float(np.mean(arr)), 2),
        "p50_us": round(float(np.percentile(arr, 50)), 2),
        "p95_us": round(float(np.percentile(arr, 95)), 2),
        "p99_us": round(p99, 2),
        "p999_us": round(float(np.percentile(arr, 99.9)), 2),
        "throughput_fps": round(1_000_000.0 / max(float(np.mean(arr)), 1e-3), 1),
        "peak_rss_mb": get_proc_vmhwm_mb(),
        "artifact_kb": round(sz_b / 1024.0, 2),
    }))


def run_isolated_csi_probe(kind: str, artifact_path: Path, input_shape: List[int], core_id: str = "0", n_iter: int = 350) -> Dict:
    cmd = [
        "taskset", "-c", str(core_id),
        PYTHON_BIN, str(Path(__file__).resolve()),
        "--probe", kind, str(artifact_path), json.dumps(input_shape), str(n_iter),
    ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = str(ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"Isolated CSI probe failed for {artifact_path.name}:\n{proc.stderr}")
    last = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1]
    return json.loads(last)


if __name__ == "__main__":
    if len(sys.argv) >= 6 and sys.argv[1] == "--probe":
        _probe_worker(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))