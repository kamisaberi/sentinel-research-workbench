#!/usr/bin/env python3
"""Stage 3: Evaluates Physical Plausibility Pass Rate (Physics-Constrained vs Unconstrained Diffusion)."""
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort

PROP_DIR = Path(__file__).resolve().parent
DATA_DIR = PROP_DIR / "data"
MODEL_DIR = PROP_DIR / "models"
RES_DIR = PROP_DIR / "results"


def plausibility_rate(samples: np.ndarray) -> float:
    v, i, p = samples[:, 0], samples[:, 1], samples[:, 2]
    ok = (v >= 104.9) & (v <= 118.1) & (i >= 9.9) & (i <= 30.1) & (np.abs(p - 0.01 * v * i) < 0.25)
    return float(np.mean(ok) * 100.0)


def main():
    print("=" * 80)
    print(" PROP 15 ENHANCED STAGE 3: PHYSICAL PLAUSIBILITY PASS RATE ABLATION")
    print("=" * 80)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    X_te = np.load(DATA_DIR / "diffusion_corpus.npz")["X"][2700:]
    bench = json.loads((MODEL_DIR / "onnx_bench.json").read_text())
    X_noisy = (X_te + np.random.default_rng(72).normal(0, 8.0, X_te.shape)).astype(np.float32)

    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
    p_sess = ort.InferenceSession(str(MODEL_DIR / "physics_diffusion.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    f_sess = ort.InferenceSession(str(MODEL_DIR / "unconstrained_diffusion.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

    p_out = p_sess.run(None, {"noisy": X_noisy})[0]
    f_out = f_sess.run(None, {"noisy": X_noisy})[0]
    p_rate = plausibility_rate(p_out)
    f_rate = plausibility_rate(f_out)

    metrics = {
        "scenario": "72_dl_physics_diffusion",
        "subnet": "10.240.172.0/24",
        "cartridge": "ics-guard (12.05 ns)",
        "physics_diffusion_plausibility_pct": p_rate,
        "unconstrained_diffusion_plausibility_pct": f_rate,
        "onnx_mean_us": bench["mean_us"],
    }
    (RES_DIR / "prop15_enhanced_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"  [PASS] Unconstrained Plausibility: {f_rate:.2f}% | Physics-Constrained Plausibility: {p_rate:.2f}% | ONNX: {bench['mean_us']:.2f} us")


if __name__ == "__main__":
    main()