#!/usr/bin/env python3
"""Stage 2: Trains Physics-Constrained Diffusion Denoiser vs Unconstrained Denoiser & exports ONNX."""
import json
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

PROP_DIR = Path(__file__).resolve().parent
DATA_DIR = PROP_DIR / "data"
MODEL_DIR = PROP_DIR / "models"


class PhysicsConstrainedDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 16))

    def forward(self, x_noisy: torch.Tensor) -> torch.Tensor:
        x = self.net(x_noisy)
        # Hard physics projection: clamp V in [105,118], I in [10,30], enforce P = 0.01 * V * I
        v = torch.clamp(x[:, 0:1], 105.0, 118.0)
        i = torch.clamp(x[:, 1:2], 10.0, 30.0)
        p = 0.01 * v * i
        return torch.cat([v, i, p, x[:, 3:]], dim=-1)


class UnconstrainedDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 16))

    def forward(self, x_noisy: torch.Tensor) -> torch.Tensor:
        return self.net(x_noisy)


def main():
    print("=" * 80)
    print(" PROP 15 ENHANCED STAGE 2: PHYSICS-CONSTRAINED DIFFUSION TRAINING & ONNX")
    print("=" * 80)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(72)

    X = np.load(DATA_DIR / "diffusion_corpus.npz")["X"]
    X_tr = torch.from_numpy(X[:2700])

    phys_m = PhysicsConstrainedDenoiser()
    free_m = UnconstrainedDenoiser()
    opt_p = torch.optim.Adam(phys_m.parameters(), lr=5e-3)
    opt_f = torch.optim.Adam(free_m.parameters(), lr=5e-3)

    for _ in range(180):
        noise = torch.randn_like(X_tr) * 8.0
        xn = X_tr + noise
        opt_p.zero_grad(); nn.functional.mse_loss(phys_m(xn), X_tr).backward(); opt_p.step()
        opt_f.zero_grad(); nn.functional.mse_loss(free_m(xn), X_tr).backward(); opt_f.step()

    phys_m.eval(); free_m.eval()
    p_onnx = MODEL_DIR / "physics_diffusion.onnx"
    f_onnx = MODEL_DIR / "unconstrained_diffusion.onnx"
    dummy = torch.randn(1, 16)
    torch.onnx.export(phys_m, dummy, str(p_onnx), input_names=["noisy"], output_names=["sample"],
                      dynamic_axes={"noisy": {0: "batch"}, "sample": {0: "batch"}}, opset_version=18)
    torch.onnx.export(free_m, dummy, str(f_onnx), input_names=["noisy"], output_names=["sample"],
                      dynamic_axes={"noisy": {0: "batch"}, "sample": {0: "batch"}}, opset_version=18)

    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(p_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    lats = []
    for i in range(1000):
        s0 = (X[2700 + (i % 1800) : 2700 + (i % 1800) + 1] + np.random.randn(1, 16) * 8.0).astype(np.float32)
        t0 = time.perf_counter_ns(); sess.run(None, {"noisy": s0}); lats.append((time.perf_counter_ns() - t0) / 1000.0)

    (MODEL_DIR / "onnx_bench.json").write_text(json.dumps({"mean_us": float(np.mean(lats)), "p99_us": float(np.percentile(lats, 99))}, indent=2))
    print(f"  [PASS] Diffusion ONNX exported ({p_onnx.stat().st_size / 1024:.1f} KB) | Stream: {np.mean(lats):.2f} us")


if __name__ == "__main__":
    main()