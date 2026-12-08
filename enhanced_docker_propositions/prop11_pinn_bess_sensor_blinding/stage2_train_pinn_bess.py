#!/usr/bin/env python3
"""Stage 2: Trains PINN BESS thermal reconstructor & exports opset-18 ONNX + single-thread latency."""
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


class PINNBESSReconstructor(nn.Module):
    def __init__(self, in_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 2),  # [reconstructed_true_temp, anomaly_logit]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main():
    print("=" * 80)
    print(" PROP 11 ENHANCED STAGE 2: TRAINING PINN STATE RECONSTRUCTOR & ONNX EXPORT")
    print("=" * 80)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(64)

    d = np.load(DATA_DIR / "bess_blinding_corpus.npz")
    X = d["X"]
    y_temp = d["y_true_temp"]
    labels = d["labels"]

    # Chronological split: 60% train, 40% test
    n_tr = int(0.6 * len(X))
    mu, sd = X[:n_tr].mean(axis=0), X[:n_tr].std(axis=0) + 1e-6
    X_n = ((X - mu) / sd).astype(np.float32)

    X_tr = torch.from_numpy(X_n[:n_tr])
    T_tr = torch.from_numpy(y_temp[:n_tr])
    Y_tr = torch.from_numpy(labels[:n_tr].astype(np.float32))

    model = PINNBESSReconstructor(16)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    bce = nn.BCEWithLogitsLoss()

    for epoch in range(180):
        opt.zero_grad()
        out = model(X_tr)
        t_pred, logit = out[:, 0], out[:, 1]
        loss_data = nn.functional.mse_loss(t_pred, T_tr)
        # Physics residual: Arrhenius impedance-temperature coupling (ch4 ~ 0.08*(T-25))
        t_phys = 25.0 + (torch.from_numpy(X[:n_tr, 4]) / 0.08)
        loss_phys = nn.functional.mse_loss(t_pred, t_phys)
        loss_cls = bce(logit, Y_tr)
        loss = loss_data + 0.5 * loss_phys + 2.0 * loss_cls
        loss.backward()
        opt.step()

    model.eval()
    onnx_path = MODEL_DIR / "pinn_bess_reconstructor.onnx"
    dummy = torch.randn(1, 16)
    torch.onnx.export(
        model, dummy, str(onnx_path),
        input_names=["telemetry"], output_names=["pinn_out"],
        dynamic_axes={"telemetry": {0: "batch"}, "pinn_out": {0: "batch"}},
        opset_version=18,
    )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    sample = X_n[n_tr : n_tr + 1]
    for _ in range(50):
        sess.run(None, {"telemetry": sample})
    lats = []
    for i in range(1000):
        s0 = X_n[n_tr + (i % (len(X_n) - n_tr)) : n_tr + (i % (len(X_n) - n_tr)) + 1]
        t0 = time.perf_counter_ns()
        sess.run(None, {"telemetry": s0})
        lats.append((time.perf_counter_ns() - t0) / 1000.0)

    mean_us = float(np.mean(lats))
    p99_us = float(np.percentile(lats, 99))
    np.savez(MODEL_DIR / "norm_stats.npz", mu=mu, sd=sd)
    (MODEL_DIR / "onnx_bench.json").write_text(json.dumps({"mean_us": mean_us, "p99_us": p99_us, "params": sum(p.numel() for p in model.parameters())}, indent=2))
    print(f"  [PASS] ONNX exported ({onnx_path.stat().st_size / 1024:.1f} KB) | Stream Latency: {mean_us:.2f} us (p99: {p99_us:.2f} us)")


if __name__ == "__main__":
    main()