#!/usr/bin/env python3
"""Stage 2: Trains 1D Spectral Fourier Neural Operator (ONNX-native real/imag DFT) & exports opset-18 ONNX."""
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


class SpectralConv1dONNX(nn.Module):
    """Exact 1D Fourier Spectral Layer using real/imag DFT matrices for opset-18 ONNX compatibility."""
    def __init__(self, n_nodes: int = 16, modes: int = 6):
        super().__init__()
        k = torch.arange(modes, dtype=torch.float32).unsqueeze(1)
        x = torch.arange(n_nodes, dtype=torch.float32).unsqueeze(0)
        ang = 2.0 * np.pi * k * x / n_nodes
        self.register_buffer("cos_b", torch.cos(ang))
        self.register_buffer("sin_b", torch.sin(ang))
        self.w_r = nn.Parameter(torch.randn(modes) * 0.1)
        self.w_i = nn.Parameter(torch.randn(modes) * 0.1)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        re = torch.matmul(u, self.cos_b.t())
        im = -torch.matmul(u, self.sin_b.t())
        out_re = re * self.w_r - im * self.w_i
        out_im = re * self.w_i + im * self.w_r
        return (torch.matmul(out_re, self.cos_b) - torch.matmul(out_im, self.sin_b)) / u.shape[1]


class SpectralFNO1D(nn.Module):
    def __init__(self, n_nodes: int = 16):
        super().__init__()
        self.spec = SpectralConv1dONNX(n_nodes, modes=6)
        self.skip = nn.Linear(n_nodes, n_nodes)
        self.head_pde = nn.Linear(n_nodes, n_nodes)
        self.head_cls = nn.Linear(n_nodes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.gelu(self.spec(x) + self.skip(x))
        pde_pred = self.head_pde(h)
        logit = self.head_cls(h)
        return torch.cat([pde_pred, logit], dim=-1)


def main():
    print("=" * 80)
    print(" PROP 12 ENHANCED STAGE 2: TRAINING 1D SPECTRAL FNO & ONNX EXPORT")
    print("=" * 80)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(65)

    d = np.load(DATA_DIR / "gas_pde_corpus.npz")
    X, Y_next, labels = d["X"], d["Y_next"], d["labels"]
    n_tr = int(0.6 * len(X))
    mu, sd = X[:n_tr].mean(axis=0), X[:n_tr].std(axis=0) + 1e-6
    X_n = ((X - mu) / sd).astype(np.float32)

    X_tr = torch.from_numpy(X_n[:n_tr])
    Yn_tr = torch.from_numpy(Y_next[:n_tr])
    L_tr = torch.from_numpy(labels[:n_tr].astype(np.float32))

    model = SpectralFNO1D(16)
    opt = torch.optim.Adam(model.parameters(), lr=4e-3)
    bce = nn.BCEWithLogitsLoss()

    for _ in range(180):
        opt.zero_grad()
        out = model(X_tr)
        loss = nn.functional.mse_loss(out[:, :16], Yn_tr) + 2.0 * bce(out[:, 16], L_tr)
        loss.backward()
        opt.step()

    model.eval()
    onnx_path = MODEL_DIR / "fno_gas_pipeline.onnx"
    torch.onnx.export(
        model, torch.randn(1, 16), str(onnx_path),
        input_names=["wavefront"], output_names=["fno_out"],
        dynamic_axes={"wavefront": {0: "batch"}, "fno_out": {0: "batch"}},
        opset_version=18,
    )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    for _ in range(50):
        sess.run(None, {"wavefront": X_n[n_tr : n_tr + 1]})
    lats = []
    for i in range(1000):
        s0 = X_n[n_tr + (i % (len(X_n) - n_tr)) : n_tr + (i % (len(X_n) - n_tr)) + 1]
        t0 = time.perf_counter_ns()
        sess.run(None, {"wavefront": s0})
        lats.append((time.perf_counter_ns() - t0) / 1000.0)

    mean_us = float(np.mean(lats))
    p99_us = float(np.percentile(lats, 99))
    np.savez(MODEL_DIR / "norm_stats.npz", mu=mu, sd=sd)
    (MODEL_DIR / "onnx_bench.json").write_text(json.dumps({"mean_us": mean_us, "p99_us": p99_us}, indent=2))
    print(f"  [PASS] FNO ONNX exported ({onnx_path.stat().st_size / 1024:.1f} KB) | Stream Latency: {mean_us:.2f} us (p99: {p99_us:.2f} us)")


if __name__ == "__main__":
    main()