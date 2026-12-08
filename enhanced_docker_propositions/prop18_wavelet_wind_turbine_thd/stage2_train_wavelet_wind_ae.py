#!/usr/bin/env python3
"""Stage 2: Trains Orthonormal Haar Wavelet Spectral Autoencoder & exports opset-18 ONNX."""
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


class HaarWaveletSpectralAE(nn.Module):
    def __init__(self, n_pts: int = 16):
        super().__init__()
        # Fixed orthonormal 1-level Haar DWT filterbank (approx + detail)
        haar = np.zeros((n_pts, n_pts), dtype=np.float32)
        s = 1.0 / np.sqrt(2.0)
        for k in range(n_pts // 2):
            haar[k, 2 * k] = s
            haar[k, 2 * k + 1] = s
            haar[n_pts // 2 + k, 2 * k] = s
            haar[n_pts // 2 + k, 2 * k + 1] = -s
        self.register_buffer("haar_w", torch.from_numpy(haar))
        self.enc = nn.Sequential(nn.Linear(n_pts, 12), nn.ReLU(), nn.Linear(12, 6), nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(6, 12), nn.ReLU(), nn.Linear(12, n_pts))
        self.cls = nn.Linear(6, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.matmul(x, self.haar_w.t())
        z = self.enc(w)
        recon = self.dec(z)
        err = torch.mean((w - recon) ** 2, dim=-1, keepdim=True)
        logit = self.cls(z) + 2.5 * err
        return torch.cat([err, logit], dim=-1)


def main():
    print("=" * 80)
    print(" PROP 18 ENHANCED STAGE 2: TRAINING HAAR WAVELET SPECTRAL AE & ONNX EXPORT")
    print("=" * 80)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(66)

    d = np.load(DATA_DIR / "wind_thd_corpus.npz")
    X, labels = d["X"], d["labels"]
    n_tr = int(0.6 * len(X))
    mu, sd = X[:n_tr].mean(axis=0), X[:n_tr].std(axis=0) + 1e-6
    X_n = ((X - mu) / sd).astype(np.float32)

    X_tr = torch.from_numpy(X_n[:n_tr])
    L_tr = torch.from_numpy(labels[:n_tr].astype(np.float32))

    model = HaarWaveletSpectralAE(16)
    opt = torch.optim.Adam(model.parameters(), lr=8e-3)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([4.0]))

    for _ in range(260):
        opt.zero_grad()
        out = model(X_tr)
        # Minimize reconstruction error on benign frames while separating harmonic attacks
        benign_mask = (L_tr == 0)
        loss_ae = torch.mean(out[benign_mask, 0])
        loss_cls = bce(out[:, 1], L_tr)
        (loss_ae + 2.0 * loss_cls).backward()
        opt.step()

    model.eval()
    onnx_path = MODEL_DIR / "wavelet_wind_thd.onnx"
    torch.onnx.export(
        model, torch.randn(1, 16), str(onnx_path),
        input_names=["pmu_wave"], output_names=["wavelet_out"],
        dynamic_axes={"pmu_wave": {0: "batch"}, "wavelet_out": {0: "batch"}},
        opset_version=18,
    )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    for _ in range(50):
        sess.run(None, {"pmu_wave": X_n[n_tr : n_tr + 1]})
    lats = []
    for i in range(1000):
        s0 = X_n[n_tr + (i % (len(X_n) - n_tr)) : n_tr + (i % (len(X_n) - n_tr)) + 1]
        t0 = time.perf_counter_ns()
        sess.run(None, {"pmu_wave": s0})
        lats.append((time.perf_counter_ns() - t0) / 1000.0)

    mean_us, p99_us = float(np.mean(lats)), float(np.percentile(lats, 99))
    np.savez(MODEL_DIR / "norm_stats.npz", mu=mu, sd=sd)
    (MODEL_DIR / "onnx_bench.json").write_text(json.dumps({"mean_us": mean_us, "p99_us": p99_us}, indent=2))
    print(f"  [PASS] Wavelet ONNX exported ({onnx_path.stat().st_size / 1024:.1f} KB) | Stream Latency: {mean_us:.2f} us (p99: {p99_us:.2f} us)")


if __name__ == "__main__":
    main()