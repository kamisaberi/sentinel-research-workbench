#!/usr/bin/env python3
"""Stage 2: Trains Deep Koopman Operator (linear latent K matrix + decoder) & exports opset-18 ONNX."""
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


class DeepKoopmanCBF(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 16))
        self.K = nn.Linear(16, 16, bias=False)
        self.dec = nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 16))
        self.cls = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.enc(x)
        z_next = self.K(z)
        x_next_hat = self.dec(z_next)
        logit = self.cls(z_next)
        return torch.cat([x_next_hat, logit], dim=-1)


def main():
    print("=" * 80)
    print(" PROP 13 ENHANCED STAGE 2: TRAINING DEEP KOOPMAN OPERATOR & ONNX EXPORT")
    print("=" * 80)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(70)

    d = np.load(DATA_DIR / "koopman_corpus.npz")
    X, X_next, labels = d["X"], d["X_next"], d["labels"]
    idx = np.random.default_rng(70).permutation(len(X))
    n_tr = int(0.6 * len(X))
    tr_i, te_i = idx[:n_tr], idx[n_tr:]
    mu, sd = X[tr_i].mean(axis=0), X[tr_i].std(axis=0) + 1e-6
    X_n = ((X - mu) / sd).astype(np.float32)
    Xn_n = ((X_next - mu) / sd).astype(np.float32)

    model = DeepKoopmanCBF()
    opt = torch.optim.Adam(model.parameters(), lr=6e-3)
    bce = nn.BCEWithLogitsLoss()
    Xt, Xnt, yt = torch.from_numpy(X_n[tr_i]), torch.from_numpy(Xn_n[tr_i]), torch.from_numpy(labels[tr_i].astype(np.float32))
    for _ in range(180):
        opt.zero_grad()
        out = model(Xt)
        loss = nn.functional.mse_loss(out[:, :16], Xnt) + 2.0 * bce(out[:, 16], yt)
        loss.backward()
        opt.step()
    model.eval()

    onnx_path = MODEL_DIR / "deep_koopman_cbf.onnx"
    torch.onnx.export(model, torch.randn(1, 16), str(onnx_path), input_names=["state"], output_names=["koopman_out"],
                      dynamic_axes={"state": {0: "batch"}, "koopman_out": {0: "batch"}}, opset_version=18)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    lats = []
    for i in range(1000):
        s0 = X_n[te_i[i % len(te_i)] : te_i[i % len(te_i)] + 1]
        t0 = time.perf_counter_ns()
        sess.run(None, {"state": s0})
        lats.append((time.perf_counter_ns() - t0) / 1000.0)

    np.savez(DATA_DIR / "koopman_eval.npz", X_te_n=X_n[te_i], Xn_te_n=Xn_n[te_i], y_te=labels[te_i])
    (MODEL_DIR / "onnx_bench.json").write_text(json.dumps({"mean_us": float(np.mean(lats)), "p99_us": float(np.percentile(lats, 99))}, indent=2))
    print(f"  [PASS] Koopman ONNX exported ({onnx_path.stat().st_size / 1024:.1f} KB) | Stream: {np.mean(lats):.2f} us")


if __name__ == "__main__":
    main()