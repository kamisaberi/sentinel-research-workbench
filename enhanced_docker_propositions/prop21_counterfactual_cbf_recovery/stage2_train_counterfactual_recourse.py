#!/usr/bin/env python3
"""Stage 2: Trains Amortized CBF-Constrained Counterfactual Recourse Net & exports opset-18 ONNX."""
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


class CounterfactualRecourseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 48), nn.ReLU(), nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Outputs [delta_u0, delta_u1, attack_logit]
        return self.net(x)


def main():
    print("=" * 80)
    print(" PROP 21 STAGE 2: TRAINING COUNTERFACTUAL RECOURSE NET & ONNX EXPORT")
    print("=" * 80)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(75)

    d = np.load(DATA_DIR / "counterfactual_corpus.npz")
    X, du_opt, labels = d["X"], d["du_opt"], d["labels"]
    idx = np.random.default_rng(75).permutation(len(X))
    n_tr = int(0.6 * len(X))
    tr_i, te_i = idx[:n_tr], idx[n_tr:]
    mu, sd = X[tr_i].mean(axis=0), X[tr_i].std(axis=0) + 1e-6
    X_n = ((X - mu) / sd).astype(np.float32)

    X_tr_n = torch.from_numpy(X_n[tr_i])
    X_tr_raw = torch.from_numpy(X[tr_i])
    DU_tr = torch.from_numpy(du_opt[tr_i])
    Y_tr = torch.from_numpy(labels[tr_i].astype(np.float32))

    model = CounterfactualRecourseNet()
    opt = torch.optim.Adam(model.parameters(), lr=6e-3)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(220):
        opt.zero_grad()
        out = model(X_tr_n)
        du_pred, logit = out[:, :2], out[:, 2]
        # Minimal recourse loss + CBF post-recourse safety loss (pH_after <= 8.2)
        ph_after = X_tr_raw[:, 0] + 0.6 * du_pred[:, 0] - 0.5 * du_pred[:, 1]
        cbf_penalty = torch.mean(torch.relu(ph_after - 8.0) ** 2)
        loss = nn.functional.mse_loss(du_pred, DU_tr) + 2.0 * cbf_penalty + 2.0 * bce(logit, Y_tr)
        loss.backward()
        opt.step()
    model.eval()

    onnx_path = MODEL_DIR / "counterfactual_recourse.onnx"
    torch.onnx.export(model, torch.randn(1, 16), str(onnx_path), input_names=["state"], output_names=["recourse_out"],
                      dynamic_axes={"state": {0: "batch"}, "recourse_out": {0: "batch"}}, opset_version=18)

    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    lats = []
    for i in range(1000):
        s0 = X_n[te_i[i % len(te_i)] : te_i[i % len(te_i)] + 1]
        t0 = time.perf_counter_ns(); sess.run(None, {"state": s0}); lats.append((time.perf_counter_ns() - t0) / 1000.0)

    np.savez(DATA_DIR / "cf_eval.npz", X_te_raw=X[te_i], X_te_n=X_n[te_i], y_te=labels[te_i])
    (MODEL_DIR / "onnx_bench.json").write_text(json.dumps({"mean_us": float(np.mean(lats)), "p99_us": float(np.percentile(lats, 99))}, indent=2))
    print(f"  [PASS] Counterfactual ONNX exported ({onnx_path.stat().st_size / 1024:.1f} KB) | Stream: {np.mean(lats):.2f} us")


if __name__ == "__main__":
    main()