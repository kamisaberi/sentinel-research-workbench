#!/usr/bin/env python3
"""Stage 2: Trains Causal DAG Structural Residual Net & exports opset-18 ONNX."""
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


class CausalDAGNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Learns structural equation ch1_hat, ch2_hat from ch0 + residual classifier
        self.sem = nn.Linear(1, 2)
        self.cls = nn.Sequential(nn.Linear(18, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pred_dep = self.sem(x[:, 0:1])
        causal_res = x[:, 1:3] - pred_dep
        return self.cls(torch.cat([x, causal_res], dim=-1)).squeeze(-1)


def main():
    print("=" * 80)
    print(" PROP 08 ENHANCED STAGE 2: TRAINING CAUSAL DAG NET & ONNX EXPORT")
    print("=" * 80)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(69)

    d = np.load(DATA_DIR / "causal_corpus.npz")
    X, labels, is_wear = d["X"], d["labels"], d["is_wear"]
    idx = np.random.default_rng(69).permutation(len(X))
    n_tr = int(0.6 * len(X))
    tr_i, te_i = idx[:n_tr], idx[n_tr:]
    mu, sd = X[tr_i].mean(axis=0), X[tr_i].std(axis=0) + 1e-6
    X_n = ((X - mu) / sd).astype(np.float32)

    X_tr, y_tr = torch.from_numpy(X_n[tr_i]), torch.from_numpy(labels[tr_i].astype(np.float32))
    model = CausalDAGNet()
    opt = torch.optim.Adam(model.parameters(), lr=6e-3)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(180):
        opt.zero_grad()
        loss_sem = nn.functional.mse_loss(model.sem(X_tr[y_tr == 0, 0:1]), X_tr[y_tr == 0, 1:3])
        loss_cls = bce(model(X_tr), y_tr)
        (loss_sem + 2.0 * loss_cls).backward()
        opt.step()

    model.eval()
    onnx_path = MODEL_DIR / "causal_dag_net.onnx"
    torch.onnx.export(model, torch.randn(1, 16), str(onnx_path), input_names=["telemetry"], output_names=["logit"],
                      dynamic_axes={"telemetry": {0: "batch"}, "logit": {0: "batch"}}, opset_version=18)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    lats = []
    for i in range(1000):
        s0 = X_n[te_i[i % len(te_i)] : te_i[i % len(te_i)] + 1]
        t0 = time.perf_counter_ns()
        sess.run(None, {"telemetry": s0})
        lats.append((time.perf_counter_ns() - t0) / 1000.0)

    np.savez(DATA_DIR / "causal_eval.npz", X_te=X[te_i], X_te_n=X_n[te_i], y_te=labels[te_i], wear_te=is_wear[te_i])
    (MODEL_DIR / "onnx_bench.json").write_text(json.dumps({"mean_us": float(np.mean(lats)), "p99_us": float(np.percentile(lats, 99))}, indent=2))
    print(f"  [PASS] Causal ONNX exported ({onnx_path.stat().st_size / 1024:.1f} KB) | Stream: {np.mean(lats):.2f} us")


if __name__ == "__main__":
    main()