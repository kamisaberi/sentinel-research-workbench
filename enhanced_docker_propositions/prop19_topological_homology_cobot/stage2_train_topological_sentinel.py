#!/usr/bin/env python3
"""Stage 2: Trains Topological-Sentinel (pairwise phase-space persistence signature + MLP) & exports ONNX."""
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


class TopologicalSentinel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(24, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute 8 radial persistence invariants r_k^2 = x_k^2 + y_k^2 across phase-space pairs
        r2 = x[:, :8] ** 2 + x[:, 8:16] ** 2
        feats = torch.cat([x, r2], dim=-1)
        return self.net(feats).squeeze(-1)


def main():
    print("=" * 80)
    print(" PROP 19 ENHANCED STAGE 2: TRAINING TOPOLOGICAL-SENTINEL & ONNX EXPORT")
    print("=" * 80)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(74)

    d = np.load(DATA_DIR / "topo_corpus.npz")
    X, labels = d["X"], d["labels"]
    idx = np.random.default_rng(74).permutation(len(X))
    n_tr = int(0.6 * len(X))
    tr_i, te_i = idx[:n_tr], idx[n_tr:]

    model = TopologicalSentinel()
    opt = torch.optim.Adam(model.parameters(), lr=8e-3)
    bce = nn.BCEWithLogitsLoss()
    X_tr, y_tr = torch.from_numpy(X[tr_i]), torch.from_numpy(labels[tr_i].astype(np.float32))
    for _ in range(180):
        opt.zero_grad(); bce(model(X_tr), y_tr).backward(); opt.step()
    model.eval()

    onnx_path = MODEL_DIR / "topological_sentinel.onnx"
    torch.onnx.export(model, torch.randn(1, 16), str(onnx_path), input_names=["phase_state"], output_names=["logit"],
                      dynamic_axes={"phase_state": {0: "batch"}, "logit": {0: "batch"}}, opset_version=18)

    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    lats = []
    for i in range(1000):
        s0 = X[te_i[i % len(te_i)] : te_i[i % len(te_i)] + 1]
        t0 = time.perf_counter_ns(); sess.run(None, {"phase_state": s0}); lats.append((time.perf_counter_ns() - t0) / 1000.0)

    np.savez(DATA_DIR / "topo_eval.npz", X_te=X[te_i], y_te=labels[te_i])
    (MODEL_DIR / "onnx_bench.json").write_text(json.dumps({"mean_us": float(np.mean(lats)), "p99_us": float(np.percentile(lats, 99))}, indent=2))
    print(f"  [PASS] Topological ONNX exported ({onnx_path.stat().st_size / 1024:.1f} KB) | Stream: {np.mean(lats):.2f} us")


if __name__ == "__main__":
    main()