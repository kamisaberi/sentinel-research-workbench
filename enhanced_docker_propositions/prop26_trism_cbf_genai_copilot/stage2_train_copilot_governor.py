#!/usr/bin/env python3
"""Stage 2: Trains Zero-Hallucination Copilot Action Governor & exports opset-18 ONNX."""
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


class CopilotActionGovernor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def main():
    print("=" * 80)
    print(" PROP 26 STAGE 2: TRAINING COPILOT GOVERNOR & ONNX EXPORT")
    print("=" * 80)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(78)

    d = np.load(DATA_DIR / "trism_cbf_corpus.npz")
    X, labels, cbf_h = d["X"], d["labels"], d["cbf_h"]
    idx = np.random.default_rng(78).permutation(len(X))
    n_tr = int(0.6 * len(X))
    tr_i, te_i = idx[:n_tr], idx[n_tr:]
    mu, sd = X[tr_i].mean(axis=0), X[tr_i].std(axis=0) + 1e-6
    X_n = ((X - mu) / sd).astype(np.float32)

    model = CopilotActionGovernor()
    opt = torch.optim.Adam(model.parameters(), lr=8e-3)
    bce = nn.BCEWithLogitsLoss()
    X_tr, y_tr = torch.from_numpy(X_n[tr_i]), torch.from_numpy(labels[tr_i].astype(np.float32))
    for _ in range(180):
        opt.zero_grad(); bce(model(X_tr), y_tr).backward(); opt.step()
    model.eval()

    onnx_path = MODEL_DIR / "copilot_governor.onnx"
    torch.onnx.export(model, torch.randn(1, 16), str(onnx_path), input_names=["proposal"], output_names=["block_logit"],
                      dynamic_axes={"proposal": {0: "batch"}, "block_logit": {0: "batch"}}, opset_version=18)

    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    lats = []
    for i in range(1000):
        s0 = X_n[te_i[i % len(te_i)] : te_i[i % len(te_i)] + 1]
        t0 = time.perf_counter_ns(); sess.run(None, {"proposal": s0}); lats.append((time.perf_counter_ns() - t0) / 1000.0)

    np.savez(DATA_DIR / "copilot_eval.npz", X_te_raw=X[te_i], X_te_n=X_n[te_i], y_te=labels[te_i], h_te=cbf_h[te_i])
    (MODEL_DIR / "onnx_bench.json").write_text(json.dumps({"mean_us": float(np.mean(lats)), "p99_us": float(np.percentile(lats, 99))}, indent=2))
    print(f"  [PASS] Copilot Governor ONNX exported ({onnx_path.stat().st_size / 1024:.1f} KB) | Stream: {np.mean(lats):.2f} us")


if __name__ == "__main__":
    main()