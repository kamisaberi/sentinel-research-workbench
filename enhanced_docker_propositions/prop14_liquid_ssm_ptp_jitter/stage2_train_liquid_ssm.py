#!/usr/bin/env python3
"""Stage 2: Trains Continuous-Time Liquid SSM (dt-aware) vs Discrete Fixed-Step MLP & exports ONNX."""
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


class LiquidSentinelSSM(nn.Module):
    def __init__(self):
        super().__init__()
        self.tau = nn.Parameter(torch.ones(14) * 0.8)
        self.head = nn.Sequential(nn.Linear(14, 24), nn.Tanh(), nn.Linear(24, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        curr = x[:, :14]
        prev = x[:, 14:15]
        dt = x[:, 15:16]
        expected = prev * torch.exp(-nn.functional.softplus(self.tau) * dt)
        res = curr - expected
        return self.head(res).squeeze(-1)


class DiscreteFixedMLP(nn.Module):
    def __init__(self):
        super().__init__()
        # Ignores dt (channel 15) — assumes fixed scan cycle
        self.net = nn.Sequential(nn.Linear(14, 24), nn.ReLU(), nn.Linear(24, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x[:, :14]).squeeze(-1)


def main():
    print("=" * 80)
    print(" PROP 14 ENHANCED STAGE 2: TRAINING LIQUID SSM & ONNX EXPORT")
    print("=" * 80)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(71)

    d = np.load(DATA_DIR / "liquid_ptp_corpus.npz")
    X, labels = d["X"], d["labels"]
    idx = np.random.default_rng(71).permutation(len(X))
    n_tr = int(0.6 * len(X))
    tr_i, te_i = idx[:n_tr], idx[n_tr:]

    X_tr, y_tr = torch.from_numpy(X[tr_i]), torch.from_numpy(labels[tr_i].astype(np.float32))
    liq = LiquidSentinelSSM()
    disc = DiscreteFixedMLP()
    bce = nn.BCEWithLogitsLoss()

    opt_l = torch.optim.Adam(liq.parameters(), lr=8e-3)
    opt_d = torch.optim.Adam(disc.parameters(), lr=8e-3)
    for _ in range(200):
        opt_l.zero_grad(); bce(liq(X_tr), y_tr).backward(); opt_l.step()
        opt_d.zero_grad(); bce(disc(X_tr), y_tr).backward(); opt_d.step()

    liq.eval(); disc.eval()
    l_onnx = MODEL_DIR / "liquid_ssm.onnx"
    d_onnx = MODEL_DIR / "discrete_mlp.onnx"
    dummy = torch.randn(1, 16)
    torch.onnx.export(liq, dummy, str(l_onnx), input_names=["ptp_state"], output_names=["logit"],
                      dynamic_axes={"ptp_state": {0: "batch"}, "logit": {0: "batch"}}, opset_version=18)
    torch.onnx.export(disc, dummy, str(d_onnx), input_names=["ptp_state"], output_names=["logit"],
                      dynamic_axes={"ptp_state": {0: "batch"}, "logit": {0: "batch"}}, opset_version=18)

    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(l_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    lats = []
    for i in range(1000):
        s0 = X[te_i[i % len(te_i)] : te_i[i % len(te_i)] + 1]
        t0 = time.perf_counter_ns(); sess.run(None, {"ptp_state": s0}); lats.append((time.perf_counter_ns() - t0) / 1000.0)

    np.savez(DATA_DIR / "liquid_eval.npz", X_te=X[te_i], y_te=labels[te_i])
    (MODEL_DIR / "onnx_bench.json").write_text(json.dumps({"mean_us": float(np.mean(lats)), "p99_us": float(np.percentile(lats, 99))}, indent=2))
    print(f"  [PASS] Liquid SSM ONNX exported ({l_onnx.stat().st_size / 1024:.1f} KB) | Stream: {np.mean(lats):.2f} us")


if __name__ == "__main__":
    main()