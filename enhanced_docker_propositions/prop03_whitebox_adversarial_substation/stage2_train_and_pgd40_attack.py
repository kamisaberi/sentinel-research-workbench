#!/usr/bin/env python3
"""Stage 2: Trains SubstationMLP, exports opset-18 ONNX, and crafts white-box PGD-40 adversarial attacks."""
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


class SubstationMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 48), nn.ReLU(), nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def main():
    print("=" * 80)
    print(" PROP 03 ENHANCED STAGE 2: NEURAL TRAINING, ONNX EXPORT & PGD-40 EVASION")
    print("=" * 80)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(67)

    d = np.load(DATA_DIR / "adv_substation_corpus.npz")
    X, labels = d["X"], d["labels"]
    idx = np.random.default_rng(67).permutation(len(X))
    n_tr = int(0.6 * len(X))
    tr_i, te_i = idx[:n_tr], idx[n_tr:]

    mu, sd = X[tr_i].mean(axis=0), X[tr_i].std(axis=0) + 1e-6
    X_n = ((X - mu) / sd).astype(np.float32)

    model = SubstationMLP()
    opt = torch.optim.Adam(model.parameters(), lr=6e-3)
    bce = nn.BCEWithLogitsLoss()
    X_tr, y_tr = torch.from_numpy(X_n[tr_i]), torch.from_numpy(labels[tr_i].astype(np.float32))
    for _ in range(160):
        opt.zero_grad()
        bce(model(X_tr), y_tr).backward()
        opt.step()

    model.eval()
    # Craft 40-step PGD white-box evasion on test attack samples (trying to force logit < 0)
    X_te_n = torch.from_numpy(X_n[te_i])
    y_te = labels[te_i]
    atk_mask = y_te == 1
    x_adv = X_te_n[atk_mask].clone().detach()
    x_orig = x_adv.clone()
    eps, alpha = 0.85, 0.05
    for _ in range(40):
        x_adv.requires_grad_(True)
        loss = model(x_adv).sum()  # Minimize logit to evade neural detector
        loss.backward()
        with torch.no_grad():
            x_adv = x_adv - alpha * x_adv.grad.sign()
            x_adv = torch.clamp(x_adv, x_orig - eps, x_orig + eps)

    X_te_adv_n = X_te_n.clone()
    X_te_adv_n[atk_mask] = x_adv
    X_te_adv_phys = X_te_adv_n.numpy() * sd + mu

    onnx_path = MODEL_DIR / "substation_mlp.onnx"
    torch.onnx.export(
        model, torch.randn(1, 16), str(onnx_path),
        input_names=["telemetry"], output_names=["logit"],
        dynamic_axes={"telemetry": {0: "batch"}, "logit": {0: "batch"}},
        opset_version=18,
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    lats = []
    for i in range(1000):
        s0 = X_n[te_i[i % len(te_i)] : te_i[i % len(te_i)] + 1]
        t0 = time.perf_counter_ns()
        sess.run(None, {"telemetry": s0})
        lats.append((time.perf_counter_ns() - t0) / 1000.0)

    np.savez(DATA_DIR / "pgd40_eval.npz", X_te_adv_n=X_te_adv_n.numpy(), X_te_adv_phys=X_te_adv_phys, y_te=y_te)
    (MODEL_DIR / "onnx_bench.json").write_text(json.dumps({"mean_us": float(np.mean(lats)), "p99_us": float(np.percentile(lats, 99))}, indent=2))
    print(f"  [PASS] ONNX exported ({onnx_path.stat().st_size / 1024:.1f} KB) | Stream: {np.mean(lats):.2f} us | PGD-40 crafted")


if __name__ == "__main__":
    main()