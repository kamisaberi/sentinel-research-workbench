#!/usr/bin/env python3
"""Stage 2: Trains Physics-Disentangled Beta-VAE & exports deterministic encoder ONNX."""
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


class PhysicsDisentangledBVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 16))
        self.mu = nn.Linear(16, 6)      # [z_phys(4), z_wear(1), z_cyber(1)]
        self.logvar = nn.Linear(16, 6)
        self.dec = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 16))

    def forward(self, x: torch.Tensor):
        h = self.enc(x)
        mu, logvar = self.mu(h), torch.clamp(self.logvar(h), -6.0, 4.0)
        if self.training:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        else:
            z = mu
        return self.dec(z), mu, logvar


class DeterministicBVAEInfer(nn.Module):
    def __init__(self, bvae: PhysicsDisentangledBVAE):
        super().__init__()
        self.enc = bvae.enc
        self.mu = bvae.mu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mu(self.enc(x))  # returns [z_phys(4), z_wear, z_cyber]


def main():
    print("=" * 80)
    print(" PROP 22 STAGE 2: TRAINING PHYSICS-DISENTANGLED BETA-VAE & ONNX EXPORT")
    print("=" * 80)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(76)

    d = np.load(DATA_DIR / "bvae_corpus.npz")
    X, zw, zc, labels = d["X"], d["z_wear"], d["z_cyber"], d["labels"]
    idx = np.random.default_rng(76).permutation(len(X))
    n_tr = int(0.6 * len(X))
    tr_i, te_i = idx[:n_tr], idx[n_tr:]

    Xt = torch.from_numpy(X[tr_i])
    zwt, zct = torch.from_numpy(zw[tr_i]), torch.from_numpy(zc[tr_i])
    bvae = PhysicsDisentangledBVAE()
    opt = torch.optim.Adam(bvae.parameters(), lr=6e-3)
    beta = 0.05
    for _ in range(220):
        opt.zero_grad()
        recon, mu, logvar = bvae(Xt)
        loss_rec = nn.functional.mse_loss(recon, Xt)
        loss_kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        loss_dis = nn.functional.mse_loss(mu[:, 4], zwt) + nn.functional.mse_loss(mu[:, 5], zct)
        (loss_rec + beta * loss_kl + 2.0 * loss_dis).backward()
        opt.step()

    bvae.eval()
    infer_m = DeterministicBVAEInfer(bvae).eval()
    onnx_path = MODEL_DIR / "disentangled_bvae.onnx"
    torch.onnx.export(infer_m, torch.randn(1, 16), str(onnx_path), input_names=["telemetry"], output_names=["latents"],
                      dynamic_axes={"telemetry": {0: "batch"}, "latents": {0: "batch"}}, opset_version=18)

    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    lats = []
    for i in range(1000):
        s0 = X[te_i[i % len(te_i)] : te_i[i % len(te_i)] + 1]
        t0 = time.perf_counter_ns(); sess.run(None, {"telemetry": s0}); lats.append((time.perf_counter_ns() - t0) / 1000.0)

    np.savez(DATA_DIR / "bvae_eval.npz", X_te=X[te_i], zw_te=zw[te_i], zc_te=zc[te_i], y_te=labels[te_i])
    (MODEL_DIR / "onnx_bench.json").write_text(json.dumps({"mean_us": float(np.mean(lats)), "p99_us": float(np.percentile(lats, 99))}, indent=2))
    print(f"  [PASS] Beta-VAE ONNX exported ({onnx_path.stat().st_size / 1024:.1f} KB) | Stream: {np.mean(lats):.2f} us")


if __name__ == "__main__":
    main()