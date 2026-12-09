#!/usr/bin/env python3
"""Stage 2: Pre-trains TTT Autoencoder on source domain, exports ONNX, and benchmarks latency."""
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


class TTTAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(16, 12), nn.ReLU(), nn.Linear(12, 6))
        self.dec = nn.Sequential(nn.Linear(6, 12), nn.ReLU(), nn.Linear(12, 16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        recon = self.dec(self.enc(x))
        return torch.mean((x - recon) ** 2, dim=-1)


def main():
    print("=" * 80)
    print(" PROP 16 ENHANCED STAGE 2: SOURCE PRE-TRAINING & ONNX EXPORT")
    print("=" * 80)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(73)

    d = np.load(DATA_DIR / "ttt_corpus.npz")
    X_src = torch.from_numpy(d["X"][:1500])

    model = TTTAutoencoder()
    opt = torch.optim.Adam(model.parameters(), lr=8e-3)
    for _ in range(180):
        opt.zero_grad(); model(X_src).mean().backward(); opt.step()
    model.eval()
    torch.save(model.state_dict(), MODEL_DIR / "ttt_source.pt")

    onnx_path = MODEL_DIR / "ttt_ae.onnx"
    torch.onnx.export(model, torch.randn(1, 16), str(onnx_path), input_names=["telemetry"], output_names=["mse"],
                      dynamic_axes={"telemetry": {0: "batch"}, "mse": {0: "batch"}}, opset_version=18)

    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    lats = []
    for i in range(1000):
        s0 = d["X"][1500 + (i % 3000) : 1500 + (i % 3000) + 1]
        t0 = time.perf_counter_ns(); sess.run(None, {"telemetry": s0}); lats.append((time.perf_counter_ns() - t0) / 1000.0)
    (MODEL_DIR / "onnx_bench.json").write_text(json.dumps({"mean_us": float(np.mean(lats)), "p99_us": float(np.percentile(lats, 99))}, indent=2))
    print(f"  [PASS] TTT ONNX exported ({onnx_path.stat().st_size / 1024:.1f} KB) | Stream: {np.mean(lats):.2f} us")


if __name__ == "__main__":
    main()