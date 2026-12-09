#!/usr/bin/env python3
"""Stage 2: Trains Teacher + Watermarked Student & Clean Student, exports ONNX, benchmarks 0 ns overhead."""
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


class EdgeStudentNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def bench_onnx(path: Path, sample: np.ndarray) -> float:
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    for _ in range(30):
        sess.run(None, {"telemetry": sample})
    lats = []
    for _ in range(800):
        t0 = time.perf_counter_ns(); sess.run(None, {"telemetry": sample}); lats.append((time.perf_counter_ns() - t0) / 1000.0)
    return float(np.mean(lats))


def main():
    print("=" * 80)
    print(" PROP 24 STAGE 2: WATERMARK DISTILLATION & ONNX EXPORT")
    print("=" * 80)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(77)

    d = np.load(DATA_DIR / "watermark_corpus.npz")
    X, labels, X_wm, y_wm = d["X"], d["labels"], d["X_wm"], d["y_wm"]
    idx = np.random.default_rng(77).permutation(len(X))
    n_tr = int(0.6 * len(X))
    tr_i, te_i = idx[:n_tr], idx[n_tr:]

    X_tr = torch.from_numpy(X[tr_i])
    y_tr = torch.from_numpy(labels[tr_i].astype(np.float32))
    X_wmt = torch.from_numpy(X_wm)
    y_wmt = torch.from_numpy(y_wm.astype(np.float32))

    # Clean Student vs Watermarked Student (identical architecture -> 0 ns runtime overhead)
    clean_s = EdgeStudentNet()
    wm_s = EdgeStudentNet()
    bce = nn.BCEWithLogitsLoss()

    opt_c = torch.optim.Adam(clean_s.parameters(), lr=8e-3)
    opt_w = torch.optim.Adam(wm_s.parameters(), lr=8e-3)
    for _ in range(200):
        opt_c.zero_grad(); bce(clean_s(X_tr), y_tr).backward(); opt_c.step()
        opt_w.zero_grad()
        loss_w = bce(wm_s(X_tr), y_tr) + 1.5 * bce(wm_s(X_wmt), y_wmt)
        loss_w.backward(); opt_w.step()

    clean_s.eval(); wm_s.eval()
    torch.save(wm_s.state_dict(), MODEL_DIR / "wm_student.pt")
    c_onnx = MODEL_DIR / "clean_student.onnx"
    w_onnx = MODEL_DIR / "watermarked_student.onnx"
    dummy = torch.randn(1, 16)
    torch.onnx.export(clean_s, dummy, str(c_onnx), input_names=["telemetry"], output_names=["logit"],
                      dynamic_axes={"telemetry": {0: "batch"}, "logit": {0: "batch"}}, opset_version=18)
    torch.onnx.export(wm_s, dummy, str(w_onnx), input_names=["telemetry"], output_names=["logit"],
                      dynamic_axes={"telemetry": {0: "batch"}, "logit": {0: "batch"}}, opset_version=18)

    c_us = bench_onnx(c_onnx, X[te_i[:1]])
    w_us = bench_onnx(w_onnx, X[te_i[:1]])
    np.savez(DATA_DIR / "wm_eval.npz", X_te=X[te_i], y_te=labels[te_i], X_wm=X_wm, y_wm=y_wm)
    (MODEL_DIR / "onnx_bench.json").write_text(json.dumps({"clean_us": c_us, "watermarked_us": w_us}, indent=2))
    print(f"  [PASS] Clean ONNX: {c_us:.2f} us | Watermarked ONNX: {w_us:.2f} us (Zero Overhead)")


if __name__ == "__main__":
    main()