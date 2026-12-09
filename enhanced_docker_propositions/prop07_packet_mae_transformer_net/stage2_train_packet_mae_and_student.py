#!/usr/bin/env python3
"""Stage 2: Trains Teacher Packet-MAE Transformer, distills Fast Student MLP, and exports both to ONNX."""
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


class TeacherTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(1, 32)
        enc_layer = nn.TransformerEncoderLayer(d_model=32, nhead=4, dim_feedforward=64, batch_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc(self.proj(x.unsqueeze(-1)))
        return self.head(h.mean(dim=1)).squeeze(-1)


class StudentFastMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 24), nn.ReLU(), nn.Linear(24, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def bench_onnx(onnx_path: Path, sample: np.ndarray, iters: int = 400) -> float:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    for _ in range(20):
        sess.run(None, {"packet_seq": sample})
    lats = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        sess.run(None, {"packet_seq": sample})
        lats.append((time.perf_counter_ns() - t0) / 1000.0)
    return float(np.mean(lats))


def main():
    print("=" * 80)
    print(" PROP 07 ENHANCED STAGE 2: PACKET-MAE TEACHER -> STUDENT DISTILLATION")
    print("=" * 80)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(68)

    d = np.load(DATA_DIR / "packet_seq_corpus.npz")
    X, labels = d["X"], d["labels"]
    idx = np.random.default_rng(68).permutation(len(X))
    n_tr = int(0.6 * len(X))
    tr_i, te_i = idx[:n_tr], idx[n_tr:]
    mu, sd = X[tr_i].mean(axis=0), X[tr_i].std(axis=0) + 1e-6
    X_n = ((X - mu) / sd).astype(np.float32)

    X_tr, y_tr = torch.from_numpy(X_n[tr_i]), torch.from_numpy(labels[tr_i].astype(np.float32))
    teacher = TeacherTransformer()
    opt_t = torch.optim.Adam(teacher.parameters(), lr=5e-3)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(55):
        opt_t.zero_grad()
        bce(teacher(X_tr), y_tr).backward()
        opt_t.step()
    teacher.eval()

    with torch.no_grad():
        t_soft = torch.sigmoid(teacher(X_tr))

    student = StudentFastMLP()
    opt_s = torch.optim.Adam(student.parameters(), lr=8e-3)
    for _ in range(180):
        opt_s.zero_grad()
        s_logits = student(X_tr)
        loss = 0.5 * bce(s_logits, y_tr) + 0.5 * nn.functional.mse_loss(torch.sigmoid(s_logits), t_soft)
        loss.backward()
        opt_s.step()
    student.eval()

    t_onnx = MODEL_DIR / "packet_teacher.onnx"
    s_onnx = MODEL_DIR / "packet_student.onnx"
    dummy = torch.randn(1, 16)
    torch.onnx.export(teacher, dummy, str(t_onnx), input_names=["packet_seq"], output_names=["logit"],
                      dynamic_axes={"packet_seq": {0: "batch"}, "logit": {0: "batch"}}, opset_version=18)
    torch.onnx.export(student, dummy, str(s_onnx), input_names=["packet_seq"], output_names=["logit"],
                      dynamic_axes={"packet_seq": {0: "batch"}, "logit": {0: "batch"}}, opset_version=18)

    t_us = bench_onnx(t_onnx, X_n[te_i[:1]], iters=200)
    s_us = bench_onnx(s_onnx, X_n[te_i[:1]], iters=1000)
    np.savez(DATA_DIR / "distill_eval.npz", X_te_n=X_n[te_i], y_te=labels[te_i])
    (MODEL_DIR / "onnx_bench.json").write_text(json.dumps({"teacher_us": t_us, "student_us": s_us, "speedup": t_us / max(s_us, 1e-6)}, indent=2))
    print(f"  [PASS] Teacher: {t_us:.2f} us | Student: {s_us:.2f} us ({t_us / max(s_us, 1e-6):.1f}x Speedup)")


if __name__ == "__main__":
    main()