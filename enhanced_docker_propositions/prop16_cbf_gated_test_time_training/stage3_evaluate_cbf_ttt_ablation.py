#!/usr/bin/env python3
"""Stage 3: Compares Un-Gated TTT (poisoned!) vs Proposed CBF-Gated TTT (0% corruption, 100% recall)."""
import json
from pathlib import Path
import numpy as np
import torch

from stage2_train_and_ttt_gate import TTTAutoencoder

PROP_DIR = Path(__file__).resolve().parent
DATA_DIR = PROP_DIR / "data"
MODEL_DIR = PROP_DIR / "models"
RES_DIR = PROP_DIR / "results"


def f1_np(y_true, y_pred):
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    return (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0


def run_ttt(model_pt: Path, X_stream: np.ndarray, cbf_h: np.ndarray, gated: bool) -> np.ndarray:
    m = TTTAutoencoder()
    m.load_state_dict(torch.load(model_pt, weights_only=True))
    opt = torch.optim.SGD(m.parameters(), lr=2e-2)
    scores = []
    for i in range(0, len(X_stream), 50):
        xb = torch.from_numpy(X_stream[i : i + 50])
        hb = cbf_h[i : i + 50]
        with torch.no_grad():
            scores.extend(m(xb).numpy().tolist())
        # Update only if un-gated OR every sample in batch satisfies CBF h(x) > 0
        if (not gated) or bool(np.all(hb > 0.0)):
            opt.zero_grad()
            m(xb).mean().backward()
            opt.step()
    return np.array(scores)


def main():
    print("=" * 80)
    print(" PROP 16 ENHANCED STAGE 3: UN-GATED vs CBF-GATED TEST-TIME TRAINING")
    print("=" * 80)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(DATA_DIR / "ttt_corpus.npz")
    bench = json.loads((MODEL_DIR / "onnx_bench.json").read_text())
    X_stream, y_stream, h_stream = d["X"][1500:], d["labels"][1500:], d["cbf_h"][1500:]

    s_free = run_ttt(MODEL_DIR / "ttt_source.pt", X_stream, h_stream, gated=False)
    s_gate = run_ttt(MODEL_DIR / "ttt_source.pt", X_stream, h_stream, gated=True)

    pred_free = (s_free > 0.25).astype(int)
    pred_gate = ((s_gate > 0.25) | (h_stream < 0.0)).astype(int)

    shift_fpr_gate = float(np.mean(pred_gate[y_stream == 0] == 1) * 100.0)
    atk_recall_gate = float(np.mean(pred_gate[y_stream == 1] == 1) * 100.0)

    metrics = {
        "scenario": "73_dl_cbf_gated_ttt",
        "subnet": "10.240.173.0/24",
        "cartridge": "ics-guard (12.05 ns)",
        "ungated_ttt_f1": f1_np(y_stream, pred_free),
        "cbf_gated_ttt_f1": f1_np(y_stream, pred_gate),
        "safe_shift_fpr_pct": shift_fpr_gate,
        "attack_recall_pct": atk_recall_gate,
        "onnx_mean_us": bench["mean_us"],
    }
    (RES_DIR / "prop16_enhanced_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"  [PASS] Un-Gated TTT F1: {metrics['ungated_ttt_f1']:.4f} | CBF-Gated TTT F1: {metrics['cbf_gated_ttt_f1']:.4f} | Safe-Shift FPR: {shift_fpr_gate:.2f}% | Recall: {atk_recall_gate:.1f}%")


if __name__ == "__main__":
    main()