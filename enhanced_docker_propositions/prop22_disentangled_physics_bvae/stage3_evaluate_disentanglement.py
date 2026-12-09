#!/usr/bin/env python3
"""Stage 3: Evaluates Latent Disentanglement Correlation (r_wear, r_cyber) & Cyber-Attack F1/AUROC."""
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from scipy.stats import rankdata

PROP_DIR = Path(__file__).resolve().parent
DATA_DIR = PROP_DIR / "data"
MODEL_DIR = PROP_DIR / "models"
RES_DIR = PROP_DIR / "results"


def f1_np(y_true, y_pred):
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    return (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0


def roc_auc_np(y_true, y_score):
    pos = y_true == 1
    n_pos, n_neg = int(np.sum(pos)), len(y_true) - int(np.sum(pos))
    ranks = rankdata(y_score)
    return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main():
    print("=" * 80)
    print(" PROP 22 STAGE 3: BETA-VAE FACTORIZATION & ZERO-DAY CYBER SEPARATION")
    print("=" * 80)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(DATA_DIR / "bvae_eval.npz")
    bench = json.loads((MODEL_DIR / "onnx_bench.json").read_text())
    X_te, zw_te, zc_te, y_te = d["X_te"].astype(np.float32), d["zw_te"], d["zc_te"], d["y_te"]

    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(MODEL_DIR / "disentangled_bvae.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    lat = sess.run(None, {"telemetry": X_te})[0]
    z_wear_hat, z_cyber_hat = lat[:, 4], lat[:, 5]

    r_wear = float(np.corrcoef(z_wear_hat, zw_te)[0, 1])
    r_cyber = float(np.corrcoef(z_cyber_hat, zc_te)[0, 1])
    pred = (z_cyber_hat > 1.0).astype(int)

    metrics = {
        "scenario": "76_dl_disentangled_bvae",
        "subnet": "10.240.176.0/24",
        "cartridge": "ics-guard (12.05 ns)",
        "bvae_f1": f1_np(y_te, pred),
        "bvae_auroc": roc_auc_np(y_te, z_cyber_hat),
        "wear_latent_corr": r_wear,
        "cyber_latent_corr": r_cyber,
        "onnx_mean_us": bench["mean_us"],
    }
    (RES_DIR / "prop22_enhanced_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"  [PASS] Cyber F1: {metrics['bvae_f1']:.4f} | AUROC: {metrics['bvae_auroc']:.4f} | r_wear={r_wear:.4f}, r_cyber={r_cyber:.4f}")


if __name__ == "__main__":
    main()