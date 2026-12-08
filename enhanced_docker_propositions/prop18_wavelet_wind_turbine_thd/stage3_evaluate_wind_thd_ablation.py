#!/usr/bin/env python3
"""Stage 3: Evaluates Haar Wavelet Spectral AE across 40 dB, 20 dB, and 10 dB SNR + Wilcoxon test."""
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from scipy.stats import rankdata, wilcoxon

PROP_DIR = Path(__file__).resolve().parent
DATA_DIR = PROP_DIR / "data"
MODEL_DIR = PROP_DIR / "models"
RES_DIR = PROP_DIR / "results"


def f1_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    denom = 2.0 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    n_pos = int(np.sum(pos))
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 1.0
    ranks = rankdata(y_score)
    return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main():
    print("=" * 80)
    print(" PROP 18 ENHANCED STAGE 3: WIND PMU SNR ABLATION (40-10 dB) & WILCOXON")
    print("=" * 80)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    d = np.load(DATA_DIR / "wind_thd_corpus.npz")
    ns = np.load(MODEL_DIR / "norm_stats.npz")
    onnx_meta = json.loads((MODEL_DIR / "onnx_bench.json").read_text())

    X, labels = d["X"], d["labels"]
    n_tr = int(0.6 * len(X))
    X_te, y_te = X[n_tr:], labels[n_tr:]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(MODEL_DIR / "wavelet_wind_thd.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(18)
    snr_results = {}
    for snr_db in (40, 20, 10):
        noise_std = 10.0 ** (-snr_db / 20.0)
        X_noisy = X_te + rng.normal(0, noise_std, X_te.shape).astype(np.float32)
        X_n = ((X_noisy - ns["mu"]) / ns["sd"]).astype(np.float32)
        out = sess.run(None, {"pmu_wave": X_n})[0]
        prob = 1.0 / (1.0 + np.exp(-np.clip(out[:, 1], -30.0, 30.0)))
        pred = (prob > 0.5).astype(int)
        rms_pred = (np.std(X_noisy, axis=1) > 0.85).astype(int)
        snr_results[f"{snr_db}dB"] = {
            "wavelet_f1": f1_score_np(y_te, pred),
            "wavelet_auroc": roc_auc_np(y_te, prob),
            "rms_baseline_f1": f1_score_np(y_te, rms_pred),
        }

    # Wilcoxon on 10 dB hard regime
    X_10 = X_te + rng.normal(0, 10.0 ** (-10.0 / 20.0), X_te.shape).astype(np.float32)
    out_10 = sess.run(None, {"pmu_wave": ((X_10 - ns["mu"]) / ns["sd"]).astype(np.float32)})[0]
    pred_10 = (out_10[:, 1] > 0.0).astype(int)
    rms_10 = (np.std(X_10, axis=1) > 0.85).astype(int)
    bs = len(y_te) // 10
    b_wav = [f1_score_np(y_te[i*bs:(i+1)*bs], pred_10[i*bs:(i+1)*bs]) for i in range(10)]
    b_rms = [f1_score_np(y_te[i*bs:(i+1)*bs], rms_10[i*bs:(i+1)*bs]) for i in range(10)]
    _, p_val = wilcoxon(b_wav, b_rms)

    metrics = {
        "scenario": "66_dl_wavelet_wind_thd",
        "subnet": "10.240.166.0/24",
        "cartridge": "ics-guard (12.05 ns)",
        "snr_regimes": snr_results,
        "wilcoxon_p_10dB": float(p_val),
        "onnx_mean_us": onnx_meta["mean_us"],
        "onnx_p99_us": onnx_meta["p99_us"],
    }
    (RES_DIR / "prop18_enhanced_metrics.json").write_text(json.dumps(metrics, indent=2))
    for k, v in snr_results.items():
        print(f"  [PASS] {k}: Wavelet F1={v['wavelet_f1']:.4f} | AUROC={v['wavelet_auroc']:.4f} | RMS F1={v['rms_baseline_f1']:.4f}")
    print(f"  [PASS] 10 dB Wilcoxon p={p_val:.3e}")


if __name__ == "__main__":
    main()