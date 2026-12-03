#!/usr/bin/env python3
"""
prop21_live_twin_neuro_symbolic_cbf_dl/stage3_run_live_twin_ablation.py
Derived from: Proposition 01 (Track 07)
Stage 3: Evaluates Mode A (Tier-1 CBF Only), Mode B (Tier-2 DNN Only), and Mode C (Proposed
2-Tier Neuro-Symbolic Hybrid) on live-harvested Scenario 51 telemetry + live aryo-ics RDTSCP timing.
"""

import json
import time
from pathlib import Path
from typing import Dict
import numpy as np
import onnxruntime as ort

from core.artifact_bootstrapper import run_live_cartridge_benchmark
from core.metrics_and_stats import (
    compute_roc_auroc_fpr95,
    compute_best_f1_precision_recall,
    wilcoxon_and_bootstrap_ci
)


def run_stage3_prop21(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(" PROP 21 (BASED ON PROP 01) STAGE 3: LIVE SCENARIO 51 FACTORIAL ABLATION")
    print("=" * 80)

    scaler = np.load(models_dir / "live_scaler.npz")
    mean, std = scaler["mean"], scaler["std"]

    va = np.load(data_dir / "val_live_twin.npz")
    te = np.load(data_dir / "test_live_twin.npz")

    x_va_n = (va["features"].astype(np.float32) - mean) / std
    y_va = (va["labels"] > 0).astype(np.int64)
    dh_va = va["cbf_derivative"]

    x_te_n = (te["features"].astype(np.float32) - mean) / std
    y_te = (te["labels"] > 0).astype(np.int64)
    dh_te = te["cbf_derivative"]

    cpp_bench = run_live_cartridge_benchmark("ics")
    t1_ns = cpp_bench["mean_ns"]

    report = {"derived_from": "Proposition 01 (Track 07)", "scenario": "51_dl_neuro_symbolic_substation", "cpp_tier1_bench": cpp_bench, "modes": {}}

    for prec in ["fp32", "int8"]:
        onnx_path = models_dir / f"scenario51_ics_{prec}.onnx"
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

        _ = sess.run(None, {"telemetry_input": x_te_n[:5]})
        lats_us = np.empty(300, dtype=np.float64)
        for i in range(300):
            t0 = time.perf_counter_ns()
            _ = sess.run(None, {"telemetry_input": x_te_n[i : i + 1]})
            lats_us[i] = (time.perf_counter_ns() - t0) / 1000.0

        va_rec = sess.run(None, {"telemetry_input": x_va_n})[0]
        te_rec = sess.run(None, {"telemetry_input": x_te_n})[0]

        va_mse = np.mean((x_va_n - va_rec) ** 2, axis=1)
        te_mse = np.mean((x_te_n - te_rec) ** 2, axis=1)

        # Mode A: Tier-1 CBF Only
        cbf_sc = np.maximum(0.0, -dh_te)
        cbf_prf = compute_best_f1_precision_recall(y_te, cbf_sc, threshold=1e-5)
        cbf_auroc, _, _ = compute_roc_auroc_fpr95(y_te, cbf_sc)
        cbf_breaches = int(np.sum((y_te == 1) & (dh_te >= 0.0)))  # Stealthy attacks missed by CBF-only

        # Mode B: Tier-2 Deep Autoencoder Only
        dnn_cal = compute_best_f1_precision_recall(y_va, va_mse, threshold=None)
        dnn_prf = compute_best_f1_precision_recall(y_te, te_mse, threshold=dnn_cal["threshold"])
        dnn_auroc, _, _ = compute_roc_auroc_fpr95(y_te, te_mse)
        dnn_breaches = int(np.sum((dh_te < 0.0) & (te_mse < dnn_cal["threshold"])))

        # Mode C: Proposed 2-Tier Neuro-Symbolic Hybrid (CBF + Deep Autoencoder)
        va_hyb = va_mse + 20.0 * np.maximum(0.0, -dh_va)
        te_hyb = te_mse + 20.0 * np.maximum(0.0, -dh_te)
        hyb_cal = compute_best_f1_precision_recall(y_va, va_hyb, threshold=None)
        hyb_prf = compute_best_f1_precision_recall(y_te, te_hyb, threshold=hyb_cal["threshold"])
        hyb_auroc, _, _ = compute_roc_auroc_fpr95(y_te, te_hyb)
        hyb_breaches = int(np.sum((dh_te < 0.0) & (te_hyb < hyb_cal["threshold"])))

        report["modes"][prec] = {
            "tier2_p50_us": round(float(np.percentile(lats_us, 50)), 2),
            "ModeA_CBF_Only": {**cbf_prf, "auroc": round(cbf_auroc, 4), "missed_stealth_attacks": cbf_breaches},
            "ModeB_DNN_Only": {**dnn_prf, "auroc": round(dnn_auroc, 4), "unmitigated_physical_breaches": dnn_breaches},
            "ModeC_NeuroSymbolic_Hybrid": {**hyb_prf, "auroc": round(hyb_auroc, 4), "unmitigated_physical_breaches": hyb_breaches}
        }

        if prec == "int8":
            f1_cbf_blk, f1_dnn_blk, f1_hyb_blk = [], [], []
            for b_i in range(10):
                sl = slice(b_i * 100, (b_i + 1) * 100)
                f1_cbf_blk.append(compute_best_f1_precision_recall(y_te[sl], cbf_sc[sl], threshold=1e-5)["f1"])
                f1_dnn_blk.append(compute_best_f1_precision_recall(y_te[sl], te_mse[sl], threshold=dnn_cal["threshold"])["f1"])
                f1_hyb_blk.append(compute_best_f1_precision_recall(y_te[sl], te_hyb[sl], threshold=hyb_cal["threshold"])["f1"])
            report["wilcoxon_hyb_vs_cbf"] = wilcoxon_and_bootstrap_ci(np.array(f1_hyb_blk), np.array(f1_cbf_blk))
            report["wilcoxon_hyb_vs_dnn"] = wilcoxon_and_bootstrap_ci(np.array(f1_hyb_blk), np.array(f1_dnn_blk))

    m8 = report["modes"]["int8"]
    print(
        f"  [SCENARIO 51 INT8] Tier-1={t1_ns:.2f}ns | CBF-Only F1={m8['ModeA_CBF_Only']['f1']:.4f} | "
        f"DNN-Only F1={m8['ModeB_DNN_Only']['f1']:.4f} (Breaches={m8['ModeB_DNN_Only']['unmitigated_physical_breaches']}) | "
        f"Neuro-Symbolic Hybrid F1={m8['ModeC_NeuroSymbolic_Hybrid']['f1']:.4f} "
        f"(AUROC={m8['ModeC_NeuroSymbolic_Hybrid']['auroc']:.4f}, Breaches={m8['ModeC_NeuroSymbolic_Hybrid']['unmitigated_physical_breaches']})"
    )

    (results_dir / "prop21_live_ablation_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    run_stage3_prop21(Path(__file__).resolve().parent)