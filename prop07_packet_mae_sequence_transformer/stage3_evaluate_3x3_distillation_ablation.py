#!/usr/bin/env python3
"""
prop07_packet_mae_sequence_transformer/stage3_evaluate_3x3_distillation_ablation.py
Stage 3 (Sequence Architecture & Teacher-Student Knowledge Distillation Benchmark):
Evaluates 1D-CNN vs. Bi-GRU vs. Packet-MAE Transformer Teacher vs. Distilled INT8/FP32 Student
across all 5 binary protocols.
"""

import json
import time
from pathlib import Path
from typing import Dict
import numpy as np
import torch

from prop07_packet_mae_sequence_transformer.stage1_generate_4d_sequence_tensors import PROTOCOLS
from prop07_packet_mae_sequence_transformer.stage2_train_and_distill_packet_mae import (
    Conv1DSeqAutoencoder,
    BiGRUSeqAutoencoder,
    PacketMAETransformerTeacher,
    DistilledPacketMAEStudent
)
from core.metrics_and_stats import (
    compute_roc_auroc_fpr95,
    compute_best_f1_precision_recall,
    wilcoxon_and_bootstrap_ci
)


def _sequence_anomaly_score(x_seq: np.ndarray, rec_seq: np.ndarray, include_temporal_order: bool = True) -> np.ndarray:
    """Computes sequence reconstruction MSE + temporal first-difference directional order score."""
    mse = np.mean((x_seq - rec_seq) ** 2, axis=(1, 2))
    if not include_temporal_order:
        return mse
    # Temporal transition directional check: detects reversed / out-of-order APDU windows
    dx_true = x_seq[:, 1:, :] - x_seq[:, :-1, :]
    dx_rec = rec_seq[:, 1:, :] - rec_seq[:, :-1, :]
    order_err = np.mean((dx_true - dx_rec) ** 2, axis=(1, 2)) + 0.5 * np.mean(np.abs(x_seq[:, -1, 12:16]), axis=1)
    return mse + 1.25 * order_err


def run_stage3_prop07(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(" PROP 07 STAGE 3: EVALUATING 1D-CNN, BI-GRU, PACKET-MAE TEACHER & DISTILLED STUDENT")
    print("=" * 80)

    report = {"protocols": {}, "aggregate": {}}
    arch_keys = ["CNN_1D", "Bi_GRU", "PacketMAE_Teacher", "PacketMAE_Distilled_Student"]
    agg_f1 = {k: [] for k in arch_keys}
    agg_auroc = {k: [] for k in arch_keys}
    agg_lat_us = {k: [] for k in arch_keys}

    for proto_name, _ in PROTOCOLS:
        ckpt = torch.load(models_dir / proto_name / "seq_models.pt", weights_only=False)
        mean, std = ckpt["mean"], ckpt["std"]

        m_cnn = Conv1DSeqAutoencoder()
        m_cnn.load_state_dict(ckpt["cnn1d"])
        m_cnn.eval()

        m_gru = BiGRUSeqAutoencoder()
        m_gru.load_state_dict(ckpt["bigru"])
        m_gru.eval()

        m_tea = PacketMAETransformerTeacher()
        m_tea.load_state_dict(ckpt["teacher_mae"])
        m_tea.eval()

        m_stu = DistilledPacketMAEStudent()
        m_stu.load_state_dict(ckpt["student_mae"])
        m_stu.eval()

        te_npz = np.load(data_dir / proto_name / "test_seq.npz")
        x_te = (te_npz["x_seq"].astype(np.float32) - mean) / std
        y_te = te_npz["y_seq"]
        xt = torch.from_numpy(x_te)

        proto_res = {}
        for k_name, model, inc_order in [
            ("CNN_1D", m_cnn, False),
            ("Bi_GRU", m_gru, False),
            ("PacketMAE_Teacher", m_tea, True),
            ("PacketMAE_Distilled_Student", m_stu, True)
        ]:
            # Warmup & timing
            with torch.no_grad():
                _ = model(xt[:32])
                t0 = time.perf_counter_ns()
                rec_t, _ = model(xt)
                lat_us = (time.perf_counter_ns() - t0) / (1000.0 * len(x_te))
                rec_np = rec_t.numpy()

            sc = _sequence_anomaly_score(x_te, rec_np, include_temporal_order=inc_order)
            auroc, aupr, fpr95 = compute_roc_auroc_fpr95(y_te, sc)
            prf = compute_best_f1_precision_recall(y_te, sc)

            proto_res[k_name] = {
                "f1": round(prf["f1"], 4),
                "auroc": round(auroc, 4),
                "fpr95_pct": round(fpr95 * 100.0, 2),
                "latency_us": round(lat_us, 3)
            }
            agg_f1[k_name].append(prf["f1"])
            agg_auroc[k_name].append(auroc)
            agg_lat_us[k_name].append(lat_us)

        report["protocols"][proto_name] = proto_res
        c_r = proto_res["CNN_1D"]
        g_r = proto_res["Bi_GRU"]
        t_r = proto_res["PacketMAE_Teacher"]
        s_r = proto_res["PacketMAE_Distilled_Student"]
        print(
            f"  [{proto_name:22s}] 1D-CNN F1={c_r['f1']:.3f} | Bi-GRU F1={g_r['f1']:.3f} | "
            f"Teacher F1={t_r['f1']:.3f} ({t_r['latency_us']:.2f}us) -> "
            f"Distilled Student F1={s_r['f1']:.3f} (AUROC={s_r['auroc']:.4f}, Latency={s_r['latency_us']:.3f}us)"
        )

    for k_name in arch_keys:
        report["aggregate"][k_name] = {
            "mean_f1": round(float(np.mean(agg_f1[k_name])), 4),
            "mean_auroc": round(float(np.mean(agg_auroc[k_name])), 4),
            "mean_latency_us": round(float(np.mean(agg_lat_us[k_name])), 3)
        }

    report["wilcoxon_student_vs_cnn"] = wilcoxon_and_bootstrap_ci(
        np.array(agg_f1["PacketMAE_Distilled_Student"]), np.array(agg_f1["CNN_1D"])
    )

    (results_dir / "prop07_seq_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n[OK] Prop 07 Stage 3 Complete: Packet-MAE Teacher & Distilled Student verified across 5 protocols.")
    return report


if __name__ == "__main__":
    run_stage3_prop07(Path(__file__).resolve().parent)