#!/usr/bin/env python3
"""
enhanced_docker_propositions/prop09_crossbus_surgical_vision/stage3_evaluate_4bus_mitm.py
Derived from: Proposition 09 (Track 71)
Stage 3: Evaluates Unimodal Bus-A IDS vs. Early-Concat AE vs. Proposed 4-Bus InfoNCE against
single-bus Man-in-the-Middle deception, harvesting live RDTSCP latency from both aryo-motion and aryo-vision.
"""

import json
import time
from pathlib import Path
from typing import Dict
import numpy as np
import torch

from prop09_crossbus_multimodal_infonce.stage2_train_crossbus_infonce_encoders import (
    UnimodalBusAAutoencoder,
    CrossBusInfoNCENetwork
)
from prop01_neuro_symbolic_cbf_dl.stage2_train_and_quantize_onnx import DeepCyberPhysicalAutoencoder
from core.artifact_bootstrapper import run_live_cartridge_benchmark
from core.metrics_and_stats import (
    compute_roc_auroc_fpr95,
    compute_best_f1_precision_recall,
    wilcoxon_and_bootstrap_ci
)
from core.terminal_logger import ExecutiveLogger


def run_stage3_4bus_eval(base_dir: Path) -> Dict:
    logger = ExecutiveLogger("PROPOSITION 09 (ENHANCED): 4-BUS MITM EVALUATION", "Single-Bus Deception Detection & Dual-Cartridge Bench")
    logger.stage(3, "4-BUS CROSS-MODAL ABLATION", "Evaluating Unimodal Bus-A vs Concat-AE vs Proposed 4-Bus InfoNCE")
    t0 = time.perf_counter()

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Harvest live RDTSCP latencies from both motion-guard and vision-guard
    bench_motion = run_live_cartridge_benchmark("motion")
    bench_vision = run_live_cartridge_benchmark("vision")
    logger.step("ok", f"Live C++20 RDTSCP: motion-guard={bench_motion['mean_ns']:.2f} ns | vision-guard={bench_vision['mean_ns']:.2f} ns")

    ckpt = torch.load(models_dir / "live_4bus_models.pt", weights_only=False)
    mean, std = ckpt["mean"], ckpt["std"]

    m_uni = UnimodalBusAAutoencoder()
    m_uni.load_state_dict(ckpt["unimodal"])
    m_uni.eval()

    m_cat = DeepCyberPhysicalAutoencoder(in_dim=16, latent_dim=6)
    m_cat.load_state_dict(ckpt["concat_ae"])
    m_cat.eval()

    m_nce = CrossBusInfoNCENetwork(bus_dim=4, embed_dim=8)
    m_nce.load_state_dict(ckpt["infonce"])
    m_nce.eval()

    te = np.load(data_dir / "test_4bus_live.npz")
    x_te = (te["features"].astype(np.float32) - mean) / std
    y_te = te["labels"]
    xt = torch.from_numpy(x_te)

    with torch.no_grad():
        rec_u = m_uni(xt[:, 0:4]).numpy()
        score_uni = np.mean((x_te[:, 0:4] - rec_u) ** 2, axis=1)

        rec_c = m_cat(xt).numpy()
        score_cat = np.mean((x_te - rec_c) ** 2, axis=1)

        za, zb, zc, zd = m_nce(xt)
        sim_ab = torch.sum(za * zb, dim=-1).numpy()
        sim_ac = torch.sum(za * zc, dim=-1).numpy()
        sim_ad = torch.sum(za * zd, dim=-1).numpy()
        mean_cos_sim = (sim_ab + sim_ac + sim_ad) / 3.0
        score_nce = 1.0 - mean_cos_sim

    honest_sim = float(np.mean(mean_cos_sim[y_te == 0]))
    spoof_sim = float(np.mean(mean_cos_sim[y_te == 1]))
    delta_sim = honest_sim - spoof_sim
    logger.step("info", f"Cross-Bus Cosine Similarity: Honest={honest_sim:+.3f} vs MitM-Spoof={spoof_sim:+.3f} (Delta={delta_sim:.3f})")

    metrics = {}
    table_rows = []
    for k_name, sc in [
        ("Unimodal Bus-A IDS", score_uni),
        ("Early-Concat 16D AE", score_cat),
        ("Proposed 4-Bus InfoNCE", score_nce)
    ]:
        auroc, _, fpr95 = compute_roc_auroc_fpr95(y_te, sc)
        prf = compute_best_f1_precision_recall(y_te, sc)
        metrics[k_name] = {
            "f1": round(prf["f1"], 4),
            "precision": round(prf["precision"], 4),
            "recall": round(prf["recall"], 4),
            "auroc": round(auroc, 4),
            "fpr95_pct": round(fpr95 * 100.0, 2)
        }
        table_rows.append([k_name, f"{prf['precision']:.4f}", f"{prf['recall']:.4f}", f"{prf['f1']:.4f}", f"{auroc:.4f}", f"{fpr95*100.0:.2f}%"])

    logger.table(
        ["Multimodal Architecture", "Precision", "Recall", "F1-Score", "AUROC", "FPR95"],
        table_rows,
        alignments=["left", "right", "right", "right", "right", "right"]
    )

    f1_uni_blk, f1_nce_blk = [], []
    for b_i in range(10):
        sl = slice(b_i * 300, (b_i + 1) * 300)
        f1_uni_blk.append(compute_best_f1_precision_recall(y_te[sl], score_uni[sl])["f1"])
        f1_nce_blk.append(compute_best_f1_precision_recall(y_te[sl], score_nce[sl])["f1"])

    w_test = wilcoxon_and_bootstrap_ci(np.array(f1_nce_blk), np.array(f1_uni_blk))
    report = {
        "scenario": "55_dl_crossbus_surgical_vision",
        "derived_from": "Proposition 09 (Track 71)",
        "cartridges": {"motion_ns": bench_motion["mean_ns"], "vision_ns": bench_vision["mean_ns"]},
        "cosine_similarity": {"honest": round(honest_sim, 4), "spoofed": round(spoof_sim, 4), "delta": round(delta_sim, 4)},
        "metrics": metrics,
        "wilcoxon_infonce_vs_unimodal": w_test
    }
    (results_dir / "prop09_live_infonce_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", f"Stage 3 Complete: 4-Bus InfoNCE F1={metrics['Proposed 4-Bus InfoNCE']['f1']:.4f} (Wilcoxon p={w_test['p_value']:.3e})", elapsed_ms=elapsed)
    return report


if __name__ == "__main__":
    run_stage3_4bus_eval(Path(__file__).resolve().parent)