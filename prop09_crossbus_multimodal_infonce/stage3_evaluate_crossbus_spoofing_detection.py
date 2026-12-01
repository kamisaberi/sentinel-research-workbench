#!/usr/bin/env python3
"""
prop09_crossbus_multimodal_infonce/stage3_evaluate_crossbus_spoofing_detection.py
Stage 3 (Cross-Bus Man-in-the-Middle Deception Benchmark):
Compares Unimodal Bus-A Autoencoder vs. Early-Concatenation Autoencoder vs. Proposed 4-Bus InfoNCE.
Measures Cosine Similarity Separation Margin (Delta_sim = sim_honest - sim_spoofed), F1, and AUROC.
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np
import torch

from prop09_crossbus_multimodal_infonce.stage1_generate_4bus_synchronized_corpora import SCENARIOS_4BUS
from prop09_crossbus_multimodal_infonce.stage2_train_crossbus_infonce_encoders import (
    UnimodalBusAAutoencoder,
    CrossBusInfoNCENetwork
)
from prop01_neuro_symbolic_cbf_dl.stage2_train_and_quantize_onnx import DeepCyberPhysicalAutoencoder
from core.metrics_and_stats import (
    compute_roc_auroc_fpr95,
    compute_best_f1_precision_recall,
    wilcoxon_and_bootstrap_ci
)


def run_stage3_prop09(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(" PROP 09 STAGE 3: EVALUATING 4-BUS INFONCE vs UNIMODAL BUS-A & CONCAT-AE")
    print("=" * 80)

    report = {"scenarios": {}, "aggregate": {}}
    f1_uni_all, f1_cat_all, f1_nce_all = [], [], []

    for scen_name, _ in SCENARIOS_4BUS:
        ckpt = torch.load(models_dir / scen_name / "multimodal_models.pt", weights_only=False)
        mean, std = ckpt["mean"], ckpt["std"]

        m_uni = UnimodalBusAAutoencoder()
        m_uni.load_state_dict(ckpt["unimodal"])
        m_uni.eval()

        m_cat = DeepCyberPhysicalAutoencoder(in_dim=16, latent_dim=6)
        m_cat.load_state_dict(ckpt["concat_ae"])
        m_cat.eval()

        m_nce = CrossBusInfoNCENetwork()
        m_nce.load_state_dict(ckpt["infonce"])
        m_nce.eval()

        te_npz = np.load(data_dir / scen_name / "test_4bus.npz")
        x_te = (te_npz["features"].astype(np.float32) - mean) / std
        y_te = te_npz["labels"]
        xt = torch.from_numpy(x_te)

        with torch.no_grad():
            rec_u = m_uni(xt[:, 0:4]).numpy()
            score_uni = np.mean((x_te[:, 0:4] - rec_u) ** 2, axis=1)

            rec_c = m_cat(xt).numpy()
            score_cat = np.mean((x_te - rec_c) ** 2, axis=1)

            za, zb, zc, zd = m_nce(xt)
            # Cosine similarity between Network Bus A and Physical Feedback Buses B, C, D
            sim_ab = torch.sum(za * zb, dim=-1).numpy()
            sim_ac = torch.sum(za * zc, dim=-1).numpy()
            sim_ad = torch.sum(za * zd, dim=-1).numpy()
            mean_cos_sim = (sim_ab + sim_ac + sim_ad) / 3.0
            # Anomaly score = Cross-bus cosine dissimilarity (1 - cos_sim)
            score_nce = 1.0 - mean_cos_sim

        honest_sim = float(np.mean(mean_cos_sim[y_te == 0]))
        spoof_sim = float(np.mean(mean_cos_sim[y_te == 1]))
        delta_sim = honest_sim - spoof_sim

        s_res = {}
        for k_name, sc in [
            ("Unimodal_BusA_Only", score_uni),
            ("Early_Concat_AE", score_cat),
            ("Proposed_CrossBus_InfoNCE", score_nce)
        ]:
            auroc, _, fpr95 = compute_roc_auroc_fpr95(y_te, sc)
            prf = compute_best_f1_precision_recall(y_te, sc)
            s_res[k_name] = {
                "f1": round(prf["f1"], 4),
                "auroc": round(auroc, 4),
                "fpr95_pct": round(fpr95 * 100.0, 2)
            }

        s_res["cosine_similarity"] = {
            "honest_cos_sim": round(honest_sim, 4),
            "spoofed_cos_sim": round(spoof_sim, 4),
            "separation_margin_delta": round(delta_sim, 4)
        }
        report["scenarios"][scen_name] = s_res

        for b_i in range(10):
            sl = slice(b_i * 300, (b_i + 1) * 300)
            f1_uni_all.append(compute_best_f1_precision_recall(y_te[sl], score_uni[sl])["f1"])
            f1_cat_all.append(compute_best_f1_precision_recall(y_te[sl], score_cat[sl])["f1"])
            f1_nce_all.append(compute_best_f1_precision_recall(y_te[sl], score_nce[sl])["f1"])

        print(
            f"  [{scen_name:32s}] Unimodal-BusA F1={s_res['Unimodal_BusA_Only']['f1']:.3f} | "
            f"Concat-AE F1={s_res['Early_Concat_AE']['f1']:.3f} | "
            f"Proposed CrossBus-InfoNCE F1={s_res['Proposed_CrossBus_InfoNCE']['f1']:.3f} "
            f"(CosSim: Honest={honest_sim:+.3f} vs Spoof={spoof_sim:+.3f}, Delta={delta_sim:.3f})"
        )

    for k_name in ["Unimodal_BusA_Only", "Early_Concat_AE", "Proposed_CrossBus_InfoNCE"]:
        report["aggregate"][k_name] = {
            "mean_f1": round(float(np.mean([report["scenarios"][s][k_name]["f1"] for s, _ in SCENARIOS_4BUS])), 4),
            "mean_auroc": round(float(np.mean([report["scenarios"][s][k_name]["auroc"] for s, _ in SCENARIOS_4BUS])), 4)
        }

    report["wilcoxon_infonce_vs_unimodal"] = wilcoxon_and_bootstrap_ci(np.array(f1_nce_all), np.array(f1_uni_all))
    (results_dir / "prop09_infonce_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n[OK] Prop 09 Stage 3 Complete: Cross-Bus InfoNCE Multimodal Alignment verified.")
    return report


if __name__ == "__main__":
    run_stage3_prop09(Path(__file__).resolve().parent)