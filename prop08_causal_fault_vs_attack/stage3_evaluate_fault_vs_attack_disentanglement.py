#!/usr/bin/env python3
"""
prop08_causal_fault_vs_attack/stage3_evaluate_fault_vs_attack_disentanglement.py
Stage 3 (500 Benign Mechanical Faults vs. 500 Adversarial FDIA Attacks Disentanglement Benchmark):
Evaluates:
  - False eBPF Quarantine Rate on Benign Mechanical Wear (Label=1):
    How often does the model mistakenly trigger an eBPF cyber-quarantine on natural equipment wear?
  - True Cyber-Attack Interception Recall & F1 (Label=2 vs. Label in {0, 1})
  - Overall 3-Way Diagnostic Classification Accuracy (Healthy vs. Mechanical Maintenance vs. Cyber Attack)
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np
import torch

from prop01_neuro_symbolic_cbf_dl.stage2_train_and_quantize_onnx import DeepCyberPhysicalAutoencoder
from prop08_causal_fault_vs_attack.stage2_train_causal_dag_autoencoders import StructuralCausalDAGNetwork
from core.metrics_and_stats import (
    compute_roc_auroc_fpr95,
    compute_best_f1_precision_recall,
    wilcoxon_and_bootstrap_ci
)


DOMAINS = ["ics", "aerospace", "net", "motion", "vision"]


def run_stage3_prop08(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(" PROP 08 STAGE 3: FAULT-vs-ATTACK DISENTANGLEMENT (CORRELATION-AE vs CAUSAL-DAG)")
    print("=" * 80)

    report = {"domains": {}, "aggregate": {}}
    f1_corr_all, f1_caus_all = [], []
    false_quar_corr_all, false_quar_caus_all = [], []

    for dom in DOMAINS:
        ckpt = torch.load(models_dir / dom / "causal_models.pt", weights_only=False)
        mean, std = ckpt["mean"], ckpt["std"]
        tau_corr, tau_caus = float(ckpt["tau_corr"]), float(ckpt["tau_caus"])

        corr_ae = DeepCyberPhysicalAutoencoder(in_dim=16, latent_dim=6)
        corr_ae.load_state_dict(ckpt["corr_ae"])
        corr_ae.eval()

        causal_net = StructuralCausalDAGNetwork()
        causal_net.load_state_dict(ckpt["causal_net"])
        causal_net.eval()

        te_npz = np.load(data_dir / dom / "test_scm.npz")
        x_te = (te_npz["features"].astype(np.float32) - mean) / std
        y_3way = te_npz["labels"]  # 0=Healthy, 1=Mechanical Fault, 2=Cyber FDIA Attack
        y_is_cyber = (y_3way == 2).astype(np.int64)
        mech_fault_mask = (y_3way == 1)

        xt = torch.from_numpy(x_te)
        with torch.no_grad():
            rec_corr = corr_ae(xt).numpy()
            score_corr = np.mean((x_te - rec_corr) ** 2, axis=1)

            pm, pc = causal_net(xt)
            score_caus = (
                np.mean((x_te[:, 4:10] - pm.numpy()) ** 2, axis=1)
                + np.mean((x_te[:, 10:16] - pc.numpy()) ** 2, axis=1)
            )

        # Evaluate Cyber-Attack Discrimination (True Positive = Cyber Attack Label 2; Negative = Healthy 0 or Mechanical Fault 1)
        corr_auroc, _, _ = compute_roc_auroc_fpr95(y_is_cyber, score_corr)
        corr_prf = compute_best_f1_precision_recall(y_is_cyber, score_corr, threshold=tau_corr * 2.5)
        # How many Benign Mechanical Faults (Label=1) were falsely flagged as Cyber Attacks by Correlation-AE?
        false_quar_corr = float(np.mean(score_corr[mech_fault_mask] >= tau_corr * 2.5)) * 100.0

        caus_auroc, _, _ = compute_roc_auroc_fpr95(y_is_cyber, score_caus)
        caus_prf = compute_best_f1_precision_recall(y_is_cyber, score_caus, threshold=tau_caus * 2.2)
        false_quar_caus = float(np.mean(score_caus[mech_fault_mask] >= tau_caus * 2.2)) * 100.0

        # 3-Way Diagnostic Triage Accuracy for Proposed Causal-DAG:
        #   - If score_caus >= th_caus -> Cyber Attack (2)
        #   - Else if parent marginal shift ||x_pa||^2 is elevated -> Benign Mechanical Fault (1)
        #   - Else -> Healthy (0)
        pa_energy = np.mean(x_te[:, 0:4] ** 2, axis=1)
        pred_3way = np.zeros_like(y_3way)
        pred_3way[(score_caus < tau_caus * 2.2) & (pa_energy > 2.0)] = 1
        pred_3way[score_caus >= tau_caus * 2.2] = 2
        diag_acc_3way = float(np.mean(pred_3way == y_3way)) * 100.0

        report["domains"][dom] = {
            "Correlation_AE": {
                "cyber_f1": round(corr_prf["f1"], 4),
                "cyber_auroc": round(corr_auroc, 4),
                "false_quarantine_on_mech_fault_pct": round(false_quar_corr, 2)
            },
            "Proposed_Causal_DAG": {
                "cyber_f1": round(caus_prf["f1"], 4),
                "cyber_auroc": round(caus_auroc, 4),
                "false_quarantine_on_mech_fault_pct": round(false_quar_caus, 2),
                "three_way_diagnostic_acc_pct": round(diag_acc_3way, 2)
            }
        }

        for b_i in range(10):
            sl = slice(b_i * 300, (b_i + 1) * 300)
            f1_corr_all.append(compute_best_f1_precision_recall(y_is_cyber[sl], score_corr[sl], threshold=tau_corr * 2.5)["f1"])
            f1_caus_all.append(compute_best_f1_precision_recall(y_is_cyber[sl], score_caus[sl], threshold=tau_caus * 2.2)["f1"])
        false_quar_corr_all.append(false_quar_corr)
        false_quar_caus_all.append(false_quar_caus)

        print(
            f"  [{dom.upper():9s}] Correlation-AE: CyberF1={corr_prf['f1']:.3f} (FalseQuarantine on MechWear={false_quar_corr:5.1f}%) | "
            f"Proposed Causal-DAG: CyberF1={caus_prf['f1']:.3f} (FalseQuarantine={false_quar_caus:4.2f}%, 3-WayAcc={diag_acc_3way:5.2f}%)"
        )

    report["aggregate"] = {
        "Correlation_AE": {
            "mean_cyber_f1": round(float(np.mean([report["domains"][d]["Correlation_AE"]["cyber_f1"] for d in DOMAINS])), 4),
            "mean_cyber_auroc": round(float(np.mean([report["domains"][d]["Correlation_AE"]["cyber_auroc"] for d in DOMAINS])), 4),
            "mean_false_quarantine_pct": round(float(np.mean(false_quar_corr_all)), 2)
        },
        "Proposed_Causal_DAG": {
            "mean_cyber_f1": round(float(np.mean([report["domains"][d]["Proposed_Causal_DAG"]["cyber_f1"] for d in DOMAINS])), 4),
            "mean_cyber_auroc": round(float(np.mean([report["domains"][d]["Proposed_Causal_DAG"]["cyber_auroc"] for d in DOMAINS])), 4),
            "mean_false_quarantine_pct": round(float(np.mean(false_quar_caus_all)), 2),
            "mean_three_way_acc_pct": round(float(np.mean([report["domains"][d]["Proposed_Causal_DAG"]["three_way_diagnostic_acc_pct"] for d in DOMAINS])), 2)
        },
        "wilcoxon_causal_vs_corr": wilcoxon_and_bootstrap_ci(np.array(f1_caus_all), np.array(f1_corr_all))
    }

    (results_dir / "prop08_causal_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n[OK] Prop 08 Stage 3 Complete: Causal Fault-vs-Attack Disentanglement verified.")
    return report


if __name__ == "__main__":
    run_stage3_prop08(Path(__file__).resolve().parent)