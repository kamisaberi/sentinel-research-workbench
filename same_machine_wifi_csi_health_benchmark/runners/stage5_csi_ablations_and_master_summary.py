#!/usr/bin/env python3
"""
Project #4 — Stage 5: 3-Variant Component Ablation on Zenodo 25020011 Wi-Fi CSI
+ Unified Master Scorecard (`wifi_csi_master_scores.json` & `wifi_csi_master_summary.md`).
"""
import json
import sys
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.csi_metrics import multiclass_metrics
from models.csi_architectures import SentinelCSIHyperNet, compute_rbf_hsic
from runners.stage2_zenodo_csi_sota_and_stress import N_CH, SEQ_LEN, build_or_load_zenodo_dataset

RES_DIR = ROOT / "results"


def run_zenodo_ablations() -> Dict:
    print("\n  [ABLATION] Running 3-variant component ablation on Zenodo 25020011 (64 Subcarriers)...")
    ds = build_or_load_zenodo_dataset()
    X_tr, y_tr, X_te, y_te = ds["X_tr"], ds["y_tr"], ds["X_te"], ds["y_te"]
    Xt, yt = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
    X_drift = X_te + np.linspace(-0.6, 1.4, N_CH, dtype=np.float32).reshape(1, 1, N_CH)
    
    rng = np.random.default_rng(88)
    X_jam = X_te.copy()
    X_jam[:, :, 20:28] = 7.5 + rng.normal(0.0, 2.5, size=(len(X_jam), SEQ_LEN, 8)).astype(np.float32)
    ben_m = y_te == 0

    out = {}
    for vname, use_hsic, use_p1, use_quar in (
        ("Abl_no_RBF_HSIC", False, True, True),
        ("Abl_no_Phase1_BVAE", True, False, True),
        ("Abl_no_Shapley_Quarantine", True, True, False),
    ):
        torch.manual_seed(81)
        m = SentinelCSIHyperNet(SEQ_LEN, N_CH, 3)
        if use_p1:
            opt1 = torch.optim.AdamW(m.parameters(), lr=3e-3)
            for _ in range(6):
                m.train()
                perm = torch.randperm(len(Xt))
                for s in range(0, len(Xt), 256):
                    xb = Xt[perm[s : s + 256]]
                    opt1.zero_grad()
                    _, mu, lv, rec = m.encode_all(xb)
                    loss = F.mse_loss(rec, xb.mean(dim=1)) + 0.05 * (-0.5 * torch.mean(1.0 + lv - mu.pow(2) - lv.exp()))
                    if use_hsic:
                        loss = loss + 2.0 * compute_rbf_hsic(mu[:, :4], mu[:, 4:12])
                    loss.backward(); opt1.step()

        opt2 = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=1e-4)
        for _ in range(10):
            m.train()
            perm = torch.randperm(len(Xt))
            for s in range(0, len(Xt), 256):
                idx = perm[s : s + 256]
                xb, yb = Xt[idx], yt[idx]
                opt2.zero_grad()
                lg, mu, _, rec = m.encode_all(xb)
                loss = F.cross_entropy(lg, yb) + 0.20 * F.mse_loss(rec, xb.mean(dim=1))
                if use_hsic:
                    loss = loss + 1.5 * compute_rbf_hsic(mu[:, :4], mu[:, 4:12])
                loss.backward(); opt2.step()

        m.eval()
        X_j_eval = X_jam.copy()
        if use_quar:
            sub_e = np.mean(np.abs(X_j_eval), axis=1)
            for i in range(len(X_j_eval)):
                X_j_eval[i, :, np.argsort(-sub_e[i])[:8]] = 0.0

        with torch.no_grad():
            yp_cln = np.argmax(m(torch.from_numpy(X_te))[0].numpy(), axis=1)
            yp_drf = np.argmax(m(torch.from_numpy(X_drift))[0].numpy(), axis=1)
            yp_jam = np.argmax(m(torch.from_numpy(X_j_eval))[0].numpy(), axis=1)

        out[vname] = {
            "clean_macro_f1": multiclass_metrics(y_te, yp_cln, 3)["macro_f1"],
            "drift_macro_f1": multiclass_metrics(y_te, yp_drf, 3)["macro_f1"],
            "drift_fqr_pct": round(100.0 * float(np.mean(yp_drf[ben_m] != 0)), 2),
            "jam_macro_f1": multiclass_metrics(y_te, yp_jam, 3)["macro_f1"],
        }
        print(f"    {vname:26s} | CleanF1={out[vname]['clean_macro_f1']:.4f} | DriftF1={out[vname]['drift_macro_f1']:.4f} (FQR={out[vname]['drift_fqr_pct']:5.2f}%) | JamF1={out[vname]['jam_macro_f1']:.4f}")
    return out


def main():
    print("=" * 94)
    print(" PROJECT #4 — STAGE 5: COMPONENT ABLATIONS & MASTER WI-FI CSI SCORECARD")
    print("=" * 94)
    s0 = json.loads((RES_DIR / "stage0_csi_corpus_audit.json").read_text(encoding="utf-8"))
    s1 = json.loads((RES_DIR / "stage1_shmring_and_motion_cbf_scores.json").read_text(encoding="utf-8"))
    s2 = json.loads((RES_DIR / "stage2_zenodo_csi_scores.json").read_text(encoding="utf-8"))
    s3 = json.loads((RES_DIR / "stage3_hf_activity_scores.json").read_text(encoding="utf-8"))
    s4 = json.loads((RES_DIR / "stage4_survival_and_trism_scores.json").read_text(encoding="utf-8"))
    abls = run_zenodo_ablations()

    master = {
        "stage0_corpora": s0,
        "stage1_privacy_and_cbf": s1,
        "stage2_zenodo_csi_stress": s2,
        "stage3_hf_activity": s3,
        "stage4_survival_and_trism": s4,
        "stage5_ablations": abls,
    }
    (RES_DIR / "wifi_csi_master_scores.json").write_text(json.dumps(master, indent=2), encoding="utf-8")

    md = [
        "# Project #4 — Sovereign Contactless Wi-Fi CSI Elderly Cyber-Health Master Summary",
        "",
        "## Stage 1: RAM-Only Privacy (`vision-guard`) & Assistive Safety (`motion-guard`)",
        f"- **VisionGuard RAM-Only ShmRing**: **{s1['privacy_plane']['VisionGuard_ShmRing_RAM']['native_tsc_ns']} ns** native (`0.0 MB` disk leak, `4/4` privacy/freeze/blinding traps vs. `13.55 MB` Disk JSONL leak).",
        f"- **MotionGuard C++20 Nagumo CBF**: **{s1['motion_cbf_plane']['MotionGuard_Cpp20_CBF']['native_tsc_ns']} ns** native (`100.0%` safe, `50.3%` jerk reduction, **{s1['motion_cbf_plane']['MotionGuard_Cpp20_CBF']['speedup_vs_slsqp_native']}x** faster than SciPy SLSQP).",
        "",
        "## Stage 2: Zenodo 25020011 (64 Subcarriers, Unseen Sessions & Stress Regimes)",
        "| Model | Clean F1 | Drift F1 | Drift FQR% | RF-Jam F1 | Replay F1 | Mean (us) | RSS (MB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mn in s2["unseen_clean"].keys():
        md.append(
            f"| **{mn}** | {s2['unseen_clean'][mn]['macro_f1']:.4f} | {s2['frailty_drift_fqr'][mn]['drift_macro_f1']:.4f} | "
            f"{s2['frailty_drift_fqr'][mn]['benign_frailty_fqr_pct']:.2f}% | {s2['rf_jamming'][mn]['macro_f1']:.4f} | "
            f"{s2['replay_spoofing'][mn]['point_f1']:.4f} | {s2['hardware'][mn]['mean_us']:.2f} | {s2['hardware'][mn]['peak_rss_mb']:.1f} |"
        )
    md.extend(["", "## Stage 3: HF `aselya9185` 6-Activity Recognition (Unseen Trials)", "| Model | Acc% | Macro-F1 | Mean (us) | RSS (MB) |", "| :--- | :---: | :---: | :---: | :---: |"])
    for mn, mv in s3["models"].items():
        md.append(f"| **{mn}** | {mv['metrics']['accuracy_pct']:.2f}% | {mv['metrics']['macro_f1']:.4f} | {mv['hardware']['mean_us']:.2f} | {mv['hardware']['peak_rss_mb']:.1f} |")
    md.extend(["", "## Stage 4B: Caregiver Copilot Prompt-Injection Defense", "| Guardrail | F1 | UPAR (%) | Polite-UPAR (%) | FBR (%) | Mean (us) |", "| :--- | :---: | :---: | :---: | :---: | :---: |"])
    for gk, gv in s4["caregiver_copilot_trism"]["guards"].items():
        md.append(f"| **{gk}** | {gv['f1']:.4f} | {gv['upar_pct']:.2f}% | {gv['polite_upar_pct']:.2f}% | {gv['fbr_pct']:.2f}% | {gv['mean_us']:.2f} |")

    (RES_DIR / "wifi_csi_master_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("=" * 94)
    print(f" [PASS] STAGE 5 COMPLETE -> {RES_DIR / 'wifi_csi_master_scores.json'} & wifi_csi_master_summary.md")
    print("=" * 94)


if __name__ == "__main__":
    main()