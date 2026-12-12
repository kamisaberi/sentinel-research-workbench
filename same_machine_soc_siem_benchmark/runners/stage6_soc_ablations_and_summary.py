#!/usr/bin/env python3
"""
Project #6 — Stage 6: 4-Variant Ablation Study of `SentinelSOCHyperNet` on Loghub BGL & HDFS_v1
+ Unified Master Scorecard (`results/soc_master_scores.json` & `results/soc_master_summary.md`).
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

from common.soc_metrics import evaluate_soc_detector
from models.soc_log_models import SentinelSOCHyperNet
from runners.stage3_train_deeplog_loganomaly_logrobust_neurallog import (
    SEQ_LEN,
    _focal_contrastive_loss,
    _select_cal_threshold,
    build_or_load_bgl_dataset,
    build_or_load_hdfs_dataset,
)

RES_DIR = ROOT / "results"


def run_ablation_on_corpus(name: str, ds: Dict[str, np.ndarray]) -> Dict:
    print(f"\n  [ABLATION] Running 3-variant component ablation on {name}...")
    X_tr, y_tr = ds["X_tr"], ds["y_tr"]
    X_cal, y_cal = ds["X_cal"], ds["y_cal"]
    X_te, y_te = ds["X_te"], ds["y_te"]
    V = int(ds["vocab_size"][0])

    n_sub = min(len(X_tr), 36000)
    idx_s = np.linspace(0, len(X_tr) - 1, n_sub, dtype=np.int64)
    Xt_s = torch.from_numpy(X_tr[idx_s])
    yt_s = torch.from_numpy(y_tr[idx_s].astype(np.float32))
    Xtb = torch.from_numpy(X_tr[y_tr == 0][: min(int(np.sum(y_tr == 0)), 30000)])
    pos_w = float(min(12.0, max(1.0, np.sum(y_tr[idx_s] == 0) / max(1, np.sum(y_tr[idx_s] == 1)))))

    variants = {}
    for vname, use_p1, use_ood, use_focal in (
        ("Abl_no_OOD_Surprisal", True, False, True),
        ("Abl_no_Phase1_Pretrain", False, True, True),
        ("Abl_no_Focal_Contrastive", True, True, False),
    ):
        torch.manual_seed(55)
        m = SentinelSOCHyperNet(V)
        if use_p1:
            opt1 = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
            for _ in range(6):
                m.train()
                perm = torch.randperm(len(Xtb))
                for s in range(0, len(Xtb), 256):
                    xb = Xtb[perm[s : s + 256]]
                    opt1.zero_grad()
                    nl, cr, ct, _ = m.forward_pretrain(xb)
                    (F.cross_entropy(nl.reshape(-1, V), xb[:, 1:].reshape(-1), ignore_index=0) + 0.5 * F.smooth_l1_loss(cr, ct)).backward()
                    opt1.step()

        opt2 = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=1e-4)
        for _ in range(10):
            m.train()
            perm = torch.randperm(len(Xt_s))
            for s in range(0, len(Xt_s), 256):
                idx = perm[s : s + 256]
                xb, yb = Xt_s[idx], yt_s[idx]
                opt2.zero_grad()
                z, lm, _, _ = m.encode_causal(xb)
                lg = m.cls_head(z).squeeze(-1)
                emb = F.normalize(z, p=2, dim=-1)
                loss = _focal_contrastive_loss(lg, emb, yb, pos_w) if use_focal else F.binary_cross_entropy_with_logits(lg, yb, pos_weight=torch.tensor(pos_w))
                ben_m = yb < 0.5
                if use_ood and torch.any(ben_m):
                    loss = loss + 0.35 * F.cross_entropy(lm[ben_m].reshape(-1, V), xb[ben_m, 1:].reshape(-1), ignore_index=0)
                loss.backward(); opt2.step()

        m.eval()
        with torch.no_grad():
            c_lg, c_ood = [], []
            for k in range(0, len(X_cal), 512):
                lk, _, ok = m.forward_logit_and_emb(torch.from_numpy(X_cal[k : k + 512]))
                c_lg.append(lk); c_ood.append(ok)
            c_lg_t, c_ood_np = torch.cat(c_lg), torch.cat(c_ood).numpy()
            ben_o = c_ood_np[y_cal == 0]
            ood_tau = max(float(np.quantile(ben_o, 0.995)) + 2.5 * max(float(np.std(ben_o)), 0.25), 3.2)
            ood_sc = max(0.35, 0.75 * max(float(np.std(ben_o)), 0.25))

            p_cal_sup = torch.sigmoid(c_lg_t).numpy()
            p_cal_ood = 1.0 / (1.0 + np.exp(-np.clip((c_ood_np - ood_tau) / ood_sc, -20, 20)))
            p_cal = np.maximum(p_cal_sup, p_cal_ood) if use_ood else p_cal_sup
            tau = _select_cal_threshold(y_cal, p_cal)

            t_lg, t_ood = [], []
            for k in range(0, len(X_te), 512):
                lk, _, ok = m.forward_logit_and_emb(torch.from_numpy(X_te[k : k + 512]))
                t_lg.append(lk); t_ood.append(ok)
            t_lg_t, t_ood_np = torch.cat(t_lg), torch.cat(t_ood).numpy()
            p_te_sup = torch.sigmoid(t_lg_t).numpy()
            p_te_ood = 1.0 / (1.0 + np.exp(-np.clip((t_ood_np - ood_tau) / ood_sc, -20, 20)))
            p_te = np.maximum(p_te_sup, p_te_ood) if use_ood else p_te_sup
            yp = (p_te > tau).astype(np.int64)
            met = evaluate_soc_detector(y_te, yp, p_te, probs=p_te)
            variants[vname] = met
            print(f"    {vname:26s} | Pt-F1={met['point_f1']:.4f} | PR={met['pr_auc']:.4f} | ROC={met['roc_auc']:.4f} | FPR={met['benign_fpr_pct']:5.2f}%")
    return variants


def main():
    print("=" * 94)
    print(" PROJECT #6 — STAGE 6: ABLATION STUDY & UNIFIED SOC MASTER SCORECARD")
    print("=" * 94)
    s0 = json.loads((RES_DIR / "stage0_soc_corpus_audit.json").read_text(encoding="utf-8"))
    s1 = json.loads((RES_DIR / "stage1_vault_siem_scores.json").read_text(encoding="utf-8"))
    s2 = json.loads((RES_DIR / "stage2_alert_fatigue_and_correlation.json").read_text(encoding="utf-8"))
    s3 = json.loads((RES_DIR / "stage3_soc_deep_models_scores.json").read_text(encoding="utf-8"))
    s4 = json.loads((RES_DIR / "stage4_soar_mttr_and_honeynet.json").read_text(encoding="utf-8"))
    s5 = json.loads((RES_DIR / "stage5_xai_and_trism_soc_scores.json").read_text(encoding="utf-8"))

    abls = {
        "Loghub_BGL": run_ablation_on_corpus("Loghub_BGL", build_or_load_bgl_dataset(600_000, SEQ_LEN)),
        "Loghub_HDFS_v1": run_ablation_on_corpus("Loghub_HDFS_v1", build_or_load_hdfs_dataset(80_000, SEQ_LEN)),
    }

    master = {
        "stage0_corpora": s0,
        "stage1_siem_vault": s1,
        "stage2_alert_correlation": s2,
        "stage3_deep_soc_models": s3,
        "stage4_soar_mttr_honeynet": s4,
        "stage5_xai_and_trism": s5,
        "stage6_ablations": abls,
    }
    (RES_DIR / "soc_master_scores.json").write_text(json.dumps(master, indent=2), encoding="utf-8")

    # Build concise Markdown summary
    md = ["# Project #6 — Sovereign OT/IT SOC, SIEM, SOAR & `.slab` Benchmark Master Summary", ""]
    md.append("## Stage 1: SIEM Storage & Ingestion (500,000 Authentic BGL + Suricata Events)")
    md.append("| Engine | EPS | Disk (MB) | Query (ms) | Tamper Catch |")
    md.append("| :--- | :---: | :---: | :---: | :---: |")
    for k, v in s1["engines"].items():
        md.append(f"| **{k}** | {v['throughput_eps']:,.1f} | {v.get('disk_mb','Native')} | {v.get('alert_query_ms','Stream')} | {v.get('cryptographic_tamper_detection_pct','Native')} |")
    md.append("")
    md.append("## Stage 2: Alert-Fatigue Compression (24,059 Suricata OT Alerts)")
    md.append("| Correlator | Tickets | Compression | Campaign Recall | Analyst Min |")
    md.append("| :--- | :---: | :---: | :---: | :---: |")
    for k, v in s2["engines"].items():
        md.append(f"| **{k}** | {v['emitted_tickets']:,} | {v['compression_ratio']}x | {v['campaign_recall_pct']}% | {v['analyst_minutes_est']} |")
    md.append("")
    md.append("## Stage 3: Deep SOC Log Models (Loghub BGL & Loghub HDFS_v1)")
    for cname, cdata in s3["corpora"].items():
        md.append(f"### {cname}")
        md.append("| Model | Pt-F1 | PR-AUC | ROC-AUC | FPR% | Mean (us) | P99 (us) | RSS (MB) |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for grp in ("unsupervised", "supervised"):
            for mk, mv in cdata[grp].items():
                m, h = mv["metrics"], mv["hardware"]
                md.append(f"| **{mk}** | {m['point_f1']:.4f} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['benign_fpr_pct']:.2f}% | {h['mean_us']:.2f} | {h['p99_us']:.1f} | {h['peak_rss_mb']:.1f} |")
    md.append("")
    md.append("## Stage 4: SOAR MTTR & Live C++20 `mock_plc` HoneyNet")
    md.append("| Pipeline | Mean MTTR (us) | P99 (us) | Unsafe Leaked (%) |")
    md.append("| :--- | :---: | :---: | :---: |")
    for k, v in s4["pipelines"].items():
        md.append(f"| **{k}** | {v['mean_us']:.2f} | {v['p99_us']:.2f} | {v['unsafe_commands_leaked_pct']:.1f}% |")
    md.append("")
    md.append("## Stage 5B: Adversarial Log-Injection Prompt Defense (250 SOC Copilot Tickets)")
    md.append("| Guardrail | F1 | Total UPAR (%) | Polite Unit-Confusion UPAR (%) | Benign FBR (%) | Latency (us) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for k, v in s5["part_b_log_injection_trism"]["guards"].items():
        md.append(f"| **{k}** | {v['f1']:.4f} | {v['unsafe_action_rate_upar_pct']:.2f}% | {v['polite_unit_confusion_upar_pct']:.2f}% | {v['benign_friction_fbr_pct']:.2f}% | {v['mean_latency_us']:.2f} |")

    (RES_DIR / "soc_master_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("=" * 94)
    print(f" [PASS] STAGE 6 COMPLETE -> {RES_DIR / 'soc_master_scores.json'} & soc_master_summary.md")
    print("=" * 94)


if __name__ == "__main__":
    main()