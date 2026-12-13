#!/usr/bin/env python3
"""
Project #3 — Stage 6: 3-Variant Component Ablation (Efficiency-Axiom Layer, Antithetic Sampling,
and Nagumo CBF Safe-Box Projection) + Unified Master Scorecard (`xai_master_scores.json` & `.md`).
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

from common.xai_metrics import deletion_insertion_aucs, shapley_fidelity_and_axioms
from models.xai_architectures import SentinelCFCBFNet, SentinelXAIShapleyNet
from runners.stage1_train_frozen_targets_and_shapley_onnx import _sample_shapley_masks
from runners.stage3_benchmark_track_x1_attributions import _compute_ref_shapley

CACHE_DIR = ROOT / "data" / "xai_cache"
RES_DIR = ROOT / "results"
CKPT_DIR = RES_DIR / "checkpoints"


def run_xai_ablations(name: str, npz_name: str) -> Dict:
    print(f"\n  [ABLATION] Running 3-variant component ablation on {name}...")
    d = np.load(CACHE_DIR / npz_name)
    X_tr, y_tr, X_te, y_te = d["X_tr"], d["y_tr"], d["X_te"], d["y_te"]
    d_in = X_tr.shape[1]
    target = torch.load(CKPT_DIR / f"{name}_frozen_target.pt", map_location="cpu", weights_only=False).eval()
    x0 = np.load(CKPT_DIR / f"{name}_baseline_x0.npy").astype(np.float32)
    x0_t = torch.from_numpy(x0).reshape(1, 1, d_in)

    with torch.no_grad():
        te_p = target(torch.from_numpy(X_te)).numpy()
        f0 = float(target(torch.from_numpy(x0.reshape(1, -1))).item())
    atk_idx = np.where(y_te == 1)[0]
    sel = atk_idx[np.argsort(-te_p[atk_idx])[:40]] if len(atk_idx) >= 40 else np.argsort(-te_p)[:40]
    X_ev, fx_ev = X_te[sel].astype(np.float32), te_p[sel]
    phi_ref = _compute_ref_shapley(target, X_ev, x0, n_pairs=192)

    def _score_np(z):
        with torch.no_grad():
            return target(torch.from_numpy(z.astype(np.float32))).numpy()

    X_pool = torch.from_numpy(X_tr[: min(len(X_tr), 4000)])
    out = {}

    for vname, use_eff, use_anti in (
        ("Abl_no_Efficiency_Proj", False, True),
        ("Abl_no_Antithetic_Masks", True, False),
    ):
        torch.manual_seed(91)
        m = SentinelXAIShapleyNet(target, torch.from_numpy(x0), use_efficiency_proj=use_eff)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-3, weight_decay=1e-4)
        for _ in range(12):
            m.train()
            perm = torch.randperm(len(X_pool))
            for s in range(0, len(X_pool), 128):
                xb = X_pool[perm[s : s + 128]]
                B = xb.size(0)
                if use_anti:
                    masks = _sample_shapley_masks(B, d_in, n_pairs=4)
                else:
                    masks = (torch.rand(B, 8, d_in) > 0.5).float()
                xm = masks * xb.unsqueeze(1) + (1.0 - masks) * x0_t
                with torch.no_grad():
                    fm = m.target(xm.reshape(-1, d_in)).reshape(B, 8)
                opt.zero_grad()
                phi = m(xb)
                pred_d = torch.bmm(masks, phi.unsqueeze(-1)).squeeze(-1)
                F.mse_loss(pred_d, fm - m.f_x0.squeeze()).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            phi_ev = m(torch.from_numpy(X_ev)).numpy()
        di = deletion_insertion_aucs(_score_np, X_ev, phi_ev, x0, n_steps=10)
        di.pop("_per_sample_margin", None)
        fid = shapley_fidelity_and_axioms(phi_ev, phi_ref, fx_ev, f0, top_k=5)
        out[vname] = {**di, **fid}
        print(f"    {vname:25s} | Marg={di['faithfulness_margin']:.4f} | EffErr={fid['efficiency_axiom_err']:.2e} | Cos={fid['cosine_vs_ref_shap']:.4f}")

    # Ablation 3: Counterfactual without Nagumo CBF Safe-Box Projection
    X_ben_tr = X_tr[y_tr == 0]
    lo_s = np.percentile(X_ben_tr, 1.0, axis=0).astype(np.float32)
    hi_s = np.percentile(X_ben_tr, 99.0, axis=0).astype(np.float32)
    torch.manual_seed(92)
    # Huge unconstrained box simulates removing CBF safe-box projection
    cf_uncon = SentinelCFCBFNet(d_in, torch.full((d_in,), -100.0), torch.full((d_in,), 100.0))
    opt_c = torch.optim.AdamW(cf_uncon.parameters(), lr=3e-3)
    Xt_c = torch.from_numpy(X_tr[y_tr == 1][:2000])
    for _ in range(18):
        cf_uncon.train()
        opt_c.zero_grad()
        xcf = cf_uncon(Xt_c)
        p = target(xcf)
        (F.binary_cross_entropy(torch.clamp(p, 1e-5, 1.0 - 1e-5), torch.zeros_like(p)) + 0.15 * torch.abs(xcf - Xt_c).mean()).backward()
        opt_c.step()
    cf_uncon.eval()
    with torch.no_grad():
        xcf_ev = cf_uncon(torch.from_numpy(X_ev)).numpy()
        p_ev = target(torch.from_numpy(xcf_ev)).numpy()
    feas = float(np.mean(np.all((xcf_ev >= lo_s - 1e-3) & (xcf_ev <= hi_s + 1e-3), axis=1)) * 100.0)
    out["Abl_no_CBF_SafeBox"] = {
        "validity_pct": round(float(np.mean(p_ev < 0.5) * 100.0), 1),
        "cbf_feasibility_pct": round(feas, 1),
    }
    print(f"    {'Abl_no_CBF_SafeBox':25s} | Valid={out['Abl_no_CBF_SafeBox']['validity_pct']:5.1f}% | CBF-Feas={feas:5.1f}% (vs 100.0% Full)")
    return out


def main():
    print("=" * 94)
    print(" PROJECT #3 — STAGE 6: COMPONENT ABLATIONS & UNIFIED XAI MASTER SCORECARD")
    print("=" * 94)
    s0 = json.loads((RES_DIR / "stage0_xai_corpus_audit.json").read_text(encoding="utf-8"))
    s12 = json.loads((RES_DIR / "stage1_stage2_training_summary.json").read_text(encoding="utf-8"))
    s3 = json.loads((RES_DIR / "stage3_track_x1_attribution_scores.json").read_text(encoding="utf-8"))
    s4 = json.loads((RES_DIR / "stage4_surgical_quarantine_scores.json").read_text(encoding="utf-8"))
    s5 = json.loads((RES_DIR / "stage5_track_x2_counterfactual_scores.json").read_text(encoding="utf-8"))

    abls = {
        "HAI_23.05_86ch": run_xai_ablations("HAI_23.05_86ch", "hai_86ch_xai.npz"),
        "ELECTRON_ASDU_111ch": run_xai_ablations("ELECTRON_ASDU_111ch", "electron_111ch_xai.npz"),
    }

    master = {
        "stage0_corpora": s0,
        "stage1_stage2_training": s12,
        "stage3_track_x1_attributions": s3,
        "stage4_surgical_quarantine": s4,
        "stage5_track_x2_counterfactuals": s5,
        "stage6_ablations": abls,
    }
    (RES_DIR / "xai_master_scores.json").write_text(json.dumps(master, indent=2), encoding="utf-8")

    md = ["# Project #3 — Real-Time Edge XAI, Surgical Quarantine & Counterfactual CBF Master Summary", ""]
    md.append("## Track X1: Real-Time Feature Attribution vs. Official Captum 0.9.0 & LIME 0.2.0.1")
    for cname, cdata in s3["corpora"].items():
        md.append(f"### {cname} (`D={cdata['d_in']}`)")
        md.append("| Explainer | Del AUC↓ | Ins AUC↑ | Margin↑ | Eff-Axiom Err | Cosine | Mean (us) | P99 (us) | Speedup | RSS (MB) |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for mn, mv in cdata["methods"].items():
            md.append(f"| **{mn}** | {mv['deletion_auc']:.4f} | {mv['insertion_auc']:.4f} | {mv['faithfulness_margin']:.4f} | {mv['efficiency_axiom_err']:.2e} | {mv['cosine_vs_ref_shap']:.4f} | {mv['mean_us']:.1f} | {mv['p99_us']:.1f} | {mv['speedup_sentinel_over_this']:.1f}x | {mv['peak_rss_mb']:.1f} |")
    md.append("")
    md.append("## Stage 4: Closed-Loop Surgical Sensor Quarantine (10 ms PLC Scan Budget)")
    for cname, cdata in s4.items():
        md.append(f"### {cname}")
        md.append("| Method | Mean (us) | 10 ms Miss (%) | Plant Uptime (%) | Risk Drop (%) |")
        md.append("| :--- | :---: | :---: | :---: | :---: |")
        for mn, mv in cdata.items():
            if isinstance(mv, dict):
                md.append(f"| **{mn}** | {mv['mean_us']:.1f} | {mv['deadline_miss_pct']:.1f}% | {mv['plant_uptime_pct']:.2f}% | {mv['risk_drop_pct']:.1f}% |")
    md.append("")
    md.append("## Track X2: Safe Counterfactual Recourse vs. Wachter, DiCE & CEM")
    for cname, cdata in s5.items():
        md.append(f"### {cname}")
        md.append("| Method | Valid (%) | CBF Feasible (%) | L1 Cost | Mean (us) | Speedup | RSS (MB) |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for mn, mv in cdata["methods"].items():
            md.append(f"| **{mn}** | {mv['validity_pct']:.1f}% | {mv['cbf_feasibility_pct']:.1f}% | {mv['mean_l1_cost']:.4f} | {mv['mean_us']:.1f} | {mv['speedup_sentinel_over_this']:.1f}x | {mv['peak_rss_mb']:.1f} |")

    (RES_DIR / "xai_master_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("=" * 94)
    print(f" [PASS] STAGE 6 COMPLETE -> {RES_DIR / 'xai_master_scores.json'} & xai_master_summary.md")
    print("=" * 94)


if __name__ == "__main__":
    main()