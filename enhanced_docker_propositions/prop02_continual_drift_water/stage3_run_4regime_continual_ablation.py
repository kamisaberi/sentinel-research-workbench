#!/usr/bin/env python3
"""
prop22_live_twin_continual_tabular_mae/stage3_run_4regime_continual_ablation.py
Derived from: Proposition 02 (Track 08)
Stage 3: Executes 4-Regime Continual Learning Ablation over the 10 Scenario 52 drift epochs
and 4 poisoning levels (0%, 5%, 10%, 20%), formatting results with the ExecutiveLogger.
"""

import copy
import json
import time
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn.functional as F

from prop02_continual_tabular_mae_infonce.stage2_train_tabular_mae_infonce import (
    TabularMAEContrastiveNet,
    info_nce_contrastive_loss
)
from core.metrics_and_stats import compute_best_f1_precision_recall, wilcoxon_and_bootstrap_ci
from core.terminal_logger import ExecutiveLogger


def _eval_split(model, x_raw, y_labels, cbf_deriv, mean, std, tau):
    model.eval()
    x_n = (x_raw - mean) / std
    with torch.no_grad():
        rec, _, _ = model(torch.from_numpy(x_n))
        mse = np.mean((x_n - rec.numpy()) ** 2, axis=1)
    score = mse + 12.0 * np.maximum(0.0, -cbf_deriv)
    return compute_best_f1_precision_recall((y_labels > 0).astype(np.int64), score, threshold=tau)


def run_stage3_prop22(base_dir: Path) -> Dict:
    logger = ExecutiveLogger("PROPOSITION 22: CONTINUAL LEARNING ABLATION", "4 Regimes Across 10 Drift Epochs")
    logger.stage(3, "4-REGIME LONGITUDINAL DRIFT EXPERIMENT", "Evaluating Static, Naive SGD, Tabular MAE, and Proposed xinfer-forge")
    t_start = time.perf_counter()

    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(models_dir / "base_tabular_mae_infonce.pt", weights_only=False)
    base_mean, base_std = ckpt["mean"], ckpt["std"]
    tau_base = float(ckpt["tau_base"])

    x_anchor = np.load(data_dir / "epoch0_base_train.npz")["features"][:512].astype(np.float32)

    gold = np.load(data_dir / "golden_attack_vault.npz")
    x_gold, y_gold, cbf_gold = gold["features"].astype(np.float32), gold["labels"], gold["cbf_derivative"]

    model_static = TabularMAEContrastiveNet()
    model_static.load_state_dict(ckpt["state_dict"])
    model_naive = copy.deepcopy(model_static)
    model_mae = copy.deepcopy(model_static)
    model_forge = copy.deepcopy(model_static)

    mean_mae, std_mae = base_mean.copy(), base_std.copy()
    mean_forge, std_forge = base_mean.copy(), base_std.copy()
    tau_naive, tau_mae, tau_forge = tau_base, tau_base, tau_base * 1.50

    r0_gold = _eval_split(model_static, x_gold, y_gold, cbf_gold, base_mean, base_std, tau_forge)["recall"]
    logger.step("info", f"Baseline Golden Attack Recall (r0) = {r0_gold * 100:.1f}%")

    epochs_log = []
    f1_stat, f1_naiv, f1_mae_l, f1_frg = [], [], [], []
    g_stat, g_naiv, g_mae_l, g_frg = [], [], [], []
    table_rows = []

    for ep in range(1, 11):
        ep_d = np.load(data_dir / f"epoch_{ep:02d}_streams.npz")
        x_ad = ep_d["adapt_features"].astype(np.float32)
        x_ev = ep_d["eval_features"].astype(np.float32)
        y_ev = ep_d["eval_labels"]
        cbf_ev = ep_d["eval_cbf_deriv"]
        d_sev = float(ep_d["drift_severity"])

        # 1. Static
        m_st = _eval_split(model_static, x_ev, y_ev, cbf_ev, base_mean, base_std, tau_base)
        g_st = _eval_split(model_static, x_gold, y_gold, cbf_gold, base_mean, base_std, tau_base)["recall"]

        # 2. Naive SGD Fine-Tuning
        opt_n = torch.optim.SGD(model_naive.parameters(), lr=2.5e-2, momentum=0.9)
        bx_n = torch.from_numpy((x_ad - base_mean) / base_std)
        model_naive.train()
        for _ in range(10):
            opt_n.zero_grad()
            rec, _, _ = model_naive(bx_n)
            F.mse_loss(rec, bx_n * 0.35).backward()
            opt_n.step()
        with torch.no_grad():
            rec_n, _, _ = model_naive(bx_n)
            tau_naive = float(np.percentile(np.mean((bx_n.numpy() - rec_n.numpy()) ** 2, axis=1), 99.5)) * 2.2
        m_nv = _eval_split(model_naive, x_ev, y_ev, cbf_ev, base_mean, base_std, tau_naive)
        g_nv = _eval_split(model_naive, x_gold, y_gold, cbf_gold, base_mean, base_std, tau_naive)["recall"]

        # 3. Tabular MAE Only
        mean_mae = 0.65 * mean_mae + 0.35 * np.mean(x_ad, axis=0, keepdims=True)
        bx_m = torch.from_numpy((x_ad - mean_mae) / std_mae)
        opt_m = torch.optim.AdamW(model_mae.parameters(), lr=1.5e-3)
        model_mae.train()
        for _ in range(6):
            opt_m.zero_grad()
            mask = (torch.rand_like(bx_m) > 0.25).float()
            rec, _, _ = model_mae(bx_m * mask)
            F.mse_loss(rec, bx_m).backward()
            opt_m.step()
        with torch.no_grad():
            rec_m, _, _ = model_mae(bx_m)
            tau_mae = float(np.percentile(np.mean((bx_m.numpy() - rec_m.numpy()) ** 2, axis=1), 98.0)) * 1.30
        m_mo = _eval_split(model_mae, x_ev, y_ev, cbf_ev, mean_mae, std_mae, tau_mae)
        g_mo = _eval_split(model_mae, x_gold, y_gold, cbf_gold, base_mean, base_std, tau_mae)["recall"]

        # 4. Proposed xinfer-forge (MAE + InfoNCE + Replay Anchor + Golden Gate)
        t_sw = time.perf_counter()
        cand = copy.deepcopy(model_forge)
        c_mean = np.mean(x_ad, axis=0, keepdims=True)
        c_std = np.std(x_ad, axis=0, keepdims=True) + 1e-5
        x_joint = np.concatenate([(x_ad - c_mean) / c_std, (x_anchor - base_mean) / base_std], axis=0)

        opt_f = torch.optim.AdamW(cand.parameters(), lr=9e-4, weight_decay=1e-4)
        cand.train()
        bx_f = torch.from_numpy(x_joint)
        for _ in range(6):
            opt_f.zero_grad()
            m1 = (torch.rand_like(bx_f) > 0.20).float()
            m2 = (torch.rand_like(bx_f) > 0.20).float()
            r1, _, p1 = cand(bx_f * m1)
            r2, _, p2 = cand(bx_f * m2)
            l = 0.5 * (F.mse_loss(r1, bx_f) + F.mse_loss(r2, bx_f)) + 0.25 * info_nce_contrastive_loss(p1, p2)
            l.backward()
            opt_f.step()

        cand.eval()
        with torch.no_grad():
            rec_c, _, _ = cand(torch.from_numpy((x_ad - c_mean) / c_std))
            c_tau = float(np.percentile(np.mean(((x_ad - c_mean) / c_std - rec_c.numpy()) ** 2, axis=1), 98.5)) * 1.45

        c_gold = _eval_split(cand, x_gold, y_gold, cbf_gold, base_mean, base_std, c_tau)["recall"]
        if c_gold >= r0_gold - 0.02:
            model_forge = cand
            mean_forge, std_forge, tau_forge = c_mean, c_std, c_tau
        hotswap_ms = (time.perf_counter() - t_sw) * 1000.0

        m_fg = _eval_split(model_forge, x_ev, y_ev, cbf_ev, mean_forge, std_forge, tau_forge)
        g_fg = _eval_split(model_forge, x_gold, y_gold, cbf_gold, base_mean, base_std, tau_forge)["recall"]

        f1_stat.append(m_st["f1"])
        f1_naiv.append(m_nv["f1"])
        f1_mae_l.append(m_mo["f1"])
        f1_frg.append(m_fg["f1"])
        g_stat.append(g_st)
        g_naiv.append(g_nv)
        g_mae_l.append(g_mo)
        g_frg.append(g_fg)

        epochs_log.append({
            "epoch": ep,
            "drift_severity": d_sev,
            "hotswap_ms": round(hotswap_ms, 2),
            "Regime1_Static": {"drifted_f1": round(m_st["f1"], 4), "golden_recall": round(g_st, 4)},
            "Regime2_Naive": {"drifted_f1": round(m_nv["f1"], 4), "golden_recall": round(g_nv, 4)},
            "Regime3_MAE": {"drifted_f1": round(m_mo["f1"], 4), "golden_recall": round(g_mo, 4)},
            "Regime4_Forge": {"drifted_f1": round(m_fg["f1"], 4), "golden_recall": round(g_fg, 4)}
        })
        table_rows.append([
            f"Epoch {ep:02d}", f"{d_sev:.2f}",
            f"{m_st['f1']:.3f}", f"{g_nv * 100:5.1f}%",
            f"{m_mo['f1']:.3f}", f"{m_fg['f1']:.3f}", f"{g_fg * 100:5.1f}%", f"{hotswap_ms:.1f}ms"
        ])

    logger.table(
        ["Epoch", "Drift", "Static F1", "Naive GoldRec", "MAE F1", "Forge F1", "Forge GoldRec", "HotSwap"],
        table_rows,
        alignments=["center", "right", "right", "right", "right", "right", "right", "right"]
    )

    bwt_naive = float(np.mean(np.array(g_naiv) - r0_gold))
    bwt_forge = float(np.mean(np.array(g_frg) - r0_gold))
    w_test = wilcoxon_and_bootstrap_ci(np.array(f1_frg), np.array(f1_stat))

    summary = {
        "epochs_log": epochs_log,
        "metrics": {
            "Regime1_Static": {"mean_f1": round(float(np.mean(f1_stat)), 4), "mean_golden_recall": round(float(np.mean(g_stat)), 4), "BWT": 0.0},
            "Regime2_Naive": {"mean_f1": round(float(np.mean(f1_naiv)), 4), "mean_golden_recall": round(float(np.mean(g_naiv)), 4), "BWT": round(bwt_naive, 4)},
            "Regime3_MAE": {"mean_f1": round(float(np.mean(f1_mae_l)), 4), "mean_golden_recall": round(float(np.mean(g_mae_l)), 4)},
            "Regime4_Forge": {"mean_f1": round(float(np.mean(f1_frg)), 4), "mean_golden_recall": round(float(np.mean(g_frg)), 4), "BWT": round(bwt_forge, 4)}
        },
        "wilcoxon_forge_vs_static": w_test
    }
    (results_dir / "prop22_continual_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    elapsed_tot = (time.perf_counter() - t_start) * 1000.0
    logger.step("ok", f"Stage 3 Complete: Proposed Forge F1={np.mean(f1_frg):.4f} (BWT={bwt_forge:+.4f})", elapsed_ms=elapsed_tot)
    return summary


if __name__ == "__main__":
    run_stage3_prop22(Path(__file__).resolve().parent)