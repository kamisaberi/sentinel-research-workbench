#!/usr/bin/env python3
"""
Project #3 — Stages 1 & 2:
  - Stage 1: Trains & freezes identical `FrozenTargetDetector` models on all 4 >=100 MB corpora
             (HAI 23.05 86ch, ELECTRON ASDU 111ch, Loghub BGL 128ch, Industrial 570ch).
  - Stage 2: Runs 3-Phase Antithetic Paired-Coalition Shapley Distillation + Faithfulness Fine-Tuning
             of `SentinelXAIShapleyNet` (with Embedded Exact Efficiency-Axiom Projection Layer),
             exports self-contained 1-thread CPU ONNX (`opset 18`), and verifies PyTorch-ONNX parity
             and isolated `taskset -c 0` latency & Kernel Peak RSS (`VmHWM`).
Includes live epoch/ETA progress bars throughout.
"""
import json
import sys
import time
from pathlib import Path
from typing import Dict
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.xai_hardware_profiler import run_isolated_xai_probe
from models.xai_architectures import FrozenTargetDetector, SentinelXAIShapleyNet

CACHE_DIR = ROOT / "data" / "xai_cache"
RES_DIR = ROOT / "results"
CKPT_DIR = RES_DIR / "checkpoints"


def _sample_shapley_masks(batch_size: int, d_in: int, n_pairs: int = 8) -> torch.Tensor:
    """
    Samples antithetic paired binary coalition masks (S and 1 - S) using Shapley-kernel
    subset-size weighting p(k) ~ 1 / (k * (D - k)) to minimize Shapley gradient variance.
    Returns shape (batch_size, 2 * n_pairs, d_in).
    """
    ks = np.arange(1, d_in)
    probs = 1.0 / (ks * (d_in - ks))
    probs = probs / probs.sum()
    masks = np.zeros((batch_size, 2 * n_pairs, d_in), dtype=np.float32)
    rng = np.random.default_rng()
    chosen_k = rng.choice(ks, size=(batch_size, n_pairs), p=probs)
    for b in range(batch_size):
        for p in range(n_pairs):
            k = int(chosen_k[b, p])
            idx = rng.choice(d_in, size=k, replace=False)
            masks[b, 2 * p, idx] = 1.0
            masks[b, 2 * p + 1, :] = 1.0 - masks[b, 2 * p, :]
    return torch.from_numpy(masks)


def export_onnx_1thread(model: nn.Module, sample: np.ndarray, onnx_p: Path) -> float:
    onnx_p.parent.mkdir(parents=True, exist_ok=True)
    m_cpu = model.to("cpu").eval()
    torch.onnx.export(m_cpu, torch.from_numpy(sample[:1]), str(onnx_p), input_names=["sensor_vec"], output_names=["shapley_phi"], opset_version=18)
    side = Path(str(onnx_p) + ".data")
    if side.exists():
        proto = onnx.load(str(onnx_p), load_external_data=True)
        onnx.save_model(proto, str(onnx_p), save_as_external_data=False)
        side.unlink(missing_ok=True)
    # Verify numerical parity between PyTorch and ONNXRuntime
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_p), sess_options=opts, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        pt_out = m_cpu(torch.from_numpy(sample[:1])).numpy()
    ort_out = sess.run(None, {"sensor_vec": sample[:1]})[0]
    return float(np.max(np.abs(pt_out - ort_out)))


def train_corpus_stage1_and_stage2(name: str, npz_name: str, epochs_t: int = 16, epochs_xai: int = 24) -> Dict:
    d = np.load(CACHE_DIR / npz_name)
    X_tr, y_tr = d["X_tr"], d["y_tr"]
    X_cal, y_cal = d["X_cal"], d["y_cal"]
    X_te, y_te = d["X_te"], d["y_te"]
    d_in = X_tr.shape[1]

    print("\n" + "=" * 94)
    print(f" STAGES 1 & 2: {name} (D={d_in}) | Train={len(X_tr):,} (Atk={int(y_tr.sum()):,}) | Test={len(X_te):,} (Atk={int(y_te.sum()):,})")
    print("=" * 94)

    # ---------- STAGE 1: Train & Freeze Shared Target Black-Box Model ---------- #
    torch.manual_seed(42)
    target = FrozenTargetDetector(d_in=d_in, hid=min(128, max(64, d_in)))
    pos_w = float(min(15.0, max(1.0, np.sum(y_tr == 0) / max(1, np.sum(y_tr == 1)))))
    opt_t = torch.optim.AdamW(target.parameters(), lr=2.5e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X_tr)
    yt = torch.from_numpy(y_tr.astype(np.float32))
    bs = min(256, max(32, len(Xt) // 8))

    t0 = time.perf_counter()
    for ep in range(1, epochs_t + 1):
        target.train()
        perm = torch.randperm(len(Xt))
        el, nb = 0.0, 0
        for s in range(0, len(Xt), bs):
            idx = perm[s : s + bs]
            opt_t.zero_grad()
            loss = F.binary_cross_entropy_with_logits(target.forward_logit(Xt[idx]), yt[idx], pos_weight=torch.tensor(pos_w))
            loss.backward(); opt_t.step()
            el += float(loss.item()); nb += 1
        elap = time.perf_counter() - t0
        print(f"\r  [Stage 1 Target    ] epoch {ep:2d}/{epochs_t} | loss={el/max(nb,1):.4f} | elap={elap:4.1f}s | ETA={(elap/ep)*(epochs_t-ep):4.1f}s", end="", flush=True)
    print()
    target.eval()
    with torch.no_grad():
        p_te = target(torch.from_numpy(X_te)).numpy()
        tp = int(np.sum((y_te == 1) & (p_te > 0.5)))
        fp = int(np.sum((y_te == 0) & (p_te > 0.5)))
        fn = int(np.sum((y_te == 1) & (p_te <= 0.5)))
        t_f1 = 2.0 * tp / max(2 * tp + fp + fn, 1)
    target_ckpt = CKPT_DIR / f"{name}_frozen_target.pt"
    torch.save(target, target_ckpt)
    print(f"  [FROZEN] Target Detector saved -> {target_ckpt.name} | Test F1={t_f1:.4f}")

    # Clean reference baseline x0 (median of benign training states)
    x0_np = np.median(X_tr[y_tr == 0], axis=0).astype(np.float32) if np.any(y_tr == 0) else np.zeros(d_in, dtype=np.float32)
    np.save(CKPT_DIR / f"{name}_baseline_x0.npy", x0_np)

    # ---------- STAGE 2: 3-Phase Amortized Neural Shapley ONNX Training ---------- #
    torch.manual_seed(43)
    explainer = SentinelXAIShapleyNet(target, torch.from_numpy(x0_np), use_efficiency_proj=True)
    # Focus distillation on mixed benign + anomalous training pool (capped at 12,000 for rich multi-coalition passes)
    atk_idx = np.where(y_tr == 1)[0]
    ben_idx = np.where(y_tr == 0)[0]
    rng = np.random.default_rng(42)
    sel_a = rng.choice(atk_idx, size=min(len(atk_idx), 6000), replace=False) if len(atk_idx) > 0 else np.array([], dtype=int)
    sel_b = rng.choice(ben_idx, size=min(len(ben_idx), 6000), replace=False) if len(ben_idx) > 0 else np.array([], dtype=int)
    pool_idx = np.concatenate([sel_a, sel_b])
    rng.shuffle(pool_idx)
    X_pool = torch.from_numpy(X_tr[pool_idx])
    x0_t = torch.from_numpy(x0_np).reshape(1, 1, d_in)

    opt_x = torch.optim.AdamW([p for p in explainer.parameters() if p.requires_grad], lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_x, T_max=epochs_xai)
    bs_x = min(128, max(32, len(X_pool) // 10))
    n_pairs = 6 if d_in <= 128 else 4

    t0 = time.perf_counter()
    for ep in range(1, epochs_xai + 1):
        explainer.train()
        perm = torch.randperm(len(X_pool))
        el, nb = 0.0, 0
        for s in range(0, len(X_pool), bs_x):
            xb = X_pool[perm[s : s + bs_x]]
            B = xb.size(0)
            masks = _sample_shapley_masks(B, d_in, n_pairs=n_pairs)  # (B, 2P, D)
            x_masked = masks * xb.unsqueeze(1) + (1.0 - masks) * x0_t
            with torch.no_grad():
                f_masked = explainer.target(x_masked.reshape(-1, d_in)).reshape(B, 2 * n_pairs)
                f0_val = explainer.f_x0.squeeze()

            opt_x.zero_grad()
            phi = explainer(xb)  # (B, D) with Exact Efficiency Projection!
            pred_delta = torch.bmm(masks, phi.unsqueeze(-1)).squeeze(-1)  # (B, 2P)
            true_delta = f_masked - f0_val
            loss_shap = F.mse_loss(pred_delta, true_delta)

            # Phase 2 (second half of epochs): Faithfulness Deletion Reward + Sparsity Regularization
            if ep > epochs_xai // 2:
                # Top-k soft mask deletion consistency: removing top attributed features should drop f(x) toward f(x0)
                w_imp = torch.sigmoid((phi.abs() - phi.abs().mean(dim=-1, keepdim=True)) * 4.0)
                x_soft_del = (1.0 - 0.85 * w_imp) * xb + (0.85 * w_imp) * x0_t.squeeze(1)
                f_del = explainer.target(x_soft_del)
                f_cur = explainer.target(xb)
                loss_faith = F.relu(f_del - 0.55 * f_cur - 0.45 * f0_val).mean()
                loss = loss_shap + 0.15 * loss_faith + 2e-4 * phi.abs().mean()
            else:
                loss = loss_shap + 1e-4 * phi.abs().mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(explainer.parameters(), 2.0)
            opt_x.step()
            el += float(loss.item()); nb += 1
        sched.step()
        elap = time.perf_counter() - t0
        phase_lbl = "P1-ShapDistill" if ep <= epochs_xai // 2 else "P2-FaithFineT "
        print(f"\r  [Stage 2 {phase_lbl}] epoch {ep:2d}/{epochs_xai} | loss={el/max(nb,1):.5f} | elap={elap:4.1f}s | ETA={(elap/ep)*(epochs_xai-ep):4.1f}s", end="", flush=True)
    print()

    # Phase 3: Export Self-Contained Single-Thread ONNX + Verify Parity & Taskset-0 Hardware Profile
    onnx_p = CKPT_DIR / f"{name}_sentinel_xai.onnx"
    max_parity = export_onnx_1thread(explainer, X_te, onnx_p)
    hw_xai = run_isolated_xai_probe("onnx", onnx_p, d_in=d_in, core_id="0", n_iter=350)

    # Check exact Efficiency-Axiom Error on 200 test samples
    with torch.no_grad():
        xt_chk = torch.from_numpy(X_te[:200])
        phi_chk = explainer(xt_chk).numpy()
        fx_chk = explainer.target(xt_chk).numpy()
        f0_chk = float(explainer.f_x0.item())
        eff_err = float(np.mean(np.abs(phi_chk.sum(axis=1) - (fx_chk - f0_chk))))

    print(f"  [ONNX  ] parity={max_parity:.2e} | Efficiency-Axiom Err={eff_err:.2e} | mean={hw_xai['mean_us']} us | P99={hw_xai['p99_us']} us | RSS={hw_xai['peak_rss_mb']} MB | size={hw_xai['artifact_kb']} KB")
    return {
        "d_in": d_in,
        "target_test_f1": round(t_f1, 4),
        "onnx_max_parity": float(f"{max_parity:.3e}"),
        "efficiency_axiom_err": float(f"{eff_err:.3e}"),
        "hardware": hw_xai,
    }


def main():
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, npz_fn, ep_t, ep_x in (
        ("HAI_23.05_86ch", "hai_86ch_xai.npz", 14, 20),
        ("ELECTRON_ASDU_111ch", "electron_111ch_xai.npz", 18, 22),
        ("Loghub_BGL_128ch", "bgl_128ch_xai.npz", 14, 20),
        ("Industrial_570ch", "industrial_570ch_xai.npz", 14, 18),
    ):
        summary[name] = train_corpus_stage1_and_stage2(name, npz_fn, epochs_t=ep_t, epochs_xai=ep_x)
        (RES_DIR / "stage1_stage2_training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 94)
    print(f" [PASS] STAGES 1 & 2 COMPLETE -> {RES_DIR / 'stage1_stage2_training_summary.json'}")
    print("=" * 94)


if __name__ == "__main__":
    main()