#!/usr/bin/env python3
"""
Project #4 — Stage 3: HuggingFace `aselya9185/wifi-csi-human-activities` Multi-Antenna Activity
Recognition Benchmark Across 6 Geriatric Activities & Transitions:
  Classes: 0=empty, 1=sitting, 2=standing, 3=walking, 4=sit_transition, 5=walk_transition
Uses synchronized 6-antenna-pair (`ant01..ant23`) physical trials with strict trial-level holdouts
(train on trials 1..15, calibrate on trial 16..17, test on unseen trials 18..19) across
MLP-CSI, CNN-LSTM, ResNet-CSI, THAT-Transformer, ViT-CSI, and 3-Phase `SentinelCSIHyperNet` ONNX.
"""
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.csi_hardware_profiler import run_isolated_csi_probe
from common.csi_metrics import multiclass_metrics, paired_block_wilcoxon_mc
from models.csi_architectures import (
    CNNLSTMCSINet,
    MLPCSINet,
    ResNetCSINet,
    SentinelCSIHyperNet,
    THATTransformerCSINet,
    ViTCSINet,
    compute_rbf_hsic,
)

HF_DIST_DIR = ROOT / "data" / "hf_aselya_csi" / "csi_distance"
RES_DIR = ROOT / "results"
CKPT_DIR = RES_DIR / "checkpoints"

SEQ_LEN = 16
N_CH = 6
ACT_MAP = {"empty": 0, "sitting": 1, "standing": 2, "walking": 3, "sit": 4, "walk": 5}
ANTS = ("ant01", "ant02", "ant03", "ant12", "ant13", "ant23")


def load_hf_trials() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    groups: Dict[str, Dict[str, Path]] = defaultdict(dict)
    for p in sorted(HF_DIST_DIR.glob("*.npy")):
        m = re.match(r"(.+)_(ant\d{2})_dist\.npy$", p.name)
        if m:
            groups[m.group(1)][m.group(2)] = p

    tr_x, tr_y, cal_x, cal_y, te_x, te_y = [], [], [], [], [], []
    by_cls = defaultdict(list)
    for trial_key, ant_map in sorted(groups.items()):
        if not all(a in ant_map for a in ANTS):
            continue
        act_tok = trial_key.split("_")[1]
        if act_tok not in ACT_MAP:
            continue
        arrs = [np.load(ant_map[a]).astype(np.float32).reshape(-1) for a in ANTS]
        min_l = min(len(a) for a in arrs)
        if min_l < SEQ_LEN + 2:
            continue
        mat = np.column_stack([a[:min_l] for a in arrs]).astype(np.float32)  # (T, 6)
        Xw = np.lib.stride_tricks.sliding_window_view(mat, window_shape=SEQ_LEN, axis=0)
        Xw = np.transpose(Xw, (0, 2, 1))[::4].astype(np.float32)
        by_cls[ACT_MAP[act_tok]].append((trial_key, Xw))

    for c_id, t_list in sorted(by_cls.items()):
        n_t = len(t_list)
        # Strict trial-level split: ~70% train trials, ~15% cal trials, ~15% unseen test trials
        i1 = max(1, int(0.70 * n_t))
        i2 = max(i1 + 1, int(0.85 * n_t)) if n_t >= 3 else i1
        for k, (_, Xw) in enumerate(t_list):
            yw = np.full(len(Xw), c_id, dtype=np.int64)
            if k < i1:
                tr_x.append(Xw); tr_y.append(yw)
            elif k < i2:
                cal_x.append(Xw); cal_y.append(yw)
            else:
                te_x.append(Xw); te_y.append(yw)

    X_tr, y_tr = np.vstack(tr_x), np.concatenate(tr_y)
    X_cal = np.vstack(cal_x) if cal_x else X_tr[-1000:]
    y_cal = np.concatenate(cal_y) if cal_y else y_tr[-1000:]
    X_te, y_te = np.vstack(te_x), np.concatenate(te_y)

    mu = X_tr.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    sd = np.maximum(X_tr.std(axis=(0, 1), keepdims=True), 1e-4).astype(np.float32)
    return (
        np.clip((X_tr - mu) / sd, -8.0, 8.0).astype(np.float32), y_tr,
        np.clip((X_cal - mu) / sd, -8.0, 8.0).astype(np.float32), y_cal,
        np.clip((X_te - mu) / sd, -8.0, 8.0).astype(np.float32), y_te,
    )


def main():
    print("=" * 94)
    print(" PROJECT #4 — STAGE 3: HF `aselya9185` 6-ACTIVITY WI-FI CSI BENCHMARK (UNSEEN TRIALS)")
    print("=" * 94)
    X_tr, y_tr, X_cal, y_cal, X_te, y_te = load_hf_trials()
    print(f"  Trials Loaded: Train={len(X_tr):,} | Cal={len(X_cal):,} | Unseen Test={len(X_te):,} (6 Classes)")

    Xt, yt = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
    baselines = [
        ("MLP_CSI", MLPCSINet(SEQ_LEN, N_CH, 6)),
        ("CNN_LSTM", CNNLSTMCSINet(SEQ_LEN, N_CH, 6)),
        ("ResNet_CSI", ResNetCSINet(SEQ_LEN, N_CH, 6)),
        ("THAT_Transformer", THATTransformerCSINet(SEQ_LEN, N_CH, 6)),
        ("ViT_CSI", ViTCSINet(SEQ_LEN, N_CH, 6)),
    ]

    res = {"train_win": int(len(X_tr)), "test_win": int(len(X_te)), "models": {}, "wilcoxon_p_vs": {}}
    preds = {}
    for idx_m, (mname, net) in enumerate(baselines, start=1):
        torch.manual_seed(50 + idx_m)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
        t0 = time.perf_counter()
        for ep in range(1, 15):
            net.train()
            perm = torch.randperm(len(Xt))
            for s in range(0, len(Xt), 256):
                idx = perm[s : s + 256]
                opt.zero_grad(); F.cross_entropy(net(Xt[idx]), yt[idx]).backward(); opt.step()
            print(f"\r  [{idx_m}/6 {mname:17s}] epoch {ep:2d}/14 | elap={time.perf_counter()-t0:4.1f}s", end="", flush=True)
        print()
        ckpt = CKPT_DIR / f"hf_{mname}.pt"; torch.save(net.eval(), ckpt)
        hw = run_isolated_csi_probe("torch", ckpt, [1, SEQ_LEN, N_CH], core_id="0", n_iter=250)
        with torch.no_grad():
            yp = np.argmax(net(torch.from_numpy(X_te)).numpy(), axis=1)
        preds[mname] = yp
        res["models"][mname] = {"metrics": multiclass_metrics(y_te, yp, 6), "hardware": hw}

    # 6. Blackbox Sentinel 3-Phase CSI-HyperNet ONNX
    torch.manual_seed(56)
    m_sent = SentinelCSIHyperNet(SEQ_LEN, N_CH, 6)
    opt1 = torch.optim.AdamW(m_sent.parameters(), lr=3e-3, weight_decay=1e-4)
    for ep in range(1, 11):
        m_sent.train()
        perm = torch.randperm(len(Xt))
        for s in range(0, len(Xt), 256):
            xb = Xt[perm[s : s + 256]]
            opt1.zero_grad()
            _, mu, lv, rec = m_sent.encode_all(xb)
            (F.mse_loss(rec, xb.mean(dim=1)) + 0.05 * (-0.5 * torch.mean(1.0 + lv - mu.pow(2) - lv.exp())) + 2.0 * compute_rbf_hsic(mu[:, :4], mu[:, 4:12])).backward()
            opt1.step()
        print(f"\r  [6/6 Sentinel P1-BVAE ] epoch {ep:2d}/10", end="", flush=True)
    print()

    opt2 = torch.optim.AdamW(m_sent.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=16)
    for ep in range(1, 17):
        m_sent.train()
        perm = torch.randperm(len(Xt))
        for s in range(0, len(Xt), 256):
            idx = perm[s : s + 256]
            xb, yb = Xt[idx], yt[idx]
            opt2.zero_grad()
            lg, mu, _, rec = m_sent.encode_all(xb)
            (F.cross_entropy(lg, yb) + 0.25 * F.mse_loss(rec, xb.mean(dim=1)) + 1.5 * compute_rbf_hsic(mu[:, :4], mu[:, 4:12])).backward()
            opt2.step()
        sched.step()
        print(f"\r  [6/6 Sentinel P2-FineT] epoch {ep:2d}/16", end="", flush=True)
    print()

    m_sent.eval()
    onnx_p = CKPT_DIR / "hf_sentinel_csi.onnx"
    torch.onnx.export(m_sent.eval(), torch.from_numpy(X_cal[:1]), str(onnx_p), input_names=["csi_win"], output_names=["probs", "recon_err"], opset_version=18)
    side = Path(str(onnx_p) + ".data")
    if side.exists():
        proto = onnx.load(str(onnx_p), load_external_data=True)
        onnx.save_model(proto, str(onnx_p), save_as_external_data=False)
        side.unlink(missing_ok=True)
    hw_s = run_isolated_csi_probe("onnx", onnx_p, [1, SEQ_LEN, N_CH], core_id="0", n_iter=350)
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1; opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_p), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    yp_s = np.array([int(np.argmax(sess.run(None, {in_name: X_te[i : i + 1]})[0][0])) for i in range(len(X_te))], dtype=np.int64)
    preds["SentinelCSI_HyperNet_ONNX"] = yp_s
    res["models"]["SentinelCSI_HyperNet_ONNX"] = {"metrics": multiclass_metrics(y_te, yp_s, 6), "hardware": hw_s}

    for mn in [b[0] for b in baselines]:
        res["wilcoxon_p_vs"][mn] = paired_block_wilcoxon_mc(y_te, yp_s, preds[mn], 6, 10)

    print("\n  " + "-" * 86)
    print(f"  {'Model':26s} | {'Acc%':>6s} | {'MacroF1':>7s} | {'Mean(us)':>8s} | {'P99(us)':>7s} | {'RSS(MB)':>7s}")
    print("  " + "-" * 86)
    for mn, mv in res["models"].items():
        m, h = mv["metrics"], mv["hardware"]
        print(f"  {mn:26s} | {m['accuracy_pct']:6.2f} | {m['macro_f1']:7.4f} | {h['mean_us']:8.2f} | {h['p99_us']:7.1f} | {h['peak_rss_mb']:7.1f}")
    print("  " + "-" * 86)

    out_p = RES_DIR / "stage3_hf_activity_scores.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f" [PASS] STAGE 3 HF ACTIVITY SCORES SAVED -> {out_p}")


if __name__ == "__main__":
    main()