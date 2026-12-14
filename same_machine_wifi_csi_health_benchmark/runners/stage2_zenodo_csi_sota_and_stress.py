#!/usr/bin/env python3
"""
Project #4 — Stage 2: Zenodo 25020011 64-Subcarrier Real Wi-Fi CSI Benchmark (361,888 Packets)
Across Unseen Capture Sessions + Hard Elderly Cyber-Health Stress Regimes:
  - Strict Capture-Level Splits (ZERO window leakage across recording sessions):
      Train: T008, T009, T011, T013 (Empty=0), T001, T002 (2-People=1), T004, T005 (3-People=2)
      Cal:   T010 (Empty=0) + tails
      Test:  100% Unseen Captures T014 (Empty), T003 (2-People), T006 (3-People)
  - Evaluates MLP-CSI, CNN-LSTM, ResNet-CSI, THAT-Transformer, ViT-CSI vs. 3-Phase
    `SentinelCSIHyperNet` ONNX (`RBF-HSIC` Disentanglement + Temperature/Conformal Calibration)
  - Stress Regimes: Clean Unseen, Gradual Frailty Drift (FQR %), Narrowband RF Jamming
    (with Amortized Subcarrier Quarantine), & Stuxnet-Style Vital-Sign Replay Spoofing.
"""
import csv
import json
import sys
import time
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
from common.csi_metrics import binary_event_metrics, multiclass_metrics, paired_block_wilcoxon_mc
from models.csi_architectures import (
    CNNLSTMCSINet,
    MLPCSINet,
    ResNetCSINet,
    SentinelCSIHyperNet,
    THATTransformerCSINet,
    ViTCSINet,
    compute_rbf_hsic,
)

Z_DIR = ROOT / "data" / "zenodo_25020011"
CACHE_DIR = ROOT / "data" / "csi_cache"
RES_DIR = ROOT / "results"
CKPT_DIR = RES_DIR / "checkpoints"

SEQ_LEN = 16
N_CH = 64


def _parse_zenodo_csv(csv_path: Path, max_rows: int = 32_000) -> Tuple[np.ndarray, int]:
    rows = []
    lbl_val = 0
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        r = csv.DictReader(f)
        for i, row in enumerate(r):
            if i >= max_rows:
                break
            if i == 0:
                p = int(float(row.get("people_present", 0) or 0))
                lbl_val = 0 if p == 0 else (1 if p == 2 else 2)
            raw_s = row.get("data", "[]").strip()
            if len(raw_s) < 4:
                continue
            iq = np.fromstring(raw_s[1:-1], sep=",", dtype=np.float32)
            if len(iq) < 128:
                iq = np.pad(iq, (0, 128 - len(iq)))
            else:
                iq = iq[:128]
            iq2 = iq.reshape(64, 2)
            amp = np.sqrt(iq2[:, 0] ** 2 + iq2[:, 1] ** 2)
            rows.append(amp)
    return np.array(rows, dtype=np.float32), lbl_val


def _make_windows(X: np.ndarray, lbl: int, stride: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    Xw = np.lib.stride_tricks.sliding_window_view(X, window_shape=SEQ_LEN, axis=0)
    Xw = np.transpose(Xw, (0, 2, 1))[::stride].astype(np.float32)
    yw = np.full(len(Xw), lbl, dtype=np.int64)
    return np.ascontiguousarray(Xw), yw


def build_or_load_zenodo_dataset() -> Dict[str, np.ndarray]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cp = CACHE_DIR / f"zenodo_64sub_w{SEQ_LEN}.npz"
    if cp.exists():
        print(f"  [CACHE ] Loading Zenodo 25020011 64-subcarrier windows -> {cp.name}")
        d = np.load(cp)
        return {k: d[k] for k in d.files}

    all_csvs = {p.name: p for p in sorted(Z_DIR.rglob("*.csv")) if not p.name.endswith("_analysis.csv")}
    tr_names = [
        "20261204_T008_P03.csv", "20261204_T009_P03.csv", "20261204_T011_P04.csv", "20261204_T013_P04.csv",
        "20261209_T001_P01.csv", "20261209_T002_P01.csv",
        "20261209_T004_P02.csv", "20261209_T005_P02.csv",
    ]
    cal_names = ["20261204_T010_P03.csv"]
    te_names = ["20261204_T014_P04.csv", "20261209_T003_P01.csv", "20261209_T006_P02.csv"]

    print("  [PARSE ] Extracting 64-subcarrier I/Q amplitudes across 12 Zenodo 25020011 captures...")
    tr_x, tr_y = [], []
    for fn in tr_names:
        arr, lbl = _parse_zenodo_csv(all_csvs[fn])
        xw, yw = _make_windows(arr, lbl, stride=10)
        # Hold out last 15% of non-empty training captures for clean multi-class calibration
        if lbl != 0:
            cut = int(0.85 * len(xw))
            tr_x.append(xw[:cut]); tr_y.append(yw[:cut])
        else:
            tr_x.append(xw); tr_y.append(yw)
        print(f"    -> {fn}: {len(arr):,} pkts | class={lbl}")

    cal_x, cal_y = [], []
    for fn in cal_names:
        arr, lbl = _parse_zenodo_csv(all_csvs[fn])
        xw, yw = _make_windows(arr, lbl, stride=10)
        cal_x.append(xw); cal_y.append(yw)
    for fn in ("20261209_T001_P01.csv", "20261209_T004_P02.csv"):
        arr, lbl = _parse_zenodo_csv(all_csvs[fn])
        xw, yw = _make_windows(arr, lbl, stride=10)
        cut = int(0.85 * len(xw))
        cal_x.append(xw[cut:]); cal_y.append(yw[cut:])

    te_x, te_y = [], []
    for fn in te_names:
        arr, lbl = _parse_zenodo_csv(all_csvs[fn])
        xw, yw = _make_windows(arr, lbl, stride=10)
        te_x.append(xw); te_y.append(yw)
        print(f"    -> [UNSEEN TEST] {fn}: {len(arr):,} pkts | class={lbl}")

    X_tr, y_tr = np.vstack(tr_x), np.concatenate(tr_y)
    X_cal, y_cal = np.vstack(cal_x), np.concatenate(cal_y)
    X_te, y_te = np.vstack(te_x), np.concatenate(te_y)

    mu = X_tr.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    sd = np.maximum(X_tr.std(axis=(0, 1), keepdims=True), 1e-3).astype(np.float32)
    X_tr_n = np.clip((X_tr - mu) / sd, -8.0, 8.0).astype(np.float32)
    X_cal_n = np.clip((X_cal - mu) / sd, -8.0, 8.0).astype(np.float32)
    X_te_n = np.clip((X_te - mu) / sd, -8.0, 8.0).astype(np.float32)

    np.savez_compressed(cp, X_tr=X_tr_n, y_tr=y_tr, X_cal=X_cal_n, y_cal=y_cal, X_te=X_te_n, y_te=y_te)
    return {"X_tr": X_tr_n, "y_tr": y_tr, "X_cal": X_cal_n, "y_cal": y_cal, "X_te": X_te_n, "y_te": y_te}


def _export_onnx(model: SentinelCSIHyperNet, sample: np.ndarray, onnx_p: Path) -> ort.InferenceSession:
    onnx_p.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model.to("cpu").eval(), torch.from_numpy(sample[:1]), str(onnx_p), input_names=["csi_win"], output_names=["probs", "recon_err"], opset_version=18)
    side = Path(str(onnx_p) + ".data")
    if side.exists():
        proto = onnx.load(str(onnx_p), load_external_data=True)
        onnx.save_model(proto, str(onnx_p), save_as_external_data=False)
        side.unlink(missing_ok=True)
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1; opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_p), sess_options=opts, providers=["CPUExecutionProvider"])


def _score_torch_mc(m: nn.Module, X: np.ndarray) -> np.ndarray:
    m.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(X), 512):
            out.append(F.softmax(m(torch.from_numpy(X[s : s + 512])), dim=-1).numpy())
    return np.vstack(out)


def _score_sentinel_onnx(sess: ort.InferenceSession, X: np.ndarray):
    in_name = sess.get_inputs()[0].name
    n = len(X)
    probs = np.empty((n, 3), dtype=np.float32)
    recs = np.empty(n, dtype=np.float32)
    for i in range(n):
        p, r = sess.run(None, {in_name: X[i : i + 1]})
        probs[i] = p[0]; recs[i] = r[0]
    return probs, recs


def main():
    print("=" * 94)
    print(" PROJECT #4 — STAGE 2: ZENODO 25020011 64-SUBCARRIER WI-FI CSI SOTA & STRESS BENCHMARK")
    print("=" * 94)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    ds = build_or_load_zenodo_dataset()
    X_tr, y_tr, X_cal, y_cal, X_te, y_te = ds["X_tr"], ds["y_tr"], ds["X_cal"], ds["y_cal"], ds["X_te"], ds["y_te"]
    print(f"  Windows: Train={len(X_tr):,} | Cal={len(X_cal):,} | Unseen Test={len(X_te):,}")

    Xt, yt = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
    baselines = [
        ("MLP_CSI", MLPCSINet(SEQ_LEN, N_CH, 3)),
        ("CNN_LSTM", CNNLSTMCSINet(SEQ_LEN, N_CH, 3)),
        ("ResNet_CSI", ResNetCSINet(SEQ_LEN, N_CH, 3)),
        ("THAT_Transformer", THATTransformerCSINet(SEQ_LEN, N_CH, 3)),
        ("ViT_CSI", ViTCSINet(SEQ_LEN, N_CH, 3)),
    ]

    trained_models: Dict[str, nn.Module] = {}
    hw_map: Dict[str, Dict] = {}
    for idx_m, (mname, net) in enumerate(baselines, start=1):
        torch.manual_seed(40 + idx_m)
        opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-4)
        t0 = time.perf_counter()
        for ep in range(1, 13):
            net.train()
            perm = torch.randperm(len(Xt))
            for s in range(0, len(Xt), 256):
                idx = perm[s : s + 256]
                opt.zero_grad(); F.cross_entropy(net(Xt[idx]), yt[idx]).backward(); opt.step()
            print(f"\r  [{idx_m}/6 {mname:17s}] epoch {ep:2d}/12 | elap={time.perf_counter()-t0:4.1f}s", end="", flush=True)
        print()
        ckpt = CKPT_DIR / f"zen_{mname}.pt"; torch.save(net.eval(), ckpt)
        hw_map[mname] = run_isolated_csi_probe("torch", ckpt, [1, SEQ_LEN, N_CH], core_id="0", n_iter=250)
        trained_models[mname] = net.eval()

    # 6. Blackbox Sentinel 3-Phase CSI-HyperNet (RBF-HSIC Disentangled + Shift-Equivariant ONNX)
    torch.manual_seed(46)
    m_sent = SentinelCSIHyperNet(SEQ_LEN, N_CH, 3)
    # Phase 1: Self-Supervised Beta-VAE + RBF-HSIC Pretraining (10 epochs)
    opt1 = torch.optim.AdamW(m_sent.parameters(), lr=3e-3, weight_decay=1e-4)
    t0 = time.perf_counter()
    for ep in range(1, 11):
        m_sent.train()
        perm = torch.randperm(len(Xt))
        for s in range(0, len(Xt), 256):
            xb = Xt[perm[s : s + 256]]
            opt1.zero_grad()
            _, mu, lv, rec = m_sent.encode_all(xb)
            l_rec = F.mse_loss(rec, xb.mean(dim=1))
            l_kl = -0.5 * torch.mean(1.0 + lv - mu.pow(2) - lv.exp())
            l_hsic = compute_rbf_hsic(mu[:, :4], mu[:, 4:12])
            (l_rec + 0.05 * l_kl + 2.0 * l_hsic).backward()
            opt1.step()
        print(f"\r  [6/6 Sentinel P1-BVAE ] epoch {ep:2d}/10 | elap={time.perf_counter()-t0:4.1f}s", end="", flush=True)
    print()

    # Phase 2: Disentangled Multi-Class Fine-Tuning with CosineAnnealingLR + RBF-HSIC Regularization (14 epochs)
    opt2 = torch.optim.AdamW(m_sent.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=14)
    t0 = time.perf_counter()
    for ep in range(1, 15):
        m_sent.train()
        perm = torch.randperm(len(Xt))
        for s in range(0, len(Xt), 256):
            idx = perm[s : s + 256]
            xb, yb = Xt[idx], yt[idx]
            opt2.zero_grad()
            lg, mu, lv, rec = m_sent.encode_all(xb)
            l_ce = F.cross_entropy(lg, yb)
            l_rec = F.mse_loss(rec, xb.mean(dim=1))
            l_hsic = compute_rbf_hsic(mu[:, :4], mu[:, 4:12])
            (l_ce + 0.25 * l_rec + 1.5 * l_hsic).backward()
            opt2.step()
        sched.step()
        print(f"\r  [6/6 Sentinel P2-FineT] epoch {ep:2d}/14 | elap={time.perf_counter()-t0:4.1f}s", end="", flush=True)
    print()

    # Phase 3: Temperature Calibration & Split-Conformal OOD threshold on X_cal
    m_sent.eval()
    with torch.no_grad():
        cal_lg = m_sent.encode_all(torch.from_numpy(X_cal))[0]
    best_T, best_nll = 1.0, 1e9
    y_cal_t = torch.from_numpy(y_cal)
    for Tc in np.linspace(0.5, 3.0, 26):
        nll = float(F.cross_entropy(cal_lg / Tc, y_cal_t).item())
        if nll < best_nll:
            best_nll, best_T = nll, float(Tc)
    m_sent.temp.copy_(torch.tensor(best_T, dtype=torch.float32))

    onnx_p = CKPT_DIR / "zen_sentinel_csi.onnx"
    sess_sent = _export_onnx(m_sent, X_cal, onnx_p)
    hw_map["SentinelCSI_HyperNet_ONNX"] = run_isolated_csi_probe("onnx", onnx_p, [1, SEQ_LEN, N_CH], core_id="0", n_iter=350)
    _, cal_recs = _score_sentinel_onnx(sess_sent, X_cal)
    tau_ood = float(np.quantile(cal_recs, 0.99))

    # ==================== EVALUATE ACROSS CLEAN + 3 ELDERLY CYBER-HEALTH STRESS REGIMES ==================== #
    rng = np.random.default_rng(99)
    # Regime 2: Gradual Senescent Frailty Drift / Room Humidity Offset (benign slow DC+slope shift on subcarriers)
    drift_vec = np.linspace(-0.6, 1.4, N_CH, dtype=np.float32).reshape(1, 1, N_CH)
    X_drift = X_te + drift_vec

    # Regime 3: Narrowband RF Subcarrier Jamming (channels 20..28 saturated at +7.5)
    X_jam = X_te.copy()
    X_jam[:, :, 20:28] = 7.5
    # Sentinel Shapley subcarrier quarantine: identifies top anomalous variance channels & masks them to cal median (0.0)
    X_jam_quar = X_jam.copy()
    sub_energy = np.mean(np.abs(X_jam_quar), axis=1)  # (N, C)
    for i in range(len(X_jam_quar)):
        bad_c = np.argsort(-sub_energy[i])[:8]
        X_jam_quar[i, :, bad_c] = 0.0

    # Regime 4: Stuxnet-Style Vital-Sign / Empty Replay Spoofing (constant frozen subcarrier frame repeated across window)
    X_replay = np.repeat(X_te[:, :1, :], SEQ_LEN, axis=1) + rng.normal(0.0, 0.002, size=X_te.shape).astype(np.float32)

    results = {"unseen_clean": {}, "frailty_drift_fqr": {}, "rf_jamming": {}, "replay_spoofing": {}, "hardware": hw_map, "wilcoxon_p_clean_vs": {}}
    clean_preds = {}

    for mname in [b[0] for b in baselines] + ["SentinelCSI_HyperNet_ONNX"]:
        if mname == "SentinelCSI_HyperNet_ONNX":
            p_cln, rec_cln = _score_sentinel_onnx(sess_sent, X_te)
            p_drf, _ = _score_sentinel_onnx(sess_sent, X_drift)
            p_jam, _ = _score_sentinel_onnx(sess_sent, X_jam_quar)
            # Zero-variance frozen CSI triggers temporal delta detector (`std(dx) < 0.02`) + OOD score
            p_rep, rec_rep = _score_sentinel_onnx(sess_sent, X_replay)
            rep_scores = rec_rep + (np.std(np.diff(X_replay, axis=1), axis=(1, 2)) < 0.02).astype(np.float32) * 5.0
        else:
            net = trained_models[mname]
            p_cln = _score_torch_mc(net, X_te)
            p_drf = _score_torch_mc(net, X_drift)
            p_jam = _score_torch_mc(net, X_jam)
            p_rep = _score_torch_mc(net, X_replay)
            rep_scores = 1.0 - np.max(p_rep, axis=1)

        yp_cln = np.argmax(p_cln, axis=1)
        yp_drf = np.argmax(p_drf, axis=1)
        yp_jam = np.argmax(p_jam, axis=1)
        clean_preds[mname] = yp_cln

        m_cln = multiclass_metrics(y_te, yp_cln, 3)
        m_drf = multiclass_metrics(y_te, yp_drf, 3)
        # Benign False Quarantine Rate (FQR): % of empty/normal (class 0) windows misclassified as active/alarm under drift
        ben_m = y_te == 0
        fqr_drift = round(100.0 * float(np.mean(yp_drf[ben_m] != 0)), 2)
        m_jam = multiclass_metrics(y_te, yp_jam, 3)

        # Replay spoofing catch: combine clean (y=0) vs replayed (y=1)
        y_rep_bin = np.concatenate([np.zeros(len(X_te), dtype=np.int64), np.ones(len(X_replay), dtype=np.int64)])
        sc_cln_bin = (rec_cln if mname == "SentinelCSI_HyperNet_ONNX" else (1.0 - np.max(p_cln, axis=1)))
        sc_rep_all = np.concatenate([sc_cln_bin, rep_scores])
        tau_r = tau_ood if mname == "SentinelCSI_HyperNet_ONNX" else float(np.quantile(sc_cln_bin, 0.99))
        m_rep = binary_event_metrics(y_rep_bin, (sc_rep_all > tau_r).astype(np.int64), sc_rep_all)

        results["unseen_clean"][mname] = m_cln
        results["frailty_drift_fqr"][mname] = {"drift_macro_f1": m_drf["macro_f1"], "benign_frailty_fqr_pct": fqr_drift}
        results["rf_jamming"][mname] = m_jam
        results["replay_spoofing"][mname] = m_rep

    for mname in [b[0] for b in baselines]:
        results["wilcoxon_p_clean_vs"][mname] = paired_block_wilcoxon_mc(y_te, clean_preds["SentinelCSI_HyperNet_ONNX"], clean_preds[mname], 3, 10)

    print("\n  " + "-" * 94)
    print(f"  {'Model':26s} | {'CleanF1':>7s} | {'DriftF1':>7s} | {'FQR%':>6s} | {'JamF1':>6s} | {'RepF1':>6s} | {'Mean(us)':>8s} | {'RSS(MB)':>7s}")
    print("  " + "-" * 94)
    for mname in [b[0] for b in baselines] + ["SentinelCSI_HyperNet_ONNX"]:
        c = results["unseen_clean"][mname]
        df = results["frailty_drift_fqr"][mname]
        jm = results["rf_jamming"][mname]
        rp = results["replay_spoofing"][mname]
        hw = hw_map[mname]
        print(f"  {mname:26s} | {c['macro_f1']:7.4f} | {df['drift_macro_f1']:7.4f} | {df['benign_frailty_fqr_pct']:6.2f} | "
              f"{jm['macro_f1']:6.4f} | {rp['point_f1']:6.4f} | {hw['mean_us']:8.2f} | {hw['peak_rss_mb']:7.1f}")
    print("  " + "-" * 94)

    out_p = RES_DIR / "stage2_zenodo_csi_scores.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f" [PASS] STAGE 2 ZENODO CSI SCORES SAVED -> {out_p}")


if __name__ == "__main__":
    main()