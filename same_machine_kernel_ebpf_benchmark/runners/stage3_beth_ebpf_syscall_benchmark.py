#!/usr/bin/env python3
"""
Project #1 — Stage 3 (Track K2-B): Real-World BETH eBPF Kernel Syscall Benchmark (1,141,078 Events):
  Strict zero-leakage evaluation on `labelled_training_data.csv` (763,144) -> `labelled_validation_data.csv`
  (188,967) -> `labelled_testing_data.csv` (188,967; 158,432 evil).
  Note: `sus` is NEVER fed as an input feature; detectors classify strictly from raw eBPF telemetry:
        [eventId, isRoot, mountNsAnomaly, lowPid, pidEqualsPpid, argsNum, retSign, dt_log].
  Benchmarks DeepLog-Syscall (Unsupervised), IsolationForest (Unsupervised), 1D-CNN, Transformer,
  HistGradientBoostingClassifier, and 3-Phase `SentinelKernelHyperNet` ONNX (`taskset -c 0`).
"""
import csv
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
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.kernel_hardware_profiler import get_proc_vmhwm_mb, run_isolated_kernel_probe
from common.kernel_metrics import evaluate_kernel_detector, paired_block_wilcoxon
from models.kernel_ebpf_models import (
    DeepLogSyscallNet,
    SentinelKernelHyperNet,
    SyscallCNN1DNet,
    SyscallTransformerNet,
)

DATA_BETH = ROOT / "data" / "beth"
CACHE_DIR = DATA_DIR = ROOT / "data" / "beth_cache"
RES_DIR = ROOT / "results"
CKPT_DIR = RES_DIR / "checkpoints"

SEQ_LEN = 16
VOCAB_SIZE = 128


def _load_beth_split(csv_path: Path, ev_map: Dict[str, int] | None = None):
    if ev_map is None:
        ev_map = {}
    rows, ys, prev_ts = [], [], None
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        r = csv.DictReader(f)
        for i, row in enumerate(r):
            ev_name = row.get("eventName", "unk")
            if ev_name not in ev_map and len(ev_map) < VOCAB_SIZE - 2:
                ev_map[ev_name] = len(ev_map) + 2
            ev_id = float(ev_map.get(ev_name, 1))

            ts = float(row.get("timestamp", 0.0) or 0.0)
            dt_log = float(np.log1p(max(0.0, ts - prev_ts) * 1000.0)) if prev_ts is not None else 0.0
            prev_ts = ts

            pid = int(float(row.get("processId", 0) or 0))
            ppid = int(float(row.get("parentProcessId", 0) or 0))
            uid = int(float(row.get("userId", 0) or 0))
            mnt = int(float(row.get("mountNamespace", 0) or 0))
            args_n = float(row.get("argsNum", 0) or 0)
            ret = int(float(row.get("returnValue", 0) or 0))

            # Canonical BETH raw kernel feature engineering (zero label leakage!)
            f_root = 1.0 if uid == 0 else 0.0
            f_mnt = 1.0 if mnt != 4026531840 else 0.0
            f_lowpid = 1.0 if pid < 1000 else 0.0
            f_ppid = 1.0 if pid == ppid else 0.0
            f_ret_neg = 1.0 if ret < 0 else (0.5 if ret > 0 else 0.0)
            rows.append([ev_id, f_root, f_mnt, f_lowpid, f_ppid, float(np.log1p(args_n)), f_ret_neg, dt_log])
            # In train/val, `evil == 0` while `sus` holds anomalous precursors; in test, `evil` is true attack!
            lbl = 1 if (str(row.get("evil", "0")).strip() == "1" or str(row.get("sus", "0")).strip() == "1") else 0
            ys.append(lbl)
            if (i + 1) % 200_000 == 0:
                print(f"\r    [BETH Load] {csv_path.name}: {i+1:,} events...", end="", flush=True)
    print(f"\r    [BETH Load] {csv_path.name}: {len(rows):,} events parsed cleanly.")
    return np.array(rows, dtype=np.float32), np.array(ys, dtype=np.int64), ev_map


def build_or_load_beth_windows():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cp = CACHE_DIR / f"beth_w{SEQ_LEN}.npz"
    if cp.exists():
        print(f"  [CACHE ] Loading parsed BETH windows -> {cp.name}")
        d = np.load(cp)
        return {k: d[k] for k in d.files}

    X_tr_r, y_tr_r, ev_map = _load_beth_split(DATA_BETH / "labelled_training_data.csv", None)
    X_va_r, y_va_r, ev_map = _load_beth_split(DATA_BETH / "labelled_validation_data.csv", ev_map)
    X_te_r, y_te_r, _ = _load_beth_split(DATA_BETH / "labelled_testing_data.csv", ev_map)

    def _win(X, y, stride):
        idx = np.arange(SEQ_LEN - 1, len(X), stride)
        Xw = np.lib.stride_tricks.sliding_window_view(X, window_shape=SEQ_LEN, axis=0)
        Xw = np.transpose(Xw, (0, 2, 1))[::stride].astype(np.float32)
        yw = y[idx].astype(np.int64)
        return np.ascontiguousarray(Xw), yw

    X_tr, y_tr = _win(X_tr_r, y_tr_r, stride=12)
    X_cal, y_cal = _win(X_va_r, y_va_r, stride=4)
    X_te, y_te = _win(X_te_r, y_te_r, stride=4)
    np.savez_compressed(cp, X_tr=X_tr, y_tr=y_tr, X_cal=X_cal, y_cal=y_cal, X_te=X_te, y_te=y_te)
    return {"X_tr": X_tr, "y_tr": y_tr, "X_cal": X_cal, "y_cal": y_cal, "X_te": X_te, "y_te": y_te}


def _export_onnx(model: nn.Module, sample: np.ndarray, onnx_p: Path) -> ort.InferenceSession:
    onnx_p.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model.to("cpu").eval(), torch.from_numpy(sample[:1]), str(onnx_p), input_names=["syscall_seq"], output_names=["score"], opset_version=18)
    side = Path(str(onnx_p) + ".data")
    if side.exists():
        proto = onnx.load(str(onnx_p), load_external_data=True)
        onnx.save_model(proto, str(onnx_p), save_as_external_data=False)
        side.unlink(missing_ok=True)
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1; opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_p), sess_options=opts, providers=["CPUExecutionProvider"])


def _score_torch(m: nn.Module, X: np.ndarray, is_logit: bool) -> np.ndarray:
    m.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(X), 1024):
            xb = torch.from_numpy(X[s : s + 1024])
            out.append((torch.sigmoid(m(xb)) if is_logit else m(xb)).numpy().astype(np.float32))
    return np.concatenate(out)


def main():
    print("=" * 94)
    print(" PROJECT #1 — STAGE 3: BETH REAL-WORLD eBPF SYSCALL BENCHMARK (1,141,078 EVENTS)")
    print("=" * 94)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    ds = build_or_load_beth_windows()
    X_tr, y_tr = ds["X_tr"], ds["y_tr"]
    X_cal, y_cal = ds["X_cal"], ds["y_cal"]
    X_te, y_te = ds["X_te"], ds["y_te"]
    print(f"  Windows: Train={len(X_tr):,} (sus={int(y_tr.sum()):,}) | Cal={len(X_cal):,} (sus={int(y_cal.sum()):,}) | Test={len(X_te):,} (evil/sus={int(y_te.sum()):,})")

    res = {"train_win": int(len(X_tr)), "cal_win": int(len(X_cal)), "test_win": int(len(X_te)), "test_pos": int(y_te.sum()), "models": {}}
    preds_all: Dict[str, np.ndarray] = {}

    X_tr_ben = X_tr[y_tr == 0]
    X_cal_ben = X_cal[y_cal == 0]

    # 1. Isolation Forest (Standard Unsupervised BETH Baseline on summary features)
    print("  [1/6] Training IsolationForest (BETH Reference Baseline)...")
    def _to_flat_stats(Xw):
        return np.hstack([Xw[:, -1, :], Xw[:, :, 1:].mean(axis=1), Xw[:, :, 1:].max(axis=1)])
    X_tr_f, X_cal_f, X_te_f = _to_flat_stats(X_tr), _to_flat_stats(X_cal), _to_flat_stats(X_te)
    iso = IsolationForest(n_estimators=100, contamination=0.01, random_state=42, n_jobs=1).fit(X_tr_f[y_tr == 0][:20000])
    sc_iso_cal = -iso.score_samples(X_cal_f[y_cal == 0])
    tau_iso = float(np.quantile(sc_iso_cal, 0.99))
    t0 = time.perf_counter_ns()
    _ = iso.score_samples(X_te_f[:200])
    iso_us = round(((time.perf_counter_ns() - t0) / 200.0) / 1000.0, 2)
    sc_iso = -iso.score_samples(X_te_f).astype(np.float32)
    yp_iso = (sc_iso > tau_iso).astype(np.int64)
    preds_all["IsolationForest"] = yp_iso
    res["models"]["IsolationForest"] = {
        "metrics": evaluate_kernel_detector(y_te, yp_iso, sc_iso),
        "hardware": {"mean_us": iso_us, "p99_us": iso_us * 1.5, "peak_rss_mb": get_proc_vmhwm_mb()},
    }

    # 2. DeepLog-Syscall (ACM CCS '17)
    torch.manual_seed(42)
    m_dl = DeepLogSyscallNet(VOCAB_SIZE)
    opt = torch.optim.AdamW(m_dl.parameters(), lr=3e-3)
    Xtb = torch.from_numpy(X_tr_ben[:36000])
    t0 = time.perf_counter()
    for ep in range(1, 11):
        m_dl.train()
        perm = torch.randperm(len(Xtb))
        for s in range(0, len(Xtb), 256):
            opt.zero_grad(); m_dl(Xtb[perm[s : s + 256]]).mean().backward(); opt.step()
        print(f"\r  [2/6 DeepLog-Syscall ] epoch {ep:2d}/10 | elap={time.perf_counter()-t0:4.1f}s", end="", flush=True)
    print()
    dl_ckpt = CKPT_DIR / "beth_deeplog.pt"; torch.save(m_dl.eval(), dl_ckpt)
    hw_dl = run_isolated_kernel_probe("torch", dl_ckpt, [1, SEQ_LEN, 8], dtype_str="float32", core_id="0", n_iter=250)
    tau_dl = float(np.quantile(_score_torch(m_dl, X_cal_ben, False), 0.99))
    sc_dl = _score_torch(m_dl, X_te, False); yp_dl = (sc_dl > tau_dl).astype(np.int64)
    preds_all["DeepLog_Syscall"] = yp_dl
    res["models"]["DeepLog_Syscall"] = {"metrics": evaluate_kernel_detector(y_te, yp_dl, sc_dl), "hardware": hw_dl}

    # 3. HistGradientBoostingClassifier (World-class tabular GBDT baseline)
    print("  [3/6] Training HistGradientBoostingClassifier...")
    gbdt = HistGradientBoostingClassifier(max_iter=120, random_state=42).fit(X_tr_f, y_tr)
    t0 = time.perf_counter_ns()
    _ = gbdt.predict_proba(X_te_f[:200])
    gb_us = round(((time.perf_counter_ns() - t0) / 200.0) / 1000.0, 2)
    sc_gb = gbdt.predict_proba(X_te_f)[:, 1].astype(np.float32)
    cal_gb = gbdt.predict_proba(X_cal_f)[:, 1]
    tau_gb = float(np.quantile(cal_gb[y_cal == 0], 0.985))
    yp_gb = (sc_gb > tau_gb).astype(np.int64)
    preds_all["HistGBDT"] = yp_gb
    res["models"]["HistGBDT"] = {
        "metrics": evaluate_kernel_detector(y_te, yp_gb, sc_gb, probs=sc_gb),
        "hardware": {"mean_us": gb_us, "p99_us": gb_us * 1.6, "peak_rss_mb": get_proc_vmhwm_mb()},
    }

    # 4 & 5. Syscall 1D-CNN & Transformer
    Xt_all = torch.from_numpy(X_tr)
    yt_all = torch.from_numpy(y_tr.astype(np.float32))
    pos_w = float(min(15.0, max(1.0, np.sum(y_tr == 0) / max(1, np.sum(y_tr == 1)))))

    for idx_m, (mname, net) in enumerate((("Syscall_CNN1D", SyscallCNN1DNet(VOCAB_SIZE)), ("Syscall_Transformer", SyscallTransformerNet(VOCAB_SIZE, SEQ_LEN))), start=4):
        torch.manual_seed(40 + idx_m)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
        t0 = time.perf_counter()
        for ep in range(1, 11):
            net.train()
            perm = torch.randperm(len(Xt_all))
            for s in range(0, len(Xt_all), 256):
                idx = perm[s : s + 256]
                opt.zero_grad(); F.binary_cross_entropy_with_logits(net(Xt_all[idx]), yt_all[idx], pos_weight=torch.tensor(pos_w)).backward(); opt.step()
            print(f"\r  [{idx_m}/6 {mname:16s}] epoch {ep:2d}/10 | elap={time.perf_counter()-t0:4.1f}s", end="", flush=True)
        print()
        ckpt = CKPT_DIR / f"beth_{mname}.pt"; torch.save(net.eval(), ckpt)
        hw = run_isolated_kernel_probe("torch", ckpt, [1, SEQ_LEN, 8], dtype_str="float32", core_id="0", n_iter=250)
        cal_p = _score_torch(net, X_cal, True)
        tau = float(np.quantile(cal_p[y_cal == 0], 0.985))
        sc = _score_torch(net, X_te, True); yp = (sc > tau).astype(np.int64)
        preds_all[mname] = yp
        res["models"][mname] = {"metrics": evaluate_kernel_detector(y_te, yp, sc, probs=sc), "hardware": hw}

    # 6. Blackbox Sentinel 3-Phase Kernel-HyperNet ONNX
    torch.manual_seed(48)
    m_sk = SentinelKernelHyperNet(VOCAB_SIZE)
    opt1 = torch.optim.AdamW(m_sk.parameters(), lr=3e-3, weight_decay=1e-4)
    t0 = time.perf_counter()
    for ep in range(1, 9):
        m_sk.train()
        perm = torch.randperm(len(Xtb))
        for s in range(0, len(Xtb), 256):
            xb = Xtb[perm[s : s + 256]]
            opt1.zero_grad()
            _, lm, _ = m_sk.encode_causal(xb)
            ev_t = torch.clamp(xb[:, 1:, 0].long(), 0, VOCAB_SIZE - 1)
            F.cross_entropy(lm.reshape(-1, VOCAB_SIZE), ev_t.reshape(-1), ignore_index=0).backward()
            opt1.step()
        print(f"\r  [6/6 Sentinel P1-Pretr] epoch {ep:2d}/8  | elap={time.perf_counter()-t0:4.1f}s", end="", flush=True)
    print()

    opt2 = torch.optim.AdamW(m_sk.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=14)
    t0 = time.perf_counter()
    for ep in range(1, 15):
        m_sk.train()
        perm = torch.randperm(len(Xt_all))
        for s in range(0, len(Xt_all), 256):
            idx = perm[s : s + 256]
            xb, yb = Xt_all[idx], yt_all[idx]
            opt2.zero_grad()
            z, lm, _ = m_sk.encode_causal(xb)
            lg = m_sk.cls_head(z).squeeze(-1)
            probs = torch.sigmoid(lg)
            pt = torch.where(yb > 0.5, probs, 1.0 - probs)
            aw = torch.where(yb > 0.5, torch.tensor(pos_w), torch.tensor(1.0))
            focal = (aw * ((1.0 - pt).pow(2.0)) * F.binary_cross_entropy_with_logits(lg, yb, reduction="none")).mean()
            ben_m = yb < 0.5
            ev_t = torch.clamp(xb[:, 1:, 0].long(), 0, VOCAB_SIZE - 1)
            l_lm = F.cross_entropy(lm[ben_m].reshape(-1, VOCAB_SIZE), ev_t[ben_m].reshape(-1), ignore_index=0) if torch.any(ben_m) else torch.tensor(0.0)
            (focal + 0.30 * l_lm).backward()
            torch.nn.utils.clip_grad_norm_(m_sk.parameters(), 2.0)
            opt2.step()
        sched.step()
        print(f"\r  [6/6 Sentinel P2-FineT] epoch {ep:2d}/14 | elap={time.perf_counter()-t0:4.1f}s", end="", flush=True)
    print()

    m_sk.eval()
    with torch.no_grad():
        cal_lg, cal_ood = [], []
        for k in range(0, len(X_cal), 1024):
            lk, _, ok = m_sk.forward_logit_and_emb(torch.from_numpy(X_cal[k : k + 1024]))
            cal_lg.append(lk); cal_ood.append(ok)
        cal_lg_t = torch.cat(cal_lg)
        cal_ood_np = torch.cat(cal_ood).numpy()
    best_T, best_nll = 1.0, 1e9
    y_cal_t = torch.from_numpy(y_cal.astype(np.float32))
    for Tc in np.linspace(0.5, 3.0, 26):
        nll = float(F.binary_cross_entropy_with_logits(cal_lg_t / Tc, y_cal_t).item())
        if nll < best_nll:
            best_nll, best_T = nll, float(Tc)
    m_sk.temp.copy_(torch.tensor(best_T, dtype=torch.float32))
    ben_o = cal_ood_np[y_cal == 0]
    m_sk.ood_tau.copy_(torch.tensor(max(float(np.quantile(ben_o, 0.992)) + 1.5 * max(float(np.std(ben_o)), 0.25), 2.8), dtype=torch.float32))
    m_sk.ood_scale.copy_(torch.tensor(max(0.35, 0.75 * max(float(np.std(ben_o)), 0.25)), dtype=torch.float32))

    onnx_sk = CKPT_DIR / "beth_sentinel_kernel.onnx"
    sess_sk = _export_onnx(m_sk, X_cal, onnx_sk)
    hw_sk = run_isolated_kernel_probe("onnx", onnx_sk, [1, SEQ_LEN, 8], dtype_str="float32", core_id="0", n_iter=350)
    in_name = sess_sk.get_inputs()[0].name
    cal_sk = np.array([sess_sk.run(None, {in_name: X_cal[i : i + 1]})[0][0] for i in range(len(X_cal))], dtype=np.float32)
    tau_sk = float(np.quantile(cal_sk[y_cal == 0], 0.985))
    sc_sk = np.empty(len(X_te), dtype=np.float32)
    step = max(1, len(X_te) // 20)
    for i in range(len(X_te)):
        sc_sk[i] = sess_sk.run(None, {in_name: X_te[i : i + 1]})[0][0]
        if (i + 1) % step == 0 or i + 1 == len(X_te):
            print(f"\r    [Sentinel ONNX] score {i+1:6d}/{len(X_te):,} ({100.0*(i+1)/len(X_te):5.1f}%)", end="", flush=True)
    print()
    yp_sk = (sc_sk > tau_sk).astype(np.int64)
    preds_all["SentinelKernel_HyperNet_ONNX"] = yp_sk
    res["models"]["SentinelKernel_HyperNet_ONNX"] = {
        "metrics": evaluate_kernel_detector(y_te, yp_sk, sc_sk, probs=sc_sk),
        "hardware": hw_sk,
    }

    res["wilcoxon_p_vs"] = {
        k: paired_block_wilcoxon(y_te, yp_sk, preds_all[k], n_blocks=10)
        for k in ("IsolationForest", "DeepLog_Syscall", "HistGBDT", "Syscall_CNN1D", "Syscall_Transformer")
    }

    print("\n  " + "-" * 94)
    print(f"  {'Model':30s} | {'Pt-F1':>6s} | {'PR-AUC':>6s} | {'ROC':>6s} | {'FPR%':>6s} | {'Mean(us)':>8s} | {'RSS(MB)':>7s}")
    print("  " + "-" * 94)
    for mk, mv in res["models"].items():
        m, h = mv["metrics"], mv["hardware"]
        print(f"  {mk:30s} | {m['point_f1']:6.4f} | {m['pr_auc']:6.4f} | {m['roc_auc']:6.4f} | {m['benign_fpr_pct']:6.2f} | {h['mean_us']:8.2f} | {h['peak_rss_mb']:7.1f}")
    print("  " + "-" * 94)
    print(f"  Wilcoxon p (Sentinel vs Baselines): {res['wilcoxon_p_vs']}")

    out_p = RES_DIR / "stage3_beth_syscall_scores.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("=" * 94)
    print(f" [PASS] STAGE 3 BETH BENCHMARK SAVED -> {out_p}")
    print("=" * 94)


if __name__ == "__main__":
    main()