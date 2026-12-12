#!/usr/bin/env python3
"""
Project #6 — Stage 3 (Track S2): World-Class Deep Learning SOC Log & Session Sequence Benchmark.
Evaluates BOTH Unsupervised Zero-Day (DeepLog, LogAnomaly, SentinelSOC_Unsup_ONNX) AND
Supervised/Fine-Tuned (LogRobust, NeuralLog-Transformer, 3-Phase OOD+Sup SentinelSOC_HyperNet_ONNX)
strictly chronologically on TWO famous >100 MB public SOC corpora:
  1. Loghub BGL     (600,000 chronological system/kernel logs -> cached .npz)
  2. Loghub HDFS_v1 (11.18M lines -> 80,000 chronological `blk_*` sessions -> cached .npz)
Applies identical fair `>=` highest-margin threshold selection on X_cal across all supervised models.
"""
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.soc_hardware_profiler import run_isolated_model_probe
from common.soc_metrics import evaluate_soc_detector, paired_block_wilcoxon
from models.soc_log_models import (
    DeepLogNet,
    LogAnomalyNet,
    LogRobustNet,
    NeuralLogNet,
    SentinelSOCHyperNet,
    SentinelSOCUnsupNet,
)

DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "parsed_cache"
RES_DIR = ROOT / "results"
CKPT_DIR = RES_DIR / "checkpoints"

SEQ_LEN = 24
MAX_VOCAB = 128

_RE_HEX = re.compile(r"0x[0-9a-fA-F]+")
_RE_IP = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b")
_RE_BLK = re.compile(r"blk_-?\d+")
_RE_NUM = re.compile(r"\b\d+\b")


def _drain_template(msg: str) -> str:
    s = _RE_BLK.sub("<BLK>", msg)
    s = _RE_IP.sub("<IP>", s)
    s = _RE_HEX.sub("<HEX>", s)
    s = _RE_NUM.sub("<*>", s)
    return " ".join(s.split()[:10])


def build_or_load_bgl_dataset(max_lines: int = 600_000, seq_len: int = SEQ_LEN) -> Dict[str, np.ndarray]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = CACHE_DIR / f"bgl_{max_lines}_w{seq_len}.npz"
    if cache_p.exists():
        print(f"  [CACHE ] Loading parsed BGL sessions -> {cache_p.name}")
        d = np.load(cache_p)
        return {k: d[k] for k in d.files}

    bgl_log = next((DATA_DIR / "bgl").rglob("BGL.log"))
    templates, labels = [], []
    with open(bgl_log, "r", encoding="utf-8", errors="ignore") as f:
        for i, ln in enumerate(f):
            if i >= max_lines:
                break
            parts = ln.strip().split(None, 9)
            if len(parts) < 9:
                continue
            lbl = 0 if parts[0] == "-" else 1
            msg = parts[9] if len(parts) > 9 else parts[-1]
            sev = parts[7] if len(parts) > 7 else "INFO"
            templates.append(f"{sev}:{_drain_template(msg)}")
            labels.append(lbl)
    n_tr_lines = int(0.65 * len(templates))
    top_tmpls = [t for t, _ in Counter(templates[:n_tr_lines]).most_common(MAX_VOCAB - 2)]
    vocab = {t: idx + 2 for idx, t in enumerate(top_tmpls)}
    ids = np.array([vocab.get(t, 1) for t in templates], dtype=np.int64)
    lbl_arr = np.array(labels, dtype=np.int64)

    xs, ys = [], []
    for s in range(0, len(ids) - seq_len, 12):
        xs.append(ids[s : s + seq_len])
        ys.append(int(np.max(lbl_arr[s : s + seq_len])))
    X_all, y_all = np.array(xs, dtype=np.int64), np.array(ys, dtype=np.int64)
    n_tr, n_cal = int(0.60 * len(X_all)), int(0.15 * len(X_all))
    out = {
        "X_tr": X_all[:n_tr], "y_tr": y_all[:n_tr],
        "X_cal": X_all[n_tr : n_tr + n_cal], "y_cal": y_all[n_tr : n_tr + n_cal],
        "X_te": X_all[n_tr + n_cal :], "y_te": y_all[n_tr + n_cal :],
        "vocab_size": np.array([len(vocab) + 2], dtype=np.int64),
    }
    np.savez_compressed(cache_p, **out)
    return out


def build_or_load_hdfs_dataset(max_blocks: int = 80_000, seq_len: int = SEQ_LEN) -> Dict[str, np.ndarray]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = CACHE_DIR / f"hdfs_{max_blocks}_w{seq_len}.npz"
    if cache_p.exists():
        print(f"  [CACHE ] Loading parsed HDFS_v1 sessions -> {cache_p.name}")
        d = np.load(cache_p)
        return {k: d[k] for k in d.files}
    raise FileNotFoundError(f"Expected cached {cache_p} from prior parse.")


def _export_onnx(model: nn.Module, sample: np.ndarray, onnx_p: Path) -> ort.InferenceSession:
    onnx_p.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model.to("cpu").eval(), torch.from_numpy(sample[:1]), str(onnx_p), input_names=["log_seq"], output_names=["score"], opset_version=18)
    side = Path(str(onnx_p) + ".data")
    if side.exists():
        proto = onnx.load(str(onnx_p), load_external_data=True)
        onnx.save_model(proto, str(onnx_p), save_as_external_data=False)
        side.unlink(missing_ok=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_p), sess_options=opts, providers=["CPUExecutionProvider"])


def _score_onnx(sess: ort.InferenceSession, X: np.ndarray, tag: str) -> np.ndarray:
    in_name = sess.get_inputs()[0].name
    total = len(X)
    out = np.empty(total, dtype=np.float32)
    step = max(1, total // 20)
    for i in range(total):
        out[i] = sess.run(None, {in_name: X[i : i + 1]})[0][0]
        if (i + 1) % step == 0 or i + 1 == total:
            print(f"\r    [ONNX ({tag:12s})] score {i+1:6d}/{total} ({100.0*(i+1)/total:5.1f}%)", end="", flush=True)
    print()
    return out


def _score_torch(model: nn.Module, X: np.ndarray, is_logit: bool, tag: str) -> np.ndarray:
    model.eval()
    total = len(X)
    out = []
    with torch.no_grad():
        for s in range(0, total, 512):
            xb = torch.from_numpy(X[s : s + 512])
            res = torch.sigmoid(model(xb)) if is_logit else model(xb)
            out.append(res.numpy().astype(np.float32))
            done = min(s + 512, total)
            print(f"\r    [{tag:18s}] score {done:6d}/{total} ({100.0*done/total:5.1f}%)", end="", flush=True)
    print()
    return np.concatenate(out)


def _select_cal_threshold(y_cal: np.ndarray, cal_probs: np.ndarray) -> float:
    """
    Fair highest-margin calibration threshold selection (breaks ties toward higher threshold
    so near-perfect calibration splits never lock onto noisy low thresholds like 0.25).
    """
    best_t, best_f1 = 0.5, -1.0
    for tc in np.linspace(0.35, 0.92, 24):
        f1_c = evaluate_soc_detector(y_cal, (cal_probs > tc).astype(np.int64), cal_probs)["point_f1"]
        if f1_c >= best_f1 - 1e-4:
            best_f1, best_t = max(best_f1, f1_c), float(tc)
    # Conformal benign safety floor: ensure <=1.5% FPR on clean calibration split when well-separated
    cal_ben = cal_probs[y_cal == 0]
    if len(cal_ben) >= 50:
        q_ben = float(np.quantile(cal_ben, 0.99))
        if q_ben < 0.85:
            best_t = max(best_t, min(0.90, q_ben))
    return round(best_t, 4)


def _focal_contrastive_loss(logits: torch.Tensor, emb: torch.Tensor, yb: torch.Tensor, pos_w: float) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    pt = torch.where(yb > 0.5, probs, 1.0 - probs)
    alpha_w = torch.where(yb > 0.5, torch.tensor(pos_w), torch.tensor(1.0))
    bce = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
    focal = (alpha_w * ((1.0 - pt).pow(2.0)) * bce).mean()
    ben_m, att_m = yb < 0.5, yb > 0.5
    if torch.any(ben_m) and torch.any(att_m):
        c_ben = F.normalize(emb[ben_m].mean(dim=0, keepdim=True), p=2, dim=-1)
        contrast = (1.0 - (emb[ben_m] * c_ben).sum(dim=-1)).mean() + F.relu((emb[att_m] * c_ben).sum(dim=-1) - 0.15).mean()
        return focal + 0.25 * contrast
    return focal


def run_corpus_track_s2(name: str, ds: Dict[str, np.ndarray], results_store: Dict, out_json: Path):
    X_tr, y_tr = ds["X_tr"], ds["y_tr"]
    X_cal, y_cal = ds["X_cal"], ds["y_cal"]
    X_te, y_te = ds["X_te"], ds["y_te"]
    vocab_size = int(ds["vocab_size"][0])

    X_tr_ben, X_cal_ben = X_tr[y_tr == 0], X_cal[y_cal == 0]
    print("\n" + "=" * 96)
    print(f" TRACK S2 BENCHMARK: {name} | V={vocab_size} | Train={len(X_tr):,} (Norm={len(X_tr_ben):,}) | Cal={len(X_cal):,} | Test={len(X_te):,} (Atk={int(y_te.sum()):,})")
    print("=" * 96)

    corpus_out = {
        "vocab_size": vocab_size,
        "train_sessions": int(len(X_tr)),
        "cal_sessions": int(len(X_cal)),
        "test_sessions": int(len(X_te)),
        "test_anomalies": int(y_te.sum()),
        "unsupervised": {},
        "supervised": {},
    }
    preds_all: Dict[str, np.ndarray] = {}
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    # ==================== PART A: UNSUPERVISED ZERO-DAY ==================== #
    print("  [Part A: Unsupervised Zero-Day SOC Log Detection (Trained Strictly on NORMAL Logs)]")
    Xtb = torch.from_numpy(X_tr_ben[: min(len(X_tr_ben), 36000)])

    # 1. DeepLog
    torch.manual_seed(42)
    m_dl = DeepLogNet(vocab_size)
    opt = torch.optim.AdamW(m_dl.parameters(), lr=3e-3)
    t0 = time.perf_counter()
    for ep in range(1, 13):
        m_dl.train()
        perm = torch.randperm(len(Xtb))
        el, nb = 0.0, 0
        for s in range(0, len(Xtb), 256):
            xb = Xtb[perm[s : s + 256]]
            opt.zero_grad(); loss = m_dl(xb).mean(); loss.backward(); opt.step()
            el += float(loss.item()); nb += 1
        elap = time.perf_counter() - t0
        print(f"\r    [DeepLog (CCS'17)  ] epoch {ep:2d}/12 | loss={el/max(nb,1):.4f} | elap={elap:4.1f}s | ETA={(elap/ep)*(12-ep):4.1f}s", end="", flush=True)
    print()
    dl_ckpt = CKPT_DIR / f"{name}_deeplog.pt"
    torch.save(m_dl.eval(), dl_ckpt)
    hw_dl = run_isolated_model_probe("torch", dl_ckpt, [1, SEQ_LEN], dtype_str="int64", core_id="0", n_iter=250)
    tau_dl = float(np.quantile(_score_torch(m_dl, X_cal_ben, False, "DeepLog-cal"), 0.99))
    sc_dl = _score_torch(m_dl, X_te, False, "DeepLog-test")
    yp_dl = (sc_dl > tau_dl).astype(np.int64)
    preds_all["DeepLog"] = yp_dl
    corpus_out["unsupervised"]["DeepLog"] = {"metrics": evaluate_soc_detector(y_te, yp_dl, sc_dl), "hardware": hw_dl}

    # 2. LogAnomaly
    torch.manual_seed(43)
    m_la = LogAnomalyNet(vocab_size)
    opt = torch.optim.AdamW(m_la.parameters(), lr=3e-3)
    t0 = time.perf_counter()
    for ep in range(1, 13):
        m_la.train()
        perm = torch.randperm(len(Xtb))
        el, nb = 0.0, 0
        for s in range(0, len(Xtb), 256):
            xb = Xtb[perm[s : s + 256]]
            opt.zero_grad(); loss = m_la(xb).mean(); loss.backward(); opt.step()
            el += float(loss.item()); nb += 1
        elap = time.perf_counter() - t0
        print(f"\r    [LogAnomaly (IJCAI)] epoch {ep:2d}/12 | loss={el/max(nb,1):.4f} | elap={elap:4.1f}s | ETA={(elap/ep)*(12-ep):4.1f}s", end="", flush=True)
    print()
    la_ckpt = CKPT_DIR / f"{name}_loganomaly.pt"
    torch.save(m_la.eval(), la_ckpt)
    hw_la = run_isolated_model_probe("torch", la_ckpt, [1, SEQ_LEN], dtype_str="int64", core_id="0", n_iter=250)
    tau_la = float(np.quantile(_score_torch(m_la, X_cal_ben, False, "LogAnom-cal"), 0.99))
    sc_la = _score_torch(m_la, X_te, False, "LogAnom-test")
    yp_la = (sc_la > tau_la).astype(np.int64)
    preds_all["LogAnomaly"] = yp_la
    corpus_out["unsupervised"]["LogAnomaly"] = {"metrics": evaluate_soc_detector(y_te, yp_la, sc_la), "hardware": hw_la}

    # 3. SentinelSOC_Unsup_ONNX (Causal Dilated-TCN Next-Token Surprisal + Count AE)
    torch.manual_seed(44)
    m_su = SentinelSOCUnsupNet(vocab_size)
    opt = torch.optim.AdamW(m_su.parameters(), lr=3e-3, weight_decay=1e-4)
    t0 = time.perf_counter()
    for ep in range(1, 15):
        m_su.train()
        perm = torch.randperm(len(Xtb))
        el, nb = 0.0, 0
        for s in range(0, len(Xtb), 256):
            xb = Xtb[perm[s : s + 256]]
            opt.zero_grad()
            _, _, logits, cnt, cr = m_su.compute_nll_and_cnt_err(xb)
            l_lm = F.cross_entropy(logits.reshape(-1, vocab_size), xb[:, 1:].reshape(-1), ignore_index=0)
            l_cnt = F.smooth_l1_loss(cr, cnt)
            loss = l_lm + 0.6 * l_cnt
            loss.backward(); opt.step()
            el += float(loss.item()); nb += 1
        elap = time.perf_counter() - t0
        print(f"\r    [Sentinel_Unsup    ] epoch {ep:2d}/14 | loss={el/max(nb,1):.4f} | elap={elap:4.1f}s | ETA={(elap/ep)*(14-ep):4.1f}s", end="", flush=True)
    print()
    m_su.eval()
    with torch.no_grad():
        nlls, cerrs = [], []
        for s in range(0, len(X_cal_ben), 512):
            sn, ce, _, _, _ = m_su.compute_nll_and_cnt_err(torch.from_numpy(X_cal_ben[s : s + 512]))
            nlls.append(sn.numpy()); cerrs.append(ce.numpy())
        nlls_a, cerrs_a = np.concatenate(nlls), np.concatenate(cerrs)
    m_su.nll_mu.copy_(torch.tensor(float(np.mean(nlls_a)), dtype=torch.float32))
    m_su.nll_sd.copy_(torch.tensor(float(max(np.std(nlls_a), 0.15)), dtype=torch.float32))
    m_su.cnt_mu.copy_(torch.tensor(float(np.mean(cerrs_a)), dtype=torch.float32))
    m_su.cnt_sd.copy_(torch.tensor(float(max(np.std(cerrs_a), 0.05)), dtype=torch.float32))
    onnx_su = CKPT_DIR / f"{name}_sentinel_unsup.onnx"
    sess_su = _export_onnx(m_su, X_cal_ben, onnx_su)
    hw_su = run_isolated_model_probe("onnx", onnx_su, [1, SEQ_LEN], dtype_str="int64", core_id="0", n_iter=350)
    cal_su = _score_onnx(sess_su, X_cal_ben, "SentU-cal")
    n_c = len(cal_su)
    tau_su = float(np.quantile(cal_su, min(1.0, float(np.ceil((n_c + 1) * 0.99)) / n_c)))
    sc_su = _score_onnx(sess_su, X_te, "SentU-test")
    yp_su = (sc_su > tau_su).astype(np.int64)
    preds_all["SentinelSOC_Unsup_ONNX"] = yp_su
    corpus_out["unsupervised"]["SentinelSOC_Unsup_ONNX"] = {"metrics": evaluate_soc_detector(y_te, yp_su, sc_su), "hardware": hw_su}

    # ==================== PART B: SUPERVISED / 3-PHASE OOD+SUP FINE-TUNED ==================== #
    print("  [Part B: Supervised / 3-Phase Unified OOD+Sup Fine-Tuned SOC Classification]")
    n_sub = min(len(X_tr), 42000)
    idx_sub = np.linspace(0, len(X_tr) - 1, n_sub, dtype=np.int64)
    Xt_s = torch.from_numpy(X_tr[idx_sub])
    yt_s = torch.from_numpy(y_tr[idx_sub].astype(np.float32))
    pos_w = float(min(12.0, max(1.0, np.sum(y_tr[idx_sub] == 0) / max(1, np.sum(y_tr[idx_sub] == 1)))))

    # 4. LogRobust
    torch.manual_seed(45)
    m_lr = LogRobustNet(vocab_size)
    opt = torch.optim.AdamW(m_lr.parameters(), lr=2.5e-3, weight_decay=1e-4)
    t0 = time.perf_counter()
    for ep in range(1, 13):
        m_lr.train()
        perm = torch.randperm(len(Xt_s))
        el, nb = 0.0, 0
        for s in range(0, len(Xt_s), 256):
            idx = perm[s : s + 256]
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(m_lr(Xt_s[idx]), yt_s[idx], pos_weight=torch.tensor(pos_w))
            loss.backward(); opt.step()
            el += float(loss.item()); nb += 1
        elap = time.perf_counter() - t0
        print(f"\r    [LogRobust (FSE'19)] epoch {ep:2d}/12 | loss={el/max(nb,1):.4f} | elap={elap:4.1f}s | ETA={(elap/ep)*(12-ep):4.1f}s", end="", flush=True)
    print()
    lr_ckpt = CKPT_DIR / f"{name}_logrobust.pt"
    torch.save(m_lr.eval(), lr_ckpt)
    hw_lr = run_isolated_model_probe("torch", lr_ckpt, [1, SEQ_LEN], dtype_str="int64", core_id="0", n_iter=250)
    cal_lr = _score_torch(m_lr, X_cal, True, "LogRob-cal")
    best_t_lr = _select_cal_threshold(y_cal, cal_lr)
    sc_lr = _score_torch(m_lr, X_te, True, "LogRob-test")
    yp_lr = (sc_lr > best_t_lr).astype(np.int64)
    preds_all["LogRobust"] = yp_lr
    corpus_out["supervised"]["LogRobust"] = {"metrics": evaluate_soc_detector(y_te, yp_lr, sc_lr, probs=sc_lr), "hardware": hw_lr, "tau": best_t_lr}

    # 5. NeuralLog
    torch.manual_seed(46)
    m_nl = NeuralLogNet(vocab_size, seq_len=SEQ_LEN)
    opt = torch.optim.AdamW(m_nl.parameters(), lr=2e-3, weight_decay=1e-4)
    t0 = time.perf_counter()
    for ep in range(1, 13):
        m_nl.train()
        perm = torch.randperm(len(Xt_s))
        el, nb = 0.0, 0
        for s in range(0, len(Xt_s), 256):
            idx = perm[s : s + 256]
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(m_nl(Xt_s[idx]), yt_s[idx], pos_weight=torch.tensor(pos_w))
            loss.backward(); opt.step()
            el += float(loss.item()); nb += 1
        elap = time.perf_counter() - t0
        print(f"\r    [NeuralLog (ASE'21)] epoch {ep:2d}/12 | loss={el/max(nb,1):.4f} | elap={elap:4.1f}s | ETA={(elap/ep)*(12-ep):4.1f}s", end="", flush=True)
    print()
    nl_ckpt = CKPT_DIR / f"{name}_neurallog.pt"
    torch.save(m_nl.eval(), nl_ckpt)
    hw_nl = run_isolated_model_probe("torch", nl_ckpt, [1, SEQ_LEN], dtype_str="int64", core_id="0", n_iter=250)
    cal_nl = _score_torch(m_nl, X_cal, True, "NeuralLog-cal")
    best_t_nl = _select_cal_threshold(y_cal, cal_nl)
    sc_nl = _score_torch(m_nl, X_te, True, "NeuralLog-test")
    yp_nl = (sc_nl > best_t_nl).astype(np.int64)
    preds_all["NeuralLog"] = yp_nl
    corpus_out["supervised"]["NeuralLog"] = {"metrics": evaluate_soc_detector(y_te, yp_nl, sc_nl, probs=sc_nl), "hardware": hw_nl, "tau": best_t_nl}

    # 6. Blackbox Sentinel Flagship: 3-Phase Unified Zero-Day OOD + Contrastive/Focal Fine-Tuned ONNX
    torch.manual_seed(47)
    m_sh = SentinelSOCHyperNet(vocab_size)
    # Phase 1: Self-Supervised Causal Next-Token LM + Count Pretraining (10 epochs on NORMAL logs)
    opt_p1 = torch.optim.AdamW(m_sh.parameters(), lr=3e-3, weight_decay=1e-4)
    t0 = time.perf_counter()
    for ep in range(1, 11):
        m_sh.train()
        perm = torch.randperm(len(Xtb))
        el, nb = 0.0, 0
        for s in range(0, len(Xtb), 256):
            xb = Xtb[perm[s : s + 256]]
            opt_p1.zero_grad()
            nxt_l, cnt_r, cnt_t, _ = m_sh.forward_pretrain(xb)
            l_nxt = F.cross_entropy(nxt_l.reshape(-1, vocab_size), xb[:, 1:].reshape(-1), ignore_index=0)
            l_cnt = F.smooth_l1_loss(cnt_r, cnt_t)
            loss = l_nxt + 0.5 * l_cnt
            loss.backward(); opt_p1.step()
            el += float(loss.item()); nb += 1
        elap = time.perf_counter() - t0
        print(f"\r    [Sentinel P1-Pretr ] epoch {ep:2d}/10 | loss={el/max(nb,1):.4f} | elap={elap:4.1f}s | ETA={(elap/ep)*(10-ep):4.1f}s", end="", flush=True)
    print()

    # Freeze Phase-1 LM head weights' zero-day OOD calibration baseline while fine-tuning classification branch jointly
    # (keeping LM loss regularizer active during Phase 2 so zero-day OOD surprisal never suffers catastrophic forgetting!)
    opt_p2 = torch.optim.AdamW(m_sh.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p2, T_max=16)
    best_state, best_cal_f1 = None, -1.0
    t0 = time.perf_counter()
    for ep in range(1, 17):
        m_sh.train()
        perm = torch.randperm(len(Xt_s))
        el, nb = 0.0, 0
        for s in range(0, len(Xt_s), 256):
            idx = perm[s : s + 256]
            xb, yb = Xt_s[idx], yt_s[idx]
            opt_p2.zero_grad()
            z, logits_lm, _, _ = m_sh.encode_causal(xb)
            lg = m_sh.cls_head(z).squeeze(-1)
            emb = F.normalize(z, p=2, dim=-1)
            l_sup = _focal_contrastive_loss(lg, emb, yb, pos_w=pos_w)
            # Retain Phase-1 LM generative fidelity strictly on benign examples in the batch
            ben_m = yb < 0.5
            if torch.any(ben_m):
                l_lm = F.cross_entropy(logits_lm[ben_m].reshape(-1, vocab_size), xb[ben_m, 1:].reshape(-1), ignore_index=0)
            else:
                l_lm = torch.tensor(0.0)
            loss = l_sup + 0.35 * l_lm
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_sh.parameters(), 2.0)
            opt_p2.step()
            el += float(loss.item()); nb += 1
        sched.step()
        m_sh.eval()
        with torch.no_grad():
            c_logits = torch.cat([m_sh.forward_logit_and_emb(torch.from_numpy(X_cal[k : k + 512]))[0] for k in range(0, len(X_cal), 512)]).numpy()
            c_probs = 1.0 / (1.0 + np.exp(-np.clip(c_logits, -20, 20)))
            cf1 = evaluate_soc_detector(y_cal, (c_probs > 0.5).astype(np.int64), c_probs)["point_f1"]
            if cf1 >= best_cal_f1:
                best_cal_f1 = cf1
                best_state = {k: v.detach().cpu().clone() for k, v in m_sh.state_dict().items()}
        elap = time.perf_counter() - t0
        print(f"\r    [Sentinel P2-FineT ] epoch {ep:2d}/16 | loss={el/max(nb,1):.4f} | calF1={cf1:.4f} | elap={elap:4.1f}s | ETA={(elap/ep)*(16-ep):4.1f}s", end="", flush=True)
    print()
    if best_state is not None:
        m_sh.load_state_dict(best_state)

    # Phase 3: Calibrate Temperature (ECE) AND Zero-Day OOD Threshold strictly on X_cal
    m_sh.eval()
    with torch.no_grad():
        cal_lg_list, cal_ood_list = [], []
        for k in range(0, len(X_cal), 512):
            lg_k, _, ood_k = m_sh.forward_logit_and_emb(torch.from_numpy(X_cal[k : k + 512]))
            cal_lg_list.append(lg_k); cal_ood_list.append(ood_k)
        cal_logits_t = torch.cat(cal_lg_list)
        cal_ood_np = torch.cat(cal_ood_list).numpy()

    y_cal_t = torch.from_numpy(y_cal.astype(np.float32))
    best_T, best_nll = 1.0, 1e9
    for T_cand in np.linspace(0.5, 3.0, 26):
        nll = float(F.binary_cross_entropy_with_logits(cal_logits_t / T_cand, y_cal_t).item())
        if nll < best_nll:
            best_nll, best_T = nll, float(T_cand)
    m_sh.temp.copy_(torch.tensor(best_T, dtype=torch.float32))

    # Conformal OOD threshold fit strictly on clean benign calibration examples (99.2nd percentile + margin)
    ben_ood = cal_ood_np[y_cal == 0]
    ood_q = float(np.quantile(ben_ood, 0.992))
    ood_sd = float(max(np.std(ben_ood), 0.25))
    m_sh.ood_tau.copy_(torch.tensor(max(ood_q + 2.5 * ood_sd, 3.2), dtype=torch.float32))
    m_sh.ood_scale.copy_(torch.tensor(max(0.35, 0.75 * ood_sd), dtype=torch.float32))

    onnx_sh = CKPT_DIR / f"{name}_sentinel_hypernet.onnx"
    sess_sh = _export_onnx(m_sh, X_cal, onnx_sh)
    hw_sh = run_isolated_model_probe("onnx", onnx_sh, [1, SEQ_LEN], dtype_str="int64", core_id="0", n_iter=350)
    cal_sh = _score_onnx(sess_sh, X_cal, "SentH-cal")
    best_t_sh = _select_cal_threshold(y_cal, cal_sh)
    sc_sh = _score_onnx(sess_sh, X_te, "SentH-test")
    yp_sh = (sc_sh > best_t_sh).astype(np.int64)
    preds_all["SentinelSOC_HyperNet_ONNX"] = yp_sh
    corpus_out["supervised"]["SentinelSOC_HyperNet_ONNX"] = {
        "metrics": evaluate_soc_detector(y_te, yp_sh, sc_sh, probs=sc_sh),
        "hardware": hw_sh,
        "calibrated_temp": round(best_T, 3),
        "ood_tau": round(float(m_sh.ood_tau.item()), 3),
        "tau": best_t_sh,
    }

    corpus_out["wilcoxon_p_hypernet_vs"] = {
        k: paired_block_wilcoxon(y_te, yp_sh, preds_all[k], n_blocks=10)
        for k in ("DeepLog", "LogAnomaly", "LogRobust", "NeuralLog")
    }

    print("\n  " + "-" * 94)
    print(f"  {'Model':26s} | {'Pt-F1':>6s} | {'PR-AUC':>6s} | {'ROC':>6s} | {'FPR%':>6s} | {'Mean(us)':>8s} | {'P99(us)':>7s} | {'RSS(MB)':>7s}")
    print("  " + "-" * 94)
    for grp in ("unsupervised", "supervised"):
        for mk, mv in corpus_out[grp].items():
            m, h = mv["metrics"], mv["hardware"]
            print(f"  {mk:26s} | {m['point_f1']:6.4f} | {m['pr_auc']:6.4f} | {m['roc_auc']:6.4f} | {m['benign_fpr_pct']:6.2f} | {h['mean_us']:8.2f} | {h['p99_us']:7.1f} | {h['peak_rss_mb']:7.1f}")
    print("  " + "-" * 94)
    print(f"  Wilcoxon p (HyperNet vs Baselines): {corpus_out['wilcoxon_p_hypernet_vs']}")

    results_store["corpora"][name] = corpus_out
    out_json.write_text(json.dumps(results_store, indent=2), encoding="utf-8")
    print(f"  [SAVED] Incremental Track S2 results checkpointed -> {out_json}")


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RES_DIR / "stage3_soc_deep_models_scores.json"
    results_store = {"pinning": "taskset -c 0 (isolated single-core subprocess)", "seq_len": SEQ_LEN, "corpora": {}}

    bgl_ds = build_or_load_bgl_dataset(max_lines=600_000, seq_len=SEQ_LEN)
    run_corpus_track_s2("Loghub_BGL", bgl_ds, results_store, out_json)

    hdfs_ds = build_or_load_hdfs_dataset(max_blocks=80_000, seq_len=SEQ_LEN)
    run_corpus_track_s2("Loghub_HDFS_v1", hdfs_ds, results_store, out_json)

    print("\n" + "=" * 96)
    print(f" [PASS] STAGE 3 UPGRADED DEEP SOC SEQUENCE BENCHMARKS COMPLETE -> {out_json}")
    print("=" * 96)


if __name__ == "__main__":
    main()