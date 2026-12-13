#!/usr/bin/env python3
"""
Track A Stage 4c — ELECTRON IEC-104 107-Feature APCI/ASDU Protocol-Flow Benchmark:
  Demonstrates the exact quantitative leap when deep L7 IEC-104 ASDU/COT semantics
  (I/S/U-frames, COT=1..20, control vs. monitor Type IDs) complement generic TCP flows.
  Split (Zero IP/Port/Timestamp Leakage, Strict Unseen Substations & Attacker):
    - Train: qtester + iecserver1..4 + attacker1
    - Cal:   iecserver5 + attacker2
    - Test:  100% unseen iecserver6 + iecserver7 + attacker3 (206 NORMAL + 335 c_ci_na_1)
"""
import csv
import json
import math
import sys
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

from common.hardware_profiler import run_isolated_cpu_probe
from common.strict_metrics import strict_pointwise_metrics, roc_and_pr_auc
from models.flow_baselines import (
    FlowMLPNet,
    FlowResNet1D,
    SentinelFlowSupNet,
    SentinelUnsupFlowNet,
    USADFlowNet,
    USADFlowProbeWrapper,
)
from models.kitsune_baseline import KitsuneRunner

ELEC_DIR = ROOT / "data" / "track_a_pcaps" / "electron_iec104"
RES_DIR = ROOT / "results"
CKPT_DIR = RES_DIR / "checkpoints"
DROP_COLS = {"flow id", "protocol", "src ip", "dst ip", "src port", "dst port", "flow start timestamp", "label", ""}


def _safe_float(v: str | None) -> float:
    if v is None:
        return 0.0
    s = v.strip()
    if not s:
        return 0.0
    try:
        x = float(s)
        return x if math.isfinite(x) else 0.0
    except Exception:
        return 0.0


def load_asdu_csv(pattern: str, feature_cols: List[str] | None = None) -> Tuple[List[str], np.ndarray, np.ndarray]:
    path = next(ELEC_DIR.rglob(pattern))
    rows, labels = [], []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        if feature_cols is None:
            feature_cols = [c for c in (reader.fieldnames or []) if c and c.strip().lower() not in DROP_COLS]
        for r in reader:
            lbl = (r.get("Label") or r.get("label") or "").strip().upper()
            if not lbl:
                continue
            rows.append([_safe_float(r.get(c)) for c in feature_cols])
            labels.append(0 if lbl == "NORMAL" else 1)
    X = np.array(rows, dtype=np.float32)
    X = np.sign(X) * np.log1p(np.abs(X))
    return feature_cols, X, np.array(labels, dtype=np.int64)


def export_onnx_1thread(model: nn.Module, sample: np.ndarray, onnx_path: Path) -> ort.InferenceSession:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model.to("cpu").eval(), torch.from_numpy(sample[:1]), str(onnx_path), input_names=["asdu_feat"], output_names=["score"], opset_version=18)
    side = Path(str(onnx_path) + ".data")
    if side.exists():
        proto = onnx.load(str(onnx_path), load_external_data=True)
        onnx.save_model(proto, str(onnx_path), save_as_external_data=False)
        side.unlink(missing_ok=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def score_onnx(sess: ort.InferenceSession, X: np.ndarray) -> np.ndarray:
    in_name = sess.get_inputs()[0].name
    return np.array([sess.run(None, {in_name: X[i : i + 1]})[0][0] for i in range(len(X))], dtype=np.float32)


def eval_m(yt: np.ndarray, yp: np.ndarray, sc: np.ndarray) -> Dict:
    out = strict_pointwise_metrics(yt, yp)
    out.update(roc_and_pr_auc(yt, sc))
    return out


def main():
    print("=" * 92)
    print(" TRACK A STAGE 4C: ELECTRON IEC-104 APCI/ASDU-LAYER FLOW BENCHMARK (UNSEEN RTUs)")
    print("=" * 92)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    score_path = RES_DIR / "track_a_scores.json"
    if not score_path.exists():
        raise FileNotFoundError(f"Missing {score_path}")

    tr_pats = [
        "*c_ci_na_1_qtester*iec104_network_flow_leayer.csv",
        "*c_ci_na_1_iecserver1*iec104_network_flow_leayer.csv",
        "*c_ci_na_1_iecserver2*iec104_network_flow_leayer.csv",
        "*c_ci_na_1_iecserver3*iec104_network_flow_leayer.csv",
        "*c_ci_na_1_iecserver4*iec104_network_flow_leayer.csv",
        "*c_ci_na_1_attacker1*iec104_network_flow_leayer.csv",
    ]
    cal_pats = [
        "*c_ci_na_1_iecserver5*iec104_network_flow_leayer.csv",
        "*c_ci_na_1_attacker2*iec104_network_flow_leayer.csv",
    ]
    te_pats = [
        "*c_ci_na_1_iecserver6*iec104_network_flow_leayer.csv",
        "*c_ci_na_1_iecserver7*iec104_network_flow_leayer.csv",
        "*c_ci_na_1_attacker3*iec104_network_flow_leayer.csv",
    ]

    cols = None
    def _stack(pats):
        nonlocal cols
        xs, ys = [], []
        for pat in pats:
            cols, x, y = load_asdu_csv(pat, cols)
            xs.append(x); ys.append(y)
        return np.vstack(xs), np.concatenate(ys)

    X_tr_raw, y_tr = _stack(tr_pats)
    X_cal_raw, y_cal = _stack(cal_pats)
    X_te_raw, y_te = _stack(te_pats)

    mu = np.mean(X_tr_raw, axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(np.std(X_tr_raw, axis=0, keepdims=True), 1e-3).astype(np.float32)
    X_tr = np.clip((X_tr_raw - mu) / sd, -10.0, 10.0).astype(np.float32)
    X_cal = np.clip((X_cal_raw - mu) / sd, -10.0, 10.0).astype(np.float32)
    X_te = np.clip((X_te_raw - mu) / sd, -10.0, 10.0).astype(np.float32)
    d_in = X_tr.shape[1]

    X_tr_ben, X_cal_ben = X_tr[y_tr == 0], X_cal[y_cal == 0]
    print(f"  ASDU Features={d_in} | Train={len(X_tr)} (Norm={len(X_tr_ben)}) | Cal={len(X_cal)} | Unseen Test={len(X_te)} (Atk={int(y_te.sum())}, Norm={int((y_te == 0).sum())})")

    res: Dict = {
        "n_features": d_in,
        "test_flows": int(len(X_te)),
        "test_attacks": int(y_te.sum()),
        "test_normal": int((y_te == 0).sum()),
        "unsupervised": {},
        "supervised": {},
    }

    # ---------- 1. Unsupervised Zero-Day (NORMAL-only training) ---------- #
    print("  [Regime 1: Unsupervised Zero-Day ASDU Detection]")
    q = d_in // 4
    kit = KitsuneRunner(in_dim=d_in, seed=42)
    kit.model.splits = [(0, q), (q, 2 * q), (2 * q, 3 * q), (3 * q, d_in)]
    kit.model.subs = nn.ModuleList([nn.Sequential(nn.Linear(b - a, 4), nn.Tanh(), nn.Linear(4, b - a)) for a, b in kit.model.splits])
    kit.fit(X_tr_ben, X_cal_ben, epochs=35, batch_size=64, cal_q=0.95, verbose=False)
    k_ckpt = CKPT_DIR / "asdu_kitsune.pt"
    kit.export_cpu_checkpoint(k_ckpt)
    hw_k = run_isolated_cpu_probe("torch", k_ckpt, seq_len=0, n_ch=d_in, core_id="0", n_iter=300)
    yk, sck = kit.predict(X_te, verbose=False)
    res["unsupervised"]["Kitsune_ASDU"] = {"metrics": eval_m(y_te, yk, sck), "hardware": hw_k}

    usad = USADFlowNet(d_in=d_in, z_dim=16)
    o1 = torch.optim.AdamW(list(usad.enc.parameters()) + list(usad.dec1.parameters()), lr=2.5e-3)
    o2 = torch.optim.AdamW(list(usad.enc.parameters()) + list(usad.dec2.parameters()), lr=2.5e-3)
    Xtb = torch.from_numpy(X_tr_ben)
    for ep in range(1, 36):
        usad.train()
        perm = torch.randperm(len(Xtb))
        for s in range(0, len(Xtb), 64):
            xb = Xtb[perm[s : s + 64]]
            xf, w1, _, w3 = usad(xb)
            o1.zero_grad(); ((1.0 / ep) * F.mse_loss(w1, xf) + (1.0 - 1.0 / ep) * F.mse_loss(w3, xf)).backward(); o1.step()
            xf, _, w2, w3 = usad(xb)
            o2.zero_grad(); ((1.0 / ep) * F.mse_loss(w2, xf) - (1.0 - 1.0 / ep) * F.mse_loss(w3, xf)).backward(); o2.step()
    u_wrap = USADFlowProbeWrapper(usad).eval()
    u_ckpt = CKPT_DIR / "asdu_usad.pt"
    torch.save(u_wrap, u_ckpt)
    hw_u = run_isolated_cpu_probe("torch", u_ckpt, seq_len=0, n_ch=d_in, core_id="0", n_iter=300)
    with torch.no_grad():
        tau_u = float(np.quantile(u_wrap(torch.from_numpy(X_cal_ben)).numpy(), 0.95))
        sc_u = u_wrap(torch.from_numpy(X_te)).numpy()
    res["unsupervised"]["USAD_ASDU"] = {"metrics": eval_m(y_te, (sc_u > tau_u).astype(np.int64), sc_u), "hardware": hw_u}

    su = SentinelUnsupFlowNet(d_in=d_in)
    opt_su = torch.optim.AdamW(su.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(40):
        su.train()
        perm = torch.randperm(len(Xtb))
        for s in range(0, len(Xtb), 64):
            xb = Xtb[perm[s : s + 64]]
            opt_su.zero_grad(); F.smooth_l1_loss(su.residuals(xb), torch.zeros_like(xb)).backward(); opt_su.step()
    su.eval()
    with torch.no_grad():
        rmat = su.residuals(torch.from_numpy(X_cal_ben)).numpy()
    su.res_med.copy_(torch.from_numpy(np.median(rmat, axis=0, keepdims=True).astype(np.float32)))
    su.res_iqr.copy_(torch.from_numpy(np.maximum(np.percentile(rmat, 75, axis=0, keepdims=True) - np.percentile(rmat, 25, axis=0, keepdims=True), 0.08).astype(np.float32)))
    onnx_u = CKPT_DIR / "asdu_sentinel_unsup.onnx"
    sess_u = export_onnx_1thread(su, X_cal_ben, onnx_u)
    hw_su = run_isolated_cpu_probe("onnx", onnx_u, seq_len=0, n_ch=d_in, core_id="0", n_iter=350)
    cal_su = score_onnx(sess_u, X_cal_ben)
    tau_su = float(np.quantile(cal_su, min(1.0, float(np.ceil((len(cal_su) + 1) * 0.95)) / len(cal_su))))
    sc_su = score_onnx(sess_u, X_te)
    res["unsupervised"]["Sentinel_Unsup_ASDU_ONNX"] = {"metrics": eval_m(y_te, (sc_su > tau_su).astype(np.int64), sc_su), "hardware": hw_su}

    for k, v in res["unsupervised"].items():
        m, h = v["metrics"], v["hardware"]
        print(f"    [UNSUP] {k:24s} | PtF1={m['point_f1']:.4f} | PR={m['pr_auc']:.4f} | ROC={m['roc_auc']:.4f} | FPR={m['benign_fpr_pct']:5.2f}% | {h['mean_us']:6.2f} us | {h['peak_rss_mb']:5.1f} MB")

    # ---------- 2. Cross-Substation Supervised ASDU Classification ---------- #
    print("  [Regime 2: Cross-Substation Supervised ASDU Classification]")
    Xt_all = torch.from_numpy(X_tr)
    yt_all = torch.from_numpy(y_tr.astype(np.float32))
    pos_w = torch.tensor(float(max(1.0, np.sum(y_tr == 0) / max(1, np.sum(y_tr == 1)))))

    for cname, net, is_onnx in (
        ("MLP_ASDU", FlowMLPNet(d_in), False),
        ("ResNet1D_ASDU", FlowResNet1D(d_in), False),
        ("Sentinel_ASDU_ONNX", SentinelFlowSupNet(d_in), True),
    ):
        torch.manual_seed(42)
        opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-4)
        for _ in range(30):
            net.train()
            perm = torch.randperm(len(Xt_all))
            for s in range(0, len(Xt_all), 64):
                idx = perm[s : s + 64]
                if len(idx) < 2:
                    continue
                xb, yb = Xt_all[idx], yt_all[idx]
                opt.zero_grad()
                if is_onnx:
                    p = torch.clamp(net(xb), 1e-5, 1.0 - 1e-5)
                    w = torch.where(yb > 0.5, pos_w, 1.0)
                    loss = -(w * (yb * torch.log(p) + (1.0 - yb) * torch.log(1.0 - p))).mean()
                else:
                    loss = F.binary_cross_entropy_with_logits(net(xb), yb, pos_weight=pos_w)
                loss.backward(); opt.step()
        net.eval()

        if is_onnx:
            onnx_s = CKPT_DIR / "asdu_sentinel_sup.onnx"
            sess_s = export_onnx_1thread(net, X_cal, onnx_s)
            hw = run_isolated_cpu_probe("onnx", onnx_s, seq_len=0, n_ch=d_in, core_id="0", n_iter=350)
            cal_p = score_onnx(sess_s, X_cal)
            sc = score_onnx(sess_s, X_te)
        else:
            ckpt = CKPT_DIR / f"asdu_{cname}.pt"
            torch.save(net, ckpt)
            hw = run_isolated_cpu_probe("torch", ckpt, seq_len=0, n_ch=d_in, core_id="0", n_iter=300)
            with torch.no_grad():
                cal_p = torch.sigmoid(net(torch.from_numpy(X_cal))).numpy()
                sc = torch.sigmoid(net(torch.from_numpy(X_te))).numpy()

        cal_ben = cal_p[y_cal == 0]
        tau = float(np.quantile(cal_ben, 0.98)) if len(cal_ben) >= 10 else 0.5
        tau = max(0.5, min(0.95, tau))
        m = eval_m(y_te, (sc > tau).astype(np.int64), sc)
        res["supervised"][cname] = {"metrics": m, "hardware": hw, "tau": round(tau, 4)}
        print(f"    [SUP  ] {cname:24s} | PtF1={m['point_f1']:.4f} | PR={m['pr_auc']:.4f} | ROC={m['roc_auc']:.4f} | FPR={m['benign_fpr_pct']:5.2f}% | {hw['mean_us']:6.2f} us | {hw['peak_rss_mb']:5.1f} MB")

    data = json.loads(score_path.read_text(encoding="utf-8"))
    data["corpora"]["ELECTRON_ASDU_107Feat"] = res
    score_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("=" * 92)
    print(f" [PASS] STAGE 4C ASDU-LAYER RESULTS MERGED INTO -> {score_path}")
    print("=" * 92)


if __name__ == "__main__":
    main()