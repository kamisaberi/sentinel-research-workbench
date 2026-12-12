#!/usr/bin/env python3
"""
Track A Stage 4b — ELECTRON IEC-104 77-Feature Behavioral Flow Benchmark:
  Evaluates both Unsupervised Zero-Day Flow Detection (Kitsune-Flow, USAD-Flow, Sentinel-Unsup-ONNX)
  and Cross-Capture Supervised Behavioral Flow Classification (MLP, ResNet1D, Sentinel-Conformal-ONNX)
  using strict unseen-session testing (`qtester + attacker1 + attacker2` -> unseen `attacker3`)
  with zero IP/Port/Flow-ID/Timestamp shortcut features and isolated `taskset -c 0` profiling.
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

from common.hardware_profiler import run_isolated_cpu_probe
from common.strict_metrics import strict_pointwise_metrics, roc_and_pr_auc
from models.kitsune_baseline import KitNETEnsemble, KitsuneRunner

ELEC_DIR = ROOT / "data" / "track_a_pcaps" / "electron_iec104"
RES_DIR = ROOT / "results"
CKPT_DIR = RES_DIR / "checkpoints"
DROP_COLS = {"Flow ID", "Src IP", "Dst IP", "Src Port", "Dst Port", "Timestamp", "Label"}


def load_flow_csv(pattern: str, feature_cols: List[str] | None = None) -> Tuple[List[str], np.ndarray, np.ndarray]:
    path = next(ELEC_DIR.rglob(pattern))
    rows, labels = [], []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        if feature_cols is None:
            feature_cols = [c for c in reader.fieldnames if c not in DROP_COLS]
        for r in reader:
            lbl = (r.get("Label") or "").strip().upper()
            rows.append([float(r[c]) for c in feature_cols])
            labels.append(0 if lbl == "NORMAL" else 1)
    X = np.array(rows, dtype=np.float32)
    X = np.sign(X) * np.log1p(np.abs(X))
    return feature_cols, X, np.array(labels, dtype=np.int64)


def standardize_splits(X_tr: np.ndarray, X_cal: np.ndarray, X_te: np.ndarray):
    mu = np.mean(X_tr, axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(np.std(X_tr, axis=0, keepdims=True), 1e-3).astype(np.float32)
    return (
        np.clip((X_tr - mu) / sd, -10.0, 10.0).astype(np.float32),
        np.clip((X_cal - mu) / sd, -10.0, 10.0).astype(np.float32),
        np.clip((X_te - mu) / sd, -10.0, 10.0).astype(np.float32),
    )


# ==================== Unsupervised Baselines (USAD-Flow & Sentinel-Unsup-ONNX) ==================== #
class USADFlowNet(nn.Module):
    def __init__(self, d_in: int = 77, z_dim: int = 16):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, 48), nn.ReLU(), nn.Linear(48, z_dim))
        self.dec1 = nn.Sequential(nn.Linear(z_dim, 48), nn.ReLU(), nn.Linear(48, d_in))
        self.dec2 = nn.Sequential(nn.Linear(z_dim, 48), nn.ReLU(), nn.Linear(48, d_in))

    def forward(self, x: torch.Tensor):
        z = self.enc(x)
        w1 = self.dec1(z)
        w2 = self.dec2(z)
        w3 = self.dec2(self.enc(w1))
        return x, w1, w2, w3


class USADFlowProbeWrapper(nn.Module):
    def __init__(self, net: USADFlowNet):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor):
        xf, w1, _, w3 = self.net(x)
        return 0.5 * (xf - w1).pow(2).mean(dim=1) + 0.5 * (xf - w3).pow(2).mean(dim=1)


class SentinelUnsupFlowNet(nn.Module):
    def __init__(self, d_in: int = 77):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, 48), nn.LayerNorm(48), nn.GELU(), nn.Linear(48, 12), nn.GELU())
        self.dec = nn.Sequential(nn.Linear(12, 48), nn.GELU(), nn.Linear(48, d_in))
        self.register_buffer("res_med", torch.zeros(1, d_in))
        self.register_buffer("res_iqr", torch.ones(1, d_in))

    def residuals(self, x: torch.Tensor) -> torch.Tensor:
        return torch.abs(x - self.dec(self.enc(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.residuals(x)
        nr = torch.clamp((r - self.res_med) / self.res_iqr, min=0.0, max=35.0)
        topk = torch.topk(nr, k=min(8, x.size(-1)), dim=-1).values.mean(dim=-1)
        return 0.65 * topk + 0.35 * nr.mean(dim=-1)


# ==================== Supervised Baselines (MLP, ResNet1D, Sentinel-Sup-ONNX) ==================== #
class FlowMLPNet(nn.Module):
    def __init__(self, d_in: int = 77):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class FlowResNet1D(nn.Module):
    def __init__(self, d_in: int = 77):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2), nn.GELU(),
            nn.Conv1d(16, 16, kernel_size=5, padding=2), nn.GELU(),
        )
        self.head = nn.Sequential(nn.Linear(16 * d_in, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.unsqueeze(1)).flatten(1)
        return self.head(h).squeeze(-1)


class SentinelFlowSupNet(nn.Module):
    def __init__(self, d_in: int = 77):
        super().__init__()
        self.stem = nn.Linear(d_in, 64)
        self.b1 = nn.Sequential(nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64))
        self.head = nn.Sequential(nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = h + self.b1(h)
        return torch.sigmoid(self.head(h).squeeze(-1))


def export_onnx_1thread(model: nn.Module, sample: np.ndarray, onnx_path: Path) -> ort.InferenceSession:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    m_cpu = model.to("cpu").eval()
    torch.onnx.export(m_cpu, torch.from_numpy(sample[:1]), str(onnx_path), input_names=["flow_feat"], output_names=["score"], opset_version=18)
    side = Path(str(onnx_path) + ".data")
    if side.exists():
        proto = onnx.load(str(onnx_path), load_external_data=True)
        onnx.save_model(proto, str(onnx_path), save_as_external_data=False)
        side.unlink(missing_ok=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def score_onnx_loop(sess: ort.InferenceSession, X: np.ndarray, label: str) -> np.ndarray:
    in_name = sess.get_inputs()[0].name
    total = len(X)
    out = np.empty(total, dtype=np.float32)
    step = max(1, total // 20)
    for i in range(total):
        out[i] = sess.run(None, {in_name: X[i : i + 1]})[0][0]
        if (i + 1) % step == 0 or i + 1 == total:
            print(f"\r    [ONNX_Flow ({label:6s})] score {i + 1:6d}/{total} ({100.0 * (i + 1) / total:5.1f}%)", end="", flush=True)
    print()
    return out


def eval_flow_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> Dict:
    res = strict_pointwise_metrics(y_true, y_pred)
    res.update(roc_and_pr_auc(y_true, scores))
    return res


def run_scenario(name: str, qt_pat: str, a1_pat: str, a2_pat: str, a3_pat: str) -> Dict:
    print("\n" + "=" * 92)
    print(f" STAGE 4B BEHAVIORAL FLOW BENCHMARK: {name} (Unseen Test = attacker3)")
    print("=" * 92)
    cols, X_qt, y_qt = load_flow_csv(qt_pat)
    _, X_a1, y_a1 = load_flow_csv(a1_pat, cols)
    _, X_a2, y_a2 = load_flow_csv(a2_pat, cols)
    _, X_a3, y_a3 = load_flow_csv(a3_pat, cols)
    d_in = len(cols)

    # Strict train/cal from qtester + attacker1 + attacker2; test on 100% unseen attacker3
    X_tr_raw = np.vstack([X_qt, X_a1, X_a2[: int(0.6 * len(X_a2))]])
    y_tr_all = np.concatenate([y_qt, y_a1, y_a2[: int(0.6 * len(X_a2))]])
    X_cal_raw = X_a2[int(0.6 * len(X_a2)) :]
    y_cal_all = y_a2[int(0.6 * len(X_a2)) :]

    X_tr_n, X_cal_n, X_te_n = standardize_splits(X_tr_raw, X_cal_raw, X_a3)
    X_tr_ben = X_tr_n[y_tr_all == 0]
    X_cal_ben = X_cal_n[y_cal_all == 0]
    print(f"  Features={d_in} (IP/Port/TS stripped) | Train={len(X_tr_n)} (Normal={len(X_tr_ben)}) | Cal={len(X_cal_n)} | Test(attacker3)={len(X_te_n)} (Atk={int(y_a3.sum())})")

    out: Dict = {"n_features": d_in, "test_flows": int(len(X_te_n)), "test_attacks": int(y_a3.sum()), "unsupervised": {}, "supervised": {}}

    # ---------- Regime 1: Unsupervised Zero-Day (NORMAL-only training) ---------- #
    print("  [Regime 1: Unsupervised Zero-Day (NORMAL-only)]")
    # 1A. Kitsune-Flow (splits adapted dynamically to 77 dims)
    kit = KitsuneRunner(in_dim=d_in, seed=42)
    kit.model.splits = [(0, 19), (19, 38), (38, 57), (57, d_in)]
    kit.model.subs = nn.ModuleList([nn.Sequential(nn.Linear(b - a, 4), nn.Tanh(), nn.Linear(4, b - a)) for a, b in kit.model.splits])
    kit.fit(X_tr_ben, X_cal_ben, epochs=14, verbose=True)
    kit_ckpt = CKPT_DIR / f"flow_{name}_kitsune.pt"
    kit.export_cpu_checkpoint(kit_ckpt)
    hw_kit = run_isolated_cpu_probe("torch", kit_ckpt, seq_len=0, n_ch=d_in, core_id="0", n_iter=300)
    yk, sck = kit.predict(X_te_n, verbose=True)
    out["unsupervised"]["Kitsune_Flow"] = {"metrics": eval_flow_metrics(y_a3, yk, sck), "hardware": hw_kit}

    # 1B. USAD-Flow
    usad = USADFlowNet(d_in=d_in)
    opt1 = torch.optim.AdamW(list(usad.enc.parameters()) + list(usad.dec1.parameters()), lr=2e-3)
    opt2 = torch.optim.AdamW(list(usad.enc.parameters()) + list(usad.dec2.parameters()), lr=2e-3)
    Xt_ben = torch.from_numpy(X_tr_ben)
    for ep in range(1, 15):
        usad.train()
        perm = torch.randperm(len(Xt_ben))
        for s in range(0, len(Xt_ben), 256):
            xb = Xt_ben[perm[s : s + 256]]
            xf, w1, _, w3 = usad(xb)
            opt1.zero_grad(); ((1.0 / ep) * F.mse_loss(w1, xf) + (1.0 - 1.0 / ep) * F.mse_loss(w3, xf)).backward(); opt1.step()
            xf, _, w2, w3 = usad(xb)
            opt2.zero_grad(); ((1.0 / ep) * F.mse_loss(w2, xf) - (1.0 - 1.0 / ep) * F.mse_loss(w3, xf)).backward(); opt2.step()
        print(f"\r    [USAD_Flow         ] train epoch {ep:2d}/14", end="", flush=True)
    print()
    usad_wrap = USADFlowProbeWrapper(usad).eval()
    usad_ckpt = CKPT_DIR / f"flow_{name}_usad.pt"
    torch.save(usad_wrap, usad_ckpt)
    hw_usad = run_isolated_cpu_probe("torch", usad_ckpt, seq_len=0, n_ch=d_in, core_id="0", n_iter=300)
    with torch.no_grad():
        tau_u = float(np.quantile(usad_wrap(torch.from_numpy(X_cal_ben)).numpy(), 0.99))
        sc_u = usad_wrap(torch.from_numpy(X_te_n)).numpy()
    out["unsupervised"]["USAD_Flow"] = {"metrics": eval_flow_metrics(y_a3, (sc_u > tau_u).astype(np.int64), sc_u), "hardware": hw_usad}

    # 1C. Sentinel Unsupervised Flow ONNX
    s_unsup = SentinelUnsupFlowNet(d_in=d_in)
    opt_su = torch.optim.AdamW(s_unsup.parameters(), lr=2.5e-3, weight_decay=1e-4)
    for ep in range(1, 17):
        s_unsup.train()
        perm = torch.randperm(len(Xt_ben))
        for s in range(0, len(Xt_ben), 256):
            xb = Xt_ben[perm[s : s + 256]]
            opt_su.zero_grad()
            F.smooth_l1_loss(s_unsup.residuals(xb), torch.zeros_like(xb)).backward()
            opt_su.step()
        print(f"\r    [Sentinel_Unsup    ] train epoch {ep:2d}/16", end="", flush=True)
    print()
    s_unsup.eval()
    with torch.no_grad():
        rmat = s_unsup.residuals(torch.from_numpy(X_cal_ben)).numpy()
    med = np.median(rmat, axis=0, keepdims=True).astype(np.float32)
    iqr = np.maximum(np.percentile(rmat, 75, axis=0, keepdims=True) - np.percentile(rmat, 25, axis=0, keepdims=True), 0.08).astype(np.float32)
    s_unsup.res_med.copy_(torch.from_numpy(med))
    s_unsup.res_iqr.copy_(torch.from_numpy(iqr))
    onnx_u = CKPT_DIR / f"flow_{name}_sentinel_unsup.onnx"
    sess_u = export_onnx_1thread(s_unsup, X_cal_ben, onnx_u)
    hw_su = run_isolated_cpu_probe("onnx", onnx_u, seq_len=0, n_ch=d_in, core_id="0", n_iter=350)
    cal_su = score_onnx_loop(sess_u, X_cal_ben, "cal-u")
    tau_su = float(np.quantile(cal_su, min(1.0, float(np.ceil((len(cal_su) + 1) * 0.99)) / len(cal_su))))
    sc_su = score_onnx_loop(sess_u, X_te_n, "tst-u")
    out["unsupervised"]["Sentinel_Unsup_ONNX"] = {"metrics": eval_flow_metrics(y_a3, (sc_su > tau_su).astype(np.int64), sc_su), "hardware": hw_su}

    for k, v in out["unsupervised"].items():
        m, h = v["metrics"], v["hardware"]
        print(f"    [UNSUP] {k:20s} | PtF1={m['point_f1']:.4f} | PR={m['pr_auc']:.4f} | ROC={m['roc_auc']:.4f} | FPR={m['benign_fpr_pct']:5.2f}% | {h['mean_us']:6.2f} us | {h['peak_rss_mb']:5.1f} MB")

    # ---------- Regime 2: Cross-Capture Behavioral Flow Classification ---------- #
    print("  [Regime 2: Cross-Capture Supervised Behavioral Flow (Test = Unseen attacker3)]")
    Xt_all = torch.from_numpy(X_tr_n)
    yt_all = torch.from_numpy(y_tr_all.astype(np.float32))
    pos_w = torch.tensor(float(max(1.0, np.sum(y_tr_all == 0) / max(1, np.sum(y_tr_all == 1)))))

    for cname, net, is_onnx in (
        ("MLP_Flow", FlowMLPNet(d_in), False),
        ("ResNet1D_Flow", FlowResNet1D(d_in), False),
        ("Sentinel_Flow_ONNX", SentinelFlowSupNet(d_in), True),
    ):
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
        for ep in range(1, 13):
            net.train()
            perm = torch.randperm(len(Xt_all))
            for s in range(0, len(Xt_all), 256):
                idx = perm[s : s + 256]
                xb, yb = Xt_all[idx], yt_all[idx]
                opt.zero_grad()
                if is_onnx:
                    p = torch.clamp(net(xb), 1e-5, 1.0 - 1e-5)
                    w = torch.where(yb > 0.5, pos_w, 1.0)
                    loss = -(w * (yb * torch.log(p) + (1.0 - yb) * torch.log(1.0 - p))).mean()
                else:
                    loss = F.binary_cross_entropy_with_logits(net(xb), yb, pos_weight=pos_w)
                loss.backward(); opt.step()
            print(f"\r    [{cname:18s}] train epoch {ep:2d}/12", end="", flush=True)
        print()
        net.eval()

        if is_onnx:
            onnx_s = CKPT_DIR / f"flow_{name}_sentinel_sup.onnx"
            sess_s = export_onnx_1thread(net, X_cal_n, onnx_s)
            hw = run_isolated_cpu_probe("onnx", onnx_s, seq_len=0, n_ch=d_in, core_id="0", n_iter=350)
            cal_p = score_onnx_loop(sess_s, X_cal_n, "cal-s")
            # Split-Conformal threshold bounding benign FPR <= 1.5% on held-out calibration normal flows
            cal_ben_p = cal_p[y_cal_all == 0]
            tau = float(np.quantile(cal_ben_p, 0.985)) if len(cal_ben_p) >= 20 else 0.5
            tau = max(0.5, min(0.95, tau))
            sc = score_onnx_loop(sess_s, X_te_n, "tst-s")
        else:
            ckpt = CKPT_DIR / f"flow_{name}_{cname}.pt"
            torch.save(net, ckpt)
            hw = run_isolated_cpu_probe("torch", ckpt, seq_len=0, n_ch=d_in, core_id="0", n_iter=300)
            with torch.no_grad():
                cal_p = torch.sigmoid(net(torch.from_numpy(X_cal_n))).numpy()
                sc = torch.sigmoid(net(torch.from_numpy(X_te_n))).numpy()
            cal_ben_p = cal_p[y_cal_all == 0]
            tau = float(np.quantile(cal_ben_p, 0.985)) if len(cal_ben_p) >= 20 else 0.5
            tau = max(0.5, min(0.95, tau))

        m = eval_flow_metrics(y_a3, (sc > tau).astype(np.int64), sc)
        out["supervised"][cname] = {"metrics": m, "hardware": hw, "tau": round(tau, 4)}
        print(f"    [SUP  ] {cname:20s} | PtF1={m['point_f1']:.4f} | PR={m['pr_auc']:.4f} | ROC={m['roc_auc']:.4f} | FPR={m['benign_fpr_pct']:5.2f}% | {hw['mean_us']:6.2f} us | {hw['peak_rss_mb']:5.1f} MB")
    return out


def main():
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    score_path = RES_DIR / "track_a_scores.json"
    if not score_path.exists():
        raise FileNotFoundError(f"Run stage4_run_track_a_benchmark.py first; missing {score_path}")

    data = json.loads(score_path.read_text(encoding="utf-8"))
    flow_results = {
        "ELECTRON_c_ci_na_1_Flow": run_scenario(
            "c_ci_na_1",
            "*c_ci_na_1_qtester.pcap_Flow.csv",
            "*c_ci_na_1_attacker1.pcap_Flow.csv",
            "*c_ci_na_1_attacker2.pcap_Flow.csv",
            "*c_ci_na_1_attacker3.pcap_Flow.csv",
        ),
        "ELECTRON_mitm_drop_Flow": run_scenario(
            "mitm_drop",
            "*mitm_drop_qtester.pcap_Flow.csv",
            "*mitm_drop_attacker1.pcap_Flow.csv",
            "*mitm_drop_attacker2.pcap_Flow.csv",
            "*mitm_drop_attacker3.pcap_Flow.csv",
        ),
    }
    data["corpora"]["ELECTRON_Flow_77Feat"] = flow_results
    score_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("\n" + "=" * 92)
    print(f" [PASS] STAGE 4B FLOW BENCHMARKS MERGED INTO -> {score_path}")
    print("=" * 92)


if __name__ == "__main__":
    main()