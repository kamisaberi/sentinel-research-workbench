#!/usr/bin/env python3
"""
Project #3 — Stage 4: Real-Time Closed-Loop Surgical Sensor Quarantine & Plant Uptime Benchmark.
Evaluates whether each XAI framework can identify & mask compromised sensors within a strict
10 ms (10,000 us) industrial PLC scan deadline on HAI_23.05_86ch and Industrial_570ch:
  - If explanation latency > 10 ms, the safety PLC misses its scan cycle and triggers Emergency Shutdown (0% uptime).
  - If explanation completes within 10 ms, only the top-K attributed sensors are surgically quarantined
    to clean baseline estimates, restoring safe plant score while maintaining >95% continuous operation.
"""
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict
import numpy as np
import onnxruntime as ort
import torch
from captum.attr import IntegratedGradients, KernelShap
from lime.lime_tabular import LimeTabularExplainer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CACHE_DIR = ROOT / "data" / "xai_cache"
RES_DIR = ROOT / "results"
CKPT_DIR = RES_DIR / "checkpoints"
PLC_BUDGET_US = 10_000.0


def run_quarantine_suite(name: str, npz_name: str, k_quarantine: int, n_ep: int = 30) -> Dict:
    torch.set_num_threads(1)
    d = np.load(CACHE_DIR / npz_name)
    X_tr, y_tr, X_te, y_te = d["X_tr"], d["y_tr"], d["X_te"], d["y_te"]
    M_te = d["M_te"] if "M_te" in d.files else None
    d_in = X_te.shape[1]

    target = torch.load(CKPT_DIR / f"{name}_frozen_target.pt", map_location="cpu", weights_only=False).eval()
    x0 = np.load(CKPT_DIR / f"{name}_baseline_x0.npy").astype(np.float32)
    x0_t = torch.from_numpy(x0.reshape(1, -1))
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1; opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(CKPT_DIR / f"{name}_sentinel_xai.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

    with torch.no_grad():
        scores = target(torch.from_numpy(X_te)).numpy()
    atk_idx = np.where(y_te == 1)[0]
    sel = atk_idx[np.argsort(-scores[atk_idx])[:n_ep]]
    X_atk = X_te[sel].astype(np.float32)
    M_atk = M_te[sel] if M_te is not None else None

    ben_pool = X_tr[y_tr == 0][: min(300, int(np.sum(y_tr == 0)))]
    ks_cap = KernelShap(target)
    ig_cap = IntegratedGradients(target)
    lime_exp = LimeTabularExplainer(ben_pool.astype(np.float64), mode="regression", discretize_continuous=False, random_state=42)

    def _score_np(z):
        with torch.no_grad():
            return target(torch.from_numpy(z.astype(np.float32))).numpy()

    print(f"\n  [QUARANTINE] {name} (D={d_in}, K={k_quarantine}, Budget=10.0 ms, n={n_ep} active attacks)")
    out: Dict = {
        "d_in": d_in,
        "k_quarantine": k_quarantine,
        "Emergency_Full_Shutdown": {
            "mean_us": 0.0, "deadline_miss_pct": 0.0, "plant_uptime_pct": 0.0,
            "risk_drop_pct": 100.0, "gt_sensor_recall_pct": 0.0,
        },
    }

    for mname, mkey in (
        ("Captum_KernelShap", "ks"),
        ("LIME_Tabular", "lime"),
        ("Captum_IntegratedGrad", "ig"),
        ("Sentinel_NeuralShapley_ONNX", "sent"),
    ):
        lats, misses, uptimes, risk_drops, gt_recalls = [], 0, [], [], []
        n_s = 256 if d_in <= 128 else 128
        for i in range(n_ep):
            x = X_atk[i]
            xt = torch.from_numpy(x.reshape(1, -1))
            f_before = float(_score_np(x.reshape(1, -1))[0])
            t0 = time.perf_counter_ns()
            if mkey == "ks":
                phi = ks_cap.attribute(xt, baselines=x0_t, n_samples=n_s).detach().numpy()[0]
            elif mkey == "lime":
                exp = lime_exp.explain_instance(x.astype(np.float64), _score_np, num_features=d_in, num_samples=n_s)
                phi = np.zeros(d_in, dtype=np.float32)
                mp = exp.as_map()
                for fid, w in mp.get(1, next(iter(mp.values()))):
                    if 0 <= fid < d_in:
                        phi[fid] = float(w)
            elif mkey == "ig":
                phi = ig_cap.attribute(xt, baselines=x0_t, n_steps=50).detach().numpy()[0]
            else:
                phi = sess.run(None, {"sensor_vec": x.reshape(1, -1)})[0][0]
            dt_us = (time.perf_counter_ns() - t0) / 1000.0
            lats.append(dt_us)

            top_k = np.argsort(-np.abs(phi))[:k_quarantine]
            if M_atk is not None:
                true_bad = set(np.where(M_atk[i] == 1)[0].tolist())
                gt_recalls.append(len(set(top_k.tolist()) & true_bad) / max(len(true_bad), 1))

            if dt_us > PLC_BUDGET_US:
                misses += 1
                uptimes.append(0.0)  # Forced fail-safe shutdown on PLC scan overrun
                risk_drops.append(0.0)
            else:
                x_q = x.copy()
                x_q[top_k] = x0[top_k]
                f_after = float(_score_np(x_q.reshape(1, -1))[0])
                drop = max(0.0, (f_before - f_after) / max(f_before, 1e-4))
                risk_drops.append(drop * 100.0)
                uptimes.append(100.0 * (d_in - k_quarantine) / d_in)

        out[mname] = {
            "mean_us": round(float(np.mean(lats)), 2),
            "p99_us": round(float(np.percentile(lats, 99)), 2),
            "deadline_miss_pct": round(100.0 * misses / n_ep, 1),
            "plant_uptime_pct": round(float(np.mean(uptimes)), 2),
            "risk_drop_pct": round(float(np.mean(risk_drops)), 2),
            "gt_sensor_recall_pct": round(100.0 * float(np.mean(gt_recalls)), 1) if gt_recalls else -1.0,
        }
        r = out[mname]
        print(f"    {mname:27s} | mean={r['mean_us']:9.1f} us | Miss10ms={r['deadline_miss_pct']:5.1f}% | Uptime={r['plant_uptime_pct']:6.2f}% | RiskDrop={r['risk_drop_pct']:5.1f}%")
    return out


def main():
    print("=" * 94)
    print(" PROJECT #3 — STAGE 4: CLOSED-LOOP SURGICAL SENSOR QUARANTINE & 10 MS PLC UPTIME")
    print("=" * 94)
    res = {
        "HAI_23.05_86ch": run_quarantine_suite("HAI_23.05_86ch", "hai_86ch_xai.npz", k_quarantine=5, n_ep=30),
        "ELECTRON_ASDU_111ch": run_quarantine_suite("ELECTRON_ASDU_111ch", "electron_111ch_xai.npz", k_quarantine=6, n_ep=30),
        "Industrial_570ch": run_quarantine_suite("Industrial_570ch", "industrial_570ch_xai.npz", k_quarantine=10, n_ep=25),
    }
    out_p = RES_DIR / "stage4_surgical_quarantine_scores.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("=" * 94)
    print(f" [PASS] STAGE 4 SURGICAL QUARANTINE SCORES SAVED -> {out_p}")
    print("=" * 94)


if __name__ == "__main__":
    main()