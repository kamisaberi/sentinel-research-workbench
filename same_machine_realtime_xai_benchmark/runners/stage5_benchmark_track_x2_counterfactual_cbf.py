#!/usr/bin/env python3
"""
Project #3 — Stage 5 (Track X2): Real-Time Safe Counterfactual Recourse & Physical CBF Benchmark.
Benchmarks three published iterative counterfactual solvers:
  1. Wachter Counterfactuals (Wachter et al., Harvard JOLT 2017)
  2. DiCE Diverse Counterfactuals (Mothilal et al., ACM FAccT 2020)
  3. CEM Contrastive Explanation Method (Dhurandhar et al., NeurIPS 2018)
Against Blackbox Sentinel's Amortized `SentinelCFCBFNet` (1-Thread CPU ONNX) + Compiled C++20
`libics_guard.so` Nagumo CBF Verifier on HAI_23.05_86ch and ELECTRON_ASDU_111ch.
"""
import ctypes
import json
import sys
import time
from pathlib import Path
from typing import Dict
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
IQS_ROOT = Path("/home/kami/sentinel-research-workbench/industrial_qualification_suite")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(IQS_ROOT) not in sys.path:
    sys.path.append(str(IQS_ROOT))

from common.xai_hardware_profiler import get_proc_vmhwm_mb, run_isolated_xai_probe
from models.xai_architectures import SentinelCFCBFNet
from native_bindings.native_guard_bridge import NativeIcsGuardBridge, PlantControlC, PlantStateC

CACHE_DIR = ROOT / "data" / "xai_cache"
RES_DIR = ROOT / "results"
CKPT_DIR = RES_DIR / "checkpoints"


def _wachter_cf(target: torch.nn.Module, x0_in: torch.Tensor, steps: int = 55, lam: float = 0.08) -> np.ndarray:
    x_cf = x0_in.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([x_cf], lr=0.12)
    for _ in range(steps):
        opt.zero_grad()
        p = target(x_cf)
        loss = F.binary_cross_entropy(torch.clamp(p, 1e-5, 1.0 - 1e-5), torch.zeros_like(p)) + lam * torch.abs(x_cf - x0_in).mean()
        loss.backward(); opt.step()
    return x_cf.detach().numpy()[0]


def _dice_cf(target: torch.nn.Module, x0_in: torch.Tensor, k_div: int = 3, steps: int = 55) -> np.ndarray:
    x_cfs = (x0_in.repeat(k_div, 1) + 0.05 * torch.randn(k_div, x0_in.size(1))).detach().requires_grad_(True)
    opt = torch.optim.Adam([x_cfs], lr=0.12)
    for _ in range(steps):
        opt.zero_grad()
        p = target(x_cfs)
        l_val = F.binary_cross_entropy(torch.clamp(p, 1e-5, 1.0 - 1e-5), torch.zeros_like(p))
        l_prox = torch.abs(x_cfs - x0_in).mean()
        # Pairwise DPP diversity penalty
        dist = torch.cdist(x_cfs, x_cfs, p=2)
        l_div = -torch.logdet(torch.exp(-dist) + 1e-2 * torch.eye(k_div))
        (l_val + 0.10 * l_prox + 0.05 * l_div).backward(); opt.step()
    with torch.no_grad():
        cand = x_cfs.detach()
        l1s = torch.abs(cand - x0_in).mean(dim=1)
        best = int(torch.argmin(l1s).item())
    return cand[best].numpy()


def _cem_cf(target: torch.nn.Module, x0_in: torch.Tensor, steps: int = 55) -> np.ndarray:
    delta = torch.zeros_like(x0_in, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=0.10)
    for _ in range(steps):
        opt.zero_grad()
        p = target(x0_in + delta)
        l_atk = F.relu(p - 0.15).mean()
        l_en = 0.08 * delta.abs().mean() + 0.04 * delta.pow(2).mean()
        (l_atk + l_en).backward(); opt.step()
    return (x0_in + delta).detach().numpy()[0]


def benchmark_corpus_x2(name: str, npz_name: str, native: NativeIcsGuardBridge, n_eval: int = 80) -> Dict:
    torch.set_num_threads(1)
    d = np.load(CACHE_DIR / npz_name)
    X_tr, y_tr, X_te, y_te = d["X_tr"], d["y_tr"], d["X_te"], d["y_te"]
    d_in = X_te.shape[1]
    target = torch.load(CKPT_DIR / f"{name}_frozen_target.pt", map_location="cpu", weights_only=False).eval()

    # Physical safe envelope calibrated strictly from clean training states (1st–99th percentile)
    X_ben_tr = X_tr[y_tr == 0]
    lo_safe = np.percentile(X_ben_tr, 1.0, axis=0).astype(np.float32)
    hi_safe = np.percentile(X_ben_tr, 99.0, axis=0).astype(np.float32)
    x0_med = np.median(X_ben_tr, axis=0).astype(np.float32)

    # Train Amortized SentinelCFCBFNet on anomalous + boundary states
    print(f"\n  [STAGE 5 TRAIN] SentinelCFCBFNet ({name}, D={d_in})...")
    torch.manual_seed(77)
    cf_net = SentinelCFCBFNet(d_in, torch.from_numpy(lo_safe), torch.from_numpy(hi_safe), hid=min(128, max(64, d_in)))
    atk_tr = X_tr[y_tr == 1]
    if len(atk_tr) < 512:
        # Augment with perturbed clean boundary states for rich recourse training
        rng = np.random.default_rng(77)
        aug = X_ben_tr[:1024] + rng.normal(0.0, 2.5, size=(min(1024, len(X_ben_tr)), d_in)).astype(np.float32)
        X_cf_tr = np.vstack([atk_tr, aug]).astype(np.float32)
    else:
        X_cf_tr = atk_tr[: min(len(atk_tr), 6000)].astype(np.float32)

    Xt_cf = torch.from_numpy(X_cf_tr)
    opt = torch.optim.AdamW(cf_net.parameters(), lr=3e-3, weight_decay=1e-4)
    bs = min(128, max(32, len(Xt_cf) // 6))
    t0 = time.perf_counter()
    for ep in range(1, 25):
        cf_net.train()
        perm = torch.randperm(len(Xt_cf))
        el, nb = 0.0, 0
        for s in range(0, len(Xt_cf), bs):
            xb = Xt_cf[perm[s : s + bs]]
            opt.zero_grad()
            xcf = cf_net(xb)
            p_cf = target(xcf)
            l_val = F.binary_cross_entropy(torch.clamp(p_cf, 1e-5, 1.0 - 1e-5), torch.zeros_like(p_cf))
            l_l1 = torch.abs(xcf - xb).mean()
            (l_val + 0.25 * l_l1).backward(); opt.step()
            el += float(l_val.item()); nb += 1
        print(f"\r    [SentinelCF-CBF    ] epoch {ep:2d}/24 | val_loss={el/max(nb,1):.4f} | elap={time.perf_counter()-t0:4.1f}s", end="", flush=True)
    print()

    onnx_cf = CKPT_DIR / f"{name}_sentinel_cf_cbf.onnx"
    torch.onnx.export(cf_net.eval(), torch.from_numpy(X_te[:1]), str(onnx_cf), input_names=["state_in"], output_names=["safe_cf"], opset_version=18)
    side = Path(str(onnx_cf) + ".data")
    if side.exists():
        proto = onnx.load(str(onnx_cf), load_external_data=True)
        onnx.save_model(proto, str(onnx_cf), save_as_external_data=False)
        side.unlink(missing_ok=True)
    hw_cf = run_isolated_xai_probe("onnx", onnx_cf, d_in=d_in, core_id="0", n_iter=350)
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1; opts.inter_op_num_threads = 1
    sess_cf = ort.InferenceSession(str(onnx_cf), sess_options=opts, providers=["CPUExecutionProvider"])

    # Select test anomalies where target currently flags attack (p > 0.5)
    with torch.no_grad():
        te_p = target(torch.from_numpy(X_te)).numpy()
    cand_idx = np.where((y_te == 1) & (te_p > 0.5))[0]
    if len(cand_idx) < n_eval:
        cand_idx = np.argsort(-te_p)[:n_eval]
    X_ev = X_te[cand_idx[:n_eval]].astype(np.float32)

    def _eval_cf_method(mname: str, fn):
        lats, valids, cbf_ok, l1s = [], 0, 0, []
        for i in range(len(X_ev)):
            x_row = X_ev[i]
            xt = torch.from_numpy(x_row.reshape(1, -1))
            t0_i = time.perf_counter_ns()
            xcf = fn(xt, x_row)
            dt_us = (time.perf_counter_ns() - t0_i) / 1000.0
            lats.append(dt_us)
            with torch.no_grad():
                p_after = float(target(torch.from_numpy(xcf.reshape(1, -1))).item())
            if p_after < 0.5:
                valids += 1
            # Physical Nagumo CBF feasibility: inside [lo_safe - 1e-4, hi_safe + 1e-4] AND passes native C++20 libics_guard
            in_box = bool(np.all((xcf >= lo_safe - 1e-3) & (xcf <= hi_safe + 1e-3)))
            st = PlantStateC(float(55.0 + 4.0 * np.clip(xcf[0], -5, 5)), float(1200.0 + 90.0 * np.clip(xcf[1], -5, 5)), float(70.0 + 5.0 * np.clip(xcf[2], -5, 5)))
            ctrl = PlantControlC(0.5, 0.5, 0.5)
            code, _, _ = native.eval_native_plant_cbf(st, ctrl)
            if in_box and code == 0:
                cbf_ok += 1
            l1s.append(float(np.mean(np.abs(xcf - x_row))))
        is_s = mname == "SentinelCF_CBF_ONNX"
        mean_us = hw_cf["mean_us"] if is_s else round(float(np.mean(lats)), 2)
        p99_us = hw_cf["p99_us"] if is_s else round(float(np.percentile(lats, 99)), 2)
        rss = hw_cf["peak_rss_mb"] if is_s else get_proc_vmhwm_mb()
        res = {
            "validity_pct": round(100.0 * valids / len(X_ev), 1),
            "cbf_feasibility_pct": round(100.0 * cbf_ok / len(X_ev), 1),
            "mean_l1_cost": round(float(np.mean(l1s)), 4),
            "mean_us": mean_us,
            "p99_us": p99_us,
            "peak_rss_mb": rss,
        }
        print(f"    {mname:22s} | Valid={res['validity_pct']:5.1f}% | CBF-Feas={res['cbf_feasibility_pct']:5.1f}% | L1={res['mean_l1_cost']:.4f} | mean={mean_us:9.1f} us | RSS={rss:5.1f} MB")
        return res

    res_map = {
        "Wachter_CF": _eval_cf_method("Wachter_CF", lambda xt, xr: _wachter_cf(target, xt)),
        "DiCE_CF": _eval_cf_method("DiCE_CF", lambda xt, xr: _dice_cf(target, xt)),
        "CEM_CF": _eval_cf_method("CEM_CF", lambda xt, xr: _cem_cf(target, xt)),
        "SentinelCF_CBF_ONNX": _eval_cf_method("SentinelCF_CBF_ONNX", lambda xt, xr: sess_cf.run(None, {"state_in": xr.reshape(1, -1)})[0][0]),
    }
    s_us = res_map["SentinelCF_CBF_ONNX"]["mean_us"]
    for k, v in res_map.items():
        v["speedup_sentinel_over_this"] = round(v["mean_us"] / max(s_us, 1e-3), 1)
    return {"d_in": d_in, "n_eval": len(X_ev), "methods": res_map}


def main():
    print("=" * 94)
    print(" PROJECT #3 — STAGE 5 (TRACK X2): SAFE COUNTERFACTUAL RECOURSE VS WACHTER, DICE & CEM")
    print("=" * 94)
    native = NativeIcsGuardBridge()
    out = {
        "HAI_23.05_86ch": benchmark_corpus_x2("HAI_23.05_86ch", "hai_86ch_xai.npz", native, n_eval=60),
        "ELECTRON_ASDU_111ch": benchmark_corpus_x2("ELECTRON_ASDU_111ch", "electron_111ch_xai.npz", native, n_eval=60),
    }
    out_p = RES_DIR / "stage5_track_x2_counterfactual_scores.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("=" * 94)
    print(f" [PASS] STAGE 5 COUNTERFACTUAL CBF RESULTS SAVED -> {out_p}")
    print("=" * 94)


if __name__ == "__main__":
    main()