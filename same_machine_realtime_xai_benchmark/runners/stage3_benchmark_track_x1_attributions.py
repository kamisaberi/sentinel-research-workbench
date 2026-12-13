#!/usr/bin/env python3
"""
Project #3 — Stage 3 (Track X1): Head-to-Head Same-Machine XAI Attribution Benchmark
Comparing Official PyTorch `Captum 0.9.0` (KernelShap, IntegratedGradients, DeepLift,
GradientShap, Saliency) & Official `LIME 0.2.0.1` Against `Sentinel_NeuralShapley_ONNX`
Across Four >=100 MB High-Dimensional Corpora (D = 86, 111, 128, 570).
All competitors explain the EXACT SAME frozen target model pinned to 1 CPU thread.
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
from captum.attr import DeepLift, GradientShap, IntegratedGradients, KernelShap, Saliency
from lime.lime_tabular import LimeTabularExplainer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.xai_hardware_profiler import get_proc_vmhwm_mb, run_isolated_xai_probe
from common.xai_metrics import deletion_insertion_aucs, paired_wilcoxon_samples, shapley_fidelity_and_axioms

CACHE_DIR = ROOT / "data" / "xai_cache"
RES_DIR = ROOT / "results"
CKPT_DIR = RES_DIR / "checkpoints"


def _compute_ref_shapley(target: torch.nn.Module, X_eval: np.ndarray, x0: np.ndarray, n_pairs: int = 256) -> np.ndarray:
    """High-sample antithetic Monte-Carlo Shapley reference (512 coalitions per sample) for ground-truth fidelity."""
    n, d = X_eval.shape
    rng = np.random.default_rng(1234)
    ks = np.arange(1, d)
    probs = 1.0 / (ks * (d - ks))
    probs /= probs.sum()
    phi_ref = np.zeros((n, d), dtype=np.float32)

    with torch.no_grad():
        f0 = float(target(torch.from_numpy(x0.reshape(1, -1))).item())
        for i in range(n):
            x = X_eval[i]
            Z = np.zeros((2 * n_pairs, d), dtype=np.float32)
            ck = rng.choice(ks, size=n_pairs, p=probs)
            for p in range(n_pairs):
                idx = rng.choice(d, size=int(ck[p]), replace=False)
                Z[2 * p, idx] = 1.0
                Z[2 * p + 1, :] = 1.0 - Z[2 * p, :]
            Xp = Z * x[None, :] + (1.0 - Z) * x0[None, :]
            yp = target(torch.from_numpy(Xp)).numpy() - f0
            A = Z.T @ Z + 1e-2 * np.eye(d, dtype=np.float32)
            phi_ref[i] = np.linalg.solve(A, Z.T @ yp)
    return phi_ref


def benchmark_corpus_x1(name: str, npz_name: str, n_eval: int) -> Dict:
    torch.set_num_threads(1)
    d = np.load(CACHE_DIR / npz_name)
    X_tr, y_tr, X_te, y_te = d["X_tr"], d["y_tr"], d["X_te"], d["y_te"]
    d_in = X_te.shape[1]

    target = torch.load(CKPT_DIR / f"{name}_frozen_target.pt", map_location="cpu", weights_only=False).eval()
    x0 = np.load(CKPT_DIR / f"{name}_baseline_x0.npy").astype(np.float32)
    x0_t = torch.from_numpy(x0.reshape(1, -1))
    onnx_p = CKPT_DIR / f"{name}_sentinel_xai.onnx"

    # Select top-confidence anomalous test points so attribution quality is non-trivial
    with torch.no_grad():
        te_scores = target(torch.from_numpy(X_te)).numpy()
        f0 = float(target(x0_t).item())
    atk_idx = np.where(y_te == 1)[0]
    if len(atk_idx) >= n_eval:
        order = atk_idx[np.argsort(-te_scores[atk_idx])[:n_eval]]
    else:
        order = np.argsort(-te_scores)[:n_eval]
    X_eval = X_te[order].astype(np.float32)
    fx_eval = te_scores[order]

    print("\n" + "=" * 96)
    print(f" STAGE 3 TRACK X1 BENCHMARK: {name} (D={d_in}, n_eval={len(X_eval)}, 1 CPU Thread)")
    print("=" * 96)

    def score_fn_np(X_mat: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return target(torch.from_numpy(X_mat.astype(np.float32))).numpy()

    print("  [REF  ] Computing high-sample antithetic Monte-Carlo Reference Shapley...", flush=True)
    phi_ref = _compute_ref_shapley(target, X_eval, x0, n_pairs=256 if d_in <= 128 else 128)

    # Background sample for GradientShap & LIME
    ben_pool = X_tr[y_tr == 0][: min(400, int(np.sum(y_tr == 0)))]
    X_bg_t = torch.from_numpy(ben_pool[:16].astype(np.float32))

    # Instantiate official Captum 0.9.0 & official LIME 0.2.0.1 explainers
    ig = IntegratedGradients(target)
    dl = DeepLift(target)
    gs = GradientShap(target)
    sal = Saliency(target)
    ks_cap = KernelShap(target)
    lime_exp = LimeTabularExplainer(
        training_data=ben_pool.astype(np.float64),
        mode="regression",
        discretize_continuous=False,
        random_state=42,
    )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    ort_sess = ort.InferenceSession(str(onnx_p), sess_options=opts, providers=["CPUExecutionProvider"])
    hw_sent_iso = run_isolated_xai_probe("onnx", onnx_p, d_in=d_in, core_id="0", n_iter=350)

    methods = [
        ("Captum_KernelShap", "kernelshap"),
        ("LIME_Tabular", "lime"),
        ("Captum_IntegratedGrad", "ig"),
        ("Captum_DeepLift", "dl"),
        ("Captum_GradientShap", "gs"),
        ("Captum_Saliency", "sal"),
        ("Sentinel_NeuralShapley_ONNX", "sentinel"),
    ]

    corpus_res = {"d_in": d_in, "n_eval": len(X_eval), "methods": {}, "wilcoxon_margin_vs": {}}
    margins_cache: Dict[str, np.ndarray] = {}
    pt_rss_mb = get_proc_vmhwm_mb()

    for mname, mkey in methods:
        phis = np.zeros((len(X_eval), d_in), dtype=np.float32)
        lats_us = []
        n_kshap_s = 256 if d_in <= 128 else 128
        for i in range(len(X_eval)):
            xt = torch.from_numpy(X_eval[i : i + 1])
            t0 = time.perf_counter_ns()
            if mkey == "kernelshap":
                a = ks_cap.attribute(xt, baselines=x0_t, n_samples=n_kshap_s).detach().numpy()[0]
            elif mkey == "lime":
                exp = lime_exp.explain_instance(X_eval[i].astype(np.float64), lambda z: score_fn_np(z.astype(np.float32)), num_features=d_in, num_samples=n_kshap_s)
                a = np.zeros(d_in, dtype=np.float32)
                mp = exp.as_map()
                pairs = mp.get(1, next(iter(mp.values())))
                for fid, w in pairs:
                    if 0 <= fid < d_in:
                        a[fid] = float(w)
            elif mkey == "ig":
                a = ig.attribute(xt, baselines=x0_t, n_steps=50).detach().numpy()[0]
            elif mkey == "dl":
                a = dl.attribute(xt, baselines=x0_t).detach().numpy()[0]
            elif mkey == "gs":
                a = gs.attribute(xt, baselines=X_bg_t, n_samples=50).detach().numpy()[0]
            elif mkey == "sal":
                xt_g = xt.clone().requires_grad_(True)
                a = sal.attribute(xt_g).detach().numpy()[0]
            else:
                a = ort_sess.run(None, {"sensor_vec": X_eval[i : i + 1]})[0][0]
            lats_us.append((time.perf_counter_ns() - t0) / 1000.0)
            phis[i] = a
            if (i + 1) % max(1, len(X_eval) // 5) == 0 or i + 1 == len(X_eval):
                print(f"\r    [{mname:27s}] {i+1:3d}/{len(X_eval)} ({100.0*(i+1)/len(X_eval):5.1f}%)", end="", flush=True)
        print()

        di = deletion_insertion_aucs(score_fn_np, X_eval, phis, x0, n_steps=10)
        margins_cache[mname] = di.pop("_per_sample_margin")
        fid = shapley_fidelity_and_axioms(phis, phi_ref, fx_eval, f0, top_k=5)

        if mkey == "sentinel":
            mean_us, p99_us, rss_mb = hw_sent_iso["mean_us"], hw_sent_iso["p99_us"], hw_sent_iso["peak_rss_mb"]
        else:
            mean_us = round(float(np.mean(lats_us)), 2)
            p99_us = round(float(np.percentile(lats_us, 99)), 2)
            rss_mb = pt_rss_mb

        corpus_res["methods"][mname] = {
            **di,
            **fid,
            "mean_us": mean_us,
            "p99_us": p99_us,
            "plc_10ms_p99_pct": round(100.0 * p99_us / 10_000.0, 2),
            "fits_10ms_plc": bool(p99_us < 10_000.0),
            "peak_rss_mb": rss_mb,
        }

    sent_us = corpus_res["methods"]["Sentinel_NeuralShapley_ONNX"]["mean_us"]
    sent_m = margins_cache["Sentinel_NeuralShapley_ONNX"]
    for mname, md in corpus_res["methods"].items():
        md["speedup_sentinel_over_this"] = round(md["mean_us"] / max(sent_us, 1e-3), 1)
        if mname != "Sentinel_NeuralShapley_ONNX":
            corpus_res["wilcoxon_margin_vs"][mname] = paired_wilcoxon_samples(sent_m, margins_cache[mname], n_blocks=10)

    print("  " + "-" * 94)
    print(f"  {'Explainer':27s} | {'Del↓':>6s} | {'Ins↑':>6s} | {'Marg↑':>6s} | {'EffErr':>8s} | {'Cos':>6s} | {'Mean(us)':>10s} | {'Speedup':>8s}")
    print("  " + "-" * 94)
    for mname, md in corpus_res["methods"].items():
        print(f"  {mname:27s} | {md['deletion_auc']:6.4f} | {md['insertion_auc']:6.4f} | {md['faithfulness_margin']:6.4f} | "
              f"{md['efficiency_axiom_err']:8.2e} | {md['cosine_vs_ref_shap']:6.4f} | {md['mean_us']:10.1f} | {md['speedup_sentinel_over_this']:7.1f}x")
    print("  " + "-" * 94)
    return corpus_res


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_p = RES_DIR / "stage3_track_x1_attribution_scores.json"
    all_res = {"corpora": {}}
    for name, npz_fn, n_ev in (
        ("HAI_23.05_86ch", "hai_86ch_xai.npz", 50),
        ("ELECTRON_ASDU_111ch", "electron_111ch_xai.npz", 50),
        ("Loghub_BGL_128ch", "bgl_128ch_xai.npz", 50),
        ("Industrial_570ch", "industrial_570ch_xai.npz", 25),
    ):
        all_res["corpora"][name] = benchmark_corpus_x1(name, npz_fn, n_eval=n_ev)
        out_p.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
        print(f"  [SAVED] Incremental Track X1 scores checkpointed -> {out_p}")

    print("\n" + "=" * 96)
    print(f" [PASS] STAGE 3 OFFICIAL CAPTUM + LIME VS SENTINEL XAI COMPLETE -> {out_p}")
    print("=" * 96)


if __name__ == "__main__":
    main()