#!/usr/bin/env python3
"""
Step 3A — Complete Same-Machine Track B Benchmark Suite:
  Evaluates USAD, GDN, TranAD, AnomalyTransformer, Sentinel_Pure_ONNX, and Sentinel_Unified
  across SKAB_Chronological, BATADAL, HAI_23.05_test1, and HAI_23.05_test2 (training HAI models
  once on clean hai-train1 and evaluating both test1 & unseen-regime test2).
  Collects isolated `taskset -c 0` latency percentiles, kernel Peak RSS (`VmHWM`),
  artifact sizes, strict detection metrics, FA/day, TTD, and 10-block paired Wilcoxon p-values.
"""
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Dict
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.corpus_loaders import load_hai_23_05, load_batadal, load_skab, make_corpus_windows
from common.hardware_profiler import run_isolated_cpu_probe
from common.strict_metrics import evaluate_all_metrics, paired_block_wilcoxon
from models.sota_baselines import SOTABaselineRunner
from models.sentinel_unified_detector import SentinelUnifiedDetector

MODEL_DIR = ROOT / "results" / "checkpoints"
RES_DIR = ROOT / "results"
BASELINES = ("USAD", "GDN", "TranAD", "AnomalyTransformer")


def run_corpus_suite(
    suite_name: str,
    Xtr: np.ndarray,
    Xcal: np.ndarray,
    eval_splits: Dict[str, tuple],
    dt_sec: float,
    epochs_base: int,
    epochs_sent: int,
    results_store: Dict,
    out_json: Path,
):
    n_ch = Xtr.shape[2]
    seq_len = Xtr.shape[1]
    print("\n" + "=" * 92)
    print(f" TRACK B BENCHMARK: {suite_name} | Xtr={Xtr.shape} | Xcal={Xcal.shape} | splits={list(eval_splits.keys())}")
    print("=" * 92)

    trained_baselines: Dict[str, SOTABaselineRunner] = {}
    hw_profiles: Dict[str, Dict] = {}

    for bname in BASELINES:
        print(f"  [TRAIN {bname}]...")
        t0 = time.perf_counter()
        runner = SOTABaselineRunner(bname, seq_len=seq_len, n_ch=n_ch, seed=42).fit(Xtr, Xcal, epochs=epochs_base)
        train_sec = round(time.perf_counter() - t0, 2)
        ckpt_p = MODEL_DIR / f"{suite_name}_{bname}.pt"
        runner.export_cpu_checkpoint(ckpt_p)
        hw = run_isolated_cpu_probe("torch", ckpt_p, seq_len=seq_len, n_ch=n_ch, core_id="0", n_iter=200)
        hw["train_sec"] = train_sec
        trained_baselines[bname] = runner
        hw_profiles[bname] = hw
        print(f"    [HW taskset-0] {bname:19s} | mean={hw['mean_us']:7.2f} us | p99={hw['p99_us']:7.2f} us | RSS={hw['peak_rss_mb']:6.2f} MB")

    print("  [TRAIN Sentinel_DualNet + ONNX Export]...")
    t0 = time.perf_counter()
    onnx_p = MODEL_DIR / f"{suite_name}_sentinel.onnx"
    det = SentinelUnifiedDetector(seq_len=seq_len, n_ch=n_ch, dt_sec=dt_sec, seed=42).fit(Xtr, Xcal, onnx_p, epochs=epochs_sent)
    sent_train_sec = round(time.perf_counter() - t0, 2)
    hw_sent = run_isolated_cpu_probe("onnx", onnx_p, seq_len=seq_len, n_ch=n_ch, core_id="0", n_iter=300)
    hw_sent["train_sec"] = sent_train_sec
    hw_profiles["Sentinel_Pure_ONNX"] = hw_sent
    hw_profiles["Sentinel_Unified"] = dict(hw_sent)
    print(f"    [HW taskset-0] Sentinel_ONNX       | mean={hw_sent['mean_us']:7.2f} us | p99={hw_sent['p99_us']:7.2f} us | RSS={hw_sent['peak_rss_mb']:6.2f} MB | size={hw_sent['artifact_kb']:.1f} KB")

    for split_name, (Xte, yte) in eval_splits.items():
        print(f"\n  --- Evaluating {split_name} (windows={len(Xte)}, attack_windows={int(yte.sum())}) ---")
        split_res = {"n_windows": int(len(Xte)), "n_attacks": int(yte.sum()), "n_channels": n_ch, "dt_sec": dt_sec, "models": {}}
        preds_cache: Dict[str, np.ndarray] = {}

        for bname, runner in trained_baselines.items():
            yp, sc = runner.predict(Xte)
            preds_cache[bname] = yp
            m = evaluate_all_metrics(yte, yp, sc, dt_sec=dt_sec)
            split_res["models"][bname] = {"metrics": m, "hardware": hw_profiles[bname]}
            print(f"    {bname:19s} | ptF1={m['point_f1']:.4f} | evF1={m['event_f1']:.4f} | rngF1={m['range_f1_tatbul']:.4f} | PR={m['pr_auc']:.4f} | ROC={m['roc_auc']:.4f} | FA/d={m['false_alarms_per_day']:7.2f} | TTD={m['mean_ttd_sec']:6.1f}s")

        sent_preds = det.predict_both_variants(Xte)
        hw_profiles["Sentinel_Unified"]["cpp_guard_mean_ns"] = det.cpp_plane.mean_native_ns
        for vname, (yp, sc) in sent_preds.items():
            preds_cache[vname] = yp
            m = evaluate_all_metrics(yte, yp, sc, dt_sec=dt_sec)
            split_res["models"][vname] = {"metrics": m, "hardware": hw_profiles[vname]}
            print(f"    {vname:19s} | ptF1={m['point_f1']:.4f} | evF1={m['event_f1']:.4f} | rngF1={m['range_f1_tatbul']:.4f} | PR={m['pr_auc']:.4f} | ROC={m['roc_auc']:.4f} | FA/d={m['false_alarms_per_day']:7.2f} | TTD={m['mean_ttd_sec']:6.1f}s")

        # 10-block paired Wilcoxon p-values comparing Sentinel_Unified against every baseline
        wilcoxon_vs = {}
        yp_ref = preds_cache["Sentinel_Unified"]
        for bname in BASELINES:
            wilcoxon_vs[bname] = paired_block_wilcoxon(yte, yp_ref, preds_cache[bname], n_blocks=10)
        split_res["wilcoxon_p_sentinel_unified_vs"] = wilcoxon_vs

        results_store["corpora"][split_name] = split_res
        out_json.write_text(json.dumps(results_store, indent=2), encoding="utf-8")
        print(f"  [SAVED] Incremental Track B results checkpointed -> {out_json}")


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RES_DIR / "track_b_scores.json"

    results_store = {
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "cpu_count": os.cpu_count(),
            "pinning": "taskset -c 0 (single-core isolated subprocess)",
        },
        "corpora": {},
    }

    # 1. SKAB_Chronological
    sk = load_skab()
    Xtr_sk, Xcal_sk, Xte_sk, yte_sk = make_corpus_windows(sk, seq_len=16, stride_train=1, stride_cal=1)
    run_corpus_suite("SKAB", Xtr_sk, Xcal_sk, {"SKAB_Chronological": (Xte_sk, yte_sk)}, sk.dt_sec, 14, 16, results_store, out_json)

    # 2. BATADAL
    bat = load_batadal()
    Xtr_b, Xcal_b, Xte_b, yte_b = make_corpus_windows(bat, seq_len=16, stride_train=1, stride_cal=1)
    run_corpus_suite("BATADAL", Xtr_b, Xcal_b, {"BATADAL": (Xte_b, yte_b)}, bat.dt_sec, 14, 16, results_store, out_json)

    # 3. HAI 23.05 (train once on hai-train1, evaluate both hai-test1 and unseen-regime hai-test2)
    hai1 = load_hai_23_05("test1")
    hai2 = load_hai_23_05("test2")
    Xtr_h, Xcal_h, Xte_h1, yte_h1 = make_corpus_windows(hai1, seq_len=16, stride_train=4, stride_cal=2)
    _, _, Xte_h2, yte_h2 = make_corpus_windows(hai2, seq_len=16, stride_train=4, stride_cal=2)
    run_corpus_suite(
        "HAI_23.05",
        Xtr_h,
        Xcal_h,
        {"HAI_23.05_test1": (Xte_h1, yte_h1), "HAI_23.05_test2": (Xte_h2, yte_h2)},
        hai1.dt_sec,
        10,
        12,
        results_store,
        out_json,
    )

    print("\n" + "=" * 92)
    print(f" [PASS] ALL TRACK B BENCHMARKS COMPLETE -> {out_json}")
    print("=" * 92)


if __name__ == "__main__":
    main()