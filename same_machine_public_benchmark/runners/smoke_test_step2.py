#!/usr/bin/env python3
"""
Standalone Step 2 Verification Script:
  1. Verifies strict chronological splits & label alignment across SKAB, BATADAL, and HAI 23.05
  2. Runs a fast smoke training/calibration/ONNX-export pass of SentinelUnifiedDetector on SKAB
  3. Verifies isolated `taskset -c 0` latency & Peak RSS (`VmHWM`) probing
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.corpus_loaders import load_hai_23_05, load_batadal, load_skab, make_causal_windows
from common.strict_metrics import evaluate_all_metrics
from common.hardware_profiler import run_isolated_cpu_probe
from models.sentinel_unified_detector import SentinelUnifiedDetector


def main():
    print("=" * 84)
    print(" STEP 2 SMOKE VERIFICATION: CHRONOLOGICAL LOADERS, NATIVE BRIDGE & ONNX PROBE")
    print("=" * 84)

    sk = load_skab()
    bat = load_batadal()
    hai = load_hai_23_05("both")

    for c in (sk, bat, hai):
        print(f"  [CORPUS] {c.name:20s} | train={c.X_train.shape} | cal={c.X_cal.shape} | test={c.X_test.shape}")
        print(f"           meta={c.metadata}")

    Xtr, _ = make_causal_windows(sk.X_train, None, seq_len=16)
    Xcal, _ = make_causal_windows(sk.X_cal, None, seq_len=16)
    Xte, yte = make_causal_windows(sk.X_test, sk.y_test, seq_len=16)

    onnx_tmp = Path("/tmp/sentinel_skab_smoke.onnx")
    det = SentinelUnifiedDetector(seq_len=16, n_ch=Xtr.shape[2]).fit(Xtr, Xcal, onnx_tmp, epochs=8)
    print(f"  [NATIVE] libics_guard.so active = {det.cpp_plane.native_available} | tau_conformal = {det.tau_conformal:.5f}")

    preds = det.predict_both_variants(Xte)
    for variant, (yp, sc) in preds.items():
        metrics = evaluate_all_metrics(yte, yp, sc, dt_sec=sk.dt_sec)
        print(f"  [{variant}] {json.dumps(metrics)}")

    hw = run_isolated_cpu_probe("onnx", onnx_tmp, seq_len=16, n_ch=Xtr.shape[2], core_id="0", n_iter=200)
    print(f"  [TASKSET-0] {json.dumps(hw)}")
    print("=" * 84)


if __name__ == "__main__":
    main()