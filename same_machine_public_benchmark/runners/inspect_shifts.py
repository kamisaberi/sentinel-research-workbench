#!/usr/bin/env python3
"""Read-only inspection of high-shift channels in SKAB and HAI 23.05."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.corpus_loaders import load_hai_23_05, load_skab


def top_shifted(c, top_k: int = 8):
    print(f"\n=== {c.name} (n_ch={len(c.sensor_names)}) ===")
    ben = c.X_test[c.y_test == 0]
    att = c.X_test[c.y_test == 1]
    cal_m = np.mean(c.X_cal, axis=0)
    ben_m = np.mean(ben, axis=0)
    att_m = np.mean(att, axis=0)
    order = np.argsort(-np.maximum(np.abs(cal_m), np.abs(ben_m)))[:top_k]
    for idx in order:
        print(f"  {c.sensor_names[idx]:26s} | train_sd={c.sd[idx]:8.4f} | cal_mu={cal_m[idx]:+6.2f} "
              f"| test_ben_mu={ben_m[idx]:+6.2f} | test_att_mu={att_m[idx]:+6.2f}")


if __name__ == "__main__":
    top_shifted(load_skab(), top_k=8)
    top_shifted(load_hai_23_05("test1"), top_k=10)
    top_shifted(load_hai_23_05("test2"), top_k=10)