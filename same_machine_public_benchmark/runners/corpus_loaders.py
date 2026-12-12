#!/usr/bin/env python3
"""
Strict Chronological Corpus Loaders (Zero Window-Permutation Leakage) for Track B:
  1. HAI 23.05 (86-channel HIL turbine/boiler/water; handles minute-resolution label-test2 join)
  2. BATADAL   (43-channel water distribution SCADA; cleans leading-space headers & ATT_FLAG)
  3. SKAB      (8-channel physical water-loop runs; strict run-level train/cal/test separation)
All loaders return causal online windows where window label equals the final timestamp y[t].
"""
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass
class ChronologicalCorpus:
    name: str
    dt_sec: float
    sensor_names: List[str]
    X_train: np.ndarray
    X_cal: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    metadata: Dict


def _robust_standardize(X_tr: np.ndarray, X_cal: np.ndarray, X_te: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mu = np.mean(X_tr, axis=0, keepdims=True).astype(np.float32)
    sd = np.std(X_tr, axis=0, keepdims=True).astype(np.float32)
    sd = np.where(sd < 1e-4, 1.0, sd).astype(np.float32)
    X_tr_n = np.clip((X_tr - mu) / sd, -10.0, 10.0).astype(np.float32)
    X_cal_n = np.clip((X_cal - mu) / sd, -10.0, 10.0).astype(np.float32)
    X_te_n = np.clip((X_te - mu) / sd, -10.0, 10.0).astype(np.float32)
    return X_tr_n, X_cal_n, X_te_n, mu.squeeze(0), sd.squeeze(0)


def make_causal_windows(X: np.ndarray, y: np.ndarray | None, seq_len: int = 16, stride: int = 1):
    """
    Creates causal sliding windows W_t = X[t - seq_len + 1 : t + 1] aligned to y[t].
    """
    n = len(X)
    if n < seq_len:
        raise ValueError(f"Sequence length {seq_len} exceeds series length {n}.")
    idx = np.arange(seq_len - 1, n, stride)
    Xw = np.lib.stride_tricks.sliding_window_view(X, window_shape=seq_len, axis=0)
    # sliding_window_view returns (n - seq_len + 1, n_ch, seq_len) -> transpose to (N, seq_len, n_ch)
    Xw = np.transpose(Xw, (0, 2, 1))[::stride].astype(np.float32)
    if y is None:
        return np.ascontiguousarray(Xw), None
    yw = y[idx].astype(np.int64)
    return np.ascontiguousarray(Xw), yw


def _read_hai_features(csv_path: Path, expected_cols: List[str] | None = None) -> Tuple[List[str], List[str], np.ndarray]:
    timestamps: List[str] = []
    rows: List[List[float]] = []
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        ts_idx = 0
        if expected_cols is None:
            feat_idx = [i for i, h in enumerate(header) if h.lower() not in ("timestamp", "time", "attack", "label")]
            feat_names = [header[i] for i in feat_idx]
        else:
            col_map = {h: i for i, h in enumerate(header)}
            feat_idx = [col_map[c] for c in expected_cols]
            feat_names = expected_cols
        for r in reader:
            if len(r) < len(header):
                continue
            timestamps.append(r[ts_idx].strip())
            rows.append([float(r[i]) for i in feat_idx])
    return timestamps, feat_names, np.array(rows, dtype=np.float32)


def _align_hai_labels(timestamps: List[str], label_csv: Path) -> np.ndarray:
    exact_map: Dict[str, int] = {}
    minute_map: Dict[str, int] = {}
    ordered_labels: List[int] = []
    with open(label_csv, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        header = [h.strip().lower() for h in next(reader)]
        ts_col = 0
        lbl_col = len(header) - 1
        for i, h in enumerate(header):
            if "label" in h or "attack" in h:
                lbl_col = i
            if "time" in h:
                ts_col = i
        for r in reader:
            if not r:
                continue
            ts = r[ts_col].strip()
            val = int(float(r[lbl_col].strip()) > 0.5)
            exact_map[ts] = val
            minute_map[ts[:16]] = max(minute_map.get(ts[:16], 0), val)
            ordered_labels.append(val)

    # Check exact 1 Hz timestamp alignment first
    exact_hits = sum(1 for t in timestamps if t in exact_map)
    if exact_hits > 0.9 * len(timestamps):
        return np.array([exact_map.get(t, 0) for t in timestamps], dtype=np.int64)

    # Fallback: minute-resolution timestamp alignment (HAI 23.05 label-test2.csv behavior)
    min_hits = sum(1 for t in timestamps if t[:16] in minute_map)
    if min_hits > 0.9 * len(timestamps):
        return np.array([minute_map.get(t[:16], 0) for t in timestamps], dtype=np.int64)

    # Final positional fallback if lengths match
    if len(ordered_labels) == len(timestamps):
        return np.array(ordered_labels, dtype=np.int64)
    raise RuntimeError(f"Could not align HAI labels in {label_csv.name}: exact_hits={exact_hits}, min_hits={min_hits}")


def load_hai_23_05(test_split: str = "both") -> ChronologicalCorpus:
    d = DATA_DIR / "hai_23_05"
    _, sensor_names, X_tr_full = _read_hai_features(d / "hai-train1.csv")
    split_idx = int(0.80 * len(X_tr_full))
    X_tr = X_tr_full[:split_idx]
    X_cal = X_tr_full[split_idx:]

    ts1, _, X_t1 = _read_hai_features(d / "hai-test1.csv", expected_cols=sensor_names)
    y_t1 = _align_hai_labels(ts1, d / "label-test1.csv")

    ts2, _, X_t2 = _read_hai_features(d / "hai-test2.csv", expected_cols=sensor_names)
    y_t2 = _align_hai_labels(ts2, d / "label-test2.csv")

    if test_split == "test1":
        X_te, y_te = X_t1, y_t1
    elif test_split == "test2":
        X_te, y_te = X_t2, y_t2
    else:
        X_te = np.vstack([X_t1, X_t2]).astype(np.float32)
        y_te = np.concatenate([y_t1, y_t2]).astype(np.int64)

    X_tr_n, X_cal_n, X_te_n, mu, sd = _robust_standardize(X_tr, X_cal, X_te)
    return ChronologicalCorpus(
        name=f"HAI_23.05_{test_split}",
        dt_sec=1.0,
        sensor_names=sensor_names,
        X_train=X_tr_n,
        X_cal=X_cal_n,
        X_test=X_te_n,
        y_test=y_te,
        mu=mu,
        sd=sd,
        metadata={
            "train_rows": len(X_tr_n),
            "cal_rows": len(X_cal_n),
            "test_rows": len(X_te_n),
            "test1_rows": len(X_t1),
            "test2_rows": len(X_t2),
            "attack_rows": int(y_te.sum()),
            "attack_ratio_pct": round(100.0 * float(np.mean(y_te)), 2),
        },
    )


def _read_batadal_csv(csv_path: Path, expected_cols: List[str] | None = None) -> Tuple[List[str], np.ndarray, np.ndarray]:
    rows: List[List[float]] = []
    labels: List[int] = []
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        flag_idx = header.index("ATT_FLAG") if "ATT_FLAG" in header else -1
        if expected_cols is None:
            feat_idx = [i for i, h in enumerate(header) if h.upper() not in ("DATETIME", "ATT_FLAG")]
            feat_names = [header[i] for i in feat_idx]
        else:
            col_map = {h: i for i, h in enumerate(header)}
            feat_idx = [col_map[c] for c in expected_cols]
            feat_names = expected_cols
        for r in reader:
            if len(r) < len(header):
                continue
            rows.append([float(r[i]) for i in feat_idx])
            if flag_idx >= 0:
                val = int(float(r[flag_idx].strip()) > 0)
            else:
                val = 0
            labels.append(val)
    return feat_names, np.array(rows, dtype=np.float32), np.array(labels, dtype=np.int64)


def load_batadal() -> ChronologicalCorpus:
    d = DATA_DIR / "batadal"
    sensor_names, X_tr_full, _ = _read_batadal_csv(d / "BATADAL_dataset03.csv")
    split_idx = int(0.80 * len(X_tr_full))
    X_tr = X_tr_full[:split_idx]
    X_cal = X_tr_full[split_idx:]

    _, X_te, y_te = _read_batadal_csv(d / "BATADAL_dataset04.csv", expected_cols=sensor_names)
    X_tr_n, X_cal_n, X_te_n, mu, sd = _robust_standardize(X_tr, X_cal, X_te)
    return ChronologicalCorpus(
        name="BATADAL",
        dt_sec=3600.0,  # Hourly SCADA sampling
        sensor_names=sensor_names,
        X_train=X_tr_n,
        X_cal=X_cal_n,
        X_test=X_te_n,
        y_test=y_te,
        mu=mu,
        sd=sd,
        metadata={
            "train_rows": len(X_tr_n),
            "cal_rows": len(X_cal_n),
            "test_rows": len(X_te_n),
            "attack_rows": int(y_te.sum()),
            "attack_ratio_pct": round(100.0 * float(np.mean(y_te)), 2),
        },
    )


def load_skab() -> ChronologicalCorpus:
    """
    Strict run-level chronological split across the 8 SKAB water-loop CSVs:
      - Train + Cal: normal samples from Run-0/Run-1 group (first 4 files, clean prefixes)
      - Test: full chronological unseen files (actuator_drift2, rotor_imbalance2, valve1_1, valve2_1)
    """
    d = DATA_DIR / "skab"
    train_files = [
        "skab_actuator_drift1.csv",
        "skab_rotor_imbalance1.csv",
        "skab_valve1_0.csv",
        "skab_valve2_0.csv",
    ]
    test_files = [
        "skab_actuator_drift2.csv",
        "skab_rotor_imbalance2.csv",
        "skab_valve1_1.csv",
        "skab_valve2_1.csv",
    ]

    sensor_names = [
        "Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure",
        "Temperature", "Thermocouple", "Voltage", "VolumeFlowRateRMS",
    ]

    def _read_skab(fn: str):
        rows, lbls = [], []
        with open(d / fn, "r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter=";")
            next(reader, None)
            for r in reader:
                if len(r) >= 10:
                    rows.append([float(v) for v in r[1:9]])
                    lbls.append(int(float(r[9]) > 0.5))
        return np.array(rows, dtype=np.float32), np.array(lbls, dtype=np.int64)

    clean_chunks = []
    for fn in train_files:
        xr, yr = _read_skab(fn)
        clean_chunks.append(xr[yr == 0])
    X_clean_all = np.vstack(clean_chunks).astype(np.float32)
    split_idx = int(0.80 * len(X_clean_all))
    X_tr = X_clean_all[:split_idx]
    X_cal = X_clean_all[split_idx:]

    te_x, te_y = [], []
    for fn in test_files:
        xr, yr = _read_skab(fn)
        te_x.append(xr)
        te_y.append(yr)
    X_te = np.vstack(te_x).astype(np.float32)
    y_te = np.concatenate(te_y).astype(np.int64)

    X_tr_n, X_cal_n, X_te_n, mu, sd = _robust_standardize(X_tr, X_cal, X_te)
    return ChronologicalCorpus(
        name="SKAB_Chronological",
        dt_sec=1.0,
        sensor_names=sensor_names,
        X_train=X_tr_n,
        X_cal=X_cal_n,
        X_test=X_te_n,
        y_test=y_te,
        mu=mu,
        sd=sd,
        metadata={
            "train_rows": len(X_tr_n),
            "cal_rows": len(X_cal_n),
            "test_rows": len(X_te_n),
            "attack_rows": int(y_te.sum()),
            "attack_ratio_pct": round(100.0 * float(np.mean(y_te)), 2),
        },
    )