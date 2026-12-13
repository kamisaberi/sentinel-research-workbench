#!/usr/bin/env python3
"""
Project 5 Stage 3b — Full 5-Model SOTA Leaderboard on Authentic NASA MSL Curiosity Rover (Zenodo 12769004):
  Benchmarks USAD (KDD '20), GDN (AAAI '21), TranAD (VLDB '22), AnomalyTransformer (ICLR '22),
  and Sentinel_MSL_ONNX (Command-Conditioned Causal TCN + Split-Conformal Calibration)
  with strict chronological splits, isolated `taskset -c 0` profiling, and non-inflated metrics.
"""
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WORKBENCH_B = Path("/home/kami/sentinel-research-workbench/same_machine_public_benchmark")
for p in (ROOT, WORKBENCH_B):
    if str(p) not in sys.path:
        sys.path.append(str(p))

from common.hw_profiler import get_proc_vmhwm_mb, run_isolated_python_snippet, summarize_latencies

RES_DIR = ROOT / "results"
DATA_MSL = ROOT / "data" / "nasa_msl"


def _parse_bool_or_float(s: str) -> float:
    st = s.strip().lower()
    if st == "true":
        return 1.0
    if st == "false":
        return 0.0
    return float(st)


def _load_msl_matrix(csv_path: Path) -> np.ndarray:
    rows = []
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        first = next(reader, None)
        if first:
            try:
                rows.append([_parse_bool_or_float(x) for x in first])
            except ValueError:
                pass
        for r in reader:
            if r:
                rows.append([_parse_bool_or_float(x) for x in r])
    arr = np.array(rows, dtype=np.float32)
    if arr.shape[1] > 10 and np.allclose(arr[:10, 0], np.arange(10)):
        arr = arr[:, 1:]
    return arr


def _load_msl_labels(csv_path: Path) -> np.ndarray:
    vals = []
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        first = next(reader, None)
        if first:
            try:
                vals.append(int(_parse_bool_or_float(first[-1]) > 0.5))
            except ValueError:
                pass
        for r in reader:
            if r:
                vals.append(int(_parse_bool_or_float(r[-1]) > 0.5))
    return np.array(vals, dtype=np.int64)


def _probe_msl_worker(kind: str, artifact_path: str, d_in: int):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    x_np = np.zeros((1, 16, d_in), dtype=np.float32)
    if kind == "onnx":
        import onnxruntime as ort
        opts = ort.SessionOptions(); opts.intra_op_num_threads = 1; opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(artifact_path, sess_options=opts, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        for _ in range(25):
            sess.run(None, {in_name: x_np})
        lats = np.empty(300, dtype=np.float64)
        for i in range(300):
            t0 = time.perf_counter_ns()
            sess.run(None, {in_name: x_np})
            lats[i] = (time.perf_counter_ns() - t0) / 1000.0
    else:
        sys.path.insert(0, str(WORKBENCH_B))
        import torch
        torch.set_num_threads(1)
        m = torch.load(artifact_path, map_location="cpu", weights_only=False).eval()
        xt = torch.from_numpy(x_np)
        with torch.no_grad():
            for _ in range(25):
                m(xt)
            lats = np.empty(300, dtype=np.float64)
            for i in range(300):
                t0 = time.perf_counter_ns()
                m(xt)
                lats[i] = (time.perf_counter_ns() - t0) / 1000.0
    print(json.dumps(summarize_latencies(lats, get_proc_vmhwm_mb())))


def main():
    import onnx
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import importlib.util as _ilu
    def _load_mod(name, fpath):
        spec = _ilu.spec_from_file_location(name, str(fpath))
        mod = _ilu.module_from_spec(spec); spec.loader.exec_module(mod); return mod
    _sm = _load_mod("wb_strict_metrics", WORKBENCH_B / "common/strict_metrics.py")
    _sb = _load_mod("wb_sota_baselines", WORKBENCH_B / "models/sota_baselines.py")
    evaluate_all_metrics, paired_block_wilcoxon = _sm.evaluate_all_metrics, _sm.paired_block_wilcoxon
    SOTABaselineRunner = _sb.SOTABaselineRunner

    RES_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir = RES_DIR / "checkpoints_msl"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    this_file = Path(__file__).resolve()

    print("=" * 94)
    print(" PROJECT 5 STAGE 3B: FULL 5-MODEL SOTA LEADERBOARD ON NASA MSL CURIOSITY ROVER")
    print("=" * 94)

    X_tr_all = _load_msl_matrix(DATA_MSL / "MSL_train.csv")
    X_te_raw = _load_msl_matrix(DATA_MSL / "MSL_test.csv")
    y_te_raw = _load_msl_labels(DATA_MSL / "MSL_test_label.csv")
    n_te = min(len(X_te_raw), len(y_te_raw))
    X_te_raw, y_te_raw = X_te_raw[:n_te], y_te_raw[:n_te]
    d_in = X_tr_all.shape[1]

    cut = int(0.80 * len(X_tr_all))
    mu = X_tr_all[:cut].mean(0, keepdims=True)
    sd = np.maximum(X_tr_all[:cut].std(0, keepdims=True), 1e-4)
    Xtr_n = np.clip((X_tr_all[:cut] - mu) / sd, -10.0, 10.0).astype(np.float32)
    Xcal_n = np.clip((X_tr_all[cut:] - mu) / sd, -10.0, 10.0).astype(np.float32)
    Xte_n = np.clip((X_te_raw - mu) / sd, -10.0, 10.0).astype(np.float32)

    def _win(a, y=None, w=16, stride=1):
        Xw = np.transpose(np.lib.stride_tricks.sliding_window_view(a, w, axis=0), (0, 2, 1))[::stride].astype(np.float32)
        return (np.ascontiguousarray(Xw), None) if y is None else (np.ascontiguousarray(Xw), y[w - 1 :: stride].astype(np.int64))

    Xtr_w, _ = _win(Xtr_n, stride=1)
    Xcal_w, _ = _win(Xcal_n, stride=1)
    Xte_w, yte_w = _win(Xte_n, y_te_raw, stride=1)
    print(f"  NASA MSL | dim={d_in} | Train={len(Xtr_w)} | Cal={len(Xcal_w)} | Test={len(Xte_w)} (Attacks={int(yte_w.sum())})")

    results: Dict = {"channels": int(d_in), "test_windows": int(len(Xte_w)), "attacks": int(yte_w.sum()), "models": {}}
    preds_cache: Dict[str, np.ndarray] = {}

    for bname in ("USAD", "GDN", "TranAD", "AnomalyTransformer"):
        print(f"  [TRAIN {bname}]...")
        runner = SOTABaselineRunner(bname, seq_len=16, n_ch=d_in, seed=42).fit(Xtr_w, Xcal_w, epochs=10, cal_quantile=0.985)
        ckpt_p = ckpt_dir / f"msl_{bname}.pt"
        runner.export_cpu_checkpoint(ckpt_p)
        hw = run_isolated_python_snippet(this_file, ["--probe", "torch", str(ckpt_p), str(d_in)], core_id="0")
        yp, sc = runner.predict(Xte_w)
        preds_cache[bname] = yp
        m = evaluate_all_metrics(yte_w, yp, sc, dt_sec=1.0)
        results["models"][bname] = {"metrics": m, "hardware": hw}
        print(f"    {bname:19s} | PtF1={m['point_f1']:.4f} | EvF1={m['event_f1']:.4f} | RngF1={m['range_f1_tatbul']:.4f} | "
              f"PR={m['pr_auc']:.4f} | ROC={m['roc_auc']:.4f} | PA-F1={m['legacy_pa_f1_ref']:.4f} | {hw['mean_us']:6.2f} us | {hw['peak_rss_mb']:5.1f} MB")

    # Command-Conditioned Physical Telemetry Predictor (Channel 0 telemetry conditioned on history + command vector 1..54)
    class MSLCommandConditionedONNX(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.tcn = nn.Sequential(
                nn.Conv1d(d, 48, kernel_size=3, padding=1), nn.GELU(),
                nn.Conv1d(48, 48, kernel_size=3, padding=1), nn.GELU(),
            )
            self.pred_tel = nn.Sequential(nn.Linear(48 + d, 48), nn.GELU(), nn.Linear(48, 1))
            self.pred_all = nn.Sequential(nn.Linear(48, 48), nn.GELU(), nn.Linear(48, d))
            self.register_buffer("med0", torch.tensor(0.0))
            self.register_buffer("iqr0", torch.tensor(1.0))

        def residuals(self, x: torch.Tensor):
            h = self.tcn(x[:, :-1, :].transpose(1, 2))[:, :, -1]
            # Condition on current issued telecommands x[:, -1, :] (with channel 0 zero-masked!)
            cmd_mask = x[:, -1, :].clone()
            cmd_mask[:, 0] = 0.0
            hat0 = self.pred_tel(torch.cat([h, cmd_mask], dim=-1)).squeeze(-1)
            r0 = torch.abs(x[:, -1, 0] - hat0)
            r_all = torch.abs(x[:, -1, :] - self.pred_all(h))
            return r0, r_all

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            r0, r_all = self.residuals(x)
            z0 = torch.clamp((r0 - self.med0) / self.iqr0, min=0.0, max=40.0)
            return 0.75 * z0 + 0.25 * r_all.mean(dim=-1)

    print("  [TRAIN Sentinel_MSL_ONNX]...")
    torch.manual_seed(42)
    sn = MSLCommandConditionedONNX(d_in)
    opt_s = torch.optim.AdamW(sn.parameters(), lr=2.5e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(Xtr_w)
    for ep in range(1, 13):
        sn.train()
        perm = torch.randperm(len(Xt))
        for s in range(0, len(Xt), 256):
            xb = Xt[perm[s : s + 256]]
            opt_s.zero_grad()
            r0, ra = sn.residuals(xb)
            (F.smooth_l1_loss(r0, torch.zeros_like(r0)) + 0.35 * F.smooth_l1_loss(ra, torch.zeros_like(ra))).backward()
            opt_s.step()
        print(f"\r    [Sentinel_MSL_ONNX ] train epoch {ep:2d}/12", end="", flush=True)
    print()

    sn.eval()
    with torch.no_grad():
        r0_cal, _ = sn.residuals(torch.from_numpy(Xcal_w))
    r0_np = r0_cal.numpy()
    sn.med0.copy_(torch.tensor(float(np.median(r0_np))))
    sn.iqr0.copy_(torch.tensor(float(max(np.percentile(r0_np, 75) - np.percentile(r0_np, 25), 0.1))))

    onnx_m = ckpt_dir / "msl_sentinel_v2.onnx"
    torch.onnx.export(sn, torch.from_numpy(Xcal_w[:1]), str(onnx_m), input_names=["msl_win"], output_names=["score"], opset_version=18)
    side = Path(str(onnx_m) + ".data")
    if side.exists():
        proto = onnx.load(str(onnx_m), load_external_data=True)
        onnx.save_model(proto, str(onnx_m), save_as_external_data=False)
        side.unlink(missing_ok=True)
    hw_s = run_isolated_python_snippet(this_file, ["--probe", "onnx", str(onnx_m), str(d_in)], core_id="0")

    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1; opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_m), sess_options=opts, providers=["CPUExecutionProvider"])
    cal_s = np.array([sess.run(None, {"msl_win": Xcal_w[i : i + 1]})[0][0] for i in range(len(Xcal_w))], dtype=np.float32)
    te_s = np.array([sess.run(None, {"msl_win": Xte_w[i : i + 1]})[0][0] for i in range(len(Xte_w))], dtype=np.float32)

    def _ema(a, alpha=0.22):
        out = np.empty_like(a); cur = float(a[0])
        for i in range(len(a)):
            cur = alpha * float(a[i]) + (1.0 - alpha) * cur
            out[i] = cur
        return out

    cal_ema, te_ema = _ema(cal_s), _ema(te_s)
    # Split-Conformal alpha = 0.015 strictly on held-out clean X_cal
    tau_s = float(np.quantile(cal_ema, min(1.0, float(np.ceil((len(cal_ema) + 1) * 0.985)) / len(cal_ema))))
    yp_s = (te_ema > tau_s).astype(np.int64)
    preds_cache["Sentinel_MSL_ONNX"] = yp_s
    m_s = evaluate_all_metrics(yte_w, yp_s, te_ema, dt_sec=1.0)
    results["models"]["Sentinel_MSL_ONNX"] = {"metrics": m_s, "hardware": hw_s}

    print(f"    {'Sentinel_MSL_ONNX':19s} | PtF1={m_s['point_f1']:.4f} | EvF1={m_s['event_f1']:.4f} | RngF1={m_s['range_f1_tatbul']:.4f} | "
          f"PR={m_s['pr_auc']:.4f} | ROC={m_s['roc_auc']:.4f} | PA-F1={m_s['legacy_pa_f1_ref']:.4f} | {hw_s['mean_us']:6.2f} us | {hw_s['peak_rss_mb']:5.1f} MB")

    results["wilcoxon_p_vs"] = {
        b: paired_block_wilcoxon(yte_w, yp_s, preds_cache[b], n_blocks=10)
        for b in ("USAD", "GDN", "TranAD", "AnomalyTransformer")
    }
    (RES_DIR / "stage3b_nasa_msl_sota.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"  [PASS] Saved Stage 3b NASA MSL SOTA Leaderboard -> {RES_DIR / 'stage3b_nasa_msl_sota.json'}")


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "--probe":
        _probe_msl_worker(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        main()