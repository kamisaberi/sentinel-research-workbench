#!/usr/bin/env python3
"""
Blackbox Sentinel Two-Plane Unified Detector for Public CPS Benchmarks:
  - Plane 1 (Nanosecond Deterministic C++20 Guard):
      Binds compiled `/home/kami/ics-guard/build/libics_guard.so` + `libics_guard_c_bridge.so`
      via ctypes (`bridge_eval_plant_cbf`) alongside train-calibrated physical envelope &
      slew-rate invariants for instantaneous 0-step physical boundary interception.
  - Plane 2 (Single-Threaded CPU ONNX Conformal Physics Predictor `xInfer`):
      Causal dilated multi-scale 1D-TCN forecasting x_t from history + bottleneck residual
      autoencoder, exported to ONNX (`intra_op_num_threads=1`) and calibrated strictly on
      held-out X_cal via Split-Conformal EMA persistence scoring.
"""
import ctypes
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

LIB_ICS_GUARD = Path("/home/kami/ics-guard/build/libics_guard.so")
LIB_BRIDGE = Path("/home/kami/sentinel-research-workbench/industrial_qualification_suite/native_bindings/libics_guard_c_bridge.so")


class PlantStateC(ctypes.Structure):
    _fields_ = [("temperature", ctypes.c_double), ("vibration", ctypes.c_double), ("pressure", ctypes.c_double)]


class PlantControlC(ctypes.Structure):
    _fields_ = [("heater_power", ctypes.c_double), ("pump_speed", ctypes.c_double), ("valve_opening", ctypes.c_double)]


class NativeCppSafetyPlane:
    """Direct ctypes binding to compiled C++20 `libics_guard.so` + calibrated envelope/slew checks."""
    def __init__(self):
        self.native_available = LIB_ICS_GUARD.exists() and LIB_BRIDGE.exists()
        self.lib_core = None
        self.lib_br = None
        if self.native_available:
            self.lib_core = ctypes.CDLL(str(LIB_ICS_GUARD))
            self.lib_br = ctypes.CDLL(str(LIB_BRIDGE))
            self.lib_br.bridge_eval_plant_cbf.argtypes = [
                ctypes.POINTER(PlantStateC), ctypes.POINTER(PlantControlC),
                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ]
            self.lib_br.bridge_eval_plant_cbf.restype = ctypes.c_uint8

        self.lo_env = None
        self.hi_env = None
        self.slew_lim = None
        self.top3_idx = None

    def calibrate_bounds(self, X_tr_win: np.ndarray, X_cal_win: np.ndarray):
        """Fits physical min/max envelopes & max step-slew strictly on clean train+cal samples."""
        clean_pts = np.vstack([X_tr_win[:, -1, :], X_cal_win[:, -1, :]])
        q_lo = np.percentile(clean_pts, 0.01, axis=0)
        q_hi = np.percentile(clean_pts, 99.99, axis=0)
        span = np.maximum(q_hi - q_lo, 0.5)
        self.lo_env = q_lo - 0.35 * span
        self.hi_env = q_hi + 0.35 * span

        diffs = np.abs(X_cal_win[:, -1, :] - X_cal_win[:, -2, :])
        self.slew_lim = np.maximum(np.percentile(diffs, 99.95, axis=0) * 1.65, 1.5)
        # Identify 3 highest-energy physical channels for C++20 PlantStateC mapping
        var = np.var(clean_pts, axis=0)
        self.top3_idx = np.argsort(-var)[: min(3, clean_pts.shape[1])]

    def evaluate_batch(self, X_win: np.ndarray) -> np.ndarray:
        x_last = X_win[:, -1, :]
        x_prev = X_win[:, -2, :]
        env_breach = np.any((x_last < self.lo_env) | (x_last > self.hi_env), axis=1)
        slew_breach = np.any(np.abs(x_last - x_prev) > self.slew_lim, axis=1)
        native_breach = np.zeros(len(X_win), dtype=bool)
        if self.native_available:
            i0 = int(self.top3_idx[0])
            i1 = int(self.top3_idx[1 % len(self.top3_idx)])
            i2 = int(self.top3_idx[2 % len(self.top3_idx)])
            # Map standardized state into positive C++20 CBF safety envelope (<120, <2800, <150)
            for k in range(len(X_win)):
                st = PlantStateC(
                    float(45.0 + 6.0 * x_last[k, i0]),
                    float(1200.0 + 140.0 * x_last[k, i1]),
                    float(65.0 + 7.5 * x_last[k, i2]),
                )
                ctrl = PlantControlC(0.5, 0.5, 0.5)
                code = int(self.lib_br.bridge_eval_plant_cbf(ctypes.byref(st), ctypes.byref(ctrl), 120.0, 2800.0, 150.0, 0.5))
                if code != 0:
                    native_breach[k] = True
        return (env_breach | slew_breach | native_breach).astype(np.int64)


class SentinelCausalPhysicsNet(nn.Module):
    """
    Lightweight causal multi-scale dilated 1D-TCN predictor + gated residual fusion.
    Outputs scalar predictive+structural nonconformity score per window for deterministic ONNX export.
    """
    def __init__(self, seq_len: int, n_ch: int, hid: int = 64):
        super().__init__()
        self.n_ch = n_ch
        self.tcn1 = nn.Conv1d(n_ch, hid, kernel_size=3, padding=0)
        self.tcn2 = nn.Conv1d(hid, hid, kernel_size=3, dilation=2, padding=0)
        self.fc_pred = nn.Sequential(nn.Linear(hid + n_ch, hid), nn.GELU(), nn.Linear(hid, n_ch))
        self.ae_enc = nn.Sequential(nn.Linear(n_ch, max(12, n_ch // 3)), nn.GELU())
        self.ae_dec = nn.Sequential(nn.Linear(max(12, n_ch // 3), n_ch))

    def forward_components(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Causal history x[:, :-1, :] -> predict x[:, -1, :]
        x_hist = x[:, :-1, :].transpose(1, 2)  # (B, C, L-1)
        h = F.gelu(self.tcn1(F.pad(x_hist, (2, 0))))
        h = F.gelu(self.tcn2(F.pad(h, (4, 0))))
        feat = torch.cat([h[:, :, -1], x[:, -2, :]], dim=-1)
        x_hat = self.fc_pred(feat)
        x_rec = self.ae_dec(self.ae_enc(x[:, -1, :]))
        return x_hat, x_rec

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_hat, x_rec = self.forward_components(x)
        e_pred = (x[:, -1, :] - x_hat).pow(2)
        e_rec = (x[:, -1, :] - x_rec).pow(2)
        # Fuse mean + max-channel residual to capture both global shifts & single-sensor attacks
        sc = 0.45 * e_pred.mean(dim=-1) + 0.35 * e_pred.max(dim=-1).values + 0.20 * e_rec.mean(dim=-1)
        return sc


def _ema_smooth(arr: np.ndarray, alpha: float = 0.28) -> np.ndarray:
    out = np.empty_like(arr, dtype=np.float32)
    cur = float(arr[0])
    for i in range(len(arr)):
        cur = alpha * float(arr[i]) + (1.0 - alpha) * cur
        out[i] = cur
    return out


class SentinelUnifiedDetector:
    """
    Exposes both `Sentinel_Pure_ONNX` (Plane 2) and `Sentinel_Unified` (Plane 1 C++20 + Plane 2 ONNX).
    """
    def __init__(self, seq_len: int, n_ch: int, alpha_conformal: float = 0.005, seed: int = 42):
        self.seq_len = seq_len
        self.n_ch = n_ch
        self.alpha = alpha_conformal
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(seed)
        self.net = SentinelCausalPhysicsNet(seq_len, n_ch).to(self.device)
        self.cpp_plane = NativeCppSafetyPlane()
        self.tau_conformal = 0.0
        self.onnx_path: Path | None = None
        self.sess: ort.InferenceSession | None = None

    def fit(self, X_tr_win: np.ndarray, X_cal_win: np.ndarray, onnx_export_path: Path, epochs: int = 20, batch_size: int = 256):
        self.cpp_plane.calibrate_bounds(X_tr_win, X_cal_win)

        n_sub = min(len(X_tr_win), 56000)
        X_fit = X_tr_win[np.linspace(0, len(X_tr_win) - 1, n_sub, dtype=np.int64)] if len(X_tr_win) > n_sub else X_tr_win
        Xt = torch.from_numpy(X_fit)
        bs = min(batch_size, max(32, len(Xt) // 8))
        opt = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=1e-4)

        for _ in range(epochs):
            self.net.train()
            perm = torch.randperm(len(Xt))
            for s in range(0, len(Xt), bs):
                xb = Xt[perm[s : s + bs]].to(self.device)
                opt.zero_grad()
                x_hat, x_rec = self.net.forward_components(xb)
                x_tar = xb[:, -1, :]
                loss = F.smooth_l1_loss(x_hat, x_tar) + 0.5 * F.mse_loss(x_rec, x_tar)
                loss.backward()
                opt.step()

        # Export self-contained single-thread CPU ONNX model
        onnx_export_path.parent.mkdir(parents=True, exist_ok=True)
        cpu_net = self.net.to("cpu").eval()
        torch.onnx.export(
            cpu_net,
            torch.from_numpy(X_cal_win[:1]),
            str(onnx_export_path),
            input_names=["telemetry_win"],
            output_names=["nonconformity"],
            opset_version=18,
        )
        # Inline external data if PyTorch created a .data sidecar so artifact is single-file self-contained
        data_side = Path(str(onnx_export_path) + ".data")
        if data_side.exists():
            m_proto = onnx.load(str(onnx_export_path), load_external_data=True)
            onnx.save_model(m_proto, str(onnx_export_path), save_as_external_data=False)
            data_side.unlink(missing_ok=True)

        self.onnx_path = onnx_export_path
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(onnx_export_path), sess_options=opts, providers=["CPUExecutionProvider"])

        # Finite-sample Split-Conformal Calibration strictly on held-out clean X_cal_win
        cal_raw = self._score_onnx_raw(X_cal_win)
        cal_ema = _ema_smooth(cal_raw)
        n_c = len(cal_ema)
        q_level = min(1.0, float(np.ceil((n_c + 1) * (1.0 - self.alpha))) / n_c)
        self.tau_conformal = float(np.quantile(cal_ema, q_level)) * 1.08
        return self

    def _score_onnx_raw(self, X_win: np.ndarray, batch_size: int = 512) -> np.ndarray:
        out = []
        for s in range(0, len(X_win), batch_size):
            xb = X_win[s : s + batch_size].astype(np.float32)
            # Run batch slice through ONNX graph (single-threaded session)
            preds = [self.sess.run(None, {"telemetry_win": xb[i : i + 1]})[0][0] for i in range(len(xb))]
            out.append(np.array(preds, dtype=np.float32))
        return np.concatenate(out)

    def predict_both_variants(self, X_win: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        raw_sc = self._score_onnx_raw(X_win)
        ema_sc = _ema_smooth(raw_sc)
        y_onnx = (ema_sc > self.tau_conformal).astype(np.int64)
        p1_flags = self.cpp_plane.evaluate_batch(X_win)
        y_unified = np.maximum(y_onnx, p1_flags)
        # Unified score boosts confirmed C++20 physical violations cleanly above tau_conformal
        unified_sc = np.where(p1_flags == 1, np.maximum(ema_sc, self.tau_conformal * 2.5), ema_sc)
        return {
            "Sentinel_Pure_ONNX": (y_onnx, ema_sc),
            "Sentinel_Unified": (y_unified, unified_sc),
        }