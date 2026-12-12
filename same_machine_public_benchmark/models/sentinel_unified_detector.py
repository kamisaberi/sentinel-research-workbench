#!/usr/bin/env python3
"""
Blackbox Sentinel Two-Plane Unified Detector:
  - Plane 1 (Nanosecond C++20 `libics_guard.so` Safety Plane):
      Scales monitored channel dynamics strictly against clean X_cal 99.95th-percentile envelopes
      before invoking compiled `bridge_eval_plant_cbf`, requiring 3-of-4 consecutive step persistence
      on dynamic excursions while firing immediately on extreme physical envelope breaches.
  - Plane 2 (Single-Threaded CPU ONNX Dual Physics Predictor `xInfer`):
      Shift-equivariant Delta-TCN + Zero-Self-Loop Spatial Consistency with X_cal median/IQR
      buffers embedded inside ONNX (`intra_op_num_threads=1`) and sampling-aware Split-Conformal EMA.
"""
import ctypes
import time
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

        self.lo_hard = None
        self.hi_hard = None
        self.slew_lim = None
        self.top3_idx = None
        self.top3_scale = None
        self.mean_native_ns = 0.0

    def calibrate_bounds(self, X_tr_win: np.ndarray, X_cal_win: np.ndarray):
        clean_pts = np.vstack([X_tr_win[:, -1, :], X_cal_win[:, -1, :]])
        q_lo = np.percentile(clean_pts, 0.01, axis=0)
        q_hi = np.percentile(clean_pts, 99.99, axis=0)
        span = np.maximum(q_hi - q_lo, 2.5)
        self.lo_hard = q_lo - 2.5 * span
        self.hi_hard = q_hi + 2.5 * span

        diffs = np.abs(np.vstack([X_tr_win[:, -1, :] - X_tr_win[:, -2, :], X_cal_win[:, -1, :] - X_cal_win[:, -2, :]]))
        p9995_dx = np.maximum(np.percentile(diffs, 99.95, axis=0), 0.5)
        self.slew_lim = p9995_dx * 3.5
        var = np.var(diffs, axis=0)
        self.top3_idx = np.argsort(-var)[: min(3, clean_pts.shape[1])]
        # Scale clean 99.95th percentile step dynamics strictly below C++20 CBF barrier (~50% margin)
        self.top3_scale = np.array([
            24.0 / max(float(p9995_dx[self.top3_idx[0]]), 0.5),
            480.0 / max(float(p9995_dx[self.top3_idx[1 % len(self.top3_idx)]]), 0.5),
            28.0 / max(float(p9995_dx[self.top3_idx[2 % len(self.top3_idx)]]), 0.5),
        ], dtype=np.float64)

    def evaluate_batch(self, X_win: np.ndarray) -> np.ndarray:
        x_last = X_win[:, -1, :]
        x_prev = X_win[:, -2, :]
        dx = np.abs(x_last - x_prev)
        env_breach = np.any((x_last < self.lo_hard) | (x_last > self.hi_hard), axis=1)
        slew_raw = np.any(dx > self.slew_lim, axis=1).astype(np.int64)
        native_raw = np.zeros(len(X_win), dtype=np.int64)
        if self.native_available:
            i0 = int(self.top3_idx[0])
            i1 = int(self.top3_idx[1 % len(self.top3_idx)])
            i2 = int(self.top3_idx[2 % len(self.top3_idx)])
            s0, s1, s2 = float(self.top3_scale[0]), float(self.top3_scale[1]), float(self.top3_scale[2])
            t_acc = 0
            for k in range(len(X_win)):
                st = PlantStateC(
                    float(45.0 + s0 * dx[k, i0]),
                    float(1200.0 + s1 * dx[k, i1]),
                    float(65.0 + s2 * dx[k, i2]),
                )
                ctrl = PlantControlC(0.5, 0.5, 0.5)
                t0 = time.perf_counter_ns()
                code = int(self.lib_br.bridge_eval_plant_cbf(ctypes.byref(st), ctypes.byref(ctrl), 120.0, 2800.0, 150.0, 0.5))
                t_acc += (time.perf_counter_ns() - t0)
                if code != 0:
                    native_raw[k] = 1
            self.mean_native_ns = round(t_acc / max(len(X_win), 1), 1)
        # 3-of-4 persistent excursion filter prevents isolated benign valve toggles from creating FPs
        dyn_raw = np.maximum(slew_raw, native_raw)
        if len(dyn_raw) >= 4:
            rolling = np.zeros_like(dyn_raw)
            rolling[3:] = ((dyn_raw[3:] + dyn_raw[2:-1] + dyn_raw[1:-2] + dyn_raw[:-3]) >= 3).astype(np.int64)
        else:
            rolling = dyn_raw
        return np.maximum(env_breach.astype(np.int64), rolling)


class SentinelDualPhysicsNet(nn.Module):
    def __init__(self, seq_len: int, n_ch: int, hid: int = 72):
        super().__init__()
        self.n_ch = n_ch
        self.top_k = min(3, n_ch)
        self.tcn1 = nn.Conv1d(2 * n_ch, hid, kernel_size=3, padding=0)
        self.tcn2 = nn.Conv1d(hid, hid, kernel_size=3, dilation=2, padding=0)
        self.head_dx = nn.Sequential(nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, n_ch))

        self.W_cross = nn.Parameter(torch.randn(n_ch, n_ch) * 0.02)
        self.b_cross = nn.Parameter(torch.zeros(n_ch))
        self.register_buffer("offdiag", 1.0 - torch.eye(n_ch))

        self.register_buffer("dx_med", torch.zeros(1, n_ch))
        self.register_buffer("dx_iqr", torch.ones(1, n_ch))
        self.register_buffer("sp_med", torch.zeros(1, n_ch))
        self.register_buffer("sp_iqr", torch.ones(1, n_ch))

    def predict_both_residuals(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_hist = x[:, :-1, :]
        x_ref = x[:, -2:-1, :]
        x_centered = x_hist - x_ref
        dx_step = x_hist[:, 1:, :] - x_hist[:, :-1, :]
        dx_hist = F.pad(dx_step, (0, 0, 1, 0))
        feat = torch.cat([x_centered, dx_hist], dim=-1).transpose(1, 2)
        h = F.gelu(self.tcn1(F.pad(feat, (2, 0))))
        h = F.gelu(self.tcn2(F.pad(h, (4, 0))))
        dx_hat = self.head_dx(h[:, :, -1])
        dx_true = x[:, -1, :] - x[:, -2, :]
        r_dx = torch.abs(dx_true - dx_hat)

        x_curr = x[:, -1, :]
        x_sp_hat = F.linear(x_curr, self.W_cross * self.offdiag, self.b_cross)
        r_sp = torch.abs(x_curr - x_sp_hat)
        return r_dx, r_sp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r_dx, r_sp = self.predict_both_residuals(x)
        n_dx = torch.clamp((r_dx - self.dx_med) / self.dx_iqr, min=0.0, max=30.0)
        n_sp = torch.log1p(torch.clamp((r_sp - self.sp_med) / self.sp_iqr, min=0.0, max=40.0))

        dx_score = 0.65 * torch.topk(n_dx, k=self.top_k, dim=-1).values.mean(dim=-1) + 0.35 * n_dx.mean(dim=-1)
        sp_score = 0.65 * torch.topk(n_sp, k=self.top_k, dim=-1).values.mean(dim=-1) + 0.35 * n_sp.mean(dim=-1)
        return 0.55 * dx_score + 0.45 * sp_score


def _ema_smooth(arr: np.ndarray, alpha: float) -> np.ndarray:
    out = np.empty_like(arr, dtype=np.float32)
    cur = float(arr[0])
    for i in range(len(arr)):
        cur = alpha * float(arr[i]) + (1.0 - alpha) * cur
        out[i] = cur
    return out


class SentinelUnifiedDetector:
    def __init__(self, seq_len: int, n_ch: int, dt_sec: float = 1.0, alpha_conformal: float = 0.0025, seed: int = 42):
        self.seq_len = seq_len
        self.n_ch = n_ch
        self.dt_sec = dt_sec
        self.ema_alpha = 0.32 if dt_sec >= 60.0 else 0.14
        self.alpha = alpha_conformal
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(seed)
        self.net = SentinelDualPhysicsNet(seq_len, n_ch).to(self.device)
        self.cpp_plane = NativeCppSafetyPlane()
        self.tau_conformal = 0.0
        self.onnx_path: Path | None = None
        self.sess: ort.InferenceSession | None = None

    def fit(self, X_tr_win: np.ndarray, X_cal_win: np.ndarray, onnx_export_path: Path, epochs: int = 16, batch_size: int = 256, verbose: bool = True):
        self.cpp_plane.calibrate_bounds(X_tr_win, X_cal_win)

        n_sub = min(len(X_tr_win), 56000)
        X_fit = X_tr_win[np.linspace(0, len(X_tr_win) - 1, n_sub, dtype=np.int64)] if len(X_tr_win) > n_sub else X_tr_win
        Xt = torch.from_numpy(X_fit)
        bs = min(batch_size, max(32, len(Xt) // 8))
        opt = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=2e-4)

        t0 = time.perf_counter()
        for ep in range(1, epochs + 1):
            self.net.train()
            perm = torch.randperm(len(Xt))
            ep_loss, nb = 0.0, 0
            for s in range(0, len(Xt), bs):
                xb = Xt[perm[s : s + bs]].to(self.device)
                opt.zero_grad()
                r_dx, r_sp = self.net.predict_both_residuals(xb)
                loss = F.smooth_l1_loss(r_dx, torch.zeros_like(r_dx)) + 0.75 * F.smooth_l1_loss(r_sp, torch.zeros_like(r_sp))
                loss.backward()
                opt.step()
                ep_loss += float(loss.item())
                nb += 1
            if verbose:
                elap = time.perf_counter() - t0
                eta = (elap / ep) * (epochs - ep)
                print(f"\r    [Sentinel_DualNet  ] train epoch {ep:2d}/{epochs} | loss={ep_loss / max(nb, 1):.4f} | elap={elap:5.1f}s | ETA={eta:5.1f}s", end="", flush=True)
        if verbose:
            print()

        self.net.eval()
        dx_list, sp_list = [], []
        with torch.no_grad():
            for s in range(0, len(X_cal_win), 512):
                xb = torch.from_numpy(X_cal_win[s : s + 512]).to(self.device)
                r_dx, r_sp = self.net.predict_both_residuals(xb)
                dx_list.append(r_dx.cpu().numpy())
                sp_list.append(r_sp.cpu().numpy())

        for arr_list, med_buf, iqr_buf in (
            (dx_list, self.net.dx_med, self.net.dx_iqr),
            (sp_list, self.net.sp_med, self.net.sp_iqr),
        ):
            mat = np.vstack(arr_list)
            med = np.median(mat, axis=0, keepdims=True).astype(np.float32)
            iqr = np.maximum(np.percentile(mat, 75, axis=0, keepdims=True) - np.percentile(mat, 25, axis=0, keepdims=True), 0.08).astype(np.float32)
            med_buf.copy_(torch.from_numpy(med).to(self.device))
            iqr_buf.copy_(torch.from_numpy(iqr).to(self.device))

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

        cal_raw = self._score_onnx_raw(X_cal_win, verbose=verbose, label="cal ")
        cal_ema = _ema_smooth(cal_raw, alpha=self.ema_alpha)
        n_c = len(cal_ema)
        q_level = min(1.0, float(np.ceil((n_c + 1) * (1.0 - self.alpha))) / n_c)
        self.tau_conformal = float(np.quantile(cal_ema, q_level)) * 1.12
        return self

    def _score_onnx_raw(self, X_win: np.ndarray, batch_size: int = 1024, verbose: bool = False, label: str = "test") -> np.ndarray:
        out = []
        total = len(X_win)
        for s in range(0, total, batch_size):
            xb = X_win[s : s + batch_size].astype(np.float32)
            preds = [self.sess.run(None, {"telemetry_win": xb[i : i + 1]})[0][0] for i in range(len(xb))]
            out.append(np.array(preds, dtype=np.float32))
            if verbose:
                done = min(s + batch_size, total)
                print(f"\r    [Sentinel_ONNX    ] score ({label}) {done:6d}/{total} ({100.0 * done / total:5.1f}%)", end="", flush=True)
        if verbose:
            print()
        return np.concatenate(out)

    def predict_both_variants(self, X_win: np.ndarray, verbose: bool = True) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        raw_sc = self._score_onnx_raw(X_win, verbose=verbose, label="test")
        ema_sc = _ema_smooth(raw_sc, alpha=self.ema_alpha)
        y_onnx = (ema_sc > self.tau_conformal).astype(np.int64)
        p1_flags = self.cpp_plane.evaluate_batch(X_win)
        y_unified = np.maximum(y_onnx, p1_flags)
        unified_sc = np.where(p1_flags == 1, np.maximum(ema_sc, self.tau_conformal * 2.5), ema_sc)
        return {
            "Sentinel_Pure_ONNX": (y_onnx, ema_sc),
            "Sentinel_Unified": (y_unified, unified_sc),
        }