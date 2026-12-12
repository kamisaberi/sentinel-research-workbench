#!/usr/bin/env python3
"""
Blackbox Sentinel Track A Wire + Semantic-Physics Engine with Live Progress Counters:
  - Plane 1 (Nanosecond Native C++20 `libics_guard.so` Protocol & Semantic Guard)
  - Plane 2 (Single-Threaded CPU ONNX Streaming Wire Detector `xInfer-Wire`)
"""
import ctypes
import struct
import time
from pathlib import Path
from typing import List, Tuple
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

LIB_ICS_GUARD = Path("/home/kami/ics-guard/build/libics_guard.so")
LIB_BRIDGE = Path("/home/kami/sentinel-research-workbench/industrial_qualification_suite/native_bindings/libics_guard_c_bridge.so")


class NativeWireGuard:
    def __init__(self):
        self.lib_core = ctypes.CDLL(str(LIB_ICS_GUARD))
        self.lib_br = ctypes.CDLL(str(LIB_BRIDGE))

        self.lib_br.bridge_validate_modbus.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_bool, ctypes.c_uint16, ctypes.c_uint16]
        self.lib_br.bridge_validate_modbus.restype = ctypes.c_uint8

        self.lib_br.bridge_validate_s7comm.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_bool, ctypes.c_bool]
        self.lib_br.bridge_validate_s7comm.restype = ctypes.c_uint8

        self.lib_br.bridge_validate_iec104.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_bool]
        self.lib_br.bridge_validate_iec104.restype = ctypes.c_uint8

    @staticmethod
    def _extract_l4(pkt: bytes) -> Tuple[int, int, int, bytes]:
        n = len(pkt)
        if n < 34:
            return 0, 0, 0, b""
        eth_type = struct.unpack(">H", pkt[12:14])[0]
        ip_off = 14 if eth_type == 0x0800 else (18 if eth_type == 0x8100 else -1)
        if ip_off < 0 or ip_off + 20 > n:
            return 0, 0, 0, b""
        ihl = (pkt[ip_off] & 0x0F) * 4
        proto = pkt[ip_off + 9]
        l4_off = ip_off + ihl
        if proto == 6 and l4_off + 20 <= n:
            sp, dp = struct.unpack(">HH", pkt[l4_off : l4_off + 4])
            doff = ((pkt[l4_off + 12] >> 4) & 0x0F) * 4
            return 6, sp, dp, pkt[l4_off + doff :]
        if proto == 17 and l4_off + 8 <= n:
            sp, dp = struct.unpack(">HH", pkt[l4_off : l4_off + 4])
            return 17, sp, dp, pkt[l4_off + 8 :]
        return 0, 0, 0, b""

    def inspect_packet(self, raw_pkt: bytes) -> Tuple[int, float]:
        proto, sp, dp, l7 = self._extract_l4(raw_pkt)
        if not l7:
            return 0, 0.0
        t0 = time.perf_counter_ns()
        code = 0
        if dp == 502 or sp == 502:
            code = int(self.lib_br.bridge_validate_modbus(l7, len(l7), False, 40000, 40100))
        elif (dp == 102 or sp == 102) and len(l7) >= 7 and l7[0] == 0x03:
            code = int(self.lib_br.bridge_validate_s7comm(l7, len(l7), False, True))
        elif (dp == 2404 or sp == 2404) and len(l7) >= 6 and l7[0] == 0x68:
            code = int(self.lib_br.bridge_validate_iec104(l7, len(l7), False))
        elif (dp == 20000 or sp == 20000) and len(l7) >= 13 and (
            (l7[0] == 0x64 and l7[1] == 0x05) or (l7[0] == 0x05 and l7[1] == 0x64)
        ):
            # IEEE 1815 DNP3 Data-Link 0x0564 (0x64 0x05 wire order) -> Application FC check
            app_fc = l7[12]
            if app_fc in (0x03, 0x04, 0x05, 0x06, 0x0D, 0x0E):
                code = 9
        dt_ns = float(time.perf_counter_ns() - t0)
        return (1 if code != 0 else 0), dt_ns

    def evaluate_stream(self, pkts: List[Tuple[int, bytes]], verbose: bool = True) -> Tuple[np.ndarray, float]:
        total = len(pkts)
        flags = np.zeros(total, dtype=np.int64)
        lat_ns = []
        step_print = max(1, total // 20)
        for i, (_, raw) in enumerate(pkts):
            f, dt = self.inspect_packet(raw)
            flags[i] = f
            if dt > 0:
                lat_ns.append(dt)
            if verbose and ((i + 1) % step_print == 0 or i + 1 == total):
                print(f"\r    [Native_CPP_Guard  ] inspect {i + 1:6d}/{total} ({100.0 * (i + 1) / total:5.1f}%)", end="", flush=True)
        if verbose and total > 0:
            print()
        return flags, (float(np.mean(lat_ns)) if lat_ns else 0.0)


class SentinelWireONNXNet(nn.Module):
    def __init__(self, in_dim: int = 28):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, 24), nn.GELU(), nn.Linear(24, 8), nn.GELU())
        self.dec = nn.Sequential(nn.Linear(8, 24), nn.GELU(), nn.Linear(24, in_dim))
        self.register_buffer("mu", torch.zeros(1, in_dim))
        self.register_buffer("sd", torch.ones(1, in_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.squeeze(1)
        xn = torch.clamp((x - self.mu) / self.sd, -10.0, 10.0)
        rec = self.dec(self.enc(xn))
        return (xn - rec).pow(2).mean(dim=-1)


class SentinelWirePhysicsRunner:
    def __init__(self, in_dim: int = 28, alpha_conformal: float = 0.005, seed: int = 42):
        torch.manual_seed(seed)
        self.alpha = alpha_conformal
        self.net = SentinelWireONNXNet(in_dim)
        self.native_guard = NativeWireGuard()
        self.tau_conformal = 0.0
        self.sess: ort.InferenceSession | None = None
        self.onnx_path: Path | None = None

    def fit(self, X_tr: np.ndarray, X_cal: np.ndarray, onnx_export_path: Path, epochs: int = 20, batch_size: int = 256, verbose: bool = True):
        mu = np.mean(X_tr, axis=0, keepdims=True).astype(np.float32)
        sd = np.maximum(np.std(X_tr, axis=0, keepdims=True), 1e-3).astype(np.float32)
        self.net.mu.copy_(torch.from_numpy(mu))
        self.net.sd.copy_(torch.from_numpy(sd))

        Xt = torch.from_numpy(X_tr.astype(np.float32))
        opt = torch.optim.AdamW(self.net.parameters(), lr=3e-3, weight_decay=1e-4)
        bs = min(batch_size, max(16, len(Xt) // 4))
        t0 = time.perf_counter()
        for ep in range(1, epochs + 1):
            self.net.train()
            perm = torch.randperm(len(Xt))
            ep_loss, nb = 0.0, 0
            for s in range(0, len(Xt), bs):
                xb = Xt[perm[s : s + bs]]
                opt.zero_grad()
                loss = self.net(xb).mean()
                loss.backward()
                opt.step()
                ep_loss += float(loss.item())
                nb += 1
            if verbose:
                elap = time.perf_counter() - t0
                eta = (elap / ep) * (epochs - ep)
                print(f"\r    [Sentinel_Wire     ] train epoch {ep:2d}/{epochs} | loss={ep_loss / max(nb, 1):.4f} | elap={elap:4.1f}s | ETA={eta:4.1f}s", end="", flush=True)
        if verbose:
            print()

        onnx_export_path.parent.mkdir(parents=True, exist_ok=True)
        self.net.eval()
        torch.onnx.export(
            self.net,
            torch.from_numpy(X_cal[:1].astype(np.float32)),
            str(onnx_export_path),
            input_names=["wire_feats"],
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

        cal_sc = self._score_onnx(X_cal, verbose=verbose, label="cal ")
        n_c = len(cal_sc)
        q_level = min(1.0, float(np.ceil((n_c + 1) * (1.0 - self.alpha))) / n_c)
        self.tau_conformal = float(np.quantile(cal_sc, q_level)) * 1.15
        return self

    def _score_onnx(self, X: np.ndarray, verbose: bool = False, label: str = "test") -> np.ndarray:
        Xf = X.astype(np.float32)
        total = len(Xf)
        out = np.empty(total, dtype=np.float32)
        step_print = max(1, total // 25)
        for i in range(total):
            out[i] = self.sess.run(None, {"wire_feats": Xf[i : i + 1]})[0][0]
            if verbose and ((i + 1) % step_print == 0 or i + 1 == total):
                print(f"\r    [Sentinel_ONNX_Wire] score ({label}) {i + 1:6d}/{total} ({100.0 * (i + 1) / total:5.1f}%)", end="", flush=True)
        if verbose and total > 0:
            print()
        return out

    def predict(self, X: np.ndarray, pkts: List[Tuple[int, bytes]], verbose: bool = True) -> Tuple[np.ndarray, np.ndarray, float]:
        ai_sc = self._score_onnx(X, verbose=verbose, label="test")
        y_ai = (ai_sc > self.tau_conformal).astype(np.int64)
        y_cpp, native_ns = self.native_guard.evaluate_stream(pkts, verbose=verbose)
        y_tot = np.maximum(y_ai, y_cpp)
        sc_tot = np.where(y_cpp == 1, np.maximum(ai_sc, self.tau_conformal * 3.0), ai_sc)
        return y_tot, sc_tot, native_ns