#!/usr/bin/env python3
"""
Layer 5: Hard Real-Time Multi-Core CPU/Memory Contention Stress Profiler & Pluggable HIL Target Adapter.
Quantifies Idle vs. Contended tail-latency CDFs (P50/P95/P99/P99.9/WCET) across native C++20
`libics_guard.so` + all 6 Pillar ONNX models, and abstracts target PLC endpoints for physical HIL pilots.
"""
import multiprocessing as mp
import time
from typing import Dict, Tuple
import numpy as np

from common.modbus_wire import CoupledIndustrialPLCServer, ModbusTCPClient
from common.sovereign_guards import SixPillarONNXRegistry
from native_bindings.native_guard_bridge import NativeIcsGuardBridge, PlantControlC, PlantStateC


def _cpu_mem_stress_worker(stop_ev):
    """Background OS process generating realistic CPU + L2/L3 cache contention on an industrial gateway."""
    buf = np.ones((256, 256), dtype=np.float32)
    while not stop_ev.is_set():
        buf = (buf * 1.0001 + 0.0001) % 7.0
        _ = float(np.sum(buf))


def _summarize_us(samples_us: list) -> Dict[str, float]:
    arr = np.asarray(samples_us, dtype=np.float64)
    return {
        "p50_us": round(float(np.percentile(arr, 50)), 2),
        "p95_us": round(float(np.percentile(arr, 95)), 2),
        "p99_us": round(float(np.percentile(arr, 99)), 2),
        "p999_us": round(float(np.percentile(arr, 99.9)), 2),
        "wcet_us": round(float(np.max(arr)), 2),
        "mean_us": round(float(np.mean(arr)), 2),
    }


def run_rt_contention_profile(reg: SixPillarONNXRegistry, native: NativeIcsGuardBridge, n_iters: int = 300, n_stress_workers: int = 2) -> Dict:
    """Profiles full 6-Pillar ONNX + Native C++20 CBF execution under IDLE vs. HEAVY CONTENTION."""
    rng = np.random.default_rng(555)
    w12_24 = rng.normal(0.0, 0.5, (1, 12, 24)).astype(np.float32)
    x16 = rng.normal(0.0, 0.5, (1, 16)).astype(np.float32)
    seq16_64 = rng.normal(0.0, 0.5, (1, 16, 64)).astype(np.float32)
    last64 = rng.normal(0.0, 0.5, (1, 64)).astype(np.float32)
    seq12_64 = rng.normal(0.0, 0.5, (1, 12, 64)).astype(np.float32)
    seq12_32 = rng.normal(0.0, 0.5, (1, 12, 32)).astype(np.float32)
    sem16 = rng.uniform(0.01, 0.12, (1, 16)).astype(np.float32)
    u8 = rng.uniform(-0.3, 0.3, (1, 8)).astype(np.float32)
    x32 = rng.normal(0.0, 0.5, (1, 32)).astype(np.float32)
    st_c = PlantStateC(72.0, 950.0, 82.0)
    u_c = PlantControlC(0.4, 0.5, 0.6)

    def _measure_block() -> Tuple[list, list]:
        full_6p_us, cbf_ns = [], []
        for _ in range(n_iters):
            t0 = time.perf_counter_ns()
            reg.infer_p1_ttb(w12_24)
            reg.infer_p2_ood(x16)
            reg.infer_p3_xai(x16)
            reg.infer_p4_counterfactual(seq16_64, last64)
            reg.infer_p5_bvae(seq12_64)
            reg.infer_p6_trism_copilot(seq12_32, sem16, u8, x32)
            _, _, ns_c = native.eval_native_plant_cbf(st_c, u_c)
            full_6p_us.append((time.perf_counter_ns() - t0) / 1000.0)
            cbf_ns.append(ns_c)
        return full_6p_us, cbf_ns

    # Warmup
    for _ in range(15):
        reg.infer_p4_counterfactual(seq16_64, last64)
        reg.infer_p5_bvae(seq12_64)
        reg.infer_p6_trism_copilot(seq12_32, sem16, u8, x32)

    idle_us, idle_cbf_ns = _measure_block()

    # Start multi-core CPU + cache contention stress workers
    ctx = mp.get_context("spawn")
    stop_ev = ctx.Event()
    workers = [ctx.Process(target=_cpu_mem_stress_worker, args=(stop_ev,), daemon=True) for _ in range(n_stress_workers)]
    for w in workers:
        w.start()
    time.sleep(0.25)
    try:
        cont_us, cont_cbf_ns = _measure_block()
    finally:
        stop_ev.set()
        for w in workers:
            w.join(timeout=2.0)
            if w.is_alive():
                w.kill()

    idle_s = _summarize_us(idle_us)
    cont_s = _summarize_us(cont_us)
    passed = (cont_s["p99_us"] < 5000.0) and (cont_s["wcet_us"] < 10000.0)
    return {
        "iterations_per_condition": n_iters,
        "stress_workers": n_stress_workers,
        "idle_6pillar_pipeline": idle_s,
        "contended_6pillar_pipeline": cont_s,
        "jitter_delta_p99_us": round(cont_s["p99_us"] - idle_s["p99_us"], 2),
        "idle_native_cbf_ctypes_mean_ns": round(float(np.mean(idle_cbf_ns)), 1),
        "contended_native_cbf_ctypes_mean_ns": round(float(np.mean(cont_cbf_ns)), 1),
        "plc_10ms_budget_p99_pct": round(cont_s["p99_us"] / 100.0, 2),
        "verdict": "PASS" if passed else "FAIL",
    }


class HILTargetAdapter:
    """
    Unified Target Adapter enabling seamless transition from local RK4 PIL testbeds to
    physical customer PLCs (--target virtual-rk4 | openplc | external-modbus) with
    graceful offline fallback when no physical LAN PLC is reachable.
    """
    def __init__(self, target: str = "virtual-rk4", host: str = "127.0.0.1", port: int = 502, strict_hil: bool = False):
        self.target = target
        self.host = host
        self.port = port
        self.strict_hil = strict_hil
        self.fallback_used = False
        self._srv = None
        self._cli = None

    def connect(self):
        if self.target == "virtual-rk4":
            self._srv = CoupledIndustrialPLCServer().start()
            self.port = self._srv.port
            self._cli = ModbusTCPClient("127.0.0.1", self.port)
            return self
        try:
            self._cli = ModbusTCPClient(self.host, self.port, timeout=1.5)
        except OSError as exc:
            if self.strict_hil:
                raise SystemExit(f"[ERROR] Physical HIL target ({self.target}) at {self.host}:{self.port} unreachable: {exc}")
            print(f"  [WARN] Physical HIL target ({self.target}) at {self.host}:{self.port} unreachable ({exc}); activating local OpenPLC-compatible Modbus/TCP RK4 fallback.")
            self.fallback_used = True
            self._srv = CoupledIndustrialPLCServer().start()
            self.port = self._srv.port
            self._cli = ModbusTCPClient("127.0.0.1", self.port)
        return self

    def push_virtual_sensors(self, x_vec: np.ndarray):
        if self._srv is not None:
            self._srv.set_sensor_vector(x_vec)

    def read_sensors(self, qty: int = 64) -> Tuple[np.ndarray, float]:
        return self._cli.read_input_sensors(0, qty)

    def write_actuators(self, u_vec: np.ndarray) -> Tuple[bool, float]:
        return self._cli.write_multiple_actuators(u_vec, 0)

    def close(self):
        if self._cli is not None:
            self._cli.close()
        if self._srv is not None:
            self._srv.stop()