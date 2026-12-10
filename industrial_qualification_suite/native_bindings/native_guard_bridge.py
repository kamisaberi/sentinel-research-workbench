#!/usr/bin/env python3
"""
Layer 3A: Direct In-Process `ctypes` Binding to Compiled C++20 `libics_guard.so`
+ `libics_guard_c_bridge.so` + Live Multi-Protocol `/home/kami/ics-guard/build/mock_plc` Supervisor.
"""
import ctypes
import socket
import subprocess
import time
from pathlib import Path
from typing import Dict, Tuple

LIB_ICS_GUARD = Path("/home/kami/ics-guard/build/libics_guard.so")
LIB_BRIDGE = Path(__file__).resolve().parent / "libics_guard_c_bridge.so"
MOCK_PLC_BIN = Path("/home/kami/ics-guard/build/mock_plc")

GUARD_STATUS_NAMES = {
    0: "PASS",
    1: "REJECT_MALFORMED_FRAME",
    2: "REJECT_MODBUS_ILLEGAL_FC",
    3: "REJECT_MODBUS_UNAUTHORIZED_WRITE",
    4: "REJECT_S7_CPU_STOP",
    5: "REJECT_S7_UNAUTHORIZED_WRITE",
    6: "REJECT_IEC104_SPURIOUS_TRIP",
    7: "REJECT_PMU_FREQ_EXCURSION",
    8: "REJECT_PMU_ROCOF_BREACH",
    9: "REJECT_CBF_INVARIANCE_BREACH",
    10: "ACTUATOR_AIRGAP_TRIPPED",
}


class PlantStateC(ctypes.Structure):
    _fields_ = [
        ("temperature", ctypes.c_double),
        ("vibration", ctypes.c_double),
        ("pressure", ctypes.c_double),
    ]


class PlantControlC(ctypes.Structure):
    _fields_ = [
        ("heater_power", ctypes.c_double),
        ("pump_speed", ctypes.c_double),
        ("valve_opening", ctypes.c_double),
    ]


class NativeIcsGuardBridge:
    """Direct in-process C ABI bridge into your compiled C++20 `libics_guard.so`."""
    def __init__(self):
        if not LIB_ICS_GUARD.exists():
            raise FileNotFoundError(f"Missing compiled libics_guard.so: {LIB_ICS_GUARD}")
        if not LIB_BRIDGE.exists():
            raise FileNotFoundError(f"Missing compiled C bridge: {LIB_BRIDGE}. Compile ics_guard_c_bridge.cpp first.")

        self.lib_core = ctypes.CDLL(str(LIB_ICS_GUARD))
        self.lib_br = ctypes.CDLL(str(LIB_BRIDGE))

        # Core extern "C" plant ODE & CBF symbols from libics_guard.so
        self.lib_core.plant_ode_step_rk4.argtypes = [ctypes.POINTER(PlantStateC), ctypes.POINTER(PlantControlC), ctypes.c_double]
        self.lib_core.plant_ode_step_rk4.restype = None

        self.lib_core.plant_state_is_safe.argtypes = [ctypes.POINTER(PlantStateC), ctypes.c_double, ctypes.c_double, ctypes.c_double]
        self.lib_core.plant_state_is_safe.restype = ctypes.c_bool

        self.lib_core.plant_cbf_evaluate.argtypes = [ctypes.POINTER(PlantStateC), ctypes.c_double]
        self.lib_core.plant_cbf_evaluate.restype = ctypes.c_double

        self.lib_core.plant_cbf_dot_evaluate.argtypes = [ctypes.POINTER(PlantStateC), ctypes.POINTER(PlantControlC)]
        self.lib_core.plant_cbf_dot_evaluate.restype = ctypes.c_double

        self.lib_core.plant_cbf_check_invariance.argtypes = [ctypes.POINTER(PlantStateC), ctypes.POINTER(PlantControlC), ctypes.c_double, ctypes.c_double]
        self.lib_core.plant_cbf_check_invariance.restype = ctypes.c_bool

        # C++20 Validator bridge symbols
        self.lib_br.bridge_validate_modbus.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_bool, ctypes.c_uint16, ctypes.c_uint16]
        self.lib_br.bridge_validate_modbus.restype = ctypes.c_uint8

        self.lib_br.bridge_validate_s7comm.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_bool, ctypes.c_bool]
        self.lib_br.bridge_validate_s7comm.restype = ctypes.c_uint8

        self.lib_br.bridge_validate_iec104.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_bool]
        self.lib_br.bridge_validate_iec104.restype = ctypes.c_uint8

        self.lib_br.bridge_validate_synchrophasor.argtypes = [ctypes.c_double] * 8
        self.lib_br.bridge_validate_synchrophasor.restype = ctypes.c_uint8

        self.lib_br.bridge_eval_plant_cbf.argtypes = [
            ctypes.POINTER(PlantStateC), ctypes.POINTER(PlantControlC),
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ]
        self.lib_br.bridge_eval_plant_cbf.restype = ctypes.c_uint8

    def validate_modbus(self, frame: bytes, allow_writes: bool = False, prot_start: int = 40000, prot_end: int = 40100) -> Tuple[int, str, float]:
        t0 = time.perf_counter_ns()
        code = int(self.lib_br.bridge_validate_modbus(frame, len(frame), allow_writes, prot_start, prot_end))
        return code, GUARD_STATUS_NAMES.get(code, "UNKNOWN"), float(time.perf_counter_ns() - t0)

    def validate_s7comm(self, frame: bytes, allow_db_writes: bool = False, block_plc_control: bool = True) -> Tuple[int, str, float]:
        t0 = time.perf_counter_ns()
        code = int(self.lib_br.bridge_validate_s7comm(frame, len(frame), allow_db_writes, block_plc_control))
        return code, GUARD_STATUS_NAMES.get(code, "UNKNOWN"), float(time.perf_counter_ns() - t0)

    def validate_iec104(self, frame: bytes, allow_activation: bool = False) -> Tuple[int, str, float]:
        t0 = time.perf_counter_ns()
        code = int(self.lib_br.bridge_validate_iec104(frame, len(frame), allow_activation))
        return code, GUARD_STATUS_NAMES.get(code, "UNKNOWN"), float(time.perf_counter_ns() - t0)

    def validate_synchrophasor(self, freq_hz: float, rocof_hz_s: float, thd_pct: float = 1.4, busbar_kv: float = 220.4) -> Tuple[int, str, float]:
        t0 = time.perf_counter_ns()
        code = int(self.lib_br.bridge_validate_synchrophasor(freq_hz, rocof_hz_s, thd_pct, busbar_kv, 49.50, 50.50, 1.00, 8.00))
        return code, GUARD_STATUS_NAMES.get(code, "UNKNOWN"), float(time.perf_counter_ns() - t0)

    def eval_native_plant_cbf(self, st: PlantStateC, ctrl: PlantControlC, max_t: float = 120.0, max_v: float = 2800.0, max_p: float = 150.0, alpha: float = 0.5) -> Tuple[int, str, float]:
        t0 = time.perf_counter_ns()
        code = int(self.lib_br.bridge_eval_plant_cbf(ctypes.byref(st), ctypes.byref(ctrl), max_t, max_v, max_p, alpha))
        return code, GUARD_STATUS_NAMES.get(code, "UNKNOWN"), float(time.perf_counter_ns() - t0)

    def step_native_rk4(self, st: PlantStateC, ctrl: PlantControlC, dt: float = 0.05):
        self.lib_core.plant_ode_step_rk4(ctypes.byref(st), ctypes.byref(ctrl), dt)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class MockPLCHoneyNetProcess:
    """Supervises your real compiled C++20 `/home/kami/ics-guard/build/mock_plc` multi-protocol decoy."""
    def __init__(self, spool_dir: Path):
        self.spool_dir = spool_dir
        self.spool_dir.mkdir(parents=True, exist_ok=True)
        self.modbus_port = _find_free_port()
        self.s7_port = _find_free_port()
        self.iec_port = _find_free_port()
        self._proc = None

    def start(self):
        if not MOCK_PLC_BIN.exists():
            raise FileNotFoundError(f"Missing mock_plc binary: {MOCK_PLC_BIN}")
        self._proc = subprocess.Popen(
            [
                str(MOCK_PLC_BIN),
                "-p", str(self.modbus_port),
                "-s", str(self.s7_port),
                "-i", str(self.iec_port),
                "-d", str(self.spool_dir),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        time.sleep(0.35)
        return self

    def stop(self) -> Dict:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        spool_files = list(self.spool_dir.glob("*"))
        return {
            "modbus_port": self.modbus_port,
            "s7_port": self.s7_port,
            "iec_port": self.iec_port,
            "spool_artifacts": len(spool_files),
        }