#!/usr/bin/env python3
"""
Canonical Robotics Control Barrier Function (CBF) Filters & Native C++20 Motion-Guard Binding:
  1. Static ROS 2 Saturation Clamp (no velocity forward invariance)
  2. OSQP QP-CBF (Ames et al. IEEE TAC '17 via Stellato et al. OSQP)
  3. CVXPY (CLARABEL) QP-CBF
  4. SciPy SLSQP Nonlinear CBF Filter
  5. Compiled C++20 `libmotion_guard.so` Nagumo CBF + Analytical Safe Projection
"""
import ctypes
from pathlib import Path
from typing import Tuple
import cvxpy as cp
import numpy as np
import osqp
import scipy.optimize as opt
import scipy.sparse as sp

BRIDGE_SO = Path(__file__).resolve().parent.parent / "native_bridge" / "libaero_motion_c_bridge.so"

DT_SERVO = 0.001   # 1 kHz (1 ms) servo loop
M_EFF = 10.0       # Effective link inertia/mass scaling: a = tau / M_EFF
V_MAX = 2.5
P_MAX_MM = 850.0
TAU_MAX = 120.0
ALPHA_CBF = 4.0


def load_aero_motion_bridge():
    lib = ctypes.CDLL(str(BRIDGE_SO))
    lib.bridge_motion_create.restype = ctypes.c_void_p
    lib.bridge_motion_destroy.argtypes = [ctypes.c_void_p]
    lib.bridge_motion_reset.argtypes = [ctypes.c_void_p]
    lib.bridge_motion_ethercat.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.bridge_motion_ethercat.restype = ctypes.c_uint8
    lib.bridge_motion_canfd.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.bridge_motion_canfd.restype = ctypes.c_uint8
    lib.bridge_motion_surgical_tsn.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64]
    lib.bridge_motion_surgical_tsn.restype = ctypes.c_uint8
    lib.bridge_motion_cbf.argtypes = [ctypes.c_double] * 4
    lib.bridge_motion_cbf.restype = ctypes.c_uint8
    lib.bridge_bench_motion_cbf_ns.argtypes = [ctypes.c_int]
    lib.bridge_bench_motion_cbf_ns.restype = ctypes.c_double

    lib.bridge_ccsds_create.restype = ctypes.c_void_p
    lib.bridge_ccsds_destroy.argtypes = [ctypes.c_void_p]
    lib.bridge_ccsds_reset.argtypes = [ctypes.c_void_p]
    lib.bridge_ccsds_process_frame.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.bridge_ccsds_process_frame.restype = ctypes.c_uint8
    lib.bridge_ccsds_crc16.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.bridge_ccsds_crc16.restype = ctypes.c_uint16
    lib.bridge_stanag_process.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int64,
    ]
    lib.bridge_stanag_process.restype = ctypes.c_uint8
    lib.bridge_rover_slip_eval.argtypes = [ctypes.c_double] * 7
    lib.bridge_rover_slip_eval.restype = ctypes.c_uint8
    lib.bridge_rover_slip_step_rk4.argtypes = [ctypes.POINTER(ctypes.c_double)] * 6 + [ctypes.c_double, ctypes.c_double]
    lib.bridge_gps_create.argtypes = [ctypes.c_double, ctypes.c_double]
    lib.bridge_gps_create.restype = ctypes.c_void_p
    lib.bridge_gps_destroy.argtypes = [ctypes.c_void_p]
    lib.bridge_gps_validate.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]
    lib.bridge_gps_validate.restype = ctypes.c_bool
    lib.bridge_bench_rover_slip_ns.argtypes = [ctypes.c_int]
    lib.bridge_bench_rover_slip_ns.restype = ctypes.c_double
    return lib


def step_cobot_plant(pos_mm: float, vel_mps: float, tau_nm: float) -> Tuple[float, float, float]:
    accel = float(tau_nm) / M_EFF
    vel_next = vel_mps + accel * DT_SERVO
    pos_next = pos_mm + vel_next * DT_SERVO * 1000.0
    return pos_next, vel_next, accel


def _cbf_bounds_for_vel(vel_mps: float) -> Tuple[float, float]:
    """
    Velocity CBF: h_+(v) = V_MAX - v >= 0 -> -a + alpha*(V_MAX - v) >= 0 -> tau <= M_EFF * alpha * (V_MAX - v)
                  h_-(v) = V_MAX + v >= 0 ->  a + alpha*(V_MAX + v) >= 0 -> tau >= -M_EFF * alpha * (V_MAX + v)
    """
    lo_cbf = -M_EFF * ALPHA_CBF * (V_MAX + vel_mps)
    hi_cbf = M_EFF * ALPHA_CBF * (V_MAX - vel_mps)
    lo = max(-TAU_MAX, lo_cbf)
    hi = min(TAU_MAX, hi_cbf)
    if lo > hi:
        mid = 0.5 * (lo + hi)
        lo, hi = mid, mid
    return lo, hi


def static_clamp_filter(vel_mps: float, tau_des: float) -> float:
    return float(np.clip(tau_des, -TAU_MAX, TAU_MAX))


class OSQPCbfFilter:
    def __init__(self):
        self.prob = osqp.OSQP()
        P = sp.csc_matrix([[2.0]])
        q = np.array([0.0])
        A = sp.csc_matrix([[1.0]])
        self.prob.setup(P=P, q=q, A=A, l=np.array([-TAU_MAX]), u=np.array([TAU_MAX]), verbose=False, warm_starting=True)

    def filter(self, vel_mps: float, tau_des: float) -> Tuple[float, bool]:
        lo, hi = _cbf_bounds_for_vel(vel_mps)
        self.prob.update(q=np.array([-2.0 * tau_des]), l=np.array([lo]), u=np.array([hi]))
        res = self.prob.solve()
        if res.info.status_val not in (1, 2) or res.x is None or res.x[0] is None:
            return float(np.clip(0.0, lo, hi)), False
        return float(res.x[0]), True


class CVXPYCbfFilter:
    def __init__(self):
        self.u = cp.Variable()
        self.u_des = cp.Parameter()
        self.lo = cp.Parameter()
        self.hi = cp.Parameter()
        self.prob = cp.Problem(
            cp.Minimize(cp.square(self.u - self.u_des)),
            [self.u >= self.lo, self.u <= self.hi],
        )

    def filter(self, vel_mps: float, tau_des: float) -> Tuple[float, bool]:
        lo, hi = _cbf_bounds_for_vel(vel_mps)
        self.u_des.value = float(tau_des)
        self.lo.value = float(lo)
        self.hi.value = float(hi)
        try:
            self.prob.solve(solver=cp.CLARABEL, warm_start=True)
            if self.u.value is None:
                return float(np.clip(0.0, lo, hi)), False
            return float(self.u.value), True
        except Exception:
            return float(np.clip(0.0, lo, hi)), False


def slsqp_cbf_filter(vel_mps: float, tau_des: float) -> Tuple[float, bool]:
    lo, hi = _cbf_bounds_for_vel(vel_mps)
    x0 = np.array([np.clip(tau_des, lo, hi)], dtype=np.float64)
    res = opt.minimize(
        lambda u: float((u[0] - tau_des) ** 2),
        x0,
        bounds=[(lo, hi)],
        method="SLSQP",
        options={"ftol": 1e-6, "maxiter": 25},
    )
    return float(res.x[0]), bool(res.success)


class MotionGuardCppFilter:
    def __init__(self, lib):
        self.lib = lib

    def filter(self, pos_mm: float, vel_mps: float, tau_des: float) -> float:
        tau_c = float(np.clip(tau_des, -TAU_MAX, TAU_MAX))
        accel = tau_c / M_EFF
        status = int(self.lib.bridge_motion_cbf(pos_mm, vel_mps, accel, tau_c))
        if status == 0:
            return tau_c
        lo, hi = _cbf_bounds_for_vel(vel_mps)
        return float(np.clip(tau_c, lo, hi))