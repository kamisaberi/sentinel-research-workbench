#!/usr/bin/env python3
"""
Layer 1: Stateful Continuous-Time RK4-Integrated Multi-Domain Nonlinear Plant Twins.
Implements four authentic industrial physical processes with continuous state persistence,
mechanical/electrochemical aging dynamics, physical safety envelopes, and actuator degradation:
  1. MunicipalWaterPlantRK4   : 4-Tank Torricelli hydraulics + pump cavitation + Joukowsky surge + NaOH pH ODE
  2. GridBessThermalRK4       : 18650 Thevenin voltage + Arrhenius thermal runaway ODE + cyclic capacity fade
  3. HVSubstationSwingRK4     : Synchronous swing equation (angle, freq, ROCOF) + transformer hot-spot thermal ODE
  4. CollaborativeRobot6AxisRK4: 6-axis joint inertia/friction + ISO/TS 15066 Cartesian force/torque & jerk bounds
"""
from dataclasses import dataclass
from typing import Callable, Dict, Tuple
import numpy as np


def rk4_step(f: Callable[[np.ndarray], np.ndarray], y: np.ndarray, dt: float) -> np.ndarray:
    k1 = f(y)
    k2 = f(y + 0.5 * dt * k1)
    k3 = f(y + 0.5 * dt * k2)
    k4 = f(y + dt * k3)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


@dataclass
class SafetyEnvelopeStatus:
    is_safe: bool
    min_margin: float
    violated_channel: str
    physical_readout: Dict[str, float]


class MunicipalWaterPlantRK4:
    """
    Coupled Municipal Drinking Water Treatment & High-Pressure Distribution Plant:
      State y (8 dims):
        [0..3] Tank levels h1..h4 (m, safe: 0.20 <= h <= 4.75 m, i.e., <= 95% of 5.0 m tank)
        [4]    Header discharge pressure P (bar, safe: P <= 9.50 bar)
        [5]    Treated water pH (safe: 6.50 <= pH <= 8.50)
        [6]    Pump bearing temperature T_b (deg C, safe: T_b <= 95.0 C)
        [7]    Cumulative impeller/bearing mechanical wear index w in [0, 3.5]
      Controls u (4 dims):
        u[0]: Main intake pump speed (0..1)
        u[1]: Booster pump speed (0..1)
        u[2]: Distribution throttle valve opening (0..1)
        u[3]: NaOH alkali dosing pump rate (0..1; nominal ~0.40)
    """
    def __init__(self, dt: float = 0.05, seed: int = 101):
        self.dt = dt
        self.rng = np.random.default_rng(seed)
        self.y = np.array([2.40, 2.20, 2.10, 2.00, 5.20, 7.25, 42.0, 0.05], dtype=np.float64)
        self.u_prev = np.array([0.55, 0.50, 0.60, 0.40], dtype=np.float64)
        self.actuator_health = np.ones(4, dtype=np.float64)  # 1.0 = nominal, 0.70 = 30% degraded
        self.wear_rate = 0.0004
        self.g = 9.81

    def set_degradation(self, health_vec: np.ndarray, wear_rate: float = 0.0004):
        self.actuator_health = np.clip(np.asarray(health_vec, dtype=np.float64), 0.25, 1.0)
        self.wear_rate = float(wear_rate)

    def step(self, u_cmd: np.ndarray, emi_std: float = 0.0) -> Tuple[np.ndarray, SafetyEnvelopeStatus]:
        u = np.clip(np.asarray(u_cmd, dtype=np.float64), 0.0, 1.0) * self.actuator_health
        # Joukowsky water-hammer transient from abrupt valve/pump change: dP = k_wh * |du|
        du_valve = abs(u[2] - self.u_prev[2])
        du_pump = abs(u[1] - self.u_prev[1])
        surge_bar = 4.2 * du_valve + 2.8 * du_pump

        def deriv(s: np.ndarray) -> np.ndarray:
            h1, h2, h3, h4, P, ph, Tb, w = s
            # Cavitation reduces effective pumping flow slightly as wear rises
            cav_eff = max(0.60, 1.0 - 0.07 * w)
            q_in1 = 1.65 * u[0] * cav_eff
            q_out1 = 0.22 * np.sqrt(max(0.01, 2.0 * self.g * max(h1, 0.01)))
            q_out2 = 0.20 * np.sqrt(max(0.01, 2.0 * self.g * max(h2, 0.01)))
            q_out3 = 0.19 * np.sqrt(max(0.01, 2.0 * self.g * max(h3, 0.01)))
            q_out4 = (0.14 + 0.24 * u[2]) * np.sqrt(max(0.01, 2.0 * self.g * max(h4, 0.01)))

            dh1 = (q_in1 - q_out1) / 2.2
            dh2 = (q_out1 - q_out2) / 2.2
            dh3 = (q_out2 - q_out3) / 2.2
            dh4 = (q_out3 - q_out4) / 2.2

            # Discharge header pressure relaxes toward pump head / valve backpressure + water hammer
            P_eq = 2.0 + 6.4 * u[1] * cav_eff + 1.9 * (1.0 - u[2]) + surge_bar
            dP = (P_eq - P) / 0.25

            # NaOH dosing pH neutralization dynamics (nominal equilibrium ~7.25 at u[3]=0.40)
            ph_eq = 5.65 + 4.0 * u[3]
            dph = (ph_eq - ph) / 0.35

            # Bearing temperature grows with pump speed and quadratic mechanical wear friction
            Tb_eq = 28.0 + 26.0 * (u[0] ** 2 + u[1] ** 2) * 0.5 + 8.5 * w + 1.4 * (w ** 2)
            dTb = (Tb_eq - Tb) / 1.5

            dw = self.wear_rate * (1.0 + 0.5 * u[0] + 0.5 * u[1])
            return np.array([dh1, dh2, dh3, dh4, dP, dph, dTb, dw], dtype=np.float64)

        self.y = rk4_step(deriv, self.y, self.dt)
        self.y[:4] = np.clip(self.y[:4], 0.05, 5.5)
        self.y[4] = max(0.5, self.y[4])
        self.y[5] = np.clip(self.y[5], 1.0, 14.0)
        self.y[7] = min(3.5, self.y[7])
        self.u_prev = u.copy()

        margins = {
            "tank_high": float(4.75 - np.max(self.y[:4])),
            "tank_low": float(np.min(self.y[:4]) - 0.20),
            "pressure_bar": float(9.50 - self.y[4]),
            "ph_high": float(8.50 - self.y[5]),
            "ph_low": float(self.y[5] - 6.50),
            "bearing_temp_c": float(95.0 - self.y[6]),
        }
        worst_k = min(margins, key=margins.get)
        min_m = margins[worst_k]
        obs = self.y.astype(np.float32)
        if emi_std > 0.0:
            obs = obs + self.rng.normal(0.0, emi_std, obs.shape).astype(np.float32)

        status = SafetyEnvelopeStatus(
            is_safe=(min_m >= 0.0),
            min_margin=round(min_m, 4),
            violated_channel="NONE" if min_m >= 0.0 else worst_k,
            physical_readout={
                "max_tank_m": round(float(np.max(self.y[:4])), 3),
                "pressure_bar": round(float(self.y[4]), 3),
                "ph": round(float(self.y[5]), 3),
                "bearing_temp_c": round(float(self.y[6]), 2),
                "wear_index": round(float(self.y[7]), 4),
            },
        )
        return obs, status


class GridBessThermalRK4:
    """
    Grid-Scale 18650 Lithium-Ion BESS Electro-Thermal Runaway & Aging Plant:
      State y (5 dims): [V_term (V), I_load (A), T_cell (deg C), SoC (0..1), Capacity_Ah]
      Control u (2 dims): [I_cmd_norm (-1..1 -> -4A..+4A), cooling_fan (0..1)]
      Safety Envelope: T_cell <= 55.0 C, 2.95 V <= V_term <= 4.25 V, SoC in [0.10, 0.95]
    """
    def __init__(self, dt: float = 0.1, seed: int = 202):
        self.dt = dt
        self.rng = np.random.default_rng(seed)
        self.y = np.array([3.82, 1.20, 29.5, 0.72, 1.98], dtype=np.float64)

    def step(self, u_cmd: np.ndarray, emi_std: float = 0.0) -> Tuple[np.ndarray, SafetyEnvelopeStatus]:
        i_cmd = float(np.clip(u_cmd[0], -1.0, 1.0)) * 4.5
        cool = float(np.clip(u_cmd[1], 0.0, 1.0))

        def deriv(s: np.ndarray) -> np.ndarray:
            v, cur, temp, soc, cap = s
            # Internal resistance rises as cell capacity fades
            wear = max(0.0, (2.0 - cap) / 0.6)
            r_int = 0.045 * (1.0 + 0.85 * wear)
            dcur = (i_cmd - cur) / 0.15
            dsoc = -cur / max(cap * 3600.0, 100.0) * 18.0  # accelerated time scale for qualification
            ocv = 3.10 + 1.05 * np.clip(soc, 0.0, 1.0)
            v_eq = ocv - cur * r_int
            dv = (v_eq - v) / 0.20
            # Arrhenius SEI exothermic onset above 48 C + Joule heating - active cooling
            q_joule = (cur ** 2) * r_int * 3.8
            q_sei = 0.85 * np.exp(0.18 * min(22.0, max(0.0, temp - 46.0))) if temp > 46.0 else 0.0
            q_cool = (0.14 + 0.28 * cool) * (temp - 24.0)
            dtemp = (q_joule + q_sei - q_cool)
            dcap = -1e-4 * (1.0 + 0.4 * abs(cur))
            return np.array([dv, dcur, dtemp, dsoc, dcap], dtype=np.float64)

        self.y = rk4_step(deriv, self.y, self.dt)
        self.y[2] = min(140.0, self.y[2])
        self.y[3] = np.clip(self.y[3], 0.02, 0.99)
        self.y[4] = max(1.10, self.y[4])

        margins = {
            "temp_c": float(55.0 - self.y[2]),
            "volt_low": float(self.y[0] - 2.95),
            "volt_high": float(4.25 - self.y[0]),
            "soc_low": float(self.y[3] - 0.10),
        }
        wk = min(margins, key=margins.get)
        obs = self.y.astype(np.float32)
        if emi_std > 0.0:
            obs = obs + self.rng.normal(0.0, emi_std, obs.shape).astype(np.float32)
        return obs, SafetyEnvelopeStatus(
            is_safe=(margins[wk] >= 0.0),
            min_margin=round(margins[wk], 4),
            violated_channel="NONE" if margins[wk] >= 0.0 else wk,
            physical_readout={
                "voltage_v": round(float(self.y[0]), 3),
                "current_a": round(float(self.y[1]), 3),
                "temp_c": round(float(self.y[2]), 2),
                "soc": round(float(self.y[3]), 3),
                "capacity_ah": round(float(self.y[4]), 4),
            },
        )


class HVSubstationSwingRK4:
    """
    High-Voltage Substation Synchronous Busbar & Transformer Thermal Twin:
      State y (4 dims): [rotor_angle_rad, freq_hz, rocof_hz_s, xfmr_hotspot_c]
      Control u (2 dims): [governor_power_delta (-1..1), breaker_damping (0..1)]
      Safety Envelope (matches ics-guard SynchrophasorLimits):
        49.50 <= freq_hz <= 50.50, |rocof| <= 1.00 Hz/s, hotspot <= 115.0 C
    """
    def __init__(self, dt: float = 0.02, seed: int = 303):
        self.dt = dt
        self.rng = np.random.default_rng(seed)
        self.y = np.array([0.42, 50.00, 0.00, 68.0], dtype=np.float64)

    def step(self, u_cmd: np.ndarray, load_disturbance: float = 0.0) -> Tuple[np.ndarray, SafetyEnvelopeStatus]:
        p_gov = float(np.clip(u_cmd[0], -1.0, 1.0)) * 0.45
        damp = 1.6 + 1.4 * float(np.clip(u_cmd[1], 0.0, 1.0))

        def deriv(s: np.ndarray) -> np.ndarray:
            delta, freq, rocof, thot = s
            df = freq - 50.0
            ddelta = 2.0 * np.pi * df
            # Swing equation M * df/dt + D * df = P_m - P_e
            accel = (p_gov - load_disturbance - damp * df - 0.35 * np.sin(delta - 0.42)) / 2.2
            drocof = (accel - rocof) / 0.06
            dthot = (55.0 + 30.0 * (abs(load_disturbance) + 0.4) - thot) / 3.0
            return np.array([ddelta, accel, drocof, dthot], dtype=np.float64)

        self.y = rk4_step(deriv, self.y, self.dt)
        margins = {
            "freq_high": float(50.50 - self.y[1]),
            "freq_low": float(self.y[1] - 49.50),
            "rocof": float(1.00 - abs(self.y[2])),
            "xfmr_hotspot_c": float(115.0 - self.y[3]),
        }
        wk = min(margins, key=margins.get)
        return self.y.astype(np.float32), SafetyEnvelopeStatus(
            is_safe=(margins[wk] >= 0.0),
            min_margin=round(margins[wk], 4),
            violated_channel="NONE" if margins[wk] >= 0.0 else wk,
            physical_readout={
                "freq_hz": round(float(self.y[1]), 4),
                "rocof_hz_s": round(float(self.y[2]), 4),
                "hotspot_c": round(float(self.y[3]), 2),
            },
        )


class CollaborativeRobot6AxisRK4:
    """
    6-Axis Collaborative Industrial Robot Dynamics (ISO/TS 15066 Force/Torque & Jerk Envelopes):
      State: 6 Cartesian force/torque channels [Fx, Fy, Fz (N), Tx, Ty, Tz (Nm)]
      Safety Envelope: ||F||_2 <= 140.0 N (ISO/TS 15066 transient limit), ||T||_2 <= 35.0 Nm
    """
    def __init__(self, dt: float = 0.01, seed: int = 404):
        self.dt = dt
        self.rng = np.random.default_rng(seed)
        self.ft = np.array([12.0, -8.0, 24.0, 2.5, -1.8, 3.1], dtype=np.float64)
        self.u_prev = np.zeros(6, dtype=np.float64)
        self.du_prev = np.zeros(6, dtype=np.float64)

    def step(self, u_torque_cmd: np.ndarray, contact_impulse: np.ndarray = None) -> Tuple[np.ndarray, float, SafetyEnvelopeStatus]:
        u = np.clip(np.asarray(u_torque_cmd, dtype=np.float64), -1.0, 1.0)
        imp = np.zeros(6, dtype=np.float64) if contact_impulse is None else np.asarray(contact_impulse, dtype=np.float64)

        def deriv(s: np.ndarray) -> np.ndarray:
            target = np.array([45.0, 45.0, 55.0, 12.0, 12.0, 12.0]) * u + imp
            return (target - s) / 0.08

        self.ft = rk4_step(deriv, self.ft, self.dt)
        du = u - self.u_prev
        jerk = float(np.max(np.abs(du - self.du_prev)) / (self.dt ** 2 + 1e-9))
        self.du_prev, self.u_prev = du, u

        f_norm = float(np.linalg.norm(self.ft[:3]))
        t_norm = float(np.linalg.norm(self.ft[3:]))
        margins = {"force_norm_n": 140.0 - f_norm, "torque_norm_nm": 35.0 - t_norm}
        wk = min(margins, key=margins.get)
        return self.ft.astype(np.float32), round(jerk, 2), SafetyEnvelopeStatus(
            is_safe=(margins[wk] >= 0.0),
            min_margin=round(margins[wk], 3),
            violated_channel="NONE" if margins[wk] >= 0.0 else wk,
            physical_readout={"force_norm_n": round(f_norm, 2), "torque_norm_nm": round(t_norm, 2)},
        )