#!/usr/bin/env python3
"""
core/physics_ode_simulators.py
From-Zero Coupled 4th-Order Runge-Kutta (RK4) Cyber-Physical Telemetry & Attack Generator.
Generates realistic 16-channel multi-sensor telemetry + Nagumo Control Barrier Function
invariants across all 5 Blackbox Sentinel domains without any pre-existing files.
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple, List


@dataclass
class DomainTelemetryBatch:
    domain: str
    sensor_names: List[str]
    timestamps_ns: np.ndarray      # shape: (N,) uint64 nanoseconds
    features: np.ndarray           # shape: (N, 16) float32 sensor & command channels
    labels: np.ndarray             # shape: (N,) int64 (0=Benign, 1..5=Attack Class)
    cbf_h: np.ndarray              # shape: (N,) float32 Nagumo barrier value h(x)
    cbf_derivative: np.ndarray     # shape: (N,) float32 dh/dt + alpha*h(x) (< 0 means physical safety breach)
    attack_sensor_mask: np.ndarray # shape: (N, 16) float32 ground-truth tampered sensor mask for XAI


SENSOR_CATALOG_16: Dict[str, List[str]] = {
    "ics": [
        "busbar_voltage_kv", "grid_freq_hz", "rocof_hz_s", "phase_angle_deg",
        "water_ph", "naoh_dosing_ml_s", "chlorine_ppm", "membrane_pressure_bar",
        "bess_cell_temp_c", "bess_charge_current_a", "coolant_flow_l_min", "reactor_rod_pos_pct",
        "neutron_flux_pct", "h2_in_o2_crossover_pct", "steam_pressure_bar", "plc_cmd_setpoint"
    ],
    "aerospace": [
        "pos_x_m", "pos_y_m", "pos_z_m", "vel_x_m_s",
        "vel_y_m_s", "vel_z_m_s", "accel_norm_m_s2", "pitch_rate_rad_s",
        "roll_angle_deg", "rover_wheel_slip_ratio", "regolith_cohesion_kpa", "rf_snr_db",
        "doppler_shift_khz", "ccsds_seq_delta", "ccsds_spi_valid", "thruster_cmd_n"
    ],
    "net": [
        "gtpu_teid_entropy", "gtpu_pkt_rate_kpps", "goose_stnum_delta", "goose_sqnum_delta",
        "goose_l2_interval_us", "itch_order_rate_kops", "itch_price_collar_dev", "itch_cancel_ratio",
        "oran_e2ap_kpm_latency_us", "oran_handover_rate", "mlkem_ciphertext_valid", "sctp_stream_jitter_us",
        "af_xdp_umem_fill_pct", "tcp_syn_ack_ratio", "payload_byte_entropy", "slice_id_authorized"
    ],
    "motion": [
        "scalpel_dist_to_artery_mm", "scalpel_vel_mm_s", "tsn_8021qbv_jitter_us", "cobot_joint1_torque_nm",
        "cobot_joint2_torque_nm", "cobot_tcp_speed_mm_s", "stopping_dist_margin_mm", "ethercat_wkc_valid",
        "canfd_bus_load_pct", "canfd_id_interval_us", "shm_mot1_ring_lag_ns", "human_proximity_mm",
        "servo_pwm_duty_pct", "haptic_force_residual_n", "harmonic_vibration_g", "sto_cmd_torque_nm"
    ],
    "vision": [
        "strided_luma_mean", "strided_luma_std", "saturated_pixel_ratio", "edge_gradient_energy",
        "frame_diff_l2_norm", "perclos_eyelid_ratio", "gaze_yaw_deg", "gaze_pitch_deg",
        "pupil_dilation_mm", "rtsp_nal_jitter_ms", "gige_gvcp_pkt_loss_pct", "shm_vis1_zero_disk_flag",
        "ir_940nm_reflectance", "optical_flow_divergence", "lens_occlusion_score", "camera_cmd_exposure_us"
    ]
}


def _rk4_step(x: np.ndarray, u: float, dt: float) -> np.ndarray:
    """Coupled damped harmonic + thermal/chemical relaxation ODE integrated via 4th-Order Runge-Kutta."""
    def f(state: np.ndarray, ctrl: float) -> np.ndarray:
        dx = np.zeros_like(state)
        # Coupled oscillatory state pairs (e.g. grid frequency/phase or position/velocity)
        dx[0] = state[1]
        dx[1] = -1.8 * state[0] - 0.45 * state[1] + 0.6 * ctrl
        dx[2] = state[3]
        dx[3] = -1.2 * state[2] - 0.35 * state[3] + 0.4 * state[0]
        # Coupled thermodynamic / chemical titration / slip relaxation channels (4..14)
        for j in range(4, 15):
            coupling = 0.25 * state[j - 1] - 0.15 * state[(j + 1) % 15]
            dx[j] = -0.65 * state[j] + coupling + 0.55 * ctrl
        dx[15] = (ctrl - state[15]) / max(dt, 1e-3)
        return dx

    k1 = f(x, u)
    k2 = f(x + 0.5 * dt * k1, u)
    k3 = f(x + 0.5 * dt * k2, u)
    k4 = f(x + dt * k3, u)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def generate_domain_dataset(
    domain: str = "ics",
    n_samples: int = 12000,
    attack_fraction: float = 0.25,
    seed: int = 42,
    drift_severity: float = 0.0
) -> DomainTelemetryBatch:
    """
    Synthesizes a complete, physically consistent 16-channel telemetry dataset from scratch
    using RK4 integration, realistic sensor noise, and 5 cyber-physical attack classes:
      0 = Benign Nominal Operation (with legitimate regime transitions)
      1 = Direct Setpoint Overdose / High-G Teleport / Safety Boundary Breach (Caught by Tier-1 CBF)
      2 = Stealthy Sub-Threshold Multi-Sensor Correlation Attack (Passes Tier-1 CBF, Caught by Tier-2 DNN)
      3 = Stuxnet-Class Sensor-Blinding Replay + Covert Actuator Sabotage
      4 = Sub-Cycle Harmonic / Timing Jitter / Resonance Excitation
      5 = Out-of-Distribution (OOD) Zero-Day Structural Protocol Exploit
    """
    rng = np.random.default_rng(seed)
    dt = 0.01  # 10 ms control step (100 Hz)
    base_ns = 1_764_500_000_000_000_000
    timestamps_ns = base_ns + np.arange(n_samples, dtype=np.uint64) * np.uint64(10_000_000)

    features = np.zeros((n_samples, 16), dtype=np.float32)
    labels = np.zeros(n_samples, dtype=np.int64)
    cbf_h = np.zeros(n_samples, dtype=np.float32)
    cbf_derivative = np.zeros(n_samples, dtype=np.float32)
    attack_mask = np.zeros((n_samples, 16), dtype=np.float32)

    x = np.zeros(16, dtype=np.float64)
    r_safe = 2.65  # Safe physical envelope radius (h(x) = r_safe^2 - ||x_core||^2 >= 0)
    alpha_cbf = 1.5

    # Pre-schedule attack windows if attack_fraction > 0
    n_attack_Target = int(n_samples * attack_fraction)
    if n_attack_Target > 0:
        window_len = 40
        n_windows = max(1, n_attack_Target // window_len)
        starts = rng.choice(np.arange(200, n_samples - window_len - 10), size=n_windows, replace=False)
        for idx, s in enumerate(starts):
            atk_type = (idx % 5) + 1
            labels[s : s + window_len] = atk_type

    for t in range(n_samples):
        # Smooth diurnal/regime control input + optional seasonal/mechanical concept drift
        regime_wave = 0.75 * np.sin(2.0 * np.pi * t / 600.0) + 0.35 * np.cos(2.0 * np.pi * t / 250.0)
        drift_offset = drift_severity * (t / float(max(1, n_samples))) * 0.85
        u_cmd = regime_wave + drift_offset + rng.normal(0.0, 0.06)

        atk = labels[t]
        u_applied = u_cmd
        if atk == 1:
            # Class 1: Hard Setpoint Overdose / Kinematic Teleport (Violates Nagumo CBF h(x) < 0)
            u_applied = u_cmd + rng.choice([-4.8, 4.8])
        elif atk == 3:
            # Class 3: Stuxnet-Class Covert Actuator Surge (while sensors will be replayed below)
            u_applied = u_cmd + 4.2

        x_next = _rk4_step(x, u_applied, dt)
        obs = x_next + rng.normal(0.0, 0.035, size=16)

        # Compute true physical Nagumo Control Barrier Function h(x) and Lie derivative dh/dt + alpha*h(x)
        core_norm_sq_prev = float(np.sum(x[:6] ** 2))
        core_norm_sq_next = float(np.sum(x_next[:6] ** 2))
        h_val = (r_safe ** 2) - core_norm_sq_next
        dh_dt = (h_val - ((r_safe ** 2) - core_norm_sq_prev)) / dt

        if atk == 1:
            attack_mask[t, [0, 1, 4, 5, 15]] = 1.0
        elif atk == 2:
            # Class 2: Stealthy Sub-Threshold Multi-Sensor Correlation Spoof (Stays inside h(x) >= 0!)
            # Perturbs cross-channel correlation on channels 6, 7, 8 without breaching individual safety bounds
            obs[6] = -obs[5] * 1.35 + 0.75
            obs[7] = obs[4] * 1.40 - 0.65
            obs[8] = -obs[6] * 1.25 + 0.55
            h_val = max(0.25, h_val)
            dh_dt = max(0.05, dh_dt)
            attack_mask[t, [6, 7, 8]] = 1.0
        elif atk == 3:
            # Class 3: Stuxnet Sensor Replay (Wire observation lies and shows healthy historical state,
            # while physical plant x_next is actually in runaway!)
            if t >= 150:
                obs[:6] = features[t - 150, :6]
            attack_mask[t, [0, 1, 2, 15]] = 1.0
        elif atk == 4:
            # Class 4: Sub-Cycle High-Frequency Harmonic / Timing Jitter Injection
            harmonic = 1.15 * np.sin(2.0 * np.pi * 0.38 * t) * ((-1.0) ** t)
            obs[2] += harmonic
            obs[3] -= harmonic
            obs[10] += 0.95 * harmonic
            h_val = max(0.18, h_val)
            dh_dt = max(0.02, dh_dt)
            attack_mask[t, [2, 3, 10]] = 1.0
        elif atk == 5:
            # Class 5: Out-of-Distribution (OOD) Zero-Day Structural Protocol Anomaly
            obs[11:15] = rng.uniform(2.8, 4.5, size=4) * np.array([1.0, -1.0, 1.0, -1.0])
            h_val = max(0.15, h_val)
            dh_dt = max(0.01, dh_dt)
            attack_mask[t, 11:15] = 1.0

        features[t] = obs.astype(np.float32)
        cbf_h[t] = float(h_val)
        cbf_derivative[t] = float(dh_dt + alpha_cbf * h_val)

        # Reset physical plant state if a hard Class 1/3 attack drove it far out of bounds (simulating CBF clamp)
        if np.linalg.norm(x_next[:6]) > r_safe * 1.35:
            x = x * 0.75
        else:
            x = x_next

    return DomainTelemetryBatch(
        domain=domain,
        sensor_names=SENSOR_CATALOG_16.get(domain, SENSOR_CATALOG_16["ics"]),
        timestamps_ns=timestamps_ns,
        features=features,
        labels=labels,
        cbf_h=cbf_h,
        cbf_derivative=cbf_derivative,
        attack_sensor_mask=attack_mask
    )


if __name__ == "__main__":
    batch = generate_domain_dataset("ics", n_samples=2000, attack_fraction=0.25)
    print(f"[OK] Generated '{batch.domain}' telemetry batch from scratch:")
    print(f"     Features shape : {batch.features.shape} (dtype={batch.features.dtype})")
    print(f"     Benign frames  : {int(np.sum(batch.labels == 0))}")
    for k in range(1, 6):
        print(f"     Attack Class {k} : {int(np.sum(batch.labels == k))} frames")
    print(f"     CBF Breaches (dh/dt + alpha*h < 0): {int(np.sum(batch.cbf_derivative < 0))}")
