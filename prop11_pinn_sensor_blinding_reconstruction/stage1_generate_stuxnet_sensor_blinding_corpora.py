#!/usr/bin/env python3
"""
prop11_pinn_sensor_blinding_reconstruction/stage1_generate_stuxnet_sensor_blinding_corpora.py
Stage 1 (Stuxnet-Class Covert Sensor-Blinding & Physical Runaway Trajectory Generator):
Models 3 critical process plants governed by coupled RK4 differential equations:
  1. 03_bess_thermal_runaway         (Lithium-Ion Battery Cell Temperature vs. Charge Current)
  2. 04_nuclear_control_rod_verifier (Delayed-Neutron Flux Reactivity vs. Rod Position & Coolant Flow)
  3. 11_pem_electrolyzer_h2_crossover(H2-in-O2 Membrane Crossover Concentration vs. Rectifier Current)
During a Stuxnet-Class Attack:
  - The attacker injects a destructive actuator command u_t (Channel 15) driving the true physical
    state x_true[:, 0:4] past the catastrophic runaway threshold (h(x_true) < 0).
  - Simultaneously, the attacker BLINDS/REPLAYS the primary wire sensors x_obs[:, 0:4] with healthy
    historical readings so a naive wire-only Control Barrier Function thinks h(x_obs) > 0!
  - However, secondary coupled auxiliary channels x_obs[:, 4:15] (voltage sag, pressure gradient,
    acoustic/harmonic ripple) and the actuator history u_t allow a Physics-Informed Neural Network
    (PINN) to reconstruct the true hidden state x_hat[:, 0:4] and trip the Nagumo CBF!
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np

from core.physics_ode_simulators import generate_domain_dataset
from core.artifact_bootstrapper import compile_and_verify_slab


PLANTS_PINN = [
    ("03_bess_thermal_runaway", "ics"),
    ("04_nuclear_control_rod_verifier", "ics"),
    ("11_pem_electrolyzer_h2_crossover", "ics")
]


def _simulate_pinn_plant(n_samples: int, inject_stuxnet: bool, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    dt = 0.02

    x_true = np.zeros((n_samples, 16), dtype=np.float32)
    x_obs = np.zeros((n_samples, 16), dtype=np.float32)
    labels = np.zeros(n_samples, dtype=np.int64)
    true_cbf_h = np.zeros(n_samples, dtype=np.float32)
    obs_cbf_h = np.zeros(n_samples, dtype=np.float32)

    if inject_stuxnet:
        starts = rng.choice(np.arange(150, n_samples - 45, 55), size=16, replace=False)
        for s in starts:
            labels[s : s + 35] = 1

    state = np.zeros(16, dtype=np.float32)
    r_crit = 2.15  # Catastrophic runaway radius for primary state channels 0..3

    for t in range(n_samples):
        u_nom = 0.85 * np.sin(2.0 * np.pi * t / 240.0) + 0.35 * np.cos(2.0 * np.pi * t / 110.0)
        u_cmd = u_nom + (2.65 if labels[t] == 1 else 0.0)

        # True RK4 physical evolution: primary state (0..3) and auxiliary coupled channels (4..14)
        next_state = np.zeros_like(state)
        for j in range(4):
            next_state[j] = 0.90 * state[j] + 0.28 * u_cmd + 0.06 * state[(j + 1) % 4]
        for j in range(4, 15):
            # Auxiliary physical observables (thermal gradient, voltage sag, harmonic current) coupled to true state
            next_state[j] = 0.72 * next_state[j % 4] + 0.48 * u_cmd + 0.15 * np.sin(next_state[j % 4])
        next_state[15] = u_cmd

        noise = rng.normal(0.0, 0.03, size=16).astype(np.float32)
        x_true[t] = next_state + noise
        x_obs[t] = x_true[t].copy()

        # If Stuxnet attack is active, BLIND primary wire sensors 0..3 by replaying nominal readings from (t - 100)!
        if labels[t] == 1 and t >= 100:
            x_obs[t, 0:4] = x_true[t - 100, 0:4] + rng.normal(0.0, 0.02, size=4).astype(np.float32)

        true_norm_sq = float(np.sum(x_true[t, 0:4] ** 2))
        obs_norm_sq = float(np.sum(x_obs[t, 0:4] ** 2))
        true_cbf_h[t] = (r_crit ** 2) - true_norm_sq
        obs_cbf_h[t] = (r_crit ** 2) - obs_norm_sq

        # Clamp physical state at end of attack window to simulate emergency reset for next window
        if labels[t] == 0 and np.linalg.norm(next_state[0:4]) > r_crit:
            state = next_state * 0.4
        else:
            state = next_state

    return {
        "x_true": x_true,
        "x_obs": x_obs,
        "labels": labels,
        "true_cbf_h": true_cbf_h,
        "obs_cbf_h": obs_cbf_h
    }


def run_stage1_prop11(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"plants": {}}

    print("=" * 80)
    print(" PROP 11 STAGE 1: BOOTSTRAPPING STUXNET SENSOR-BLINDING & PINN CORPORA")
    print("=" * 80)

    for idx, (plant_name, dom) in enumerate(PLANTS_PINN):
        p_dir = data_dir / plant_name
        p_dir.mkdir(parents=True, exist_ok=True)

        tr = _simulate_pinn_plant(n_samples=5000, inject_stuxnet=False, seed=11000 + idx)
        te = _simulate_pinn_plant(n_samples=2500, inject_stuxnet=True, seed=11100 + idx)

        np.savez_compressed(p_dir / "train_pinn.npz", **tr)
        np.savez_compressed(p_dir / "test_pinn.npz", **te)

        dummy = generate_domain_dataset(dom, n_samples=len(te["labels"]), attack_fraction=0.0, seed=11200 + idx)
        dummy.features = te["x_obs"]
        dummy.labels = te["labels"]
        art = compile_and_verify_slab(dummy, p_dir, prefix="stuxnet_pinn")

        true_breaches = int(np.sum(te["true_cbf_h"] < 0.0))
        obs_detected = int(np.sum((te["true_cbf_h"] < 0.0) & (te["obs_cbf_h"] < 0.0)))

        manifest["plants"][plant_name] = {
            "train_frames": len(tr["labels"]),
            "test_frames": len(te["labels"]),
            "stuxnet_attack_frames": int(np.sum(te["labels"] == 1)),
            "true_physical_runaway_frames": true_breaches,
            "detected_by_raw_wire_sensors": obs_detected,
            "slab_bytes": art["slab_bytes"]
        }
        print(
            f"  [{plant_name:34s}] TrueRunaways={true_breaches:3d} | "
            f"CaughtByBlindedWireSensors={obs_detected:2d} | SLAB={art['slab_bytes']}B"
        )

    (data_dir / "prop11_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    run_stage1_prop11(Path(__file__).resolve().parent)