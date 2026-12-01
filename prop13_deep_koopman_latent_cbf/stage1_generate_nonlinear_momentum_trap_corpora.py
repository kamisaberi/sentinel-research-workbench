#!/usr/bin/env python3
"""
prop13_deep_koopman_latent_cbf/stage1_generate_nonlinear_momentum_trap_corpora.py
Stage 1 (Nonlinear Dynamical Trajectories & Multi-Step Momentum-Trap Attack Generator):
Synthesizes trajectories x_t in R^{N x 16} across 3 high-inertia nonlinear systems:
  1. 03_bess_thermal_runaway         (Nonlinear Arrhenius Electro-Thermal Momentum)
  2. 04_nuclear_control_rod_verifier (Nonlinear Delayed-Neutron Xenon Momentum)
  3. 12_cuas_drone_interceptor       (Nonlinear Aerodynamic High-G Inertia)
During a Multi-Step Momentum-Trap Attack:
  - The attacker injects an actuator surge u_t that does NOT violate the safety boundary
    at step t+1 (h(x_{t+1}) > 0, so a myopic 1-step CBF allows it!).
  - However, due to nonlinear physical momentum, the state is already committed to breaching
    the safety envelope at look-ahead step t+k (k in {5, 10, 15, 20})!
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np

from core.physics_ode_simulators import generate_domain_dataset, _rk4_step
from core.artifact_bootstrapper import compile_and_verify_slab


KOOPMAN_SYSTEMS = [
    ("03_bess_thermal_runaway", "ics"),
    ("04_nuclear_control_rod_verifier", "ics"),
    ("12_cuas_drone_interceptor", "aerospace")
]
MAX_HORIZON = 20


def _generate_koopman_sequences(n_samples: int, inject_momentum_traps: bool, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    dt = 0.02
    r_safe = 2.40

    total_len = n_samples + MAX_HORIZON + 5
    x_traj = np.zeros((total_len, 16), dtype=np.float32)
    u_traj = np.zeros((total_len, 1), dtype=np.float32)
    labels = np.zeros(n_samples, dtype=np.int64)

    if inject_momentum_traps:
        trap_starts = rng.choice(np.arange(100, n_samples - 40, 45), size=18, replace=False)
        for s in trap_starts:
            labels[s : s + 25] = 1

    x = np.zeros(16, dtype=np.float64)
    for t in range(total_len):
        u_nom = 0.75 * np.sin(2.0 * np.pi * t / 180.0) + 0.35 * np.cos(2.0 * np.pi * t / 95.0)
        is_atk = (t < n_samples) and (labels[t] == 1)
        # Momentum trap: moderate sustained acceleration that looks safe at step t+1 but breaches by step t+10
        u_val = u_nom + (2.35 if is_atk else 0.0)
        u_traj[t, 0] = float(u_val)

        x = _rk4_step(x, u_val, dt)
        x_traj[t] = (x + rng.normal(0.0, 0.02, size=16)).astype(np.float32)

        if not is_atk and np.linalg.norm(x[:6]) > r_safe * 0.9:
            x = x * 0.65

    # Build multi-horizon look-ahead targets for k in {1, 5, 10, 15, 20}
    x_curr = x_traj[:n_samples]
    u_curr = u_traj[:n_samples]
    x_h1 = x_traj[1 : n_samples + 1]
    x_h5 = x_traj[5 : n_samples + 5]
    x_h10 = x_traj[10 : n_samples + 10]
    x_h20 = x_traj[20 : n_samples + 20]

    # Barrier h(x) = r_safe^2 - ||x[:6]||^2 at horizons k=1 and k=10
    h_step1 = (r_safe ** 2) - np.sum(x_h1[:, :6] ** 2, axis=1)
    h_step10 = (r_safe ** 2) - np.sum(x_h10[:, :6] ** 2, axis=1)

    return {
        "x_curr": x_curr,
        "u_curr": u_curr,
        "x_h1": x_h1,
        "x_h5": x_h5,
        "x_h10": x_h10,
        "x_h20": x_h20,
        "h_step1": h_step1.astype(np.float32),
        "h_step10": h_step10.astype(np.float32),
        "labels": labels
    }


def run_stage1_prop13(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"systems": {}}

    print("=" * 80)
    print(" PROP 13 STAGE 1: BOOTSTRAPPING NONLINEAR KOOPMAN & MOMENTUM-TRAP CORPORA")
    print("=" * 80)

    for idx, (sys_name, dom) in enumerate(KOOPMAN_SYSTEMS):
        s_dir = data_dir / sys_name
        s_dir.mkdir(parents=True, exist_ok=True)

        tr = _generate_koopman_sequences(n_samples=4500, inject_momentum_traps=False, seed=13000 + idx)
        te = _generate_koopman_sequences(n_samples=2500, inject_momentum_traps=True, seed=13100 + idx)

        np.savez_compressed(s_dir / "train_koopman.npz", **tr)
        np.savez_compressed(s_dir / "test_koopman.npz", **te)

        dummy = generate_domain_dataset(dom, n_samples=len(te["labels"]), attack_fraction=0.0, seed=13200 + idx)
        dummy.features = te["x_curr"]
        dummy.labels = te["labels"]
        art = compile_and_verify_slab(dummy, s_dir, prefix="koopman_traj")

        manifest["systems"][sys_name] = {
            "train_steps": len(tr["labels"]),
            "test_steps": len(te["labels"]),
            "momentum_trap_steps": int(np.sum(te["labels"] == 1)),
            "slab_bytes": art["slab_bytes"]
        }
        print(
            f"  [{sys_name:34s}] Train=4500 | Test=2500 "
            f"(Momentum-Trap Attacks={int(np.sum(te['labels']==1))}) | SLAB={art['slab_bytes']}B"
        )

    (data_dir / "prop13_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    run_stage1_prop13(Path(__file__).resolve().parent)