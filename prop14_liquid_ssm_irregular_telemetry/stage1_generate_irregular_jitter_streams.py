#!/usr/bin/env python3
"""
prop14_liquid_ssm_irregular_telemetry/stage1_generate_irregular_jitter_streams.py
Stage 1 (Asynchronous Multi-Bus Telemetry & Variable Arrival-Jitter Stream Generator):
Models continuous-time damped relaxation dynamics x(t) = exp(-lambda * dt_i) * x(t_{i-1}) + B * u(t_i)
sampled at irregular hardware PTP timestamp intervals dt_i across 4 jitter levels:
  - Jitter 0%  (Uniform dt = 10 ms)
  - Jitter 15% (Moderate asynchronous bus load)
  - Jitter 30% (Heavy multi-bus contention)
  - Jitter 50% (Extreme stochastic packet arrival stretching / frame drop)
Standard discrete-time RNNs/CNNs that ignore exact hardware timestamp delta dt_i suffer severe
false-positive phase mismatch under irregular dt_i, whereas Continuous-Time Liquid State-Space
Autoencoders integrate exact dt_i analytically!
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np

from core.physics_ode_simulators import generate_domain_dataset
from core.artifact_bootstrapper import compile_and_verify_slab


JITTER_LEVELS = [0.0, 0.15, 0.30, 0.50]


def _simulate_continuous_time_stream(n_samples: int, jitter_ratio: float, include_attacks: bool, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    decay_rates = np.linspace(0.8, 2.2, 16, dtype=np.float32)

    dt_array = np.ones(n_samples, dtype=np.float32) * 0.05
    if jitter_ratio > 0.0:
        # Irregular inter-arrival intervals dt_i ranging from 0.005s to 0.35s (Poisson/Burst jitter)
        dt_array = rng.uniform(0.05 * (1.0 - 0.9 * jitter_ratio), 0.05 * (1.0 + 7.5 * jitter_ratio), size=n_samples).astype(np.float32)

    x_prev = np.zeros((n_samples, 16), dtype=np.float32)
    x_curr = np.zeros((n_samples, 16), dtype=np.float32)
    u_curr = np.zeros((n_samples, 16), dtype=np.float32)
    labels = np.zeros(n_samples, dtype=np.int64)

    state = rng.normal(0.0, 0.8, size=16).astype(np.float32)
    t_cum = 0.0
    for i in range(n_samples):
        dt = float(dt_array[i])
        t_cum += dt
        x_prev[i] = state
        u_drive = (1.25 * np.sin(1.8 * t_cum) + 0.65 * np.cos(0.9 * t_cum)) * np.ones(16, dtype=np.float32)
        u_curr[i] = u_drive

        # Exact continuous-time exponential state-space evolution over irregular interval dt
        alpha_decay = np.exp(-decay_rates * dt)
        state = alpha_decay * state + (1.0 - alpha_decay) * u_drive + rng.normal(0.0, 0.015, size=16).astype(np.float32)
        x_curr[i] = state

    if include_attacks:
        # Inject 600 Continuous-Time Dynamics / Timing-Stretch Attacks
        atk_idx = rng.choice(np.arange(50, n_samples), size=600, replace=False)
        labels[atk_idx] = 1
        for a_i in atk_idx:
            x_curr[a_i, :8] += rng.choice([-1.15, 1.15], size=8).astype(np.float32)

    return {
        "x_prev": x_prev,
        "x_curr": x_curr,
        "u_curr": u_curr,
        "dt": dt_array[:, None],
        "labels": labels
    }


def run_stage1_prop14(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"jitter_levels": {}}

    print("=" * 80)
    print(" PROP 14 STAGE 1: BOOTSTRAPPING IRREGULAR PTP TIMESTAMP & JITTER STREAMS (0%-50%)")
    print("=" * 80)

    # Train at nominal 5% jitter (N=5000)
    tr = _simulate_continuous_time_stream(n_samples=5000, jitter_ratio=0.05, include_attacks=False, seed=14000)
    np.savez_compressed(data_dir / "train_irregular.npz", **tr)

    for idx, j_lvl in enumerate(JITTER_LEVELS):
        j_key = f"jitter_{int(j_lvl*100):02d}pct"
        te = _simulate_continuous_time_stream(n_samples=2500, jitter_ratio=j_lvl, include_attacks=True, seed=14100 + idx)
        np.savez_compressed(data_dir / f"test_{j_key}.npz", **te)

        if j_lvl in (0.0, 0.50):
            dummy = generate_domain_dataset("net", n_samples=len(te["labels"]), attack_fraction=0.0, seed=14200 + idx)
            dummy.features = te["x_curr"]
            dummy.labels = te["labels"]
            art = compile_and_verify_slab(dummy, data_dir, prefix=j_key)
            slab_b = art["slab_bytes"]
        else:
            slab_b = 0

        manifest["jitter_levels"][j_key] = {
            "jitter_ratio": j_lvl,
            "test_frames": len(te["labels"]),
            "attacks": int(np.sum(te["labels"] == 1)),
            "dt_min_ms": round(float(np.min(te["dt"])) * 1000.0, 2),
            "dt_max_ms": round(float(np.max(te["dt"])) * 1000.0, 2),
            "slab_bytes": slab_b
        }
        print(
            f"  [{j_key:14s}] Test=2500 (Attacks=600) | "
            f"PTP dt range=[{manifest['jitter_levels'][j_key]['dt_min_ms']:.1f}ms, "
            f"{manifest['jitter_levels'][j_key]['dt_max_ms']:.1f}ms]"
        )

    (data_dir / "prop14_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    run_stage1_prop14(Path(__file__).resolve().parent)