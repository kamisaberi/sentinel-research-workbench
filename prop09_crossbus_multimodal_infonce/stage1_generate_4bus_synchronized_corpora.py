#!/usr/bin/env python3
"""
prop09_crossbus_multimodal_infonce/stage1_generate_4bus_synchronized_corpora.py
Stage 1 (4-Bus Synchronized Multimodal Telemetry & Single-Bus MitM Deception Generator):
Models the 4 physical buses of blackbox-sentinel's IngressManager:
  - Bus A (Cols 0..3): Ethernet Raw L2 / TCP Telecontrol Commands (Modbus, GOOSE, EtherCAT)
  - Bus B (Cols 4..7): SocketCAN (vcan) CAN-FD Actuator Torque & RPM Feedback
  - Bus C (Cols 8..11): POSIX /dev/shm (MOT1/VIS1) 10 kHz Joint & Encoder Kinematics
  - Bus D (Cols 12..15): V4L2 Optical / Thermal Camera Motion & Luma Feedback
During honest operation, all 4 buses are physically coupled by a shared latent plant trajectory.
During a Single-Bus Man-in-the-Middle (MitM) Deception Attack, the adversary spoofs Bus A
(reporting nominal/healthy fake telemetry on the network) while Bus B, Bus C, and Bus D
reflect the true physical runaway of the machinery!
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np

from core.physics_ode_simulators import generate_domain_dataset
from core.artifact_bootstrapper import compile_and_verify_slab


SCENARIOS_4BUS = [
    ("Substation_GOOSE_vs_Breaker", "ics"),
    ("Surgical_Robot_TSN_vs_Endoscope", "motion"),
    ("Autonomous_Vehicle_CAN_vs_DMS", "vision"),
    ("UAV_Swarm_STANAG_vs_IMU", "aerospace")
]


def _generate_4bus_dataset(n_samples: int, include_mitm: bool, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 35 * np.pi, n_samples)

    # Shared 4D latent physical plant state z_true(t) driving all 4 physical buses
    z_true = np.stack([
        np.sin(t) + 0.3 * np.cos(2.1 * t),
        np.cos(t) - 0.25 * np.sin(1.7 * t),
        0.8 * np.sin(0.5 * t + 0.4),
        0.7 * np.cos(0.8 * t - 0.6)
    ], axis=1).astype(np.float32)

    rng_proj = np.random.default_rng(9000 + (seed % 10))
    w_a = rng_proj.normal(0.0, 0.85, size=(4, 4)).astype(np.float32)
    w_b = rng_proj.normal(0.0, 0.85, size=(4, 4)).astype(np.float32)
    w_c = rng_proj.normal(0.0, 0.85, size=(4, 4)).astype(np.float32)
    w_d = rng_proj.normal(0.0, 0.85, size=(4, 4)).astype(np.float32)

    bus_a = z_true @ w_a + 0.15 * np.tanh(z_true @ w_a) + rng.normal(0.0, 0.04, size=(n_samples, 4)).astype(np.float32)
    bus_b = z_true @ w_b + 0.15 * np.sin(z_true @ w_b) + rng.normal(0.0, 0.04, size=(n_samples, 4)).astype(np.float32)
    bus_c = z_true @ w_c + 0.15 * np.cos(z_true @ w_c) + rng.normal(0.0, 0.04, size=(n_samples, 4)).astype(np.float32)
    bus_d = z_true @ w_d + 0.15 * np.tanh(z_true @ w_d) + rng.normal(0.0, 0.04, size=(n_samples, 4)).astype(np.float32)

    labels = np.zeros(n_samples, dtype=np.int64)

    if include_mitm:
        # Inject 900 Single-Bus MitM Deception frames:
        # Bus A (Network) lies by replaying valid historical on-manifold states from (t - 80),
        # while physical Buses B (CAN-FD), C (ShmRing), and D (Optical V4L2) experience an inverted physical state!
        # An isolated Bus-A network IDS sees 100% valid on-manifold Bus-A traffic (zero anomaly!),
        # whereas Cross-Bus InfoNCE immediately detects the broken hyperspherical alignment between Bus A and Buses B/C/D!
        atk_idx = rng.choice(np.arange(120, n_samples - 10), size=900, replace=False)
        labels[atk_idx] = 1
        bus_a[atk_idx] = bus_a[atk_idx - 80] + rng.normal(0.0, 0.02, size=(len(atk_idx), 4)).astype(np.float32)
        bus_b[atk_idx] = -1.15 * bus_b[atk_idx]
        bus_c[atk_idx] = -1.15 * bus_c[atk_idx]
        bus_d[atk_idx] = -1.15 * bus_d[atk_idx]

    features = np.concatenate([bus_a, bus_b, bus_c, bus_d], axis=1).astype(np.float32)
    return {"features": features, "labels": labels}


def run_stage1_prop09(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"scenarios": {}}

    print("=" * 80)
    print(" PROP 09 STAGE 1: BOOTSTRAPPING 4-BUS SYNCHRONIZED MULTIMODAL TELEMETRY CORPORA")
    print("=" * 80)

    for idx, (scen_name, dom) in enumerate(SCENARIOS_4BUS):
        s_dir = data_dir / scen_name
        s_dir.mkdir(parents=True, exist_ok=True)

        tr = _generate_4bus_dataset(n_samples=5000, include_mitm=False, seed=9100 + idx)
        te = _generate_4bus_dataset(n_samples=3000, include_mitm=True, seed=9200 + idx)

        np.savez_compressed(s_dir / "train_4bus.npz", features=tr["features"])
        np.savez_compressed(s_dir / "test_4bus.npz", features=te["features"], labels=te["labels"])

        dummy = generate_domain_dataset(dom, n_samples=len(te["labels"]), attack_fraction=0.0, seed=9300 + idx)
        dummy.features = te["features"]
        dummy.labels = te["labels"]
        art = compile_and_verify_slab(dummy, s_dir, prefix="multimodal_4bus")

        manifest["scenarios"][scen_name] = {
            "domain": dom,
            "train_frames": len(tr["features"]),
            "test_frames": len(te["labels"]),
            "single_bus_mitm_attacks": int(np.sum(te["labels"] == 1)),
            "slab_bytes": art["slab_bytes"]
        }
        print(
            f"  [{scen_name:32s}] Train=5000 | Test=3000 (Single-Bus MitM Deceptions={int(np.sum(te['labels']==1))}) | "
            f"SLAB={art['slab_bytes']}B"
        )

    (data_dir / "prop09_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    run_stage1_prop09(Path(__file__).resolve().parent)