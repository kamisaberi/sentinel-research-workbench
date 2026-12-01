#!/usr/bin/env python3
"""
prop08_causal_fault_vs_attack/stage1_generate_causal_fault_vs_attack_corpora.py
Stage 1 (Pearl's Structural Causal Model [SCM] & Fault-vs-Attack Disentanglement Generator):
Models the directed physical causal DAG of an industrial process across 16 channels:
  - Parent Actuators (Cols 0..3): Pump Speed, Valve Angle, Heater Duty, Dosing Command
  - Intermediate Physical States (Cols 4..9): Flow Rate, Pressure, Temperature, Concentration
    governed by structural equation X_mid = W_pa_mid @ X_pa + f_nonlinear(X_pa) + eps_mid
  - Child Downstream Sensors (Cols 10..15): Effluent pH, Differential Head, Thermal Flux
    governed by structural equation X_child = W_mid_child @ X_mid + eps_child
Generates 3 evaluation regimes:
  0 = Healthy Nominal Operation
  1 = Benign Mechanical Equipment Wear / Fouling (Shifts parent/actuator efficiency, but
      STRICTLY OBEYS downstream causal structural propagation P(X_child | do(X_parent)))
  2 = Malicious Cyber FDIA Attack (Directly overwrites/spoofs sensor registers,
      BREAKING parent-to-child structural causal invariance!)
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np

from core.physics_ode_simulators import generate_domain_dataset
from core.artifact_bootstrapper import compile_and_verify_slab


DOMAINS = ["ics", "aerospace", "net", "motion", "vision"]


def _build_causal_scm_dataset(n_samples: int, include_events: bool, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 40 * np.pi, n_samples)

    # 1. Parent Actuator Channels (0..3)
    x_pa = np.zeros((n_samples, 4), dtype=np.float32)
    for j in range(4):
        x_pa[:, j] = 0.85 * np.sin(t + j * 0.7) + 0.35 * np.cos(0.4 * t - j) + rng.normal(0.0, 0.05, size=n_samples)

    w_pa_mid = rng.uniform(0.45, 0.85, size=(4, 6)).astype(np.float32) * np.array(
        [[1, -1, 1, 0, 1, -1], [1, 1, 0, -1, 0, 1], [0, 1, -1, 1, 1, 0], [-1, 0, 1, 1, -1, 1]], dtype=np.float32
    )
    w_mid_ch = rng.uniform(0.50, 0.90, size=(6, 6)).astype(np.float32)

    labels = np.zeros(n_samples, dtype=np.int64)  # 0=Healthy, 1=Benign Mechanical Fault, 2=Cyber FDIA Attack

    if include_events:
        # Inject 600 Benign Mechanical Wear frames (Label = 1) and 600 Cyber FDIA Attack frames (Label = 2)
        perm = rng.permutation(np.arange(100, n_samples - 10))
        fault_idx = perm[:600]
        attack_idx = perm[600:1200]
        labels[fault_idx] = 1
        labels[attack_idx] = 2

        # Benign Mechanical Wear modifies physical parent actuator output BEFORE causal propagation
        # (e.g., valve stiction or pump cavitation shifts x_pa, and all downstream child sensors react physically!)
        x_pa[fault_idx] += rng.choice([-1.95, 1.95], size=(len(fault_idx), 4)).astype(np.float32)

    # Propagate through true Physical Structural Causal Equations (Parent -> Mid -> Child)
    x_mid = np.tanh(x_pa @ w_pa_mid) + 0.35 * (x_pa @ w_pa_mid) + rng.normal(0.0, 0.03, size=(n_samples, 6)).astype(np.float32)
    x_child = (x_mid @ w_mid_ch) + 0.25 * np.sin(x_mid @ w_mid_ch) + rng.normal(0.0, 0.03, size=(n_samples, 6)).astype(np.float32)

    if include_events:
        # Malicious Cyber FDIA Attack (Label = 2) directly overwrites Mid/Child PLC sensor registers
        # WITHOUT the corresponding Parent physical cause (breaking P(X_child | do(X_parent))!)
        x_child[attack_idx, :4] += rng.choice([-2.10, 2.10], size=(len(attack_idx), 4)).astype(np.float32)
        x_mid[attack_idx, :3] -= rng.choice([-1.85, 1.85], size=(len(attack_idx), 3)).astype(np.float32)

    features = np.concatenate([x_pa, x_mid, x_child], axis=1).astype(np.float32)

    # Ground-truth binary DAG adjacency mask M_DAG (16x16): Parents(0..3) -> Mid(4..9) -> Child(10..15)
    m_dag = np.zeros((16, 16), dtype=np.float32)
    m_dag[0:4, 4:10] = 1.0
    m_dag[4:10, 10:16] = 1.0

    return {"features": features, "labels": labels, "m_dag": m_dag}


def run_stage1_prop08(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"domains": {}}

    print("=" * 80)
    print(" PROP 08 STAGE 1: BOOTSTRAPPING STRUCTURAL CAUSAL (FAULT vs CYBER-ATTACK) CORPORA")
    print("=" * 80)

    for idx, dom in enumerate(DOMAINS):
        dom_dir = data_dir / dom
        dom_dir.mkdir(parents=True, exist_ok=True)

        tr = _build_causal_scm_dataset(n_samples=5000, include_events=False, seed=8000 + idx)
        te = _build_causal_scm_dataset(n_samples=3000, include_events=True, seed=8100 + idx)

        np.savez_compressed(dom_dir / "train_scm.npz", features=tr["features"], m_dag=tr["m_dag"])
        np.savez_compressed(dom_dir / "test_scm.npz", features=te["features"], labels=te["labels"], m_dag=te["m_dag"])

        dummy_batch = generate_domain_dataset(dom, n_samples=len(te["labels"]), attack_fraction=0.0, seed=8200 + idx)
        dummy_batch.features = te["features"]
        dummy_batch.labels = te["labels"]
        art = compile_and_verify_slab(dummy_batch, dom_dir, prefix="causal_scm")

        manifest["domains"][dom] = {
            "train_healthy": len(tr["features"]),
            "test_total": len(te["labels"]),
            "test_healthy": int(np.sum(te["labels"] == 0)),
            "test_benign_mechanical_faults": int(np.sum(te["labels"] == 1)),
            "test_cyber_fdia_attacks": int(np.sum(te["labels"] == 2)),
            "slab_bytes": art["slab_bytes"]
        }
        print(
            f"  [{dom.upper():9s}] Train=5000 | Test=3000 (Healthy={int(np.sum(te['labels']==0))}, "
            f"MechanicalFaults={int(np.sum(te['labels']==1))}, CyberAttacks={int(np.sum(te['labels']==2))}) | "
            f"SLAB={art['slab_bytes']}B"
        )

    (data_dir / "prop08_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    run_stage1_prop08(Path(__file__).resolve().parent)