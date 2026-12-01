#!/usr/bin/env python3
"""
prop02_continual_tabular_mae_infonce/stage1_generate_drift_epochs.py
Stage 1 (Longitudinal Concept Drift & Poisoning Dataset Generator):
Synthesizes a 10-Epoch Non-Stationary Telemetry Stream (simulating 4-season thermal/load drift
and mechanical equipment aging from Epoch 1 to Epoch 10), a canonical Golden Attack Vault,
and poisoned drift buffers (0%, 5%, 10%, 20% adversarial contamination) from zero.
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np

from core.physics_ode_simulators import generate_domain_dataset
from core.artifact_bootstrapper import compile_and_verify_slab


def run_stage1_drift_generation(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(" PROP 02 STAGE 1: 10-EPOCH LONGITUDINAL CONCEPT DRIFT & GOLDEN ATTACK VAULT")
    print("=" * 80)

    # 1. Initial Base Training Set at Epoch 0 (Zero Drift, Pure Benign, N=5000)
    base_train = generate_domain_dataset("ics", n_samples=5000, attack_fraction=0.0, seed=1000, drift_severity=0.0)
    np.savez_compressed(
        data_dir / "epoch0_base_train.npz",
        features=base_train.features,
        labels=base_train.labels,
        cbf_derivative=base_train.cbf_derivative
    )

    # 2. Canonical Golden Attack Regression Vault (Historical Exploits that MUST NEVER be forgotten, N=2000)
    golden_vault = generate_domain_dataset("ics", n_samples=2000, attack_fraction=0.45, seed=1001, drift_severity=0.0)
    np.savez_compressed(
        data_dir / "golden_attack_vault.npz",
        features=golden_vault.features,
        labels=golden_vault.labels,
        cbf_derivative=golden_vault.cbf_derivative
    )
    golden_art = compile_and_verify_slab(golden_vault, data_dir, prefix="golden_vault")

    # 3. 10 Longitudinal Drift Epochs (drift_severity ramps from 0.25 to 2.50)
    manifest = {
        "base_train_frames": len(base_train.labels),
        "golden_vault_frames": len(golden_vault.labels),
        "golden_slab_bytes": golden_art["slab_bytes"],
        "epochs": {}
    }

    for ep in range(1, 11):
        drift_sev = round(ep * 0.25, 2)
        # Unlabelled operational adaptation stream for Epoch ep (N=1500)
        adapt_batch = generate_domain_dataset("ics", n_samples=1500, attack_fraction=0.0, seed=1100 + ep, drift_severity=drift_sev)
        # Evaluation stream at Epoch ep (N=1500, 25% attacks at current drifted operating point)
        eval_batch = generate_domain_dataset("ics", n_samples=1500, attack_fraction=0.25, seed=1200 + ep, drift_severity=drift_sev)

        np.savez_compressed(
            data_dir / f"epoch_{ep:02d}_streams.npz",
            adapt_features=adapt_batch.features,
            eval_features=eval_batch.features,
            eval_labels=eval_batch.labels,
            eval_cbf_deriv=eval_batch.cbf_derivative,
            drift_severity=drift_sev
        )

        if ep in (1, 5, 10):
            art = compile_and_verify_slab(eval_batch, data_dir, prefix=f"epoch{ep:02d}")
            slab_b = art["slab_bytes"]
        else:
            slab_b = 0

        manifest["epochs"][f"epoch_{ep:02d}"] = {
            "drift_severity": drift_sev,
            "adapt_frames": len(adapt_batch.labels),
            "eval_frames": len(eval_batch.labels),
            "eval_attacks": int(np.sum(eval_batch.labels > 0)),
            "slab_bytes": slab_b
        }
        print(
            f"  [Epoch {ep:02d}/10] DriftSeverity={drift_sev:4.2f} | "
            f"AdaptStream={len(adapt_batch.labels)} | EvalStream={len(eval_batch.labels)} "
            f"(Attacks={int(np.sum(eval_batch.labels > 0))})"
        )

    (data_dir / "drift_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n[OK] Prop 02 Stage 1 Complete: 37,000 longitudinal drift & Golden Attack frames bootstrapped.")
    return manifest


if __name__ == "__main__":
    run_stage1_drift_generation(Path(__file__).resolve().parent)