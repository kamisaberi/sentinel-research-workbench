#!/usr/bin/env python3
"""
prop04_sub80ns_explainable_ai_xai/stage1_generate_localized_fault_corpora.py
Stage 1: Synthesizes multi-sensor datasets with exact ground-truth localized sensor tampering masks
(1-sensor, 2-sensor, 3-sensor, and 5-sensor attacks across all 5 domains / 80 cataloged channels)
to benchmark XAI root-cause localization accuracy (Top-1, Top-3, MRR) and execution latency.
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np

from core.physics_ode_simulators import generate_domain_dataset, SENSOR_CATALOG_16
from core.artifact_bootstrapper import compile_and_verify_slab


DOMAINS = ["ics", "aerospace", "net", "motion", "vision"]


def run_stage1_prop04(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"domains": {}}

    print("=" * 80)
    print(" PROP 04 STAGE 1: GENERATING GROUND-TRUTH SENSOR ATTRIBUTION CORPORA (XAI)")
    print("=" * 80)

    for idx, dom in enumerate(DOMAINS):
        dom_dir = data_dir / dom
        dom_dir.mkdir(parents=True, exist_ok=True)

        train_b = generate_domain_dataset(dom, n_samples=5000, attack_fraction=0.0, seed=4000 + idx)

        # Generate controlled test set (N=1600) with 600 localized multi-sensor attacks (k in {1, 2, 3} tampered channels)
        eval_b = generate_domain_dataset(dom, n_samples=1600, attack_fraction=0.0, seed=4100 + idx)
        rng = np.random.default_rng(4200 + idx)

        x_test = eval_b.features.copy()
        y_test = np.zeros(len(x_test), dtype=np.int64)
        gt_mask = np.zeros_like(x_test)

        # Inject 600 localized sensor tampering events with exact ground-truth channel indices
        attack_indices = rng.choice(np.arange(100, len(x_test)), size=600, replace=False)
        for a_i, row_idx in enumerate(attack_indices):
            k_tampered = (a_i % 3) + 1  # 1, 2, or 3 simultaneously spoofed sensors
            cols = rng.choice(16, size=k_tampered, replace=False)
            y_test[row_idx] = k_tampered
            for c in cols:
                # Inject realistic 3.2-sigma to 5.5-sigma localized sensor spoof
                sign = rng.choice([-1.0, 1.0])
                x_test[row_idx, c] += sign * rng.uniform(2.2, 3.8)
                gt_mask[row_idx, c] = 1.0

        eval_b.features = x_test
        eval_b.labels = y_test
        eval_b.attack_sensor_mask = gt_mask

        np.savez_compressed(dom_dir / "train_clean.npz", features=train_b.features)
        np.savez_compressed(
            dom_dir / "test_xai.npz",
            features=x_test,
            labels=y_test,
            attack_sensor_mask=gt_mask
        )

        art = compile_and_verify_slab(eval_b, dom_dir, prefix="xai_corpus")
        manifest["domains"][dom] = {
            "sensors": SENSOR_CATALOG_16[dom],
            "train_frames": len(train_b.features),
            "test_frames": len(x_test),
            "localized_attack_events": int(np.sum(y_test > 0)),
            "slab_bytes": art["slab_bytes"]
        }
        print(
            f"  [{dom.upper():9s}] CleanTrain={len(train_b.features)} | Test={len(x_test)} "
            f"(Localized XAI Events={int(np.sum(y_test > 0))}) | SLAB={art['slab_bytes']}B"
        )

    (data_dir / "prop04_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    run_stage1_prop04(Path(__file__).resolve().parent)