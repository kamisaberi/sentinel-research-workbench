#!/usr/bin/env python3
"""
prop20_neural_to_ebpf_jit_distillation/stage1_generate_zeroday_volumetric_floods.py
Stage 1 (Zero-Day Exploit Flood & Sparse Hyper-Rectangle Residual Signature Generator):
Simulates a high-velocity zero-day attack wave across all 5 domain cartridges where an adversary
launches a novel multi-feature exploit flood (characterized by a specific 3-register predicate
signature on channels c_1, c_2, c_3).
Compiles authentic binary .slab (0x534C4142) and .pcap artifacts.
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np

from core.physics_ode_simulators import generate_domain_dataset
from core.artifact_bootstrapper import compile_and_verify_slab


DOMAINS = ["ics", "aerospace", "net", "motion", "vision"]
SIGNATURE_COLS = {
    "ics": [4, 5, 15],
    "aerospace": [6, 13, 14],
    "net": [0, 2, 10],
    "motion": [0, 2, 15],
    "vision": [0, 2, 5]
}


def run_stage1_prop20(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"domains": {}}

    print("=" * 80)
    print(" PROP 20 STAGE 1: BOOTSTRAPPING ZERO-DAY FLOOD & RESIDUAL DISTILLATION CORPORA")
    print("=" * 80)

    for idx, dom in enumerate(DOMAINS):
        d_dir = data_dir / dom
        d_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(20000 + idx)

        tr = generate_domain_dataset(dom, n_samples=5000, attack_fraction=0.0, seed=20100 + idx)
        te = generate_domain_dataset(dom, n_samples=3000, attack_fraction=0.0, seed=20200 + idx)

        x_te = te.features.copy()
        y_te = np.zeros(len(x_te), dtype=np.int64)
        sig_cols = SIGNATURE_COLS[dom]

        # Inject 1,000 Zero-Day Flood Packets carrying a deterministic 3-feature exploit signature
        atk_idx = rng.choice(np.arange(100, len(x_te)), size=1000, replace=False)
        y_te[atk_idx] = 1
        sig_values = np.array([3.15, -2.85, 3.40], dtype=np.float32)
        for c_i, col in enumerate(sig_cols):
            x_te[atk_idx, col] = sig_values[c_i] + rng.normal(0.0, 0.08, size=len(atk_idx)).astype(np.float32)

        te.features = x_te
        te.labels = y_te

        np.savez_compressed(d_dir / "train_clean.npz", features=tr.features)
        np.savez_compressed(
            d_dir / "test_flood.npz",
            features=x_te,
            labels=y_te,
            sig_cols=np.array(sig_cols, dtype=np.int64)
        )

        art = compile_and_verify_slab(te, d_dir, prefix="zeroday_flood")
        manifest["domains"][dom] = {
            "signature_channels": sig_cols,
            "train_frames": len(tr.features),
            "test_frames": len(x_te),
            "zeroday_flood_packets": int(np.sum(y_te == 1)),
            "slab_bytes": art["slab_bytes"]
        }
        print(
            f"  [{dom.upper():9s}] Train=5000 | Test=3000 (Zero-Day Flood Packets={int(np.sum(y_te==1))}, "
            f"SigCols={sig_cols}) | SLAB={art['slab_bytes']}B"
        )

    (data_dir / "prop20_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    run_stage1_prop20(Path(__file__).resolve().parent)