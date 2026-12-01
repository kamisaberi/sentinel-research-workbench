#!/usr/bin/env python3
"""
prop01_neuro_symbolic_cbf_dl/stage1_generate_datasets.py
Stage 1 (CRISP-ML(Q) Data & Tensor Engineering):
Bootstraps Train (Benign), Validation (Benign + Golden Attacks), and Test (Multi-Attack)
datasets from zero across all 5 Blackbox Sentinel domains (ics, aerospace, net, motion, vision),
compiling authentic .pcap and binary .slab (0x534C4142) artifacts.
"""

import json
from pathlib import Path
import numpy as np

from core.physics_ode_simulators import generate_domain_dataset, SENSOR_CATALOG_16
from core.artifact_bootstrapper import compile_and_verify_slab


DOMAINS = ["ics", "aerospace", "net", "motion", "vision"]


def run_stage1(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"domains": {}, "total_frames": 0}

    print("=" * 80)
    print(" STAGE 1: COLD-START MULTI-DOMAIN TELEMETRY, .PCAP & .SLAB BOOTSTRAPPING")
    print("=" * 80)

    for idx, dom in enumerate(DOMAINS):
        dom_dir = data_dir / dom
        dom_dir.mkdir(parents=True, exist_ok=True)

        # 1. Clean Benign Training Split (N=6000) for Deep Autoencoder self-supervised training
        train_batch = generate_domain_dataset(dom, n_samples=6000, attack_fraction=0.0, seed=100 + idx)
        # 2. Validation & Golden-Attack Calibration Split (N=2000, 15% attacks)
        val_batch = generate_domain_dataset(dom, n_samples=2000, attack_fraction=0.15, seed=200 + idx)
        # 3. Full Multi-Vector Test Split (N=4000, 30% attacks across Classes 1..5)
        test_batch = generate_domain_dataset(dom, n_samples=4000, attack_fraction=0.30, seed=300 + idx)

        # Save compressed NumPy tensor archives for fast Stage 2/3 loading
        for split_name, b in [("train", train_batch), ("val", val_batch), ("test", test_batch)]:
            np.savez_compressed(
                dom_dir / f"{split_name}_tensors.npz",
                timestamps_ns=b.timestamps_ns,
                features=b.features,
                labels=b.labels,
                cbf_h=b.cbf_h,
                cbf_derivative=b.cbf_derivative,
                attack_sensor_mask=b.attack_sensor_mask
            )

        # Compile authentic .csv, .pcap, and binary .slab (0x534C4142) via sentinel-artifact
        art_info = compile_and_verify_slab(test_batch, dom_dir, prefix="test_corpus")
        n_dom_frames = len(train_batch.labels) + len(val_batch.labels) + len(test_batch.labels)
        manifest["total_frames"] += n_dom_frames
        manifest["domains"][dom] = {
            "sensors": SENSOR_CATALOG_16[dom],
            "train_frames": len(train_batch.labels),
            "val_frames": len(val_batch.labels),
            "test_frames": len(test_batch.labels),
            "test_attack_frames": int(np.sum(test_batch.labels > 0)),
            "test_cbf_breach_frames": int(np.sum(test_batch.cbf_derivative < 0)),
            "artifacts": art_info
        }

        print(
            f"  [{dom.upper():9s}] Train={len(train_batch.labels):4d} | Val={len(val_batch.labels):4d} | "
            f"Test={len(test_batch.labels):4d} (Attacks={int(np.sum(test_batch.labels > 0)):4d}, "
            f"CBF-Breaches={int(np.sum(test_batch.cbf_derivative < 0)):3d}) | "
            f"SLAB={art_info['slab_bytes']}B | PCAP={art_info['pcap_bytes']}B"
        )

    manifest_path = data_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[OK] Stage 1 Complete: {manifest['total_frames']:,} total multi-sensor frames & binary .slab/.pcap corpora generated.")
    return manifest


if __name__ == "__main__":
    run_stage1(Path(__file__).resolve().parent)