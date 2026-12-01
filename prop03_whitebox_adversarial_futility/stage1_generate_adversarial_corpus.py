#!/usr/bin/env python3
"""
prop03_whitebox_adversarial_futility/stage1_generate_adversarial_corpus.py
Stage 1 (Adversarial Evaluation Corpus & Physical Safety Target Generation):
Synthesizes benign training telemetry (N=6000) and safety-violating target attack frames
(N=3000) across all 5 domains, compiling authentic .pcap and binary .slab (0x534C4142) vaults.
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np

from core.physics_ode_simulators import generate_domain_dataset
from core.artifact_bootstrapper import compile_and_verify_slab


DOMAINS = ["ics", "aerospace", "net", "motion", "vision"]


def run_stage1_prop03(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"domains": {}}

    print("=" * 80)
    print(" PROP 03 STAGE 1: BOOTSTRAPPING WHITE-BOX ADVERSARIAL EVALUATION CORPORA")
    print("=" * 80)

    for idx, dom in enumerate(DOMAINS):
        dom_dir = data_dir / dom
        dom_dir.mkdir(parents=True, exist_ok=True)

        train_b = generate_domain_dataset(dom, n_samples=6000, attack_fraction=0.0, seed=3000 + idx)
        eval_b = generate_domain_dataset(dom, n_samples=3000, attack_fraction=0.40, seed=3100 + idx)

        np.savez_compressed(dom_dir / "train_clean.npz", features=train_b.features, labels=train_b.labels)
        np.savez_compressed(
            dom_dir / "eval_targets.npz",
            features=eval_b.features,
            labels=eval_b.labels,
            cbf_h=eval_b.cbf_h,
            cbf_derivative=eval_b.cbf_derivative
        )

        art = compile_and_verify_slab(eval_b, dom_dir, prefix="adv_target")
        manifest["domains"][dom] = {
            "train_frames": len(train_b.labels),
            "eval_frames": len(eval_b.labels),
            "attack_frames": int(np.sum(eval_b.labels > 0)),
            "cbf_breach_frames": int(np.sum(eval_b.cbf_derivative < 0.0)),
            "slab_bytes": art["slab_bytes"]
        }
        print(
            f"  [{dom.upper():9s}] Train={len(train_b.labels)} | Eval={len(eval_b.labels)} "
            f"(Attacks={int(np.sum(eval_b.labels > 0))}, CBF-Breaches={int(np.sum(eval_b.cbf_derivative < 0.0))}) | "
            f"SLAB={art['slab_bytes']}B"
        )

    (data_dir / "prop03_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    run_stage1_prop03(Path(__file__).resolve().parent)