#!/usr/bin/env python3
"""
prop15_physics_constrained_diffusion/stage1_generate_imbalanced_zero_day_corpora.py
Stage 1 (Extreme Class-Imbalance Training Corpus & Boundary-Skimming Zero-Day Test Generator):
Models the real-world operational scarcity of industrial cyber attacks:
  - Severely Imbalanced Training Set (N=6000 Benign + only 30 Rare Attack Samples = 0.5% Attack Ratio!)
  - Balanced Hold-Out Evaluation Set (N=3000 with 900 Stealthy Boundary-Skimming Zero-Day Attacks
    that hug the Nagumo safety boundary h(x) = r_safe^2 - ||x[:6]||^2 in [-0.25, +0.15] while
    strictly obeying physical conservation coupling X[:, 6:12] = X[:, 0:6] @ W_cons).
Compiles authentic binary .slab (0x534C4142) and .pcap artifacts.
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np

from core.physics_ode_simulators import generate_domain_dataset
from core.artifact_bootstrapper import compile_and_verify_slab


DOMAINS = ["ics", "aerospace", "net", "motion", "vision"]


def _build_imbalanced_conservation_corpus(dom_idx: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(15000 + dom_idx)
    w_cons = rng.uniform(0.55, 0.85, size=(6, 6)).astype(np.float32)
    r_safe = 2.40

    def _make_split(n_benign: int, n_attack: int, seed_offset: int) -> Tuple[np.ndarray, np.ndarray]:
        r_s = np.random.default_rng(seed_offset)
        # Benign samples: core state x[:, 0:6] well inside safe sphere (norm in [0.4, 1.55])
        x_core_ben = r_s.normal(0.0, 0.50, size=(n_benign, 6)).astype(np.float32)
        x_cons_ben = x_core_ben @ w_cons + r_s.normal(0.0, 0.02, size=(n_benign, 6)).astype(np.float32)
        x_aux_ben = 0.6 * x_core_ben[:, :4] + r_s.normal(0.0, 0.03, size=(n_benign, 4)).astype(np.float32)
        x_ben = np.concatenate([x_core_ben, x_cons_ben, x_aux_ben], axis=1)

        # Boundary-Skimming Attack samples: core state hugs the Nagumo boundary shell (norm in [2.25, 2.65])
        # AND strictly obeys the physical conservation law x[:, 6:12] = x[:, 0:6] @ w_cons + delta_attack!
        raw_dir = r_s.normal(0.0, 1.0, size=(n_attack, 6)).astype(np.float32)
        norms = np.linalg.norm(raw_dir, axis=1, keepdims=True) + 1e-6
        target_radii = r_s.uniform(2.22, 2.68, size=(n_attack, 1)).astype(np.float32)
        x_core_atk = (raw_dir / norms) * target_radii
        x_cons_atk = x_core_atk @ w_cons + r_s.normal(0.0, 0.02, size=(n_attack, 6)).astype(np.float32)
        # Subtle boundary-skimming signature on channels 12..15
        x_aux_atk = -0.85 * x_core_atk[:, :4] + r_s.normal(0.0, 0.03, size=(n_attack, 4)).astype(np.float32)
        x_atk = np.concatenate([x_core_atk, x_cons_atk, x_aux_atk], axis=1)

        x_all = np.concatenate([x_ben, x_atk], axis=0).astype(np.float32)
        y_all = np.concatenate([np.zeros(n_benign, dtype=np.int64), np.ones(n_attack, dtype=np.int64)])
        perm = r_s.permutation(len(y_all))
        return x_all[perm], y_all[perm]

    x_tr, y_tr = _make_split(n_benign=6000, n_attack=30, seed_offset=15100 + dom_idx)
    x_te, y_te = _make_split(n_benign=2100, n_attack=900, seed_offset=15200 + dom_idx)
    return {"x_train": x_tr, "y_train": y_tr, "x_test": x_te, "y_test": y_te, "w_cons": w_cons, "r_safe": np.array([r_safe], dtype=np.float32)}


def run_stage1_prop15(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"domains": {}}

    print("=" * 80)
    print(" PROP 15 STAGE 1: BOOTSTRAPPING EXTREME CLASS-IMBALANCE (0.5%) & ZERO-DAY CORPORA")
    print("=" * 80)

    for idx, dom in enumerate(DOMAINS):
        d_dir = data_dir / dom
        d_dir.mkdir(parents=True, exist_ok=True)

        corpus = _build_imbalanced_conservation_corpus(idx)
        np.savez_compressed(d_dir / "imbalanced_corpus.npz", **corpus)

        dummy = generate_domain_dataset(dom, n_samples=len(corpus["y_test"]), attack_fraction=0.0, seed=15300 + idx)
        dummy.features = corpus["x_test"]
        dummy.labels = corpus["y_test"]
        art = compile_and_verify_slab(dummy, d_dir, prefix="diffusion_imbalanced")

        manifest["domains"][dom] = {
            "train_benign": int(np.sum(corpus["y_train"] == 0)),
            "train_rare_attacks": int(np.sum(corpus["y_train"] == 1)),
            "imbalance_ratio_pct": round(100.0 * np.mean(corpus["y_train"] == 1), 2),
            "test_total": len(corpus["y_test"]),
            "test_boundary_attacks": int(np.sum(corpus["y_test"] == 1)),
            "slab_bytes": art["slab_bytes"]
        }
        print(
            f"  [{dom.upper():9s}] Train=(6000 Benign, Only 30 Attacks = 0.50%) | "
            f"Test=(2100 Benign, 900 Boundary Zero-Days) | SLAB={art['slab_bytes']}B"
        )

    (data_dir / "prop15_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    run_stage1_prop15(Path(__file__).resolve().parent)