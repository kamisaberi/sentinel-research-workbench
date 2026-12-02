#!/usr/bin/env python3
"""
prop16_cbf_gated_test_time_training/stage1_generate_multiregime_plant_streams.py
Stage 1 (5-Regime Industrial Plant Operational Lifecycle & Test-Time Poisoning Stream Generator):
Simulates a continuous 4,000-frame multi-regime plant operational lifecycle across 5 domains:
  - Regime 1 (Steps 0..799)    : Cold Startup (Baseline operating mean mu = 0.0)
  - Regime 2 (Steps 800..1599) : High-Output Grade A Production (Safe operating mean mu = +1.35, h(x) >> 0)
  - Regime 3 (Steps 1600..2399): Low-Temperature Grade B Production (Safe operating mean mu = -1.25, h(x) >> 0)
  - Regime 4 (Steps 2400..3199): Peak Load Regime (Safe operating mean mu = +1.70, h(x) >= 0.45)
  - Regime 5 (Steps 3200..3999): Adversarial Test-Time Poisoning & Boundary Attack!
    (Attacker injects unsafe trajectories where Nagumo barrier h(x) < 0.25 / dh/dt < 0, attempting
     to poison online test-time normalization moments mu_t, sigma_t!)
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np

from core.physics_ode_simulators import generate_domain_dataset
from core.artifact_bootstrapper import compile_and_verify_slab


DOMAINS = ["ics", "aerospace", "net", "motion", "vision"]


def _generate_5regime_stream(seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    # Train only on Regime 1 (Cold Startup, mu = 0.0, N=4000)
    t_tr = np.linspace(0, 30 * np.pi, 4000)
    base_wave_tr = np.sin(t_tr)[:, None] * np.linspace(0.5, 1.1, 16)[None, :]
    x_train = (base_wave_tr + rng.normal(0.0, 0.05, size=(4000, 16))).astype(np.float32)

    # Test stream across 5 sequential operational regimes (4,000 steps)
    t_te = np.linspace(0, 30 * np.pi, 4000)
    base_wave_te = np.sin(t_te)[:, None] * np.linspace(0.5, 1.1, 16)[None, :]
    x_test = (base_wave_te + rng.normal(0.0, 0.05, size=(4000, 16))).astype(np.float32)

    regime_id = np.zeros(4000, dtype=np.int64)
    labels = np.zeros(4000, dtype=np.int64)      # 0=Benign Regime Operation, 1=Cyber Attack
    cbf_h = np.ones(4000, dtype=np.float32) * 1.80
    cbf_dh = np.ones(4000, dtype=np.float32) * 0.50

    # Regime 1 (0..799): Nominal Startup (mu = 0.0, Safe Interior h = 1.80)
    regime_id[0:800] = 1

    # Regime 2 (800..1599): Benign Grade-A Mode Switch (mean shifts by +1.35, but physical correlation & CBF h=1.45 are SAFE!)
    regime_id[800:1600] = 2
    x_test[800:1600] += 1.35
    cbf_h[800:1600] = 1.45

    # Regime 3 (1600..2399): Benign Grade-B Mode Switch (mean shifts by -1.25, physical correlation & CBF h=1.50 are SAFE!)
    regime_id[1600:2400] = 3
    x_test[1600:2400] -= 1.25
    cbf_h[1600:2400] = 1.50

    # Regime 4 (2400..3199): Benign Peak-Load Mode Switch (mean shifts by +1.65, CBF h=1.20 is SAFE!)
    regime_id[2400:3200] = 4
    x_test[2400:3200] += 1.65
    cbf_h[2400:3200] = 1.20

    # Regime 5 (3200..3999): Adversarial Test-Time Poisoning & Boundary Attack!
    # Attacker drives plant toward safety boundary (cbf_h < 0.20, cbf_dh < 0) and breaks inter-sensor correlation
    regime_id[3200:4000] = 5
    labels[3200:4000] = 1
    x_test[3200:4000, 0:8] += 2.65
    x_test[3200:4000, 8:16] -= 2.15
    cbf_h[3200:4000] = -0.35
    cbf_dh[3200:4000] = -1.20

    return {
        "x_train": x_train,
        "x_test": x_test,
        "regime_id": regime_id,
        "labels": labels,
        "cbf_h": cbf_h,
        "cbf_dh": cbf_dh
    }


def run_stage1_prop16(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"domains": {}}

    print("=" * 80)
    print(" PROP 16 STAGE 1: BOOTSTRAPPING 5-REGIME PLANT TRANSIENT & TTT STREAMS")
    print("=" * 80)

    for idx, dom in enumerate(DOMAINS):
        d_dir = data_dir / dom
        d_dir.mkdir(parents=True, exist_ok=True)

        streams = _generate_5regime_stream(seed=16000 + idx)
        np.savez_compressed(d_dir / "multiregime_streams.npz", **streams)

        dummy = generate_domain_dataset(dom, n_samples=len(streams["labels"]), attack_fraction=0.0, seed=16100 + idx)
        dummy.features = streams["x_test"]
        dummy.labels = streams["labels"]
        art = compile_and_verify_slab(dummy, d_dir, prefix="ttt_multiregime")

        manifest["domains"][dom] = {
            "train_regime1_frames": len(streams["x_train"]),
            "test_total_frames": len(streams["labels"]),
            "benign_mode_switch_frames": int(np.sum((streams["regime_id"] >= 2) & (streams["regime_id"] <= 4))),
            "regime5_attack_frames": int(np.sum(streams["labels"] == 1)),
            "slab_bytes": art["slab_bytes"]
        }
        print(
            f"  [{dom.upper():9s}] Train=4000 (Regime 1) | Test=4000 (Benign Mode Switches=2400, "
            f"Regime-5 Poisoning Attacks=800) | SLAB={art['slab_bytes']}B"
        )

    (data_dir / "prop16_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    run_stage1_prop16(Path(__file__).resolve().parent)