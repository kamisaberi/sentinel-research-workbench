#!/usr/bin/env python3
"""
prop07_packet_mae_sequence_transformer/stage1_generate_4d_sequence_tensors.py
Stage 1 (4D Sequence Tensor & Multi-Protocol State-Machine Exploit Generator):
Synthesizes sliding temporal sequence windows X_seq in R^{N x W x 16} (Window W=8 frames)
across 5 binary protocols:
  1. Modbus_TCP_502       (ics-guard)
  2. IEC_60870_5_104      (ics-guard)
  3. STANAG_4586_CCSDS    (ccsds-guard)
  4. 3GPP_5G_GTPU_2152    (net-guard)
  5. EtherCAT_L2_0x88A4   (motion-guard)
Injects temporal state-machine sequence violations (out-of-order select-before-operate APDUs,
replay counter regressions, and bursty sequence anomalies) and compiles binary .slab & .pcap files.
"""

import json
from pathlib import Path
from typing import Dict, Tuple
import numpy as np

from core.physics_ode_simulators import generate_domain_dataset
from core.artifact_bootstrapper import compile_and_verify_slab


PROTOCOLS = [
    ("Modbus_TCP_502", "ics"),
    ("IEC_60870_5_104", "ics"),
    ("STANAG_4586_CCSDS", "aerospace"),
    ("3GPP_5G_GTPU_2152", "net"),
    ("EtherCAT_L2_0x88A4", "motion")
]
WINDOW_LEN = 8


def _build_sequence_windows(features: np.ndarray, labels: np.ndarray, win_len: int = WINDOW_LEN) -> Tuple[np.ndarray, np.ndarray]:
    """Converts 2D telemetry (T, 16) into 3D sequence tensors (T - win_len, win_len, 16)."""
    n_seq = len(features) - win_len
    x_seq = np.zeros((n_seq, win_len, 16), dtype=np.float32)
    y_seq = np.zeros(n_seq, dtype=np.int64)
    for i in range(n_seq):
        x_seq[i] = features[i : i + win_len]
        y_seq[i] = 1 if np.any(labels[i : i + win_len] > 0) else 0
    return x_seq, y_seq


def run_stage1_prop07(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"window_len": WINDOW_LEN, "protocols": {}}

    print("=" * 80)
    print(" PROP 07 STAGE 1: BOOTSTRAPPING MULTI-PROTOCOL SEQUENCE TENSORS (N x 8 x 16)")
    print("=" * 80)

    for idx, (proto_name, dom) in enumerate(PROTOCOLS):
        p_dir = data_dir / proto_name
        p_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(7000 + idx)

        tr_batch = generate_domain_dataset(dom, n_samples=4500, attack_fraction=0.0, seed=7100 + idx)
        te_batch = generate_domain_dataset(dom, n_samples=2500, attack_fraction=0.28, seed=7200 + idx)

        x_tr_seq, y_tr_seq = _build_sequence_windows(tr_batch.features, tr_batch.labels)
        x_te_seq, y_te_seq = _build_sequence_windows(te_batch.features, te_batch.labels)

        # Inject temporal state-machine sequence violations (time-reversal / out-of-order APDU steps)
        atk_idx = np.where(y_te_seq == 1)[0]
        for i in atk_idx:
            # Reverse temporal ordering inside window and inject protocol sequence jump on channels 12..15
            x_te_seq[i] = x_te_seq[i, ::-1, :]
            x_te_seq[i, -2:, 12:16] += rng.choice([-1.8, 1.8], size=(2, 4)).astype(np.float32)

        np.savez_compressed(p_dir / "train_seq.npz", x_seq=x_tr_seq, y_seq=y_tr_seq)
        np.savez_compressed(p_dir / "test_seq.npz", x_seq=x_te_seq, y_seq=y_te_seq)

        art = compile_and_verify_slab(te_batch, p_dir, prefix="proto_seq")
        manifest["protocols"][proto_name] = {
            "domain": dom,
            "train_sequences": len(x_tr_seq),
            "test_sequences": len(x_te_seq),
            "test_attack_sequences": int(np.sum(y_te_seq == 1)),
            "slab_bytes": art["slab_bytes"]
        }
        print(
            f"  [{proto_name:22s}] TrainSeq={len(x_tr_seq)}x8x16 | TestSeq={len(x_te_seq)}x8x16 "
            f"(Attacks={int(np.sum(y_te_seq == 1))}) | SLAB={art['slab_bytes']}B"
        )

    (data_dir / "prop07_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    run_stage1_prop07(Path(__file__).resolve().parent)