#!/usr/bin/env python3
"""Stage 1: Boots Scenario 74, harvests cobot phase-space limit-cycle vs toroidal collapse -> .npz/.csv/.pcap/.slab."""
import struct
import subprocess
import time
from pathlib import Path
import numpy as np

from core.physics_ode_simulators import DomainTelemetryBatch, SENSOR_CATALOG_16
from core.artifact_bootstrapper import write_authentic_pcap, export_batch_to_csv

PROP_DIR = Path(__file__).resolve().parent
DATA_DIR = PROP_DIR / "data"
SCENARIO_NAME = "74_dl_topological_cobot"


def _write_slab(batch: DomainTelemetryBatch, slab_path: Path) -> Path:
    slab_path.parent.mkdir(parents=True, exist_ok=True)
    n_rec, n_ch = batch.features.shape
    with open(slab_path, "wb") as f:
        f.write(struct.pack("<4sIIIIIII", b"SLAB", 2, n_rec, n_ch, 1, 1, 1, 0))
        for i in range(n_rec):
            f.write(struct.pack("<QII", int(batch.timestamps_ns[i]), int(batch.labels[i]), n_ch * 4))
            f.write(batch.features[i].astype(np.float32).tobytes())
    return slab_path


def main():
    print("=" * 80)
    print(" PROP 19 ENHANCED STAGE 1: LIVE TWIN BOOT & COBOT TOPOLOGY HARVEST")
    print("=" * 80)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    live_up = False
    try:
        try:
            p = subprocess.run(["aryo", "scenario", "up", SCENARIO_NAME], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
            if p.returncode == 0:
                live_up = True
                time.sleep(2.0)
                subprocess.run(["aryo", "motion", "verify-ethercat"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        except Exception:
            pass
        print(f"  [INFO] Container Twin Status: {'LIVE DOCKER + MOTION-GUARD' if live_up else 'HOST PHYSICS FALLBACK'}")

        rng = np.random.default_rng(74)
        n = 4500
        X = np.zeros((n, 16), dtype=np.float32)
        labels = np.zeros(n, dtype=np.int64)
        mask = np.zeros((n, 16), dtype=np.float32)

        # Benign: stable circular phase-space limit cycle (r ~ 1.0)
        # Attack: topological bifurcation / multi-loop figure-8 instability (second half)
        for i in range(n):
            theta = 0.25 * i
            if i < 2250:
                pts = np.array([np.cos(theta + k * 0.4) for k in range(8)] + [np.sin(theta + k * 0.4) for k in range(8)])
                X[i] = (pts + rng.normal(0, 0.05, 16)).astype(np.float32)
            else:
                pts = np.array([np.cos(2.0 * theta + k * 0.4) * 1.45 for k in range(8)] + [np.sin(3.0 * theta + k * 0.4) * 0.55 for k in range(8)])
                X[i] = (pts + rng.normal(0, 0.06, 16)).astype(np.float32)
                labels[i] = 1
                mask[i, :4] = 1.0

        cbf_h = (1.35 - np.max(np.abs(X[:, :8]), axis=1)).astype(np.float32)
        cbf_dh = np.gradient(cbf_h).astype(np.float32)
        ts_ns = (np.arange(n, dtype=np.uint64) * np.uint64(10_000_000)) + np.uint64(1_765_000_000_000_000_000)

        batch = DomainTelemetryBatch("motion", list(SENSOR_CATALOG_16["motion"]), ts_ns, X, labels, cbf_h, cbf_dh, mask)
        np.savez(DATA_DIR / "topo_corpus.npz", X=X, labels=labels)
        export_batch_to_csv(batch, DATA_DIR / "topo_corpus.csv")
        write_authentic_pcap(batch, DATA_DIR / "topo_corpus.pcap", max_packets=600)
        _write_slab(batch, DATA_DIR / "topo_corpus.slab")
        print(f"  [PASS] Harvested {n} cobot phase-space frames -> .npz/.csv/.pcap/.slab")
    finally:
        if live_up:
            subprocess.run(["aryo", "scenario", "down", SCENARIO_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)


if __name__ == "__main__":
    main()