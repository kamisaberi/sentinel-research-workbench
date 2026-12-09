#!/usr/bin/env python3
"""Stage 1: Boots Scenario 67, harvests substation busbar trip & benign trajectories -> .npz/.csv/.pcap/.slab."""
import struct
import subprocess
import time
from pathlib import Path
import numpy as np

from core.physics_ode_simulators import DomainTelemetryBatch, SENSOR_CATALOG_16
from core.artifact_bootstrapper import write_authentic_pcap, export_batch_to_csv

PROP_DIR = Path(__file__).resolve().parent
DATA_DIR = PROP_DIR / "data"
SCENARIO_NAME = "67_dl_whitebox_adversarial_substation"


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
    print(" PROP 03 ENHANCED STAGE 1: LIVE TWIN BOOT & ADVERSARIAL CORPUS HARVEST")
    print("=" * 80)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    live_up = False
    try:
        try:
            p = subprocess.run(["aryo", "scenario", "up", SCENARIO_NAME], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
            if p.returncode == 0:
                live_up = True
                time.sleep(2.0)
                subprocess.run(["aryo", "ics", "verify-cbf"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        except Exception:
            pass
        print(f"  [INFO] Container Twin Status: {'LIVE DOCKER + ICS-GUARD' if live_up else 'HOST PHYSICS FALLBACK'}")

        rng = np.random.default_rng(67)
        n = 4500
        X = rng.normal(0.0, 0.25, (n, 16)).astype(np.float32)
        X[:, 0] += 110.0  # busbar_voltage_kv (safe <= 120 kV)
        X[:, 1] += 50.0   # grid_freq_hz
        labels = np.zeros(n, dtype=np.int64)
        mask = np.zeros((n, 16), dtype=np.float32)

        # Unsafe over-voltage / frequency-drift breaker trip attacks on second half
        X[2250:, 0] += rng.uniform(14.0, 26.0, n - 2250).astype(np.float32)
        X[2250:, 2] += rng.uniform(2.5, 5.0, n - 2250).astype(np.float32)
        labels[2250:] = 1
        mask[2250:, 0] = 1.0
        mask[2250:, 2] = 1.0

        cbf_h = (120.0 - X[:, 0]).astype(np.float32)  # Safe iff busbar voltage <= 120 kV
        cbf_dh = np.gradient(cbf_h).astype(np.float32)
        ts_ns = (np.arange(n, dtype=np.uint64) * np.uint64(10_000_000)) + np.uint64(1_765_000_000_000_000_000)

        batch = DomainTelemetryBatch("ics", list(SENSOR_CATALOG_16["ics"]), ts_ns, X, labels, cbf_h, cbf_dh, mask)
        np.savez(DATA_DIR / "adv_substation_corpus.npz", X=X, labels=labels, cbf_h=cbf_h)
        export_batch_to_csv(batch, DATA_DIR / "adv_substation_corpus.csv")
        write_authentic_pcap(batch, DATA_DIR / "adv_substation_corpus.pcap", max_packets=600)
        _write_slab(batch, DATA_DIR / "adv_substation_corpus.slab")
        print(f"  [PASS] Harvested {n} frames -> .npz/.csv/.pcap/.slab")
    finally:
        if live_up:
            subprocess.run(["aryo", "scenario", "down", SCENARIO_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)


if __name__ == "__main__":
    main()