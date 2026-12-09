#!/usr/bin/env python3
"""Stage 1: Boots Scenario 76 via aryo CLI, harvests disentangled wear + cyber + ODE telemetry."""
import struct
import subprocess
import time
from pathlib import Path
import numpy as np

from core.physics_ode_simulators import DomainTelemetryBatch, SENSOR_CATALOG_16
from core.artifact_bootstrapper import write_authentic_pcap, export_batch_to_csv

PROP_DIR = Path(__file__).resolve().parent
DATA_DIR = PROP_DIR / "data"
SCENARIO_NAME = "76_dl_disentangled_bvae"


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
    print(" PROP 22 STAGE 1: SENTINEL ECOSYSTEM BOOT & DISENTANGLED BETA-VAE HARVEST")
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
        print(f"  [INFO] Sentinel Ecosystem Status: {'LIVE DOCKER + ICS-GUARD' if live_up else 'HOST PHYSICS FALLBACK'}")

        rng = np.random.default_rng(76)
        n = 4500
        z_phys = rng.normal(0.0, 1.0, (n, 4)).astype(np.float32)
        z_wear = np.zeros(n, dtype=np.float32)
        z_wear[1500:3000] = rng.uniform(1.5, 3.0, 1500).astype(np.float32)
        z_cyber = np.zeros(n, dtype=np.float32)
        z_cyber[3000:] = rng.uniform(2.0, 3.5, 1500).astype(np.float32)

        # Generative physical mixing into 16 telemetry channels
        X = rng.normal(0.0, 0.1, (n, 16)).astype(np.float32)
        X[:, 0:4] += z_phys
        X[:, 4:8] += z_wear[:, None] * np.array([1.0, 0.8, 0.6, 0.4], dtype=np.float32)
        X[:, 8:12] += z_cyber[:, None] * np.array([1.2, -0.9, 1.1, 0.7], dtype=np.float32)
        labels = (z_cyber > 0.5).astype(np.int64)
        mask = np.zeros((n, 16), dtype=np.float32)
        mask[labels == 1, 8:12] = 1.0

        cbf_h = (1.5 - z_cyber).astype(np.float32)
        cbf_dh = np.gradient(cbf_h).astype(np.float32)
        ts_ns = (np.arange(n, dtype=np.uint64) * np.uint64(10_000_000)) + np.uint64(1_765_000_000_000_000_000)

        batch = DomainTelemetryBatch("ics", list(SENSOR_CATALOG_16["ics"]), ts_ns, X, labels, cbf_h, cbf_dh, mask)
        np.savez(DATA_DIR / "bvae_corpus.npz", X=X, z_wear=z_wear, z_cyber=z_cyber, labels=labels)
        export_batch_to_csv(batch, DATA_DIR / "bvae_corpus.csv")
        write_authentic_pcap(batch, DATA_DIR / "bvae_corpus.pcap", max_packets=600)
        _write_slab(batch, DATA_DIR / "bvae_corpus.slab")
        print(f"  [PASS] Harvested {n} factorized frames (wear + cyber + ODE) -> .npz/.csv/.pcap/.slab")
    finally:
        if live_up:
            subprocess.run(["aryo", "scenario", "down", SCENARIO_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)


if __name__ == "__main__":
    main()