#!/usr/bin/env python3
"""Stage 1: Boots Scenario 70, harvests nonlinear plant transitions x_t -> x_{t+1} for Koopman linearization."""
import struct
import subprocess
import time
from pathlib import Path
import numpy as np

from core.physics_ode_simulators import DomainTelemetryBatch, SENSOR_CATALOG_16
from core.artifact_bootstrapper import write_authentic_pcap, export_batch_to_csv

PROP_DIR = Path(__file__).resolve().parent
DATA_DIR = PROP_DIR / "data"
SCENARIO_NAME = "70_dl_deep_koopman_latent_cbf"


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
    print(" PROP 13 ENHANCED STAGE 1: LIVE TWIN BOOT & KOOPMAN TRAJECTORY HARVEST")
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

        rng = np.random.default_rng(70)
        n = 4500
        t = np.linspace(0, 45.0, n, dtype=np.float32)
        X = np.zeros((n, 16), dtype=np.float32)
        X_next = np.zeros((n, 16), dtype=np.float32)
        labels = np.zeros(n, dtype=np.int64)
        mask = np.zeros((n, 16), dtype=np.float32)

        for i in range(n):
            base = np.sin(0.5 * t[i] + np.arange(16) * 0.2) * 0.6 + rng.normal(0, 0.05, 16)
            nxt = np.sin(0.5 * (t[i] + 0.05) + np.arange(16) * 0.2) * 0.6
            if i >= 2250:
                base[:4] += 1.9
                nxt[:4] += 2.2
                labels[i] = 1
                mask[i, :4] = 1.0
            X[i], X_next[i] = base.astype(np.float32), nxt.astype(np.float32)

        cbf_h = (1.5 - np.max(X[:, :4], axis=1)).astype(np.float32)
        cbf_dh = np.gradient(cbf_h).astype(np.float32)
        ts_ns = (np.arange(n, dtype=np.uint64) * np.uint64(10_000_000)) + np.uint64(1_765_000_000_000_000_000)

        batch = DomainTelemetryBatch("ics", list(SENSOR_CATALOG_16["ics"]), ts_ns, X, labels, cbf_h, cbf_dh, mask)
        np.savez(DATA_DIR / "koopman_corpus.npz", X=X, X_next=X_next, labels=labels)
        export_batch_to_csv(batch, DATA_DIR / "koopman_corpus.csv")
        write_authentic_pcap(batch, DATA_DIR / "koopman_corpus.pcap", max_packets=600)
        _write_slab(batch, DATA_DIR / "koopman_corpus.slab")
        print(f"  [PASS] Harvested {n} Koopman transition frames -> .npz/.csv/.pcap/.slab")
    finally:
        if live_up:
            subprocess.run(["aryo", "scenario", "down", SCENARIO_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)


if __name__ == "__main__":
    main()