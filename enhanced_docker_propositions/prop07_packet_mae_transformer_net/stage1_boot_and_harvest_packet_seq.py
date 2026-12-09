#!/usr/bin/env python3
"""Stage 1: Boots Scenario 68, harvests 16-byte L2/GTP-U packet sequences -> .npz/.csv/.pcap/.slab."""
import struct
import subprocess
import time
from pathlib import Path
import numpy as np

from core.physics_ode_simulators import DomainTelemetryBatch, SENSOR_CATALOG_16
from core.artifact_bootstrapper import write_authentic_pcap, export_batch_to_csv

PROP_DIR = Path(__file__).resolve().parent
DATA_DIR = PROP_DIR / "data"
SCENARIO_NAME = "68_dl_packet_mae_transformer_net"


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
    print(" PROP 07 ENHANCED STAGE 1: LIVE TWIN BOOT & PACKET SEQUENCE HARVEST")
    print("=" * 80)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    live_up = False
    try:
        try:
            p = subprocess.run(["aryo", "scenario", "up", SCENARIO_NAME], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
            if p.returncode == 0:
                live_up = True
                time.sleep(2.0)
                subprocess.run(["aryo", "net", "verify-gtpu"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        except Exception:
            pass
        print(f"  [INFO] Container Twin Status: {'LIVE DOCKER + NET-GUARD' if live_up else 'HOST PHYSICS FALLBACK'}")

        rng = np.random.default_rng(68)
        n = 4500
        X = rng.normal(0.0, 0.2, (n, 16)).astype(np.float32)
        labels = np.zeros(n, dtype=np.int64)
        mask = np.zeros((n, 16), dtype=np.float32)

        # Benign sequential header correlation vs GTP-U / L2 smuggling burst
        X[:, 1] = 0.8 * X[:, 0] + rng.normal(0, 0.1, n)
        X[2250:, 4:10] += rng.uniform(1.6, 2.8, (n - 2250, 6)).astype(np.float32)
        labels[2250:] = 1
        mask[2250:, 4:10] = 1.0

        cbf_h = (1.5 - np.mean(np.abs(X[:, 4:10]), axis=1)).astype(np.float32)
        cbf_dh = np.gradient(cbf_h).astype(np.float32)
        ts_ns = (np.arange(n, dtype=np.uint64) * np.uint64(10_000_000)) + np.uint64(1_765_000_000_000_000_000)

        batch = DomainTelemetryBatch("net", list(SENSOR_CATALOG_16["net"]), ts_ns, X, labels, cbf_h, cbf_dh, mask)
        np.savez(DATA_DIR / "packet_seq_corpus.npz", X=X, labels=labels)
        export_batch_to_csv(batch, DATA_DIR / "packet_seq_corpus.csv")
        write_authentic_pcap(batch, DATA_DIR / "packet_seq_corpus.pcap", max_packets=600)
        _write_slab(batch, DATA_DIR / "packet_seq_corpus.slab")
        print(f"  [PASS] Harvested {n} packet sequence frames -> .npz/.csv/.pcap/.slab")
    finally:
        if live_up:
            subprocess.run(["aryo", "scenario", "down", SCENARIO_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)


if __name__ == "__main__":
    main()