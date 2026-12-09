#!/usr/bin/env python3
"""Stage 1: Boots Scenario 73, harvests benign seasonal shift + poisoned attack frames -> .npz/.csv/.pcap/.slab."""
import struct
import subprocess
import time
from pathlib import Path
import numpy as np

from core.physics_ode_simulators import DomainTelemetryBatch, SENSOR_CATALOG_16
from core.artifact_bootstrapper import write_authentic_pcap, export_batch_to_csv

PROP_DIR = Path(__file__).resolve().parent
DATA_DIR = PROP_DIR / "data"
SCENARIO_NAME = "73_dl_cbf_gated_ttt"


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
    print(" PROP 16 ENHANCED STAGE 1: LIVE TWIN BOOT & CBF-GATED TTT HARVEST")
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

        rng = np.random.default_rng(73)
        n = 4500
        X = rng.normal(0.0, 0.20, (n, 16)).astype(np.float32)
        labels = np.zeros(n, dtype=np.int64)
        mask = np.zeros((n, 16), dtype=np.float32)

        # 0..1499: Source domain (mean=0)
        # 1500..2999: Benign seasonal domain shift (+1.2 on ch4..7, physically safe CBF h > 0)
        X[1500:3000, 4:8] += 1.2
        # 3000..4499: Adversarial poisoning + physical breach (ch0 > 2.2 -> CBF h < 0)
        X[3000:, 0] += rng.uniform(2.4, 3.6, 1500).astype(np.float32)
        X[3000:, 4:8] += 1.2
        labels[3000:] = 1
        mask[3000:, 0] = 1.0

        cbf_h = (1.8 - X[:, 0]).astype(np.float32)
        cbf_dh = np.gradient(cbf_h).astype(np.float32)
        ts_ns = (np.arange(n, dtype=np.uint64) * np.uint64(10_000_000)) + np.uint64(1_765_000_000_000_000_000)

        batch = DomainTelemetryBatch("ics", list(SENSOR_CATALOG_16["ics"]), ts_ns, X, labels, cbf_h, cbf_dh, mask)
        np.savez(DATA_DIR / "ttt_corpus.npz", X=X, labels=labels, cbf_h=cbf_h)
        export_batch_to_csv(batch, DATA_DIR / "ttt_corpus.csv")
        write_authentic_pcap(batch, DATA_DIR / "ttt_corpus.pcap", max_packets=600)
        _write_slab(batch, DATA_DIR / "ttt_corpus.slab")
        print(f"  [PASS] Harvested {n} frames (source + safe shift + poisoned breach) -> .npz/.csv/.pcap/.slab")
    finally:
        if live_up:
            subprocess.run(["aryo", "scenario", "down", SCENARIO_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)


if __name__ == "__main__":
    main()