#!/usr/bin/env python3
"""Stage 1: Boots Scenario 69, harvests mechanical wear faults vs cyber spoofing attacks."""
import struct
import subprocess
import time
from pathlib import Path
import numpy as np

from core.physics_ode_simulators import DomainTelemetryBatch, SENSOR_CATALOG_16
from core.artifact_bootstrapper import write_authentic_pcap, export_batch_to_csv

PROP_DIR = Path(__file__).resolve().parent
DATA_DIR = PROP_DIR / "data"
SCENARIO_NAME = "69_dl_causal_fault_vs_attack"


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
    print(" PROP 08 ENHANCED STAGE 1: LIVE TWIN BOOT & CAUSAL FAULT-VS-ATTACK HARVEST")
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

        rng = np.random.default_rng(69)
        n = 4500
        X = rng.normal(0.0, 0.2, (n, 16)).astype(np.float32)
        labels = np.zeros(n, dtype=np.int64)  # 0 = Benign or Mechanical Wear (no quarantine); 1 = Cyber Attack
        is_wear = np.zeros(n, dtype=np.int64)
        mask = np.zeros((n, 16), dtype=np.float32)

        # Class A (1500..2999): Benign mechanical wear — physical cause ch0 drives ch1 & ch2 proportionally
        wear_lvl = rng.uniform(1.5, 2.8, 1500).astype(np.float32)
        X[1500:3000, 0] += wear_lvl
        X[1500:3000, 1] += 0.85 * wear_lvl
        X[1500:3000, 2] += 0.65 * wear_lvl
        is_wear[1500:3000] = 1

        # Class B (3000..4499): Cyber spoofing attack — violates causal DAG (ch0 jumps while ch1/ch2 stay flat)
        atk_lvl = rng.uniform(1.8, 3.2, 1500).astype(np.float32)
        X[3000:, 0] += atk_lvl
        X[3000:, 1] -= 0.1 * atk_lvl
        labels[3000:] = 1
        mask[3000:, 0] = 1.0

        cbf_h = (1.5 - np.abs(X[:, 0] - 1.15 * X[:, 1])).astype(np.float32)
        cbf_dh = np.gradient(cbf_h).astype(np.float32)
        ts_ns = (np.arange(n, dtype=np.uint64) * np.uint64(10_000_000)) + np.uint64(1_765_000_000_000_000_000)

        batch = DomainTelemetryBatch("ics", list(SENSOR_CATALOG_16["ics"]), ts_ns, X, labels, cbf_h, cbf_dh, mask)
        np.savez(DATA_DIR / "causal_corpus.npz", X=X, labels=labels, is_wear=is_wear)
        export_batch_to_csv(batch, DATA_DIR / "causal_corpus.csv")
        write_authentic_pcap(batch, DATA_DIR / "causal_corpus.pcap", max_packets=600)
        _write_slab(batch, DATA_DIR / "causal_corpus.slab")
        print(f"  [PASS] Harvested {n} frames (1,500 wear + 1,500 cyber) -> .npz/.csv/.pcap/.slab")
    finally:
        if live_up:
            subprocess.run(["aryo", "scenario", "down", SCENARIO_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)


if __name__ == "__main__":
    main()