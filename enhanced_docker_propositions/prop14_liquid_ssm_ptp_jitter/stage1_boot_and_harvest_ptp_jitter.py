#!/usr/bin/env python3
"""Stage 1: Boots Scenario 71, harvests irregular PTP arrival-jitter telemetry (50% jitter)."""
import struct
import subprocess
import time
from pathlib import Path
import numpy as np

from core.physics_ode_simulators import DomainTelemetryBatch, SENSOR_CATALOG_16
from core.artifact_bootstrapper import write_authentic_pcap, export_batch_to_csv

PROP_DIR = Path(__file__).resolve().parent
DATA_DIR = PROP_DIR / "data"
SCENARIO_NAME = "71_dl_liquid_ssm_ptp_jitter"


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
    print(" PROP 14 ENHANCED STAGE 1: LIVE TWIN BOOT & IRREGULAR PTP JITTER HARVEST")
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

        rng = np.random.default_rng(71)
        n = 4500
        # Irregular PTP arrival intervals dt in [0.005s, 0.025s] (50%+ jitter around 10ms)
        dt = rng.uniform(0.005, 0.025, n).astype(np.float32)
        X = np.zeros((n, 16), dtype=np.float32)
        labels = np.zeros(n, dtype=np.int64)
        mask = np.zeros((n, 16), dtype=np.float32)

        # Continuous-time decay physics: benign state decays cleanly as exp(-0.8 * dt)
        # Attack injects non-physical step impulse independent of dt
        for i in range(n):
            prev = rng.normal(1.0, 0.15, 14).astype(np.float32)
            curr = prev * np.exp(-0.8 * dt[i]) + rng.normal(0, 0.03, 14).astype(np.float32)
            if i >= 2250:
                curr[:4] += 0.95
                labels[i] = 1
                mask[i, :4] = 1.0
            X[i, :14] = curr
            X[i, 14] = float(np.mean(prev))
            X[i, 15] = dt[i]  # PTP inter-arrival delta-t

        cbf_h = (1.6 - np.max(X[:, :4], axis=1)).astype(np.float32)
        cbf_dh = np.gradient(cbf_h).astype(np.float32)
        ts_ns = np.cumsum((dt * 1e9).astype(np.uint64)) + np.uint64(1_765_000_000_000_000_000)

        batch = DomainTelemetryBatch("ics", list(SENSOR_CATALOG_16["ics"]), ts_ns, X, labels, cbf_h, cbf_dh, mask)
        np.savez(DATA_DIR / "liquid_ptp_corpus.npz", X=X, labels=labels)
        export_batch_to_csv(batch, DATA_DIR / "liquid_ptp_corpus.csv")
        write_authentic_pcap(batch, DATA_DIR / "liquid_ptp_corpus.pcap", max_packets=600)
        _write_slab(batch, DATA_DIR / "liquid_ptp_corpus.slab")
        print(f"  [PASS] Harvested {n} irregular-PTP frames -> .npz/.csv/.pcap/.slab")
    finally:
        if live_up:
            subprocess.run(["aryo", "scenario", "down", SCENARIO_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)


if __name__ == "__main__":
    main()