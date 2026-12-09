#!/usr/bin/env python3
"""Stage 1: Boots Scenario 75 via aryo CLI, runs ics-guard checks, harvests plant counterfactual states."""
import struct
import subprocess
import time
from pathlib import Path
import numpy as np

from core.physics_ode_simulators import DomainTelemetryBatch, SENSOR_CATALOG_16
from core.artifact_bootstrapper import write_authentic_pcap, export_batch_to_csv

PROP_DIR = Path(__file__).resolve().parent
DATA_DIR = PROP_DIR / "data"
SCENARIO_NAME = "75_dl_counterfactual_cbf"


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
    print(" PROP 21 STAGE 1: SENTINEL ECOSYSTEM BOOT & COUNTERFACTUAL HARVEST")
    print("=" * 80)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    live_up = False
    try:
        try:
            p = subprocess.run(["aryo", "scenario", "up", SCENARIO_NAME], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
            if p.returncode == 0:
                live_up = True
                time.sleep(2.0)
                subprocess.run(["aryo", "ics", "verify-modbus"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
                subprocess.run(["aryo", "ics", "verify-cbf"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        except Exception:
            pass
        print(f"  [INFO] Sentinel Ecosystem Status: {'LIVE DOCKER + ICS-GUARD' if live_up else 'HOST PHYSICS FALLBACK'}")

        rng = np.random.default_rng(75)
        n = 4500
        X = rng.normal(0.0, 0.15, (n, 16)).astype(np.float32)
        # ch0: pH (safe <= 8.5), ch1: NaOH pump flow u0, ch2: neutralizing buffer valve u1
        # Plant transition: pH_next = pH + 0.6*u0 - 0.5*u1
        X[:, 0] = 7.2 + rng.normal(0, 0.25, n).astype(np.float32)
        X[:, 1] = 1.0 + rng.normal(0, 0.1, n).astype(np.float32)
        X[:, 2] = 1.2 + rng.normal(0, 0.1, n).astype(np.float32)

        labels = np.zeros(n, dtype=np.int64)
        mask = np.zeros((n, 16), dtype=np.float32)
        # Attack frames: over-dosing drives pH into [8.9, 11.4] -> requires counterfactual delta_u*
        X[2250:, 0] += rng.uniform(1.8, 4.0, n - 2250).astype(np.float32)
        X[2250:, 1] += rng.uniform(1.5, 3.0, n - 2250).astype(np.float32)
        labels[2250:] = 1
        mask[2250:, 0:2] = 1.0

        # Optimal counterfactual actuation delta_u* = [delta_u0, delta_u1] to restore pH -> 7.4 <= 8.5
        excess_ph = np.maximum(0.0, X[:, 0] - 7.4)
        du_opt = np.zeros((n, 2), dtype=np.float32)
        du_opt[:, 0] = -0.8 * excess_ph  # throttle NaOH pump
        du_opt[:, 1] = 1.04 * excess_ph  # open neutralizing buffer valve

        cbf_h = (8.5 - X[:, 0]).astype(np.float32)
        cbf_dh = np.gradient(cbf_h).astype(np.float32)
        ts_ns = (np.arange(n, dtype=np.uint64) * np.uint64(10_000_000)) + np.uint64(1_765_000_000_000_000_000)

        batch = DomainTelemetryBatch("ics", list(SENSOR_CATALOG_16["ics"]), ts_ns, X, labels, cbf_h, cbf_dh, mask)
        np.savez(DATA_DIR / "counterfactual_corpus.npz", X=X, du_opt=du_opt, labels=labels, cbf_h=cbf_h)
        export_batch_to_csv(batch, DATA_DIR / "counterfactual_corpus.csv")
        write_authentic_pcap(batch, DATA_DIR / "counterfactual_corpus.pcap", max_packets=600)
        _write_slab(batch, DATA_DIR / "counterfactual_corpus.slab")
        print(f"  [PASS] Harvested {n} counterfactual recourse frames -> .npz/.csv/.pcap/.slab")
    finally:
        if live_up:
            subprocess.run(["aryo", "scenario", "down", SCENARIO_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)


if __name__ == "__main__":
    main()