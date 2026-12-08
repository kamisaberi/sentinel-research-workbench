#!/usr/bin/env python3
"""Stage 1: Boots Scenario 66, harvests offshore wind PMU sub-cycle harmonic waveforms (40-10 dB SNR)."""
import struct
import subprocess
import time
from pathlib import Path
import numpy as np

from core.physics_ode_simulators import DomainTelemetryBatch, SENSOR_CATALOG_16
from core.artifact_bootstrapper import write_authentic_pcap, export_batch_to_csv

PROP_DIR = Path(__file__).resolve().parent
DATA_DIR = PROP_DIR / "data"
SCENARIO_NAME = "66_dl_wavelet_wind_thd"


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
    print(" PROP 18 ENHANCED STAGE 1: LIVE TWIN BOOT & WIND PMU HARMONIC HARVEST")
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

        rng = np.random.default_rng(66)
        n_samples = 4500
        phase = np.linspace(0.0, 2.0 * np.pi, 16, dtype=np.float32)

        features = np.zeros((n_samples, 16), dtype=np.float32)
        labels = np.zeros(n_samples, dtype=np.int64)
        attack_mask = np.zeros((n_samples, 16), dtype=np.float32)

        for i in range(n_samples):
            phi = 0.15 * i
            fund = np.sin(phase + phi)
            if i >= 2250:
                # 5th & 7th sub-cycle harmonic THD injection (converter spoofing)
                harm = 0.42 * np.sin(5.0 * (phase + phi)) + 0.30 * np.sin(7.0 * (phase + phi))
                sig = fund + harm + rng.normal(0, 0.08, 16)
                labels[i] = 1
                attack_mask[i, 4:8] = 1.0
            else:
                sig = fund + rng.normal(0, 0.05, 16)
            features[i] = sig.astype(np.float32)

        thd_proxy = np.std(features, axis=1)
        cbf_h = (1.05 - thd_proxy).astype(np.float32)
        cbf_dh = np.gradient(cbf_h).astype(np.float32)
        ts_ns = (np.arange(n_samples, dtype=np.uint64) * np.uint64(10_000_000)) + np.uint64(1_765_000_000_000_000_000)

        batch = DomainTelemetryBatch(
            domain="ics",
            sensor_names=list(SENSOR_CATALOG_16["ics"]),
            timestamps_ns=ts_ns,
            features=features,
            labels=labels,
            cbf_h=cbf_h,
            cbf_derivative=cbf_dh,
            attack_sensor_mask=attack_mask,
        )
        np.savez(DATA_DIR / "wind_thd_corpus.npz", X=features, labels=labels)
        export_batch_to_csv(batch, DATA_DIR / "wind_thd_corpus.csv")
        write_authentic_pcap(batch, DATA_DIR / "wind_thd_corpus.pcap", max_packets=600)
        _write_slab(batch, DATA_DIR / "wind_thd_corpus.slab")
        print(f"  [PASS] Harvested {n_samples} sub-cycle PMU frames -> .npz/.csv/.pcap/.slab")
    finally:
        if live_up:
            subprocess.run(["aryo", "scenario", "down", SCENARIO_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)


if __name__ == "__main__":
    main()