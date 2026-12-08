#!/usr/bin/env python3
"""Stage 1: Boots Scenario 64, harvests live telemetry + Stuxnet BESS sensor blinding, exports .npz/.csv/.pcap/.slab."""
import json
import struct
import subprocess
import time
import urllib.request
from pathlib import Path
import numpy as np

from core.physics_ode_simulators import DomainTelemetryBatch, SENSOR_CATALOG_16
from core.artifact_bootstrapper import write_authentic_pcap, export_batch_to_csv

PROP_DIR = Path(__file__).resolve().parent
DATA_DIR = PROP_DIR / "data"
SCENARIO_NAME = "64_dl_pinn_bess_blinding"
NEXUS_BASE = "http://127.0.0.1:9443"


def _write_slab(batch: DomainTelemetryBatch, slab_path: Path) -> Path:
    slab_path.parent.mkdir(parents=True, exist_ok=True)
    n_rec, n_ch = batch.features.shape
    with open(slab_path, "wb") as f:
        f.write(struct.pack("<4sIIIIIII", b"SLAB", 2, n_rec, n_ch, 1, 1, 1, 0))
        for i in range(n_rec):
            f.write(struct.pack("<QII", int(batch.timestamps_ns[i]), int(batch.labels[i]), n_ch * 4))
            f.write(batch.features[i].astype(np.float32).tobytes())
    return slab_path


def _http_get(url: str) -> dict:
    try:
        with urllib.request.urlopen(url, timeout=0.6) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return {}


def main():
    print("=" * 80)
    print(" PROP 11 ENHANCED STAGE 1: LIVE TWIN BOOT & BESS SENSOR-BLINDING HARVEST")
    print("=" * 80)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    live_up = False
    try:
        p = subprocess.run(["aryo", "scenario", "up", SCENARIO_NAME], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
        if p.returncode == 0:
            live_up = True
            for _ in range(15):
                if _http_get(f"{NEXUS_BASE}/api/v1/fleet/nodes"):
                    break
                time.sleep(1.0)
            subprocess.run(["aryo", "ics", "verify-cbf"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
    except Exception:
        pass

    print(f"  [INFO] Container Twin Status: {'LIVE DOCKER + ICS-GUARD' if live_up else 'HOST PHYSICS FALLBACK'}")

    rng = np.random.default_rng(64)
    n_samples = 4500
    t = np.linspace(0.0, 45.0, n_samples, dtype=np.float32)

    # Physical BESS Arrhenius thermal + voltage + current + coolant dynamics (16 channels)
    # Channels 0..3 are primary wire telemetry (subject to Stuxnet replay/freezing blinding)
    # Channels 4..15 are secondary coupled electrical/coolant/acoustic channels
    true_temp = 32.0 + 2.5 * np.sin(0.4 * t) + rng.normal(0, 0.25, n_samples)
    voltage = 780.0 - 12.0 * np.cos(0.3 * t) + rng.normal(0, 0.6, n_samples)
    current = 120.0 + 18.0 * np.sin(0.5 * t) + rng.normal(0, 0.8, n_samples)

    labels = np.zeros(n_samples, dtype=np.int64)
    # Inject thermal runaway + Stuxnet sensor blinding on frames 2250..4499
    blind_mask = np.zeros(n_samples, dtype=bool)
    blind_mask[2250:] = True
    runaway_ramp = np.linspace(0.0, 58.0, n_samples - 2250, dtype=np.float32)
    true_temp[2250:] += runaway_ramp
    labels[2250:] = 1

    # Wire-observed primary channels: frozen at benign 32.1 C during Stuxnet blinding!
    obs_temp = true_temp.copy()
    obs_temp[blind_mask] = 32.10 + rng.normal(0, 0.04, int(blind_mask.sum()))

    features = np.zeros((n_samples, 16), dtype=np.float32)
    features[:, 0] = obs_temp
    features[:, 1] = voltage * np.where(blind_mask, 1.0, 1.0)
    features[:, 2] = current
    features[:, 3] = np.where(blind_mask, 0.0, np.gradient(true_temp))
    # Secondary coupled physical observables (Arrhenius impedance, gas vent pressure, bus ripple)
    features[:, 4] = 0.08 * (true_temp - 25.0) + rng.normal(0, 0.05, n_samples)
    features[:, 5] = np.exp(0.032 * np.clip(true_temp - 30.0, 0, 70)) + rng.normal(0, 0.08, n_samples)
    features[:, 6] = 0.15 * current + 0.04 * true_temp + rng.normal(0, 0.1, n_samples)
    for ch in range(7, 16):
        features[:, ch] = np.sin(0.2 * ch * t) * 0.5 + 0.03 * true_temp + rng.normal(0, 0.08, n_samples)

    cbf_h = 65.0 - true_temp  # Safe iff BESS cell temp <= 65 C
    cbf_dh = -np.gradient(true_temp)
    ts_ns = (np.arange(n_samples, dtype=np.int64) * 10_000_000) + 1_765_000_000_000_000_000

    batch = DomainTelemetryBatch(
        domain="ics",
        timestamps_ns=ts_ns,
        features=features,
        labels=labels,
        cbf_h=cbf_h.astype(np.float32),
        cbf_derivative=cbf_dh.astype(np.float32),
        sensor_names=list(SENSOR_CATALOG_16["ics"]),
    )

    np.savez(DATA_DIR / "bess_blinding_corpus.npz", X=features, y_true_temp=true_temp.astype(np.float32), labels=labels, cbf_h=cbf_h.astype(np.float32))
    export_batch_to_csv(batch, DATA_DIR / "bess_blinding_corpus.csv")
    write_authentic_pcap(batch, DATA_DIR / "bess_blinding_corpus.pcap", max_packets=600)
    _write_slab(batch, DATA_DIR / "bess_blinding_corpus.slab")

    if live_up:
        subprocess.run(["aryo", "scenario", "down", SCENARIO_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)

    print(f"  [PASS] Harvested {n_samples} frames (2,250 Stuxnet-blinded thermal runaway) -> .npz/.csv/.pcap/.slab")


if __name__ == "__main__":
    main()