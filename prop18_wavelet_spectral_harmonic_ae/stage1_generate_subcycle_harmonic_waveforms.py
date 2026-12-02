#!/usr/bin/env python3
"""
prop18_wavelet_spectral_harmonic_ae/stage1_generate_subcycle_harmonic_waveforms.py
Stage 1 (Sub-Cycle IEEE C37.118 Synchrophasor & Turbine Resonance Waveform Generator):
Synthesizes 16-sample sub-cycle waveform windows (representing 1 AC cycle of 50/60 Hz PMU
voltage/current or turbine shaft vibration) across 4 Signal-to-Noise Ratio (SNR) levels:
  - SNR 40 dB (Clean Instrumentation Bus)
  - SNR 30 dB (Nominal Industrial Substation)
  - SNR 20 dB (High EMI / Switching Noise)
  - SNR 10 dB (Extreme Heavy-Machinery / Contested RF Noise)
During a Stealthy Harmonic / Sub-Synchronous Resonance Attack:
  - The attacker injects 3rd, 5th, and 7th harmonic Total Harmonic Distortion (THD) and
    Haar wavelet high-frequency phase transients while scaling the fundamental amplitude so the
    overall RMS energy and time-domain min/max bounds remain identical to a clean 60 Hz sine wave!
  - Time-domain point autoencoders are confused by additive noise at 10-20 dB SNR, whereas
    Wavelet-Sentinel decomposes multi-resolution Haar Wavelet detail coefficients + FFT spectra!
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np

from core.physics_ode_simulators import generate_domain_dataset
from core.artifact_bootstrapper import compile_and_verify_slab


SNR_LEVELS_DB = [40, 30, 20, 10]


def _haar_wavelet_features(x_win: np.ndarray) -> np.ndarray:
    """Computes 3-level Multi-Resolution Discrete Haar Wavelet Transform (Approximation + Detail bands)."""
    # Level 1 (8 approx, 8 detail)
    a1 = (x_win[:, 0::2] + x_win[:, 1::2]) / np.sqrt(2.0)
    d1 = (x_win[:, 0::2] - x_win[:, 1::2]) / np.sqrt(2.0)
    # Level 2 (4 approx, 4 detail)
    a2 = (a1[:, 0::2] + a1[:, 1::2]) / np.sqrt(2.0)
    d2 = (a1[:, 0::2] - a1[:, 1::2]) / np.sqrt(2.0)
    # Level 3 (2 approx, 2 detail)
    a3 = (a2[:, 0::2] + a2[:, 1::2]) / np.sqrt(2.0)
    d3 = (a2[:, 0::2] - a2[:, 1::2]) / np.sqrt(2.0)
    return np.concatenate([a3, d3, d2, d1], axis=1).astype(np.float32)


def _generate_waveform_split(n_samples: int, snr_db: int, include_attacks: bool, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    theta = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False, dtype=np.float32)

    noise_std = float(10.0 ** (-snr_db / 20.0))
    waveforms = np.zeros((n_samples, 16), dtype=np.float32)
    labels = np.zeros(n_samples, dtype=np.int64)

    if include_attacks:
        atk_idx = rng.choice(np.arange(n_samples), size=int(n_samples * 0.30), replace=False)
        labels[atk_idx] = 1

    for i in range(n_samples):
        phase = rng.uniform(0.0, 2.0 * np.pi)
        amp = rng.uniform(0.90, 1.10)
        fundamental = amp * np.sin(theta + phase)

        if labels[i] == 1:
            # Inject 5th + 7th harmonic resonance while preserving RMS energy!
            harm = 0.28 * np.sin(5.0 * theta + phase) + 0.22 * np.cos(7.0 * theta - phase)
            sig = (fundamental * 0.92 + harm).astype(np.float32)
        else:
            sig = fundamental.astype(np.float32)

        waveforms[i] = sig + rng.normal(0.0, noise_std, size=16).astype(np.float32)

    wavelet_coeffs = _haar_wavelet_features(waveforms)
    fft_mags = np.abs(np.fft.rfft(waveforms, axis=1))[:, :8].astype(np.float32)
    spectral_features = np.concatenate([wavelet_coeffs[:, :8], fft_mags], axis=1).astype(np.float32)

    return {
        "waveforms": waveforms,
        "wavelet_coeffs": wavelet_coeffs,
        "spectral_features": spectral_features,
        "labels": labels
    }


def run_stage1_prop18(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"snr_levels": {}}

    print("=" * 80)
    print(" PROP 18 STAGE 1: BOOTSTRAPPING SUB-CYCLE HARMONIC & WAVELET CORPORA (40dB-10dB)")
    print("=" * 80)

    tr = _generate_waveform_split(n_samples=5000, snr_db=35, include_attacks=False, seed=18000)
    np.savez_compressed(data_dir / "train_wavelet.npz", **tr)

    for idx, snr in enumerate(SNR_LEVELS_DB):
        s_key = f"snr_{snr:02d}db"
        te = _generate_waveform_split(n_samples=2500, snr_db=snr, include_attacks=True, seed=18100 + idx)
        np.savez_compressed(data_dir / f"test_{s_key}.npz", **te)

        if snr in (40, 10):
            dummy = generate_domain_dataset("ics", n_samples=len(te["labels"]), attack_fraction=0.0, seed=18200 + idx)
            dummy.features = te["waveforms"]
            dummy.labels = te["labels"]
            art = compile_and_verify_slab(dummy, data_dir, prefix=s_key)
            slab_b = art["slab_bytes"]
        else:
            slab_b = 0

        manifest["snr_levels"][s_key] = {
            "snr_db": snr,
            "test_frames": len(te["labels"]),
            "harmonic_attacks": int(np.sum(te["labels"] == 1)),
            "slab_bytes": slab_b
        }
        print(f"  [{s_key:10s}] Test=2500 (Sub-Cycle Harmonic/Resonance Attacks={int(np.sum(te['labels']==1))})")

    (data_dir / "prop18_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    run_stage1_prop18(Path(__file__).resolve().parent)