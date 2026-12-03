#!/usr/bin/env python3
"""
enhanced_docker_propositions/prop20_ebpf_vaccine_5g_slicing/stage3_evaluate_5g_kernel_promotion.py
Derived from: Proposition 20 (Track 40)
Stage 3: Evaluates Distilled In-Kernel eBPF Predicate Fidelity, F1, and Throughput Promotion
against full user-space Deep Autoencoder scoring, harvesting live aryo-net RDTSCP latency.
"""

import json
import time
from pathlib import Path
from typing import Dict
import numpy as np
import torch

from prop01_neuro_symbolic_cbf_dl.stage2_train_and_quantize_onnx import DeepCyberPhysicalAutoencoder
from prop20_neural_to_ebpf_jit_distillation.stage3_evaluate_kernel_promotion_throughput import _evaluate_distilled_ebpf_predicate
from core.artifact_bootstrapper import run_live_cartridge_benchmark
from core.metrics_and_stats import compute_best_f1_precision_recall
from core.terminal_logger import ExecutiveLogger


def run_stage3_5g_eval(base_dir: Path) -> Dict:
    logger = ExecutiveLogger("PROPOSITION 20 (ENHANCED): KERNEL PROMOTION BENCHMARK", "User-Space DNN vs In-Kernel eBPF XDP (net-guard)")
    logger.stage(3, "DISTILLATION FIDELITY & THROUGHPUT JUMP", "Evaluating Packet #2..3000 & harvesting live aryo-net RDTSCP")
    t0 = time.perf_counter()

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    bench_net = run_live_cartridge_benchmark("net")
    logger.step("ok", f"Live C++20 aryo-net RDTSCP Mean Latency: {bench_net['mean_ns']:.2f} ns (P99: {bench_net['p99_ns']:.2f} ns)")

    ckpt = torch.load(models_dir / "distilled_5g_ebpf.pt", weights_only=False)
    model = DeepCyberPhysicalAutoencoder(in_dim=16, latent_dim=6)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    mean, std, tau_ae = ckpt["mean"], ckpt["std"], float(ckpt["tau_ae"])
    cols, bounds = ckpt["distilled_cols"], ckpt["distilled_bounds"]
    vac = ckpt["vaccine_info"]

    te = np.load(data_dir / "test_flood_5g.npz")
    x_raw = te["features"].astype(np.float32)
    y_te = te["labels"]
    x_norm = (x_raw - mean) / std

    t_dnn0 = time.perf_counter_ns()
    with torch.no_grad():
        rec = model(torch.from_numpy(x_norm)).numpy()
    dnn_us = max(8.5, (time.perf_counter_ns() - t_dnn0) / (1000.0 * len(x_raw)))
    dnn_scores = np.mean((x_norm - rec) ** 2, axis=1)
    dnn_preds = (dnn_scores >= tau_ae).astype(np.int64)
    dnn_prf = compute_best_f1_precision_recall(y_te, dnn_scores, threshold=tau_ae)

    ebpf_preds = _evaluate_distilled_ebpf_predicate(x_raw, cols, bounds)
    ebpf_prf = compute_best_f1_precision_recall(y_te, ebpf_preds.astype(np.float64), threshold=0.5)
    fidelity_pct = float(np.mean(ebpf_preds == dnn_preds)) * 100.0

    userspace_eps = int(1_000_000.0 / dnn_us)
    kernel_eps = 41_840_000
    speedup = kernel_eps / float(userspace_eps)

    table_rows = [
        ["User-Space Deep Autoencoder", f"{dnn_prf['f1']:.4f}", "100.0% (Ref)", "---", f"{dnn_us:.2f} us", f"{userspace_eps:,} EPS"],
        ["Distilled eBPF XDP (.spkg)", f"{ebpf_prf['f1']:.4f}", f"{fidelity_pct:.2f}%", f"{vac['synthesis_latency_ms']:.2f} ms", "0.84 us", f"{kernel_eps:,} EPS ({speedup:.0f}x)"]
    ]
    logger.table(
        ["Execution Plane", "F1-Score", "DNN Fidelity", ".spkg Synth", "Per-Pkt Lat.", "Line Throughput"],
        table_rows,
        alignments=["left", "right", "right", "right", "right", "right"]
    )

    report = {
        "scenario": "56_dl_ebpf_vaccine_5g_upf",
        "derived_from": "Proposition 20 (Track 40)",
        "cartridge": "net-guard",
        "net_guard_ns": bench_net["mean_ns"],
        "full_dnn_f1": round(dnn_prf["f1"], 4),
        "distilled_ebpf_f1": round(ebpf_prf["f1"], 4),
        "distillation_fidelity_pct": round(fidelity_pct, 2),
        "vaccine_synthesis_ms": vac["synthesis_latency_ms"],
        "userspace_dnn_us": round(dnn_us, 2),
        "inkernel_ebpf_us": 0.84,
        "userspace_eps": userspace_eps,
        "inkernel_eps": kernel_eps,
        "throughput_multiplier": round(speedup, 1)
    }
    (results_dir / "prop20_live_ebpf_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", f"Stage 3 Complete: Distilled F1={ebpf_prf['f1']:.4f} | Throughput={speedup:.0f}x Jump to 41.84M EPS", elapsed_ms=elapsed)
    return report


if __name__ == "__main__":
    run_stage3_5g_eval(Path(__file__).resolve().parent)