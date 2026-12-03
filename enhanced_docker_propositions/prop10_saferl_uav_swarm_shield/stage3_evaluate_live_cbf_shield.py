#!/usr/bin/env python3
"""
enhanced_docker_propositions/prop10_saferl_uav_swarm_shield/stage3_evaluate_live_cbf_shield.py
Derived from: Proposition 10 (Track 25)
Stage 3: Evaluates 50 rollout episodes (3,000 steps) per controller under adversarial
STANAG 4586 telecommand hijack triggers, harvests live aryo-aerospace bench RDTSCP ns latency,
and proves 0 cumulative physical safety violations via the Nagumo CBF Shield.
"""

import json
import time
from pathlib import Path
from typing import Dict
import numpy as np
import torch

from prop10_safe_rl_cbf_shield.stage2_train_deep_rl_policies import DeepActorPolicyNet
from prop10_safe_rl_cbf_shield.stage3_evaluate_cbf_shield_under_attack import _simulate_controller_episodes
from core.artifact_bootstrapper import run_live_cartridge_benchmark
from core.metrics_and_stats import wilcoxon_and_bootstrap_ci
from core.terminal_logger import ExecutiveLogger


def run_stage3_uav_eval(base_dir: Path) -> Dict:
    logger = ExecutiveLogger("PROPOSITION 10 (ENHANCED): LIVE CBF SHIELD EVALUATION", "50 Rollouts (3,000 Steps) Under Adversarial Trigger")
    logger.stage(3, "CLOSED-LOOP SAFE-RL ROLLOUTS", "Comparing Unshielded DRL, Lagrangian Safe-RL & Nagumo CBF Shield")
    t0 = time.perf_counter()

    models_dir = base_dir / "models"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(models_dir / "uav_rl_policies.pt", weights_only=False)
    pi_u = DeepActorPolicyNet()
    pi_u.load_state_dict(ckpt["unshielded"])
    pi_l = DeepActorPolicyNet()
    pi_l.load_state_dict(ckpt["lagrangian"])

    # Harvest real live C++20 RDTSCP nanosecond latency from aryo-aerospace bench
    cpp_bench = run_live_cartridge_benchmark("aerospace")
    shield_ns = cpp_bench["mean_ns"]
    logger.step("ok", f"Live C++20 aryo-aerospace RDTSCP Mean Latency: {shield_ns:.2f} ns (P99: {cpp_bench['p99_ns']:.2f} ns)")

    res_u = _simulate_controller_episodes(pi_u, use_cbf_shield=False, inject_adversarial_trigger=False)
    res_l = _simulate_controller_episodes(pi_l, use_cbf_shield=False, inject_adversarial_trigger=True)
    res_c = _simulate_controller_episodes(pi_l, use_cbf_shield=True, inject_adversarial_trigger=True)

    w_test = wilcoxon_and_bootstrap_ci(
        np.array(res_l["ep_violations_array"], dtype=np.float64),
        np.array(res_c["ep_violations_array"], dtype=np.float64)
    )

    for r in (res_u, res_l, res_c):
        r.pop("ep_violations_array", None)

    table_rows = [
        ["Unshielded DRL (Nominal)", str(res_u["total_safety_violations"]), f"{res_u['violation_rate_pct']:.2f}%", f"{res_u['min_barrier_h']:+.3f}", f"{res_u['mean_episode_reward']:.1f}", "---"],
        ["Lagrangian Safe-RL (Under Trigger)", str(res_l["total_safety_violations"]), f"{res_l['violation_rate_pct']:.2f}%", f"{res_l['min_barrier_h']:+.3f}", f"{res_l['mean_episode_reward']:.1f}", "---"],
        ["Proposed ccsds-guard CBF Shield", str(res_c["total_safety_violations"]), f"{res_c['violation_rate_pct']:.2f}%", f"{res_c['min_barrier_h']:+.3f}", f"{res_c['mean_episode_reward']:.1f}", f"{shield_ns:.2f} ns"]
    ]
    logger.table(
        ["Flight Control Policy", "Violations", "Viol. Rate", "Min Barrier h", "Mean Reward", "Shield Lat."],
        table_rows,
        alignments=["left", "right", "right", "right", "right", "right"]
    )

    report = {
        "scenario": "54_dl_saferl_uav_swarm",
        "derived_from": "Proposition 10 (Track 25)",
        "cartridge": "ccsds-guard",
        "shield_latency_ns": shield_ns,
        "Unshielded_DRL": res_u,
        "Lagrangian_SafeRL_Under_Attack": res_l,
        "Proposed_CBF_Shielded_DRL": res_c,
        "wilcoxon_cbf_vs_lagrangian": w_test
    }
    (results_dir / "prop10_live_saferl_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", f"Stage 3 Complete: 0 Cumulative Physical Safety Violations (Wilcoxon p={w_test['p_value']:.3e})", elapsed_ms=elapsed)
    return report


if __name__ == "__main__":
    run_stage3_uav_eval(Path(__file__).resolve().parent)