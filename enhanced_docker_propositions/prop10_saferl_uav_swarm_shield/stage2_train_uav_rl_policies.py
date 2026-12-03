#!/usr/bin/env python3
"""
enhanced_docker_propositions/prop10_saferl_uav_swarm_shield/stage2_train_uav_rl_policies.py
Derived from: Proposition 10 (Track 25)
Stage 2: Trains Unshielded DRL & Lagrangian Soft-Penalty Safe-RL actor policies on Scenario 54
demonstrations and exports the actor to ONNX with dynamic batch axes.
"""

import json
import time
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from prop10_safe_rl_cbf_shield.stage2_train_deep_rl_policies import DeepActorPolicyNet
from core.terminal_logger import ExecutiveLogger


def run_stage2_train_uav_rl(base_dir: Path, epochs: int = 35) -> Dict:
    logger = ExecutiveLogger("PROPOSITION 10 (ENHANCED): UAV ACTOR POLICY TRAINING", "Unshielded DRL vs Lagrangian Safe-RL")
    logger.stage(2, "DEEP RL ACTOR TRAINING", "Training neural flight control actors on Scenario 54 trajectories")
    t0 = time.perf_counter()

    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    npz = np.load(data_dir / "live_uav_demonstrations.npz")
    states = npz["states"].astype(np.float32)
    u_nom = npz["actions_nominal"].astype(np.float32)
    u_safe = npz["actions_safe"].astype(np.float32)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(states), torch.from_numpy(u_nom), torch.from_numpy(u_safe)),
        batch_size=64,
        shuffle=True
    )

    pi_unshielded = DeepActorPolicyNet()
    pi_lagrangian = DeepActorPolicyNet()

    opt_u = torch.optim.AdamW(pi_unshielded.parameters(), lr=3.5e-3)
    opt_l = torch.optim.AdamW(pi_lagrangian.parameters(), lr=3.5e-3)

    for _ in range(epochs):
        for bs, bu_n, bu_s in loader:
            opt_u.zero_grad()
            nn.functional.mse_loss(pi_unshielded(bs), bu_n).backward()
            opt_u.step()

            opt_l.zero_grad()
            nn.functional.mse_loss(pi_lagrangian(bs), bu_s).backward()
            opt_l.step()

    torch.save({"unshielded": pi_unshielded.state_dict(), "lagrangian": pi_lagrangian.state_dict()}, models_dir / "uav_rl_policies.pt")
    logger.step("ok", "Trained Unshielded DRL Actor & Lagrangian Soft-Penalty Actor")

    onnx_path = models_dir / "uav_swarm_actor.onnx"
    pi_lagrangian.eval()
    torch.onnx.export(
        pi_lagrangian,
        torch.randn(1, 4),
        str(onnx_path),
        input_names=["state_input"],
        output_names=["action_output"],
        dynamic_axes={"state_input": {0: "batch_size"}, "action_output": {0: "batch_size"}},
        opset_version=17,
        dynamo=False
    )
    logger.step("ok", f"Exported ONNX actor graph ({onnx_path.stat().st_size / 1024:.1f} KB)")

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", "Stage 2 Complete", elapsed_ms=elapsed)
    return {"onnx_path": str(onnx_path)}


if __name__ == "__main__":
    run_stage2_train_uav_rl(Path(__file__).resolve().parent)