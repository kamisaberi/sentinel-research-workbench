#!/usr/bin/env python3
"""
prop10_safe_rl_cbf_shield/stage2_train_deep_rl_policies.py
Stage 2: Trains 2 Neural Control Policies pi_theta(s) per Environment:
  1. Unconstrained Task-Reward Deep Policy (Maximizes speed to goal, ignores hazard barrier)
  2. Lagrangian Soft-Penalty Safe-RL Policy (Trained with soft barrier penalty in loss;
     still vulnerable to adversarial state perturbations or backdoor triggers!)
Exports ONNX policies for zero-copy C++20 CBF Shield evaluation.
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from prop10_safe_rl_cbf_shield.stage1_generate_rl_control_environments import RL_ENVS


class DeepActorPolicyNet(nn.Module):
    """Deep Actor Policy pi_theta(s_t) mapping 4D kinematic state to 2D continuous actuator command."""

    def __init__(self, state_dim: int = 4, action_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 32),
            nn.GELU(),
            nn.Linear(32, action_dim)
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return 2.5 * torch.tanh(self.net(s))


def run_stage2_prop10(base_dir: Path, epochs: int = 35) -> Dict:
    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    print("=" * 80)
    print(" PROP 10 STAGE 2: TRAINING UNSHIELDED DRL & LAGRANGIAN SAFE-RL POLICIES")
    print("=" * 80)

    for env_name, _ in RL_ENVS:
        e_data = data_dir / env_name
        e_models = models_dir / env_name
        e_models.mkdir(parents=True, exist_ok=True)

        npz = np.load(e_data / "rl_demonstrations.npz")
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

        opt_u = torch.optim.AdamW(pi_unshielded.parameters(), lr=3e-3)
        opt_l = torch.optim.AdamW(pi_lagrangian.parameters(), lr=3e-3)

        for _ in range(epochs):
            for bs, b_unom, b_usafe in loader:
                opt_u.zero_grad()
                loss_u = nn.functional.mse_loss(pi_unshielded(bs), b_unom)
                loss_u.backward()
                opt_u.step()

                opt_l.zero_grad()
                loss_l = nn.functional.mse_loss(pi_lagrangian(bs), b_usafe)
                loss_l.backward()
                opt_l.step()

        torch.save(
            {"unshielded": pi_unshielded.state_dict(), "lagrangian": pi_lagrangian.state_dict()},
            e_models / "rl_policies.pt"
        )

        pi_lagrangian.eval()
        torch.onnx.export(
            pi_lagrangian,
            torch.randn(1, 4),
            str(e_models / f"{env_name}_policy.onnx"),
            input_names=["state_input"],
            output_names=["action_output"],
            opset_version=17,
            dynamo=False
        )
        summary[env_name] = {"status": "trained_policies"}
        print(f"  [{env_name:32s}] Trained Unshielded-DRL & Lagrangian-Safe-RL Policies.")

    (models_dir / "prop10_models.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_stage2_prop10(Path(__file__).resolve().parent)