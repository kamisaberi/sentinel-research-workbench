#!/usr/bin/env python3
"""
Importable PyTorch Flow-Level Models for Stage 4b (Pickle-Safe Across Isolated Subprocesses):
  - Unsupervised: USADFlowNet, USADFlowProbeWrapper, SentinelUnsupFlowNet
  - Supervised:   FlowMLPNet, FlowResNet1D, SentinelFlowSupNet
"""
import torch
import torch.nn as nn


class USADFlowNet(nn.Module):
    def __init__(self, d_in: int = 77, z_dim: int = 16):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, 48), nn.ReLU(), nn.Linear(48, z_dim))
        self.dec1 = nn.Sequential(nn.Linear(z_dim, 48), nn.ReLU(), nn.Linear(48, d_in))
        self.dec2 = nn.Sequential(nn.Linear(z_dim, 48), nn.ReLU(), nn.Linear(48, d_in))

    def forward(self, x: torch.Tensor):
        z = self.enc(x)
        w1 = self.dec1(z)
        w2 = self.dec2(z)
        w3 = self.dec2(self.enc(w1))
        return x, w1, w2, w3


class USADFlowProbeWrapper(nn.Module):
    def __init__(self, net: USADFlowNet):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor):
        xf, w1, _, w3 = self.net(x)
        return 0.5 * (xf - w1).pow(2).mean(dim=1) + 0.5 * (xf - w3).pow(2).mean(dim=1)


class SentinelUnsupFlowNet(nn.Module):
    def __init__(self, d_in: int = 77):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, 48), nn.LayerNorm(48), nn.GELU(), nn.Linear(48, 12), nn.GELU())
        self.dec = nn.Sequential(nn.Linear(12, 48), nn.GELU(), nn.Linear(48, d_in))
        self.register_buffer("res_med", torch.zeros(1, d_in))
        self.register_buffer("res_iqr", torch.ones(1, d_in))

    def residuals(self, x: torch.Tensor) -> torch.Tensor:
        return torch.abs(x - self.dec(self.enc(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.residuals(x)
        nr = torch.clamp((r - self.res_med) / self.res_iqr, min=0.0, max=35.0)
        topk = torch.topk(nr, k=min(8, x.size(-1)), dim=-1).values.mean(dim=-1)
        return 0.65 * topk + 0.35 * nr.mean(dim=-1)


class FlowMLPNet(nn.Module):
    def __init__(self, d_in: int = 77):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class FlowResNet1D(nn.Module):
    def __init__(self, d_in: int = 77):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2), nn.GELU(),
            nn.Conv1d(16, 16, kernel_size=5, padding=2), nn.GELU(),
        )
        self.head = nn.Sequential(nn.Linear(16 * d_in, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.unsqueeze(1)).flatten(1)
        return self.head(h).squeeze(-1)


class SentinelFlowSupNet(nn.Module):
    def __init__(self, d_in: int = 77):
        super().__init__()
        self.stem = nn.Linear(d_in, 64)
        self.b1 = nn.Sequential(nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64))
        self.head = nn.Sequential(nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = h + self.b1(h)
        return torch.sigmoid(self.head(h).squeeze(-1))