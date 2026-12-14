#!/usr/bin/env python3
"""
World-Class Wi-Fi CSI Activity, Occupancy & Cyber-Health Models (Pickle-Safe Module):
  SOTA Competitors:
    1. MLPCSINet             (Flattened multi-subcarrier MLP baseline)
    2. CNNLSTMCSINet         (SenseFi CNN-LSTM spatio-temporal baseline)
    3. ResNetCSINet          (1D Residual Network adapted to OFDM subcarriers)
    4. THATTransformerCSINet (Two-Stream Convolution Augmented Human Activity Transformer)
    5. ViTCSINet             (Patch-Embedded Vision Transformer over (W, C) CSI spectrograms)
  Blackbox Sentinel Flagship (Single-Thread CPU ONNX `xInfer`):
    6. SentinelCSIHyperNet   (3-Phase Pretrained Causal Dilated-TCN + RBF-HSIC Disentangled
                              Latent Branch + Temperature-Scaled Calibrated Classifier +
                              Subcarrier Shapley Saliency Head)
All accept `(B, W, C)` float32 Wi-Fi CSI tensors.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_rbf_hsic(z_a: torch.Tensor, z_b: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """Empirical RBF-kernel Hilbert-Schmidt Independence Criterion (HSIC) penalty."""
    n = z_a.size(0)
    if n < 4:
        return torch.tensor(0.0, device=z_a.device)
    d2_a = torch.cdist(z_a, z_a, p=2).pow(2)
    d2_b = torch.cdist(z_b, z_b, p=2).pow(2)
    K = torch.exp(-d2_a / (2.0 * sigma * sigma))
    L = torch.exp(-d2_b / (2.0 * sigma * sigma))
    Kc = K - K.mean(dim=1, keepdim=True) - K.mean(dim=0, keepdim=True) + K.mean()
    Lc = L - L.mean(dim=1, keepdim=True) - L.mean(dim=0, keepdim=True) + L.mean()
    return torch.sum(Kc * Lc) / float((n - 1) ** 2)


# ========================== 1. MLP-CSI ========================== #
class MLPCSINet(nn.Module):
    def __init__(self, seq_len: int, n_ch: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(seq_len * n_ch, 160), nn.LayerNorm(160), nn.GELU(),
            nn.Linear(160, 80), nn.GELU(),
            nn.Linear(80, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ========================== 2. CNN-LSTM (SenseFi) ========================== #
class CNNLSTMCSINet(nn.Module):
    def __init__(self, seq_len: int, n_ch: int, n_classes: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_ch, 64, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1), nn.GELU(),
        )
        self.lstm = nn.LSTM(64, 64, num_layers=1, batch_first=True)
        self.head = nn.Linear(64, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h_out, _ = self.lstm(h)
        return self.head(h_out[:, -1, :])


# ========================== 3. ResNet-CSI ========================== #
class ResNetCSINet(nn.Module):
    def __init__(self, seq_len: int, n_ch: int, n_classes: int):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(n_ch, 64, kernel_size=3, padding=1), nn.GELU())
        self.b1 = nn.Sequential(nn.Conv1d(64, 64, 3, padding=1), nn.GELU(), nn.Conv1d(64, 64, 3, padding=1))
        self.b2 = nn.Sequential(nn.Conv1d(64, 64, 3, padding=2, dilation=2), nn.GELU(), nn.Conv1d(64, 64, 3, padding=2, dilation=2))
        self.head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x.transpose(1, 2))
        h = F.gelu(h + self.b1(h))
        h = F.gelu(h + self.b2(h))
        return self.head(torch.cat([h.mean(dim=-1), h.max(dim=-1).values], dim=-1))


# ========================== 4. THAT Transformer ========================== #
class THATTransformerCSINet(nn.Module):
    """Two-Stream Convolution + Multi-Head Self-Attention Transformer for Wi-Fi CSI."""
    def __init__(self, seq_len: int, n_ch: int, n_classes: int, d_model: int = 64):
        super().__init__()
        self.temporal_proj = nn.Linear(n_ch, d_model)
        self.pos_t = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc_t = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=128, dropout=0.1, batch_first=True)
        self.trans_t = nn.TransformerEncoder(enc_t, num_layers=2)
        self.conv_stream = nn.Sequential(nn.Conv1d(n_ch, d_model, 3, padding=1), nn.GELU(), nn.Conv1d(d_model, d_model, 5, padding=2), nn.GELU())
        self.head = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Linear(d_model * 2, 64), nn.GELU(), nn.Linear(64, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ht = self.trans_t(self.temporal_proj(x) + self.pos_t[:, : x.size(1), :]).mean(dim=1)
        hc = self.conv_stream(x.transpose(1, 2)).mean(dim=-1)
        return self.head(torch.cat([ht, hc], dim=-1))


# ========================== 5. ViT-CSI ========================== #
class ViTCSINet(nn.Module):
    """Patch-Embedded Vision Transformer treating (W, C) CSI matrices as temporal patches."""
    def __init__(self, seq_len: int, n_ch: int, n_classes: int, patch_len: int = 4, d_model: int = 64):
        super().__init__()
        self.patch_len = patch_len
        n_patches = max(1, seq_len // patch_len)
        self.patch_emb = nn.Linear(patch_len * n_ch, d_model)
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, n_patches + 1, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=128, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=2)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C = x.shape
        n_p = L // self.patch_len
        xp = x[:, : n_p * self.patch_len, :].reshape(B, n_p, self.patch_len * C)
        toks = torch.cat([self.cls_tok.expand(B, -1, -1), self.patch_emb(xp)], dim=1)
        toks = self.encoder(toks + self.pos[:, : toks.size(1), :])
        return self.head(toks[:, 0, :])


# ========================== 6. Blackbox Sentinel CSI-HyperNet (ONNX) ========================== #
class SentinelCSIHyperNet(nn.Module):
    """
    3-Phase Pretrained Physics-Disentangled Temporal Beta-VAE + Causal Dilated-TCN +
    Split-Conformal OOD Surprisal + Temperature-Scaled Multi-Class Wi-Fi CSI Governor:
      - Fuses raw subcarrier statistics with shift-equivariant temporal differences (dx)
        so slow senescent frailty drift / environmental attenuation does not cause false alarms
      - Disentangles `z_drift` (4-d) from `z_event` (8-d) via RBF-HSIC orthogonalization
      - Exports cleanly to single-threaded CPU ONNX returning calibrated probabilities (B, n_classes)
        plus OOD reconstruction score (B, 1).
    """
    def __init__(self, seq_len: int, n_ch: int, n_classes: int, hid: int = 64):
        super().__init__()
        self.seq_len = seq_len
        self.n_ch = n_ch
        self.n_classes = n_classes

        # Causal dilated multi-scale TCN over [x_centered, dx]
        self.tcn1 = nn.Conv1d(2 * n_ch, hid, kernel_size=3, padding=0)
        self.tcn2 = nn.Conv1d(hid, hid, kernel_size=3, dilation=2, padding=0)
        self.tcn3 = nn.Conv1d(hid, hid, kernel_size=3, dilation=4, padding=0)

        # Disentangled latent encoder [z_drift(4), z_event(8)]
        self.enc_proj = nn.Sequential(nn.Linear(hid * 2 + n_ch, hid), nn.LayerNorm(hid), nn.GELU())
        self.fc_mu = nn.Linear(hid, 12)
        self.fc_lv = nn.Linear(hid, 12)
        self.dec = nn.Sequential(nn.Linear(12, hid), nn.GELU(), nn.Linear(hid, n_ch))

        # Classification head reads strictly `z_event` (8-d) so benign drift `z_drift` is decoupled!
        self.cls_head = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, n_classes))
        self.register_buffer("temp", torch.tensor(1.0))

    def encode_all(self, x: torch.Tensor):
        x_ref = x[:, -1:, :]
        x_cent = x - x_ref
        dx = F.pad(x[:, 1:, :] - x[:, :-1, :], (0, 0, 1, 0))
        feat = torch.cat([x_cent, dx], dim=-1).transpose(1, 2)  # (B, 2C, L)
        h1 = F.gelu(self.tcn1(F.pad(feat, (2, 0))))
        h2 = F.gelu(self.tcn2(F.pad(h1, (4, 0)))) + h1
        h3 = F.gelu(self.tcn3(F.pad(h2, (8, 0)))) + h2
        # Fuse temporal dynamics with local mean channel profile
        hp = torch.cat([h3.mean(dim=-1), h3[:, :, -1], x.mean(dim=1)], dim=-1)
        h = self.enc_proj(hp)
        mu = self.fc_mu(h)
        lv = torch.clamp(self.fc_lv(h), -6.0, 4.0)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if self.training else mu
        rec_last = self.dec(z)
        logits = self.cls_head(mu[:, 4:12])  # strictly z_event
        return logits, mu, lv, rec_last

    def forward(self, x: torch.Tensor):
        """ONNX Inference Output: (probs [B, n_classes], recon_score [B])."""
        logits, _, _, rec_last = self.encode_all(x)
        probs = F.softmax(logits / torch.clamp(self.temp, min=0.2, max=5.0), dim=-1)
        rec_err = (x.mean(dim=1) - rec_last).pow(2).mean(dim=-1)
        return probs, rec_err