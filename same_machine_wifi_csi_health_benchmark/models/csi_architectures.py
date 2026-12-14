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
    6. SentinelCSIHyperNet   (Decoupled DC-Shift Equivariant Dual-Stream TCN + Multi-Scale
                              Cross-Antenna Spatial Block + RBF-HSIC Disentanglement +
                              Split-Conformal Temperature Calibration)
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
    Decoupled DC-Shift Equivariant Dual-Stream TCN + Multi-Scale Spatial Architecture:
      - Dynamic AC Stream: Operates strictly on centered trajectories (x - x_T), step differences dx,
        and temporal Doppler standard deviation std_t(x). Fully translation-invariant:
        F(x + c) == F(x) identically for all constant drift vectors c in R^C.
      - Carrier Drift Stream: Encodes DC baseline subcarrier attenuation strictly into z_drift (4-d).
      - RBF-HSIC Disentanglement: Enforces statistical independence between z_drift and z_event (8-d).
      - Dual Classification Head: Reads [z_event, h_dyn] for sharp multi-class activity recognition.
    """
    def __init__(self, seq_len: int, n_ch: int, n_classes: int, hid: int = 64):
        super().__init__()
        self.seq_len = seq_len
        self.n_ch = n_ch
        self.n_classes = n_classes

        # Dynamic Stream: Multi-Scale Dilated Temporal Convolutions over [x_cent, dx]
        self.tcn1 = nn.Conv1d(2 * n_ch, hid, kernel_size=3, padding=0)
        self.tcn2 = nn.Conv1d(hid, hid, kernel_size=3, dilation=2, padding=0)
        self.tcn3 = nn.Conv1d(hid, hid, kernel_size=3, dilation=4, padding=0)

        # Multi-Scale Spatial Cross-Channel Interaction Stream over normalized AC spectrogram
        self.spatial_conv = nn.Sequential(
            nn.Conv1d(n_ch, hid, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv1d(hid, hid, kernel_size=5, padding=2), nn.GELU(),
        )

        # Dynamic fusion: merges multi-scale temporal dynamics + spatial patterns + Doppler std
        self.dyn_proj = nn.Sequential(
            nn.Linear(hid * 3 + n_ch, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
        )

        # Disentangled Latents: z_drift (4-d) from DC carrier profile, z_event (8-d) from dynamic motion
        self.fc_drift_enc = nn.Sequential(nn.Linear(n_ch, 32), nn.GELU(), nn.Linear(32, 4))
        self.fc_drift_lv = nn.Sequential(nn.Linear(n_ch, 32), nn.GELU(), nn.Linear(32, 4))

        self.fc_event_enc = nn.Linear(hid, 8)
        self.fc_event_lv = nn.Linear(hid, 8)

        # Decoder reconstructs the DC baseline carrier profile from the combined latent code
        self.dec = nn.Sequential(
            nn.Linear(12, hid),
            nn.GELU(),
            nn.Linear(hid, n_ch),
        )

        # Classifier reads strictly shift-invariant features: [z_event (8-d), h_dyn (hid)]
        self.cls_head = nn.Sequential(
            nn.Linear(8 + hid, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, n_classes),
        )
        self.register_buffer("temp", torch.tensor(1.0))

    def encode_all(self, x: torch.Tensor):
        B, L, C = x.shape
        # 1. Translation-invariant dynamic features (invariant to constant DC offsets)
        x_ref = x[:, -1:, :]
        x_cent = x - x_ref
        dx = F.pad(x[:, 1:, :] - x[:, :-1, :], (0, 0, 1, 0))
        std_x = torch.std(x, dim=1)  # (B, C) - strictly shift invariant!

        # Multi-scale temporal dilation
        feat_t = torch.cat([x_cent, dx], dim=-1).transpose(1, 2)  # (B, 2C, L)
        h1 = F.gelu(self.tcn1(F.pad(feat_t, (2, 0))))
        h2 = F.gelu(self.tcn2(F.pad(h1, (4, 0)))) + h1
        h3 = F.gelu(self.tcn3(F.pad(h2, (8, 0)))) + h2

        # Multi-scale spatial stream over zero-mean AC fluctuations
        x_ac = (x - x.mean(dim=1, keepdim=True)).transpose(1, 2)  # (B, C, L)
        h_sp = self.spatial_conv(x_ac)  # (B, hid, L)

        # Dynamic motion summary (100% shift invariant)
        h_dyn_raw = torch.cat([h3.mean(dim=-1), h3[:, :, -1], h_sp.mean(dim=-1), std_x], dim=-1)
        h_dyn = self.dyn_proj(h_dyn_raw)

        # 2. Decoupled latents
        # z_drift: captures slow carrier attenuation and environmental humidity
        mu_drift = self.fc_drift_enc(x.mean(dim=1))
        lv_drift = torch.clamp(self.fc_drift_lv(x.mean(dim=1)), -6.0, 4.0)

        # z_event: captures physical human motion, Doppler shifts, and gestures
        mu_event = self.fc_event_enc(h_dyn)
        lv_event = torch.clamp(self.fc_event_lv(h_dyn), -6.0, 4.0)

        mu = torch.cat([mu_drift, mu_event], dim=-1)  # (B, 12)
        lv = torch.cat([lv_drift, lv_event], dim=-1)  # (B, 12)

        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if self.training else mu
        rec_last = self.dec(z)

        # Classification strictly depends on shift-invariant event representation
        logits = self.cls_head(torch.cat([mu[:, 4:12], h_dyn], dim=-1))
        return logits, mu, lv, rec_last

    def forward(self, x: torch.Tensor):
        logits, _, _, rec_last = self.encode_all(x)
        probs = F.softmax(logits / torch.clamp(self.temp, min=0.2, max=5.0), dim=-1)
        rec_err = (x.mean(dim=1) - rec_last).pow(2).mean(dim=-1)
        return probs, rec_err