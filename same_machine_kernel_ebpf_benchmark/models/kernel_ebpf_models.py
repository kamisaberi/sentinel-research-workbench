#!/usr/bin/env python3
"""
Pickle-Safe Syscall Sequence Models for Project #1 Stage 3 (BETH >1.14M eBPF Syscall Corpus):
  1. DeepLogSyscallNet       (ACM CCS '17 LSTM next-syscall predictor)
  2. SyscallCNN1DNet         (1D-CNN classifier)
  3. SyscallTransformerNet   (Self-attention Transformer classifier)
  4. SentinelKernelHyperNet  (3-Phase Pretrained Causal Dilated-TCN + Kernel-Invariant Numeric
                              Context Fusion + Temperature Scaling + Zero-Day OOD Surprisal ONNX)
All accept `(B, W, 8)` float32/int64 sequences: [eventId, processId, parentPid, userId, mountNs, argsNum, retVal, dt_log].
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepLogSyscallNet(nn.Module):
    def __init__(self, vocab_size: int = 128, emb_dim: int = 24, hid: int = 64):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim + 7, hid, num_layers=2, batch_first=True)
        self.head = nn.Linear(hid, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ev_ids = torch.clamp(x[:, :, 0].long(), 0, self.emb.num_embeddings - 1)
        num_f = x[:, :, 1:]  # (B, W, 7)
        inp = torch.cat([self.emb(ev_ids[:, :-1]), num_f[:, :-1, :]], dim=-1)
        h, _ = self.lstm(inp)
        logits = self.head(h)
        target = ev_ids[:, 1:]
        nll = -F.log_softmax(logits, dim=-1).gather(2, target.unsqueeze(-1)).squeeze(-1)
        return nll.mean(dim=-1)


class SyscallCNN1DNet(nn.Module):
    def __init__(self, vocab_size: int = 128, emb_dim: int = 24):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.conv = nn.Sequential(
            nn.Conv1d(emb_dim + 7, 64, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1), nn.GELU(),
        )
        self.head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ev_ids = torch.clamp(x[:, :, 0].long(), 0, self.emb.num_embeddings - 1)
        h_in = torch.cat([self.emb(ev_ids), x[:, :, 1:]], dim=-1).transpose(1, 2)
        h = self.conv(h_in)
        feat = torch.cat([h.mean(dim=-1), h.max(dim=-1).values], dim=-1)
        return self.head(feat).squeeze(-1)


class SyscallTransformerNet(nn.Module):
    def __init__(self, vocab_size: int = 128, seq_len: int = 16, d_model: int = 64):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 24, padding_idx=0)
        self.in_proj = nn.Linear(24 + 7, d_model)
        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=128, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=2)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ev_ids = torch.clamp(x[:, :, 0].long(), 0, self.emb.num_embeddings - 1)
        h = self.in_proj(torch.cat([self.emb(ev_ids), x[:, :, 1:]], dim=-1)) + self.pos[:, : x.size(1), :]
        h = self.encoder(h)
        return self.head(h.mean(dim=1)).squeeze(-1)


class SentinelKernelHyperNet(nn.Module):
    """
    3-Phase Pretrained + Contrastive/Focal Fine-Tuned + Temperature-Scaled + Zero-Day OOD ONNX:
      - Stream A: Causal Left-Padded Dilated 1D-TCN over semantic syscall IDs + kernel flags
      - Stream B: Phase-1 Next-Syscall Surprisal OOD Head + Statistical Feature Envelope
    """
    def __init__(self, vocab_size: int = 128, emb_dim: int = 24, hid: int = 64):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.tcn1 = nn.Conv1d(emb_dim + 7, hid, kernel_size=3, padding=0)
        self.tcn2 = nn.Conv1d(hid, hid, kernel_size=3, dilation=2, padding=0)
        self.tcn3 = nn.Conv1d(hid, hid, kernel_size=3, dilation=4, padding=0)
        self.lm_head = nn.Linear(hid, vocab_size)
        self.stat_net = nn.Sequential(nn.Linear(14, hid), nn.LayerNorm(hid), nn.GELU())
        self.proj = nn.Sequential(nn.Linear(hid * 3, hid), nn.LayerNorm(hid), nn.GELU())
        self.cls_head = nn.Linear(hid, 1)

        self.register_buffer("temp", torch.tensor(1.0))
        self.register_buffer("ood_tau", torch.tensor(6.0))
        self.register_buffer("ood_scale", torch.tensor(1.0))

    def encode_causal(self, x: torch.Tensor):
        ev_ids = torch.clamp(x[:, :, 0].long(), 0, self.vocab_size - 1)
        num_f = x[:, :, 1:]
        inp = torch.cat([self.emb(ev_ids), num_f], dim=-1).transpose(1, 2)
        h1 = F.gelu(self.tcn1(F.pad(inp, (2, 0))))
        h2 = F.gelu(self.tcn2(F.pad(h1, (4, 0)))) + h1
        h3 = F.gelu(self.tcn3(F.pad(h2, (8, 0)))) + h2
        h_seq = h3.transpose(1, 2)

        logits_lm = self.lm_head(h_seq[:, :-1, :])
        target = ev_ids[:, 1:]
        nll = -F.log_softmax(logits_lm, dim=-1).gather(2, target.unsqueeze(-1)).squeeze(-1)
        ood_nll = 0.65 * nll.mean(dim=-1) + 0.35 * nll.max(dim=-1).values

        stats = torch.cat([num_f.mean(dim=1), num_f.max(dim=1).values], dim=-1)  # (B, 14)
        h_stat = self.stat_net(stats)
        z = self.proj(torch.cat([h3.mean(dim=-1), h3.max(dim=-1).values, h_stat], dim=-1))
        return z, logits_lm, ood_nll

    def forward_logit_and_emb(self, x: torch.Tensor):
        z, _, ood_nll = self.encode_causal(x)
        return self.cls_head(z).squeeze(-1), F.normalize(z, p=2, dim=-1), ood_nll

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z, _, ood_nll = self.encode_causal(x)
        p_sup = torch.sigmoid(self.cls_head(z).squeeze(-1) / torch.clamp(self.temp, min=0.2, max=5.0))
        p_ood = torch.sigmoid((ood_nll - self.ood_tau) / torch.clamp(self.ood_scale, min=0.1))
        return torch.maximum(p_sup, p_ood)