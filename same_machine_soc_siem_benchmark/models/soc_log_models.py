#!/usr/bin/env python3
"""
World-Class Peer-Reviewed SOC Log & Session Anomaly Detection Models (Pickle-Safe Module):
  Unsupervised Competitors:
    1. DeepLogNet       (Du et al., ACM CCS 2017 — LSTM next-log-key predictor)
    2. LogAnomalyNet    (Meng et al., IJCAI 2019 — Dual-branch Sequential + Quantitative Count LSTM)
  Supervised / Robust Competitors:
    3. LogRobustNet     (Zhang et al., ACM ESEC/FSE 2019 — Attention-weighted Bi-LSTM)
    4. NeuralLogNet     (Le & Zhang, IEEE/ACM ASE 2021 — Multi-Head Self-Attention Transformer)
  Blackbox Sentinel Flagship Models (Exported to Single-Threaded CPU ONNX `xInfer`):
    5. SentinelSOCUnsupNet    (Self-supervised causal dilated TCN + template-count reconstruction)
    6. SentinelSOCHyperNet    (3-Phase Pretrained + Contrastive/Focal Fine-Tuned + Temperature-Scaled
                               Dual-Stream Dilated TCN + Quantitative Count/Entropy Fusion)
All models accept identical `(B, W)` `int64` template-ID sequences for 100% apples-to-apples `taskset -c 0` probing.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ========================== 1. DeepLog (ACM CCS 2017) ========================== #
class DeepLogNet(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 32, hid_dim: int = 64, num_layers: int = 2):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hid_dim, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hid_dim, vocab_size)

    def forward_logits(self, x_seq: torch.Tensor) -> torch.Tensor:
        # Predict every next token x_seq[:, 1:] from x_seq[:, :-1]
        h, _ = self.lstm(self.emb(x_seq[:, :-1]))
        return self.head(h)  # (B, W-1, V)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Returns scalar negative log-likelihood anomaly score per sequence."""
        logits = self.forward_logits(x_seq)
        target = x_seq[:, 1:]
        log_p = F.log_softmax(logits, dim=-1)
        nll = -log_p.gather(2, target.unsqueeze(-1)).squeeze(-1)  # (B, W-1)
        mask = (target != 0).float()
        return (nll * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1.0)


# ========================== 2. LogAnomaly (IJCAI 2019) ========================== #
class LogAnomalyNet(nn.Module):
    """Dual-branch LSTM fusing sequential template embeddings + quantitative count vectors."""
    def __init__(self, vocab_size: int, emb_dim: int = 32, hid_dim: int = 64):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.seq_lstm = nn.LSTM(emb_dim, hid_dim, num_layers=1, batch_first=True)
        self.cnt_proj = nn.Sequential(nn.Linear(vocab_size, hid_dim), nn.GELU(), nn.Linear(hid_dim, hid_dim))
        self.fuse_head = nn.Linear(hid_dim * 2, vocab_size)
        self.cnt_dec = nn.Sequential(nn.Linear(hid_dim, 48), nn.GELU(), nn.Linear(48, vocab_size))

    def forward_dual(self, x_seq: torch.Tensor):
        h_seq, _ = self.seq_lstm(self.emb(x_seq[:, :-1]))
        h_last = h_seq[:, -1, :]
        # Quantitative count vector over prefix
        cnt = F.one_hot(x_seq, num_classes=self.vocab_size).float().sum(dim=1)
        cnt_log = torch.log1p(cnt)
        h_cnt = self.cnt_proj(cnt_log)
        next_logits = self.fuse_head(torch.cat([h_last, h_cnt], dim=-1))
        cnt_rec = self.cnt_dec(h_cnt)
        return next_logits, cnt_rec, cnt_log

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        next_logits, cnt_rec, cnt_log = self.forward_dual(x_seq)
        last_tok = x_seq[:, -1]
        nll = F.cross_entropy(next_logits, last_tok, reduction="none")
        cnt_err = (cnt_log - cnt_rec).pow(2).mean(dim=-1)
        return 0.6 * nll + 0.4 * cnt_err * 10.0


# ========================== 3. LogRobust (ACM ESEC/FSE 2019) ========================== #
class LogRobustNet(nn.Module):
    """Attention-weighted Bidirectional LSTM over log template sequences."""
    def __init__(self, vocab_size: int, emb_dim: int = 48, hid_dim: int = 64):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.bilstm = nn.LSTM(emb_dim, hid_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.att_w = nn.Linear(hid_dim * 2, 1)
        self.cls = nn.Sequential(nn.Linear(hid_dim * 2, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        h, _ = self.bilstm(self.emb(x_seq))  # (B, W, 2H)
        w = F.softmax(self.att_w(h), dim=1)
        ctx = torch.sum(w * h, dim=1)
        return self.cls(ctx).squeeze(-1)  # raw logit


# ========================== 4. NeuralLog (IEEE/ACM ASE 2021) ========================== #
class NeuralLogNet(nn.Module):
    """Multi-Head Self-Attention Transformer Encoder over positional semantic log embeddings."""
    def __init__(self, vocab_size: int, seq_len: int = 24, d_model: int = 64, n_heads: int = 4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=128, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.cls = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        h = self.emb(x_seq) + self.pos[:, : x_seq.size(1), :]
        h = self.encoder(h)
        return self.cls(h.mean(dim=1)).squeeze(-1)  # raw logit


# ========================== 5. Blackbox Sentinel Dual-Stream Unsupervised ONNX ========================== #
class SentinelSOCUnsupNet(nn.Module):
    """
    Lightweight Causal Dilated 1D-TCN + Quantitative Count Autoencoder exported to 1-Thread CPU ONNX.
    Captures both sequential ordering anomalies and count-vector anomalies without LSTM recurrence overhead.
    """
    def __init__(self, vocab_size: int, emb_dim: int = 24, hid: int = 48):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.tcn1 = nn.Conv1d(emb_dim, hid, kernel_size=3, padding=1)
        self.tcn2 = nn.Conv1d(hid, hid, kernel_size=3, dilation=2, padding=2)
        self.seq_dec = nn.Linear(hid, emb_dim)
        self.cnt_enc = nn.Sequential(nn.Linear(vocab_size, 32), nn.GELU(), nn.Linear(32, 12), nn.GELU())
        self.cnt_dec = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, vocab_size))
        self.register_buffer("cnt_med", torch.zeros(1, vocab_size))
        self.register_buffer("cnt_iqr", torch.ones(1, vocab_size))

    def forward_components(self, x_seq: torch.Tensor):
        e = self.emb(x_seq)  # (B, W, E)
        h = F.gelu(self.tcn1(e.transpose(1, 2)))
        h = F.gelu(self.tcn2(h)).transpose(1, 2)
        e_rec = self.seq_dec(h)
        cnt = torch.log1p(F.one_hot(x_seq, num_classes=self.vocab_size).float().sum(dim=1))
        cnt_rec = self.cnt_dec(self.cnt_enc(cnt))
        return e, e_rec, cnt, cnt_rec

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        e, e_rec, cnt, cnt_rec = self.forward_components(x_seq)
        seq_err = (e - e_rec).pow(2).mean(dim=(1, 2))
        r_cnt = torch.abs(cnt - cnt_rec)
        n_cnt = torch.clamp((r_cnt - self.cnt_med) / self.cnt_iqr, min=0.0, max=35.0)
        cnt_sc = 0.65 * torch.topk(n_cnt, k=min(4, self.vocab_size), dim=-1).values.mean(dim=-1) + 0.35 * n_cnt.mean(dim=-1)
        return 0.40 * seq_err + 0.60 * cnt_sc


# ========================== 6. Blackbox Sentinel 3-Phase HyperNet ONNX ========================== #
class SentinelSOCHyperNet(nn.Module):
    """
    Flagship 3-Phase Pretrained + Contrastive/Focal Fine-Tuned + Temperature-Scaled ONNX SOC Correlator:
      - Stream A: Multi-Scale Causal Dilated 1D-TCN over semantic log-key embeddings
      - Stream B: In-Graph Quantitative Template Count Vector + Shannon Sequence Entropy Encoder
      - Embedded Temperature buffer `temp` calibrated strictly on held-out X_cal for minimal ECE
      - Single-file ONNX output: calibrated anomaly probability P(y=1 | x_seq) in [0, 1]
    """
    def __init__(self, vocab_size: int, emb_dim: int = 32, hid: int = 64):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.tcn1 = nn.Conv1d(emb_dim, hid, kernel_size=3, padding=1)
        self.tcn2 = nn.Conv1d(hid, hid, kernel_size=3, dilation=2, padding=2)
        self.tcn3 = nn.Conv1d(hid, hid, kernel_size=3, dilation=4, padding=4)
        self.cnt_net = nn.Sequential(nn.Linear(vocab_size + 1, hid), nn.LayerNorm(hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU())
        self.proj = nn.Sequential(nn.Linear(hid * 3, hid), nn.LayerNorm(hid), nn.GELU())
        # Pretraining reconstruction/forecast heads (dropped in ONNX inference graph)
        self.pretrain_next = nn.Linear(hid, vocab_size)
        self.pretrain_cnt = nn.Linear(hid, vocab_size)
        # Classification head
        self.cls_head = nn.Linear(hid, 1)
        self.register_buffer("temp", torch.tensor(1.0))

    def encode_features(self, x_seq: torch.Tensor):
        e = self.emb(x_seq).transpose(1, 2)  # (B, E, W)
        h1 = F.gelu(self.tcn1(e))
        h2 = F.gelu(self.tcn2(h1)) + h1
        h3 = F.gelu(self.tcn3(h2)) + h2
        h_mean = h3.mean(dim=-1)
        h_max = h3.max(dim=-1).values

        # Quantitative template counts + normalized Shannon sequence entropy
        cnt_raw = F.one_hot(x_seq, num_classes=self.vocab_size).float().sum(dim=1)  # (B, V)
        p_tok = cnt_raw / torch.clamp(cnt_raw.sum(dim=-1, keepdim=True), min=1.0)
        ent = -(p_tok * torch.log(torch.clamp(p_tok, min=1e-7))).sum(dim=-1, keepdim=True)
        cnt_log = torch.log1p(cnt_raw)
        h_cnt = self.cnt_net(torch.cat([cnt_log, ent], dim=-1))

        z = self.proj(torch.cat([h_mean, h_max, h_cnt], dim=-1))  # (B, hid)
        return z, h3.transpose(1, 2), cnt_log

    def forward_pretrain(self, x_seq: torch.Tensor):
        z, h_seq, cnt_log = self.encode_features(x_seq)
        next_logits = self.pretrain_next(h_seq[:, :-1, :])
        cnt_rec = self.pretrain_cnt(z)
        return next_logits, cnt_rec, cnt_log

    def forward_logit_and_emb(self, x_seq: torch.Tensor):
        z, _, _ = self.encode_features(x_seq)
        return self.cls_head(z).squeeze(-1), F.normalize(z, p=2, dim=-1)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """ONNX Inference Forward: returns temperature-calibrated probability in [0, 1]."""
        z, _, _ = self.encode_features(x_seq)
        logit = self.cls_head(z).squeeze(-1)
        return torch.sigmoid(logit / torch.clamp(self.temp, min=0.2, max=5.0))