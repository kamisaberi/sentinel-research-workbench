#!/usr/bin/env python3
"""
Canonical PyTorch Implementations of Four Published Track B SOTA CPS Competitors:
  1. USAD                (Audibert et al., KDD 2020)
  2. GDN                 (Deng & Hooi, AAAI 2021)
  3. TranAD              (Tuli et al., VLDB 2022)
  4. Anomaly Transformer (Xu et al., ICLR 2022)
All baselines train strictly on clean X_train windows and calibrate thresholds strictly on X_cal.
"""
import math
from pathlib import Path
from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ========================== 1. USAD (KDD 2020) ========================== #
class USADNet(nn.Module):
    def __init__(self, seq_len: int, n_ch: int, z_dim: int = 32):
        super().__init__()
        self.flat = seq_len * n_ch
        h_dim = min(256, max(64, self.flat // 2))
        self.encoder = nn.Sequential(nn.Linear(self.flat, h_dim), nn.ReLU(), nn.Linear(h_dim, h_dim // 2), nn.ReLU(), nn.Linear(h_dim // 2, z_dim))
        self.decoder1 = nn.Sequential(nn.Linear(z_dim, h_dim // 2), nn.ReLU(), nn.Linear(h_dim // 2, h_dim), nn.ReLU(), nn.Linear(h_dim, self.flat))
        self.decoder2 = nn.Sequential(nn.Linear(z_dim, h_dim // 2), nn.ReLU(), nn.Linear(h_dim // 2, h_dim), nn.ReLU(), nn.Linear(h_dim, self.flat))

    def forward(self, x: torch.Tensor):
        xf = x.reshape(x.size(0), -1)
        z = self.encoder(xf)
        w1 = self.decoder1(z)
        w2 = self.decoder2(z)
        w3 = self.decoder2(self.encoder(w1))
        return xf, w1, w2, w3


# ========================== 2. GDN (AAAI 2021) ========================== #
class GDNNet(nn.Module):
    """
    Graph Deviation Network: learns sensor embeddings, extracts top-K cosine neighbor graph,
    applies Graph Attention over temporal lag features to forecast next step x_t.
    """
    def __init__(self, seq_len: int, n_ch: int, emb_dim: int = 32, top_k: int = 12):
        super().__init__()
        self.seq_len = seq_len
        self.n_ch = n_ch
        self.top_k = min(top_k, n_ch)
        self.lag_len = max(2, seq_len - 1)
        self.sensor_emb = nn.Parameter(torch.randn(n_ch, emb_dim) * 0.1)
        self.msg_proj = nn.Linear(self.lag_len, emb_dim)
        self.att_a = nn.Linear(2 * emb_dim + 2 * emb_dim, 1)
        self.out_mlp = nn.Sequential(
            nn.Linear(2 * emb_dim, 64), nn.ReLU(), nn.Linear(64, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Forecast last step x[:, -1, :] from lag x[:, :-1, :]
        x_lag = x[:, :-1, :].transpose(1, 2)  # (B, N, L)
        B = x_lag.size(0)
        h = self.msg_proj(x_lag)  # (B, N, D)

        emb_norm = F.normalize(self.sensor_emb, p=2, dim=-1)
        sim = torch.matmul(emb_norm, emb_norm.t())  # (N, N)
        _, topk_idx = torch.topk(sim, k=self.top_k, dim=-1)  # (N, K)
        mask = torch.zeros_like(sim)
        mask.scatter_(1, topk_idx, 1.0)

        # Pairwise attention logits across all sensors masked to top-K neighbors
        e_i = self.sensor_emb.unsqueeze(1).expand(self.n_ch, self.n_ch, -1)
        e_j = self.sensor_emb.unsqueeze(0).expand(self.n_ch, self.n_ch, -1)
        h_i = h.unsqueeze(2).expand(B, self.n_ch, self.n_ch, -1)
        h_j = h.unsqueeze(1).expand(B, self.n_ch, self.n_ch, -1)
        cat_feat = torch.cat([h_i, e_i.unsqueeze(0).expand(B, -1, -1, -1), h_j, e_j.unsqueeze(0).expand(B, -1, -1, -1)], dim=-1)
        attn_logits = F.leaky_relu(self.att_a(cat_feat).squeeze(-1), 0.2)
        attn_logits = attn_logits.masked_fill(mask.unsqueeze(0) == 0, -1e9)
        alpha = F.softmax(attn_logits, dim=-1)
        agg = torch.matmul(alpha, h)  # (B, N, D)
        out = self.out_mlp(torch.cat([agg, self.sensor_emb.unsqueeze(0).expand(B, -1, -1)], dim=-1)).squeeze(-1)
        return out  # (B, N)


# ========================== 3. TranAD (VLDB 2022) ========================== #
class TranADNet(nn.Module):
    def __init__(self, seq_len: int, n_ch: int, d_model: int = 64):
        super().__init__()
        self.in_proj = nn.Linear(n_ch, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=128, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.dec1 = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, n_ch))
        self.dec2 = nn.Sequential(nn.Linear(d_model + n_ch, 64), nn.GELU(), nn.Linear(64, n_ch))

    def forward(self, x: torch.Tensor):
        h = self.encoder(self.in_proj(x) + self.pos_emb[:, : x.size(1), :])
        o1 = self.dec1(h)
        focus = (x - o1).pow(2)
        o2 = self.dec2(torch.cat([h, focus], dim=-1))
        return o1, o2


# ========================== 4. Anomaly Transformer (ICLR 2022) ========================== #
class AnomalyAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, seq_len: int):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.sigma_proj = nn.Linear(d_model, n_heads)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))
        self.norm2 = nn.LayerNorm(d_model)
        idx = torch.arange(seq_len, dtype=torch.float32)
        self.register_buffer("dist", (idx.unsqueeze(0) - idx.unsqueeze(1)).abs())

    def forward(self, x: torch.Tensor):
        B, L, D = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        series = F.softmax(scores, dim=-1)  # (B, H, L, L)

        sigma = torch.sigmoid(self.sigma_proj(x)).transpose(1, 2).unsqueeze(-1) * 3.0 + 1e-2  # (B, H, L, 1)
        prior_raw = torch.exp(-0.5 * (self.dist[:L, :L].unsqueeze(0).unsqueeze(0) / sigma).pow(2)) / (math.sqrt(2.0 * math.pi) * sigma)
        prior = prior_raw / (prior_raw.sum(dim=-1, keepdim=True) + 1e-8)

        attn_out = torch.matmul(series, v).transpose(1, 2).contiguous().view(B, L, D)
        h = self.norm1(x + self.out_proj(attn_out))
        h = self.norm2(h + self.ffn(h))
        return h, series, prior


class AnomalyTransformerNet(nn.Module):
    def __init__(self, seq_len: int, n_ch: int, d_model: int = 64, n_heads: int = 4):
        super().__init__()
        self.emb = nn.Linear(n_ch, d_model)
        self.b1 = AnomalyAttentionBlock(d_model, n_heads, seq_len)
        self.b2 = AnomalyAttentionBlock(d_model, n_heads, seq_len)
        self.proj = nn.Linear(d_model, n_ch)

    def forward(self, x: torch.Tensor):
        h = self.emb(x)
        h, s1, p1 = self.b1(h)
        h, s2, p2 = self.b2(h)
        rec = self.proj(h)
        return rec, [s1, s2], [p1, p2]


def _sym_kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    p_c = torch.clamp(p, 1e-6, 1.0)
    q_c = torch.clamp(q, 1e-6, 1.0)
    kl1 = torch.sum(p_c * (torch.log(p_c) - torch.log(q_c)), dim=-1)
    kl2 = torch.sum(q_c * (torch.log(q_c) - torch.log(p_c)), dim=-1)
    return 0.5 * (kl1 + kl2)


# ========================== Unified Train / Score / Export ========================== #
class SOTABaselineRunner:
    def __init__(self, name: str, seq_len: int, n_ch: int, seed: int = 42):
        self.name = name
        self.seq_len = seq_len
        self.n_ch = n_ch
        self.seed = seed
        self.device = _pick_device()
        torch.manual_seed(seed)
        if name == "USAD":
            self.model = USADNet(seq_len, n_ch).to(self.device)
        elif name == "GDN":
            self.model = GDNNet(seq_len, n_ch).to(self.device)
        elif name == "TranAD":
            self.model = TranADNet(seq_len, n_ch).to(self.device)
        elif name == "AnomalyTransformer":
            self.model = AnomalyTransformerNet(seq_len, n_ch).to(self.device)
        else:
            raise ValueError(f"Unknown baseline: {name}")
        self.gdn_med = None
        self.gdn_iqr = None
        self.tau = 0.0

    def fit(self, X_tr_win: np.ndarray, X_cal_win: np.ndarray, epochs: int = 16, batch_size: int = 256, cal_quantile: float = 0.995):
        n_sub = min(len(X_tr_win), 48000)
        if len(X_tr_win) > n_sub:
            idx = np.linspace(0, len(X_tr_win) - 1, n_sub, dtype=np.int64)
            X_fit = X_tr_win[idx]
        else:
            X_fit = X_tr_win

        Xt = torch.from_numpy(X_fit)
        bs = min(batch_size, max(32, len(Xt) // 8))

        if self.name == "USAD":
            opt1 = torch.optim.AdamW(list(self.model.encoder.parameters()) + list(self.model.decoder1.parameters()), lr=1.5e-3)
            opt2 = torch.optim.AdamW(list(self.model.encoder.parameters()) + list(self.model.decoder2.parameters()), lr=1.5e-3)
            for ep in range(1, epochs + 1):
                self.model.train()
                perm = torch.randperm(len(Xt))
                for s in range(0, len(Xt), bs):
                    xb = Xt[perm[s : s + bs]].to(self.device)
                    xf, w1, _, w3 = self.model(xb)
                    opt1.zero_grad(); ((1.0 / ep) * F.mse_loss(w1, xf) + (1.0 - 1.0 / ep) * F.mse_loss(w3, xf)).backward(); opt1.step()
                    xf, _, w2, w3 = self.model(xb)
                    opt2.zero_grad(); ((1.0 / ep) * F.mse_loss(w2, xf) - (1.0 - 1.0 / ep) * F.mse_loss(w3, xf)).backward(); opt2.step()
        elif self.name == "GDN":
            opt = torch.optim.AdamW(self.model.parameters(), lr=1.5e-3, weight_decay=1e-4)
            for _ in range(epochs):
                self.model.train()
                perm = torch.randperm(len(Xt))
                for s in range(0, len(Xt), bs):
                    xb = Xt[perm[s : s + bs]].to(self.device)
                    opt.zero_grad()
                    pred = self.model(xb)
                    F.mse_loss(pred, xb[:, -1, :]).backward()
                    opt.step()
            # Fit per-sensor median and IQR strictly on clean X_cal_win
            self.model.eval()
            errs = []
            with torch.no_grad():
                for s in range(0, len(X_cal_win), 512):
                    xb = torch.from_numpy(X_cal_win[s : s + 512]).to(self.device)
                    errs.append(torch.abs(xb[:, -1, :] - self.model(xb)).cpu().numpy())
            err_mat = np.vstack(errs)
            self.gdn_med = np.median(err_mat, axis=0, keepdims=True)
            q75, q25 = np.percentile(err_mat, 75, axis=0, keepdims=True), np.percentile(err_mat, 25, axis=0, keepdims=True)
            self.gdn_iqr = np.maximum(q75 - q25, 1e-2)
        elif self.name == "TranAD":
            opt = torch.optim.AdamW(self.model.parameters(), lr=1.5e-3, weight_decay=1e-4)
            for ep in range(1, epochs + 1):
                self.model.train()
                perm = torch.randperm(len(Xt))
                for s in range(0, len(Xt), bs):
                    xb = Xt[perm[s : s + bs]].to(self.device)
                    opt.zero_grad()
                    o1, o2 = self.model(xb)
                    loss = (1.0 / ep) * F.mse_loss(o1, xb) + (1.0 - 1.0 / ep) * F.mse_loss(o2, xb)
                    loss.backward()
                    opt.step()
        elif self.name == "AnomalyTransformer":
            opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
            for _ in range(epochs):
                self.model.train()
                perm = torch.randperm(len(Xt))
                for s in range(0, len(Xt), bs):
                    xb = Xt[perm[s : s + bs]].to(self.device)
                    opt.zero_grad()
                    rec, s_list, p_list = self.model(xb)
                    rec_loss = F.mse_loss(rec, xb)
                    ass_dis = sum(_sym_kl(p.detach(), s).mean() for s, p in zip(s_list, p_list)) / len(s_list)
                    (rec_loss + 0.1 * ass_dis).backward()
                    opt.step()

        cal_scores = self.score(X_cal_win)
        self.tau = float(np.quantile(cal_scores, cal_quantile))
        return self

    def score(self, X_win: np.ndarray, batch_size: int = 512) -> np.ndarray:
        self.model.eval()
        scores = []
        with torch.no_grad():
            for s in range(0, len(X_win), batch_size):
                xb = torch.from_numpy(X_win[s : s + batch_size]).to(self.device)
                if self.name == "USAD":
                    xf, w1, _, w3 = self.model(xb)
                    sc = 0.5 * (xf - w1).pow(2).mean(dim=1) + 0.5 * (xf - w3).pow(2).mean(dim=1)
                elif self.name == "GDN":
                    err = torch.abs(xb[:, -1, :] - self.model(xb)).cpu().numpy()
                    norm_err = (err - self.gdn_med) / self.gdn_iqr
                    sc_np = np.max(norm_err, axis=1)
                    scores.append(sc_np.astype(np.float32))
                    continue
                elif self.name == "TranAD":
                    o1, o2 = self.model(xb)
                    sc = 0.5 * (xb[:, -1, :] - o1[:, -1, :]).pow(2).mean(dim=1) + 0.5 * (xb[:, -1, :] - o2[:, -1, :]).pow(2).mean(dim=1)
                elif self.name == "AnomalyTransformer":
                    rec, s_list, p_list = self.model(xb)
                    rec_err = (xb[:, -1, :] - rec[:, -1, :]).pow(2).mean(dim=1)
                    disc = sum(_sym_kl(p, s).mean(dim=1)[:, -1] for s, p in zip(s_list, p_list)) / len(s_list)
                    sc = rec_err * torch.softmax(-disc * 10.0, dim=0) * xb.size(0)
                scores.append(sc.cpu().numpy().astype(np.float32))
        return np.concatenate(scores)

    def predict(self, X_win: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        sc = self.score(X_win)
        return (sc > self.tau).astype(np.int64), sc

    def export_cpu_checkpoint(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        cpu_m = self.model.to("cpu").eval()
        torch.save(cpu_m, path)
        self.model.to(self.device)
        return path