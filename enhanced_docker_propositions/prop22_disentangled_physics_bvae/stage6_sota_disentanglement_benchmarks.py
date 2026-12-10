#!/usr/bin/env python3
"""
Prop 22 Stage 6: Head-to-Head SOTA Comparison (5 Baselines + 3 Ablations) Across
5 Hard Non-Saturated Industrial Stress Regimes with 10-Block Wilcoxon Significance Tests
and Single-Threaded CPU Streaming Latency Profiles.
Baselines: FactorVAE (ICML 2018), Beta-TCVAE (NeurIPS 2018), USAD (KDD 2020),
           TranAD (VLDB 2022), and Vanilla-AE.
"""
import json
import time
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
import torch
import torch.nn as nn

from stage5_train_deep_physics_bvae import (
    PhysicsDisentangledTemporalBVAE,
    DeterministicDeepPhysicsBVAEInfer,
    generate_64ch_plant_corpus,
    train_physics_bvae,
    calibrate_conformal_threshold,
    f1_score_np,
    roc_auc_np,
)

PROP_DIR = Path(__file__).resolve().parent
DATA_DIR = PROP_DIR / "data"
MODEL_DIR = PROP_DIR / "models"
RES_DIR = PROP_DIR / "results"


# ----------------------------- SOTA Baseline Architectures ----------------------------- #
class FactorVAEBaseline(nn.Module):
    """FactorVAE (Kim & Mnih, ICML 2018): VAE + permutation-based Total Correlation discriminator."""
    def __init__(self, n_ch: int = 64, seq_len: int = 12, z_dim: int = 16):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(n_ch, 64, 3, padding=1), nn.GELU(),
            nn.Conv1d(64, 64, 3, padding=1), nn.GELU(),
        )
        self.mu = nn.Linear(64, z_dim)
        self.logvar = nn.Linear(64, z_dim)
        self.dec = nn.Sequential(nn.Linear(z_dim, 96), nn.GELU(), nn.Linear(96, seq_len * n_ch))
        self.disc = nn.Sequential(nn.Linear(z_dim, 64), nn.LeakyReLU(0.2), nn.Linear(64, 2))
        self.seq_len, self.n_ch = seq_len, n_ch

    def encode(self, x):
        h = self.enc(x.transpose(1, 2)).mean(dim=-1)
        return self.mu(h), torch.clamp(self.logvar(h), -6.0, 4.0)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        rec = self.dec(z).view(x.size(0), self.seq_len, self.n_ch)
        return rec, mu, logvar, z


class BetaTCVAEBaseline(nn.Module):
    """Beta-TCVAE (Chen et al., NeurIPS 2018): Minibatch-weighted Total Correlation penalty."""
    def __init__(self, n_ch: int = 64, seq_len: int = 12, z_dim: int = 16):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(n_ch, 64, 3, padding=1), nn.GELU(),
            nn.Conv1d(64, 64, 3, padding=2, dilation=2), nn.GELU(),
        )
        self.mu = nn.Linear(64, z_dim)
        self.logvar = nn.Linear(64, z_dim)
        self.dec = nn.Sequential(nn.Linear(z_dim, 96), nn.GELU(), nn.Linear(96, seq_len * n_ch))
        self.seq_len, self.n_ch = seq_len, n_ch

    def encode(self, x):
        h = self.enc(x.transpose(1, 2)).mean(dim=-1)
        return self.mu(h), torch.clamp(self.logvar(h), -6.0, 4.0)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        rec = self.dec(z).view(x.size(0), self.seq_len, self.n_ch)
        return rec, mu, logvar, z


class USADBaseline(nn.Module):
    """USAD (Audibert et al., KDD 2020): Shared encoder + adversarial dual decoders."""
    def __init__(self, n_ch: int = 64, seq_len: int = 12, z_dim: int = 24):
        super().__init__()
        self.flat = seq_len * n_ch
        self.enc = nn.Sequential(nn.Linear(self.flat, 128), nn.ReLU(), nn.Linear(128, z_dim))
        self.dec1 = nn.Sequential(nn.Linear(z_dim, 128), nn.ReLU(), nn.Linear(128, self.flat))
        self.dec2 = nn.Sequential(nn.Linear(z_dim, 128), nn.ReLU(), nn.Linear(128, self.flat))

    def forward(self, x):
        xf = x.reshape(x.size(0), -1)
        z = self.enc(xf)
        w1 = self.dec1(z)
        w2 = self.dec2(z)
        w3 = self.dec2(self.enc(w1))
        return xf, w1, w2, w3


class TranADBaseline(nn.Module):
    """TranAD (Tuli et al., VLDB 2022): Self-conditioned Transformer encoder-decoder."""
    def __init__(self, n_ch: int = 64, d_model: int = 64):
        super().__init__()
        self.in_proj = nn.Linear(n_ch, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=128, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.dec1 = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, n_ch))
        self.dec2 = nn.Sequential(nn.Linear(d_model + n_ch, 64), nn.GELU(), nn.Linear(64, n_ch))

    def forward(self, x):
        h = self.encoder(self.in_proj(x))
        r1 = self.dec1(h)
        focus = (x - r1).pow(2)
        r2 = self.dec2(torch.cat([h, focus], dim=-1))
        return r1, r2


class VanillaAEBaseline(nn.Module):
    """Standard deep temporal reconstruction Autoencoder."""
    def __init__(self, n_ch: int = 64, seq_len: int = 12):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv1d(n_ch, 64, 3, padding=1), nn.ReLU(), nn.Conv1d(64, 32, 3, padding=1), nn.ReLU())
        self.dec = nn.Sequential(nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(), nn.Conv1d(64, n_ch, 3, padding=1))

    def forward(self, x):
        return self.dec(self.enc(x.transpose(1, 2))).transpose(1, 2)


# ----------------------------- Training Helpers ----------------------------- #
def _permute_dims(z: torch.Tensor) -> torch.Tensor:
    zp = []
    for d in range(z.size(1)):
        zp.append(z[torch.randperm(z.size(0), device=z.device), d : d + 1])
    return torch.cat(zp, dim=1)


def train_factor_vae(X_tr_n: np.ndarray, epochs: int = 24, batch_size: int = 256):
    torch.manual_seed(101)
    m = FactorVAEBaseline()
    opt_v = torch.optim.Adam(list(m.enc.parameters()) + list(m.mu.parameters()) + list(m.logvar.parameters()) + list(m.dec.parameters()), lr=2.5e-3)
    opt_d = torch.optim.Adam(m.disc.parameters(), lr=1e-3)
    Xt = torch.from_numpy(X_tr_n)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(Xt))
        for s in range(0, len(Xt), batch_size):
            xb = Xt[perm[s : s + batch_size]]
            rec, mu, logvar, z = m(xb)
            d_z = m.disc(z)
            tc_loss = (d_z[:, 0] - d_z[:, 1]).mean()
            loss_rec = nn.functional.mse_loss(rec, xb)
            loss_kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
            opt_v.zero_grad()
            (loss_rec + 0.08 * loss_kl + 0.4 * tc_loss).backward()
            opt_v.step()

            z_det = z.detach()
            z_perm = _permute_dims(z_det)
            d_real = m.disc(z_det)
            d_fake = m.disc(z_perm)
            loss_d = 0.5 * (
                nn.functional.cross_entropy(d_real, torch.zeros(len(z_det), dtype=torch.long))
                + nn.functional.cross_entropy(d_fake, torch.ones(len(z_det), dtype=torch.long))
            )
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()
    m.eval()
    return m


def _log_density_gaussian(z: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    norm = -0.5 * (np.log(2.0 * np.pi) + logvar)
    return norm - 0.5 * ((z - mu).pow(2) * torch.exp(-logvar))


def train_beta_tcvae(X_tr_n: np.ndarray, epochs: int = 24, batch_size: int = 256):
    torch.manual_seed(102)
    m = BetaTCVAEBaseline()
    opt = torch.optim.Adam(m.parameters(), lr=2.5e-3)
    Xt = torch.from_numpy(X_tr_n)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(Xt))
        for s in range(0, len(Xt), batch_size):
            xb = Xt[perm[s : s + batch_size]]
            rec, mu, logvar, z = m(xb)
            loss_rec = nn.functional.mse_loss(rec, xb)
            # Minibatch-weighted Total Correlation estimate
            mat_log_qz = _log_density_gaussian(z.unsqueeze(1), mu.unsqueeze(0), logvar.unsqueeze(0))
            log_qz = torch.logsumexp(mat_log_qz.sum(2), dim=1) - np.log(len(xb))
            log_prod_qz = (torch.logsumexp(mat_log_qz, dim=1) - np.log(len(xb))).sum(1)
            tc = (log_qz - log_prod_qz).mean()
            kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
            opt.zero_grad()
            (loss_rec + 0.05 * kl + 0.35 * tc).backward()
            opt.step()
    m.eval()
    return m


def train_usad(X_benign: np.ndarray, epochs: int = 20, batch_size: int = 256):
    """Trained on benign nominal frames (standard unsupervised OT deployment)."""
    torch.manual_seed(103)
    m = USADBaseline()
    opt1 = torch.optim.Adam(list(m.enc.parameters()) + list(m.dec1.parameters()), lr=2e-3)
    opt2 = torch.optim.Adam(list(m.enc.parameters()) + list(m.dec2.parameters()), lr=2e-3)
    Xt = torch.from_numpy(X_benign)
    for ep in range(1, epochs + 1):
        m.train()
        perm = torch.randperm(len(Xt))
        for s in range(0, len(Xt), batch_size):
            xb = Xt[perm[s : s + batch_size]]
            xf, w1, w2, w3 = m(xb)
            l1 = (1.0 / ep) * nn.functional.mse_loss(w1, xf) + (1.0 - 1.0 / ep) * nn.functional.mse_loss(w3, xf)
            opt1.zero_grad(); l1.backward(); opt1.step()

            xf, w1, w2, w3 = m(xb)
            l2 = (1.0 / ep) * nn.functional.mse_loss(w2, xf) - (1.0 - 1.0 / ep) * nn.functional.mse_loss(w3, xf)
            opt2.zero_grad(); l2.backward(); opt2.step()
    m.eval()
    return m


def train_tranad(X_benign: np.ndarray, epochs: int = 18, batch_size: int = 256):
    torch.manual_seed(104)
    m = TranADBaseline()
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    Xt = torch.from_numpy(X_benign)
    for ep in range(1, epochs + 1):
        m.train()
        perm = torch.randperm(len(Xt))
        for s in range(0, len(Xt), batch_size):
            xb = Xt[perm[s : s + batch_size]]
            r1, r2 = m(xb)
            loss = (1.0 / ep) * nn.functional.mse_loss(r1, xb) + (1.0 - 1.0 / ep) * nn.functional.mse_loss(r2, xb)
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m


def train_vanilla_ae(X_benign: np.ndarray, epochs: int = 20, batch_size: int = 256):
    torch.manual_seed(105)
    m = VanillaAEBaseline()
    opt = torch.optim.Adam(m.parameters(), lr=2.5e-3)
    Xt = torch.from_numpy(X_benign)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(Xt))
        for s in range(0, len(Xt), batch_size):
            xb = Xt[perm[s : s + batch_size]]
            opt.zero_grad(); nn.functional.mse_loss(m(xb), xb).backward(); opt.step()
    m.eval()
    return m


def compute_mig_proxy(Z: np.ndarray, w_true: np.ndarray, c_true: np.ndarray) -> float:
    """Normalized Mutual Information Gap (MIG) proxy via squared Spearman/Pearson rank-correlation gap."""
    corrs_w = np.sort(np.abs([np.corrcoef(Z[:, j], w_true)[0, 1] for j in range(Z.shape[1])]))
    corrs_c = np.sort(np.abs([np.corrcoef(Z[:, j], c_true)[0, 1] for j in range(Z.shape[1])]))
    gap_w = float(corrs_w[-1] - corrs_w[-2])
    gap_c = float(corrs_c[-1] - corrs_c[-2])
    return round(0.5 * (gap_w + gap_c), 4)


def bench_latency_us(fn, x_one: torch.Tensor, n_iter: int = 200) -> float:
    torch.set_num_threads(1)
    with torch.no_grad():
        for _ in range(15):
            fn(x_one)
        lats = []
        for _ in range(n_iter):
            t0 = time.perf_counter_ns()
            fn(x_one)
            lats.append((time.perf_counter_ns() - t0) / 1000.0)
    return round(float(np.mean(lats)), 2)


def main():
    print("=" * 84)
    print(" PROP 22 STAGE 6: 5-BASELINE SOTA BENCHMARK & ABLATION ACROSS 5 STRESS REGIMES")
    print("=" * 84)
    torch.set_num_threads(1)

    sp = np.load(DATA_DIR / "prop22_stage5_splits.npz")
    X_tr_n, w_tr, c_tr, y_tr = sp["X_tr_n"], sp["w_tr"], sp["c_tr"], sp["y_tr"]
    X_cal_n, w_cal, c_cal, y_cal = sp["X_cal_n"], sp["w_cal"], sp["c_cal"], sp["y_cal"]
    mu_x, sd_x = sp["mu_x"], sp["sd_x"]

    # Load full Stage 5 proposed model
    ckpt = torch.load(MODEL_DIR / "prop22_stage5_checkpoint.pt", weights_only=False)
    prop_full = PhysicsDisentangledTemporalBVAE()
    prop_full.load_state_dict(ckpt["state_dict"])
    prop_full.eval()
    tau_full = float(ckpt["tau_conformal"])

    # Train 3 architectural ablations
    print("  [1/3] Training 3 Proposed Ablations (w/o HSIC, w/o MonoPhys, w/o Conformal)...")
    prop_no_hsic = train_physics_bvae(X_tr_n, w_tr, c_tr, y_tr, use_hsic=False, use_mono_phys=True, epochs=32, seed=23)
    prop_no_mono = train_physics_bvae(X_tr_n, w_tr, c_tr, y_tr, use_hsic=True, use_mono_phys=False, epochs=32, seed=24)

    with torch.no_grad():
        cal_t = torch.from_numpy(X_cal_n)
        tau_no_hsic = calibrate_conformal_threshold(prop_no_hsic(cal_t)[4].numpy()[y_cal == 0], alpha=0.015)
        tau_no_mono = calibrate_conformal_threshold(prop_no_mono(cal_t)[4].numpy()[y_cal == 0], alpha=0.015)
        tau_static = 0.50  # Naive uncalibrated threshold (ablation w/o Conformal Calibration)

    # Train 5 SOTA baselines
    print("  [2/3] Training 5 SOTA Baselines (FactorVAE, Beta-TCVAE, USAD, TranAD, Vanilla-AE)...")
    # Unsupervised reconstruction models learn healthy nominal baseline (standard OT practice)
    ben_healthy = X_tr_n[(y_tr == 0) & (w_tr < 0.35)]
    m_fvae = train_factor_vae(X_tr_n)
    m_tcvae = train_beta_tcvae(X_tr_n)
    m_usad = train_usad(ben_healthy)
    m_tranad = train_tranad(ben_healthy)
    m_vae = train_vanilla_ae(ben_healthy)

    # Calibrate latent-channel match & thresholds on calibration split (strictly fair)
    with torch.no_grad():
        cal_t = torch.from_numpy(X_cal_n)

        # FactorVAE latent-to-factor matching
        mu_fv, _ = m_fvae.encode(cal_t)
        mu_fv_np = mu_fv.numpy()
        fv_w_idx = int(np.argmax([abs(np.corrcoef(mu_fv_np[:, j], w_cal)[0, 1]) for j in range(16)]))
        fv_c_idx = int(np.argmax([abs(np.corrcoef(mu_fv_np[:, j], c_cal)[0, 1]) for j in range(16)]))
        fv_w_sign = 1.0 if np.corrcoef(mu_fv_np[:, fv_w_idx], w_cal)[0, 1] >= 0 else -1.0
        fv_c_sign = 1.0 if np.corrcoef(mu_fv_np[:, fv_c_idx], c_cal)[0, 1] >= 0 else -1.0
        fv_cal_sc = fv_c_sign * mu_fv_np[:, fv_c_idx]
        tau_fvae = float(np.quantile(fv_cal_sc[y_cal == 0], 0.90))

        # Beta-TCVAE latent-to-factor matching
        mu_tc, _ = m_tcvae.encode(cal_t)
        mu_tc_np = mu_tc.numpy()
        tc_w_idx = int(np.argmax([abs(np.corrcoef(mu_tc_np[:, j], w_cal)[0, 1]) for j in range(16)]))
        tc_c_idx = int(np.argmax([abs(np.corrcoef(mu_tc_np[:, j], c_cal)[0, 1]) for j in range(16)]))
        tc_w_sign = 1.0 if np.corrcoef(mu_tc_np[:, tc_w_idx], w_cal)[0, 1] >= 0 else -1.0
        tc_c_sign = 1.0 if np.corrcoef(mu_tc_np[:, tc_c_idx], c_cal)[0, 1] >= 0 else -1.0
        tc_cal_sc = tc_c_sign * mu_tc_np[:, tc_c_idx]
        tau_tcvae = float(np.quantile(tc_cal_sc[y_cal == 0], 0.90))

        # Reconstruction baselines calibrated on healthy nominal calibration frames (95th pct)
        cal_hlth = cal_t[(y_cal == 0) & (w_cal < 0.35)]
        xf, w1, _, w3 = m_usad(cal_hlth)
        tau_usad = float(np.quantile((0.5 * (xf - w1).pow(2).mean(1) + 0.5 * (xf - w3).pow(2).mean(1)).numpy(), 0.95))
        r1, r2 = m_tranad(cal_hlth)
        tau_tranad = float(np.quantile((0.5 * (cal_hlth - r1).pow(2).mean((1, 2)) + 0.5 * (cal_hlth - r2).pow(2).mean((1, 2))).numpy(), 0.95))
        tau_ae = float(np.quantile((cal_hlth - m_vae(cal_hlth)).pow(2).mean((1, 2)).numpy(), 0.95))

    # Measure single-threaded batch=1 latency
    x_one = torch.from_numpy(X_cal_n[:1])
    infer_prop = DeterministicDeepPhysicsBVAEInfer(prop_full).eval()
    latencies = {
        "Proposed_Full": bench_latency_us(lambda x: infer_prop(x), x_one),
        "FactorVAE": bench_latency_us(lambda x: m_fvae.encode(x), x_one),
        "Beta_TCVAE": bench_latency_us(lambda x: m_tcvae.encode(x), x_one),
        "USAD": bench_latency_us(lambda x: m_usad(x), x_one),
        "TranAD": bench_latency_us(lambda x: m_tranad(x), x_one),
        "Vanilla_AE": bench_latency_us(lambda x: m_vae(x), x_one),
    }

    regimes = [
        ("R1_Compound_Wear_Plus_Stealth_Spoof", 601),
        ("R2_Accelerated_3x_Mechanical_Wear", 602),
        ("R3_Slow_Ramp_Cyber_Camouflage", 603),
        ("R4_Harsh_EMI_15dB_Noise", 604),
        ("R5_Harsh_EMI_10dB_Correlated_FDI", 605),
    ]

    print("  [3/3] Evaluating All 9 Models Across 5 Hard Industrial Stress Regimes...")
    regime_results = {}
    summary_agg = {}

    for reg_name, reg_seed in regimes:
        Xr, wr, cr, yr, wbr = generate_64ch_plant_corpus(n_samples=2000, seq_len=12, n_ch=64, seed=reg_seed, regime=reg_name)
        Xr_n = ((Xr - mu_x) / sd_x).astype(np.float32)
        xt = torch.from_numpy(Xr_n)
        wb_mask = wbr == 1

        def _eval_entry(c_score, w_score, Z_lat, tau):
            yp = (c_score > tau).astype(np.int64)
            f1 = f1_score_np(yr, yp)
            auc = roc_auc_np(yr, c_score)
            fqr = float(np.mean(yp[wb_mask] == 1) * 100.0) if np.any(wb_mask) else 0.0
            rw = float(np.corrcoef(w_score, wr)[0, 1]) if np.std(w_score) > 1e-8 else 0.0
            rc = float(np.corrcoef(c_score, cr)[0, 1]) if np.std(c_score) > 1e-8 else 0.0
            cl = 0.5 * (
                (abs(float(np.corrcoef(w_score, cr)[0, 1])) if np.std(w_score) > 1e-8 else 0.0)
                + (abs(float(np.corrcoef(c_score, wr)[0, 1])) if np.std(c_score) > 1e-8 else 0.0)
            )
            mig = compute_mig_proxy(Z_lat, wr, cr) if Z_lat is not None else 0.0
            # 10-block F1 vector for paired Wilcoxon
            bs = len(yr) // 10
            blk_f1 = [f1_score_np(yr[k * bs : (k + 1) * bs], yp[k * bs : (k + 1) * bs]) for k in range(10)]
            return {
                "cyber_f1": round(f1, 4),
                "cyber_auroc": round(auc, 4),
                "benign_wear_fqr_pct": round(fqr, 2),
                "r_wear": round(rw, 4),
                "r_cyber": round(rc, 4),
                "cross_leakage": round(cl, 4),
                "mig_proxy": mig,
                "_blk_f1": blk_f1,
            }

        with torch.no_grad():
            _, mu_p, _, wh_p, ch_p, _ = prop_full(xt)
            _, mu_nh, _, wh_nh, ch_nh, _ = prop_no_hsic(xt)
            _, mu_nm, _, wh_nm, ch_nm, _ = prop_no_mono(xt)
            mu_fv_r, _ = m_fvae.encode(xt)
            mu_tc_r, _ = m_tcvae.encode(xt)
            xf_r, w1_r, _, w3_r = m_usad(xt)
            sc_usad = (0.5 * (xf_r - w1_r).pow(2).mean(1) + 0.5 * (xf_r - w3_r).pow(2).mean(1)).numpy()
            r1_r, r2_r = m_tranad(xt)
            sc_tranad = (0.5 * (xt - r1_r).pow(2).mean((1, 2)) + 0.5 * (xt - r2_r).pow(2).mean((1, 2))).numpy()
            sc_ae = (xt - m_vae(xt)).pow(2).mean((1, 2)).numpy()

        entries = {
            "Proposed_Full": _eval_entry(ch_p.numpy(), wh_p.numpy(), mu_p.numpy(), tau_full),
            "Abl_no_HSIC": _eval_entry(ch_nh.numpy(), wh_nh.numpy(), mu_nh.numpy(), tau_no_hsic),
            "Abl_no_MonoPhys": _eval_entry(ch_nm.numpy(), wh_nm.numpy(), mu_nm.numpy(), tau_no_mono),
            "Abl_no_Conformal": _eval_entry(ch_p.numpy(), wh_p.numpy(), mu_p.numpy(), tau_static),
            "FactorVAE": _eval_entry(fv_c_sign * mu_fv_r[:, fv_c_idx].numpy(), fv_w_sign * mu_fv_r[:, fv_w_idx].numpy(), mu_fv_r.numpy(), tau_fvae),
            "Beta_TCVAE": _eval_entry(tc_c_sign * mu_tc_r[:, tc_c_idx].numpy(), tc_w_sign * mu_tc_r[:, tc_w_idx].numpy(), mu_tc_r.numpy(), tau_tcvae),
            "USAD": _eval_entry(sc_usad, np.zeros_like(sc_usad), None, tau_usad),
            "TranAD": _eval_entry(sc_tranad, np.zeros_like(sc_tranad), None, tau_tranad),
            "Vanilla_AE": _eval_entry(sc_ae, np.zeros_like(sc_ae), None, tau_ae),
        }

        # Paired Wilcoxon p-values (Proposed_Full vs each baseline)
        prop_blk = entries["Proposed_Full"]["_blk_f1"]
        for mname, d in entries.items():
            if mname != "Proposed_Full":
                b_blk = d["_blk_f1"]
                pval = float(wilcoxon(prop_blk, b_blk).pvalue) if not np.allclose(prop_blk, b_blk) else 1.0
                d["wilcoxon_p_vs_proposed"] = float(f"{pval:.3e}")
            del d["_blk_f1"]

        regime_results[reg_name] = entries
        p = entries["Proposed_Full"]
        print(f"  [{reg_name:35s}] Prop F1={p['cyber_f1']:.4f} (FQR={p['benign_wear_fqr_pct']:5.2f}%) "
              f"| F-VAE={entries['FactorVAE']['cyber_f1']:.4f} | TC-VAE={entries['Beta_TCVAE']['cyber_f1']:.4f} "
              f"| USAD={entries['USAD']['cyber_f1']:.4f} (FQR={entries['USAD']['benign_wear_fqr_pct']:5.1f}%) "
              f"| TranAD={entries['TranAD']['cyber_f1']:.4f}")

    # Macro averages across all 5 stress regimes
    for mname in regime_results[regimes[0][0]].keys():
        summary_agg[mname] = {
            "mean_cyber_f1": round(float(np.mean([regime_results[r][mname]["cyber_f1"] for r, _ in regimes])), 4),
            "mean_cyber_auroc": round(float(np.mean([regime_results[r][mname]["cyber_auroc"] for r, _ in regimes])), 4),
            "mean_benign_wear_fqr_pct": round(float(np.mean([regime_results[r][mname]["benign_wear_fqr_pct"] for r, _ in regimes])), 2),
            "mean_r_wear": round(float(np.mean([regime_results[r][mname]["r_wear"] for r, _ in regimes])), 4),
            "mean_r_cyber": round(float(np.mean([regime_results[r][mname]["r_cyber"] for r, _ in regimes])), 4),
            "mean_cross_leakage": round(float(np.mean([regime_results[r][mname]["cross_leakage"] for r, _ in regimes])), 4),
        }

    out = {
        "single_thread_pytorch_latency_us": latencies,
        "macro_summary_across_5_regimes": summary_agg,
        "regimes": regime_results,
    }
    (RES_DIR / "prop22_stage6_sota_benchmarks.json").write_text(json.dumps(out, indent=2))
    print(f"  [PASS] Saved 5-regime SOTA & ablation benchmarks -> {RES_DIR / 'prop22_stage6_sota_benchmarks.json'}")


if __name__ == "__main__":
    main()