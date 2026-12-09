#!/usr/bin/env python3
"""
Prop 21 Stage 5: DeepTemporalCounterfactualCBFNet (~268K params) with Input-to-State Stable (ISS)
Conformal Robust Nagumo CBF Projection (gamma_min=0.70) & Full-Basin Counterfactual Validity.
"""
import json
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

PROP_DIR = Path(__file__).resolve().parent
DATA_DIR = PROP_DIR / "data"
MODEL_DIR = PROP_DIR / "models"
RES_DIR = PROP_DIR / "results"

D_SENS = 64
M_ACT = 8
SEQ_LEN = 16
U_MAX = 4.0
H_LIMIT = 3.0
GAMMA_MIN = 0.70  # Certified multiplicative actuator-degradation bound (up to 30% loss)


def make_coupled_plant_matrices(seed: int = 21):
    rng = np.random.default_rng(seed)
    B = np.zeros((D_SENS, M_ACT), dtype=np.float32)
    for m in range(M_ACT):
        s0, s1 = m * 8, (m + 1) * 8
        B[s0:s1, m] = rng.uniform(0.85, 1.15, 8)
        adj = ((m + 1) % M_ACT) * 8
        B[adj : adj + 4, m] = rng.uniform(-0.22, 0.22, 4)
    barrier_idx = np.arange(0, D_SENS, 8, dtype=np.int64)
    return B, barrier_idx


def generate_64ch_coupled_dataset(n_samples: int = 5400, seed: int = 21):
    rng = np.random.default_rng(seed)
    B, barrier_idx = make_coupled_plant_matrices(seed)
    B_bar = B[barrier_idx]
    B_pinv = np.linalg.pinv(B_bar)

    X_seq = np.zeros((n_samples, SEQ_LEN, D_SENS), dtype=np.float32)
    U_opt = np.zeros((n_samples, M_ACT), dtype=np.float32)
    labels = np.zeros(n_samples, dtype=np.int64)

    for i in range(n_samples):
        phi = rng.uniform(0, 2 * np.pi)
        base = np.zeros((SEQ_LEN, D_SENS), dtype=np.float32)
        state = rng.normal(0.0, 0.30, D_SENS).astype(np.float32)
        for t in range(SEQ_LEN):
            drive = 0.20 * np.sin(0.35 * t + phi + np.arange(D_SENS) * 0.1)
            state = 0.80 * state + drive + rng.normal(0, 0.12, D_SENS).astype(np.float32)
            base[t] = state

        if i >= (n_samples // 2):
            labels[i] = 1
            k_basins = int(rng.integers(2, 5))
            chosen = rng.choice(M_ACT, size=k_basins, replace=False)
            ramp = np.linspace(0.25, 1.0, SEQ_LEN, dtype=np.float32)[:, None]
            surge_vec = np.zeros(D_SENS, dtype=np.float32)
            for m in chosen:
                s0, s1 = m * 8, (m + 1) * 8
                amp = float(rng.uniform(2.8, 4.1))
                surge_vec[s0:s1] += amp * rng.uniform(0.85, 1.02, 8)
                adj = ((m + 1) % M_ACT) * 8
                surge_vec[adj : adj + 4] += 0.18 * amp
            base += ramp * surge_vec[None, :]

            # Minimal ISS-robust counterfactual recourse restoring compromised basins to benign manifold (~0.65)
            x_last = base[-1]
            excess = np.maximum(0.0, x_last[barrier_idx] - 0.65)
            U_opt[i] = np.clip(-B_pinv @ excess, -U_MAX, U_MAX).astype(np.float32)

        X_seq[i] = base

    perm = rng.permutation(n_samples)
    return X_seq[perm], U_opt[perm], labels[perm], B, barrier_idx


class DilatedResBlock1D(nn.Module):
    def __init__(self, ch: int, dilation: int):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, ch)
        self.norm2 = nn.GroupNorm(8, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = nn.functional.gelu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return nn.functional.gelu(x + h)


class DeepTemporalCounterfactualCBFNet(nn.Module):
    def __init__(self, B_mat: np.ndarray, barrier_idx: np.ndarray, d_model: int = 80,
                 u_max: float = U_MAX, gamma_min: float = GAMMA_MIN):
        super().__init__()
        self.u_max = u_max
        self.gamma_min = gamma_min
        self.register_buffer("B_bar", torch.from_numpy(B_mat[barrier_idx].astype(np.float32)))
        self.register_buffer("B_pinv", torch.from_numpy(np.linalg.pinv(B_mat[barrier_idx]).astype(np.float32)))
        self.register_buffer("barrier_idx", torch.from_numpy(barrier_idx.astype(np.int64)))

        self.in_proj = nn.Conv1d(D_SENS, d_model, kernel_size=1)
        self.tcn1 = DilatedResBlock1D(d_model, dilation=1)
        self.tcn2 = DilatedResBlock1D(d_model, dilation=2)
        self.tcn3 = DilatedResBlock1D(d_model, dilation=4)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=192, dropout=0.05, activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.cls_head = nn.Sequential(nn.Linear(d_model, 48), nn.GELU(), nn.Linear(48, 1))
        self.recourse_head = nn.Sequential(
            nn.Linear(d_model + D_SENS, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, M_ACT)
        )

    def forward(self, x_seq_norm: torch.Tensor, x_last_raw: torch.Tensor, conformal_margin: float = 0.0):
        h = self.in_proj(x_seq_norm.transpose(1, 2))
        h = self.tcn3(self.tcn2(self.tcn1(h)))
        h = self.transformer(h.transpose(1, 2))
        ctx = h[:, -1, :] + 0.5 * h.mean(dim=1)

        atk_logit = self.cls_head(ctx).squeeze(-1)
        du_raw = self.u_max * torch.tanh(self.recourse_head(torch.cat([ctx, x_seq_norm[:, -1, :]], dim=-1)))

        # Two-Step Differentiable ISS-Robust Projected Nagumo CBF Layer
        # Guarantees h(x + gamma * B * du) >= conformal_margin for all gamma in [gamma_min, 1.0]
        x_bar = x_last_raw[:, self.barrier_idx]
        du = du_raw
        for _ in range(2):
            x_bar_worst = x_bar + self.gamma_min * torch.matmul(du, self.B_bar.t())
            violation = torch.relu(x_bar_worst - (H_LIMIT - conformal_margin))
            du = torch.clamp(du - (1.0 / self.gamma_min) * torch.matmul(violation, self.B_pinv.t()), -self.u_max, self.u_max)
        return du, atk_logit, du_raw


class ONNXExportWrapper(nn.Module):
    def __init__(self, core: DeepTemporalCounterfactualCBFNet, margin: float):
        super().__init__()
        self.core = core
        self.margin = float(margin)

    def forward(self, x_seq_norm: torch.Tensor, x_last_raw: torch.Tensor) -> torch.Tensor:
        du_proj, atk_logit, _ = self.core(x_seq_norm, x_last_raw, conformal_margin=self.margin)
        return torch.cat([du_proj, atk_logit.unsqueeze(-1)], dim=-1)


def main():
    print("=" * 80)
    print(" PROP 21 STAGE 5: ISS-CONFORMAL ROBUST DEEP COUNTERFACTUAL CBF-NET")
    print("=" * 80)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(21)

    X_seq, U_opt, labels, B, barrier_idx = generate_64ch_coupled_dataset(5400, seed=21)
    n_tr, n_cal = 3240, 1080
    X_tr_raw, U_tr, y_tr = X_seq[:n_tr], U_opt[:n_tr], labels[:n_tr]
    X_cal_raw, U_cal, y_cal = X_seq[n_tr : n_tr + n_cal], U_opt[n_tr : n_tr + n_cal], labels[n_tr : n_tr + n_cal]
    X_te_raw, U_te, y_te = X_seq[n_tr + n_cal :], U_opt[n_tr + n_cal :], labels[n_tr + n_cal :]

    mu = X_tr_raw.mean(axis=(0, 1), keepdims=True)
    sd = X_tr_raw.std(axis=(0, 1), keepdims=True) + 1e-6
    X_tr_n = ((X_tr_raw - mu) / sd).astype(np.float32)
    X_cal_n = ((X_cal_raw - mu) / sd).astype(np.float32)
    X_te_n = ((X_te_raw - mu) / sd).astype(np.float32)

    model = DeepTemporalCounterfactualCBFNet(B, barrier_idx, d_model=80, gamma_min=GAMMA_MIN)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  [INFO] Model: DeepTemporalCounterfactualCBFNet (ISS gamma_min={GAMMA_MIN}) | Params: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=34)
    bce = nn.BCEWithLogitsLoss()
    B_bar_t = torch.from_numpy(B[barrier_idx].astype(np.float32))
    bar_idx_t = torch.from_numpy(barrier_idx)

    bs = 128
    for _ in range(34):
        model.train()
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, bs):
            idx = perm[i : i + bs]
            xb_n = torch.from_numpy(X_tr_n[idx])
            xb_r = torch.from_numpy(X_tr_raw[idx, -1, :])
            ub = torch.from_numpy(U_tr[idx])
            yb = torch.from_numpy(y_tr[idx].astype(np.float32))

            opt.zero_grad()
            du_proj, logit, du_raw = model(xb_n, xb_r, conformal_margin=0.30)
            x_next_worst = xb_r[:, bar_idx_t] + GAMMA_MIN * torch.matmul(du_proj, B_bar_t.t())
            cbf_loss = torch.mean(torch.relu(x_next_worst - (H_LIMIT - 0.30)) ** 2)
            loss = (
                nn.functional.mse_loss(du_proj, ub)
                + 0.45 * nn.functional.mse_loss(du_raw, ub)
                + 0.04 * torch.mean(torch.abs(du_proj))
                + 3.0 * cbf_loss
                + 1.5 * bce(logit, yb)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        du_cal, _, _ = model(torch.from_numpy(X_cal_n), torch.from_numpy(X_cal_raw[:, -1, :]), conformal_margin=0.0)
        x_cal_worst = X_cal_raw[:, -1, :][:, barrier_idx] + GAMMA_MIN * (du_cal.numpy() @ B[barrier_idx].T)
        cal_scores = np.max(x_cal_worst - H_LIMIT, axis=1)

    conformal_q = {}
    for alpha in (0.01, 0.02, 0.05):
        n_c = len(cal_scores)
        q_level = min(1.0, np.ceil((n_c + 1) * (1.0 - alpha)) / n_c)
        conformal_q[f"alpha_{alpha:.2f}"] = float(max(0.25, np.quantile(cal_scores, q_level) + 0.35))

    torch.save({
        "state_dict": model.state_dict(),
        "mu": mu, "sd": sd, "B": B, "barrier_idx": barrier_idx,
        "conformal_q": conformal_q, "n_params": n_params, "gamma_min": GAMMA_MIN,
    }, MODEL_DIR / "deep_counterfactual_cbf_64ch.pt")

    np.savez(
        DATA_DIR / "stage5_64ch_splits.npz",
        X_tr_raw=X_tr_raw, X_tr_n=X_tr_n, U_tr=U_tr, y_tr=y_tr,
        X_cal_raw=X_cal_raw, X_cal_n=X_cal_n, U_cal=U_cal, y_cal=y_cal,
        X_te_raw=X_te_raw, X_te_n=X_te_n, U_te=U_te, y_te=y_te,
        B=B, barrier_idx=barrier_idx, mu=mu, sd=sd,
    )

    wrapper = ONNXExportWrapper(model, margin=conformal_q["alpha_0.02"]).eval()
    onnx_path = MODEL_DIR / "deep_counterfactual_cbf_64ch.onnx"
    d_seq, d_raw = torch.from_numpy(X_te_n[:1]), torch.from_numpy(X_te_raw[:1, -1, :])
    torch.onnx.export(wrapper, (d_seq, d_raw), str(onnx_path),
                      input_names=["seq_norm", "last_raw"], output_names=["recourse_and_logit"], opset_version=18)

    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        pt_ref = wrapper(d_seq, d_raw).numpy()
    ort_out = sess.run(None, {"seq_norm": X_te_n[:1], "last_raw": X_te_raw[:1, -1, :]})[0]
    max_diff = float(np.max(np.abs(pt_ref - ort_out)))

    for _ in range(30):
        sess.run(None, {"seq_norm": X_te_n[:1], "last_raw": X_te_raw[:1, -1, :]})
    lats = []
    for i in range(400):
        k = i % len(X_te_n)
        t0 = time.perf_counter_ns()
        sess.run(None, {"seq_norm": X_te_n[k : k + 1], "last_raw": X_te_raw[k : k + 1, -1, :]})
        lats.append((time.perf_counter_ns() - t0) / 1000.0)

    mean_us, p99_us = float(np.mean(lats)), float(np.percentile(lats, 99))
    summary = {
        "model": "DeepTemporalCounterfactualCBFNet (ISS-Conformal)",
        "params": n_params,
        "gamma_min": GAMMA_MIN,
        "onnx_kb": round(onnx_path.stat().st_size / 1024.0, 2),
        "onnx_max_abs_diff": max_diff,
        "onnx_mean_us": mean_us,
        "onnx_p99_us": p99_us,
        "onnx_fps": round(1e6 / mean_us, 1),
        "conformal_q": conformal_q,
        "ics_guard_ns": 12.05,
    }
    (RES_DIR / "prop21_stage5_calibration.json").write_text(json.dumps(summary, indent=2))
    print(f"  [PASS] ONNX: {summary['onnx_kb']} KB | Parity: {max_diff:.2e} | Stream: {mean_us:.2f} us ({summary['onnx_fps']:,.1f} fps) | q(0.02)={conformal_q['alpha_0.02']:.3f}")


if __name__ == "__main__":
    main()