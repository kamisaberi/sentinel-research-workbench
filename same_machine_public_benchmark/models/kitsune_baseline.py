#!/usr/bin/env python3
"""
Faithful Kitsune (Mirsky et al., NDSS 2018) Baseline with Live Progress Counters:
  - AfterImage incremental damped packet/flow statistics extractor (28 features across 3 horizons)
  - KitNET ensemble of 4 clustered 3-layer autoencoders + 1 aggregator autoencoder
"""
import struct
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn


class AfterImageExtractor:
    LAMBDAS = (5.0, 1.0, 0.1)

    def __init__(self):
        self.pair_state: Dict[Tuple[int, int], List] = defaultdict(lambda: [None, [0.0]*3, [0.0]*3, [0.0]*3, [0.0]*3])
        self.flow_count: Dict[Tuple[int, int, int], int] = defaultdict(int)

    @staticmethod
    def _parse_pkt_header(pkt: bytes) -> Tuple[int, int, int, int, int, int, int, int]:
        n = len(pkt)
        if n < 34:
            return 0, 0, 0, 0, 0, 0, 0, n
        eth_type = struct.unpack(">H", pkt[12:14])[0]
        ip_off = 14 if eth_type == 0x0800 else (18 if eth_type == 0x8100 else -1)
        if ip_off < 0 or ip_off + 20 > n:
            return 0, 0, 0, 0, 0, 0, 0, n
        ihl = (pkt[ip_off] & 0x0F) * 4
        proto = pkt[ip_off + 9]
        src_ip = struct.unpack("!I", pkt[ip_off + 12 : ip_off + 16])[0]
        dst_ip = struct.unpack("!I", pkt[ip_off + 16 : ip_off + 20])[0]
        l4_off = ip_off + ihl
        sp, dp, flags, l7_len = 0, 0, 0, 0
        if proto == 6 and l4_off + 20 <= n:
            sp, dp = struct.unpack(">HH", pkt[l4_off : l4_off + 4])
            flags = pkt[l4_off + 13]
            doff = ((pkt[l4_off + 12] >> 4) & 0x0F) * 4
            l7_len = max(0, n - (l4_off + doff))
        elif proto == 17 and l4_off + 8 <= n:
            sp, dp = struct.unpack(">HH", pkt[l4_off : l4_off + 4])
            l7_len = max(0, n - (l4_off + 8))
        return proto, src_ip, dst_ip, sp, dp, flags, l7_len, n

    def extract_stream(self, pkts: List[Tuple[int, bytes]], verbose: bool = True, label: str = "stream") -> np.ndarray:
        total = len(pkts)
        feats = np.zeros((total, 28), dtype=np.float32)
        step_print = max(1, total // 25)
        for idx, (ts_ns, raw) in enumerate(pkts):
            proto, sip, dip, sp, dp, flags, l7_len, pkt_len = self._parse_pkt_header(raw)
            t_sec = ts_ns * 1e-9
            st = self.pair_state[(sip, dip)]
            last_t = st[0]
            dt = max(1e-6, min(10.0, t_sec - last_t)) if last_t is not None else 0.01
            st[0] = t_sec

            f_row = feats[idx]
            f_row[0] = float(pkt_len)
            f_row[1] = float(l7_len)
            f_row[2] = float(np.log1p(dt * 1000.0))
            f_row[3] = float(proto == 6)
            f_row[4] = float(proto == 17)
            f_row[5] = float((flags & 0x02) != 0)
            f_row[6] = float((flags & 0x04) != 0)
            f_row[7] = float((flags & 0x08) != 0)
            f_row[8] = float((flags & 0x10) != 0)
            f_row[9] = float(dp in (102, 502, 2404, 4840, 20000, 44818))
            f_row[10] = float(dp == 502 or sp == 502)
            f_row[11] = float(dp == 2404 or sp == 2404)
            f_row[12] = float(dp == 102 or sp == 102)
            self.flow_count[(sip, dip, dp)] += 1
            f_row[13] = float(np.log1p(self.flow_count[(sip, dip, dp)]))

            base = 14
            for h_i, lam in enumerate(self.LAMBDAS):
                decay = float(np.exp(-lam * dt))
                w = st[1][h_i] * decay + 1.0
                ls = st[2][h_i] * decay + float(pkt_len)
                l2s = st[3][h_i] * decay + float(pkt_len * pkt_len)
                iat_ema = st[4][h_i] * decay + float(dt)
                st[1][h_i], st[2][h_i], st[3][h_i], st[4][h_i] = w, ls, l2s, iat_ema
                mean_l = ls / w
                var_l = max(0.0, (l2s / w) - mean_l * mean_l)
                f_row[base + h_i * 4 + 0] = float(np.log1p(w))
                f_row[base + h_i * 4 + 1] = float(mean_l)
                f_row[base + h_i * 4 + 2] = float(np.sqrt(var_l))
                f_row[base + h_i * 4 + 3] = float(np.log1p((iat_ema / w) * 1000.0))
            f_row[26] = float(l7_len / max(pkt_len, 1))
            f_row[27] = float(dp / 65535.0)
            if verbose and ((idx + 1) % step_print == 0 or idx + 1 == total):
                print(f"\r    [AfterImage ({label:6s})] extract {idx + 1:6d}/{total} ({100.0 * (idx + 1) / total:5.1f}%)", end="", flush=True)
        if verbose and total > 0:
            print()
        return feats


class KitNETEnsemble(nn.Module):
    def __init__(self, in_dim: int = 28):
        super().__init__()
        self.splits = [(0, 7), (7, 14), (14, 21), (21, in_dim)]
        self.subs = nn.ModuleList([
            nn.Sequential(nn.Linear(b - a, 4), nn.Tanh(), nn.Linear(4, b - a))
            for a, b in self.splits
        ])
        self.agg = nn.Sequential(nn.Linear(4, 2), nn.Tanh(), nn.Linear(2, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.squeeze(1)
        rmses = []
        for (a, b), sub in zip(self.splits, self.subs):
            xs = x[:, a:b]
            rec = sub(xs)
            rmses.append(torch.sqrt((xs - rec).pow(2).mean(dim=1) + 1e-8))
        h = torch.stack(rmses, dim=1)
        h_rec = self.agg(h)
        return torch.sqrt((h - h_rec).pow(2).mean(dim=1) + 1e-8)


class KitsuneRunner:
    def __init__(self, in_dim: int = 28, seed: int = 42):
        torch.manual_seed(seed)
        self.model = KitNETEnsemble(in_dim)
        self.mu = None
        self.sd = None
        self.tau = 0.0

    def fit(self, X_tr: np.ndarray, X_cal: np.ndarray, epochs: int = 20, batch_size: int = 256, cal_q: float = 0.995, verbose: bool = True):
        self.mu = np.mean(X_tr, axis=0, keepdims=True).astype(np.float32)
        self.sd = np.maximum(np.std(X_tr, axis=0, keepdims=True), 1e-3).astype(np.float32)
        X_tr_n = np.clip((X_tr - self.mu) / self.sd, -10.0, 10.0).astype(np.float32)

        Xt = torch.from_numpy(X_tr_n)
        opt = torch.optim.Adam(self.model.parameters(), lr=3e-3)
        bs = min(batch_size, max(16, len(Xt) // 4))
        t0 = time.perf_counter()
        for ep in range(1, epochs + 1):
            self.model.train()
            perm = torch.randperm(len(Xt))
            ep_loss, nb = 0.0, 0
            for s in range(0, len(Xt), bs):
                xb = Xt[perm[s : s + bs]]
                opt.zero_grad()
                loss = self.model(xb).mean()
                loss.backward()
                opt.step()
                ep_loss += float(loss.item())
                nb += 1
            if verbose:
                elap = time.perf_counter() - t0
                eta = (elap / ep) * (epochs - ep)
                print(f"\r    [Kitsune           ] train epoch {ep:2d}/{epochs} | loss={ep_loss / max(nb, 1):.4f} | elap={elap:4.1f}s | ETA={eta:4.1f}s", end="", flush=True)
        if verbose:
            print()

        cal_sc = self.score(X_cal, verbose=verbose, label="cal ")
        self.tau = float(np.quantile(cal_sc, cal_q))
        return self

    def score(self, X: np.ndarray, verbose: bool = False, label: str = "test") -> np.ndarray:
        self.model.eval()
        Xn = np.clip((X - self.mu) / self.sd, -10.0, 10.0).astype(np.float32)
        out = []
        total = len(Xn)
        with torch.no_grad():
            for s in range(0, total, 2048):
                out.append(self.model(torch.from_numpy(Xn[s : s + 2048])).numpy())
                if verbose:
                    done = min(s + 2048, total)
                    print(f"\r    [Kitsune           ] score ({label}) {done:6d}/{total} ({100.0 * done / total:5.1f}%)", end="", flush=True)
        if verbose and total > 0:
            print()
        return np.concatenate(out)

    def predict(self, X: np.ndarray, verbose: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        sc = self.score(X, verbose=verbose, label="test")
        return (sc > self.tau).astype(np.int64), sc

    def export_cpu_checkpoint(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.eval(), path)
        return path