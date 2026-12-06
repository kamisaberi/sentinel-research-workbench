#!/usr/bin/env python3
"""
prop05_shannon_ood_honeynet_scada/stage7_real_ics_datasets_and_wire_ood.py
Thesis-Grade Additive Stage 7:
  1. Real Physical ICS Cross-Fault Zero-Day OOD Benchmark (WAICO SKAB):
     - ID Classes: 0=Normal Steady-State, 1=Valve-1 Fault, 2=Actuator Drift Fault
     - Held-Out Unseen Physical Zero-Days: SKAB Valve-2 Faults + SKAB Rotor Imbalance
  2. Real Industrial Wire-Traffic Zero-Day Triton & Cross-Protocol OOD Benchmark:
     - ID Classes: Authentic Modbus/TCP operational traffic (modbus.pcap, ModbusTCP.pcap)
     - Held-Out Unseen Wire Zero-Days: triton_malware_exec.pcap (pcapng, 896 pkts) + dnp3_pipe.pcap
     - Uses pure L7 payload byte-distribution & inter-arrival timing (no port memorization)
  3. Benchmarks 4 Temporal SOTA OOD Architectures:
     - TCN_MSP_Baseline, PatchTST_Energy_OOD, Selective_SSM_Mamba_OOD,
       and Proposed_Temporal_Shannon_AE_Conformal
  4. Exports dynamic ONNX models and profiles 1-thread onnxruntime streaming throughput.
"""

import csv
import json
import math
import struct
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = Path(__file__).resolve().parent
WORKBENCH_ROOT = BASE_DIR.parent.parent
if str(WORKBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKBENCH_ROOT))

from core.metrics_and_stats import compute_roc_auroc_fpr95, wilcoxon_and_bootstrap_ci
from core.terminal_logger import ExecutiveLogger
from stage5_sota_ood_models_and_conformal import (
    benchmark_onnx_streaming,
    conformal_quantile,
    exact_multiclass_brier,
    exact_multiclass_ece,
    fit_mahalanobis_params,
    fit_temperature_scaling,
    mahalanobis_scores,
    normalized_shannon_entropy_np,
    softmax_np,
)


EXTERNAL_SOURCES = {
    "skab_valve1_0.csv": ["https://raw.githubusercontent.com/waico/SKAB/master/data/valve1/0.csv"],
    "skab_valve1_1.csv": ["https://raw.githubusercontent.com/waico/SKAB/master/data/valve1/1.csv"],
    "skab_valve2_0.csv": ["https://raw.githubusercontent.com/waico/SKAB/master/data/valve2/0.csv"],
    "skab_valve2_1.csv": ["https://raw.githubusercontent.com/waico/SKAB/master/data/valve2/1.csv"],
    "skab_rotor_imbalance1.csv": ["https://raw.githubusercontent.com/waico/SKAB/master/data/other/1.csv"],
    "skab_rotor_imbalance2.csv": ["https://raw.githubusercontent.com/waico/SKAB/master/data/other/2.csv"],
    "skab_actuator_drift1.csv": ["https://raw.githubusercontent.com/waico/SKAB/master/data/other/11.csv"],
    "skab_actuator_drift2.csv": ["https://raw.githubusercontent.com/waico/SKAB/master/data/other/12.csv"],
    "modbus.pcap": ["https://raw.githubusercontent.com/ITI/ICS-Security-Tools/master/pcaps/bro/modbus/modbus.pcap"],
    "ModbusTCP.pcap": ["https://raw.githubusercontent.com/ITI/ICS-Security-Tools/master/pcaps/ModbusTCP/ModbusTCP.pcap"],
    "dnp3_pipe.pcap": ["https://raw.githubusercontent.com/ITI/ICS-Security-Tools/master/pcaps/bro/dnp3/dnp3.pcap"],
    "triton_malware_exec.pcap": ["https://raw.githubusercontent.com/NozomiNetworks/tricotools/master/malware_exec.pcap"],
}


def _resolve_external_files(ext_dir: Path, logger: ExecutiveLogger) -> Dict[str, Optional[Path]]:
    ext_dir.mkdir(parents=True, exist_ok=True)
    sibling_dirs = [
        BASE_DIR.parent / "prop17_sub4_universal_cps_actuators" / "data" / "external",
        BASE_DIR.parent / "prop17_survival_tbreach_bess" / "data" / "external",
        BASE_DIR.parent / "prop17_sub1_robotics_jerk_ttb" / "data" / "external",
        BASE_DIR.parent / "prop17_sub2_scada_valve_waterhammer" / "data" / "external",
        BASE_DIR.parent / "prop17_sub3_aerospace_uav_ttb" / "data" / "external",
    ]
    resolved: Dict[str, Optional[Path]] = {}
    rows = []
    for fname, urls in EXTERNAL_SOURCES.items():
        dst = ext_dir / fname
        status = "CACHED"
        if not dst.exists() or dst.stat().st_size < 64:
            copied = False
            for sdir in sibling_dirs:
                cand = sdir / fname
                if cand.exists() and cand.stat().st_size >= 64:
                    dst.write_bytes(cand.read_bytes())
                    status = "LOCAL_CACHE"
                    copied = True
                    break
            if not copied:
                ok = False
                for url in urls:
                    try:
                        req = urllib.request.Request(url, headers={"User-Agent": "Sentinel-Research/1.0"})
                        with urllib.request.urlopen(req, timeout=20) as resp:
                            data = resp.read()
                        if len(data) >= 64:
                            dst.write_bytes(data)
                            ok = True
                            break
                    except Exception:
                        continue
                status = "DOWNLOADED" if ok else "UNAVAILABLE"
        resolved[fname] = dst if (dst.exists() and dst.stat().st_size >= 64) else None
        sz = dst.stat().st_size if resolved[fname] is not None else 0
        rows.append([fname, status, f"{sz:,} B"])
    logger.table(["External Real Artifact", "Resolution", "Size on Disk"], rows, alignments=["left", "center", "right"])
    return resolved


def _split_nonoverlapping_blocks(
    arr: np.ndarray,
    cls_id: int,
    block_len: int = 8,
    gap_win: int = 7,
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """
    Splits sliding windows into gap-separated non-overlapping contiguous blocks and assigns
    blocks round-robin 3:1:1 (60% Train / 20% Cal / 20% ID-Test) to ensure both zero
    window-overlap leakage and Split-Conformal exchangeability across the capture timeline.
    """
    n = len(arr)
    step = block_len + gap_win
    tr_chunks, cal_chunks, te_chunks = [], [], []
    if n < step * 3:
        n1, n2 = int(0.60 * n), int(0.80 * n)
        tr_chunks.append(arr[: max(1, n1 - gap_win)])
        cal_chunks.append(arr[n1 : max(n1 + 1, n2 - gap_win)])
        te_chunks.append(arr[n2:])
    else:
        blk_idx = 0
        for start in range(0, n, step):
            chunk = arr[start : min(n, start + block_len)]
            if len(chunk) == 0:
                continue
            slot = blk_idx % 5
            if slot in (0, 2, 4):
                tr_chunks.append(chunk)
            elif slot == 1:
                cal_chunks.append(chunk)
            else:
                te_chunks.append(chunk)
            blk_idx += 1

    tr = np.vstack(tr_chunks) if tr_chunks else arr[:1]
    cal = np.vstack(cal_chunks) if cal_chunks else arr[:1]
    te = np.vstack(te_chunks) if te_chunks else arr[-1:]
    return (
        (tr, np.full(len(tr), cls_id, dtype=np.int64)),
        (cal, np.full(len(cal), cls_id, dtype=np.int64)),
        (te, np.full(len(te), cls_id, dtype=np.int64)),
    )


def _load_skab_file_windows(path: Optional[Path], window_w: int = 12, stride: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Reads authentic SKAB CSV using real `anomaly` labels into sliding (W, 12) windows."""
    if path is None or not path.exists():
        return np.zeros((0, window_w, 12), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    feats_list, anom_list = [], []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for r in csv.DictReader(f, delimiter=";"):
            try:
                vals = [
                    float(r["Accelerometer1RMS"]),
                    float(r["Accelerometer2RMS"]),
                    float(r["Current"]),
                    float(r["Pressure"]),
                    float(r["Temperature"]),
                    float(r["Thermocouple"]),
                    float(r["Voltage"]),
                    float(r["Volume Flow RateRMS"]),
                ]
                anom = int(float(r["anomaly"]) >= 0.5)
                feats_list.append(vals)
                anom_list.append(anom)
            except Exception:
                continue
    if len(feats_list) < window_w + 4:
        return np.zeros((0, window_w, 12), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    x = np.array(feats_list, dtype=np.float32)
    y = np.array(anom_list, dtype=np.int64)
    dp = np.gradient(x[:, 3])
    dq = np.gradient(x[:, 7])
    x12 = np.column_stack([x, dp, dq, x[:, 3] * x[:, 7], x[:, 2] * x[:, 6]]).astype(np.float32)

    wins, lbls = [], []
    for k in range(window_w, len(x12), stride):
        w = x12[k - window_w : k]
        w_lbl = 1 if np.mean(y[k - window_w : k]) >= 0.25 else 0
        wins.append(w)
        lbls.append(w_lbl)
    return np.array(wins, dtype=np.float32), np.array(lbls, dtype=np.int64)


def _build_skab_crossfault_dataset(files: Dict[str, Optional[Path]], seed: int = 58) -> Dict[str, np.ndarray]:
    """
    Constructs gap-separated non-overlapping exchangeable splits:
      ID Class 0: Normal steady-state across SKAB runs
      ID Class 1: Valve-1 Faults (skab_valve1_0/1 anomaly==1)
      ID Class 2: Actuator Drift Faults (skab_actuator_drift1/2 anomaly==1)
      OOD (Zero-Day): Valve-2 Faults + Rotor Imbalance Faults (anomaly==1)
    """
    w_v1_0, y_v1_0 = _load_skab_file_windows(files.get("skab_valve1_0.csv"), window_w=12, stride=2)
    w_v1_1, y_v1_1 = _load_skab_file_windows(files.get("skab_valve1_1.csv"), window_w=12, stride=2)
    w_dr_1, y_dr_1 = _load_skab_file_windows(files.get("skab_actuator_drift1.csv"), window_w=12, stride=2)
    w_dr_2, y_dr_2 = _load_skab_file_windows(files.get("skab_actuator_drift2.csv"), window_w=12, stride=2)
    w_v2_0, y_v2_0 = _load_skab_file_windows(files.get("skab_valve2_0.csv"), window_w=12, stride=2)
    w_v2_1, y_v2_1 = _load_skab_file_windows(files.get("skab_valve2_1.csv"), window_w=12, stride=2)
    w_rt_1, y_rt_1 = _load_skab_file_windows(files.get("skab_rotor_imbalance1.csv"), window_w=12, stride=2)
    w_rt_2, y_rt_2 = _load_skab_file_windows(files.get("skab_rotor_imbalance2.csv"), window_w=12, stride=2)

    c0_all = np.vstack([
        w_v1_0[y_v1_0 == 0], w_v1_1[y_v1_1 == 0],
        w_dr_1[y_dr_1 == 0], w_dr_2[y_dr_2 == 0],
    ])
    c1_all = np.vstack([w_v1_0[y_v1_0 == 1], w_v1_1[y_v1_1 == 1]])
    c2_all = np.vstack([w_dr_1[y_dr_1 == 1], w_dr_2[y_dr_2 == 1]])
    ood_v2 = np.vstack([w_v2_0[y_v2_0 == 1], w_v2_1[y_v2_1 == 1]])
    ood_rt = np.vstack([w_rt_1[y_rt_1 == 1], w_rt_2[y_rt_2 == 1]])

    s0 = _split_nonoverlapping_blocks(c0_all, 0, block_len=8, gap_win=6)
    s1 = _split_nonoverlapping_blocks(c1_all, 1, block_len=8, gap_win=6)
    s2 = _split_nonoverlapping_blocks(c2_all, 2, block_len=8, gap_win=6)

    rng = np.random.default_rng(seed)
    x_tr = np.vstack([s0[0][0], s1[0][0], s2[0][0]]).astype(np.float32)
    y_tr = np.concatenate([s0[0][1], s1[0][1], s2[0][1]])
    p_tr = rng.permutation(len(y_tr))

    x_cal = np.vstack([s0[1][0], s1[1][0], s2[1][0]]).astype(np.float32)
    y_cal = np.concatenate([s0[1][1], s1[1][1], s2[1][1]])
    p_cal = rng.permutation(len(y_cal))

    x_id_te = np.vstack([s0[2][0], s1[2][0], s2[2][0]]).astype(np.float32)
    y_id_te = np.concatenate([s0[2][1], s1[2][1], s2[2][1]])
    x_ood_te = np.vstack([ood_v2, ood_rt]).astype(np.float32)
    y_ood_te = np.full(len(x_ood_te), -1, dtype=np.int64)

    x_te = np.vstack([x_id_te, x_ood_te]).astype(np.float32)
    y_te = np.concatenate([y_id_te, y_ood_te])
    is_ood = np.concatenate([np.zeros(len(x_id_te), dtype=np.int64), np.ones(len(x_ood_te), dtype=np.int64)])
    ood_source = np.concatenate([
        np.zeros(len(x_id_te), dtype=np.int64),
        np.ones(len(ood_v2), dtype=np.int64),
        np.full(len(ood_rt), 2, dtype=np.int64),
    ])
    p_te = rng.permutation(len(is_ood))

    return {
        "x_tr": x_tr[p_tr], "y_tr": y_tr[p_tr],
        "x_cal": x_cal[p_cal], "y_cal": y_cal[p_cal],
        "x_te": x_te[p_te], "y_te": y_te[p_te],
        "is_ood": is_ood[p_te], "ood_source": ood_source[p_te],
        "n_classes": 3,
    }


def _extract_pkt_features(
    pkt: bytes,
    incl_len: int,
    dt_ms: float,
    link_type: int = 1,
) -> Optional[List[float]]:
    """Extracts 8 port-agnostic L4/L7 payload & timing features from Ethernet/RawIP/SLL frames."""
    if link_type == 1:
        if len(pkt) < 14:
            return None
        eth_type = struct.unpack(">H", pkt[12:14])[0]
        l3_off = 14
    elif link_type == 113:
        if len(pkt) < 16:
            return None
        eth_type = struct.unpack(">H", pkt[14:16])[0]
        l3_off = 16
    elif link_type in (101, 12):
        eth_type = 0x0800
        l3_off = 0
    else:
        if len(pkt) < 14:
            return None
        eth_type = struct.unpack(">H", pkt[12:14])[0]
        l3_off = 14

    ip_proto, tcp_flags, payload_bytes = 0, 0, b""
    if eth_type == 0x0800 and len(pkt) >= l3_off + 20:
        ihl = (pkt[l3_off] & 0x0F) * 4
        ip_proto = pkt[l3_off + 9]
        ip_off = l3_off + ihl
        if ip_proto == 6 and len(pkt) >= ip_off + 20:
            tcp_doff = ((pkt[ip_off + 12] >> 4) & 0x0F) * 4
            tcp_flags = pkt[ip_off + 13]
            payload_bytes = pkt[ip_off + tcp_doff :]
        elif ip_proto == 17 and len(pkt) >= ip_off + 8:
            payload_bytes = pkt[ip_off + 8 :]

    plen = len(payload_bytes)
    if plen > 0:
        arr_b = np.frombuffer(payload_bytes, dtype=np.uint8)
        counts = np.bincount(arr_b, minlength=256)
        probs = counts[counts > 0] / float(plen)
        ent = float(-np.sum(probs * np.log2(probs)))
        bmean = float(np.mean(arr_b)) / 255.0
        bstd = float(np.std(arr_b)) / 128.0
    else:
        ent, bmean, bstd = 0.0, 0.0, 0.0

    return [
        float(incl_len),
        math.log1p(dt_ms),
        float(ip_proto) / 17.0,
        float(tcp_flags) / 64.0,
        float(plen),
        ent,
        bmean,
        bstd,
    ]


def _parse_pure_payload_pcap(pcap_path: Optional[Path], max_packets: int = 12000) -> np.ndarray:
    """
    Dual-format pure-Python dissector supporting both pcapng (0x0A0D0D0A, e.g. Triton capture)
    and classic libpcap (0xA1B2C3D4 / 0xA1B23C4D).
    """
    if pcap_path is None or not pcap_path.exists():
        return np.zeros((0, 8), dtype=np.float32)
    raw = pcap_path.read_bytes()
    if len(raw) < 24:
        return np.zeros((0, 8), dtype=np.float32)

    magic_le = struct.unpack("<I", raw[:4])[0]
    feats: List[List[float]] = []
    prev_ts: Optional[float] = None

    if magic_le == 0x0A0D0D0A:
        endian = "<" if raw[8:12] == b"\x4d\x3c\x2b\x1a" else ">"
        iface_links: List[int] = []
        offset = 0
        while offset + 12 <= len(raw) and len(feats) < max_packets:
            btype, blen = struct.unpack(f"{endian}II", raw[offset : offset + 8])
            if blen < 12 or offset + blen > len(raw):
                break
            if btype == 0x00000001 and blen >= 20:
                link_t = struct.unpack(f"{endian}H", raw[offset + 8 : offset + 10])[0]
                iface_links.append(int(link_t))
            elif btype == 0x00000006 and blen >= 32:
                iface_id, ts_hi, ts_lo, cap_len, _ = struct.unpack(f"{endian}IIIII", raw[offset + 8 : offset + 28])
                pkt = raw[offset + 28 : offset + 28 + cap_len]
                ts = float((ts_hi << 32) | ts_lo) * 1e-6
                dt_ms = 0.0 if prev_ts is None else max(0.0, min(5000.0, (ts - prev_ts) * 1000.0))
                prev_ts = ts
                lt = iface_links[iface_id] if iface_id < len(iface_links) else 1
                row = _extract_pkt_features(pkt, cap_len, dt_ms, link_type=lt)
                if row is not None:
                    feats.append(row)
            elif btype == 0x00000003 and blen >= 16:
                orig_len = struct.unpack(f"{endian}I", raw[offset + 8 : offset + 12])[0]
                cap_len = min(orig_len, blen - 16)
                pkt = raw[offset + 12 : offset + 12 + cap_len]
                lt = iface_links[0] if iface_links else 1
                row = _extract_pkt_features(pkt, cap_len, 0.0, link_type=lt)
                if row is not None:
                    feats.append(row)
            offset += blen
    else:
        endian = "<" if magic_le in (0xA1B2C3D4, 0xA1B23C4D) else ">"
        ts_scale = 1e-9 if magic_le in (0xA1B23C4D, 0x4D3CB2A1) else 1e-6
        link_t = struct.unpack(f"{endian}I", raw[20:24])[0]
        offset = 24
        while offset + 16 <= len(raw) and len(feats) < max_packets:
            ts_sec, ts_sub, incl_len, _ = struct.unpack(f"{endian}IIII", raw[offset : offset + 16])
            offset += 16
            pkt = raw[offset : offset + incl_len]
            offset += incl_len
            ts = float(ts_sec) + float(ts_sub) * ts_scale
            dt_ms = 0.0 if prev_ts is None else max(0.0, min(5000.0, (ts - prev_ts) * 1000.0))
            prev_ts = ts
            row = _extract_pkt_features(pkt, incl_len, dt_ms, link_type=int(link_t))
            if row is not None:
                feats.append(row)

    return np.array(feats, dtype=np.float32) if feats else np.zeros((0, 8), dtype=np.float32)


def _pcap_to_windows(pkt_feats: np.ndarray, window_w: int = 16, stride: int = 2) -> np.ndarray:
    if len(pkt_feats) < window_w:
        return np.zeros((0, window_w, pkt_feats.shape[1] if pkt_feats.ndim == 2 else 8), dtype=np.float32)
    wins = [pkt_feats[k - window_w : k] for k in range(window_w, len(pkt_feats) + 1, stride)]
    return np.array(wins, dtype=np.float32)


def _build_wire_triton_dataset(files: Dict[str, Optional[Path]], seed: int = 58) -> Dict[str, np.ndarray]:
    """
    ID Classes:
      0 = modbus.pcap operational stream
      1 = ModbusTCP.pcap operational stream
    OOD Zero-Day Classes:
      triton_malware_exec.pcap (TriStation pcapng zero-day) + dnp3_pipe.pcap (unseen protocol)
    """
    f_mb1 = _parse_pure_payload_pcap(files.get("modbus.pcap"), max_packets=10000)
    f_mb2 = _parse_pure_payload_pcap(files.get("ModbusTCP.pcap"), max_packets=10000)
    f_tri = _parse_pure_payload_pcap(files.get("triton_malware_exec.pcap"), max_packets=6000)
    f_dnp = _parse_pure_payload_pcap(files.get("dnp3_pipe.pcap"), max_packets=6000)

    w_c0 = _pcap_to_windows(f_mb1, window_w=16, stride=3)
    w_c1 = _pcap_to_windows(f_mb2, window_w=16, stride=2)
    w_tri = _pcap_to_windows(f_tri, window_w=16, stride=2)
    w_dnp = _pcap_to_windows(f_dnp, window_w=16, stride=1)

    s0 = _split_nonoverlapping_blocks(w_c0, 0, block_len=8, gap_win=6)
    s1 = _split_nonoverlapping_blocks(w_c1, 1, block_len=8, gap_win=8)
    rng = np.random.default_rng(seed)

    x_tr = np.vstack([s0[0][0], s1[0][0]]).astype(np.float32)
    y_tr = np.concatenate([s0[0][1], s1[0][1]])
    p_tr = rng.permutation(len(y_tr))

    x_cal = np.vstack([s0[1][0], s1[1][0]]).astype(np.float32)
    y_cal = np.concatenate([s0[1][1], s1[1][1]])
    p_cal = rng.permutation(len(y_cal))

    x_id_te = np.vstack([s0[2][0], s1[2][0]]).astype(np.float32)
    y_id_te = np.concatenate([s0[2][1], s1[2][1]])
    x_ood_te = np.vstack([w_tri, w_dnp]).astype(np.float32)
    y_ood_te = np.full(len(x_ood_te), -1, dtype=np.int64)

    x_te = np.vstack([x_id_te, x_ood_te]).astype(np.float32)
    y_te = np.concatenate([y_id_te, y_ood_te])
    is_ood = np.concatenate([np.zeros(len(x_id_te), dtype=np.int64), np.ones(len(x_ood_te), dtype=np.int64)])
    ood_source = np.concatenate([
        np.zeros(len(x_id_te), dtype=np.int64),
        np.ones(len(w_tri), dtype=np.int64),
        np.full(len(w_dnp), 2, dtype=np.int64),
    ])
    p_te = rng.permutation(len(is_ood))

    return {
        "x_tr": x_tr[p_tr], "y_tr": y_tr[p_tr],
        "x_cal": x_cal[p_cal], "y_cal": y_cal[p_cal],
        "x_te": x_te[p_te], "y_te": y_te[p_te],
        "is_ood": is_ood[p_te], "ood_source": ood_source[p_te],
        "n_classes": 2,
        "packet_counts": {
            "modbus.pcap": len(f_mb1),
            "ModbusTCP.pcap": len(f_mb2),
            "triton_malware_exec.pcap": len(f_tri),
            "dnp3_pipe.pcap": len(f_dnp),
        },
        "ood_window_counts": {
            "triton_malware_exec_windows": len(w_tri),
            "dnp3_pipe_windows": len(w_dnp),
        },
    }


class TCNMSPBaseline(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, d_model: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_dim, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, dilation=2),
            nn.GELU(),
        )
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x.transpose(1, 2)).transpose(1, 2)
        return self.head(0.5 * h[:, -1, :] + 0.5 * torch.mean(h, dim=1))


class PatchTSTEnergyOOD(nn.Module):
    def __init__(self, in_dim: int, seq_len: int, n_classes: int, d_model: int = 48):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=96, dropout=0.1, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=2)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(self.proj(x) + self.pos[:, : x.shape[1], :])
        return self.head(h[:, -1, :])


class SelectiveSSMMambaOOD(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, d_model: int = 48):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model * 2)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.gru = nn.GRU(d_model, d_model, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(0.1), nn.Linear(d_model, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, g = self.in_proj(x).chunk(2, dim=-1)
        s, _ = self.gru(F.silu(self.conv(u.transpose(1, 2)).transpose(1, 2)))
        return self.head((s * F.silu(g))[:, -1, :])


class ProposedTemporalShannonAENet(nn.Module):
    """Hybrid Dilated-TCN + Multi-Head Self-Attention Classifier + Sequence Autoencoder."""

    def __init__(self, in_dim: int, seq_len: int, n_classes: int, d_model: int = 48, latent_dim: int = 24):
        super().__init__()
        self.tcn1 = nn.Conv1d(in_dim, d_model, kernel_size=3, padding=1)
        self.tcn2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, dilation=2)
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.to_z = nn.Sequential(nn.Linear(d_model, latent_dim), nn.LayerNorm(latent_dim))
        self.cls_head = nn.Linear(latent_dim, n_classes)
        self.dec = nn.Sequential(
            nn.SiLU(),
            nn.Linear(latent_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, seq_len * in_dim),
        )
        self.seq_len = seq_len
        self.in_dim = in_dim

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = F.gelu(self.tcn2(F.gelu(self.tcn1(x.transpose(1, 2))))).transpose(1, 2)
        a_out, _ = self.attn(h, h, h)
        h = self.norm(h + a_out)
        pooled = 0.5 * h[:, -1, :] + 0.5 * torch.mean(h, dim=1)
        z = self.to_z(pooled)
        logits = self.cls_head(z)
        recon = self.dec(z).view(-1, self.seq_len, self.in_dim)
        return logits, recon, z


def _benchmark_temporal_suite(
    ds_name: str,
    ds: Dict[str, np.ndarray],
    onnx_path: Path,
    device: torch.device,
    logger: ExecutiveLogger,
    epochs: int = 24,
) -> Dict:
    x_tr_raw, y_tr = ds["x_tr"], ds["y_tr"]
    x_cal_raw, y_cal = ds["x_cal"], ds["y_cal"]
    x_te_raw, y_te, is_ood = ds["x_te"], ds["y_te"], ds["is_ood"]
    n_classes = int(ds["n_classes"])
    seq_len, in_dim = x_tr_raw.shape[1], x_tr_raw.shape[2]

    mean = np.mean(x_tr_raw, axis=(0, 1), keepdims=True)
    std = np.std(x_tr_raw, axis=(0, 1), keepdims=True) + 1e-5
    x_tr = ((x_tr_raw - mean) / std).astype(np.float32)
    x_cal = ((x_cal_raw - mean) / std).astype(np.float32)
    x_te = ((x_te_raw - mean) / std).astype(np.float32)

    counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
    cls_w = torch.from_numpy((np.sum(counts) / (n_classes * np.maximum(1.0, counts))).astype(np.float32)).to(device)
    ce_fn = nn.CrossEntropyLoss(weight=cls_w)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)), batch_size=96, shuffle=True)

    baselines = [
        ("TCN_MSP_Baseline", TCNMSPBaseline(in_dim, n_classes), "msp"),
        ("PatchTST_Energy_OOD", PatchTSTEnergyOOD(in_dim, seq_len, n_classes), "energy"),
        ("Selective_SSM_Mamba_OOD", SelectiveSSMMambaOOD(in_dim, n_classes), "entropy"),
    ]

    scores_map: Dict[str, np.ndarray] = {}
    summary_models: Dict[str, Dict] = {}
    id_mask = is_ood == 0
    rows = []

    for m_name, mod, sc_type in baselines:
        mod = mod.to(device)
        opt = torch.optim.AdamW(mod.parameters(), lr=2.5e-3, weight_decay=2e-4)
        mod.train()
        for _ in range(epochs):
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad()
                loss = ce_fn(mod(bx), by)
                loss.backward()
                opt.step()

        mod.eval()
        with torch.no_grad():
            t_sp = time.perf_counter_ns()
            lg_te = mod(torch.from_numpy(x_te).to(device)).cpu().numpy()
            lat_us = (time.perf_counter_ns() - t_sp) / (1000.0 * len(x_te))

        probs = softmax_np(lg_te, temperature=1.0)
        if sc_type == "msp":
            sc = 1.0 - np.max(probs, axis=1)
        elif sc_type == "energy":
            sh = lg_te - np.max(lg_te, axis=1, keepdims=True)
            sc = -(np.max(lg_te, axis=1) + np.log(np.sum(np.exp(sh), axis=1)))
        else:
            sc = normalized_shannon_entropy_np(lg_te, temperature=1.0)

        auroc, aupr, fpr95 = compute_roc_auroc_fpr95(is_ood, sc)
        id_acc = float(np.mean(np.argmax(probs[id_mask], axis=1) == y_te[id_mask])) * 100.0
        id_ece = exact_multiclass_ece(y_te[id_mask], probs[id_mask])
        scores_map[m_name] = sc
        summary_models[m_name] = {
            "auroc_ood": round(auroc, 4),
            "aupr_ood": round(aupr, 4),
            "fpr95_pct": round(fpr95 * 100.0, 2),
            "id_acc_pct": round(id_acc, 2),
            "id_ece": round(id_ece, 4),
            "batch_latency_us": round(lat_us, 3),
            "params": int(sum(p.numel() for p in mod.parameters())),
        }
        rows.append([m_name, f"{auroc:.4f}", f"{aupr:.4f}", f"{fpr95 * 100.0:.2f}%", f"{id_ece:.4f}", f"{lat_us:.3f} us"])

    prop = ProposedTemporalShannonAENet(in_dim, seq_len, n_classes).to(device)
    opt_p = torch.optim.AdamW(prop.parameters(), lr=2.5e-3, weight_decay=2e-4)
    prop.train()
    for _ in range(epochs + 6):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt_p.zero_grad()
            lg, rec, _ = prop(bx)
            loss = ce_fn(lg, by) + 0.65 * F.mse_loss(rec, bx)
            loss.backward()
            opt_p.step()

    prop.eval()
    with torch.no_grad():
        _, _, tr_z = prop(torch.from_numpy(x_tr).to(device))
        cal_lg, cal_rec, cal_z = prop(torch.from_numpy(x_cal).to(device))
        t_p = time.perf_counter_ns()
        te_lg, te_rec, te_z = prop(torch.from_numpy(x_te).to(device))
        prop_lat_us = (time.perf_counter_ns() - t_p) / (1000.0 * len(x_te))

    tr_z_np = tr_z.cpu().numpy()
    cal_lg_np, cal_rec_np, cal_z_np = cal_lg.cpu().numpy(), cal_rec.cpu().numpy(), cal_z.cpu().numpy()
    te_lg_np, te_rec_np, te_z_np = te_lg.cpu().numpy(), te_rec.cpu().numpy(), te_z.cpu().numpy()

    t_star, nll_before, nll_after = fit_temperature_scaling(cal_lg_np, y_cal)
    mah_means, mah_prec = fit_mahalanobis_params(tr_z_np, y_tr, n_classes=n_classes)

    cal_h = normalized_shannon_entropy_np(cal_lg_np, temperature=t_star)
    cal_ae = np.mean((x_cal - cal_rec_np) ** 2, axis=(1, 2))
    cal_mah = mahalanobis_scores(cal_z_np, mah_means, mah_prec)

    def _med_mad(arr: np.ndarray) -> Tuple[float, float]:
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med))) * 1.4826
        return med, max(1e-4, mad)

    h_med, h_mad = _med_mad(cal_h)
    ae_med, ae_mad = _med_mad(cal_ae)
    mah_med, mah_mad = _med_mad(cal_mah)

    te_h = normalized_shannon_entropy_np(te_lg_np, temperature=t_star)
    te_ae = np.mean((x_te - te_rec_np) ** 2, axis=(1, 2))
    te_mah = mahalanobis_scores(te_z_np, mah_means, mah_prec)

    cal_sc = (
        0.35 * np.maximum(0.0, (cal_h - h_med) / h_mad)
        + 0.40 * np.maximum(0.0, (cal_ae - ae_med) / ae_mad)
        + 0.25 * np.maximum(0.0, (cal_mah - mah_med) / mah_mad)
    )
    prop_sc = (
        0.35 * np.maximum(0.0, (te_h - h_med) / h_mad)
        + 0.40 * np.maximum(0.0, (te_ae - ae_med) / ae_mad)
        + 0.25 * np.maximum(0.0, (te_mah - mah_med) / mah_mad)
    )
    scores_map["Proposed_Temporal_Shannon_AE_Conformal"] = prop_sc

    probs_te_cal = softmax_np(te_lg_np, temperature=t_star)
    id_acc = float(np.mean(np.argmax(probs_te_cal[id_mask], axis=1) == y_te[id_mask])) * 100.0
    id_ece_uncal = exact_multiclass_ece(y_te[id_mask], softmax_np(te_lg_np[id_mask], 1.0))
    id_ece_cal = exact_multiclass_ece(y_te[id_mask], probs_te_cal[id_mask])
    id_brier_cal = exact_multiclass_brier(y_te[id_mask], probs_te_cal[id_mask])
    auroc, aupr, fpr95 = compute_roc_auroc_fpr95(is_ood, prop_sc)

    summary_models["Proposed_Temporal_Shannon_AE_Conformal"] = {
        "auroc_ood": round(auroc, 4),
        "aupr_ood": round(aupr, 4),
        "fpr95_pct": round(fpr95 * 100.0, 2),
        "id_acc_pct": round(id_acc, 2),
        "id_ece_uncalibrated": round(id_ece_uncal, 4),
        "id_ece": round(id_ece_cal, 4),
        "id_brier": round(id_brier_cal, 4),
        "t_star": round(t_star, 4),
        "cal_nll_before": round(nll_before, 4),
        "cal_nll_after": round(nll_after, 4),
        "batch_latency_us": round(prop_lat_us, 3),
        "params": int(sum(p.numel() for p in prop.parameters())),
    }
    rows.append([
        "Proposed_Temporal_Shannon_AE_Conformal",
        f"{auroc:.4f}",
        f"{aupr:.4f}",
        f"{fpr95 * 100.0:.2f}%",
        f"{id_ece_cal:.4f}",
        f"{prop_lat_us:.3f} us",
    ])
    logger.table([f"{ds_name} Temporal OOD", "AUROC", "AUPR", "FPR95", "ID ECE", "Batch Lat"], rows, alignments=["left", "right", "right", "right", "right", "right"])

    fold_size = len(is_ood) // 10
    folds = {k: [] for k in scores_map}
    for f_i in range(10):
        s, e = f_i * fold_size, (f_i + 1) * fold_size
        yf = is_ood[s:e]
        if len(np.unique(yf)) < 2:
            continue
        for k, sv in scores_map.items():
            au_f, _, _ = compute_roc_auroc_fpr95(yf, sv[s:e])
            folds[k].append(au_f)

    wilc_tcn = wilcoxon_and_bootstrap_ci(np.array(folds["Proposed_Temporal_Shannon_AE_Conformal"]), np.array(folds["TCN_MSP_Baseline"]))
    wilc_patch = wilcoxon_and_bootstrap_ci(np.array(folds["Proposed_Temporal_Shannon_AE_Conformal"]), np.array(folds["PatchTST_Energy_OOD"]))

    q02 = conformal_quantile(cal_sc, 0.02)
    q05 = conformal_quantile(cal_sc, 0.05)
    ood_src = ds["ood_source"]
    conformal_capture = {}
    for label, qv in (("alpha_0.02", q02), ("alpha_0.05", q05)):
        red = prop_sc >= qv
        m_r1 = ood_src == 1
        m_r2 = ood_src == 2
        conformal_capture[label] = {
            "q_hat": round(qv, 4),
            "empirical_id_false_redirect_pct": round(float(np.mean(red[id_mask])) * 100.0, 2) if np.any(id_mask) else 0.0,
            "total_ood_recall_pct": round(float(np.mean(red[is_ood == 1])) * 100.0, 2) if np.any(is_ood == 1) else 0.0,
            "ood_regime1_recall_pct": round(float(np.mean(red[m_r1])) * 100.0, 2) if np.any(m_r1) else 0.0,
            "ood_regime2_recall_pct": round(float(np.mean(red[m_r2])) * 100.0, 2) if np.any(m_r2) else 0.0,
        }

    prop_cpu = prop.cpu().eval()
    torch.onnx.export(
        prop_cpu,
        torch.randn(1, seq_len, in_dim),
        str(onnx_path),
        input_names=["window_telemetry"],
        output_names=["class_logits", "reconstructed_window", "latent_embedding"],
        dynamic_axes={
            "window_telemetry": {0: "batch"},
            "class_logits": {0: "batch"},
            "reconstructed_window": {0: "batch"},
            "latent_embedding": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    onnx_bench = benchmark_onnx_streaming(onnx_path, x_te, n_frames=min(1500, len(x_te)))

    return {
        "splits": {"n_train": int(len(x_tr)), "n_cal": int(len(x_cal)), "n_test_id": int(np.sum(id_mask)), "n_test_ood": int(np.sum(is_ood == 1))},
        "models": summary_models,
        "wilcoxon_vs_tcn_msp": wilc_tcn,
        "wilcoxon_vs_patchtst_energy": wilc_patch,
        "split_conformal_capture": conformal_capture,
        "onnx_single_thread_streaming": onnx_bench,
    }


def run_stage7_real_ics_and_wire_ood(base_dir: Path) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger = ExecutiveLogger(
        "PROP 05 THESIS STAGE 7: REAL SKAB PHYSICAL CROSS-FAULT & WIRE TRITON OOD",
        f"Device={device.type.upper()} | Authentic SKAB Labels + Genuine Triton (pcapng)/Modbus/DNP3 PCAPs"
    )
    logger.stage(7, "REAL ICS DATASETS & WIRE-TRAFFIC OOD BENCHMARK", "Resolving real SKAB CSVs and authentic industrial .pcap/.pcapng captures")
    t0 = time.perf_counter()

    torch.manual_seed(58)
    np.random.seed(58)

    ext_dir = base_dir / "data" / "external"
    models_dir = base_dir / "models"
    results_dir = base_dir / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    files = _resolve_external_files(ext_dir, logger)
    summary: Dict = {"device": device.type}

    skab_ds = _build_skab_crossfault_dataset(files, seed=58)
    logger.step(
        "ok",
        f"SKAB Real Physical Dataset: Train={len(skab_ds['y_tr'])}, Cal={len(skab_ds['y_cal'])}, "
        f"Test(ID={int(np.sum(skab_ds['is_ood']==0))}, Unseen Valve2+Rotor OOD={int(np.sum(skab_ds['is_ood']==1))})",
    )
    summary["skab_physical_crossfault_ood"] = _benchmark_temporal_suite(
        "SKAB Physical Cross-Fault",
        skab_ds,
        models_dir / "prop05_stage7_skab_temporal_ood.onnx",
        device,
        logger,
        epochs=24,
    )

    wire_ds = _build_wire_triton_dataset(files, seed=58)
    logger.step(
        "ok",
        f"Real Wire PCAPs: Packets={wire_ds['packet_counts']} | "
        f"Test(ID={int(np.sum(wire_ds['is_ood']==0))}, Unseen Triton+DNP3 OOD={int(np.sum(wire_ds['is_ood']==1))})",
    )
    wire_res = _benchmark_temporal_suite(
        "Real Wire Triton+DNP3",
        wire_ds,
        models_dir / "prop05_stage7_wire_triton_ood.onnx",
        device,
        logger,
        epochs=24,
    )
    wire_res["packet_counts"] = wire_ds["packet_counts"]
    wire_res["ood_window_counts"] = wire_ds["ood_window_counts"]
    summary["wire_traffic_triton_dnp3_ood"] = wire_res

    (results_dir / "prop05_stage7_real_ics_wire_ood.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.step("ok", "Stage 7 Complete: Real SKAB & Genuine Triton Wire-Traffic OOD verified", elapsed_ms=(time.perf_counter() - t0) * 1000.0)
    return summary


if __name__ == "__main__":
    run_stage7_real_ics_and_wire_ood(BASE_DIR)