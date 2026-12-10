#!/usr/bin/env python3
"""
Layer 2B: Live Wireshark-Openable `.pcap` Capture Recorder & Immutable Blackbox Sentinel `.slab` Vault Writer.
"""
import hashlib
import socket
import struct
import time
from pathlib import Path
from typing import List
import numpy as np


def _ipv4_checksum(hdr: bytes) -> int:
    if len(hdr) % 2 == 1:
        hdr += b"\x00"
    s = sum(struct.unpack(f">{len(hdr)//2}H", hdr))
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    return (~s) & 0xFFFF


class LivePcapRecorder:
    """Writes genuine Ethernet/IPv4/TCP packets into a standard Wireshark-openable `.pcap` file."""
    def __init__(self, pcap_path: Path):
        self.pcap_path = pcap_path
        self.pcap_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = open(self.pcap_path, "wb")
        # Classic PCAP global header (DLT_EN10MB = 1)
        self._fp.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        self.packet_count = 0
        self._seq = 1000

    def record_tcp_payload(
        self, payload: bytes, src_ip: str = "10.240.178.10", dst_ip: str = "10.240.178.40",
        src_port: int = 44500, dst_port: int = 502
    ):
        eth = b"\x02\x42\x0a\xf0\xb2\x28\x02\x42\x0a\xf0\xb2\x0a\x08\x00"
        tcp_hdr = struct.pack(
            ">HHIIBBHHH",
            src_port & 0xFFFF, dst_port & 0xFFFF, self._seq & 0xFFFFFFFF, 1,
            0x50, 0x18, 65535, 0, 0,
        )
        self._seq += max(1, len(payload))
        total_len = 20 + len(tcp_hdr) + len(payload)
        ip_no_ck = struct.pack(
            ">BBHHHBBH4s4s",
            0x45, 0, total_len, (self.packet_count + 1) & 0xFFFF, 0x4000, 64, 6, 0,
            socket.inet_aton(src_ip), socket.inet_aton(dst_ip),
        )
        ck = _ipv4_checksum(ip_no_ck)
        ip_hdr = ip_no_ck[:10] + struct.pack(">H", ck) + ip_no_ck[12:]
        frame = eth + ip_hdr + tcp_hdr + payload

        now_ns = time.time_ns()
        sec, usec = divmod(now_ns // 1000, 1_000_000)
        self._fp.write(struct.pack("<IIII", sec, usec, len(frame), len(frame)))
        self._fp.write(frame)
        self.packet_count += 1

    def close(self) -> dict:
        self._fp.close()
        digest = hashlib.sha256(self.pcap_path.read_bytes()).hexdigest()
        return {
            "path": str(self.pcap_path),
            "packets": self.packet_count,
            "bytes": self.pcap_path.stat().st_size,
            "sha256": digest,
        }


class ImmutableSlabVaultWriter:
    """Writes Blackbox Sentinel v2 immutable `.slab` forensic vaults (`0x534C4142`)."""
    def __init__(self, slab_path: Path, n_channels: int = 64):
        self.slab_path = slab_path
        self.n_channels = n_channels
        self._records: List[tuple] = []

    def append(self, features: np.ndarray, label: int, ts_ns: int = None):
        if ts_ns is None:
            ts_ns = time.time_ns()
        vec = np.asarray(features, dtype=np.float32).reshape(-1)
        if len(vec) < self.n_channels:
            vec = np.pad(vec, (0, self.n_channels - len(vec)))
        else:
            vec = vec[: self.n_channels]
        self._records.append((int(ts_ns), int(label), vec))

    def finalize(self) -> dict:
        self.slab_path.parent.mkdir(parents=True, exist_ok=True)
        n_rec = len(self._records)
        with open(self.slab_path, "wb") as f:
            f.write(struct.pack("<4sIIIIIII", b"SLAB", 2, n_rec, self.n_channels, 1, 1, 1, 0))
            for ts_ns, lbl, vec in self._records:
                f.write(struct.pack("<QII", ts_ns, lbl, self.n_channels * 4))
                f.write(vec.tobytes())
        digest = hashlib.sha256(self.slab_path.read_bytes()).hexdigest()
        return {
            "path": str(self.slab_path),
            "records": n_rec,
            "channels": self.n_channels,
            "bytes": self.slab_path.stat().st_size,
            "sha256": digest,
        }