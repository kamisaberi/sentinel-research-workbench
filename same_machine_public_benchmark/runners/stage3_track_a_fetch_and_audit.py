#!/usr/bin/env python3
"""
Track A Stage 3: Fetch, Extract, Synthesize Stateful Semantic-Physics PCAP, and Audit All Track A Corpora.
Corpora under `data/track_a_pcaps/`:
  1. 4SICS-GeekLounge-151020.pcap (115 MB, Netresec physical Siemens/DirectLogic/Phoenix PLC rack)
  2. ELECTRON IEC-104 (Zenodo 7108614: c_ci_na_1 & mitm_drop .7z archives unpacked via 7z)
  3. Cached authentic captures (triton_malware_exec.pcap, dnp3_pipe.pcap, modbus.pcap, ModbusTCP.pcap)
  4. Deterministic stateful-TCP `semantic_physics_suite.pcap` + ground-truth packet labels JSON
"""
import hashlib
import json
import socket
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict, List
import requests

ROOT = Path(__file__).resolve().parent.parent
IQS_ROOT = Path("/home/kami/sentinel-research-workbench/industrial_qualification_suite")
if str(IQS_ROOT) not in sys.path:
    sys.path.insert(0, str(IQS_ROOT))

from protocols.ot_protocol_fabric import (
    build_dnp3_frame,
    build_iec104_spurious_breaker_trip,
    build_iec104_startdt,
    build_iec104_telemetry_asdu,
    build_modbus_illegal_fc,
    build_modbus_read,
    build_modbus_write_single,
    build_s7_cpu_stop,
    build_s7_read_var,
    build_s7_write_db,
    load_authentic_pcap_packets,
)

DATA_A = ROOT / "data" / "track_a_pcaps"
RES_DIR = ROOT / "results"
EXT_PROP05 = Path("/home/kami/sentinel-research-workbench/enhanced_docker_propositions/prop05_shannon_ood_honeynet_scada/data/external")

NETRESEC_4SICS_URL = "https://share.netresec.com/s/xYj2qCNbsLEAd6M/download/4SICS-GeekLounge-151020.pcap"
ZENODO_IEC104_BASE = "https://zenodo.org/api/records/7108614/files"
ELECTRON_ARCHIVES = [
    "20200426_UOWM_IEC104_Dataset_c_ci_na_1.7z",
    "20200608_UOWM_IEC104_Dataset_mitm_drop.7z",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, min_bytes: int = 1024) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        head = dest.read_bytes()[:64].lower()
        if b"<html" not in head and b"<!doctype" not in head:
            print(f"  [CACHED] {dest.name} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")
            return dest

    print(f"  [FETCH ] {url} -> {dest.name}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=180, allow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    done += len(chunk)
                    if total > 0:
                        pct = 100.0 * done / total
                        print(f"\r           {done / (1024 * 1024):6.2f} / {total / (1024 * 1024):6.2f} MB ({pct:5.1f}%)", end="", flush=True)
        if total > 0:
            print()

    head = tmp.read_bytes()[:64].lower()
    if b"<html" in head or b"<!doctype" in head or tmp.stat().st_size < min_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Invalid response downloading {url}")
    tmp.replace(dest)
    return dest


def _ip_checksum(hdr: bytes) -> int:
    if len(hdr) % 2 == 1:
        hdr += b"\x00"
    s = sum(struct.unpack("!%dH" % (len(hdr) // 2), hdr))
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    return (~s) & 0xFFFF


def _build_eth_ipv4_tcp(src_ip: str, dst_ip: str, sp: int, dp: int, seq: int, ack: int, flags: int, payload: bytes, src_mac: bytes, dst_mac: bytes) -> bytes:
    eth = dst_mac + src_mac + struct.pack(">H", 0x0800)
    tot_len = 20 + 20 + len(payload)
    ip_no_csum = struct.pack(
        "!BBHHHBBH4s4s",
        0x45, 0x00, tot_len, 0x1234, 0x4000, 64, 6, 0,
        socket.inet_aton(src_ip), socket.inet_aton(dst_ip),
    )
    ip_hdr = ip_no_csum[:10] + struct.pack("!H", _ip_checksum(ip_no_csum)) + ip_no_csum[12:]

    tcp_no_csum = struct.pack("!HHIIBBHHH", sp, dp, seq & 0xFFFFFFFF, ack & 0xFFFFFFFF, 0x50, flags, 65535, 0, 0)
    pseudo = struct.pack("!4s4sBBH", socket.inet_aton(src_ip), socket.inet_aton(dst_ip), 0, 6, 20 + len(payload))
    tcp_csum = _ip_checksum(pseudo + tcp_no_csum + payload)
    tcp_hdr = tcp_no_csum[:16] + struct.pack("!H", tcp_csum) + tcp_no_csum[18:]
    return eth + ip_hdr + tcp_hdr + payload


def generate_stateful_semantic_pcap(out_pcap: Path, out_labels: Path) -> Dict:
    """
    Creates a stateful Ethernet/IPv4/TCP PCAP with full 3-way TCP handshakes (SYN/SYN-ACK/ACK)
    so Suricata 8.0.3 and Zeek activate full L7 stream reassembly across Modbus, S7, IEC-104, and DNP3.
    Categories:
      - benign (label=0)
      - attack_malformed (label=1, category='malformed_or_illegal_fc')
      - attack_semantic_physics (label=1, category='rfc_compliant_unsafe_physics')
    """
    out_pcap.parent.mkdir(parents=True, exist_ok=True)
    mac_cli = b"\x02\x00\x00\x00\x01\x01"
    mac_plc = b"\x02\x00\x00\x00\x02\x02"
    cli_ip, plc_ip = "10.10.1.50", "10.10.2.10"

    packets: List[bytes] = []
    labels: List[Dict] = []
    ts_sec = 1765580000
    ts_usec = 0

    def _add_pkt(raw_eth: bytes, lbl: int, proto: str, cat: str, desc: str):
        nonlocal ts_sec, ts_usec
        idx = len(packets)
        packets.append(raw_eth)
        labels.append({"pkt_idx": idx, "label": lbl, "protocol": proto, "category": cat, "desc": desc})
        ts_usec += 1500
        if ts_usec >= 1_000_000:
            ts_sec += 1
            ts_usec -= 1_000_000

    flows = [
        ("modbus", 502, 41001, [
            (0, "benign", "Modbus FC04 Read Input Registers", build_modbus_read(1, 1, 4, 0, 16)),
            (0, "benign", "Modbus FC03 Read Holding Registers", build_modbus_read(2, 1, 3, 100, 8)),
            (1, "malformed_or_illegal_fc", "Modbus Illegal Function Code 0x63", build_modbus_illegal_fc(3, 1, 0x63)),
            (1, "rfc_compliant_unsafe_physics", "Modbus Valid-Syntax FC06 Write 0xFFFF to Safety Reg 40005", build_modbus_write_single(4, 1, 40005, 0xFFFF)),
            (1, "rfc_compliant_unsafe_physics", "Modbus Valid-Syntax FC06 Write 0xFF00 to Pressure Valve 40012", build_modbus_write_single(5, 1, 40012, 0xFF00)),
        ] * 20),
        ("s7comm", 102, 42001, [
            (0, "benign", "S7Comm Read Var Telemetry", build_s7_read_var(1)),
            (1, "rfc_compliant_unsafe_physics", "S7Comm Valid-Syntax Write Safety DB1", build_s7_write_db(2)),
            (1, "rfc_compliant_unsafe_physics", "S7Comm Valid-Syntax CPU STOP (0x29 P_PROGRAM)", build_s7_cpu_stop(3)),
        ] * 20),
        ("iec104", 2404, 43001, [
            (0, "benign", "IEC-104 STARTDT Activation", build_iec104_startdt()),
            (0, "benign", "IEC-104 M_SP_NA_1 Single-Point Telemetry", build_iec104_telemetry_asdu(1001, 1)),
            (1, "rfc_compliant_unsafe_physics", "IEC-104 Valid-Syntax Spurious Breaker Trip (Type 45)", build_iec104_spurious_breaker_trip(1, 45)),
        ] * 20),
        ("dnp3", 20000, 44001, [
            (0, "benign", "DNP3 Application Read", build_dnp3_frame(0x01, 10, 1)),
            (1, "malformed_or_illegal_fc", "DNP3 Cold Restart (0x0D)", build_dnp3_frame(0x0D, 10, 1)),
            (1, "rfc_compliant_unsafe_physics", "DNP3 Direct Operate Relay Trip (0x05)", build_dnp3_frame(0x05, 10, 1)),
        ] * 20),
    ]

    for proto, dport, sport, items in flows:
        c_seq, s_seq = 1000, 5000
        # Full 3-way TCP handshake
        _add_pkt(_build_eth_ipv4_tcp(cli_ip, plc_ip, sport, dport, c_seq, 0, 0x02, b"", mac_cli, mac_plc), 0, proto, "tcp_handshake", "SYN")
        c_seq += 1
        _add_pkt(_build_eth_ipv4_tcp(plc_ip, cli_ip, dport, sport, s_seq, c_seq, 0x12, b"", mac_plc, mac_cli), 0, proto, "tcp_handshake", "SYN-ACK")
        s_seq += 1
        _add_pkt(_build_eth_ipv4_tcp(cli_ip, plc_ip, sport, dport, c_seq, s_seq, 0x10, b"", mac_cli, mac_plc), 0, proto, "tcp_handshake", "ACK")

        for lbl, cat, desc, l7 in items:
            _add_pkt(_build_eth_ipv4_tcp(cli_ip, plc_ip, sport, dport, c_seq, s_seq, 0x18, l7, mac_cli, mac_plc), lbl, proto, cat, desc)
            c_seq += len(l7)

    with open(out_pcap, "wb") as f:
        f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        t_s, t_u = 1765580000, 0
        for pkt in packets:
            f.write(struct.pack("<IIII", t_s, t_u, len(pkt), len(pkt)))
            f.write(pkt)
            t_u += 1500
            if t_u >= 1_000_000:
                t_s += 1
                t_u -= 1_000_000

    out_labels.write_text(json.dumps(labels, indent=2), encoding="utf-8")
    return {
        "file": out_pcap.name,
        "total_packets": len(packets),
        "benign_packets": sum(1 for x in labels if x["label"] == 0),
        "malformed_attacks": sum(1 for x in labels if x["category"] == "malformed_or_illegal_fc"),
        "semantic_physics_attacks": sum(1 for x in labels if x["category"] == "rfc_compliant_unsafe_physics"),
        "sha256": sha256_file(out_pcap),
    }


def main():
    print("=" * 88)
    print(" TRACK A STAGE 3: FETCH, UNPACK, SYNTHESIZE & AUDIT WIRE OT CORPORA")
    print("=" * 88)
    DATA_A.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    audit: Dict = {}

    # 1. 4SICS Geek Lounge
    print("[1/4] 4SICS Geek Lounge Physical ICS Lab Capture (115 MB)...")
    p_4sics = download_file(NETRESEC_4SICS_URL, DATA_A / "4sics" / "4SICS-GeekLounge-151020.pcap", min_bytes=50_000_000)
    pkts_4sics = load_authentic_pcap_packets(p_4sics, max_packets=500_000)
    audit["4sics"] = {
        "file": p_4sics.name,
        "mb": round(p_4sics.stat().st_size / (1024 * 1024), 2),
        "packets_audited": len(pkts_4sics),
        "sha256": sha256_file(p_4sics),
    }
    print(f"    -> {p_4sics.name} | {audit['4sics']['mb']} MB | {len(pkts_4sics)} packets")

    # 2. ELECTRON IEC-104 (Zenodo 7108614)
    print("[2/4] ELECTRON / ITHACA IEC-104 Substation Attacks (Zenodo 7108614)...")
    elec_dir = DATA_A / "electron_iec104"
    audit["electron_iec104"] = []
    for arc_name in ELECTRON_ARCHIVES:
        arc_path = download_file(f"{ZENODO_IEC104_BASE}/{arc_name}/content", elec_dir / arc_name, min_bytes=10_000_000)
        unpacked_dir = elec_dir / arc_path.stem
        if not unpacked_dir.exists() or not any(unpacked_dir.rglob("*")):
            unpacked_dir.mkdir(parents=True, exist_ok=True)
            print(f"  [UNPACK] 7z x {arc_name} -> {unpacked_dir.name}/")
            subprocess.run(["7z", "x", "-y", f"-o{unpacked_dir}", str(arc_path)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
        files_found = sorted(
            {"file": str(p.relative_to(unpacked_dir)), "mb": round(p.stat().st_size / (1024 * 1024), 2)}
            for p in unpacked_dir.rglob("*") if p.is_file()
        )
        audit["electron_iec104"].append({"archive": arc_name, "sha256": sha256_file(arc_path), "contents": files_found[:20]})
        print(f"    -> {arc_name}: {len(files_found)} unpacked files: {[x['file'] for x in files_found[:6]]}")

    # 3. Cached Local Authentic Captures
    print("[3/4] Indexing Cached Local Hardware Captures (TRITON, DNP3, Modbus)...")
    cached_dir = DATA_A / "cached_ics"
    cached_dir.mkdir(parents=True, exist_ok=True)
    audit["cached_ics"] = []
    for fn in ("triton_malware_exec.pcap", "dnp3_pipe.pcap", "modbus.pcap", "ModbusTCP.pcap"):
        src = EXT_PROP05 / fn
        if src.exists():
            dst = cached_dir / fn
            if not dst.exists():
                dst.symlink_to(src)
            pkts = load_authentic_pcap_packets(dst, max_packets=200_000)
            audit["cached_ics"].append({"file": fn, "mb": round(src.stat().st_size / (1024 * 1024), 2), "packets": len(pkts)})
            print(f"    -> {fn:24s} | {len(pkts):6d} packets")

    # 4. Stateful Semantic-Physics PCAP
    print("[4/4] Generating Stateful-TCP Semantic-Physics PCAP Suite...")
    sem_pcap = DATA_A / "semantic_physics" / "semantic_physics_suite.pcap"
    sem_lbl = DATA_A / "semantic_physics" / "semantic_physics_labels.json"
    audit["semantic_physics"] = generate_stateful_semantic_pcap(sem_pcap, sem_lbl)
    print(f"    -> {audit['semantic_physics']}")

    out_audit = RES_DIR / "stage3_track_a_corpus_audit.json"
    out_audit.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("-" * 88)
    print(f"  [PASS] Track A Corpus Audit Saved -> {out_audit}")


if __name__ == "__main__":
    main()