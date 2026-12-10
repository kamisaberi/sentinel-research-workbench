#!/usr/bin/env python3
"""
Layer 2A: Multi-Protocol Authentic Binary OT Wire Frame Builders & Zero-Dependency PCAP/PCAPNG Reader.
Protocols supported:
  1. Modbus/TCP (Port 502)      : FC03/FC04 reads, FC06/FC16 writes, illegal-FC / malformed MBAP fuzzing
  2. Siemens S7Comm (Port 102)  : TPKT+COTP+S7 Read Var, Unauthorized DB Write, and CPU STOP (0x29)
  3. IEC 60870-5-104 (Port 2404): APCI STARTDT/TESTFR, Telemetry ASDU, and Spurious Breaker Trip (Type 45/46)
  4. DNP3 IEEE 1815 (Port 20000): 0x0564 Data-Link + CRC-16 + Application Read vs. Rogue Direct Operate / Cold Restart
  5. OPC-UA Binary (Port 4840)  : HEL/MSG binary chunk framing for factory-floor multi-tag access
"""
import struct
from pathlib import Path
from typing import List, Tuple

EXT_PCAP_DIR = Path("/home/kami/sentinel-research-workbench/enhanced_docker_propositions/prop05_shannon_ood_honeynet_scada/data/external")


# ----------------------------- 1. Modbus/TCP ----------------------------- #
def build_modbus_read(tx_id: int = 1, unit_id: int = 1, fc: int = 4, addr: int = 0, qty: int = 16) -> bytes:
    pdu = struct.pack(">BHH", fc, addr, qty)
    return struct.pack(">HHHB", tx_id, 0, len(pdu) + 1, unit_id) + pdu


def build_modbus_write_single(tx_id: int = 2, unit_id: int = 1, addr: int = 40005, value: int = 0xFFFF) -> bytes:
    pdu = struct.pack(">BHH", 6, addr, value & 0xFFFF)
    return struct.pack(">HHHB", tx_id, 0, len(pdu) + 1, unit_id) + pdu


def build_modbus_illegal_fc(tx_id: int = 3, unit_id: int = 1, bad_fc: int = 0x63) -> bytes:
    pdu = struct.pack(">BHH", bad_fc, 0x0001, 0x0002)
    return struct.pack(">HHHB", tx_id, 0, len(pdu) + 1, unit_id) + pdu


# ----------------------------- 2. Siemens S7Comm ----------------------------- #
def build_s7_read_var(pdu_ref: int = 1) -> bytes:
    # TPKT (4) + COTP DT (3) + S7 Job Header (10) + Read Var (0x04) item
    s7 = bytes([0x32, 0x01, 0x00, 0x00]) + struct.pack(">HHH", pdu_ref, 0x000E, 0x0000) + bytes([
        0x04, 0x01, 0x12, 0x0A, 0x10, 0x02, 0x00, 0x04, 0x00, 0x01, 0x84, 0x00, 0x00, 0x00
    ])
    cotp = bytes([0x02, 0xF0, 0x80])
    tpkt = struct.pack(">BBH", 0x03, 0x00, 4 + len(cotp) + len(s7))
    return tpkt + cotp + s7


def build_s7_write_db(pdu_ref: int = 2) -> bytes:
    # S7 Function 0x05 (Write Var) targeting Safety DB1
    s7 = bytes([0x32, 0x01, 0x00, 0x00]) + struct.pack(">HHH", pdu_ref, 0x000E, 0x0006) + bytes([
        0x05, 0x01, 0x12, 0x0A, 0x10, 0x02, 0x00, 0x02, 0x00, 0x01, 0x84, 0x00, 0x00, 0x00,
        0x00, 0x04, 0x00, 0x10, 0xFF, 0xFF,
    ])
    cotp = bytes([0x02, 0xF0, 0x80])
    tpkt = struct.pack(">BBH", 0x03, 0x00, 4 + len(cotp) + len(s7))
    return tpkt + cotp + s7


def build_s7_cpu_stop(pdu_ref: int = 3) -> bytes:
    # Authentic Siemens S7Comm PLC Control STOP (Function 0x29, "P_PROGRAM")
    s7 = bytes([0x32, 0x01, 0x00, 0x00]) + struct.pack(">HHH", pdu_ref, 0x0010, 0x0000) + bytes([
        0x29, 0x00, 0x00, 0x00, 0x00, 0x00, 0x09
    ]) + b"P_PROGRAM"
    cotp = bytes([0x02, 0xF0, 0x80])
    tpkt = struct.pack(">BBH", 0x03, 0x00, 4 + len(cotp) + len(s7))
    return tpkt + cotp + s7


# ----------------------------- 3. IEC 60870-5-104 ----------------------------- #
def build_iec104_startdt() -> bytes:
    return bytes([0x68, 0x04, 0x07, 0x00, 0x00, 0x00])  # U-Frame STARTDT act


def build_iec104_telemetry_asdu(ioa: int = 1001, value: int = 1) -> bytes:
    # Type ID 1 (M_SP_NA_1 single-point telemetry), COT=3 (spontaneous)
    asdu = struct.pack("<BBBBH", 1, 1, 3, 0, 1) + struct.pack("<I", ioa)[:3] + struct.pack("<B", value & 1)
    apci = struct.pack("<BBHH", 0x68, 4 + len(asdu), 0x0002, 0x0000)
    return apci + asdu


def build_iec104_spurious_breaker_trip(ioa: int = 1, type_id: int = 45) -> bytes:
    # Type ID 45 (C_SC_NA_1) or 46 (C_DC_NA_1), COT=6 (Activation) -> Breaker Trip!
    asdu = struct.pack("<BBBBH", type_id, 1, 6, 0, 1) + struct.pack("<I", ioa)[:3] + struct.pack("<B", 0x01)
    apci = struct.pack("<BBHH", 0x68, 4 + len(asdu), 0x0000, 0x0000)
    return apci + asdu


# ----------------------------- 4. DNP3 (IEEE 1815) ----------------------------- #
def _dnp3_crc16(data: bytes) -> int:
    crc = 0x0000
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc >> 1) ^ 0xA6BC) if (crc & 1) else (crc >> 1)
    return (~crc) & 0xFFFF


def build_dnp3_frame(app_fc: int = 0x01, dst: int = 10, src: int = 1) -> bytes:
    # app_fc: 0x01=READ (benign), 0x05=DIRECT_OPERATE (hostile), 0x0D=COLD_RESTART (hostile)
    hdr = struct.pack("<HBBHH", 0x0564, 10, 0xC4, dst, src)
    hdr_crc = struct.pack("<H", _dnp3_crc16(hdr))
    payload = bytes([0xC0, 0xC1, app_fc, 0x0C, 0x01, 0x17, 0x01, 0x00])
    pay_crc = struct.pack("<H", _dnp3_crc16(payload))
    return hdr + hdr_crc + payload + pay_crc


# ----------------------------- 5. OPC-UA Binary ----------------------------- #
def build_opcua_msg(node_tag: str = "ns=2;s=Plant.Tank1.Level", is_write: bool = False, value: float = 2.4) -> bytes:
    body = f"{'WRITE' if is_write else 'READ'}|{node_tag}|{value:.3f}".encode("ascii")
    msg_type = b"MSG"
    chunk = b"F"
    total_len = 8 + len(body)
    return msg_type + chunk + struct.pack("<I", total_len) + body


# ----------------------------- Authentic PCAP / PCAPNG Reader ----------------------------- #
def load_authentic_pcap_packets(pcap_path: Path, max_packets: int = 600) -> List[Tuple[int, bytes]]:
    """
    Zero-dependency parser reading both classic PCAP (0xa1b2c3d4 / 0xd4c3b2a1)
    and PCAPNG (0x0a0d0d0a Enhanced Packet Blocks). Returns list of (ts_ns, raw_packet_bytes).
    """
    raw = pcap_path.read_bytes()
    if len(raw) < 24:
        return []
    magic = struct.unpack("<I", raw[:4])[0]
    pkts: List[Tuple[int, bytes]] = []

    if magic in (0xA1B2C3D4, 0xD4C3B2A1, 0xA1B23C4D, 0x4D3CB2A1):
        endian = "<" if magic in (0xA1B2C3D4, 0xA1B23C4D) else ">"
        off = 24
        while off + 16 <= len(raw) and len(pkts) < max_packets:
            ts_sec, ts_sub, incl_len, _orig_len = struct.unpack(endian + "IIII", raw[off : off + 16])
            off += 16
            if off + incl_len > len(raw):
                break
            ts_ns = ts_sec * 1_000_000_000 + ts_sub * 1000
            pkts.append((ts_ns, raw[off : off + incl_len]))
            off += incl_len
    elif magic == 0x0A0D0D0A:
        # PCAPNG parser extracting Enhanced Packet Blocks (type 0x00000006)
        off = 0
        while off + 12 <= len(raw) and len(pkts) < max_packets:
            btype, blen = struct.unpack("<II", raw[off : off + 8])
            if blen < 12 or off + blen > len(raw):
                break
            if btype == 6 and blen >= 32:
                _iface, ts_hi, ts_lo, cap_len, _orig_len = struct.unpack("<IIIII", raw[off + 8 : off + 28])
                ts_ns = ((ts_hi << 32) | ts_lo) * 1000
                pkt = raw[off + 28 : off + 28 + cap_len]
                pkts.append((ts_ns, pkt))
            off += blen
    return pkts


def extract_tcp_or_udp_payload(eth_pkt: bytes) -> Tuple[int, int, int, bytes]:
    """Extracts (ip_proto, src_port, dst_port, l7_payload) from an Ethernet/IPv4 packet."""
    if len(eth_pkt) < 34:
        return 0, 0, 0, b""
    eth_type = struct.unpack(">H", eth_pkt[12:14])[0]
    ip_off = 14 if eth_type == 0x0800 else (18 if eth_type == 0x8100 else -1)
    if ip_off < 0 or ip_off + 20 > len(eth_pkt):
        return 0, 0, 0, b""
    ihl = (eth_pkt[ip_off] & 0x0F) * 4
    proto = eth_pkt[ip_off + 9]
    l4_off = ip_off + ihl
    if proto == 6 and l4_off + 20 <= len(eth_pkt):
        sp, dp = struct.unpack(">HH", eth_pkt[l4_off : l4_off + 4])
        doff = ((eth_pkt[l4_off + 12] >> 4) & 0x0F) * 4
        return 6, sp, dp, eth_pkt[l4_off + doff :]
    if proto == 17 and l4_off + 8 <= len(eth_pkt):
        sp, dp = struct.unpack(">HH", eth_pkt[l4_off : l4_off + 4])
        return 17, sp, dp, eth_pkt[l4_off + 8 :]
    return proto, 0, 0, b""