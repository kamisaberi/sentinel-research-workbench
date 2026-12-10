#!/usr/bin/env python3
"""
Zero-Dependency RFC-Compliant Binary Modbus/TCP Wire Server, Client & Adversarial Fuzzer.
Supports genuine MBAP + PDU framing over live TCP sockets:
  - FC03 (Read Holding Registers: actuator setpoints, signed int16 x100)
  - FC04 (Read Input Registers: 64-channel plant sensor telemetry, signed int16 x100)
  - FC06 (Write Single Register)
  - FC16 (Write Multiple Registers: 8-channel vector actuator write)
  - Malformed / Illegal FC Fuzzing Frames (for Pillar #2 OOD & HoneyNet qualification)
"""
import socket
import struct
import threading
import time
from typing import List, Tuple
import numpy as np

SCALE = 100.0  # Fixed-point industrial register scaling (100 units = 1.00 physical unit)


def encode_f32_to_i16(vals: np.ndarray) -> List[int]:
    clipped = np.clip(np.round(vals * SCALE), -32000, 32000).astype(np.int16)
    return [int(v) & 0xFFFF for v in clipped]


def decode_i16_to_f32(regs: List[int]) -> np.ndarray:
    signed = [r - 65536 if r >= 32768 else r for r in regs]
    return np.array(signed, dtype=np.float32) / SCALE


class CoupledIndustrialPLCServer:
    """
    Live Binary Modbus/TCP PLC Server hosting either:
      - Production 64-sensor / 8-actuator coupled physical plant, OR
      - Stateful HoneyNet Decoy PLC (mock_plc-compatible trap capturing OOD sessions).
    """
    def __init__(self, host: str = "127.0.0.1", port: int = 0, is_honeynet: bool = False, n_sensors: int = 64, n_actuators: int = 8):
        self.host = host
        self.port = port
        self.is_honeynet = is_honeynet
        self.n_sensors = n_sensors
        self.n_actuators = n_actuators

        self._lock = threading.Lock()
        self.input_regs = [0] * max(128, n_sensors)      # FC04: live physical sensors
        self.holding_regs = [0] * max(64, n_actuators)   # FC03/06/16: actuator setpoints
        self.rx_frames = 0
        self.write_frames = 0
        self.malformed_frames = 0
        self.captured_payloads: List[bytes] = []

        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self.port = self._sock.getsockname()[1]
        self._sock.listen(16)
        self._sock.settimeout(0.2)
        self._thread = threading.Thread(target=self._serve_loop, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        try:
            self._sock.close()
        except Exception:
            pass
        self._thread.join(timeout=2.0)

    def set_sensor_vector(self, x_vec: np.ndarray):
        enc = encode_f32_to_i16(x_vec)
        with self._lock:
            self.input_regs[: len(enc)] = enc

    def get_actuator_vector(self) -> np.ndarray:
        with self._lock:
            regs = list(self.holding_regs[: self.n_actuators])
        return decode_i16_to_f32(regs)

    def set_actuator_vector(self, u_vec: np.ndarray):
        enc = encode_f32_to_i16(u_vec)
        with self._lock:
            self.holding_regs[: len(enc)] = enc

    def _serve_loop(self):
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()

    def _handle_client(self, conn: socket.socket):
        conn.settimeout(1.0)
        try:
            while not self._stop.is_set():
                hdr = self._recv_exact(conn, 7)
                if not hdr:
                    break
                tx_id, proto_id, length, unit_id = struct.unpack(">HHHB", hdr)
                if proto_id != 0 or length < 2 or length > 260:
                    with self._lock:
                        self.malformed_frames += 1
                    break
                pdu = self._recv_exact(conn, length - 1)
                if not pdu:
                    break
                resp_pdu = self._process_pdu(pdu)
                resp = struct.pack(">HHHB", tx_id, 0, len(resp_pdu) + 1, unit_id) + resp_pdu
                conn.sendall(resp)
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    @staticmethod
    def _recv_exact(conn: socket.socket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                return b""
            buf.extend(chunk)
        return bytes(buf)

    def _process_pdu(self, pdu: bytes) -> bytes:
        fc = pdu[0]
        with self._lock:
            self.rx_frames += 1
            if self.is_honeynet:
                self.captured_payloads.append(pdu)

            if fc in (3, 4) and len(pdu) >= 5:
                addr, qty = struct.unpack(">HH", pdu[1:5])
                bank = self.holding_regs if fc == 3 else self.input_regs
                if addr + qty > len(bank):
                    return struct.pack(">BB", fc | 0x80, 0x02)  # Illegal Data Address
                data = b"".join(struct.pack(">H", bank[addr + i]) for i in range(qty))
                return struct.pack(">BB", fc, len(data)) + data

            if fc == 6 and len(pdu) >= 5:
                addr, val = struct.unpack(">HH", pdu[1:5])
                if addr >= len(self.holding_regs):
                    return struct.pack(">BB", fc | 0x80, 0x02)
                self.holding_regs[addr] = val
                self.write_frames += 1
                return pdu[:5]

            if fc == 16 and len(pdu) >= 6:
                addr, qty, byte_cnt = struct.unpack(">HHB", pdu[1:6])
                if addr + qty > len(self.holding_regs) or byte_cnt != qty * 2 or len(pdu) < 6 + byte_cnt:
                    return struct.pack(">BB", fc | 0x80, 0x03)
                for i in range(qty):
                    self.holding_regs[addr + i] = struct.unpack(">H", pdu[6 + 2 * i : 8 + 2 * i])[0]
                self.write_frames += 1
                return struct.pack(">BHH", fc, addr, qty)

            self.malformed_frames += 1
            return struct.pack(">BB", (fc & 0x7F) | 0x80, 0x01)  # Illegal Function


class ModbusTCPClient:
    """Lightweight deterministic binary Modbus/TCP client for PIL/HIL qualification."""
    def __init__(self, host: str, port: int, unit_id: int = 1, timeout: float = 1.0):
        self.host = host
        self.port = port
        self.unit_id = unit_id
        self.tx_id = 0
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def close(self):
        try:
            self._sock.close()
        except Exception:
            pass

    def _transact(self, pdu: bytes) -> Tuple[bytes, float]:
        self.tx_id = (self.tx_id + 1) & 0xFFFF
        frame = struct.pack(">HHHB", self.tx_id, 0, len(pdu) + 1, self.unit_id) + pdu
        t0 = time.perf_counter_ns()
        self._sock.sendall(frame)
        hdr = CoupledIndustrialPLCServer._recv_exact(self._sock, 7)
        if not hdr:
            raise ConnectionError("Modbus/TCP connection closed")
        _, _, length, _ = struct.unpack(">HHHB", hdr)
        resp = CoupledIndustrialPLCServer._recv_exact(self._sock, length - 1)
        rtt_us = (time.perf_counter_ns() - t0) / 1000.0
        return resp, rtt_us

    def read_input_sensors(self, addr: int = 0, qty: int = 64) -> Tuple[np.ndarray, float]:
        resp, rtt_us = self._transact(struct.pack(">BHH", 4, addr, qty))
        if resp[0] != 4:
            raise RuntimeError(f"Modbus FC04 exception: {resp.hex()}")
        regs = [struct.unpack(">H", resp[2 + 2 * i : 4 + 2 * i])[0] for i in range(qty)]
        return decode_i16_to_f32(regs), rtt_us

    def read_holding_actuators(self, addr: int = 0, qty: int = 8) -> Tuple[np.ndarray, float]:
        resp, rtt_us = self._transact(struct.pack(">BHH", 3, addr, qty))
        if resp[0] != 3:
            raise RuntimeError(f"Modbus FC03 exception: {resp.hex()}")
        regs = [struct.unpack(">H", resp[2 + 2 * i : 4 + 2 * i])[0] for i in range(qty)]
        return decode_i16_to_f32(regs), rtt_us

    def write_multiple_actuators(self, values: np.ndarray, addr: int = 0) -> Tuple[bool, float]:
        enc = encode_f32_to_i16(values)
        payload = b"".join(struct.pack(">H", v) for v in enc)
        pdu = struct.pack(">BHHB", 16, addr, len(enc), len(payload)) + payload
        resp, rtt_us = self._transact(pdu)
        return (resp[0] == 16), rtt_us

    def send_raw_pdu(self, pdu: bytes) -> Tuple[bytes, float]:
        return self._transact(pdu)