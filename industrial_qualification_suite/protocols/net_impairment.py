#!/usr/bin/env python3
"""
Layer 2C: Transparent TCP Industrial Network Impairment & MITM Fault-Injection Proxy.
Sits live between Client and PLC Server over TCP sockets and injects:
  - Configurable fieldbus Ethernet switch latency jitter (ms)
  - Controlled burst packet drops / delayed ACKs
  - In-flight MITM Modbus FC04 sensor register spoofing (bit/value mutation)
  - Stale benign frame replay attacks
"""
import socket
import struct
import threading
import time
from dataclasses import dataclass
import numpy as np


@dataclass
class ImpairmentConfig:
    jitter_ms_max: float = 0.0
    drop_every_n: int = 0            # Drop 1 out of every N frames (0 = disabled)
    mitm_spoof_offset_i16: int = 0   # Add fixed-point offset to FC04 register 0..3 in flight
    replay_stale_fc04: bool = False  # Replay first captured benign FC04 reply forever


class IndustrialNetworkImpairmentProxy:
    """Live TCP proxy emulating degraded industrial switches and active MITM/replay attacks."""
    def __init__(self, target_host: str, target_port: int, cfg: ImpairmentConfig = None):
        self.target_host = target_host
        self.target_port = target_port
        self.cfg = cfg or ImpairmentConfig()
        self._stop = threading.Event()
        self._rng = np.random.default_rng(8080)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self.port = self._sock.getsockname()[1]
        self._sock.listen(8)
        self._sock.settimeout(0.2)
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)

        self.frames_forwarded = 0
        self.frames_dropped = 0
        self.frames_mutated_mitm = 0
        self.frames_replayed = 0
        self._cached_fc04_pdu = None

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

    def _accept_loop(self):
        while not self._stop.is_set():
            try:
                c_sock, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._relay, args=(c_sock,), daemon=True).start()

    @staticmethod
    def _recv_exact(conn: socket.socket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                return b""
            buf.extend(chunk)
        return bytes(buf)

    def _relay(self, c_sock: socket.socket):
        c_sock.settimeout(1.0)
        u_sock = None
        try:
            u_sock = socket.create_connection((self.target_host, self.target_port), timeout=1.0)
            u_sock.settimeout(1.0)
            while not self._stop.is_set():
                hdr = self._recv_exact(c_sock, 7)
                if not hdr:
                    break
                tx_id, proto_id, length, unit_id = struct.unpack(">HHHB", hdr)
                pdu = self._recv_exact(c_sock, length - 1)
                if not pdu:
                    break

                if self.cfg.jitter_ms_max > 0.0:
                    time.sleep(float(self._rng.uniform(0.0, self.cfg.jitter_ms_max)) / 1000.0)

                self.frames_forwarded += 1
                if self.cfg.drop_every_n > 0 and (self.frames_forwarded % self.cfg.drop_every_n == 0):
                    # Simulate transient industrial switch packet drop -> client timeout/retry
                    self.frames_dropped += 1
                    continue

                u_sock.sendall(hdr + pdu)
                r_hdr = self._recv_exact(u_sock, 7)
                if not r_hdr:
                    break
                _, _, r_len, _ = struct.unpack(">HHHB", r_hdr)
                r_pdu = self._recv_exact(u_sock, r_len - 1)
                if not r_pdu:
                    break

                # Replay attack: substitute cached stale benign FC04 telemetry
                if r_pdu[0] == 4:
                    if self._cached_fc04_pdu is None:
                        self._cached_fc04_pdu = r_pdu
                    elif self.cfg.replay_stale_fc04:
                        r_pdu = self._cached_fc04_pdu
                        self.frames_replayed += 1

                    # MITM in-flight register tampering on channels 0..3
                    if self.cfg.mitm_spoof_offset_i16 != 0 and len(r_pdu) >= 10:
                        ba = bytearray(r_pdu)
                        for ch in range(min(4, ba[1] // 2)):
                            raw_u16 = struct.unpack(">H", ba[2 + 2 * ch : 4 + 2 * ch])[0]
                            val = raw_u16 - 65536 if raw_u16 >= 32768 else raw_u16
                            mut = max(-32000, min(32000, val + self.cfg.mitm_spoof_offset_i16)) & 0xFFFF
                            ba[2 + 2 * ch : 4 + 2 * ch] = struct.pack(">H", mut)
                        r_pdu = bytes(ba)
                        self.frames_mutated_mitm += 1

                out_hdr = struct.pack(">HHHB", tx_id, proto_id, len(r_pdu) + 1, unit_id)
                c_sock.sendall(out_hdr + r_pdu)
        except Exception:
            pass
        finally:
            for s in (c_sock, u_sock):
                if s is not None:
                    try:
                        s.close()
                    except Exception:
                        pass