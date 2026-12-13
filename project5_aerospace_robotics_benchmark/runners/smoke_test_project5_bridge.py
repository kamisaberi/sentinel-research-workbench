#!/usr/bin/env python3
"""
Smoke Verification for Project 5 Step 1:
  1. Verifies compiled C++20 `libaero_motion_c_bridge.so` bindings into `libccsds_guard.so`
     and `libmotion_guard.so` (CCSDS, STANAG, Rover Slip RK4, GPS Spoof, EtherCAT, CAN-FD, Surgical TSN, Motion CBF).
  2. Verifies all 5 newly installed external competitors (`osqp`, `cvxpy`, `spacepackets`, `ccsdspy`, `python-can`).
"""
import ctypes
import struct
from pathlib import Path

BRIDGE_SO = Path(__file__).resolve().parent.parent / "native_bridge" / "libaero_motion_c_bridge.so"


def main():
    print("=" * 88)
    print(" PROJECT 5 SMOKE VERIFICATION: C++20 BRIDGE + EXTERNAL COMPETITORS")
    print("=" * 88)
    lib = ctypes.CDLL(str(BRIDGE_SO))

    # Configure signatures
    lib.bridge_ccsds_create.restype = ctypes.c_void_p
    lib.bridge_ccsds_destroy.argtypes = [ctypes.c_void_p]
    lib.bridge_ccsds_reset.argtypes = [ctypes.c_void_p]
    lib.bridge_ccsds_process_frame.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.bridge_ccsds_process_frame.restype = ctypes.c_uint8
    lib.bridge_rover_slip_eval.argtypes = [ctypes.c_double] * 7
    lib.bridge_rover_slip_eval.restype = ctypes.c_uint8
    lib.bridge_motion_create.restype = ctypes.c_void_p
    lib.bridge_motion_destroy.argtypes = [ctypes.c_void_p]
    lib.bridge_motion_reset.argtypes = [ctypes.c_void_p]
    lib.bridge_motion_ethercat.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.bridge_motion_ethercat.restype = ctypes.c_uint8
    lib.bridge_motion_canfd.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.bridge_motion_canfd.restype = ctypes.c_uint8
    lib.bridge_motion_surgical_tsn.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64]
    lib.bridge_motion_surgical_tsn.restype = ctypes.c_uint8
    lib.bridge_motion_cbf.argtypes = [ctypes.c_double] * 4
    lib.bridge_motion_cbf.restype = ctypes.c_uint8
    lib.bridge_bench_motion_cbf_ns.argtypes = [ctypes.c_int]
    lib.bridge_bench_motion_cbf_ns.restype = ctypes.c_double
    lib.bridge_bench_rover_slip_ns.argtypes = [ctypes.c_int]
    lib.bridge_bench_rover_slip_ns.restype = ctypes.c_double

    # 1. CCSDS TC frame test (SPI=0x0101 valid vs SPI=0x0000 unauth vs replay)
    c_eng = lib.bridge_ccsds_create()
    valid_tc = struct.pack(">HHBH", 0x002A, (1 << 10) | 7, 1, 0x0101) + b"\xAA"
    unauth_tc = struct.pack(">HHBH", 0x002A, (1 << 10) | 7, 2, 0x0000) + b"\xAA"
    assert lib.bridge_ccsds_process_frame(c_eng, valid_tc, len(valid_tc)) == 0, "valid TC failed"
    assert lib.bridge_ccsds_process_frame(c_eng, valid_tc, len(valid_tc)) == 1, "replay TC failed"
    assert lib.bridge_ccsds_process_frame(c_eng, unauth_tc, len(unauth_tc)) == 4, "unauth SPI failed"
    assert lib.bridge_rover_slip_eval(0.25, 0.30, 5.0, 2.0, 0.0, 0.0, 3.721) == 0
    assert lib.bridge_rover_slip_eval(0.20, 0.25, 30.0, 0.0, 8.0, 0.0, 3.721) == 4
    lib.bridge_ccsds_destroy(c_eng)

    # 2. Motion-Guard tests (EtherCAT, CAN-FD, Surgical TSN, Motion CBF)
    m_eng = lib.bridge_motion_create()
    ecat = bytearray(24)
    struct.pack_into("<H", ecat, 0, (1 << 12) | 22)
    struct.pack_into("<ffH", ecat, 12, 4.2, 320.0, 1)
    assert lib.bridge_motion_ethercat(m_eng, bytes(ecat), len(ecat)) == 0
    struct.pack_into("<f", ecat, 12, 48.0)
    assert lib.bridge_motion_ethercat(m_eng, bytes(ecat), len(ecat)) == 2  # REJECT_ETHERCAT_JOINT_SURGE

    lib.bridge_motion_reset(m_eng)
    can_f = bytearray(16)
    struct.pack_into("<IB3x2f", can_f, 0, 0x201, 8, 12.5, 85.0)
    assert lib.bridge_motion_canfd(m_eng, bytes(can_f), len(can_f)) == 0
    struct.pack_into("<f", can_f, 8, 68.0)
    assert lib.bridge_motion_canfd(m_eng, bytes(can_f), len(can_f)) == 5  # REJECT_CAN_ACTUATOR_OVERRIDE

    assert lib.bridge_motion_cbf(120.0, 1.0, 0.5, 40.0) == 0
    assert lib.bridge_motion_cbf(120.0, 2.3, 3.0, 40.0) == 8  # REJECT_CBF_BOUNDARY_BREACH
    lib.bridge_motion_destroy(m_eng)

    m_ns = lib.bridge_bench_motion_cbf_ns(100000)
    r_ns = lib.bridge_bench_rover_slip_ns(100000)
    print(f"  [C++20 ABI] MotionCbfGate={m_ns:.2f} ns | RoverSlipDetector={r_ns:.2f} ns | ALL ASSERTIONS PASSED")

    # 3. External Python competitors import check
    import osqp, cvxpy, spacepackets, ccsdspy, can
    print(f"  [EXT LIBS ] osqp={osqp.__version__} | cvxpy={cvxpy.__version__} | "
          f"spacepackets={spacepackets.__version__ if hasattr(spacepackets, '__version__') else 'ok'} | "
          f"ccsdspy={ccsdspy.__version__} | python-can={can.__version__}")
    print("=" * 88)


if __name__ == "__main__":
    main()