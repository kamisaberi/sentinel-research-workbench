#!/usr/bin/env python3
"""
Aryorithm Technologies B.V. — Unified 6-Pillar Industrial Qualification & FAT/SAT Runner.
Supports both:
  --mode shadow-audit    (Day-1 Customer Pilot Mode: Read-only Modbus FC04, strictly 0 FC16 writes)
  --mode closed-loop-hil (Active Industrial Testbed Mode: Live FC16 CBF-enforced compensating writes)
"""
import argparse
import sys
from pathlib import Path

IQS_ROOT = Path(__file__).resolve().parent
if str(IQS_ROOT) not in sys.path:
    sys.path.insert(0, str(IQS_ROOT))

from common.sovereign_guards import SixPillarONNXRegistry, verify_native_hardware_guards
from common.fat_sat_reporter import generate_fat_sat_artifacts
from suites.pillar_qualification_suites import (
    run_suite1_prop17_ttb_wcet,
    run_suite2_prop05_ood_honeynet,
    run_suite3_prop04_xai_quarantine,
    run_suite4_prop21_zero_trip_recovery,
    run_suite5_prop22_wear_soak,
    run_suite6_prop26_trism_copilot,
)
from suites.suite7_integrated_6pillar_killchain import run_suite7_integrated_killchain


def main():
    parser = argparse.ArgumentParser(description="Aryorithm Unified 6-Pillar Industrial Qualification Suite")
    parser.add_argument("--mode", choices=["shadow-audit", "closed-loop-hil"], default="closed-loop-hil")
    args = parser.parse_args()

    print("=" * 90)
    print(f" ARYORITHM 6-PILLAR INDUSTRIAL QUALIFICATION BENCH | MODE: {args.mode.upper()}")
    print("=" * 90)

    print("  [1/4] Verifying Native Host Hardware Guards (`ics-guard`, `ics-guard-ctl`, `aryo trism`)...")
    hw = verify_native_hardware_guards()
    print(f"        ics-guard: {hw['ics_guard_mean_ns']:.3f} ns mean / {hw['ics_guard_p99_ns']:.3f} ns P99 "
          f"| ctl={hw['ics_guard_ctl_verify_all']} | trism={hw['aryo_trism_jailbreak_pass']}")

    print("  [2/4] Loading All 6 Flagship Pillar ONNX Binaries (Single-Threaded CPU Pinned)...")
    reg = SixPillarONNXRegistry()

    print("  [3/4] Executing Suites 1-6 (Per-Pillar Binary Modbus/TCP Qualification)...")
    suites = {
        "Suite1_Prop17_TTB":   run_suite1_prop17_ttb_wcet(reg, args.mode),
        "Suite2_Prop05_OOD":   run_suite2_prop05_ood_honeynet(reg, args.mode),
        "Suite3_Prop04_XAI":   run_suite3_prop04_xai_quarantine(reg, args.mode),
        "Suite4_Prop21_CF64":  run_suite4_prop21_zero_trip_recovery(reg, args.mode),
        "Suite5_Prop22_BVAE":  run_suite5_prop22_wear_soak(reg, args.mode),
        "Suite6_Prop26_TRiSM": run_suite6_prop26_trism_copilot(reg, args.mode),
    }
    for k, v in suites.items():
        print(f"        [{v['verdict']}] {k:20s} | Mean={v['mean_us']:6.2f} us | P99={v['p99_us']:7.2f} us | {v['headline_metric']}")

    print("  [4/4] Executing Suite 7 (Unified 6-Pillar 600-Cycle Live Plant Kill-Chain)...")
    kc = run_suite7_integrated_killchain(reg, mode=args.mode)
    print(f"        [{kc['verdict']}] Suite7_KillChain     | Mean={kc['mean_cycle_us']:6.2f} us | P99={kc['p99_cycle_us']:7.2f} us "
          f"| WCET={kc['wcet_cycle_us']:7.2f} us | Breaches={kc['physical_breaches']} | Uptime={kc['plant_uptime_pct']:.2f}% "
          f"| FC16={kc['fc16_writes_committed']}")

    report = {
        "ecosystem": "Aryorithm Technologies B.V. / Blackbox Sentinel",
        "pilot_reference": "ARYO-PILOT-2026-V2",
        "mode": args.mode,
        "native_hardware_guards": hw,
        "onnx_sizes_kb": reg.sizes_kb,
        "onnx_sha256": reg.sha256,
        "pillar_suites": suites,
        "integrated_killchain": kc,
    }
    out_dir = IQS_ROOT / "results" / args.mode
    paths = generate_fat_sat_artifacts(report, out_dir)
    print("-" * 90)
    print(f"  [SIGNED FAT/SAT JSON] {paths['json']}")
    print(f"  [SIGNED FAT/SAT MD  ] {paths['md']}")
    print(f"  [FAT/SAT CERT PDF   ] {paths['pdf']} ({'EXISTS' if paths['pdf'].exists() else 'TEX ONLY'})")
    print("=" * 90)


if __name__ == "__main__":
    main()