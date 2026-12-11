#!/usr/bin/env python3
"""
Aryorithm Technologies B.V. — Deep 6-Pillar Industrial Qualification Platform v2.0 Orchestrator.
Executes all 8 Multi-Stage APT Campaigns (36 Atomic Test Cases TC-01..TC-36), captures live
Wireshark `.pcap` + `.slab` forensic vaults, and compiles the multi-page Engineering Dossier PDF.
Usage:
  python3 run_deep_qualification_v2.py --mode shadow-audit --target virtual-rk4
  python3 run_deep_qualification_v2.py --mode closed-loop-hil --target virtual-rk4
  python3 run_deep_qualification_v2.py --mode shadow-audit --target openplc --host 192.168.10.50 --port 502
"""
import argparse
import sys
from pathlib import Path

IQS_ROOT = Path(__file__).resolve().parent
if str(IQS_ROOT) not in sys.path:
    sys.path.insert(0, str(IQS_ROOT))

from common.sovereign_guards import SixPillarONNXRegistry
from native_bindings.native_guard_bridge import NativeIcsGuardBridge
from redteam_campaigns.apt_qualification_engine import run_all_8_apt_campaigns
from reporting.deep_engineering_dossier import build_deep_engineering_dossier


def main():
    parser = argparse.ArgumentParser(description="Aryorithm Deep 6-Pillar Industrial Qualification Platform v2.0")
    parser.add_argument("--mode", choices=["shadow-audit", "closed-loop-hil"], default="closed-loop-hil")
    parser.add_argument("--target", choices=["virtual-rk4", "openplc", "external-modbus"], default="virtual-rk4")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=502)
    args = parser.parse_args()

    print("=" * 94)
    print(f" ARYORITHM DEEP INDUSTRIAL QUALIFICATION PLATFORM v2.0 | MODE={args.mode.upper()} | TARGET={args.target.upper()}")
    print("=" * 94)

    reg = SixPillarONNXRegistry()
    native = NativeIcsGuardBridge()
    out_dir = IQS_ROOT / "results" / f"v2_{args.mode}"

    report = run_all_8_apt_campaigns(
        reg=reg, native=native, out_dir=out_dir,
        mode=args.mode, target=args.target, host=args.host, port=args.port,
    )
    artifacts = build_deep_engineering_dossier(report, reg.sha256, reg.sizes_kb, out_dir)

    print("-" * 94)
    print(f"  OVERALL QUALIFICATION VERDICT : {report['passed_test_cases']} / {report['total_test_cases']} [{report['overall_verdict']}]")
    print(f"  SIGNED JSON SCORECARD         : {artifacts['json']}")
    print(f"  EXECUTIVE MARKDOWN REPORT     : {artifacts['md']}")
    print(f"  ENGINEERING DOSSIER PDF       : {artifacts['pdf']} ({artifacts['pdf_pages']} pages, {artifacts['pdf'].stat().st_size / 1024:.1f} KB)")
    print(f"  WIRESHARK LIVE PCAP           : {report['forensic_artifacts']['pcap']['path']} ({report['forensic_artifacts']['pcap']['packets']} pkts)")
    print(f"  IMMUTABLE .SLAB VAULT         : {report['forensic_artifacts']['slab']['path']} ({report['forensic_artifacts']['slab']['records']} recs)")
    print("=" * 94)

    if report["overall_verdict"] != "PASS":
        print("  [FAILED CASES]:")
        for tc in report["test_cases"]:
            if tc["verdict"] != "PASS":
                print(f"    - {tc['tc_id']} ({tc['campaign']}): {tc['title']} -> {tc['measured_evidence']}")
        sys.exit(1)


if __name__ == "__main__":
    main()