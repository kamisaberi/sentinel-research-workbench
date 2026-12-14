#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Project #1 — Master Kernel eBPF/XDP, W^X Containment & BETH Syscall Benchmark Runner
# Modes:
#   sudo ./run_all_kernel_benchmarks_and_papers.sh --all        # Stages 0..5 + 7 Official PDFs
#   ./run_all_kernel_benchmarks_and_papers.sh --ml-only         # Stages 3..5 (No sudo)
#   ./run_all_kernel_benchmarks_and_papers.sh --papers-only     # Recompile all 7 official PDFs
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNERS="${SCRIPT_DIR}/runners"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"
PUB_OUT="/home/kami/sentinel-docs/temp/academic_thesis_and_preprints/same_machine_kernel_ebpf_benchmark_papers"
MODE="${1:---all}"

run_step() {
    local label="$1"
    local script="$2"
    local t0 t1
    echo ""
    echo "=========================================================================================="
    echo " [STEP] ${label}"
    echo "=========================================================================================="
    t0=$(date +%s)
    "${PY_BIN}" "${RUNNERS}/${script}"
    t1=$(date +%s)
    echo " [DONE] ${label} ($((t1 - t0))s)"
}

verify_deliverables() {
    echo ""
    echo "=========================================================================================="
    echo " PROJECT #1 FINAL OFFICIAL-TEMPLATE DELIVERABLE AUDIT"
    echo "=========================================================================================="
    for venue in elsevier mdpi ieee acm usenix springer industrial_dossier; do
        pdf="${PUB_OUT}/${venue}/main.pdf"
        if [[ -f "${pdf}" ]]; then
            pages=$(pdfinfo "${pdf}" | awk '/^Pages:/ {print $2}')
            size_kb=$(awk "BEGIN {printf \"%.1f\", $(stat -c%s "${pdf}")/1024}")
            printf "  [PASS] %-20s | %2s pp | %6s KB | %s\n" "${venue}" "${pages}" "${size_kb}" "${pdf}"
        else
            printf "  [MISS] %-20s | expected at %s\n" "${venue}" "${pdf}"
        fi
    done
    echo "=========================================================================================="
}

T_START=$(date +%s)

case "${MODE}" in
    --all)
        run_step "Stage 0: Fetch & Audit BETH & CTU-13 Corpora" "stage0_fetch_and_audit_kernel_corpora.py"
        run_step "Stage 1: Real Kernel xdp_drop.o vs nftables/iptables/Suricata" "stage1_xdp_vs_nftables_suricata.py"
        run_step "Stage 2: Live Kernel W^X Race vs Falco/Tetragon/Auditd" "stage2_wx_exploit_race_vs_falco_tetragon_auditd.py"
        run_step "Stage 3: 1.14M BETH eBPF Syscall Benchmark" "stage3_beth_ebpf_syscall_benchmark.py"
        run_step "Stage 4: 500k Kernel Vault (.slab v2) Benchmark" "stage4_kernel_ringbuf_and_slab_vault.py"
        run_step "Stage 5: Component Ablations & Master Summary" "stage5_kernel_ablations_and_summary.py"
        run_step "Stage 8: Build All 7 Official-Template Kernel Manuscripts" "stage8_build_official_kernel_papers.py"
        verify_deliverables
        ;;
    --ml-only)
        run_step "Stage 3: 1.14M BETH eBPF Syscall Benchmark" "stage3_beth_ebpf_syscall_benchmark.py"
        run_step "Stage 4: 500k Kernel Vault (.slab v2) Benchmark" "stage4_kernel_ringbuf_and_slab_vault.py"
        run_step "Stage 5: Component Ablations & Master Summary" "stage5_kernel_ablations_and_summary.py"
        ;;
    --papers-only)
        run_step "Stage 8: Build All 7 Official-Template Kernel Manuscripts" "stage8_build_official_kernel_papers.py"
        verify_deliverables
        ;;
    *)
        echo "Usage: $0 [--all | --ml-only | --papers-only]"
        exit 1
        ;;
esac

echo " Total Runtime: $(($(date +%s) - T_START))s"