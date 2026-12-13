#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Blackbox Sentinel — Master Same-Machine Public Benchmark & Publication Runner
# Modes:
#   ./run_all_benchmarks_and_papers.sh              # Full pipeline (--all)
#   ./run_all_benchmarks_and_papers.sh --all        # Track B + Track A + All 7 Official PDFs
#   ./run_all_benchmarks_and_papers.sh --track-b    # Track B (Stages 0, 1, 2)
#   ./run_all_benchmarks_and_papers.sh --track-a    # Track A (Stages 3, 4, 4b, 4c, 5)
#   ./run_all_benchmarks_and_papers.sh --papers-only # Recompile dossiers + 7 official PDFs
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNERS="${SCRIPT_DIR}/runners"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"
PUB_OUT="/home/kami/sentinel-docs/temp/academic_thesis_and_preprints/same_machine_ot_cps_benchmark_papers"

MODE="${1:---all}"

run_step() {
    local label="$1"
    local script="$2"
    local t0 t1 dt
    echo ""
    echo "=========================================================================================="
    echo " [STEP] ${label}"
    echo "        Script: ${script}"
    echo "=========================================================================================="
    t0=$(date +%s)
    "${PY_BIN}" "${RUNNERS}/${script}"
    t1=$(date +%s)
    dt=$((t1 - t0))
    echo " [DONE] ${label} (${dt}s)"
}

check_prereqs() {
    echo "------------------------------------------------------------------------------------------"
    echo " Checking Runtime Prerequisites (MODE=${MODE})"
    echo "------------------------------------------------------------------------------------------"
    [[ -x "${PY_BIN}" ]] || { echo "ERROR: Missing Python runtime at ${PY_BIN}"; exit 1; }
    for bin in pdflatex bibtex pdfinfo taskset; do
        command -v "${bin}" >/dev/null 2>&1 || { echo "ERROR: Missing required binary: ${bin}"; exit 1; }
    done
    if [[ "${MODE}" == "--all" || "${MODE}" == "--track-a" ]]; then
        for bin in suricata docker 7z; do
            command -v "${bin}" >/dev/null 2>&1 || { echo "ERROR: Missing Track A binary: ${bin}"; exit 1; }
        done
    fi
    echo " [OK] All prerequisites verified."
}

verify_deliverables() {
    echo ""
    echo "=========================================================================================="
    echo " FINAL DELIVERABLE VERIFICATION AUDIT"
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

T_GLOBAL_START=$(date +%s)
check_prereqs

case "${MODE}" in
    --all)
        run_step "Stage 0: Fetch & Audit Track B Corpora (HAI 23.05, BATADAL, SKAB)" "stage0_fetch_and_audit.py"
        run_step "Stage 1: Track B Same-Machine Physical CPS Benchmark" "stage1_run_track_b_benchmark.py"
        run_step "Stage 2: Compile Track B Tables & Dossier PDF" "stage2_compile_dossier_and_paper_tables.py"
        run_step "Stage 3: Fetch, Unpack & Audit Track A OT Wire Corpora" "stage3_track_a_fetch_and_audit.py"
        run_step "Stage 4: Track A Wire & Semantic-Physics Benchmark" "stage4_run_track_a_benchmark.py"
        run_step "Stage 4b: ELECTRON 77-Feature Behavioral Flow Benchmark" "stage4b_electron_flow_benchmark.py"
        run_step "Stage 4c: ELECTRON 111-Feature APCI/ASDU Protocol-Flow Benchmark" "stage4c_electron_asdu_benchmark.py"
        run_step "Stage 5: Compile Track A Tables & Dossier PDF" "stage5_compile_track_a_dossier.py"
        run_step "Stage 8: Build All 7 Official-Template Manuscripts & Unified Dossier" "stage8_build_official_full_papers.py"
        verify_deliverables
        ;;
    --track-b)
        run_step "Stage 0: Fetch & Audit Track B Corpora" "stage0_fetch_and_audit.py"
        run_step "Stage 1: Track B Same-Machine Physical CPS Benchmark" "stage1_run_track_b_benchmark.py"
        run_step "Stage 2: Compile Track B Tables & Dossier PDF" "stage2_compile_dossier_and_paper_tables.py"
        ;;
    --track-a)
        run_step "Stage 3: Fetch, Unpack & Audit Track A Corpora" "stage3_track_a_fetch_and_audit.py"
        run_step "Stage 4: Track A Wire & Semantic-Physics Benchmark" "stage4_run_track_a_benchmark.py"
        run_step "Stage 4b: ELECTRON 77-Feature Behavioral Flow Benchmark" "stage4b_electron_flow_benchmark.py"
        run_step "Stage 4c: ELECTRON 111-Feature APCI/ASDU Protocol-Flow Benchmark" "stage4c_electron_asdu_benchmark.py"
        run_step "Stage 5: Compile Track A Tables & Dossier PDF" "stage5_compile_track_a_dossier.py"
        ;;
    --papers-only)
        run_step "Stage 2: Compile Track B Tables & Dossier PDF" "stage2_compile_dossier_and_paper_tables.py"
        run_step "Stage 5: Compile Track A Tables & Dossier PDF" "stage5_compile_track_a_dossier.py"
        run_step "Stage 8: Build All 7 Official-Template Manuscripts & Unified Dossier" "stage8_build_official_full_papers.py"
        verify_deliverables
        ;;
    *)
        echo "Usage: $0 [--all | --track-b | --track-a | --papers-only]"
        exit 1
        ;;
esac

T_GLOBAL_END=$(date +%s)
echo " Total Pipeline Runtime: $((T_GLOBAL_END - T_GLOBAL_START))s"