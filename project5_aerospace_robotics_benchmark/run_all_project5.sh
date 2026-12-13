#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Project 5 — Master Aerospace & Collaborative Robotics Benchmark & Paper Runner
# Modes:
#   ./run_all_project5.sh               # Full pipeline (--all)
#   ./run_all_project5.sh --all         # Build bridge + Stages 1..4 + All 7 Official PDFs
#   ./run_all_project5.sh --papers-only # Recompile all 7 official PDFs from cached JSONs
# ==============================================================================

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"
PUB_OUT="/home/kami/sentinel-docs/temp/academic_thesis_and_preprints/project5_aerospace_robotics_benchmark_papers"
MODE="${1:---all}"

run_py() {
    local label="$1"
    local script="$2"
    local t0 t1
    echo ""
    echo "=========================================================================================="
    echo " [STEP] ${label} (${script})"
    echo "=========================================================================================="
    t0=$(date +%s)
    "${PY_BIN}" "${DIR}/${script}"
    t1=$(date +%s)
    echo " [DONE] ${label} ($((t1 - t0))s)"
}

if [[ "${MODE}" == "--all" ]]; then
    "${DIR}/native_bridge/build_bridge.sh"
    run_py "Smoke Test C++20 Bridge & Competitors" "runners/smoke_test_project5_bridge.py"
    run_py "Stage 1: 1 kHz Cobot CBF Solvers & Real UCI 6-Axis Robot" "benchmarks/stage1_robotics_cbf_and_uci.py"
    run_py "Stage 2: Industrial Motion Buses (EtherCAT, CAN-FD, Surgical TSN)" "benchmarks/stage2_motion_wire_tsn.py"
    run_py "Stage 3: NASA Europa Clipper CCSDS & STANAG 4586 Security" "benchmarks/stage3_ccsds_aerospace.py"
    run_py "Stage 3b: NASA MSL Curiosity Rover 5-Model SOTA Leaderboard" "benchmarks/stage3b_nasa_msl_sota.py"
    run_py "Stage 4: Mars Regolith Burckhardt Rover Slip RK4 CBF" "benchmarks/stage4_rover_slip_and_gps.py"
    run_py "Stage 5: Compile All 7 Official-Template Manuscripts & Dossier" "runners/stage5_compile_project5_papers.py"
elif [[ "${MODE}" == "--papers-only" ]]; then
    run_py "Stage 5: Compile All 7 Official-Template Manuscripts & Dossier" "runners/stage5_compile_project5_papers.py"
else
    echo "Usage: $0 [--all | --papers-only]"
    exit 1
fi

echo ""
echo "=========================================================================================="
echo " PROJECT 5 OFFICIAL PUBLICATION VERIFICATION AUDIT"
echo "=========================================================================================="
for venue in elsevier mdpi ieee acm usenix springer industrial_dossier; do
    pdf="${PUB_OUT}/${venue}/main.pdf"
    if [[ -f "${pdf}" ]]; then
        pages=$(pdfinfo "${pdf}" | awk '/^Pages:/ {print $2}')
        size_kb=$(awk "BEGIN {printf \"%.1f\", $(stat -c%s "${pdf}")/1024}")
        printf "  [PASS] %-20s | %2s pp | %6s KB | %s\n" "${venue}" "${pages}" "${size_kb}" "${pdf}"
    fi
done
echo "=========================================================================================="