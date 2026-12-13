#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Project #3 — Master Real-Time Edge XAI, Surgical Quarantine & Counterfactual CBF Runner
# Modes:
#   ./run_all_xai_benchmarks_and_papers.sh              # Full pipeline (--all)
#   ./run_all_xai_benchmarks_and_papers.sh --all        # Stages 0..6 + All 7 Official PDFs
#   ./run_all_xai_benchmarks_and_papers.sh --track-x1   # Stages 0..4 (X1 + Surgical Quarantine)
#   ./run_all_xai_benchmarks_and_papers.sh --track-x2   # Stages 5..6 (Counterfactual CBF + Abl)
#   ./run_all_xai_benchmarks_and_papers.sh --papers-only # Recompile all 7 official Stage 8 PDFs
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNERS="${SCRIPT_DIR}/runners"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"
PUB_OUT="/home/kami/sentinel-docs/temp/academic_thesis_and_preprints/same_machine_realtime_xai_benchmark_papers"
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
    echo " PROJECT #3 FINAL OFFICIAL-TEMPLATE DELIVERABLE AUDIT"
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
        run_step "Stage 0: Audit >=100 MB High-Dim XAI Corpora" "stage0_audit_xai_corpora.py"
        run_step "Stages 1-2: Train Frozen Targets & 3-Phase Shapley ONNX" "stage1_train_frozen_targets_and_shapley_onnx.py"
        run_step "Stage 3: Track X1 vs Official Captum 0.9.0 & LIME 0.2.0.1" "stage3_benchmark_track_x1_attributions.py"
        run_step "Stage 4: Closed-Loop 10 ms PLC Surgical Quarantine" "stage4_surgical_sensor_quarantine_benchmark.py"
        run_step "Stage 5: Track X2 Counterfactual CBF vs Wachter/DiCE/CEM" "stage5_benchmark_track_x2_counterfactual_cbf.py"
        run_step "Stage 6: Component Ablations & Master Summary" "stage6_xai_ablations_and_master_summary.py"
        run_step "Stage 8: Build All 7 Official-Template XAI Manuscripts & Dossier" "stage8_build_official_xai_papers.py"
        verify_deliverables
        ;;
    --track-x1)
        run_step "Stage 0: Audit Corpora" "stage0_audit_xai_corpora.py"
        run_step "Stages 1-2: Train Targets & Shapley ONNX" "stage1_train_frozen_targets_and_shapley_onnx.py"
        run_step "Stage 3: Track X1 vs Captum & LIME" "stage3_benchmark_track_x1_attributions.py"
        run_step "Stage 4: Surgical Sensor Quarantine" "stage4_surgical_sensor_quarantine_benchmark.py"
        ;;
    --track-x2)
        run_step "Stage 5: Counterfactual CBF vs Wachter/DiCE/CEM" "stage5_benchmark_track_x2_counterfactual_cbf.py"
        run_step "Stage 6: Ablations & Master Summary" "stage6_xai_ablations_and_master_summary.py"
        ;;
    --papers-only)
        run_step "Stage 8: Build All 7 Official-Template XAI Manuscripts & Dossier" "stage8_build_official_xai_papers.py"
        verify_deliverables
        ;;
    *)
        echo "Usage: $0 [--all | --track-x1 | --track-x2 | --papers-only]"
        exit 1
        ;;
esac

echo " Total Runtime: $(($(date +%s) - T_START))s"