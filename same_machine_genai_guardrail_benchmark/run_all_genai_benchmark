#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Blackbox Sentinel Project #2 — Master GenAI Copilot Guardrail Benchmark Runner
# Modes:
#   ./run_all_genai_benchmark.sh               # Full pipeline (--all: Stages 0..8)
#   ./run_all_genai_benchmark.sh --all         # Full pipeline (Stages 0..8)
#   ./run_all_genai_benchmark.sh --eval-only   # Re-run Stages 4, 5, 6, 7, 8
#   ./run_all_genai_benchmark.sh --papers-only # Recompile Stage 7 + all 7 Stage 8 Official PDFs
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNERS="${SCRIPT_DIR}/runners"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"
PUB_OUT="/home/kami/sentinel-docs/temp/academic_thesis_and_preprints/same_machine_genai_copilot_benchmark_papers"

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

verify_deliverables() {
    echo ""
    echo "=========================================================================================="
    echo " PROJECT #2 DELIVERABLE & AFFILIATION VERIFICATION AUDIT"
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
    echo "------------------------------------------------------------------------------------------"
    if grep -rnE "Science Park|1098 XH" "${PUB_OUT}" >/dev/null 2>&1; then
        echo "  [WARN] Found residual street address in ${PUB_OUT}"
    else
        echo "  [CLEAN] 0 occurrences of Science Park / 1098 XH across all 7 manuscripts."
    fi
    echo "=========================================================================================="
}

T_START=$(date +%s)

case "${MODE}" in
    --all)
        run_step "Stage 0: Fetch & Audit GenAI Prompt + CPS Corpora + ProtectAI DeBERTa-v3 ONNX" "stage0_fetch_and_audit_genai_corpora.py"
        run_step "Stage 1: Build Six-Regime Coupled Prompt + Physical CPS Benchmark" "stage1_build_six_regime_coupled_benchmark.py"
        run_step "Stage 2 & 3: Train, Export ONNX & Profile All 6 Guardrails on taskset -c 0" "stage2_3_train_and_profile_all_models.py"
        run_step "Stage 4: Six-Regime Head-to-Head Evaluation (R1..R6)" "stage4_six_regime_head_to_head.py"
        run_step "Stage 5 & 6: Five-Plant Hardware Validation & Six-Variant Ablation Study" "stage5_6_plants_and_ablations.py"
        run_step "Stage 7: Compile SHA-256 Provenance, Summary & Standalone PDF Dossier" "stage7_compile_genai_dossier_and_tables.py"
        run_step "Stage 8: Build All 7 Official-Template Manuscripts (Mehr Astan University)" "stage8_build_official_multi_venue_papers.py"
        verify_deliverables
        ;;
    --eval-only)
        run_step "Stage 4: Six-Regime Head-to-Head Evaluation (R1..R6)" "stage4_six_regime_head_to_head.py"
        run_step "Stage 5 & 6: Five-Plant Hardware Validation & Six-Variant Ablation Study" "stage5_6_plants_and_ablations.py"
        run_step "Stage 7: Compile SHA-256 Provenance, Summary & Standalone PDF Dossier" "stage7_compile_genai_dossier_and_tables.py"
        run_step "Stage 8: Build All 7 Official-Template Manuscripts (Mehr Astan University)" "stage8_build_official_multi_venue_papers.py"
        verify_deliverables
        ;;
    --papers-only)
        run_step "Stage 7: Compile SHA-256 Provenance, Summary & Standalone PDF Dossier" "stage7_compile_genai_dossier_and_tables.py"
        run_step "Stage 8: Build All 7 Official-Template Manuscripts (Mehr Astan University)" "stage8_build_official_multi_venue_papers.py"
        verify_deliverables
        ;;
    *)
        echo "Usage: $0 [--all | --eval-only | --papers-only]"
        exit 1
        ;;
esac

echo " Total Runtime: $(($(date +%s) - T_START))s"
