#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Project #6 — Master Sovereign SOC, SIEM, SOAR & .slab Benchmark Runner
# Modes:
#   ./run_all_soc_benchmarks_and_papers.sh              # Full pipeline (--all)
#   ./run_all_soc_benchmarks_and_papers.sh --all        # Stages 0..6 + All 7 Official PDFs
#   ./run_all_soc_benchmarks_and_papers.sh --track-s1   # Stages 0, 1, 2, 4 (Vault/Corr/SOAR)
#   ./run_all_soc_benchmarks_and_papers.sh --track-s2   # Stages 3, 5, 6 (DeepLog/XAI/TRiSM/Abl)
#   ./run_all_soc_benchmarks_and_papers.sh --papers-only # Recompile all 7 official Stage 8 PDFs
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNERS="${SCRIPT_DIR}/runners"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"
PUB_OUT="/home/kami/sentinel-docs/temp/academic_thesis_and_preprints/same_machine_soc_siem_benchmark_papers"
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
    echo " PROJECT #6 FINAL OFFICIAL-TEMPLATE DELIVERABLE AUDIT"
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
        run_step "Stage 0: Fetch & Audit >100 MB SOC Corpora (BGL, HDFS_v1, Suricata)" "stage0_fetch_and_audit_soc_corpora.py"
        run_step "Stage 1: SIEM Storage, Ingestion & .slab v2 Tamper Benchmark" "stage1_siem_vault_storage_and_ingestion_benchmark.py"
        run_step "Stage 2: Alert-Fatigue Compression & Kill-Chain Correlation" "stage2_alert_fatigue_and_killchain_correlation.py"
        run_step "Stage 3: Deep SOC Log Models (DeepLog/LogAnomaly/LogRobust/NeuralLog/HyperNet)" "stage3_train_deeplog_loganomaly_logrobust_neurallog.py"
        run_step "Stage 4: End-to-End SOAR MTTR & Live C++20 mock_plc HoneyNet" "stage4_soar_mttr_and_honeynet_redirection.py"
        run_step "Stage 5: Real-Time SOC XAI Attribution & Log-Injection TRiSM Defense" "stage5_soc_xai_attribution_and_log_injection_trism.py"
        run_step "Stage 6: 3-Variant Component Ablations & Master Scorecard" "stage6_soc_ablations_and_summary.py"
        run_step "Stage 8: Build All 7 Official-Template SOC Manuscripts & Executive Dossier" "stage8_build_official_soc_papers.py"
        verify_deliverables
        ;;
    --track-s1)
        run_step "Stage 0: Fetch & Audit Corpora" "stage0_fetch_and_audit_soc_corpora.py"
        run_step "Stage 1: SIEM Storage & .slab v2" "stage1_siem_vault_storage_and_ingestion_benchmark.py"
        run_step "Stage 2: Alert-Fatigue Correlation" "stage2_alert_fatigue_and_killchain_correlation.py"
        run_step "Stage 4: SOAR MTTR & mock_plc HoneyNet" "stage4_soar_mttr_and_honeynet_redirection.py"
        ;;
    --track-s2)
        run_step "Stage 3: Deep SOC Log Models" "stage3_train_deeplog_loganomaly_logrobust_neurallog.py"
        run_step "Stage 5: SOC XAI & Log-Injection TRiSM" "stage5_soc_xai_attribution_and_log_injection_trism.py"
        run_step "Stage 6: Component Ablations & Master Summary" "stage6_soc_ablations_and_summary.py"
        ;;
    --papers-only)
        run_step "Stage 8: Build All 7 Official-Template SOC Manuscripts & Executive Dossier" "stage8_build_official_soc_papers.py"
        verify_deliverables
        ;;
    *)
        echo "Usage: $0 [--all | --track-s1 | --track-s2 | --papers-only]"
        exit 1
        ;;
esac

echo " Total Runtime: $(($(date +%s) - T_START))s"
