#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop16_cbf_gated_test_time_training"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo " RUNNING PROPOSITION 16 (TRACK 53): SAFETY-BOUNDED TEST-TIME TRAINING (TTT)"
echo "================================================================================"

"${PY_BIN}" "${PROP_DIR}/stage1_generate_multiregime_plant_streams.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_base_regime_autoencoders.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_cbf_gated_ttt.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
echo "=== EXECUTIVE MARKDOWN REPORT PREVIEW ==="
cat "${PROP_DIR}/results/prop16_results_report.md"