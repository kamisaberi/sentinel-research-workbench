#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop09_crossbus_multimodal_infonce"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo " RUNNING PROPOSITION 09 (TRACK 71): 4-BUS CROSS-MODAL CONTRASTIVE INFONCE"
echo "================================================================================"

"${PY_BIN}" "${PROP_DIR}/stage1_generate_4bus_synchronized_corpora.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_crossbus_infonce_encoders.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_crossbus_spoofing_detection.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
echo "=== EXECUTIVE MARKDOWN REPORT PREVIEW ==="
cat "${PROP_DIR}/results/prop09_results_report.md"