#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop04_sub80ns_explainable_ai_xai"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo " RUNNING PROPOSITION 04 (TRACK 17): SUB-80NS EXPLAINABLE DEEP LEARNING (XAI)"
echo "================================================================================"

"${PY_BIN}" "${PROP_DIR}/stage1_generate_localized_fault_corpora.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_isometric_xai_autoencoders.py"
"${PY_BIN}" "${PROP_DIR}/stage3_benchmark_xai_vs_shap_lime.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
echo "=== EXECUTIVE MARKDOWN REPORT PREVIEW ==="
cat "${PROP_DIR}/results/prop04_results_report.md"