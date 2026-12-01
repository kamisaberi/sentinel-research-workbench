#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop02_continual_tabular_mae_infonce"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo " RUNNING PROPOSITION 02 (TRACK 08): TABULAR MAE + INFONCE CONTINUAL LEARNING"
echo "================================================================================"

"${PY_BIN}" "${PROP_DIR}/stage1_generate_drift_epochs.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_tabular_mae_infonce.py"
"${PY_BIN}" "${PROP_DIR}/stage3_run_4regime_continual_ablation.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
echo "=== EXECUTIVE MARKDOWN REPORT PREVIEW ==="
cat "${PROP_DIR}/results/prop02_results_report.md"