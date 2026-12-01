#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop11_pinn_sensor_blinding_reconstruction"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo " RUNNING PROPOSITION 11 (TRACK 16): PINN STATE RECONSTRUCTION UNDER SENSOR BLINDING"
echo "================================================================================"

"${PY_BIN}" "${PROP_DIR}/stage1_generate_stuxnet_sensor_blinding_corpora.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_pinn_state_estimators.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_pinn_cbf_under_blinding.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
echo "=== EXECUTIVE MARKDOWN REPORT PREVIEW ==="
cat "${PROP_DIR}/results/prop11_results_report.md"