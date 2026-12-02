#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop21_live_twin_neuro_symbolic_cbf_dl"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo " RUNNING PROP 21 (LIVE SCENARIO 51 VALIDATION OF PROPOSITION 01 / TRACK 07)"
echo "================================================================================"

"${PY_BIN}" "${PROP_DIR}/stage0_provision_scenario51.py"
"${PY_BIN}" "${PROP_DIR}/stage1_boot_and_harvest_live_twin.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_and_quantize_onnx.py"
"${PY_BIN}" "${PROP_DIR}/stage3_run_live_twin_ablation.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
echo "=== EXECUTIVE MARKDOWN REPORT PREVIEW ==="
cat "${PROP_DIR}/results/prop21_results_report.md"