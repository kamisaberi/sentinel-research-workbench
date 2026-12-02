#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop14_liquid_ssm_irregular_telemetry"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo " RUNNING PROPOSITION 14 (TRACK 35): CONTINUOUS-TIME LIQUID STATE-SPACE MODELS"
echo "================================================================================"

"${PY_BIN}" "${PROP_DIR}/stage1_generate_irregular_jitter_streams.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_liquid_ssm_vs_fixed_rate.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_jitter_and_complexity_scaling.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
echo "=== EXECUTIVE MARKDOWN REPORT PREVIEW ==="
cat "${PROP_DIR}/results/prop14_results_report.md"