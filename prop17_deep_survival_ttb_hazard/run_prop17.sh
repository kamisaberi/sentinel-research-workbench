#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop17_deep_survival_ttb_hazard"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo " RUNNING PROPOSITION 17 (TRACK 54): DEEP SURVIVAL & TIME-TO-BARRIER-BREACH (TTB)"
echo "================================================================================"

"${PY_BIN}" "${PROP_DIR}/stage1_generate_ttb_ramp_trajectories.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_deep_survival_hazard_nets.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_cindex_and_jerk_reduction.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
echo "=== EXECUTIVE MARKDOWN REPORT PREVIEW ==="
cat "${PROP_DIR}/results/prop17_results_report.md"