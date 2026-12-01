#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop10_safe_rl_cbf_shield"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo " RUNNING PROPOSITION 10 (TRACK 25): SAFETY-SHIELDED DEEP REINFORCEMENT LEARNING"
echo "================================================================================"

"${PY_BIN}" "${PROP_DIR}/stage1_generate_rl_control_environments.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_deep_rl_policies.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_cbf_shield_under_attack.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
echo "=== EXECUTIVE MARKDOWN REPORT PREVIEW ==="
cat "${PROP_DIR}/results/prop10_results_report.md"