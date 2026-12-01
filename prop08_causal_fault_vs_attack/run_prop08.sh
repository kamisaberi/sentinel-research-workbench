#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop08_causal_fault_vs_attack"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo " RUNNING PROPOSITION 08 (TRACK 36): CAUSAL DEEP LEARNING (FAULT vs CYBER ATTACK)"
echo "================================================================================"

"${PY_BIN}" "${PROP_DIR}/stage1_generate_causal_fault_vs_attack_corpora.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_causal_dag_autoencoders.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_fault_vs_attack_disentanglement.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
echo "=== EXECUTIVE MARKDOWN REPORT PREVIEW ==="
cat "${PROP_DIR}/results/prop08_results_report.md"