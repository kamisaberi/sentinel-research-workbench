#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop13_deep_koopman_latent_cbf"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo " RUNNING PROPOSITION 13 (TRACK 61): DEEP KOOPMAN OPERATOR LINEARIZATION & CBFS"
echo "================================================================================"

"${PY_BIN}" "${PROP_DIR}/stage1_generate_nonlinear_momentum_trap_corpora.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_deep_koopman_operators.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_koopman_lookahead_cbf.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
echo "=== EXECUTIVE MARKDOWN REPORT PREVIEW ==="
cat "${PROP_DIR}/results/prop13_results_report.md"