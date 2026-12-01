#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop12_fourier_neural_operator_pde"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo " RUNNING PROPOSITION 12 (TRACK 47): FOURIER NEURAL OPERATORS (FNO) FOR PDES"
echo "================================================================================"

"${PY_BIN}" "${PROP_DIR}/stage1_generate_spatiotemporal_pde_grids.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_fourier_neural_operator.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_fno_vs_fem_and_mlp.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
echo "=== EXECUTIVE MARKDOWN REPORT PREVIEW ==="
cat "${PROP_DIR}/results/prop12_results_report.md"