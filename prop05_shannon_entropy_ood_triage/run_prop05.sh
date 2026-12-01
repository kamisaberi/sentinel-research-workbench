#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop05_shannon_entropy_ood_triage"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo " RUNNING PROPOSITION 05 (TRACK 23): SHANNON ENTROPY OOD ZERO-DAY TRIAGE"
echo "================================================================================"

"${PY_BIN}" "${PROP_DIR}/stage1_generate_openset_ood_splits.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_calibrated_entropy_classifiers.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_ood_uncertainty_methods.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
echo "=== EXECUTIVE MARKDOWN REPORT PREVIEW ==="
cat "${PROP_DIR}/results/prop05_results_report.md"