#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop15_physics_constrained_diffusion"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo " RUNNING PROPOSITION 15 (TRACK 26): PHYSICS-CONSTRAINED TABULAR DIFFUSION"
echo "================================================================================"

"${PY_BIN}" "${PROP_DIR}/stage1_generate_imbalanced_zero_day_corpora.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_physics_guided_diffusion.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_downstream_zero_day_recall.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
echo "=== EXECUTIVE MARKDOWN REPORT PREVIEW ==="
cat "${PROP_DIR}/results/prop15_results_report.md"