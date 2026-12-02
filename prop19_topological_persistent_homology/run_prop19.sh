#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop19_topological_persistent_homology"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo " RUNNING PROPOSITION 19 (TRACK 65): TOPOLOGICAL PERSISTENT HOMOLOGY AUTOENCODERS"
echo "================================================================================"

"${PY_BIN}" "${PROP_DIR}/stage1_generate_limit_cycle_attractor_corpora.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_topological_autoencoders.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_betti_persistence_ablation.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
echo "=== EXECUTIVE MARKDOWN REPORT PREVIEW ==="
cat "${PROP_DIR}/results/prop19_results_report.md"