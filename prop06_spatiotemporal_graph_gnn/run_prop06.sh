#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop06_spatiotemporal_graph_gnn"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo " RUNNING PROPOSITION 06 (TRACK 13): SPATIO-TEMPORAL GRAPH DEEP LEARNING (GNN)"
echo "================================================================================"

"${PY_BIN}" "${PROP_DIR}/stage1_generate_multinode_graph_topologies.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_spatiotemporal_gnn.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_graph_topologies.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
echo "=== EXECUTIVE MARKDOWN REPORT PREVIEW ==="
cat "${PROP_DIR}/results/prop06_results_report.md"