#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop07_packet_mae_sequence_transformer"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo " RUNNING PROPOSITION 07 (TRACK 14): PACKET-MAE SEQUENCE TRANSFORMER DISTILLATION"
echo "================================================================================"

"${PY_BIN}" "${PROP_DIR}/stage1_generate_4d_sequence_tensors.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_and_distill_packet_mae.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_3x3_distillation_ablation.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
echo "=== EXECUTIVE MARKDOWN REPORT PREVIEW ==="
cat "${PROP_DIR}/results/prop07_results_report.md"