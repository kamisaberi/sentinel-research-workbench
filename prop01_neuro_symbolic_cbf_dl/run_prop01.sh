#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop01_neuro_symbolic_cbf_dl"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo " RUNNING PROPOSITION 01 (TRACK 07): NEURO-SYMBOLIC DEEP AUTOENCODERS + NANOSECOND CBFS"
echo "================================================================================"

"${PY_BIN}" "${PROP_DIR}/stage1_generate_datasets.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_and_quantize_onnx.py"
"${PY_BIN}" "${PROP_DIR}/stage3_run_3x2_factorial_ablation.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
echo "=== EXECUTIVE MARKDOWN REPORT PREVIEW ==="
cat "${PROP_DIR}/results/prop01_results_report.md"