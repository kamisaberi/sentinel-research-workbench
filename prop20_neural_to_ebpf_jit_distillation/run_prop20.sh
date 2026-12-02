#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop20_neural_to_ebpf_jit_distillation"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo " RUNNING PROPOSITION 20 (TRACK 40): NEURAL-TO-eBPF JIT DISTILLATION & VACCINES"
echo "================================================================================"

"${PY_BIN}" "${PROP_DIR}/stage1_generate_zeroday_volumetric_floods.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_and_distill_ebpf_vaccines.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_kernel_promotion_throughput.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
echo "=== EXECUTIVE MARKDOWN REPORT PREVIEW ==="
cat "${PROP_DIR}/results/prop20_results_report.md"