#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop03_whitebox_adversarial_futility"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo " RUNNING PROPOSITION 03 (TRACK 98): WHITE-BOX ADVERSARIAL FUTILITY PROOF"
echo "================================================================================"

"${PY_BIN}" "${PROP_DIR}/stage1_generate_adversarial_corpus.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_target_autoencoders.py"
"${PY_BIN}" "${PROP_DIR}/stage3_run_whitebox_pgd_cw_attacks.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
echo "=== EXECUTIVE MARKDOWN REPORT PREVIEW ==="
cat "${PROP_DIR}/results/prop03_results_report.md"