#!/usr/bin/env bash
set -euo pipefail
WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"
export PYTHONPATH="${WB_ROOT}:${PROP_DIR}:${PYTHONPATH:-}"
"${PY_BIN}" "${PROP_DIR}/stage0_provision_scenario77.py"
"${PY_BIN}" "${PROP_DIR}/stage1_boot_and_harvest_watermark.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_watermarked_student.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_watermark_robustness.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_report.py"
cat "${PROP_DIR}/results/prop24_enhanced_results_report.md"