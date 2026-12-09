#!/usr/bin/env bash
set -euo pipefail
WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"
export PYTHONPATH="${WB_ROOT}:${PROP_DIR}:${PYTHONPATH:-}"
"${PY_BIN}" "${PROP_DIR}/stage0_provision_scenario78.py"
"${PY_BIN}" "${PROP_DIR}/stage1_boot_and_harvest_trism_cbf.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_copilot_governor.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_trism_cbf_safety.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_report.py"
cat "${PROP_DIR}/results/prop26_enhanced_results_report.md"