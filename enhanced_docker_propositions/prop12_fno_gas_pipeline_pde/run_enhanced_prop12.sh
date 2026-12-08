#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

"${PY_BIN}" "${PROP_DIR}/stage0_provision_scenario65.py"
"${PY_BIN}" "${PROP_DIR}/stage1_boot_and_harvest_gas_pde.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_fno_pipeline.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_fno_ablation.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_report.py"

echo ""
cat "${PROP_DIR}/results/prop12_enhanced_results_report.md"