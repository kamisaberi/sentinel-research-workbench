#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop22_live_twin_continual_tabular_mae"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

"${PY_BIN}" "${PROP_DIR}/stage0_provision_scenario52.py"
"${PY_BIN}" "${PROP_DIR}/stage1_boot_and_harvest_drift_streams.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_base_tabular_mae.py"
"${PY_BIN}" "${PROP_DIR}/stage3_run_4regime_continual_ablation.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
cat "${PROP_DIR}/results/prop22_results_report.md"