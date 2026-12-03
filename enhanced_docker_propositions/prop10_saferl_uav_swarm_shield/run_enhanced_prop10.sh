#!/usr/bin/env bash
set -euo pipefail

PROP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WB_ROOT="$(cd "${PROP_DIR}/../.." && pwd)"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

"${PY_BIN}" "${PROP_DIR}/stage0_provision_scenario54.py"
"${PY_BIN}" "${PROP_DIR}/stage1_boot_and_harvest_uav_demos.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_uav_rl_policies.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_live_cbf_shield.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
cat "${PROP_DIR}/results/prop10_live_results_report.md"