#!/usr/bin/env bash
set -euo pipefail

PROP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WB_ROOT="$(cd "${PROP_DIR}/../.." && pwd)"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

"${PY_BIN}" "${PROP_DIR}/stage0_provision_scenario56.py"
"${PY_BIN}" "${PROP_DIR}/stage1_boot_and_harvest_5g_flood.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_and_distill_5g_vaccine.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_5g_kernel_promotion.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
cat "${PROP_DIR}/results/prop20_live_results_report.md"