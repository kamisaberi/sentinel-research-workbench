#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

"${PY_BIN}" "${PROP_DIR}/stage0_provision_scenario63.py"
"${PY_BIN}" "${PROP_DIR}/stage1_boot_and_harvest_universal_ttb.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_universal_survival_models.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_ttb_cindex_and_jerk.py"
"${PY_BIN}" "${PROP_DIR}/stage5_ablation_and_stress_tests.py"
"${PY_BIN}" "${PROP_DIR}/stage6_closed_loop_cbf_mitigation.py"
"${PY_BIN}" "${PROP_DIR}/stage7_real_datasets_and_sota_survival.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
cat "${PROP_DIR}/results/prop17_sub4_results_report.md"