#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

"${PY_BIN}" "${PROP_DIR}/stage0_provision_scenario58.py"
"${PY_BIN}" "${PROP_DIR}/stage1_boot_and_harvest_openset_scada.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_dual_entropy_net.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_ood_and_honeynet_triage.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"
"${PY_BIN}" "${PROP_DIR}/stage5_sota_ood_models_and_conformal.py"
"${PY_BIN}" "${PROP_DIR}/stage6_hard_near_ood_and_honeynet_ablation.py"
"${PY_BIN}" "${PROP_DIR}/stage7_real_ics_datasets_and_wire_ood.py"
"${PY_BIN}" "${PROP_DIR}/stage8_compile_thesis_tables_and_figures.py"

echo ""
cat "${PROP_DIR}/results/prop05_live_results_report.md"
echo ""
cat "${PROP_DIR}/results/prop05_thesis_sota_report.md"