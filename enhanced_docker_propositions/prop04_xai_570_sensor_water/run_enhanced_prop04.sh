#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

"${PY_BIN}" "${PROP_DIR}/stage0_provision_scenario57.py"
"${PY_BIN}" "${PROP_DIR}/stage1_boot_and_harvest_xai_faults.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_isometric_xai_ae.py"
"${PY_BIN}" "${PROP_DIR}/stage3_benchmark_live_xai_vs_baselines.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
cat "${PROP_DIR}/results/prop04_live_results_report.md"