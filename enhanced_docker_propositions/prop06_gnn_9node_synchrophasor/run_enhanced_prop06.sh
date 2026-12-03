#!/usr/bin/env bash
set -euo pipefail

PROP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WB_ROOT="$(cd "${PROP_DIR}/../.." && pwd)"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

"${PY_BIN}" "${PROP_DIR}/stage0_provision_scenario53.py"
"${PY_BIN}" "${PROP_DIR}/stage1_boot_and_harvest_graph_stream.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_spatiotemporal_gnn.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_graph_ablation.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
cat "${PROP_DIR}/results/prop06_live_results_report.md"