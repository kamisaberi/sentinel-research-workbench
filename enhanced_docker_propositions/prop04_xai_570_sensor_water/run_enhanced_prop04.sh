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
"${PY_BIN}" "${PROP_DIR}/stage5_train_amortized_neural_shapley_xai.py"
"${PY_BIN}" "${PROP_DIR}/stage6_coupled_smearing_stress_and_surgical_quarantine.py"
"${PY_BIN}" "${PROP_DIR}/stage7_real_datasets_finetuned_xai.py"
"${PY_BIN}" "${PROP_DIR}/stage8_compile_prop04_thesis_artifacts.py"

echo ""
cat "${PROP_DIR}/results/prop04_live_results_report.md"
echo ""
cat "${PROP_DIR}/results/prop04_thesis_sota_report.md"