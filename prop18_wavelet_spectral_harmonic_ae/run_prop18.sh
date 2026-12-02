#!/usr/bin/env bash
set -euo pipefail

WB_ROOT="/home/kami/sentinel-research-workbench"
PROP_DIR="${WB_ROOT}/prop18_wavelet_spectral_harmonic_ae"
PY_BIN="/opt/sentinel-stack/venv/bin/python3"

export PYTHONPATH="${WB_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo " RUNNING PROPOSITION 18 (TRACK 63): WAVELET & SPECTRAL DEEP AUTOENCODERS"
echo "================================================================================"

"${PY_BIN}" "${PROP_DIR}/stage1_generate_subcycle_harmonic_waveforms.py"
"${PY_BIN}" "${PROP_DIR}/stage2_train_wavelet_spectral_autoencoders.py"
"${PY_BIN}" "${PROP_DIR}/stage3_evaluate_harmonic_snr_ablation.py"
"${PY_BIN}" "${PROP_DIR}/stage4_compile_latex_and_figures.py"

echo ""
echo "=== EXECUTIVE MARKDOWN REPORT PREVIEW ==="
cat "${PROP_DIR}/results/prop18_results_report.md"