#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
clang++ -O3 -std=c++20 -shared -fPIC \
    -I/home/kami/ccsds-guard/include \
    -I/home/kami/motion-guard/include \
    "${DIR}/aero_motion_c_bridge.cpp" \
    -L/home/kami/ccsds-guard/build -Wl,-rpath,/home/kami/ccsds-guard/build -lccsds_guard \
    -L/home/kami/motion-guard/build -Wl,-rpath,/home/kami/motion-guard/build -lmotion_guard \
    -o "${DIR}/libaero_motion_c_bridge.so"

echo "[PASS] Built ${DIR}/libaero_motion_c_bridge.so"