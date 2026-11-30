#!/usr/bin/env bash
# NVIDIA H200 (sm_90a) 一键编译、SASS 核验与硬件校准采集脚本
# 用法:
#   bash run_h200_calibration.sh               # 跑完整流程 (编译 + SASS核验 + 快速冒烟 + 完整校准 + 参数拟合)
#   bash run_h200_calibration.sh --quick-only  # 仅跑编译 + SASS核验 + 快速冒烟校准
#   DEVICE_ID=1 bash run_h200_calibration.sh   # 指定 GPU 卡号

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DEVICE_ID="${DEVICE_ID:-0}"
GPU_ARCH="${GPU_ARCH:-sm_90a}"
QUICK_ONLY=0

for arg in "$@"; do
    case "$arg" in
        --quick-only)
            QUICK_ONLY=1
            ;;
        *)
            echo "[ERROR] Unknown argument: $arg" >&2
            echo "Usage: bash $0 [--quick-only]" >&2
            exit 1
            ;;
    esac
done

echo "================================================================"
echo " [1/5] Checking NVIDIA GPU & CUDA Toolchain Environment"
echo "================================================================"
command -v nvcc >/dev/null 2>&1 || { echo "[ERROR] nvcc not found in PATH."; exit 1; }
command -v cuobjdump >/dev/null 2>&1 || { echo "[ERROR] cuobjdump not found in PATH."; exit 1; }
nvcc --version
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,driver_version,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv
fi

echo ""
echo "================================================================"
echo " [2/5] Building 17 CUDA Translation Units (GPU_ARCH=${GPU_ARCH})"
echo "================================================================"
NPROC="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)"
make clean
make -j"${NPROC}" GPU_ARCH="${GPU_ARCH}"

echo ""
echo "================================================================"
echo " [3/5] Running 100% Template-Instance Static SASS Verification"
echo "================================================================"
make verify-isa GPU_ARCH="${GPU_ARCH}"

echo ""
echo "================================================================"
echo " [4/5] Running Quick Smoke Calibration (DEVICE_ID=${DEVICE_ID})"
echo "================================================================"
make run-quick DEVICE_ID="${DEVICE_ID}" GPU_ARCH="${GPU_ARCH}"

if [[ "${QUICK_ONLY}" -eq 1 ]]; then
    echo ""
    echo "[DONE] Quick calibration finished: profiles/h200_quick_profile.json"
    exit 0
fi

echo ""
echo "================================================================"
echo " [5/5] Running Full Precision Calibration & White-Box Fitting"
echo "================================================================"
make run-full DEVICE_ID="${DEVICE_ID}" GPU_ARCH="${GPU_ARCH}"
make fit-h200-profile

echo ""
echo "================================================================"
echo " [ALL DONE] H200 Calibration Artifacts Ready:"
echo "   1. Raw Calibrated Profile : profiles/h200_sm90a_profile.json"
echo "   2. Modeler Fitted Profile : profiles/h200_modeler_profile.json"
echo "   3. Quick Smoke Snapshot   : profiles/h200_quick_profile.json"
echo "================================================================"
