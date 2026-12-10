#!/usr/bin/env bash
set -eu
py=${PYTHON_BIN:-/opt/conda/bin/python}
header=$("$py" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "include/ATen/native/cuda/maca_kernels/CUDALoopsArity2.cuh")')
driver=scripts/c550_aten_broadcast_ablation.py
prefix=${1:-broadcast-vendor}
"$py" "$driver" emit "$header" broadcast_vendor.cu
flags=(-gcc-version=11 -x maca -std=c++17 -O3 -fmad=false)
mxcc "${flags[@]}" -fPIC -shared broadcast_vendor.cu -lmcruntime -o broadcast_vendor.so
mxcc "${flags[@]}" -maca-device-only -emit-llvm -S broadcast_vendor.cu -o broadcast_vendor.ll
sha256sum "$header" "$driver" broadcast_vendor.so broadcast_vendor.cu > broadcast_vendor.sha256
tar czf "${prefix}-compiler.tar.gz" broadcast_vendor.cu broadcast_vendor.ll broadcast_vendor.sha256
"$py" "$driver" capture broadcast_vendor.so "${prefix}-raw.json.gz"
