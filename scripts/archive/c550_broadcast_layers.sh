#!/usr/bin/env bash
set -eu
python_bin=${PYTHON_BIN:-/opt/conda/bin/python}
src=scripts/c550_broadcast_probe.cu
flags=(-gcc-version=11 -x maca -std=c++17 -O3 -fmad=false)
mxcc "${flags[@]}" -fPIC -shared "$src" -lmcruntime -o broadcast.so
mxcc "${flags[@]}" -maca-device-only -emit-llvm -S "$src" -o broadcast.ll
sha256sum "$src" broadcast.so scripts/c550_broadcast_layers.py > broadcast.sha256
tar czf broadcast-compiler.tar.gz broadcast.ll broadcast.sha256 "$src"
"$python_bin" scripts/c550_broadcast_layers.py --library broadcast.so --out broadcast-layers.json.gz --repeats 12
