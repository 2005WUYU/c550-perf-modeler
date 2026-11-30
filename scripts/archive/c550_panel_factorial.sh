#!/usr/bin/env bash
set -eu
py=${PYTHON_BIN:-/opt/conda/bin/python}
archive=$1
driver=scripts/c550_panel_factorial.py
"$py" "$driver" emit "$archive" panel_factorial.cu
flags=(-gcc-version=11 -x maca -std=c++17 -O3)
mxcc "${flags[@]}" -fPIC -shared panel_factorial.cu -lmcruntime -o panel_factorial.so
mxcc "${flags[@]}" -maca-device-only -emit-llvm -S panel_factorial.cu -o panel_factorial.ll
extra=()
if mxcc "${flags[@]}" -maca-device-only -S panel_factorial.cu -o panel_factorial.s 2>panel_factorial_isa.log; then
    echo 0 > panel_factorial_isa.status
    extra+=(panel_factorial.s)
else
    echo "$?" > panel_factorial_isa.status
fi
sha256sum "$archive" "$driver" panel_factorial.so panel_factorial.cu > panel_factorial.sha256
tar czf panel-factorial-compiler.tgz panel_factorial.so panel_factorial.cu panel_factorial.ll panel_factorial_isa.status panel_factorial_isa.log panel_factorial.sha256 "${extra[@]}"
"$py" "$driver" capture panel_factorial.so panel-factorial-raw.json.gz
