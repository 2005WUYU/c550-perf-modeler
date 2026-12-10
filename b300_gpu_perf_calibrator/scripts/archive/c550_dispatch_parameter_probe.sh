#!/usr/bin/env bash
set -eu
py=${PYTHON_BIN:-/opt/conda/bin/python}
source=scripts/c550_dispatch_parameter_probe.cu
flags=(-gcc-version=11 -x maca -std=c++17 -O3)
mxcc "${flags[@]}" -fPIC -shared "$source" -lmcruntime -o dispatch_probe.so
mxcc "${flags[@]}" -maca-device-only -emit-llvm -S "$source" -o dispatch_probe.ll
sha256sum "$source" dispatch_probe.so scripts/c550_dispatch_parameter_probe.py > dispatch_probe.sha256
tar czf dispatch-probe-compiler.tar.gz "$source" dispatch_probe.ll dispatch_probe.sha256
"$py" scripts/c550_dispatch_parameter_probe.py dispatch-probe-raw.json.gz
