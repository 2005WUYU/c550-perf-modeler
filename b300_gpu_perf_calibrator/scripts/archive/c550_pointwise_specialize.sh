#!/usr/bin/env bash
# Run in the existing campaign scratch containing the original dynamic pointwise.so.
set -eu
python_bin=${PYTHON_BIN:-/opt/conda/bin/python}
plans=${1:-build/operator_evidence/pointwise-mapping-plans.json}
dynamic_library=${2:-pointwise.so}
out=${3:-pointwise-static-raw.json.gz}
driver=scripts/c550_pointwise_mapping.py
source_file=scripts/operator_affine_maca.cu
"$python_bin" "$driver" --plans "$plans" --generate-static-header pointwise_static_layouts.inc
flags=(-gcc-version=11 -x maca -std=c++17 -O3 -fmad=false -DPOINTWISE_STATIC_LAYOUTS -I.)
mxcc "${flags[@]}" -fPIC -shared "$source_file" -lmcruntime -o pointwise_static.so
"$python_bin" "$driver" --plans "$plans" --library "$dynamic_library" --static-library pointwise_static.so --out "$out" --repeats 20

# Preserve compiler evidence for the prologue, loop and address decomposition.
mxcc "${flags[@]}" -maca-device-only -emit-llvm -S "$source_file" -o pointwise_static.ll
sha256sum "$source_file" "$driver" "$dynamic_library" pointwise_static.so pointwise_static_layouts.inc "$plans" > pointwise_static.sha256
tar czf pointwise-static-compiler.tar.gz pointwise_static.ll pointwise_static_layouts.inc pointwise_static.sha256 "$source_file"
