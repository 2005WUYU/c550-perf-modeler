#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
node=$(hostname)
work=build/supplement/$node
mkdir -p "$work" profiles/nodes/$node
export LD_LIBRARY_PATH=/opt/maca/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
cc=/opt/maca/mxgpu_llvm/bin/mxcc
source_path=c550_supplement_probes/c550_gap_probes.cu
flags=(-gcc-version=11 -x maca -std=c++17 -O3 -I/opt/maca/include)
"$cc" --version > "$work/compiler.txt"
"$cc" "${flags[@]}" "$source_path" -L/opt/maca/lib -Wl,-rpath,/opt/maca/lib -lmcruntime -o build/c550_gap_probes
python3 c550_supplement_probes/extract_isa.py "$work"
build/c550_gap_probes > "$work/raw.json"
python3 c550_supplement_probes/report_supplement.py --node "$node" --work "$work" --root .
