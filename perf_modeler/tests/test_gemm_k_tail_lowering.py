"""Execute the emitted wave consumption loops with counted host operands."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from c550_grouped_pipeline_98731 import render_grouped
from gemm_shared_operand_audit import operand_bank_phases, tile_loads


class SharedKConsumption(unittest.TestCase):
    def test_emitted_grid_and_linear_loops(self):
        cu = render_grouped((ROOT / "scripts/operator_native_panel.cu").read_text())
        helper_and_grid = cu[cu.index("template<int TileK, int StaticK, bool MaskEmpty>"):
                             cu.index("// Each wave MMA fragment consumes")]
        reuse_start = cu.index("} else if constexpr (Reuse) {") + len("} else if constexpr (Reuse) {")
        linear = cu[reuse_start:cu.index("\n            } else {", reuse_start)]
        depth_line = next(line.strip() for line in cu.splitlines() if "const int panel_depth = " in line)
        self.assertEqual(cu.count(depth_line), 2)  # Rolling and grouped consumer bodies.
        program = """
#define __device__
#define __host__
using Word = int;
using Pair = int;
using Acc = int;
int loads, matrix_ops;
template<int W, bool X> Pair operand(const Word*, int, int) { ++loads; return 1; }
template<int Mode> Acc accumulate_bf16(Pair, Pair, Acc a, Acc&) { ++matrix_ops; return a + 1; }
constexpr int gcd_positive(int a, int b) { return b ? gcd_positive(b, a % b) : a; }
""" + helper_and_grid + """
template<int TK, int StaticK, bool MaskEmptyFragments, bool Grid>
bool check(int k) {
    constexpr int waves = 1, fragments = 1, cn = 1, accumulation_mode = 0;
    constexpr bool Xor = false;
    const int owner = 0, lane = 0;
    const Word *a = nullptr, *b = nullptr;
    Acc accum[1] = {}, rounding_errors[1] = {};
    auto needs_mma = [](int tile) { return tile == 0; };
    loads = matrix_ops = 0;
    for (int trip = 0; trip * TK < k; ++trip) {
""" + depth_line + """
        if constexpr (Grid) {
            consume_fragment_grid<TK, Xor, 1, 1, 1, 1, 16, 16, 0>(
                a, b, owner, lane, 0, 0, 16, 16, panel_depth, accum, rounding_errors);
        } else {
""" + linear + """
        }
    }
    const int expected = MaskEmptyFragments ? (k + 15) / 16 : (k + TK - 1) / TK * (TK / 16);
    return loads == 2 * expected && matrix_ops == expected && accum[0] == expected;
}
template<int TK, int K> bool both() {
    return check<TK,K,true,true>(K) && check<TK,K,true,false>(K) &&
           check<TK,0,true,true>(K) && check<TK,0,true,false>(K) &&
           check<TK,K,false,true>(K) && check<TK,0,false,false>(K);
}
int main() {
"""
        for tk in (16, 32, 64, 96):
            for k in (0, 1, 15, 16, 17, 31, 32, 47, 48, 63, 64, 65, 80, 97, 129, 1808):
                program += f"    if (!both<{tk},{k}>()) return 1;\n"
        program += "}"
        with TemporaryDirectory() as tmp:
            source, binary = Path(tmp) / "unittest.cpp", Path(tmp) / "unittest"
            source.write_text(program)
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", str(source), "-o", str(binary)], check=True)
            subprocess.run([str(binary)], check=True)

    def test_fragment_ownership_and_bank_phases(self):
        self.assertEqual(tile_loads(48, 19, 4, 4, 2), (6, 4))
        self.assertEqual(tile_loads(80, 12, 5, 4, 0), (5, 4))
        params = dict(bank_count=32, bank_word_bytes=4, row_phase_lanes=16)
        self.assertEqual(operand_bank_phases(64, True, 32, 32, 8192, params), (2, 2, 2, 2))
        self.assertEqual(operand_bank_phases(64, False, 32, 32, 8192, params), (16, 16, 16, 16))
