import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from perf_modeler.operator_entry import evaluate_source
from perf_modeler.core.row_reduction import packed_reduction_reads

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / 'scripts'


class RowValueMax(unittest.TestCase):
    def test_row_key_kernel_and_strided_outer_axes(self):
        sig = {'shape':[3, 7, 335], 'strides':[3000, 347, 1], 'dtype':'fp32'}
        estimate = evaluate_source('def f(logits):\n    return torch.amax(logits, -1)', {'logits':sig})
        chosen = estimate['selected']
        stage, = chosen['stages']
        row = stage['wave_reduction']
        self.assertEqual(row['primitive'], 'amax')
        self.assertEqual(row['retained_elements_per_lane'], 1)
        self.assertEqual(row['shuffle_steps_per_row'], 6)
        self.assertEqual(row['cta_barriers'], 0)
        self.assertEqual(row['source_load_requests_by_lane_bytes'],
                         packed_reduction_reads(21, 335, 64, row['vector_elements']))
        self.assertEqual(row['source_store_requests_by_lane_bytes'], {4:21})
        self.assertEqual(row['issued_lane_slots_by_unit']['shfl'], 21 * 64 * 6)
        ledger = row['value_max_reduction']
        expected = ((ledger['key_ops_per_value'] + ledger['max_ops_per_value'])
                    * row['max_active_values_per_lane'] + ledger['key_tree_steps']
                    + ledger['decode_ops_per_output'])
        self.assertEqual(row['issued_lane_slots_by_unit']['ialu_u32'], 21 * 64 * expected)
        self.assertEqual(row['outer_shape_strides'], [(3, 3000),(7, 347)])
        self.assertIsNone(estimate['eager_reference']['stages'][0]['wave_reduction'])
        with patch.object(sys, 'path', [str(SCRIPTS), *sys.path]):
            from c550_inference_capture import binding
        plan = {**chosen, 'stage_ctas':[row['grid_blocks']]}
        _, launch = binding(0, {'op':'route_max', 'inputs':{'logits':sig}}, plan)
        self.assertEqual(launch['kernel'], 'wave_value_max')
        self.assertEqual(launch['specialization'],
                         [21, 335, row['rows_per_cta'], row['vector_elements'], 3, 3000, 7, 347])
        self.assertEqual(launch['grid'], math.ceil(21/row['rows_per_cta']))

    def test_native_keys_propagate_nan_and_preserve_signed_zero(self):
        # Compile the same bit mapping used in the GPU kernel as plain C++.
        source = (SCRIPTS / 'operator_inference_tiles.cu').read_text()
        begin = source.index('__device__ unsigned value_max_key(')
        end = source.index('template<int Rows, int Cols', begin)
        native = source[begin:end].replace('__device__', '')
        exercise = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>
static float value(uint32_t bits) { float f; std::memcpy(&f, &bits, 4); return f; }
static uint32_t bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
int main() {
    const uint32_t ordered[] = {0xff800000, 0xff7fffff, 0xbf800000, 0x80000001, 0x80000000,
                                0, 1, 0x3f800000, 0x7f7fffff, 0x7f800000};
    unsigned last = 0;
    for (unsigned b : ordered) {
        auto key = value_max_key(value(b));
        assert(key > last);
        assert(bits(value_from_max_key(key)) == b);
        last = key;
    }
    for (uint32_t b : {0x7f800001u, 0xff800042u, 0x7fc00001u, 0xffc23456u}) {
        unsigned key = value_max_key(value(b));
        assert(key > last);
        unsigned result = bits(value_from_max_key(std::max(last, key)));
        assert((result & 0x7f800000u) == 0x7f800000u && (result & 0x00400000u));
    }
}
"""
        with TemporaryDirectory() as tmp:
            exe = Path(tmp)/'ordered_max'
            subprocess.run(['c++', '-std=c++17', '-x', 'c++', '-', '-o', str(exe)],
                           input=native + exercise, text=True, check=True, capture_output=True)
            subprocess.run([str(exe)], check=True)
