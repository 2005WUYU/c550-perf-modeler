"""The void-returning dispatcher child mutates two disjoint fields of one cache."""

import sys
from copy import deepcopy
from pathlib import Path
import unittest

from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from vllm_fused_contracts import lower_fused


def entry(pages, page_size, heads, width, source_rows, slot_count, field_stride):
    def tensor(shape, strides, alias, offset=0, dtype="torch.bfloat16"):
        return dict(shape=shape, stride=strides, dtype=dtype, device="cuda:0", alias=alias, offset=offset)

    token_stride = field_stride * heads
    strides = [page_size * token_stride, token_stride, field_stride, 1]
    shape = [pages, page_size, heads, width]
    source_shape = [source_rows, heads, width]
    key = tensor(source_shape, [heads * width, width, 1], 0)
    value = tensor(source_shape, [heads * width + 13, width, 1], 1, 7)
    k_cache = tensor(shape, strides, 2, 11)
    v_cache = tensor(shape, strides, 2, 11 + width)
    slots = tensor([slot_count], [1], 3, dtype="torch.int64")
    scale = tensor([], [], 4, dtype="torch.float32")
    return {
        "schema": "_C_cache_ops::reshape_and_cache_flash(",
        "args": [key, value, k_cache, v_cache, slots, "auto", scale, scale],
        "writes": ["key_cache", "value_cache"], "outputs": None, "kwargs": {},
    }


class CacheChild(unittest.TestCase):
    def test_full_and_padded_sources(self):
        for params in ((3, 5, 2, 7, 4, 4, 14), (7, 3, 4, 5, 9, 6, 16), (1, 9, 1, 3, 11, 2, 6)):
            with self.subTest(params=params):
                e = entry(*params)
                r = lower_fused(e)
                pages, page, heads, width, source, slots, pitch = params
                self.assertEqual(r["inputs"]["key"]["shape"], [source, heads, width])
                self.assertEqual(r["outputs"]["shape"], [pages, heads, page, 2 * width])
                self.assertEqual(r["outputs"]["offset_elements"], e["args"][2]["offset"])
                self.assertEqual(r["outputs"]["strides"], [page * pitch * heads, pitch, pitch * heads, 1])
                spec = extract_kernel_spec(read_tensor_function(r["code"]), r["inputs"])
                dag = next(d for d in spec.candidate_dags if d.dag_id == "masked_indexed_writes")
                self.assertEqual([a.extent for a in dag.axes], [slots, heads, width])
                self.assertEqual([a.tensor_name for a in dag.stages[0].accesses if a.access_mode == "write"],
                                 ["cache", "cache"])

    def test_incompatible_views_give_the_reason(self):
        original = entry(2, 3, 2, 4, 7, 5, 8)
        for key, value, message in (("alias", 7, "same storage"), ("offset", 16, "adjacent"),
                                    ("stride", [60, 20, 9, 1], "strides")):
            e = deepcopy(original)
            e["args"][3][key] = value
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, message):
                lower_fused(e)
        with self.assertRaisesRegex(ValueError, "overlap across"):
            lower_fused(entry(2, 3, 2, 4, 7, 5, 5))
