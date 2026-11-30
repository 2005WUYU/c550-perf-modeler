import unittest

from perf_modeler.catalog.grouped_complex import split_complex_product
from perf_modeler.schemas.kernel_schema import TensorContract
from perf_modeler.schemas.types import DType


class SplitComplexCosts(unittest.TestCase):
    def test_casts_follow_each_groups_storage_type(self):
        for dtype, expected in [(DType.FP32, 0), (DType.BF16, 4)]:
            with self.subTest(dtype=dtype):
                pairs = []
                for name, heads, storage in [("wide", 3, dtype), ("narrow", 1, DType.FP32)]:
                    pairs.append((TensorContract(name, (7, heads, 22), storage),
                                  TensorContract(name + "_out", (7, heads, 22), storage)))
                coeffs = [TensorContract("cos", (7, 11), dtype),
                          TensorContract("sin", (7, 11), DType.FP32)]
                stage = split_complex_product(pairs, coeffs).stages[0]
                self.assertEqual(stage.op_counts.per_iter_ops["cvt"], expected)
