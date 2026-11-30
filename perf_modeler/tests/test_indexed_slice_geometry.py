"""Independent read and write line footprints of indexed tensor slices."""

import unittest
from perf_modeler.core.memory_model import indexed_slice_geometry
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.schemas.kernel_schema import KernelSpec, TensorContract
from perf_modeler.schemas.types import DType


class IndexedSliceTest(unittest.TestCase):
    def test_compact_physical_subspace_is_independent_of_axis_order(self):
        for axis, shape, strides in [
            (0, (59, 4, 128), (3072, 128, 1)),
            (1, (4, 59, 128), (128, 3072, 1)),
        ]:
            tensor = TensorContract("x", shape, DType.BF16, physical_strides=strides)
            self.assertEqual(indexed_slice_geometry(tensor, axis, 64), (1024, 1.0))

    def test_line_crossings_follow_physical_row_phases(self):
        # Each 80-byte slice starts at a different 64-byte-line phase.
        tensor = TensorContract("x", (5, 2, 20), DType.BF16, physical_strides=(41, 20, 1))
        lines = sum(((row * 82) % 64 + 80 + 63) // 64 for row in range(5))
        self.assertEqual(indexed_slice_geometry(tensor, 0, 64), (80, 400 / (lines * 64)))
        # The head dimension contains padding: a full row is no longer one physical run.
        tensor.physical_strides = (89, 29, 1)
        self.assertEqual(indexed_slice_geometry(tensor, 0, 64), (40, 1.0))

    def test_serialization_preserves_operand_direction_and_slice_axis(self):
        fields = {
            "dst": {"shape": [3, 18, 24], "dtype": "bf16", "strides": [24, 72, 1]},
            "slots": {"shape": [6], "dtype": "int64"},
            "src": {"shape": [3, 6, 24], "dtype": "bf16", "strides": [24, 360, 1]},
        }
        fn = read_tensor_function("def op(dst, slots, src):\n    return dst.index_copy_(1, slots, src)")
        spec = extract_kernel_spec(fn, fields)
        for form in (spec, KernelSpec.from_dict(spec.to_dict())):
            (stage,) = form.candidate_dags[0].stages
            accesses = {x.tensor_name: (x.access_mode, x.slice_dim) for x in stage.accesses}
            self.assertEqual(accesses, {"dst": ("write", 1), "slots": ("read", None), "src": ("read", 1)})


if __name__ == "__main__":
    unittest.main()
