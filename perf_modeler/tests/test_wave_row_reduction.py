import unittest

from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.core.row_reduction import packed_reduction_reads
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.types import ReductionPolicy


class WaveRowTest(unittest.TestCase):
    def test_exact_index_uses_key_and_first_index_trees(self):
        report = evaluate_source("def f(a):\n    return a.argmax(-1)", {"a": {"shape": [37, 333], "dtype": "fp32"}})
        row = report["selected"]["stages"][0]["wave_reduction"]
        self.assertEqual(row["indexed_reduction"]["returned_index_bits"], 64)
        self.assertEqual(row["indexed_reduction"]["index_bits_in_wave"], 32)
        self.assertEqual((row["shuffle_steps_per_row"], row["write_bytes"], row["cta_barriers"]), (12, 37 * 8, 0))
        self.assertAlmostEqual(row["in_kernel_service_us"] + row["empty_kernel_body_us"], row["body_us"])
        self.assertIsNone(report["eager_reference"]["stages"][0]["wave_reduction"])

    def test_owned_row_keeps_framework_reference_separate(self):
        report = evaluate_source("def op(x):\n    return x.softmax(-1)", {"x": {"shape": [7, 6, 113], "dtype": "fp32"}})
        stage, = report["selected"]["stages"]
        wave = stage["wave_reduction"]
        self.assertEqual((wave["rows"], wave["columns"], wave["cta_barriers"]), (42, 113, 0))
        self.assertEqual(wave["shuffle_steps_per_row"], 12)
        self.assertEqual(wave["read_bytes"], wave["write_bytes"])
        width = wave["vector_elements"]
        groups, tail = divmod(113, 64 * width)
        self.assertEqual(wave["max_active_values_per_lane"], groups * width + min(tail, width))
        self.assertEqual(report["selected"]["occupancy"]["shared_mem_bytes_per_block"], 0)
        self.assertIsNone(report["eager_reference"]["stages"][0]["wave_reduction"])

    def test_sum_mean_have_one_tree_and_one_returned_scalar(self):
        for op in ("sum", "mean"):
            report = evaluate_source(f"def op(x):\n    return x.{op}(-1)", {"x": {"shape": [5, 9, 32], "dtype": "fp32"}})
            stage, = report["selected"]["stages"]
            self.assertEqual((stage["wave_reduction"]["shuffle_steps_per_row"], stage["wave_reduction"]["write_bytes"]), (6, 180))

    def test_full_lane_vectors_and_scalar_tail_have_separate_issues(self):
        # Three tail elements occupy three lanes of one scalar instruction.
        self.assertEqual(packed_reduction_reads(9, 64*4 + 3, 64, 4), {16: 9, 4: 9})
        self.assertEqual(packed_reduction_reads(5, 64*2 + 2, 64, 2), {8: 10})
        self.assertEqual(packed_reduction_reads(9, 3, 64, 4), {4: 9})
        self.assertEqual(packed_reduction_reads(5, 73, 32, 1), {4: 15})

    def test_odd_stride_mean_reports_ordinary_compiler_separately(self):
        report = evaluate_source("def f(x):\n    return x.mean(-1)", {"x":{"shape":[41,1281],"dtype":"fp32"}})
        stage = report["selected"]["stages"][0]["wave_reduction"]
        self.assertEqual(stage["load_lowering"], "fp32_aligned_vector_with_lane_tail")
        width = stage["vector_elements"]
        self.assertEqual(stage["wave_load_requests"], sum(packed_reduction_reads(41,1281,64,width).values()))
        self.assertIn("source_guarded_reads_by_lane_bytes", stage["ordinary_compiler_comparison"])

    def test_inputs_without_a_contiguous_row_or_fp32_exp_stay_on_prior_paths(self):
        for dtype, expression in (("fp32", "x.sum(0)"), ("fp32", "x.T.softmax(-1)"), ("bf16", "x.softmax(-1)")):
            spec = extract_kernel_spec(read_tensor_function("def f(x):\n    return " + expression),
                                       {"x": {"shape": [8, 32], "dtype": dtype}})
            self.assertTrue(all(p.reduction_policy != ReductionPolicy.WAVE_PER_ROW for p in generate_candidate_strategies(spec)))

    def test_missing_shuffle_does_not_require_an_extra_user_parameter(self):
        spec = extract_kernel_spec(read_tensor_function("def uniform(a):\n    return a.softmax(-1)"),
                                   {"a": {"shape": [7, 24], "dtype": "fp32"}})
        self.assertTrue(all(p.reduction_policy != ReductionPolicy.WAVE_PER_ROW
                            for p in generate_candidate_strategies(spec, available_units={"valu_f32"})))
        points = generate_candidate_strategies(spec, wave_size=32)
        self.assertTrue(any(p.reduction_policy == ReductionPolicy.WAVE_PER_ROW for p in points))
