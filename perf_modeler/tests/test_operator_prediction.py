"""算子时间线、独立行分块与张量口径的回归例。"""

import unittest
from pathlib import Path

from perf_modeler.extractor import InputSpec, extract_kernel_spec
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.validation.operator_prediction import predict_operator
from scripts.c550_operator_round import cases_for_seed


class OperatorPredictionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[2] / "profiles" / "c550_measured_profile.json"
        cls.profile = HardwareProfile.load_json(str(path))

    def test_row_reduction_schedule_is_representable(self):
        spec = extract_kernel_spec(lambda x: x.sum(-1), [InputSpec((96, 1024))])
        dag = spec.candidate_dags[0]
        outer, inner = dag.axes
        self.assertIn(1, outer.tile_candidates)
        self.assertIn(64, outer.tile_candidates)
        self.assertEqual(dag.stages[0].reduction_axes, (inner.name,))
        self.assertEqual(dag.split_k_candidates, (1,))

    def test_timeline_counts_kernel_bodies_and_inter_kernel_gap_separately(self):
        shapes = [(173, 257), (257,), (257,)]
        separate = predict_operator("mul_add", shapes, "float32", self.profile)
        fused = predict_operator("fused_mul_add", shapes, "float32", self.profile)
        first, second = separate["events"]
        self.assertAlmostEqual(separate["predicted_us"], first["duration_us"] + second["duration_us"])
        self.assertAlmostEqual(second["start_us"] - first["duration_us"], self.profile.quota.launch_overhead_device_us)
        self.assertAlmostEqual(second["start_us"] + second["duration_us"], separate["timeline_span_us"])
        self.assertEqual(len(fused["events"]), 1)
        self.assertEqual(fused["timeline_span_us"], fused["predicted_us"])
        self.assertEqual(fused["input_footprint_bytes"], [173 * 257 * 4, 257 * 4, 257 * 4])

    def test_contraction_and_broadcast_shape_accounting(self):
        cases = [
            ("add", [(7, 1), (1, 19)], [7, 19]),
            ("mul", [(17, 31), (31,)], [17, 31]),
            ("mm", [(13, 48), (48, 29)], [13, 29]),
            ("sum", [(3, 13, 801)], [3, 13]),
            ("softmax", [(17, 769)], [17, 769]),
        ]
        for op, shapes, output in cases:
            with self.subTest(op=op):
                result = predict_operator(op, shapes, "bf16", self.profile)
                self.assertEqual(result["output_shape"], output)
                event, = result["events"]
                self.assertEqual(event["start_us"], 0)
                self.assertGreater(event["duration_us"], 0)
                self.assertIn("memory", event["details"]["resource_service_us"])

    def test_float_work_and_integer_pipeline_work_have_separate_units(self):
        cases = [
            ("fused_mul_add", [(11, 79), (79,), (79,)], "fp32", "valu_f32", 2 * 11 * 79),
            ("mm", [(13, 48), (48, 29)], "bf16", "mma_bf16", 2 * 13 * 48 * 29),
            ("mm", [(32, 128), (128, 64)], "int8", "mma_i8", 0),
            ("mm", [(1, 128), (128, 64)], "int8", "vfma_f32", 0),
            ("add", [(17, 77), (77,)], "int32", "ialu_u32", 0),
        ]
        for op, shapes, dtype, unit, flops in cases:
            with self.subTest(op=op, dtype=dtype):
                result = predict_operator(op, shapes, dtype, self.profile)
                detail = result["events"][0]["details"]
                self.assertEqual(detail["estimated_logical_flops"], flops)
                self.assertAlmostEqual(detail["estimated_flops_per_hbm_byte"],
                                       flops / detail["estimated_hbm_bytes"], places=3)
                work = detail["estimated_work_by_unit"]
                self.assertGreater(work[unit], 0)
                if op == "fused_mul_add":
                    self.assertGreater(work["ialu_u32"], 0)
                if unit == "mma_i8":
                    self.assertEqual(work[unit], 2 * 32 * 128 * 64)
                    self.assertGreater(detail["resource_service_us"]["compute"], 0)

    def test_fma_and_scaled_add_count_semantic_flops_when_fused(self):
        source = ("def f(x):\n"
                  "    y = torch.addcmul(x, x, x, value=3)\n"
                  "    return torch.add(y, x, alpha=2)")
        result = evaluate_source(source, {"x": {"shape": [37], "dtype": "fp32"}})
        stages = result["selected"]["stages"]
        self.assertEqual(sum(stage["logical_flops"] for stage in stages), (3 + 2) * 37)

    def test_contiguous_views_share_the_same_last_axis_reduction(self):
        for op in ("sum", "softmax"):
            expanded = predict_operator(op, [(1, 3, 47, 1024)], "fp32", self.profile)
            flat = predict_operator(op, [(141, 1024)], "fp32", self.profile)
            self.assertEqual(expanded["events"], flat["events"])
            self.assertEqual(expanded["input_footprint_bytes"], flat["input_footprint_bytes"])

    def test_seeded_elementwise_and_row_reduction_plans(self):
        for seed in (17, 241):
            for op, shapes, dtype in cases_for_seed(seed):
                if op in {"linear", "d2d"}:
                    continue
                with self.subTest(seed=seed, op=op, shapes=shapes):
                    result = predict_operator(op, shapes, dtype, self.profile)
                    expected_shape = shapes[0][:-1] if op == "sum" else shapes[0]
                    self.assertEqual(result["output_shape"], expected_shape)
                    self.assertEqual(len(result["events"]), 2 if op == "mul_add" else 1)
