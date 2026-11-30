import unittest
from dataclasses import replace
from pathlib import Path

from perf_modeler.core.maca_eager_broadcast import maca_broadcast_launch
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.profile_schema import HardwareProfile


def operand(shape, strides, size=4, alignment=128):
    return dict(shape=shape, strides=strides, elem_bytes=size, dtype="bf16" if size==2 else "fp32", alignment=alignment)


class MacaEagerBroadcastTests(unittest.TestCase):
    def test_installed_dispatch_and_tail(self):
        x = operand((79, 1153), (1153, 1))
        row = operand((79, 1), (1, 1))
        channel = operand((1153,), (1,))
        for rhs, kernel in ((row, "elementwise_kernel_2_2_broadcast_uncontiguous"),
                            (channel, "elementwise_kernel_2_2_broadcast")):
            result = maca_broadcast_launch([x, x, rhs], 104)
            self.assertEqual((result["kernel"], result["grid"], result["vector_elements"]),
                             (kernel, [9, 79, 1], 2))
            self.assertEqual(result["tail_elements_per_row"], 1)
        padded = operand((79, 1153), (1280, 1))
        self.assertIsNone(maca_broadcast_launch([padded, padded, channel], 104))

    def test_half_vector_and_block_loop_follow_source(self):
        x = operand((131072, 256), (256, 1), size=2)
        v = operand((256,), (1,), size=2)
        result = maca_broadcast_launch([x, x, v], 104)
        self.assertEqual(result["vector_elements"], 4)
        self.assertEqual(result["rows_per_block"], 8)
        self.assertEqual(result["grid"], [1, 16384, 1])
        unaligned = dict(v, alignment=2)
        self.assertEqual(maca_broadcast_launch([x, x, unaligned], 104)["vector_elements"], 1)

    def test_candidate_has_no_framework_policy(self):
        data = {n: {"shape": s,"dtype":"fp32"} for n,s in (("a",[13,225]),("b",[225]))}
        result = evaluate_source("def f(a,b): return (a+b).relu()", data)
        self.assertEqual(result["eager_reference"]["stages"][0]["framework_dispatch"]["grid"], [3,13,1])
        self.assertTrue(all(s["framework_dispatch"] is None for s in result["selected"]["stages"]))

    def test_probe_only_changes_eager_reference_and_exposes_both_scenarios(self):
        path = Path(__file__).resolve().parents[2] / "profiles/c550_operator_profile.json"
        profile = HardwareProfile.load_json(str(path))
        other = replace(profile, supplement={key: val for key, val in profile.supplement.items()
                                             if key != "launch_dimension_microprobe"})
        inputs = {"a": {"shape": [79, 1153], "dtype": "fp32"},
                  "b": {"shape": [79, 1], "dtype": "fp32"}}
        source = "def f(a,b): return a+b"
        calibrated = evaluate_source(source, inputs, profile=profile)
        geometry_only = evaluate_source(source, inputs, profile=other)
        self.assertEqual(calibrated["optimal_us"], geometry_only["optimal_us"])
        ref = calibrated["eager_reference"]
        scenarios = ref["launch_dimension_scenarios"]
        self.assertEqual(scenarios["device_body_with_calibrated_dimension_increment_us"], ref["device_body_us"])
        self.assertEqual(scenarios["device_body_without_dimension_increment_us"],
                         geometry_only["eager_reference"]["device_body_us"])
