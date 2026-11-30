import unittest

from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.kernel_schema import KernelSpec
from perf_modeler.core.roundoff import scalar_fma_bound


class DotRoundoffTest(unittest.TestCase):
    def run_dot(self, *args, **kw):
        return evaluate_source(
            "def fn(x,w):\n    return F.linear(x,w)",
            {"x": {"shape": [7, 65], "dtype": "bf16"}, "w": {"shape": [13, 65], "dtype": "bf16"}},
            outputs={"shape": [7, 13], "dtype": "bf16"},
            precision=dict(*args, **kw),
            include_kernel_spec=True,
        )

    def test_uncertified_mma_is_pruned_before_timing(self):
        domain = {
            "reference": "fp64_dot_to_bf16",
            "operand_abs_max": [0.25, 0.25],
            "operand_quantum_log2": [-8, -8],
        }
        result = self.run_dot(rtol=0, atol=0, dot_roundoff=domain)
        self.assertEqual(result["selected"]["dag"], "sequential_fma32_bf16")
        self.assertEqual(result["numerical_admission"]["upper_abs_error"], 0)
        saved = KernelSpec.from_dict(result["kernel_spec"])
        self.assertEqual(saved.tags["dot_roundoff"], domain)
        self.assertEqual(saved.tags["validation_tolerances"], {"atol": 0, "rtol": 0})

    def test_direct_kernelspec_materializes_certified_fma(self):
        from pathlib import Path
        from perf_modeler.core.engine import PerfModelingPlatform
        from perf_modeler.schemas.profile_schema import HardwareProfile

        spec = KernelSpec.from_dict(self.run_dot()["kernel_spec"])
        spec.tags["validation_tolerances"] = {"atol": 0, "rtol": 0}
        spec.tags["dot_roundoff"] = {
            "reference": "exact_dot_to_bf16",
            "operand_abs_max": [0.25, 0.25],
            "operand_quantum_log2": [-8, -8],
        }
        profile_path = Path(__file__).resolve().parents[2] / "profiles/c550_operator_profile.json"
        platform = PerfModelingPlatform(HardwareProfile.load_json(str(profile_path)))
        result = platform.evaluate_kernel(spec)
        self.assertEqual(result.optimal_strategy.strategy.dag_id, "sequential_fma32_bf16")
        self.assertEqual(len(spec.candidate_dags), 1)

    def test_unbounded_gemm_and_shape_only_legacy(self):
        strict = self.run_dot(atol=1e-5, rtol=0.016, dot_roundoff={"reference": "exact_dot_to_bf16"})
        self.assertEqual(strict["prediction_status"], "no_certified_strategy")
        self.assertIn("ROUNDING_COUNTEREXAMPLE", strict["numerical_admission"]["reasons"])
        self.assertIsNone(strict["device_body_us"])
        inferred = self.run_dot(atol=1e-5, rtol=0.016)
        self.assertEqual(inferred["prediction_status"], "no_certified_strategy")
        self.assertTrue(inferred["numerical_admission"]["candidates"])
        self.assertIsNotNone(self.run_dot(min_acc_dtype="fp32")["device_body_us"])

    def test_quantum_subnormal_and_nonexact(self):
        self.assertIsNone(
            scalar_fma_bound(512, {"operand_abs_max": [1, 1], "operand_quantum_log2": [-127, 0]})
        )
        self.assertGreater(
            scalar_fma_bound(512, {"operand_abs_max": [1, 1], "operand_quantum_log2": [-12, -12]}), 0
        )
