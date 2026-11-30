import unittest

from perf_modeler.core.memory_model import _matrix_panel_hbm_bytes
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.validation.qwen_inference_model import QwenInferenceModel


class ProjectionTrafficTest(unittest.TestCase):
    def test_panel_service_depends_on_concurrent_readers_and_cache(self):
        def reads(readers, capacity, mode="independent"):
            return _matrix_panel_hbm_bytes(1000, 4000, readers, 1000, capacity, mode)
        self.assertEqual(reads(1, 250), 4000)
        self.assertEqual(reads(4, 1000), 1000)
        self.assertEqual(reads(4, 250, "refetched"), 4000)
        self.assertEqual(reads(4, 250, "retained"), 1000)
        self.assertGreater(reads(4, 100), reads(4, 250))
        self.assertGreater(reads(2, 250), reads(4, 250))

    def test_source_projection_reports_candidate_and_cache_conditions(self):
        result = evaluate_source("def f(x,w): return x @ w.transpose(-1,-2)",
                                 {"x": {"shape": [3, 23, 256], "dtype": "bf16"},
                                  "w": {"shape": [128, 256], "dtype": "bf16"}})
        self.assertEqual(result["outputs"][0]["shape"], [3, 23, 128])
        matrix = result["matrix_candidate"]
        self.assertIsNone(matrix["framework_default_dispatch"])
        cond = matrix["weight_panel_reuse_scenarios"]
        self.assertLessEqual(cond["retained"]["hbm_bytes"], cond["refetched"]["hbm_bytes"])

    def test_mcblas_partial_sum_grid_is_a_separate_device_stage(self):
        m, n, k, split = 23, 1024, 4096, 3
        sig = {"op": "aten::mm", "input_dims": [[m, k], [k, n]], "input_strides": [[k, 1], [1, k]],
               "input_types": ["c10::BFloat16"] * 2}
        routes = [{"kind": "kernel", "name": "mcblas__Mck_bf16gemm_tn_128x64x256_2m1n8k_256t",
                   "grid": [8, 1, split], "block": [256, 1, 1],
                   "registers_per_thread": 200, "shared_memory_bytes": 32768},
                  {"kind": "kernel", "name": "DevDstElementwiseAdd", "grid": [32, 2, 1], "block": [32, 16, 1]}]
        result = QwenInferenceModel().predict(sig, activities=routes)
        self.assertEqual(len(result["sub_kernel_body_us"]), 2)
        self.assertAlmostEqual(sum(result["sub_kernel_body_us"]), result["device_body_us"], places=2)
        self.assertEqual(result["geometry"]["partial_workspace_bytes"], split * m * n * 4)
        self.assertEqual(result["geometry"]["compiled_resources"]["registers_per_thread"], 200)
        self.assertEqual(result["stages"][1]["stage_id"], "split_k_merge")
