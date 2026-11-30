"""Routing shapes are insufficient to price a populated expert projection."""

import unittest

from perf_modeler.core.engine import PerfModelingPlatform
from perf_modeler.core.routed_expert_service import ConditionalRoutingRequired
from perf_modeler.operator_entry import _kernel_body, evaluate_source
from perf_modeler.schemas.kernel_schema import KernelSpec
from perf_modeler.schemas.profile_schema import HardwareProfile
from pathlib import Path


def tensor(shape, dtype):
    return {"shape": shape, "dtype": dtype}


class RoutedExpertTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hw = HardwareProfile.load_json(
            str(
                Path(__file__).resolve().parents[2]
                / "profiles/c550_operator_profile.json"
            )
        )

    def test_alignment_counts_and_three_mutations_survive_spec_roundtrip(self):
        code = """def pack(ids,slots,blocks,padded):
    torch.ops._moe_C.moe_align_block_size(ids, 3, 4, slots, blocks, padded, None)
    return slots, blocks, padded"""
        inputs = dict(
            ids=tensor([3, 2], "int32"),
            slots=tensor([16], "int32"),
            blocks=tensor([4], "int32"),
            padded=tensor([1], "int32"),
        )
        result = evaluate_source(
            code, inputs, profile=self.hw, include_kernel_spec=True
        )
        self.assertEqual(result["routed_experts"]["valid_padded_rows_range"], [8, 12])
        self.assertIsNone(result["routed_experts"]["group_lengths"])
        inputs["ids"]["sample_indices"] = [0, 1, 0, 1, 2, 0]
        exact = evaluate_source(code, inputs, profile=self.hw, include_kernel_spec=True)
        self.assertEqual(exact["routed_experts"]["group_lengths"], [3, 2, 1])
        self.assertEqual(
            [o["aliases_input"] for o in exact["outputs"]],
            ["slots", "blocks", "padded"],
        )
        sp = KernelSpec.from_dict(exact["kernel_spec"])
        report = PerfModelingPlatform(self.hw).evaluate_kernel(sp)
        body, _ = _kernel_body(sp.candidate_dags[0], report.optimal_strategy, self.hw)
        self.assertAlmostEqual(body, exact["device_body_us"])

    def test_routed_weight_needs_its_own_grid_bound(self):
        from perf_modeler.core.routed_fma import exact_lattice

        request = {
            "reference": "fp64_dot_to_bf16",
            "operand_abs_max": [3, 3],
            "operand_quantum_log2": [0, 0],
        }
        self.assertIsNone(exact_lattice({"k": 256, "weighted": True}, request))
        request.update(route_weight_abs_max=0.5, route_weight_quantum_log2=-4)
        bound = exact_lattice({"k": 256, "weighted": True}, request)
        self.assertEqual(bound["upper_abs_error"], 0)
        self.assertEqual(bound["largest_scaled_integer"], 18432)
        request["operand_abs_max"] = [65536, 65536]
        self.assertIsNone(exact_lattice({"k": 256, "weighted": True}, request))

    def test_grouped_product_keeps_conditional_work_and_never_prices_dense_expert_axis(
        self,
    ):
        source = """def project(x,w,out,weights,slots,blocks,padded):
    return torch.ops.vllm.mctlassEx_fused_moe_bf16_gemm(2,16,32,3,12,2,x,w,out,None,None,None,weights,slots,blocks,padded,False,False)"""
        inputs = dict(
            x=tensor([2, 32], "bf16"),
            w=tensor([3, 16, 32], "bf16"),
            out=tensor([2, 2, 16], "bf16"),
            weights=tensor([2, 2], "fp32"),
            slots=tensor([12], "int32"),
            blocks=tensor([3], "int32"),
            padded=tensor([1], "int32"),
        )
        r = evaluate_source(source, inputs, profile=self.hw, include_kernel_spec=True)
        self.assertIsNone(r["predicted_us"])
        self.assertEqual(r["routed_experts"]["useful_flops"], 2 * 4 * 16 * 32)
        self.assertEqual(r["routed_experts"]["cold_weight_bytes_range"], [1024, 3072])
        with self.assertRaises(ConditionalRoutingRequired) as context:
            PerfModelingPlatform(self.hw).evaluate_kernel(
                KernelSpec.from_dict(r["kernel_spec"])
            )
        self.assertEqual(
            context.exception.forecast["routed_experts"], r["routed_experts"]
        )


if __name__ == "__main__":
    unittest.main()
