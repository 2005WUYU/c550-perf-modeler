"""Round 98994 C550 single-operator physics fixes, numerical precision contracts, silicon verification, and PCIe DMA exclusion."""

import ast
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
import unittest

from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import DType


ROOT = Path(__file__).resolve().parents[2]
OPERATOR_PROFILE_PATH = ROOT / "profiles/c550_operator_profile.json"
MEASURED_PROFILE_PATH = ROOT / "profiles/c550_measured_profile.json"
EXPECTED_C550_PROFILE_SHA256 = "94d67b3324fbc2ffde0f4e75227f88d376294b42d95bd55b3760c8da3f430dc5"
ACCURATE_CATEGORIES = {
    "cat1_strategy_match",
    "cat2_faster_verified",
    "cat3_closed_time_match",
    "cat4_non_strategy_limit",
}


class Round98994C550SingleOpPrecisionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.profile = HardwareProfile.load_json(str(OPERATOR_PROFILE_PATH))

    def test_numerical_precision_contracts_and_downgrade_rejection(self) -> None:
        moe_code = "def f(x, out):\n    return out.copy_(x.float().sum(dim=1).to(out.dtype))"
        moe_inputs = {
            "x": {"shape": [166, 8, 2048], "dtype": "bf16"},
            "out": {"shape": [166, 2048], "dtype": "bf16"},
        }
        moe_rep = evaluate_source(
            moe_code,
            moe_inputs,
            outputs={"shape": [166, 2048], "dtype": "bf16"},
            profile=self.profile,
            include_kernel_spec=False,
        )
        moe_st = moe_rep["selected"]["strategy"]
        self.assertEqual(moe_st["mul_dtype"], "fp32")
        self.assertEqual(moe_st["acc_dtype"], "fp32")

        rms_code = (
            "def f(x, weight):\n"
            "    x_f = x.float()\n"
            "    return (x_f * torch.rsqrt((x_f * x_f).mean(-1, keepdim=True) + 1e-6) * weight.float()).to(x.dtype)"
        )
        rms_rep = evaluate_source(
            rms_code,
            {"x": {"shape": [282, 2, 128], "dtype": "bf16", "strides": [2560, 128, 1]}, "weight": {"shape": [128], "dtype": "bf16"}},
            profile=self.profile,
            include_kernel_spec=False,
        )
        rms_st = rms_rep["selected"]["strategy"]
        self.assertEqual(rms_st["mul_dtype"], "fp32")
        self.assertEqual(rms_st["acc_dtype"], "fp32")
        self.assertEqual(rms_rep["selected"]["dag"], "row_resident_epilogue")
        self.assertEqual(dict(rms_st["tile_sizes"])["rows"], 4)

        spec = extract_kernel_spec(read_tensor_function(moe_code), moe_inputs)
        dag = next(d for d in spec.candidate_dags if d.dag_id == "direct_destination_store")
        valid_fp32 = next(
            s for s in generate_candidate_strategies(spec)
            if s.dag_id == "direct_destination_store" and s.acc_dtype == DType.FP32
        )
        downgraded_bf16 = replace(valid_fp32, acc_dtype=DType.BF16)
        ok, code, _, _ = check_constraints_and_occupancy(spec, dag, downgraded_bf16, self.profile)
        self.assertFalse(ok)
        self.assertEqual(code, "ACC_PRECISION_CONTRACT_VIOLATION")

    def test_first_principles_fixes_write_only_indirect_fill_and_moe_sum(self) -> None:
        zeros_rep = evaluate_source(
            "def f():\n    return torch.zeros((4,), dtype=torch.int64, device='cuda')",
            {},
            profile=self.profile,
            include_kernel_spec=False,
        )
        arange_rep = evaluate_source(
            "def f():\n    return torch.arange(5, dtype=torch.int64, device='cuda')",
            {},
            profile=self.profile,
            include_kernel_spec=False,
        )
        new_ones_rep = evaluate_source(
            "def f(x0):\n    return x0.new_ones((4,), dtype=torch.int32)",
            {"x0": {"shape": [1], "dtype": "int32", "strides": [1]}},
            profile=self.profile,
            include_kernel_spec=False,
        )
        for rep in (zeros_rep, arange_rep, new_ones_rep):
            self.assertAlmostEqual(float(rep["device_body_us"]), 2.052, places=3)

        fill_59 = evaluate_source(
            "def operator(x0):\n    return x0.fill_(True)",
            {"x0": {"shape": [59], "dtype": "bool"}},
            profile=self.profile,
            include_kernel_spec=False,
        )
        self.assertEqual(fill_59["selected"]["strategy"]["block_threads"], 128)
        self.assertEqual(fill_59["selected"]["strategy"]["vector_width_bytes"], 16)
        self.assertAlmostEqual(float(fill_59["device_body_us"]), 2.052, places=3)

        sa_code = (
            "def select_angles(positions, table):\n"
            "    n = positions.shape[1]\n"
            "    half = table.shape[1] // 2\n"
            "    ids = torch.where(positions < 0, positions + table.shape[0], positions)\n"
            "    rows = torch.nn.functional.embedding(ids, table)\n"
            "    c, s = torch.split(rows, half, dim=-1)\n"
            "    c_front = torch.cat((c[0,:,0:60:3].unsqueeze(-1), c[1,:,1:60:3].unsqueeze(-1), c[2,:,2:60:3].unsqueeze(-1)), dim=-1)\n"
            "    s_front = torch.cat((s[0,:,0:60:3].unsqueeze(-1), s[1,:,1:60:3].unsqueeze(-1), s[2,:,2:60:3].unsqueeze(-1)), dim=-1)\n"
            "    return torch.cat((c_front.reshape(n,60), c[0,:,60:]), dim=-1), torch.cat((s_front.reshape(n,60), s[0,:,60:]), dim=-1)"
        )
        for m, native_us in ((112, 2.816), (187, 2.816), (282, 2.944)):
            sa_res = evaluate_source(
                sa_code,
                {"positions": {"shape": [3, m], "dtype": "int64", "strides": [2049, 1]}, "table": {"shape": [1048576, 128], "dtype": "bf16"}},
                profile=self.profile,
                include_kernel_spec=False,
            )
            ape = abs(float(sa_res["device_body_us"]) - native_us) / native_us * 100.0
            self.assertLessEqual(ape, 15.0)

        moe_rep = evaluate_source(
            "def f(x, out):\n    return out.copy_(x.float().sum(dim=1).to(out.dtype))",
            {"x": {"shape": [166, 8, 2048], "dtype": "bf16"}, "out": {"shape": [166, 2048], "dtype": "bf16"}},
            outputs={"shape": [166, 2048], "dtype": "bf16"},
            profile=self.profile,
            include_kernel_spec=False,
        )
        moe_st = moe_rep["selected"]["strategy"]
        self.assertEqual(dict(moe_st["tile_sizes"])["P0_166"], 1)
        self.assertGreater(moe_rep["selected"]["stages"][0]["grid_blocks"], self.profile.quota.cu_count)
        self.assertEqual(moe_st["mul_dtype"], "fp32")
        self.assertEqual(moe_st["acc_dtype"], "fp32")

    def test_eval_98994_silicon_verification_and_precision(self) -> None:
        payload = json.loads((ROOT / "build/operator_rounds/eval-98994.json").read_text(encoding="utf8"))
        self.assertEqual(payload["round_id"], "eval-98994")
        replay_cases = payload["replay_cases"]
        self.assertEqual(len(replay_cases), 38)
        self.assertTrue(all(c["precision_verified"] for c in replay_cases))
        self.assertTrue(all(c["aligned_geometry"] for c in replay_cases))
        self.assertTrue(all(c["aligned_precision_ok"] for c in replay_cases))
        self.assertTrue(all(c["aligned_us"] < c["native_replay_us"] for c in replay_cases))

        unseen = [c for c in replay_cases if c["is_unseen"]]
        self.assertEqual(len(unseen), 5)
        self.assertEqual({c["family"] for c in unseen}, {"moe_sum", "fill_bool", "index_2d"})
        self.assertTrue(all(c["precision_verified"] and c["aligned_us"] < c["native_replay_us"] for c in unseen))

        for c in replay_cases:
            if c["family"] == "moe_sum":
                self.assertEqual(c["strategy"]["mul_dtype"], "fp32")
                self.assertEqual(c["strategy"]["acc_dtype"], "fp32")

    def test_vllm_pool_98994_pcie_exclusion_and_zero_regressions(self) -> None:
        p93 = json.loads(gzip.decompress((ROOT / "build/operator_evidence/vllm-pool-98993.json.gz").read_bytes()))
        p94 = json.loads(gzip.decompress((ROOT / "build/operator_evidence/vllm-pool-98994.json.gz").read_bytes()))

        self.assertEqual(p94["summary"]["round_number"], 98994)
        fc94 = p94["summary"]["five_categories"]
        self.assertEqual(fc94["raw_total_contracts"], 1565)
        self.assertEqual(fc94["excluded_host_dma_contracts"], 90)
        self.assertEqual(fc94["total_contracts"], 1475)
        self.assertEqual(fc94["accurate_contracts"], 1379)

        excluded_rows = [r for r in p94["rows"] if r["category"] == "excluded_host_dma"]
        self.assertEqual(len(excluded_rows), 90)
        self.assertTrue(all(r.get("scope_excluded") is True for r in excluded_rows))

        r93 = {r["id"]: r for r in p93["rows"]}
        r94 = {r["id"]: r for r in p94["rows"]}
        regressions = [
            (cid, r93[cid]["op"], r93[cid]["category"], r94[cid]["category"])
            for cid in r93
            if r93[cid]["category"] in ACCURATE_CATEGORIES
            and r94[cid]["category"] != "excluded_host_dma"
            and r94[cid]["category"] not in ACCURATE_CATEGORIES
        ]
        self.assertEqual(regressions, [])

        for op, expected_total in (
            ("_moe_C::moe_sum", 32),
            ("aten::fill_.Scalar", 21),
            ("select_angles", 13),
            ("aten::arange", 6),
            ("aten::zeros", 6),
            ("aten::new_ones", 6),
        ):
            op_rows = [r for r in p94["rows"] if r["op"] == op]
            self.assertEqual(len(op_rows), expected_total)
            self.assertTrue(all(r["category"] in ACCURATE_CATEGORIES for r in op_rows), msg=f"{op} not 100% accurate")

    def test_zero_overfitting_and_repository_invariants(self) -> None:
        sha = hashlib.sha256(MEASURED_PROFILE_PATH.read_bytes()).hexdigest()
        self.assertEqual(sha, EXPECTED_C550_PROFILE_SHA256)

        for path in sorted((ROOT / "perf_modeler/core").glob("unfused_*.py")):
            lines = path.read_text(encoding="utf8").splitlines()
            self.assertLessEqual(len(lines), 400, f"{path.name} exceeded 400 lines ({len(lines)})")

        forbidden = (
            "moe_sum",
            "fill_bool",
            "select_angles",
            "_C::rms_norm",
            "_C_cache_ops::",
            "mctlassEx_fused_moe_bf16_gemm",
            "Qwen3-VL-30B",
            "vllm-pool-",
            "eval-98994",
        )
        for folder in (ROOT / "perf_modeler/core", ROOT / "perf_modeler/schemas"):
            for py_file in sorted(folder.rglob("*.py")):
                tree = ast.parse(py_file.read_text(encoding="utf8"), filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Constant) and isinstance(node.value, str):
                        for token in forbidden:
                            self.assertNotIn(token, node.value, f"Hardcoded {token!r} in {py_file}")


if __name__ == "__main__":
    unittest.main()
