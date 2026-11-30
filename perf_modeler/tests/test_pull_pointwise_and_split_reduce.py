"""Unit tests for coherent edge-residence search, pull-mode pointwise+gather fusion, and deterministic split-reduction."""

import json
import unittest
from pathlib import Path

from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.engine import PerfModelingPlatform
from perf_modeler.core.pull_pointwise_service import DAG_ID as PULL_DAG_ID, pull_pointwise_grid_blocks
from perf_modeler.core.strategy_generator import _select_edge_combinations, generate_candidate_strategies
from perf_modeler.extractor.pytorch_extractor import SYMBOLIC_F, SYMBOLIC_TORCH, extract_kernel_spec
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import ExecutionMode, ReductionPolicy, ResidencePolicy

PROFILE_PATH = Path(__file__).resolve().parents[2] / "profiles" / "c550_operator_profile.json"


def _load_c550_profile() -> HardwareProfile:
    with PROFILE_PATH.open() as f:
        return HardwareProfile.from_dict(json.load(f))


def _compile_symbolic(code: str, fn_name: str):
    ns = {"torch": SYMBOLIC_TORCH, "F": SYMBOLIC_F}
    exec(code, ns)
    return ns[fn_name]


class PullPointwiseAndSplitReduceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = _load_c550_profile()
        cls.platform = PerfModelingPlatform(cls.profile)

    def test_coherent_edge_residence_search_on_deep_chain(self):
        fn = _compile_symbolic(
            "def deep_chain(x):\n"
            "    y = x\n"
            "    for _ in range(12):\n"
            "        y = y + 1.0\n"
            "        y = torch.relu(y)\n"
            "    return y\n",
            "deep_chain",
        )
        spec = extract_kernel_spec(
            fn,
            {"x": {"shape": (64, 256), "dtype": "bf16"}},
            op_id="test_deep_chain",
        )
        fused = next(d for d in spec.candidate_dags if d.dag_id == "fused_kernel")
        if fused.edges:
            combos = _select_edge_combinations(
                fused, [e.allowed_residences for e in fused.edges], max_combos=32
            )
            self.assertGreaterEqual(len(combos), 1)
            self.assertLessEqual(len(combos), 32)
            first_combo = combos[0]
            self.assertTrue(
                any(r == ResidencePolicy.REGISTER_RETAIN for r in first_combo),
                f"Expected coherent REGISTER_RETAIN profile, got {first_combo}",
            )

    def test_rotate_key_query_exact_grid_regs_and_latency(self):
        code = (
            "def rotate_key_query(k, q, cosine, sine):\n"
            "    c = cosine.float().unsqueeze(1)\n"
            "    s = sine.float().unsqueeze(1)\n"
            "    kl, kr = k.float().chunk(2, dim=-1)\n"
            "    ql, qr = q.float().chunk(2, dim=-1)\n"
            "    k_out = torch.cat((kl * c - kr * s, kr * c + kl * s), dim=-1).to(k.dtype)\n"
            "    q_out = torch.cat((ql * c - qr * s, qr * c + ql * s), dim=-1).to(q.dtype)\n"
            "    return k_out, q_out\n"
        )
        fn = _compile_symbolic(code, "rotate_key_query")
        n = 187
        spec = extract_kernel_spec(
            fn,
            {
                "k": {"shape": (n, 2, 128), "dtype": "bf16"},
                "q": {"shape": (n, 16, 128), "dtype": "bf16"},
                "cosine": {"shape": (n, 64), "dtype": "bf16"},
                "sine": {"shape": (n, 64), "dtype": "bf16"},
            },
            execution_mode=ExecutionMode.STREAM_AMORTIZED,
            op_id="test_rotate_key_query_187",
        )
        pull_dag = next(d for d in spec.candidate_dags if d.dag_id == PULL_DAG_ID)
        cands = [s for s in generate_candidate_strategies(spec, wave_size=64) if s.dag_id == PULL_DAG_ID]
        cand_512_v2 = next(
            s for s in cands if s.block_threads == 512 and s.vector_width_bytes == 4
        )
        ok, v_code, detail, occ = check_constraints_and_occupancy(spec, pull_dag, cand_512_v2, self.profile)
        self.assertTrue(ok, f"{v_code}: {detail}")
        pred_us, _, _ = evaluate_strategy_cost(spec, pull_dag, cand_512_v2, occ, self.profile, independent_hardware_launches=True)
        # 2*128*187/1024 = ceil(47872/1024)=47; 16*128*187/1024 = ceil(382976/1024)=374 -> 421
        self.assertEqual(pull_pointwise_grid_blocks(spec, cand_512_v2), 421)
        self.assertGreater(occ.live_registers_per_thread, 0)
        self.assertLessEqual(occ.live_registers_per_thread, 64)
        self.assertLess(pred_us, 12.0)

        eval_rep = evaluate_source(
            code,
            {
                "k": {"shape": [n, 2, 128], "dtype": "bf16"},
                "q": {"shape": [n, 16, 128], "dtype": "bf16"},
                "cosine": {"shape": [n, 64], "dtype": "bf16"},
                "sine": {"shape": [n, 64], "dtype": "bf16"},
            },
            outputs=[{"shape": [n, 2, 128], "dtype": "bf16"}, {"shape": [n, 16, 128], "dtype": "bf16"}],
            profile=self.profile,
        )
        self.assertIsNotNone(eval_rep["device_body_us"])
        self.assertLess(eval_rep["device_body_us"], 8.0)

    def test_select_angles_1hop_vs_2hop_and_exact_grid(self):
        code = (
            "def select_angles(positions, table):\n"
            "    n = positions.shape[1]\n"
            "    half = table.shape[1] // 2\n"
            "    ids = torch.where(positions < 0, positions + table.shape[0], positions)\n"
            "    rows = F.embedding(ids, table)\n"
            "    c, s = torch.split(rows, half, dim=-1)\n"
            "    c_front = torch.cat((c[0,:,0:60:3].unsqueeze(-1), c[1,:,1:60:3].unsqueeze(-1), c[2,:,2:60:3].unsqueeze(-1)), dim=-1)\n"
            "    s_front = torch.cat((s[0,:,0:60:3].unsqueeze(-1), s[1,:,1:60:3].unsqueeze(-1), s[2,:,2:60:3].unsqueeze(-1)), dim=-1)\n"
            "    return torch.cat((c_front.reshape(n,60), c[0,:,60:]), dim=-1), torch.cat((s_front.reshape(n,60), s[0,:,60:]), dim=-1)\n"
        )
        fn = _compile_symbolic(code, "select_angles")
        n = 187
        spec = extract_kernel_spec(
            fn,
            {
                "positions": {"shape": (3, n), "dtype": "int64", "strides": (2049, 1)},
                "table": {"shape": (1048576, 128), "dtype": "bf16"},
            },
            execution_mode=ExecutionMode.STREAM_AMORTIZED,
            op_id="test_select_angles_187",
        )
        meta = spec.tags.get("pull_pointwise")
        self.assertIsNotNone(meta)
        self.assertEqual(meta["max_gather_hops"], 1)
        pull_dag = next(d for d in spec.candidate_dags if d.dag_id == PULL_DAG_ID)
        cands = [s for s in generate_candidate_strategies(spec, wave_size=64) if s.dag_id == PULL_DAG_ID]
        cand_256_v4 = next(
            s for s in cands if s.block_threads == 256 and s.vector_width_bytes == 8
        )
        ok, v_code, detail, occ = check_constraints_and_occupancy(spec, pull_dag, cand_256_v4, self.profile)
        self.assertTrue(ok, f"{v_code}: {detail}")
        pred_us, _, _ = evaluate_strategy_cost(spec, pull_dag, cand_256_v4, occ, self.profile, independent_hardware_launches=True)
        self.assertEqual(pull_pointwise_grid_blocks(spec, cand_256_v4), 12)
        self.assertGreater(occ.live_registers_per_thread, 0)
        self.assertLess(pred_us, 10.0)

        eval_rep = evaluate_source(
            code,
            {
                "positions": {"shape": [3, n], "dtype": "int64", "strides": [2049, 1]},
                "table": {"shape": [1048576, 128], "dtype": "bf16"},
            },
            outputs=[{"shape": [n, 64], "dtype": "bf16"}, {"shape": [n, 64], "dtype": "bf16"}],
            profile=self.profile,
        )
        self.assertEqual(eval_rep["selected"]["dag"], PULL_DAG_ID)
        self.assertIsNotNone(eval_rep["device_body_us"])
        self.assertLess(eval_rep["device_body_us"], 5.0)

        two_hop = _compile_symbolic(
            "def two_hop(idx, t1, t2):\n"
            "    mid = F.embedding(idx, t1)\n"
            "    return F.embedding(mid, t2)\n",
            "two_hop",
        )
        spec_2h = extract_kernel_spec(
            two_hop,
            {
                "idx": {"shape": (16,), "dtype": "int64"},
                "t1": {"shape": (1024,), "dtype": "int64"},
                "t2": {"shape": (1024, 64), "dtype": "bf16"},
            },
            op_id="test_two_hop",
        )
        self.assertEqual(spec_2h.tags["pull_pointwise"]["max_gather_hops"], 2)

    def test_cross_domain_pull_pointwise_pricing(self):
        rep_aigc = evaluate_source(
            "def dit_adaln_dual(x, s1, b1, r, g1, z):\n"
            "    y1 = x.float() * (1.0 + s1.float()) + b1.float()\n"
            "    y2 = r.float() + g1.float() * z.float()\n"
            "    return y1.to(x.dtype), y2.to(r.dtype)\n",
            inputs={
                "x": {"shape": [2, 1024, 1152], "dtype": "bf16"},
                "s1": {"shape": [2, 1, 1152], "dtype": "bf16"},
                "b1": {"shape": [2, 1, 1152], "dtype": "bf16"},
                "r": {"shape": [2, 1024, 1152], "dtype": "bf16"},
                "g1": {"shape": [2, 1, 1152], "dtype": "bf16"},
                "z": {"shape": [2, 1024, 1152], "dtype": "bf16"},
            },
            outputs=[
                {"shape": [2, 1024, 1152], "dtype": "bf16"},
                {"shape": [2, 1024, 1152], "dtype": "bf16"},
            ],
            profile=self.profile,
        )
        self.assertEqual(rep_aigc["selected"]["dag"], PULL_DAG_ID)
        self.assertIsNotNone(rep_aigc["device_body_us"])

        rep_rec = evaluate_source(
            "def multitask_cal(a, b, c, wa, wb, wc):\n"
            "    return torch.sigmoid(a * wa), torch.sigmoid(b * wb), torch.sigmoid(c * wc)\n",
            inputs={
                "a": {"shape": [4096, 128], "dtype": "fp32"},
                "b": {"shape": [4096, 64], "dtype": "fp32"},
                "c": {"shape": [4096, 32], "dtype": "fp32"},
                "wa": {"shape": [1, 128], "dtype": "fp32"},
                "wb": {"shape": [1, 64], "dtype": "fp32"},
                "wc": {"shape": [1, 32], "dtype": "fp32"},
            },
            outputs=[
                {"shape": [4096, 128], "dtype": "fp32"},
                {"shape": [4096, 64], "dtype": "fp32"},
                {"shape": [4096, 32], "dtype": "fp32"},
            ],
            profile=self.profile,
        )
        self.assertEqual(rep_rec["selected"]["dag"], PULL_DAG_ID)
        self.assertIsNotNone(rep_rec["device_body_us"])

    def test_deterministic_split_reduction_two_launch_pricing(self):
        for code, shape, dt, out_shape, out_dt, name in [
            ("def op(x):\n    return x.argmax(-1)\n", [1, 151936], "bf16", [1], "int64", "argmax_bf16"),
            ("def op(x):\n    return x.argmax(-1)\n", [4, 151936], "fp32", [4], "int64", "argmax_fp32"),
            ("def op(x):\n    return x.amax(-1)\n", [3, 98304], "bf16", [3], "bf16", "amax_bf16"),
            ("def op(x):\n    return x.mean(-1)\n", [2, 131072], "bf16", [2], "bf16", "mean_bf16"),
            ("def op(x):\n    return x.sum(-1)\n", [2, 131072], "fp32", [2], "fp32", "sum_fp32"),
        ]:
            with self.subTest(name=name):
                rep = evaluate_source(
                    code,
                    inputs={"x": {"shape": shape, "dtype": dt}},
                    outputs={"shape": out_shape, "dtype": out_dt},
                    profile=self.profile,
                )
                sel = rep["selected"]
                st_info = sel["strategy"]
                self.assertEqual(
                    st_info["reduction_policy"],
                    ReductionPolicy.SPLIT_K_DETERMINISTIC.value,
                    f"{name} should pick SPLIT_K_DETERMINISTIC, got {st_info}",
                )
                self.assertGreater(st_info["split_k"], 1)
                self.assertIsNotNone(rep["device_body_us"])
                self.assertEqual(sel["stages"][0]["device_kernel_launches"], 2)
                one_disp = round(self.profile.quota.launch_overhead_device_us, 3)
                self.assertAlmostEqual(sel["stages"][0]["launch_sync_us"], 2.0 * one_disp, places=2)
                self.assertLess(rep["device_body_us"], 20.0)


if __name__ == "__main__":
    unittest.main()
