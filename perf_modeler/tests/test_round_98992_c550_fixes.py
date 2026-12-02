"""Round 98992 C550 five-track physical fixes, generalization bounds, and redline verification."""

import ast
import hashlib
import json
from pathlib import Path
import statistics
import unittest

from perf_modeler.core.comm_overlap_model import (
    estimate_comm_device_kernel_us,
    estimate_comm_ideal_lb_us,
    estimate_comm_stage_us,
)
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import _empty_grid_floor, evaluate_strategy_cost
from perf_modeler.core.host_dma import direct_copy_activity_us, graph_copy_activity_us
from perf_modeler.core.simt_contraction_service import simt_contraction_service
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.kernel_schema import StageNode
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import StageKind


REPO_ROOT = Path(__file__).resolve().parents[2]
OPERATOR_PROFILE_PATH = REPO_ROOT / "profiles/c550_operator_profile.json"
MEASURED_PROFILE_PATH = REPO_ROOT / "profiles/c550_measured_profile.json"
SDMA_EVIDENCE_PATH = REPO_ROOT / "build/operator_evidence/sdma-transfer.json"
EVAL_98990_PATH = REPO_ROOT / "build/operator_rounds/eval-98990.json"
EXPECTED_MEASURED_SHA256 = "94d67b3324fbc2ffde0f4e75227f88d376294b42d95bd55b3760c8da3f430dc5"


class TestRound98992C550Fixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.profile = HardwareProfile.load_json(str(OPERATOR_PROFILE_PATH))
        cls.measured_profile = HardwareProfile.load_json(str(MEASURED_PROFILE_PATH))

    def test_track1_native_activity_envelope_clamping_and_monotonicity(self) -> None:
        for blk in (128, 256, 512):
            vals = [self.profile.native_activity_envelope(blk, g)["estimate_us"] for g in (1, 13, 47, 149, 150, 282, 2048)]
            self.assertGreater(vals[0], 0.0)
            for prev_v, cur_v in zip(vals, vals[1:]):
                self.assertGreaterEqual(cur_v + 1e-9, prev_v)

        vals_64 = [self.profile.native_activity_envelope(64, g)["estimate_us"] for g in (13, 47, 149, 150, 282, 2048)]
        for prev_v, cur_v in zip(vals_64, vals_64[1:]):
            self.assertGreaterEqual(cur_v + 1e-9, prev_v)

        for blk in (64, 128, 256, 512):
            obs_149 = self.profile.native_activity_envelope(blk, 149)
            obs_150 = self.profile.native_activity_envelope(blk, 150)
            obs_2048 = self.profile.native_activity_envelope(blk, 2048)
            self.assertEqual(obs_150["source"], "clamped_at_max_measured_grid")
            self.assertAlmostEqual(obs_150["estimate_us"], obs_149["estimate_us"], places=9)
            self.assertAlmostEqual(obs_2048["estimate_us"], obs_149["estimate_us"], places=9)

        # Synthetic minimum-clamp check and unmeasured supplement guard.
        raw = self.profile.to_dict()
        raw["supplement"] = None
        stripped = HardwareProfile.from_dict(raw)
        self.assertEqual(stripped.native_activity_envelope(512, 187)["source"], "unmeasured")

        # Continuous monotonic RMSNorm scaling across grid=149 boundary (2048 columns).
        code = "def f(x, weight):\n    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * weight"
        preds = []
        for rows in (142, 166, 187, 282):
            res = evaluate_source(
                code,
                {"x": {"shape": [rows, 2048], "dtype": "bf16"}, "weight": {"shape": [2048], "dtype": "bf16"}},
                profile=self.profile,
                include_kernel_spec=False,
            )
            preds.append(float(res["device_body_us"]))
        for prev_p, cur_p in zip(preds, preds[1:]):
            self.assertGreater(cur_p, prev_p)

    def test_track2_indirect_gather_charge_prevents_underpriced_fused_kernel(self) -> None:
        code = "def operator(x0, x1):\n    return torch.index_select(x0, 0, torch.where(x1 < 0, x1 + x0.shape[0], x1))"
        # Unseen 1D gather selects output_fused_pointwise rather than an underpriced fused_kernel.
        res_1d = evaluate_source(
            code,
            {"x0": {"shape": [137], "dtype": "int32"}, "x1": {"shape": [19], "dtype": "int64"}},
            profile=self.profile,
            include_kernel_spec=False,
        )
        self.assertEqual(res_1d["selected"]["dag"], "output_fused_pointwise")
        self.assertGreater(res_1d["device_body_us"], 2.2)
        fused_1d = res_1d["candidate_graphs"].get("fused_kernel")
        pull_1d = res_1d["candidate_graphs"].get("output_fused_pointwise")
        if fused_1d is not None and pull_1d is not None:
            self.assertGreaterEqual(fused_1d + 1e-9, pull_1d)

        # Unseen 2D gather keeps both fused_kernel and output_fused_pointwise closely aligned and well above 2.8 us.
        res_2d = evaluate_source(
            code,
            {"x0": {"shape": [256, 512], "dtype": "bf16"}, "x1": {"shape": [37], "dtype": "int64"}},
            profile=self.profile,
            include_kernel_spec=False,
        )
        self.assertGreater(res_2d["device_body_us"], 2.8)
        fused_2d = res_2d["candidate_graphs"].get("fused_kernel")
        pull_2d = res_2d["candidate_graphs"].get("output_fused_pointwise")
        if fused_2d is not None and pull_2d is not None:
            rel_gap = abs(fused_2d - pull_2d) / max(fused_2d, pull_2d)
            self.assertLess(rel_gap, 0.10)

        # select_angles 3x1 remains accurately priced.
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
        sa_res = evaluate_source(
            sa_code,
            {"positions": {"shape": [3, 1], "dtype": "int64", "strides": [2049, 1]}, "table": {"shape": [1048576, 128], "dtype": "bf16"}},
            profile=self.profile,
            include_kernel_spec=False,
        )
        self.assertEqual(sa_res["selected"]["dag"], "output_fused_pointwise")
        self.assertLess(abs(sa_res["device_body_us"] - 2.410) / 2.410, 0.05)

    def test_track3_d2d_direct_activity_calibration_extrapolation_and_holdouts(self) -> None:
        d2d_tbl = self.profile.supplement["d2d_direct_activity"]
        if SDMA_EVIDENCE_PATH.is_file():
            digest = hashlib.sha256(SDMA_EVIDENCE_PATH.read_bytes()).hexdigest()
            self.assertEqual(d2d_tbl["sha256"], digest)
            raw = json.loads(SDMA_EVIDENCE_PATH.read_text(encoding="utf8"))
            for sample in raw["samples"]:
                sz = int(sample["bytes"])
                med = statistics.median(float(a["dur"]) for a in sample["activities"])
                pred = direct_copy_activity_us(self.profile, "d2d", sz)
                self.assertIsNotNone(pred)
                self.assertAlmostEqual(pred, med, places=3)

        # Monotonicity across huge extrapolated boundaries and physical lower bound safety.
        st = StageNode("cp", "d2d", StageKind.DMA_COPY, (), comm_primitive="d2d")
        t_32m = estimate_comm_device_kernel_us(st, float(32 * 1024 * 1024), self.profile)
        t_64m = estimate_comm_device_kernel_us(st, float(64 * 1024 * 1024), self.profile)
        t_1g = estimate_comm_device_kernel_us(st, float(1024**3), self.profile)
        self.assertGreater(t_64m, t_32m)
        self.assertGreater(t_1g, t_64m)
        for sz in (0.0, 64.0, 8192.0, 524288.0, float(32 * 1024 * 1024), float(1024**3)):
            dev_u = estimate_comm_device_kernel_us(st, sz, self.profile)
            lb_u = estimate_comm_ideal_lb_us(st, sz, self.profile)
            self.assertLessEqual(lb_u, dev_u + 1e-9)

        # Graph replay activity stays distinct from direct stream activity at 8 KiB.
        self.assertGreater(graph_copy_activity_us(self.profile, "d2d", 8192), direct_copy_activity_us(self.profile, "d2d", 8192))

        # Measured profile (no d2d_direct_activity) keeps analytical path.
        self.assertIsNone(direct_copy_activity_us(self.measured_profile, "d2d", 524288))
        self.assertNotAlmostEqual(
            estimate_comm_device_kernel_us(st, 524288.0, self.measured_profile),
            estimate_comm_device_kernel_us(st, 524288.0, self.profile),
            places=2,
        )
        # Standalone event scope still uses event startup formula.
        self.assertGreater(estimate_comm_stage_us(st, 8192.0, self.profile), direct_copy_activity_us(self.profile, "d2d", 8192))

        # Unseen RecSys and AIGC shapes plus vLLM > 8 KiB cases in eval-98990.
        if EVAL_98990_PATH.is_file():
            d990 = json.loads(EVAL_98990_PATH.read_text(encoding="utf8"))
            for c in d990.get("replay_cases", []):
                if c.get("family") != "d2d_copy":
                    continue
                dtype = "fp16" if "fp16" in c["case_id"] else "bf16"
                x0 = {"dtype": dtype, **c["inputs"]["x0"]}
                x1 = {"dtype": dtype, **c["inputs"]["x1"]}
                res = evaluate_source(
                    "def operator(x0, x1):\n    return x0.copy_(x1)",
                    {"x0": x0, "x1": x1},
                    outputs=x0,
                    profile=self.profile,
                    include_kernel_spec=False,
                )
                n_bytes = 2
                for dim in x0["shape"]:
                    n_bytes *= int(dim)
                if n_bytes > 8192:
                    nat = float(c["native_replay_us"])
                    ape = abs(res["device_body_us"] - nat) / nat * 100.0
                    self.assertLess(ape, 12.5, f"{c['case_id']} APE {ape:.2f}%")

    def test_track4_row_resident_epilogue_floor_and_packing_selection(self) -> None:
        code = "def f(x, weight):\n    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * weight"
        # Packed [282, 2, 128] switches to rt=4 packing when rt=1 (564 CTAs) exposes dispatch+dep floor.
        r_282_2 = evaluate_source(
            code,
            {"x": {"shape": [282, 2, 128], "dtype": "bf16", "strides": [2560, 128, 1]}, "weight": {"shape": [128], "dtype": "bf16"}},
            profile=self.profile,
            include_kernel_spec=False,
        )
        self.assertEqual(r_282_2["selected"]["dag"], "row_resident_epilogue")
        self.assertEqual(dict(r_282_2["selected"]["strategy"]["tile_sizes"])["rows"], 4)

        # Unseen [256, 8, 128] satisfies body >= floor + dependent_path_us.
        r_unseen = evaluate_source(
            code,
            {"x": {"shape": [256, 8, 128], "dtype": "bf16", "strides": [1024, 128, 1]}, "weight": {"shape": [128], "dtype": "bf16"}},
            profile=self.profile,
            include_kernel_spec=False,
        )
        st0 = r_unseen["selected"]["stages"][0]
        wr = st0["wave_reduction"]
        floor_u, _ = _empty_grid_floor(
            self.profile, r_unseen["selected"]["strategy"]["block_threads"], st0["grid_blocks"]
        )
        self.assertGreaterEqual(r_unseen["device_body_us"], floor_u + wr["dependent_path_us"] - 1e-3)

        # Directly verify empty_grid_floor + dependent_path_us activates on high-grid rt=4 blk=128 candidate.
        inputs = {"x": {"shape": [282, 16, 128], "dtype": "bf16", "strides": [2560, 128, 1]}, "weight": {"shape": [128], "dtype": "bf16"}}
        spec = extract_kernel_spec(read_tensor_function(code), inputs)
        dag = next(d for d in spec.candidate_dags if d.dag_id == "row_resident_epilogue")
        st_b128 = next(
            s for s in generate_candidate_strategies(spec)
            if s.dag_id == "row_resident_epilogue"
            and s.block_threads == 128
            and dict(s.tile_sizes).get("rows") == 4
        )
        ok, _, _, occ = check_constraints_and_occupancy(spec, dag, st_b128, self.profile)
        self.assertTrue(ok)
        tot, _, bds = evaluate_strategy_cost(spec, dag, st_b128, occ, self.profile)
        wr_b128 = bds[0].wave_reduction
        flr_b128, _ = _empty_grid_floor(self.profile, 128, bds[0].grid_blocks)
        self.assertIn("empty_grid_floor_us", wr_b128)
        self.assertGreaterEqual(tot - bds[0].launch_sync_us, flr_b128 + wr_b128["dependent_path_us"] - 1e-3)

    def test_track5_simt_contraction_ldg_drain_latency_and_subwave_ranking(self) -> None:
        from types import SimpleNamespace

        mm_code = "def f(a, b):\n    return torch.mm(a, b)"
        l2_drain_us = self.profile.memory.l2_hit_latency_ns / 1000.0

        # 2x2048x2048 selects register_simt_contraction with blk=256, sw=64, np=1 (never blk=128, sw=32).
        res_mm = evaluate_source(
            mm_code,
            {
                "a": {"shape": [2, 2048], "dtype": "bf16"},
                "b": {"shape": [2048, 2048], "dtype": "bf16", "strides": [1, 2048]},
            },
            profile=self.profile,
            include_kernel_spec=False,
        )
        self.assertEqual(res_mm["selected"]["dag"], "register_simt_contraction")
        self.assertEqual(res_mm["selected"]["strategy"]["block_threads"], 256)
        wr_mm = res_mm["selected"]["stages"][0]["wave_reduction"]
        self.assertEqual(wr_mm["subwave_lanes"], 64)
        self.assertEqual(wr_mm["n_per_subwave"], 1)
        self.assertGreater(wr_mm["ldg_issue_service_us"], l2_drain_us)

        # Across LLM (2x2048, 2x2560) and unseen RecSys (4x512x1024), blk=256 (sw=64, np=1) beats blk=128 (sw=32/64).
        for m, n, k, ref_us in ((2, 2048, 2048, 14.336), (2, 2560, 2048, 16.128), (4, 512, 1024, 7.168)):
            prog = {"m": m, "n": n, "k": k, "elem_bytes": 2, "out_elem_bytes": 2, "n_axis": "N"}
            r_256 = simt_contraction_service(prog, SimpleNamespace(tile_dict=lambda: {"N": 4}, block_threads=256), None, self.profile)
            r_128 = simt_contraction_service(prog, SimpleNamespace(tile_dict=lambda: {"N": 4}, block_threads=128), None, self.profile)
            self.assertEqual(r_256["subwave_lanes"], 64)
            self.assertGreater(r_256["ldg_issue_service_us"], l2_drain_us)
            self.assertLess(r_256["body_us"], r_128["body_us"])
            self.assertLess(abs(r_256["body_us"] - ref_us) / ref_us, 0.20)

        # Narrow-N linear (2x2048x128) keeps register_simt_contraction with sw=64 within 5% of silicon (5.632 us).
        res_lin = evaluate_source(
            "def f(x, weight):\n    return torch.nn.functional.linear(x, weight)",
            {"x": {"shape": [2, 2048], "dtype": "bf16"}, "weight": {"shape": [128, 2048], "dtype": "bf16"}},
            profile=self.profile,
            include_kernel_spec=False,
        )
        self.assertEqual(res_lin["selected"]["dag"], "register_simt_contraction")
        self.assertEqual(res_lin["selected"]["stages"][0]["wave_reduction"]["subwave_lanes"], 64)
        self.assertLess(abs(res_lin["device_body_us"] - 5.632) / 5.632, 0.05)

        # Unseen AIGC 4x3072x3072 switches to MMA unfused_eager within 15% of native measurement (20.992 us).
        res_aigc = evaluate_source(
            mm_code,
            {
                "a": {"shape": [4, 3072], "dtype": "bf16"},
                "b": {"shape": [3072, 3072], "dtype": "bf16", "strides": [1, 3072]},
            },
            profile=self.profile,
            include_kernel_spec=False,
        )
        self.assertEqual(res_aigc["selected"]["dag"], "unfused_eager")
        self.assertLess(abs(res_aigc["device_body_us"] - 20.992) / 20.992, 0.15)

    def test_protected_invariants_and_zero_overfitting_redline(self) -> None:
        self.assertEqual(hashlib.sha256(MEASURED_PROFILE_PATH.read_bytes()).hexdigest(), EXPECTED_MEASURED_SHA256)
        for path in sorted((REPO_ROOT / "perf_modeler/core").glob("unfused_*.py")):
            self.assertLessEqual(len(path.read_text(encoding="utf8").splitlines()), 400, str(path))

        # No concrete op_id or model-name string constants introduced in core/service dispatch paths.
        forbidden = {"aten::", "_moe_C::", "_C::", "_C_cache_ops::", "qwen", "llama", "deepseek"}
        for rel in (
            "perf_modeler/core/cost_estimator.py",
            "perf_modeler/core/host_dma.py",
            "perf_modeler/core/comm_overlap_model.py",
            "perf_modeler/core/specialized_stage_services.py",
            "perf_modeler/core/simt_contraction_service.py",
            "perf_modeler/schemas/profile_schema.py",
        ):
            tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    low = node.value.lower()
                    for tok in forbidden:
                        self.assertNotIn(tok, low, f"Forbidden literal {node.value!r} in {rel}")
