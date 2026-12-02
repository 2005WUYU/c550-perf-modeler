"""Round 98991 C550 three-track fixes, generalization bounds, and redline verification."""

from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from perf_modeler.core.comm_overlap_model import (
    calibrated_mccl_protocol,
    estimate_comm_device_kernel_us,
)
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.engine import PerfModelingPlatform
from perf_modeler.core.matrix_producer_cadence import producer_cohort_service
from perf_modeler.core.routed_expert_service import (
    ConditionalRoutingRequired,
    modeling_report,
    routed_report,
)
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.kernel_schema import StageNode
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import (
    DType,
    ExecutionMode,
    MemoryLayout,
    MovementEngine,
    StageKind,
    WaitPolicy,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
OPERATOR_PROFILE_PATH = REPO_ROOT / "profiles/c550_operator_profile.json"
MEASURED_PROFILE_PATH = REPO_ROOT / "profiles/c550_measured_profile.json"
EXPECTED_MEASURED_SHA256 = "94d67b3324fbc2ffde0f4e75227f88d376294b42d95bd55b3760c8da3f430dc5"


class TestRound98991C550Fixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.profile = HardwareProfile.load_json(str(OPERATOR_PROFILE_PATH))

    def test_track1_world2_mccl_dispatch_symmetry_and_world4_guard(self) -> None:
        # w=2 aligned sizes dispatch fc_ll (<= 98304 B) and fc_simple (131072..2097152 B).
        for op in ("all_reduce", "all_gather"):
            self.assertEqual(calibrated_mccl_protocol(self.profile, op, 2, 1024, "bf16"), "fc_ll")
            self.assertEqual(calibrated_mccl_protocol(self.profile, op, 2, 98304, "bf16"), "fc_ll")
            self.assertEqual(calibrated_mccl_protocol(self.profile, op, 2, 131072, "bf16"), "fc_simple")
            self.assertEqual(calibrated_mccl_protocol(self.profile, op, 2, 2097152, "bf16"), "fc_simple")
            self.assertEqual(calibrated_mccl_protocol(self.profile, op, 2, 20971520, "bf16"), "auto")

        # Unaligned lengths fall back to auto even inside the byte span.
        self.assertEqual(calibrated_mccl_protocol(self.profile, "all_reduce", 2, 6146, "bf16"), "auto")
        self.assertEqual(calibrated_mccl_protocol(self.profile, "all_gather", 2, 49154, "bf16"), "auto")

        # World=4 keeps fc_ll on aligned LL sizes, rejects gap sizes (114688), and stays auto for w=4 all_gather 1 MiB.
        self.assertEqual(calibrated_mccl_protocol(self.profile, "all_reduce", 4, 7168, "bf16"), "fc_ll")
        self.assertEqual(calibrated_mccl_protocol(self.profile, "all_reduce", 4, 114688, "bf16"), "auto")
        self.assertEqual(calibrated_mccl_protocol(self.profile, "all_gather", 4, 1048576, "bf16"), "auto")

        # World=2 fc_simple direct exchange: allreduce(S) matches allgather(2*S).
        st_ar = StageNode(
            "ar2", "ar_w2", StageKind.COLLECTIVE_COMM, (),
            comm_primitive="allreduce", comm_world_size=2, comm_ranks=(0, 1),
        )
        st_ag = StageNode(
            "ag2", "ag_w2", StageKind.COLLECTIVE_COMM, (),
            comm_primitive="allgather", comm_world_size=2, comm_ranks=(0, 1),
        )
        for payload in (131072.0, 524288.0, 2097152.0):
            t_ar = estimate_comm_device_kernel_us(st_ar, payload, self.profile, protocol="fc_simple")
            t_ag = estimate_comm_device_kernel_us(st_ag, 2.0 * payload, self.profile, protocol="fc_simple")
            self.assertAlmostEqual(t_ar, t_ag, places=9)
            self.assertGreater(t_ar, 0.0)

    def test_track2_lowgrid_bsm_cohorts_serialization_wait_policy_and_gemm_selection(self) -> None:
        tensors = {"x": {"shape": [64, 512], "dtype": "bf16"}, "w": {"shape": [128, 512], "dtype": "bf16"}}
        spec = extract_kernel_spec(
            read_tensor_function("def f(x, w): return torch.nn.functional.linear(x, w)"),
            tensors,
            execution_mode=ExecutionMode.STREAM_AMORTIZED,
        )
        dag = next(d for d in spec.candidate_dags if d.dag_id == "unfused_eager")
        st_bsm = next(
            s for s in generate_candidate_strategies(spec)
            if s.dag_id == dag.dag_id and s.movement_engine == MovementEngine.BSM_DIRECT and s.block_threads == 512
        )
        ok, _, _, occ = check_constraints_and_occupancy(spec, dag, st_bsm, self.profile)
        self.assertTrue(ok)
        _, _, stages = evaluate_strategy_cost(spec, dag, st_bsm, occ, self.profile)
        base_loop = stages[0].matrix_loop

        # Low-grid (grid=1, 4) produces valid bounded cohort service; grid=312 works; grid > 312 returns None.
        svc_1 = producer_cohort_service(dict(base_loop, grid_blocks=1), self.profile, full_panels=4)
        svc_4 = producer_cohort_service(dict(base_loop, grid_blocks=4), self.profile, full_panels=4)
        svc_312 = producer_cohort_service(dict(base_loop, grid_blocks=312), self.profile, full_panels=4)
        svc_999 = producer_cohort_service(dict(base_loop, grid_blocks=999), self.profile, full_panels=4)
        for svc in (svc_1, svc_4, svc_312):
            self.assertIsNotNone(svc)
            self.assertGreater(svc["grid_service_us"], 0.0)
        self.assertIsNone(svc_999)

        # Thinned MMA reduction axes retain their upper endpoint (e.g. K=256 on 32x2048x2048).
        mm32_spec = extract_kernel_spec(
            read_tensor_function("def f(a, b):\n    return torch.mm(a, b)"),
            {
                "a": {"shape": [32, 2048], "dtype": "bf16"},
                "b": {"shape": [2048, 2048], "dtype": "bf16", "strides": [1, 2048]},
            },
            execution_mode=ExecutionMode.STREAM_AMORTIZED,
        )
        mm32_dag = next(d for d in mm32_spec.candidate_dags if d.dag_id == "unfused_eager")
        mm32_red = next(ax for ax in mm32_dag.axes if ax.name.startswith("K"))
        self.assertIn(256, mm32_red.tile_candidates)

        # Requests > 16 extrapolate upward strictly above requests == 16 when using cohort interpolation.
        svc_16 = producer_cohort_service(
            dict(
                base_loop,
                grid_blocks=104,
                full_panel_bsm_wave_requests=16,
                padded_full_panel_bsm_wave_requests=16,
            ),
            self.profile, full_panels=4,
        )
        svc_24 = producer_cohort_service(
            dict(
                base_loop,
                grid_blocks=104,
                full_panel_bsm_wave_requests=24,
                padded_full_panel_bsm_wave_requests=24,
            ),
            self.profile, full_panels=4,
        )
        self.assertGreater(svc_24["grid_ns_per_panel"], svc_16["grid_ns_per_panel"])

        # Immediate wait / single-owner wave serialization & helper-wave LDG_STS shadow bound.
        t_narrow = {"x": {"shape": [4, 2048], "dtype": "bf16"}, "w": {"shape": [128, 2048], "dtype": "bf16"}}
        spec_n = extract_kernel_spec(
            read_tensor_function("def f(x, w): return torch.nn.functional.linear(x, w)"),
            t_narrow,
            execution_mode=ExecutionMode.STREAM_AMORTIZED,
        )
        dag_n = next(d for d in spec_n.candidate_dags if d.dag_id == "unfused_eager")
        cands_n = [s for s in generate_candidate_strategies(spec_n) if s.dag_id == dag_n.dag_id]

        def _cost(strategy):
            valid, _, _, occupancy = check_constraints_and_occupancy(spec_n, dag_n, strategy, self.profile)
            self.assertTrue(valid)
            total, _, stg = evaluate_strategy_cost(spec_n, dag_n, strategy, occupancy, self.profile)
            return total, stg[0].matrix_loop

        bsm_def = next(
            s for s in cands_n
            if s.movement_engine == MovementEngine.BSM_DIRECT
            and s.wait_policy == WaitPolicy.DEFERRED
            and s.pipeline_stages == 2
        )
        c_def, _ = _cost(bsm_def)
        c_imm, _ = _cost(replace(bsm_def, wait_policy=WaitPolicy.IMMEDIATE))
        self.assertGreaterEqual(c_imm, c_def)

        ldg_base = next(
            s for s in cands_n
            if s.movement_engine == MovementEngine.LDG_STS
            and s.wait_policy == WaitPolicy.DEFERRED
            and s.pipeline_stages == 2
        )
        ldg_helper = replace(
            ldg_base,
            vector_width_bytes=8,
            tile_sizes=tuple(zip([a.name for a in dag_n.axes], (16, 16, 64))),
            block_threads=256,
        )
        c_ldg, loop_ldg = _cost(ldg_helper)
        ldg_shadow = replace(
            ldg_helper,
            movement_engine=MovementEngine.BSM_DIRECT,
            vector_width_bytes=16,
            panel_group_size=1,
        )
        _, loop_shadow = _cost(ldg_shadow)
        self.assertEqual(loop_ldg["mma_waves_per_cta"], 1)
        self.assertEqual(loop_ldg["waves_per_cta"], 4)
        self.assertGreaterEqual(
            loop_ldg["panel_window_service_us"],
            loop_shadow["panel_window_service_us"] - 1e-9,
        )
        self.assertGreater(c_ldg, 0.0)

        # Narrow-N / small-M linear GEMMs select register_simt_contraction accurately.
        for m, k, n, expected_dag in (
            (2, 2048, 128, "register_simt_contraction"),
            (4, 2048, 128, "register_simt_contraction"),
            (3, 3072, 192, "register_simt_contraction"),
        ):
            res = evaluate_source(
                "def f(x, weight):\n    return torch.nn.functional.linear(x, weight)",
                {"x": {"shape": [m, k], "dtype": "bf16"}, "weight": {"shape": [n, k], "dtype": "bf16"}},
                profile=self.profile,
                include_kernel_spec=False,
            )
            self.assertEqual(res["selected"]["dag"], expected_dag)

    def test_track3_moe_grouped_gemm_projection_accuracy_monotonicity_and_bounds(self) -> None:
        # 1) When routing histogram is absent: routed_report yields physical bounds and modeling_report raises.
        spec_no_hist = SimpleNamespace(
            tags={
                "routed_experts": {
                    "kind": "projection",
                    "m": 4,
                    "assignments": 32,
                    "n": 768,
                    "k": 2048,
                    "experts": 128,
                    "row_block": 32,
                    "capacity": 128,
                    "block_capacity": 4,
                    "weighted": False,
                }
            },
            tensors=[
                SimpleNamespace(layout=MemoryLayout.ROW_MAJOR, is_physically_dense=lambda: True, physical_strides=None, shape=s)
                for s in ((4, 2048), (128, 768, 2048), (32, 768))
            ],
            numerical_contract=SimpleNamespace(min_mul_dtype=DType.BF16, min_acc_dtype=DType.FP32),
        )
        rep = routed_report(self.profile, spec_no_hist, histogram=None, row_block=32)
        self.assertIsNone(rep["predicted_us"])
        self.assertEqual(rep["prediction_status"], "conditional_routing")
        bounds = rep["routed_experts"].get("predicted_us_bounds")
        self.assertIsNotNone(bounds)
        self.assertGreater(bounds["min_active_us"], 0.0)
        self.assertLessEqual(bounds["min_active_us"], bounds["balanced_us"])
        self.assertLessEqual(bounds["balanced_us"], bounds["max_active_us"])
        with self.assertRaises(ConditionalRoutingRequired) as ctx:
            modeling_report(PerfModelingPlatform(self.profile), spec_no_hist)
        self.assertIsNone(ctx.exception.forecast["predicted_us"])
        self.assertIsNotNone(ctx.exception.forecast["routed_experts"].get("predicted_us_bounds"))

        # 2) Monotonicity as active expert count rises with fixed assignment count.
        def _eval_hist(hist, n=768, k=2048, e=128, blk=32, m=4):
            a = sum(hist)
            cap = sum(((h + blk - 1) // blk) * blk for h in hist)
            sp = SimpleNamespace(
                tags={
                    "routed_experts": {
                        "kind": "projection",
                        "m": m,
                        "assignments": a,
                        "n": n,
                        "k": k,
                        "experts": e,
                        "row_block": blk,
                        "capacity": cap,
                        "block_capacity": max(1, cap // blk),
                        "weighted": False,
                    }
                },
                tensors=[
                    SimpleNamespace(layout=MemoryLayout.ROW_MAJOR, is_physically_dense=lambda: True, physical_strides=None, shape=s)
                    for s in ((m, k), (e, n, k), (a, n))
                ],
                numerical_contract=SimpleNamespace(min_mul_dtype=DType.BF16, min_acc_dtype=DType.FP32),
            )
            return float(routed_report(self.profile, sp, histogram=hist, row_block=blk)["predicted_us"])

        h_concentrated = [32] + [0] * 127
        h_medium = [4] * 8 + [0] * 120
        h_spread = [1] * 32 + [0] * 96
        t1, t8, t32 = _eval_hist(h_concentrated), _eval_hist(h_medium), _eval_hist(h_spread)
        self.assertLess(t1, t8)
        self.assertLess(t8, t32)

        # 3) Unseen holdout accuracy from eval-98991-moe-grouped (< 15% APE on all 3 unseen shapes).
        moe_path = REPO_ROOT / "build/operator_evidence/eval-98991-moe-grouped.json.gz"
        if moe_path.is_file():
            with gzip.open(moe_path, "rt", encoding="utf8") as fh:
                moe_cases = json.load(fh)["cases"]
            unseen = [c for c in moe_cases if c.get("is_unseen")]
            self.assertEqual(len(unseen), 3)
            for c in unseen:
                pred = _eval_hist(
                    list(c["histogram"]),
                    n=int(c["n"]),
                    k=int(c["k"]),
                    e=int(c["experts"]),
                    blk=int(c["row_block"]),
                    m=int(c["m"]),
                )
                nat = float(c["timings"]["native"]["median_us"])
                ape = abs(pred - nat) / nat * 100.0
                self.assertLess(ape, 15.0, f"{c['case_id']} APE {ape:.2f}% >= 15%")

    def test_measured_profile_sha256_unchanged(self) -> None:
        digest = hashlib.sha256(MEASURED_PROFILE_PATH.read_bytes()).hexdigest()
        self.assertEqual(digest, EXPECTED_MEASURED_SHA256)
