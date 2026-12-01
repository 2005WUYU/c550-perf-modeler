"""Tests for MetaX C600-U (xcore1600) calibration, isolation, and cross-architecture generalization."""

import ast
import os
from pathlib import Path
import unittest

from perf_modeler.calibration import (
    C600_RAW_MICROPROBES_M0_M5,
    build_c550_calibrated_profile,
    build_c600_calibrated_profile,
)
from perf_modeler.core.attribution import build_bottleneck_attribution
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.core.unfused_irregular import try_expand_indirect_gather_pool_stage
from perf_modeler.core.unfused_primitives import UnfusedBuildContext
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.kernel_schema import (
    AlgorithmicDAG,
    AxisSpec,
    KernelSpec,
    NumericalContract,
    OccupancyMetrics,
    StageBreakdown,
    StageNode,
    StageOpCounts,
    StrategyPoint,
    TensorAccessSpec,
    TensorContract,
)
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import (
    AxisRole,
    Difficulty,
    Domain,
    DType,
    MemoryLayout,
    MovementEngine,
    ReductionPolicy,
    StageKind,
    SwizzleMode,
)
from perf_modeler.validation import run_c600_module6_blind_validation

WS_ROOT = Path(__file__).resolve().parents[2]


class TestC600AdaptationAndGeneralization(unittest.TestCase):
    """验证 C600 微探针隔离校准、未测缺口显式标注与核心跨架构参数化泛化能力。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.c550 = HardwareProfile.load_json(str(WS_ROOT / "profiles/c550_measured_profile.json"))
        cls.c600 = build_c600_calibrated_profile(C600_RAW_MICROPROBES_M0_M5)

    def test_zero_module6_leakage_and_explicit_calibration_gaps(self) -> None:
        for rel in (
            "perf_modeler/calibration/c600_raw_microprobes.py",
            "perf_modeler/calibration/c600_fitter.py",
        ):
            src = (WS_ROOT / rel).read_text(encoding="utf-8")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn("validation", alias.name)
                        self.assertNotIn("c600_module6_blind_validator", alias.name)
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    self.assertNotIn("validation", mod)
                    self.assertNotIn("c600_module6_blind_validator", mod)
                    for alias in node.names:
                        self.assertNotIn("validation", alias.name)
                        self.assertNotIn("c600_module6_blind_validator", alias.name)
            self.assertNotIn("operators-20261130T095729Z", src)
            self.assertNotIn("5510.91", src)
            self.assertNotIn("6336.00", src)

        self.assertEqual(self.c600.quota.arch_code, "xcore1600")
        self.assertEqual(self.c600.quota.cu_count, 28)
        self.assertEqual(self.c600.quota.shared_mem_per_cu_bytes, 131072)
        self.assertEqual(self.c600.quota.l2_cache_total_bytes, 2 * 1024 * 1024)
        self.assertFalse(self.c600.quota.supports_fp8_mma)
        self.assertFalse(self.c600.quota.supports_int8_mma)
        self.assertTrue(self.c600.quota.bsm_dst_xor_corrupts_data)
        self.assertAlmostEqual(self.c600.compute.units["vfma_f16x2"].peak_rate_tops_burst, 12.98, places=2)
        self.assertGreaterEqual(len(self.c600.fitted_records), 7)

        gaps = (self.c600.supplement or {}).get("calibration_gaps", [])
        self.assertGreaterEqual(len(gaps), 6)
        priorities = {g["priority"] for g in gaps}
        self.assertTrue({"P0", "P1"}.issubset(priorities))
        for g in gaps:
            self.assertTrue(g["param_path"] and g["derivation_basis"] and g["required_probe"])

        disk_profile = WS_ROOT / "profiles/c600_xcore1600_profile.json"
        if disk_profile.is_file():
            loaded = HardwareProfile.load_json(str(disk_profile))
            self.assertEqual(loaded.profile_id, self.c600.profile_id)
            self.assertEqual(loaded.quota.cu_count, 28)

    def test_strategy_generator_and_pruner_adapt_to_c600_quota(self) -> None:
        # 构造共享内存需求为 98,304 B (96 KiB) 的中间分块算子：C550(64 KiB) 拒入主池且剪枝，C600(128 KiB) 合法通过
        dag = AlgorithmicDAG(
            dag_id="large_smem_gemm",
            name="Large SMEM Tile GEMM",
            description="Test 96 KiB shared tile admission on C600 vs pruning on C550",
            axes=[
                AxisSpec("M", 512, AxisRole.PARALLEL, (128,)),
                AxisSpec("N", 512, AxisRole.PARALLEL, (128,)),
                AxisSpec("K", 512, AxisRole.REDUCTION, (192,)),
            ],
            stages=[
                StageNode(
                    stage_id="gemm",
                    name="Main GEMM",
                    kind=StageKind.MMA_LOOP,
                    active_axes=("M", "N", "K"),
                    op_counts=StageOpCounts(per_iter_ops={"mma_auto": 2.0}),
                    accesses=[
                        TensorAccessSpec("A", "read", ("M", "K"), can_stage_in_smem=True),
                        TensorAccessSpec("B", "read", ("K", "N"), can_stage_in_smem=True),
                        TensorAccessSpec("C", "write", ("M", "N")),
                    ],
                )
            ],
            block_threads_candidates=(256,),
            pipeline_stages_candidates=(1,),
            movement_candidates=(MovementEngine.LDG_STS,),
            vector_width_bytes_candidates=(16,),
            swizzle_candidates=(SwizzleMode.PADDING,),
            reduction_candidates=(ReductionPolicy.WAVE_SHUFFLE,),
        )
        spec = KernelSpec(
            op_id="c600_smem_96k_check",
            name="LargeSMEM96K",
            domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.SIMPLE,
            config_id="96k_check",
            description="Verify 96 KiB shared tile eligibility under C600 128 KiB quota",
            tensors=[
                TensorContract("A", (512, 512), DType.FP16, role="input"),
                TensorContract("B", (512, 512), DType.FP16, role="weight"),
                TensorContract("C", (512, 512), DType.FP16, role="output"),
            ],
            candidate_dags=[dag],
            numerical_contract=NumericalContract(min_mul_dtype=DType.FP16, min_acc_dtype=DType.FP32),
        )
        cands_c600 = generate_candidate_strategies(
            spec,
            max_candidates_per_dag=32,
            wave_size=self.c600.quota.wave_size,
            available_units=self.c600.compute.units,
            shared_limit=self.c600.quota.max_shared_mem_per_block_bytes,
            cu_count=self.c600.quota.cu_count,
        )
        self.assertTrue(cands_c600)
        ok_600, _, _, occ_600 = check_constraints_and_occupancy(spec, dag, cands_c600[0], self.c600)
        self.assertTrue(ok_600 and occ_600 is not None)
        self.assertGreater(occ_600.shared_mem_bytes_per_block, self.c550.quota.max_shared_mem_per_block_bytes)
        self.assertLessEqual(occ_600.shared_mem_bytes_per_block, self.c600.quota.max_shared_mem_per_block_bytes)
        self.assertEqual(occ_600.shared_mem_bytes_per_block, 101376)

        ok_550, code_550, _, _ = check_constraints_and_occupancy(spec, dag, cands_c600[0], self.c550)
        self.assertFalse(ok_550)
        self.assertEqual(code_550, "SHARED_MEM_EXCEEDED")

        # 验证 C600 下未核验的 INT8 MMA 与 BSM_DST_XOR 被正确硬拦截，且提示归属 C600-U
        sp_i8 = KernelSpec(
            **{
                **{k: getattr(spec, k) for k in spec.__dataclass_fields__},
                "tensors": [
                    TensorContract("A", (512, 512), DType.INT8, role="input"),
                    TensorContract("B", (512, 512), DType.INT8, role="weight"),
                    TensorContract("C", (512, 512), DType.INT32, role="output"),
                ],
                "numerical_contract": NumericalContract(min_mul_dtype=DType.INT8, min_acc_dtype=DType.INT32),
            }
        )
        pt_i8 = StrategyPoint(**{**cands_c600[0].__dict__, "mul_dtype": DType.INT8, "acc_dtype": DType.INT32})
        ok_i8, code_i8, msg_i8, _ = check_constraints_and_occupancy(sp_i8, dag, pt_i8, self.c600)
        self.assertFalse(ok_i8)
        self.assertEqual(code_i8, "UNSUPPORTED_INT8_MMA")
        self.assertIn("C600-U", msg_i8)

        pt_bsm_xor = StrategyPoint(
            **{
                **cands_c600[0].__dict__,
                "tile_sizes": (("M", 64), ("N", 64), ("K", 32)),
                "movement_engine": MovementEngine.BSM_DIRECT,
                "swizzle_mode": SwizzleMode.SMEM_DST_XOR,
            }
        )
        ok_bx, code_bx, msg_bx, _ = check_constraints_and_occupancy(spec, dag, pt_bsm_xor, self.c600)
        self.assertFalse(ok_bx)
        self.assertEqual(code_bx, "BSM_DST_XOR_DATA_CORRUPTION")
        self.assertIn("C600-U", msg_bx)

    def test_attribution_and_unfused_irregular_use_profile_quotas(self) -> None:
        # 1. unfused_irregular 根据传入的 cu_count(28) 与 l2_cache_total_bytes(2 MiB) 缩放，而非写死 104 / 8 MiB
        t_tbl = TensorContract("Feat", (1024, 1024), DType.FP32, role="input", layout=MemoryLayout.NCHW)
        t_out = TensorContract("Out", (4096, 16), DType.FP32, role="output")
        ax_m = {
            "Q": AxisSpec("Q", 4096, AxisRole.PARALLEL, (64,)),
            "C": AxisSpec("C", 16, AxisRole.PARALLEL, (16,)),
            "K": AxisSpec("K", 8, AxisRole.REDUCTION, (8,)),
        }
        st = StageNode(
            stage_id="interp",
            name="NCHW Interp",
            kind=StageKind.GATHER_SCATTER,
            active_axes=("Q", "C", "K"),
            op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 2.0}),
            accesses=[
                TensorAccessSpec("Feat", "read", ("Q", "C", "K"), is_indirect_gather=True),
                TensorAccessSpec("Out", "write", ("Q", "C")),
            ],
        )
        ctx_c550 = UnfusedBuildContext(
            tmap={"Feat": t_tbl, "Out": t_out}, tensors=[t_tbl, t_out], axes=list(ax_m.values()),
            axis_map=dict(ax_m), edges=[], tile_overrides={"Q": 64}, cu_count=104, l2_cache_total_bytes=8 * 1024 * 1024,
        )
        ctx_c600 = UnfusedBuildContext(
            tmap={"Feat": t_tbl, "Out": t_out}, tensors=[t_tbl, t_out], axes=list(ax_m.values()),
            axis_map=dict(ax_m), edges=[], tile_overrides={"Q": 64}, cu_count=28, l2_cache_total_bytes=2 * 1024 * 1024,
        )
        res_550 = try_expand_indirect_gather_pool_stage(ctx_c550, st, ("Q", "C"), ("K",), 4096 * 16, 8)
        res_600 = try_expand_indirect_gather_pool_stage(ctx_c600, st, ("Q", "C"), ("K",), 4096 * 16, 8)
        self.assertIsNotNone(res_550)
        self.assertIsNotNone(res_600)
        self.assertGreater(res_600[0].op_counts.serial_dep_steps_per_iter, res_550[0].op_counts.serial_dep_steps_per_iter)

        # 2. attribution 施工建议必须反映 C600 的 64KiB/1.7MiB/2MiB 与 0.84 TOps/s SFU
        rep = evaluate_source(
            "import torch.nn.functional as F\n"
            "def flash_fn(q, k, v):\n"
            "    return F.scaled_dot_product_attention(q, k, v)\n",
            {
                "q": {"shape": [1, 4, 512, 64], "dtype": "fp16"},
                "k": {"shape": [1, 4, 512, 64], "dtype": "fp16"},
                "v": {"shape": [1, 4, 512, 64], "dtype": "fp16"},
            },
            profile=self.c600,
        )
        self.assertEqual(rep["profile_id"], self.c600.profile_id)
        self.assertGreater(rep["predicted_us"], 0.0)

        # 检查 _generate_directives 动态文本不包含写死的 C550 数字
        occ = OccupancyMetrics(
            grid_blocks=16, blocks_per_cu_residency=1, active_waves_per_cu=4,
            residency_waves_on_busiest_cu=4, max_blocks_on_busiest_cu=1,
            cu_imbalance_factor=1.0, active_cu_count=16,
            live_registers_per_thread=64, allocated_registers_per_thread=64,
            spill_bytes_per_thread=0, shared_mem_bytes_per_block=81920,
            limiting_resource="shared_mem",
        )
        dummy_spec = KernelSpec(
            op_id="attr_test", name="Attr", domain=Domain.LLM_INFERENCE, difficulty=Difficulty.SIMPLE,
            config_id="cfg", description="", tensors=[],
            candidate_dags=[AlgorithmicDAG("d", "d", "", [AxisSpec("M", 64, AxisRole.PARALLEL, (64,))], [
                StageNode("s", "s", StageKind.SIMT_LOOP, ("M",), StageOpCounts(per_iter_ops={"sfu_exp2": 1.0}), [])
            ])],
        )
        dummy_strat = StrategyPoint("d", (("M", 64),), 256)
        attr = build_bottleneck_attribution(
            dummy_spec, dummy_spec.candidate_dags[0], dummy_strat, occ,
            [
                StageBreakdown(
                    stage_id="s",
                    stage_name="s",
                    hbm_bytes=1024.0,
                    l2_bytes=0.0,
                    smem_bytes=81920.0,
                    spill_bytes=0.0,
                    effective_hbm_bw_gbs=500.0,
                    l2_hit_ratio=0.0,
                    mem_net_us=2.0,
                    comp_net_us=8.0,
                    atomic_net_us=0.0,
                    comm_net_us=0.0,
                    spill_penalty_us=0.0,
                    pipe_fill_drain_us=0.0,
                    launch_sync_us=0.0,
                    stage_total_us=10.0,
                    arithmetic_intensity_flop_per_byte=4.0,
                    dominant_compute_unit="sfu_exp2",
                )
            ],
            10.0, self.c600,
        )
        joined = "\n".join(attr.actionable_directives)
        self.assertIn("64KiB", joined)
        self.assertIn("1.7MiB", joined)
        self.assertIn("0.84 TOps/s", joined)
        self.assertNotIn("2.23 TOps/s", joined)

    def test_c600_module6_blind_validation_flips_and_rank_correlation(self) -> None:
        res = run_c600_module6_blind_validation(self.c600)
        self.assertEqual(res["arch_code"], "xcore1600")
        self.assertGreaterEqual(res["num_latency_cases"], 23)
        self.assertGreaterEqual(res["flip_accuracy_pct"], 90.0, res["flip_checks"])
        self.assertGreaterEqual(res["spearman_rho"], 0.80)

    def test_c550_default_fitter_remains_intact(self) -> None:
        c550_base = build_c550_calibrated_profile()
        self.assertEqual(c550_base.quota.cu_count, 104)
        self.assertEqual(c550_base.quota.shared_mem_per_cu_bytes, 65536)
        self.assertTrue(os.path.isfile(WS_ROOT / "profiles/c550_measured_profile.json"))
