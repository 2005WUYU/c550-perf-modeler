"""平台核心物理机制、硬约束边界、防过拟合审计与 1800 用例完整性测试套件。"""

import glob
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest

from perf_modeler.calibration import build_c550_calibrated_profile
from perf_modeler.catalog import (
    OPERATOR_REGISTRY,
    generate_full_1800_suite,
    generate_operator_configs,
    list_catalog_operators,
)
from perf_modeler.core import (
    PerfModelingPlatform,
    check_constraints_and_occupancy,
    evaluate_strategy_cost,
)
from perf_modeler.schemas import (
    AlgorithmicDAG,
    AxisRole,
    AxisSpec,
    CommOrderPolicy,
    Difficulty,
    Domain,
    DType,
    DynamicStats,
    ExecutionMode,
    HardwareProfile,
    KernelSpec,
    MovementEngine,
    NumericalContract,
    PowerStateMode,
    ReductionPolicy,
    ResidencePolicy,
    StageKind,
    StageNode,
    StageOpCounts,
    StorageSpace,
    StrategyPoint,
    SwizzleMode,
    TensorAccessSpec,
    TensorContract,
    TensorEdge,
    ValueDomain,
)
from perf_modeler.validation import run_module6_blind_validation
from perf_modeler.validation.module6_blind_validator import build_gemm_spec


class TestZeroLeakageAndAntiOverfitting(unittest.TestCase):
    """严格审计校准器与核心物理方程未泄漏第 6 模块测试数据、未硬编码算子分支。"""

    def setUp(self) -> None:
        self.profile = build_c550_calibrated_profile()

    def test_fitted_records_only_cite_modules_0_to_5(self) -> None:
        self.assertGreaterEqual(len(self.profile.fitted_records), 6)
        for rec in self.profile.fitted_records:
            self.assertIn(rec.tier, {"S0", "S1", "S2"})
            self.assertLess(rec.fit_mape_pct, 10.0)
            for src in rec.source_probes:
                self.assertNotIn("Module6", src)
                m = re.search(r"L(\d+)", src)
                if m:
                    line_no = int(m.group(1))
                    self.assertLessEqual(
                        line_no, 625,
                        f"Source probe citation {src} leaks into Module 6 (>L625)!",
                    )

    def test_core_solver_has_no_operator_name_branches(self) -> None:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        core_files = glob.glob(os.path.join(repo_root, "core", "*.py"))
        forbidden_tokens = ["rmsnorm", "swiglu", "dlrm", "3dgs", "mamba", "spec_tree"]
        for path in core_files:
            with open(path, "r", encoding="utf-8") as f:
                code_lines = [
                    ln for ln in f.readlines()
                    if not ln.strip().startswith("#") and '"""' not in ln
                ]
            joined = "\n".join(code_lines).lower()
            for tok in forbidden_tokens:
                self.assertNotIn(
                    f'"{tok}"', joined,
                    f"Core file {path} contains operator-specific string literal '{tok}'!",
                )


class TestHardConstraintsAndEdgeCases(unittest.TestCase):
    """测试全部 8 类硬件/精度/一致性硬约束拦截谓词与边界输入行为。"""

    def setUp(self) -> None:
        self.profile = build_c550_calibrated_profile()
        self.platform = PerfModelingPlatform(self.profile)

    def _minimal_mma_spec(
        self,
        m: int = 64,
        n: int = 64,
        k: int = 64,
        align_b: int = 128,
        req_det: bool = False,
        req_rdma: bool = False,
        val_dom: ValueDomain = ValueDomain.NORMAL,
    ) -> KernelSpec:
        dag = AlgorithmicDAG(
            dag_id="test_dag",
            name="Test MMA",
            description="Unit test DAG",
            axes=[
                AxisSpec("M", m, AxisRole.PARALLEL, (32, 64)),
                AxisSpec("N", n, AxisRole.PARALLEL, (32, 64)),
                AxisSpec("K", k, AxisRole.REDUCTION, (32,)),
            ],
            stages=[
                StageNode(
                    stage_id="s0",
                    name="Main",
                    kind=StageKind.MMA_LOOP,
                    active_axes=("M", "N", "K"),
                    op_counts=StageOpCounts(per_iter_ops={"mma_auto": 2.0, "sfu_trig": 0.1}),
                    accesses=[
                        TensorAccessSpec("A", "read", ("M", "K"), can_stage_in_smem=True),
                        TensorAccessSpec("B", "read", ("K", "N"), can_stage_in_smem=True),
                        TensorAccessSpec("C", "write", ("M", "N")),
                    ],
                )
            ],
        )
        return KernelSpec(
            op_id="test_op",
            name="Test Op",
            domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.SIMPLE,
            config_id="unit",
            description="Test",
            tensors=[
                TensorContract("A", (m, k), DType.FP16, role="input", alignment_bytes=align_b),
                TensorContract("B", (k, n), DType.FP16, role="weight", alignment_bytes=align_b),
                TensorContract("C", (m, n), DType.FP16, role="output", alignment_bytes=align_b),
            ],
            candidate_dags=[dag],
            numerical_contract=NumericalContract(
                min_mul_dtype=DType.FP16,
                min_acc_dtype=DType.FP32,
                require_bitwise_determinism=req_det,
                requires_rdma_gpu_polling=req_rdma,
            ),
            dynamic_stats=DynamicStats(value_domain=val_dom),
        )

    def test_prunes_unsupported_fp8_mma_on_c550(self) -> None:
        sp = self._minimal_mma_spec()
        sp.numerical_contract.min_mul_dtype = DType.FP8_E4M3
        pt = StrategyPoint("test_dag", (("M", 64), ("N", 64), ("K", 32)), 128, mul_dtype=DType.FP8_E4M3, acc_dtype=DType.FP32)
        ok, code, _, _ = check_constraints_and_occupancy(sp, sp.candidate_dags[0], pt, self.profile)
        self.assertFalse(ok)
        self.assertEqual(code, "UNSUPPORTED_FP8_MMA")

    def test_prunes_bsm_dst_xor_silent_corruption(self) -> None:
        sp = self._minimal_mma_spec()
        pt = StrategyPoint(
            "test_dag", (("M", 64), ("N", 64), ("K", 32)), 128,
            movement_engine=MovementEngine.BSM_DIRECT,
            swizzle_mode=SwizzleMode.SMEM_DST_XOR,
            mul_dtype=DType.FP16, acc_dtype=DType.FP32,
        )
        ok, code, _, _ = check_constraints_and_occupancy(sp, sp.candidate_dags[0], pt, self.profile)
        self.assertFalse(ok)
        self.assertEqual(code, "BSM_DST_XOR_DATA_CORRUPTION")

    def test_prunes_tma_on_c550(self) -> None:
        sp = self._minimal_mma_spec()
        pt = StrategyPoint(
            "test_dag", (("M", 64), ("N", 64), ("K", 32)), 128,
            movement_engine=MovementEngine.TMA_BULK,
            mul_dtype=DType.FP16, acc_dtype=DType.FP32,
        )
        ok, code, _, _ = check_constraints_and_occupancy(sp, sp.candidate_dags[0], pt, self.profile)
        self.assertFalse(ok)
        self.assertEqual(code, "UNSUPPORTED_TMA_ENGINE")

    def test_prunes_unaligned_vector_load(self) -> None:
        sp = self._minimal_mma_spec(align_b=2)
        pt = StrategyPoint(
            "test_dag", (("M", 64), ("N", 64), ("K", 32)), 128,
            vector_width_bytes=16, mul_dtype=DType.FP16, acc_dtype=DType.FP32,
        )
        ok, code, _, _ = check_constraints_and_occupancy(sp, sp.candidate_dags[0], pt, self.profile)
        self.assertFalse(ok)
        self.assertEqual(code, "VECTOR_ALIGNMENT_VIOLATION")

    def test_prunes_fast_trig_on_large_angle_and_fp16_acc_and_rdma_default_malloc(self) -> None:
        sp_trig = self._minimal_mma_spec(val_dom=ValueDomain.LARGE_ANGLE)
        pt_trig = StrategyPoint(
            "test_dag", (("M", 64), ("N", 64), ("K", 32)), 128,
            use_fast_approx_trig=True, mul_dtype=DType.FP16, acc_dtype=DType.FP32,
        )
        ok1, code1, _, _ = check_constraints_and_occupancy(sp_trig, sp_trig.candidate_dags[0], pt_trig, self.profile)
        self.assertFalse(ok1)
        self.assertEqual(code1, "FAST_TRIG_ACCURACY_VIOLATION")

        pt_acc = StrategyPoint(
            "test_dag", (("M", 64), ("N", 64), ("K", 32)), 128,
            mul_dtype=DType.FP16, acc_dtype=DType.FP16,
        )
        ok2, code2, _, _ = check_constraints_and_occupancy(sp_trig, sp_trig.candidate_dags[0], pt_acc, self.profile)
        self.assertFalse(ok2)
        self.assertEqual(code2, "ACC_PRECISION_CONTRACT_VIOLATION")

        sp_rdma = self._minimal_mma_spec(req_rdma=True)
        pt_rdma_bad = StrategyPoint("test_dag", (("M", 64), ("N", 64), ("K", 32)), 128, mul_dtype=DType.FP16, acc_dtype=DType.FP32)
        ok3, code3, _, _ = check_constraints_and_occupancy(sp_rdma, sp_rdma.candidate_dags[0], pt_rdma_bad, self.profile)
        self.assertFalse(ok3)
        self.assertEqual(code3, "RDMA_POLL_DEADLOCK_DEFAULT_MALLOC")

        pt_rdma_ok = StrategyPoint(
            "test_dag", (("M", 64), ("N", 64), ("K", 32)), 128,
            alloc_storage_override=StorageSpace.HBM_FINEGRAINED, mul_dtype=DType.FP16, acc_dtype=DType.FP32,
        )
        ok4, _, _, _ = check_constraints_and_occupancy(sp_rdma, sp_rdma.candidate_dags[0], pt_rdma_ok, self.profile)
        self.assertTrue(ok4)

    def test_prunes_non_deterministic_fp_atomic(self) -> None:
        sp = self._minimal_mma_spec(req_det=True)
        pt = StrategyPoint(
            "test_dag", (("M", 64), ("N", 64), ("K", 32)), 128,
            reduction_policy=ReductionPolicy.GLOBAL_ATOMIC_DIRECT,
            mul_dtype=DType.FP16, acc_dtype=DType.FP32,
        )
        ok, code, _, _ = check_constraints_and_occupancy(sp, sp.candidate_dags[0], pt, self.profile)
        self.assertFalse(ok)
        self.assertEqual(code, "NON_DETERMINISTIC_FP_ATOMIC")

    def test_smem_32k_locks_1_block_per_cu_cliff(self) -> None:
        sp = self._minimal_mma_spec(m=128, n=128, k=128)
        # BM=128, BN=128, BK=32, s=2 -> (128*32 + 128*32)*2B*2 = 32768B (恰好 32KiB -> >=2 Blk/CU)
        pt_32k = StrategyPoint(
            "test_dag", (("M", 128), ("N", 128), ("K", 32)), 256,
            pipeline_stages=2, movement_engine=MovementEngine.BSM_DIRECT,
            swizzle_mode=SwizzleMode.GLOBAL_SRC_XOR, mul_dtype=DType.FP16, acc_dtype=DType.FP32,
        )
        ok1, _, _, occ1 = check_constraints_and_occupancy(sp, sp.candidate_dags[0], pt_32k, self.profile)
        self.assertTrue(ok1 and occ1 is not None)
        self.assertEqual(occ1.shared_mem_bytes_per_block, 32768)
        self.assertGreaterEqual(occ1.blocks_per_cu_residency, 2)

        # 加 Padding 后跨过 32KiB -> 锁死 1 Block/CU
        pt_gt32k = StrategyPoint(
            "test_dag", (("M", 128), ("N", 128), ("K", 32)), 256,
            pipeline_stages=2, movement_engine=MovementEngine.BSM_DIRECT,
            swizzle_mode=SwizzleMode.PADDING, mul_dtype=DType.FP16, acc_dtype=DType.FP32,
        )
        ok2, _, _, occ2 = check_constraints_and_occupancy(sp, sp.candidate_dags[0], pt_gt32k, self.profile)
        self.assertTrue(ok2 and occ2 is not None)
        self.assertGreater(occ2.shared_mem_bytes_per_block, 32768)
        self.assertEqual(occ2.blocks_per_cu_residency, 1)

    def test_boundary_dimensions_and_execution_power_modes(self) -> None:
        # 极小维度 (1x1x1) 与奇数质数维度 (129x193x257)
        sp_tiny = self._minimal_mma_spec(m=1, n=1, k=1)
        r_tiny = self.platform.evaluate_kernel(sp_tiny)
        self.assertGreater(r_tiny.optimal_latency_us, 0.0)

        sp_odd = self._minimal_mma_spec(m=129, n=193, k=257)
        sp_odd.execution_mode = ExecutionMode.STANDALONE_EVENT
        r_event = self.platform.evaluate_kernel(sp_odd)

        sp_odd.execution_mode = ExecutionMode.STREAM_AMORTIZED
        r_stream = self.platform.evaluate_kernel(sp_odd)

        sp_odd.execution_mode = ExecutionMode.GRAPH_REPLAY
        r_graph = self.platform.evaluate_kernel(sp_odd)

        self.assertGreater(r_event.optimal_latency_us, r_stream.optimal_latency_us)
        self.assertGreater(r_stream.optimal_latency_us, r_graph.optimal_latency_us)

        # 持续满载热稳态功耗墙耗时 >= 短脉冲峰值态耗时
        sp_big = self._minimal_mma_spec(m=2048, n=2048, k=2048)
        sp_big.power_mode = PowerStateMode.SHORT_BURST
        r_burst = self.platform.evaluate_kernel(sp_big)
        sp_big.power_mode = PowerStateMode.THERMAL_SUSTAINED
        r_sust = self.platform.evaluate_kernel(sp_big)
        self.assertGreater(r_sust.optimal_latency_us, r_burst.optimal_latency_us)

    def test_profile_json_roundtrip(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            tmp_path = tf.name
        try:
            self.profile.save_json(tmp_path)
            loaded = HardwareProfile.load_json(tmp_path)
            self.assertEqual(loaded.profile_id, self.profile.profile_id)
            self.assertEqual(loaded.quota.cu_count, 104)
            self.assertAlmostEqual(loaded.compute.roofline_lp_exponent, self.profile.compute.roofline_lp_exponent)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_new_hard_constraints_and_limiting_resource_accuracy(self) -> None:
        sp = self._minimal_mma_spec(m=128, n=128, k=128)
        dag = sp.candidate_dags[0]

        # 1. BSM_DIRECT 固定为 ldg_b128_bsm (16B)，非 16B 宽度必须拦截
        pt_bsm4 = StrategyPoint(
            "test_dag", (("M", 64), ("N", 64), ("K", 32)), 128,
            movement_engine=MovementEngine.BSM_DIRECT,
            vector_width_bytes=4,
            swizzle_mode=SwizzleMode.GLOBAL_SRC_XOR,
            mul_dtype=DType.FP16, acc_dtype=DType.FP32,
        )
        ok_b4, code_b4, _, _ = check_constraints_and_occupancy(sp, dag, pt_bsm4, self.profile)
        self.assertFalse(ok_b4)
        self.assertEqual(code_b4, "BSM_REQUIRES_16B_VECTOR")

        # 2. 切分流水策略不得取 comm_pipeline_chunks < 2
        pt_chk1 = StrategyPoint(
            "test_dag", (("M", 64), ("N", 64), ("K", 32)), 128,
            comm_order_policy=CommOrderPolicy.EXPERT_CHUNK_PIPELINE,
            comm_pipeline_chunks=1,
            mul_dtype=DType.FP16, acc_dtype=DType.FP32,
        )
        ok_c1, code_c1, _, _ = check_constraints_and_occupancy(sp, dag, pt_chk1, self.profile)
        self.assertFalse(ok_c1)
        self.assertEqual(code_c1, "INVALID_SINGLE_CHUNK_PIPELINE")

        # 3. 超出 C550 可触达 62.94 GiB 显存上限必须拦截
        sp_oom = self._minimal_mma_spec(m=65536, n=65536, k=65536)
        sp_oom.tensors = [
            TensorContract("HugeWeight", (65536, 65536 * 12), DType.FP16, role="weight"),
            TensorContract("A", (64, 64), DType.FP16, role="input"),
            TensorContract("C", (64, 64), DType.FP16, role="output"),
        ]
        pt_ok_base = StrategyPoint(
            "test_dag", (("M", 64), ("N", 64), ("K", 32)), 128,
            mul_dtype=DType.FP16, acc_dtype=DType.FP32,
        )
        ok_oom, code_oom, _, _ = check_constraints_and_occupancy(sp_oom, sp_oom.candidate_dags[0], pt_ok_base, self.profile)
        self.assertFalse(ok_oom)
        self.assertEqual(code_oom, "HBM_CAPACITY_EXCEEDED")

        # 4. BSM_DIRECT 直搬压缩张量无法在进 Shared 途中做硬件解包 -> SMEM_TILE 必须拦截，SMEM_COMPRESSED 允许
        dag_comp = AlgorithmicDAG(
            dag_id="comp_dag",
            name="Compressed Edge Test",
            description="Test BSM compressed unpack",
            axes=[AxisSpec("M", 64, AxisRole.PARALLEL, (64,)), AxisSpec("K", 64, AxisRole.REDUCTION, (32,))],
            stages=[
                StageNode(
                    stage_id="s_comp",
                    name="S",
                    kind=StageKind.MMA_LOOP,
                    active_axes=("M", "K"),
                    op_counts=StageOpCounts(per_iter_ops={"mma_auto": 2.0}),
                    accesses=[TensorAccessSpec("A", "read", ("M", "K"))],
                )
            ],
            edges=[
                TensorEdge(
                    edge_id="e_kv",
                    src_stage_id="s_comp",
                    dst_stage_id="s_comp",
                    indexed_axes=("M", "K"),
                    elem_dtype=DType.FP16,
                    compressed_dtype=DType.FP8_E4M3,
                    allowed_residences=(ResidencePolicy.SMEM_TILE, ResidencePolicy.SMEM_COMPRESSED),
                )
            ],
        )
        sp_comp = KernelSpec(
            op_id="t_comp", name="TC", domain=Domain.LLM_INFERENCE, difficulty=Difficulty.COMPLEX,
            config_id="c0", description="TC",
            tensors=[TensorContract("A", (64, 64), DType.FP16)],
            candidate_dags=[dag_comp],
            numerical_contract=NumericalContract(min_mul_dtype=DType.FP16, min_acc_dtype=DType.FP32),
        )
        pt_unpack_bad = StrategyPoint(
            "comp_dag", (("M", 64), ("K", 32)), 128,
            movement_engine=MovementEngine.BSM_DIRECT, vector_width_bytes=16,
            swizzle_mode=SwizzleMode.GLOBAL_SRC_XOR,
            edge_residences=(("e_kv", ResidencePolicy.SMEM_TILE),),
            mul_dtype=DType.FP16, acc_dtype=DType.FP32,
        )
        ok_ub, code_ub, _, _ = check_constraints_and_occupancy(sp_comp, dag_comp, pt_unpack_bad, self.profile)
        self.assertFalse(ok_ub)
        self.assertEqual(code_ub, "BSM_CANNOT_UNPACK_ON_FLY")

        # 5. smem_bytes == 0 的逐元素算子绝不可误报 shared_memory 为受限源
        zero_smem_checked = 0
        for entry in list_catalog_operators(domain=Domain.LLM_INFERENCE, difficulty=Difficulty.SIMPLE):
            sp_ew = entry.generator()[0]
            rep_ew = self.platform.evaluate_kernel(sp_ew)
            if rep_ew.optimal_strategy.occupancy.shared_mem_bytes_per_block == 0:
                self.assertNotEqual(rep_ew.optimal_strategy.occupancy.limiting_resource, "shared_memory")
                zero_smem_checked += 1
        self.assertGreater(zero_smem_checked, 0)

    def test_kernelspec_json_lossless_roundtrip_and_strict_batch_monotonicity(self) -> None:
        # 1. 复杂多图、含压缩边与跨卡通信的 KernelSpec JSON 无损往返校验
        for op_id in ["llm_c01_spec_tree_paged_fp8_gqa", "aigc_c01_deformable_3d_sampling_bwd"]:
            orig_spec = generate_operator_configs(op_id)[6]
            rep_orig = self.platform.evaluate_kernel(orig_spec)
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
                sp_path = tf.name
            try:
                orig_spec.save_json(sp_path)
                reloaded_spec = KernelSpec.load_json(sp_path)
                rep_reloaded = self.platform.evaluate_kernel(reloaded_spec)
                self.assertAlmostEqual(rep_orig.optimal_latency_us, rep_reloaded.optimal_latency_us, places=4)
                self.assertEqual(
                    rep_orig.optimal_strategy.strategy.short_summary(),
                    rep_reloaded.optimal_strategy.strategy.short_summary(),
                )
            finally:
                if os.path.exists(sp_path):
                    os.remove(sp_path)

        # 2. SIMT_GEMM Tile16 与 Tile32 随 Batch = 1..8 增长必须严格单调递增
        for t_sz in [16, 32]:
            preds = []
            for b in range(1, 9):
                sp_b = build_gemm_spec(256, 256, 256, DType.FP32, use_simt_only=True, batch=b)
                dag_b = sp_b.candidate_dags[0]
                tp = (("B", 1), ("M", t_sz), ("N", t_sz), ("K", 16)) if b > 1 else (("M", t_sz), ("N", t_sz), ("K", 16))
                pt_b = StrategyPoint(
                    dag_id=dag_b.dag_id, tile_sizes=tp, block_threads=256,
                    movement_engine=MovementEngine.LDG_STS, vector_width_bytes=4,
                    swizzle_mode=SwizzleMode.PADDING, mul_dtype=DType.FP32, acc_dtype=DType.FP32,
                )
                ok_b, _, _, occ_b = check_constraints_and_occupancy(sp_b, dag_b, pt_b, self.profile)
                self.assertTrue(ok_b and occ_b is not None)
                p_us, _, _ = evaluate_strategy_cost(sp_b, dag_b, pt_b, occ_b, self.profile)
                preds.append(p_us)
            for i in range(len(preds) - 1):
                self.assertLess(
                    preds[i], preds[i + 1],
                    f"Non-monotonic latency on Tile{t_sz} between Batch={i+1} ({preds[i]}) and Batch={i+2} ({preds[i+1]})!",
                )


class TestModule6BlindValidationAnd1800Catalog(unittest.TestCase):
    """验证第 6 模块盲测准确度与 90×20=1800 测试集结构及物理不变量完整性。"""

    def test_module6_blind_generalization_accuracy(self) -> None:
        profile = build_c550_calibrated_profile()
        res = run_module6_blind_validation(profile)
        self.assertEqual(res["flip_accuracy_pct"], 100.0)
        self.assertLess(res["mape_pct"], 10.0)
        self.assertGreater(res["spearman_rho"], 0.985)

    def test_catalog_90_ops_x_20_configs_completeness_and_24gpu_sharding(self) -> None:
        self.assertEqual(len(OPERATOR_REGISTRY), 90)
        for dom in Domain:
            self.assertEqual(len(list_catalog_operators(domain=dom)), 30)
            for diff in Difficulty:
                cell = list_catalog_operators(domain=dom, difficulty=diff)
                self.assertEqual(len(cell), 10)

        all_specs = generate_full_1800_suite()
        self.assertEqual(len(all_specs), 1800)

        # 校验每个算子的 20 个 config_id 互不重复
        for op_id in OPERATOR_REGISTRY:
            cfgs = generate_operator_configs(op_id)
            self.assertEqual(len(cfgs), 20)
            cfg_ids = {c.config_id for c in cfgs}
            self.assertEqual(len(cfg_ids), 20, f"Duplicate config_id in {op_id}")

        # 校验 24 卡分片无遗漏无重复
        shards = [
            [sp.op_id + ":" + sp.config_id for idx, sp in enumerate(all_specs) if idx % 24 == r]
            for r in range(24)
        ]
        flat = [item for sub in shards for item in sub]
        self.assertEqual(len(flat), 1800)
        self.assertEqual(len(set(flat)), 1800)

    def test_complex_flagship_operators_select_sound_strategies(self) -> None:
        profile = build_c550_calibrated_profile()
        plat = PerfModelingPlatform(profile, max_candidates_per_dag=300)

        # 1. 树状推测解码 FP8-KV GQA：拦截原生 FP8 MMA，锁定压缩 FP8 SMEM + 16B BSM 直搬 + 32KiB 双块驻留
        spec_c01 = generate_operator_configs("llm_c01_spec_tree_paged_fp8_gqa")[10]
        rep_c01 = plat.evaluate_kernel(spec_c01)
        self.assertEqual(rep_c01.optimal_strategy.strategy.mul_dtype, DType.BF16)
        self.assertEqual(rep_c01.optimal_strategy.strategy.vector_width_bytes, 16)
        self.assertGreaterEqual(rep_c01.optimal_latency_us, rep_c01.optimal_strategy.naive_lower_bound_us)
        self.assertTrue(any(p.violation_code == "UNSUPPORTED_FP8_MMA" for p in rep_c01.pruned_samples))

        # 2. 跨机混合 EP：拦截默认 mcMalloc 死锁，锁定 Finegrained + 行独占聚集
        spec_c03 = generate_operator_configs("llm_c03_moe_ep_hybrid_dispatch_combine")[5]
        rep_c03 = plat.evaluate_kernel(spec_c03)
        self.assertEqual(rep_c03.optimal_strategy.strategy.alloc_storage_override, StorageSpace.HBM_FINEGRAINED)
        self.assertEqual(rep_c03.optimal_strategy.strategy.reduction_policy, ReductionPolicy.ROW_EXCLUSIVE_GATHER)
        self.assertGreaterEqual(rep_c03.optimal_latency_us, rep_c03.optimal_strategy.naive_lower_bound_us)
        self.assertTrue(any(p.violation_code == "RDMA_POLL_DEADLOCK_DEFAULT_MALLOC" for p in rep_c03.pruned_samples))

        # 3. AIGC 3D 可变形采样反向：双 DAG 横向竞标锁定无原子基数分桶 DAG_2 远快于原子散射 DAG_1 且严格不低于物理下界
        spec_ac01 = generate_operator_configs("aigc_c01_deformable_3d_sampling_bwd")[6]
        rep_ac01 = plat.evaluate_kernel(spec_ac01)
        self.assertEqual(rep_ac01.optimal_strategy.strategy.dag_id, "radix_bucket_row_exclusive_gather")
        self.assertGreaterEqual(rep_ac01.optimal_latency_us, rep_ac01.optimal_strategy.naive_lower_bound_us)

    def test_1800_suite_physical_invariants(self) -> None:
        ws_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        suite_path = os.path.join(ws_root, "build", "c550_1800_suite_predictions.json")
        if os.path.exists(suite_path):
            with open(suite_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            recs = payload["records"]
            self.assertEqual(len(recs), 1800)
            for r in recs:
                self.assertGreaterEqual(
                    r["predicted_optimal_us"] + 1e-6,
                    r["naive_lower_bound_us"],
                    f"Lower-bound violation on {r['op_id']}:{r['config_id']}",
                )
                if r["smem_bytes"] == 0:
                    self.assertNotEqual(r["limiting_resource"], "shared_memory")
                if "eng=bsm_direct" in r["optimal_strategy"]:
                    self.assertIn("vec=16B", r["optimal_strategy"])
                self.assertNotIn("chunk_pipeline:c1 ", r["optimal_strategy"])

    def test_cli_shard_run_custom_spec_and_merge_shards(self) -> None:
        from perf_modeler.cli import main
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_p = os.path.join(tmpdir, "raw.json")
            prof_p = os.path.join(tmpdir, "prof.json")
            shard0_json = os.path.join(tmpdir, "shard_0.json")
            shard0_md = os.path.join(tmpdir, "shard_0.md")
            shard1_json = os.path.join(tmpdir, "shard_1.json")
            shard1_md = os.path.join(tmpdir, "shard_1.md")
            merged_json = os.path.join(tmpdir, "merged.json")
            merged_md = os.path.join(tmpdir, "merged.md")
            spec_json = os.path.join(tmpdir, "custom_spec.json")
            rep_json = os.path.join(tmpdir, "custom_rep.json")

            rc_cal = main(["calibrate", "--raw-out", raw_p, "--profile-out", prof_p])
            self.assertEqual(rc_cal, 0)

            # 测试自定义 KernelSpec 导出与外部 JSON 输入预测
            rc_dump = main([
                "predict", "--profile", prof_p,
                "--op-id", "llm_c01_spec_tree_paged_fp8_gqa", "--config-index", "0",
                "--dump-spec-json", spec_json, "--max-candidates", "120",
            ])
            self.assertEqual(rc_dump, 0)
            self.assertTrue(os.path.exists(spec_json))

            rc_custom = main([
                "predict", "--profile", prof_p,
                "--spec-json", spec_json, "--report-out", rep_json, "--max-candidates", "120",
            ])
            self.assertEqual(rc_custom, 0)
            self.assertTrue(os.path.exists(rep_json))

            # 测试 24 卡中的第 0 号与第 1 号分片并执行 merge-shards 聚合 (75 + 75 = 150 个用例)
            for sid, sj, sm in [(0, shard0_json, shard0_md), (1, shard1_json, shard1_md)]:
                rc_s = main([
                    "run-suite", "--profile", prof_p, "--mode", "offline-predict",
                    "--shard-id", str(sid), "--num-shards", "24", "--max-candidates", "80",
                    "--json-out", sj, "--md-out", sm,
                ])
                self.assertEqual(rc_s, 0)

            rc_merge = main([
                "merge-shards",
                "--shard-glob", os.path.join(tmpdir, "shard_*.json"),
                "--json-out", merged_json,
                "--md-out", merged_md,
            ])
            self.assertEqual(rc_merge, 0)
            with open(merged_json, "r", encoding="utf-8") as f:
                merged_data = json.load(f)
            self.assertEqual(merged_data["total_cases_evaluated"], 150)

            # 无 GPU 环境下强开 c550-verify 应明确抛出 RuntimeError
            with self.assertRaises(RuntimeError):
                main([
                    "run-suite",
                    "--profile", prof_p,
                    "--mode", "c550-verify",
                    "--shard-id", "0",
                    "--num-shards", "24",
                    "--json-out", shard0_json,
                    "--md-out", shard0_md,
                ])

            # 非法算子 ID 应抛出 KeyError
            with self.assertRaises(KeyError):
                generate_operator_configs("non_existent_op_xyz")

    def test_supplement_device_artifact(self) -> None:
        from pathlib import Path
        from c550_supplement_probes.report_supplement import check_measurements

        ws_root = Path(__file__).resolve().parents[2]
        single_path = ws_root / "profiles/c550_supplement_probes.json"
        if single_path.is_file():
            check_measurements(json.loads(single_path.read_text(encoding="utf-8")))
        multi_path = ws_root / "profiles/c550_supplement_probes_3nodes.json"
        if multi_path.is_file():
            multi_payload = json.loads(multi_path.read_text(encoding="utf-8"))
            self.assertEqual(len(multi_payload.get("nodes", [])), 3)
            for node_entry in multi_payload["nodes"]:
                check_measurements(node_entry)

    def test_c550_gap_probes_cpp17_compile_and_json_schema(self) -> None:
        if shutil.which("clang++") is None:
            self.skipTest("clang++ not available on host")
        ws_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        cu_path = os.path.join(ws_root, "c550_supplement_probes", "c550_gap_probes.cu")
        with open(cu_path, "r", encoding="utf-8") as f:
            src = f.read()

        # 1. 无 <mc_runtime.h> 时必须直接编译报错拦截，严禁静默退化为整数循环
        with tempfile.TemporaryDirectory() as td_fail:
            fail_cpp = os.path.join(td_fail, "fail_check.cpp")
            with open(fail_cpp, "w", encoding="utf-8") as ff:
                ff.write(src)
            proc_fail = subprocess.run(
                ["clang++", "-std=c++17", "-fsyntax-only", fail_cpp],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc_fail.returncode, 0)
            self.assertIn("integer fallback is strictly forbidden", proc_fail.stderr)

        # 2. 提供宿主测试桩 <mc_runtime.h>，直接编译并运行真实 MACA 探针源码，校验数值自检与 JSON 契约
        host_cpp = src.replace("extern __shared__ unsigned local[];", "static unsigned local[16384];")
        host_cpp = host_cpp.replace(
            "for(unsigned j=threadIdx.x;j<16384;j+=blockDim.x) local[j]=0;",
            "if (threadIdx.x + 1 == blockDim.x) std::memset(local, 0, sizeof(local));",
        )
        host_cpp = host_cpp.replace("static constexpr size_t bytes=64ULL<<20;", "static constexpr size_t bytes=64ULL<<10;")

        def _rewrite_launch(match: re.Match) -> str:
            fn_expr = match.group(1).strip()
            cfg = [c.strip() for c in match.group(2).split(",")]
            args = match.group(3)
            g_expr, b_expr = cfg[0], cfg[1]
            s_expr = cfg[2] if len(cfg) >= 3 else "0"
            return (
                f"([&]() {{ (void)({s_expr}); unsigned _g = unsigned({g_expr}), _b = unsigned({b_expr}); "
                f"blockDim.x = _b; for (unsigned _bx = 0; _bx < _g; ++_bx) {{ blockIdx.x = _bx; "
                f"for (int _tx = int(_b) - 1; _tx >= 0; --_tx) {{ threadIdx.x = unsigned(_tx); {fn_expr}({args}); }} }} }})()"
            )

        host_cpp = re.sub(
            r"([A-Za-z0-9_<>:]+)\s*<<<([^<>]+)>>>\s*\(([^;]*)\)",
            _rewrite_launch,
            host_cpp,
        )
        stub_hdr = """
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define __global__
#define __device__
#define __shared__
struct Dim3 { unsigned x = 0; };
static Dim3 blockIdx{0}, blockDim{256}, threadIdx{0};
inline void __syncthreads() {}
inline unsigned long long clock64() { static unsigned long long c = 0; c += 100000ULL; return c; }
inline unsigned atomicAdd(unsigned* p, unsigned v) { unsigned o = *p; *p += v; return o; }
inline unsigned atomicSub(unsigned* p, unsigned v) { unsigned o = *p; *p -= v; return o; }
inline unsigned atomicMax(unsigned* p, unsigned v) { unsigned o = *p; if (v > o) *p = v; return o; }
using _MxcInt2 = int __attribute__((ext_vector_type(2)));
using _MxcInt4 = int __attribute__((ext_vector_type(4)));
using _MxcFloat4 = float __attribute__((ext_vector_type(4)));
inline _MxcInt4 __builtin_mxc_mma_16x16x16i8(int, int, _MxcInt4 c) { return c + 16; }
inline _MxcFloat4 __builtin_mxc_mma_16x16x16f16(_MxcInt2, _MxcInt2, _MxcFloat4 c) { return c + 16.0f; }
inline _MxcFloat4 __builtin_mxc_mma_16x16x16bf16(_MxcInt2, _MxcInt2, _MxcFloat4 c) { return c + 16.0f; }
enum mcError_t { mcSuccess = 0, mcErrorPeerAccessAlreadyEnabled = 1 };
enum mcMemcpyKind { mcMemcpyHostToDevice = 1, mcMemcpyDeviceToHost = 2 };
using mcEvent_t = int;
using mcStream_t = int;
struct mcDeviceProp_t { char name[64] = "MetaX C550 HostStub"; int multiProcessorCount = 2; int warpSize = 64; };
struct mcFuncAttributes { int numRegs = 48; size_t localSizeBytes = 0; };
inline const char* mcGetErrorString(mcError_t) { return "ok"; }
inline mcError_t mcGetLastError() { return mcSuccess; }
inline mcError_t mcGetDeviceCount(int* c) { *c = 2; return mcSuccess; }
inline mcError_t mcSetDevice(int) { return mcSuccess; }
inline mcError_t mcGetDeviceProperties(mcDeviceProp_t* p, int) { *p = mcDeviceProp_t{}; return mcSuccess; }
inline mcError_t mcDeviceGetPCIBusId(char* b, int len, int d) { std::snprintf(b, size_t(len), "0000:0%d:00.0", d + 1); return mcSuccess; }
inline mcError_t mcMalloc(void** p, size_t n) { *p = std::calloc(1, n ? n : 1); return mcSuccess; }
inline mcError_t mcFree(void* p) { std::free(p); return mcSuccess; }
inline mcError_t mcMemset(void* p, int v, size_t n) { std::memset(p, v, n); return mcSuccess; }
inline mcError_t mcMemcpy(void* dst, const void* src, size_t n, mcMemcpyKind) { std::memcpy(dst, src, n); return mcSuccess; }
inline mcError_t mcMemcpyPeerAsync(void* dst, int, const void* src, int, size_t n, mcStream_t) { std::memcpy(dst, src, n); return mcSuccess; }
inline mcError_t mcDeviceEnablePeerAccess(int, unsigned int) { return mcSuccess; }
inline mcError_t mcDeviceCanAccessPeer(int* c, int, int) { *c = 1; return mcSuccess; }
inline mcError_t mcDeviceSynchronize() { return mcSuccess; }
inline mcError_t mcStreamCreate(mcStream_t* s) { *s = 1; return mcSuccess; }
inline mcError_t mcStreamDestroy(mcStream_t) { return mcSuccess; }
inline mcError_t mcStreamSynchronize(mcStream_t) { return mcSuccess; }
inline mcError_t mcEventCreate(mcEvent_t* e) { *e = 1; return mcSuccess; }
inline mcError_t mcEventDestroy(mcEvent_t) { return mcSuccess; }
inline mcError_t mcEventRecord(mcEvent_t, mcStream_t = 0) { return mcSuccess; }
inline mcError_t mcEventSynchronize(mcEvent_t) { return mcSuccess; }
inline mcError_t mcEventElapsedTime(float* ms, mcEvent_t, mcEvent_t) { *ms = 1.0f; return mcSuccess; }
inline mcError_t mcFuncGetAttributes(mcFuncAttributes* a, const void*) { a->numRegs = 48; a->localSizeBytes = 64; return mcSuccess; }
template<typename F> mcError_t mcOccupancyMaxActiveBlocksPerMultiprocessor(int* n, F, int, int smem) { *n = (smem > 32768) ? 1 : 2; return mcSuccess; }
"""
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "mc_runtime.h"), "w", encoding="utf-8") as fh:
                fh.write(stub_hdr)
            cpp_p = os.path.join(td, "probe_check.cpp")
            bin_p = os.path.join(td, "probe_check")
            with open(cpp_p, "w", encoding="utf-8") as fc:
                fc.write(host_cpp)
            subprocess.run(
                ["clang++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{td}", cpp_p, "-o", bin_p],
                check=True,
            )
            stdout = subprocess.check_output([bin_p], text=True)
            parsed = json.loads(stdout)
            for key in [
                "device",
                "compute_units",
                "warp_size",
                "smem_occupancy_ladder_1kib_256thr",
                "register_granularity_ladder_256thr",
                "bare_mma_multi_cu_scaling",
                "atomic_bucket_sweep_grid104x256",
                "fixed_occupancy_local_spill_curve",
                "compiler_spill_pressure_curve",
                "intra_node_p2p_unidirectional_gbs",
                "intra_node_p2p_bidirectional_gbs",
                "all_devices_ring_concurrent_agg_bw_gbs",
            ]:
                self.assertIn(key, parsed)
            self.assertEqual(len(parsed["smem_occupancy_ladder_1kib_256thr"]), 65)

    def test_no_forbidden_simile_phrases_in_new_files(self) -> None:
        ws_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        targets = (
            glob.glob(os.path.join(ws_root, "perf_modeler", "**", "*.py"), recursive=True)
            + glob.glob(os.path.join(ws_root, "scripts", "*.py"))
            + [
                os.path.join(ws_root, "README.md"),
                os.path.join(ws_root, "docs", "03_C550性能建模与寻优平台架构与推导规范.md"),
                os.path.join(ws_root, "docs", "C550部署与测量记录.md"),
                os.path.join(ws_root, "c550_supplement_probes", "c550_gap_probes.cu"),
            ]
        )
        forbidden = ["就像", "好比", "宛如", "犹如", "木桶", "打个比方"]
        for fp in targets:
            if not os.path.exists(fp) or fp.endswith(("test_platform_and_generalization.py", "test_generalization_and_mechanisms.py")):
                continue
            with open(fp, "r", encoding="utf-8") as f:
                txt = f.read()
            for word in forbidden:
                self.assertNotIn(word, txt, f"Forbidden simile phrase '{word}' found in {fp}")


if __name__ == "__main__":
    unittest.main()
