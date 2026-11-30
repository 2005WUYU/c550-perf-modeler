"""新增物理子系统机制、补测微探针集成、候选预算稳定性与全局防过拟合单元测试。"""

import ast
import glob
import json
import os
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request
from argparse import Namespace
from dataclasses import replace

from perf_modeler.calibration import apply_supplement, build_c550_calibrated_profile
from perf_modeler.catalog import (
    OPERATOR_REGISTRY,
    generate_full_1800_suite,
    generate_operator_configs,
)
from perf_modeler.core import PerfModelingPlatform
from perf_modeler.core.atomic_spill_model import evaluate_atomic_duration_us
from perf_modeler.core.comm_overlap_model import estimate_comm_stage_us
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.memory_model import _buffered_panel_bytes_per_wave
from perf_modeler.core.stage_graph import (
    compute_stage_grid_blocks,
    is_stage_standalone_kernel,
    resolve_atomic_contiguous_width,
    resolve_stage_axes,
)
from perf_modeler.schemas import (
    AlgorithmicDAG,
    AxisRole,
    AxisSpec,
    Difficulty,
    Domain,
    DType,
    DynamicStats,
    ExecutionMode,
    KernelSpec,
    MovementEngine,
    NumericalContract,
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
)

WS_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestGeneralizationAndPhysicalMechanisms(unittest.TestCase):
    """验证逐阶段收缩语义、多 Bank 向量合并原子、四档计时口径、跨机 RoCE 与补测校准溯源。"""

    @classmethod
    def setUpClass(cls) -> None:
        supp_path = os.path.join(WS_ROOT, "profiles", "c550_supplement_probes_3nodes.json")
        cls.base_profile = build_c550_calibrated_profile()
        cls.meas_profile = build_c550_calibrated_profile()
        apply_supplement(cls.meas_profile, supp_path)
        cls.platform = PerfModelingPlatform(cls.meas_profile, max_candidates_per_dag=240)

    def test_buffered_request_window_tracks_panel_bytes_and_available_work(self) -> None:
        # Five output tiles, three K panels per tile, two CTAs per Split-K group.
        # Each group splits its panels 2 + 1. A two-stage pipeline can hold all
        # three across the two CTAs, whereas a single stage holds two panels.
        kib = 1024
        args = dict(total_staged_bytes=5 * 3 * 12 * kib, grid_blocks=10,
                    reduction_panels=3, split_k=2, shared_bytes_per_cta=64 * kib,
                    waves_per_cta=2)
        self.assertEqual(_buffered_panel_bytes_per_wave(pipeline_stages=1, **args), 6 * kib)
        self.assertEqual(_buffered_panel_bytes_per_wave(pipeline_stages=2, **args), 9 * kib)
        self.assertEqual(_buffered_panel_bytes_per_wave(pipeline_stages=4, **args), 9 * kib)
        args["shared_bytes_per_cta"] = 16 * kib
        self.assertEqual(_buffered_panel_bytes_per_wave(pipeline_stages=2, **args), 8 * kib)

    def test_stage_graph_contraction_axes_and_standalone_grids(self) -> None:
        # 1. MoE Dispatch+GEMM+Combine: K=4096 在专家 GEMM 中为归约轴，在 Combine 阶段转为并行输出轴且网格 >> 1 CTA
        sp_moe = generate_operator_configs("llm_c03_moe_ep_hybrid_dispatch_combine")[1]
        dag_moe = sp_moe.candidate_dags[0]
        rep_moe = self.platform.evaluate_kernel(sp_moe)
        sig_moe = rep_moe.unfused_reference_eval.strategy

        st_gemm = next(s for s in dag_moe.stages if s.stage_id == "main_comp")
        st_comb = next(s for s in dag_moe.stages if s.stage_id == "combine_reduce")
        par_g, red_g = resolve_stage_axes(dag_moe, st_gemm, sig_moe, force_unfused_stages=True)
        par_c, red_c = resolve_stage_axes(dag_moe, st_comb, sig_moe, force_unfused_stages=True)

        self.assertIn("K", [a.name for a in red_g])
        self.assertIn("K", [a.name for a in par_c])
        self.assertEqual(len(red_c), 0)
        grid_comb = compute_stage_grid_blocks(dag_moe, st_comb, sig_moe, force_unfused_stages=True)
        self.assertGreaterEqual(grid_comb, 256)

        # 2. 显式物化 Attention: S_kv 在 QK 为并行轴，在 Softmax 与 PV 自动反转为归约轴
        sp_fa = generate_operator_configs("llm_m05_flash_attn_prefill_causal")[0]
        dag_exp = next(d for d in sp_fa.candidate_dags if d.dag_id == "explicit_materialized_attn")
        dummy_sig = StrategyPoint(
            dag_id=dag_exp.dag_id,
            tile_sizes=(("BG", 1), ("M_q", 64), ("S_kv", 64), ("D", 128)),
            block_threads=256,
            mul_dtype=DType.FP16,
            acc_dtype=DType.FP32,
        )
        par_qk, red_qk = resolve_stage_axes(dag_exp, dag_exp.stages[0], dummy_sig, True)
        par_pv, red_pv = resolve_stage_axes(dag_exp, dag_exp.stages[2], dummy_sig, True)
        self.assertIn("S_kv", [a.name for a in par_qk])
        self.assertIn("D", [a.name for a in red_qk])
        self.assertIn("D", [a.name for a in par_pv])
        self.assertIn("S_kv", [a.name for a in red_pv])

        # 3. 小 Batch 大词表物化归约 (M=32, V=151936): 独立归约核按行并行启动 32 个 CTA 而非退化为 1 个 CTA
        sp_ce = generate_operator_configs("llm_c07_chunked_vocab_logprob_entropy")[0]
        dag_mat = next(d for d in sp_ce.candidate_dags if d.dag_id == "materialized_full_logits_ce")
        st_lse = dag_mat.stages[1]
        sig_ce = StrategyPoint(
            dag_id=dag_mat.dag_id,
            tile_sizes=(("V_chunk", 1), ("M", 64), ("V_sub", 128), ("K", 32)),
            block_threads=256,
            edge_residences=(("full_logits_buf", ResidencePolicy.MATERIALIZE_GLOBAL),),
            mul_dtype=DType.FP16,
            acc_dtype=DType.FP32,
        )
        self.assertTrue(is_stage_standalone_kernel(dag_mat, st_lse, sig_ce, True))
        self.assertEqual(compute_stage_grid_blocks(dag_mat, st_lse, sig_ce, True), 32)

        # 4. StageNode.reduction_axes 与 STANDALONE_GRAPH JSON 无损往返序列化
        sp_rt = replace(sp_ce, execution_mode=ExecutionMode.STANDALONE_GRAPH)
        restored = KernelSpec.from_dict(json.loads(json.dumps(sp_rt.to_dict())))
        self.assertEqual(restored.execution_mode, ExecutionMode.STANDALONE_GRAPH)
        self.assertEqual(restored.candidate_dags[1].stages[1].reduction_axes, ("V_chunk", "V_sub"))

    def test_multibank_l2_and_vector_coalesced_atomics(self) -> None:
        # W_contig 提取：1D 标量直方图为 1，2D 嵌入梯度行散射为 D
        sp_hist = generate_operator_configs("rec_s10_weighted_scatter_histogram")[0]
        sp_tbe = generate_operator_configs("rec_c02_tbe_backward_grad_scatter_dedup")[17]
        w_hist = resolve_atomic_contiguous_width(sp_hist, sp_hist.candidate_dags[0].stages[0])
        dag_tbe_atom = next(d for d in sp_tbe.candidate_dags if d.dag_id == "query_parallel_atomic_scatter")
        w_tbe = resolve_atomic_contiguous_width(sp_tbe, dag_tbe_atom.stages[0])
        self.assertEqual(w_hist, 1)
        self.assertEqual(w_tbe, 128)

        # 相同总标量原子更新数下，128 维连续特征行 (16B 合并 + 16-Bank L2 条带化) 远快于单地址 1D 标量桶争用
        sig_atom = StrategyPoint(
            dag_id="atom_test",
            tile_sizes=(("Q", 1024),),
            block_threads=256,
            vector_width_bytes=16,
            reduction_policy=ReductionPolicy.GLOBAL_ATOMIC_DIRECT,
            mul_dtype=DType.FP32,
            acc_dtype=DType.FP32,
        )
        sp_1d = KernelSpec(
            op_id="ut_atom_1d",
            name="1D Scalar Atomic",
            domain=Domain.SEARCH_REC,
            difficulty=Difficulty.SIMPLE,
            config_id="ut",
            description="ut",
            tensors=[TensorContract("Hist", (1024,), DType.FP32, role="inout")],
            candidate_dags=[],
            dynamic_stats=DynamicStats(atomic_hot_collision_ratio=0.90, atomic_hot_buckets=8),
        )
        sp_2d = replace(sp_1d, tensors=[TensorContract("GradTable", (100000, 128), DType.FP32, role="inout")])
        _, occ_1cu = check_constraints_and_occupancy(
            sp_hist, sp_hist.candidate_dags[0],
            StrategyPoint(sp_hist.candidate_dags[0].dag_id, (("Q", sp_hist.tensors[0].shape[0]), ("D", 1), ("L", 1)), 256, mul_dtype=DType.UINT32, acc_dtype=DType.UINT32),
            self.meas_profile,
        )[2:]
        occ_full = replace(occ_1cu, grid_blocks=4096, active_cu_count=104)

        t_1d_us = evaluate_atomic_duration_us(
            spec=sp_1d, strategy=sig_atom, occ=occ_full, profile=self.meas_profile,
            total_updates=5.0e7, dtype=DType.FP32, is_cas=False, contiguous_width=1,
        )
        t_2d_us = evaluate_atomic_duration_us(
            spec=sp_2d, strategy=sig_atom, occ=occ_full, profile=self.meas_profile,
            total_updates=5.0e7, dtype=DType.FP32, is_cas=False, contiguous_width=128,
        )
        self.assertLess(t_2d_us * 5.0, t_1d_us)

        # 多活跃 CU 并发吞吐严格快于单活跃 CU
        t_single_cu_us = evaluate_atomic_duration_us(
            spec=sp_2d, strategy=sig_atom, occ=replace(occ_full, grid_blocks=1, active_cu_count=1),
            profile=self.meas_profile, total_updates=5.0e7, dtype=DType.FP32,
            is_cas=False, contiguous_width=128,
        )
        self.assertLess(t_2d_us, t_single_cu_us)

    def test_execution_modes_standalone_graph_ordering_and_multikernel_scaling(self) -> None:
        sp_multi = generate_operator_configs("llm_m09_linear_bias_gelu_epilogue")[0]
        lats = {}
        for mode in (
            ExecutionMode.GRAPH_REPLAY,
            ExecutionMode.STREAM_AMORTIZED,
            ExecutionMode.STANDALONE_GRAPH,
            ExecutionMode.STANDALONE_EVENT,
        ):
            rep = self.platform.evaluate_kernel(replace(sp_multi, execution_mode=mode))
            lats[mode] = rep.unfused_reference_latency_us

        self.assertLessEqual(lats[ExecutionMode.GRAPH_REPLAY], lats[ExecutionMode.STREAM_AMORTIZED])
        self.assertLessEqual(lats[ExecutionMode.STREAM_AMORTIZED], lats[ExecutionMode.STANDALONE_GRAPH])
        self.assertLess(lats[ExecutionMode.STANDALONE_GRAPH], lats[ExecutionMode.STANDALONE_EVENT])

    def test_single_node_metaxlink_vs_multinode_shared_nic_roce(self) -> None:
        payload = 8 * 1024 * 1024  # 8 MiB per rank
        st_1 = StageNode("c1", "1-pair RoCE", StageKind.P2P_RDMA, (), comm_primitive="roce_write", comm_world_size=1, comm_Payload_bytes=payload)
        st_8 = replace(st_1, comm_world_size=8)
        st_16 = replace(st_1, comm_world_size=16)
        st_24 = replace(st_1, comm_world_size=24)

        t_1 = estimate_comm_stage_us(st_1, payload, self.meas_profile)
        t_8 = estimate_comm_stage_us(st_8, payload, self.meas_profile)
        t_16 = estimate_comm_stage_us(st_16, payload, self.meas_profile)
        t_24 = estimate_comm_stage_us(st_24, payload, self.meas_profile)

        # 8 卡机内走 MetaXLink 环 (~52 GB/s/rank)，显著快于单对 RoCE (~22 GB/s) 与多机共享网卡环 (~2.17 GB/s/rank)
        self.assertLess(t_8, t_1)
        self.assertGreater(t_16, t_1 * 4.0)
        self.assertAlmostEqual(t_16, t_24, places=3)
        self.assertAlmostEqual(t_24, 3862.968, delta=5.0)

    def test_supplement_3node_and_roce_calibration_zero_leakage(self) -> None:
        p = self.meas_profile
        self.assertEqual(p.quota.register_alloc_granularity_256thr, 8)
        self.assertEqual(p.quota.subcores_per_cu, 4)
        self.assertAlmostEqual(p.compute.units["mma_i8"].peak_rate_tops_burst, 350.03, places=1)
        self.assertAlmostEqual(p.interconnect.intra_node_8gpu_ring_agg_bw_gbs or 0.0, 418.31, places=1)
        self.assertEqual(len(p.atomics.global_u32_add_bucket_gops_104x256), 12)
        self.assertEqual(len(p.interconnect.roce_24gpu_ring_lut), 4)

        for rec in p.fitted_records:
            self.assertLess(rec.fit_mape_pct, 10.0)
            for src in rec.source_probes:
                self.assertNotIn("Module6", src)
                self.assertNotIn("merged_verification", src)

        # 核验 C550 真机补测产物记录确为真实 mma_16x16x16 指令，且探针源码在非 MACA 设备编译器下硬报错禁止整数回退
        supp_path = os.path.join(WS_ROOT, "profiles", "c550_supplement_probes_3nodes.json")
        with open(supp_path, "r", encoding="utf-8") as f:
            supp_doc = json.load(f)
        self.assertIn("mma_16x16x16", json.dumps(supp_doc).lower())

        cu_path = os.path.join(WS_ROOT, "c550_supplement_probes", "c550_gap_probes.cu")
        with open(cu_path, "r", encoding="utf-8") as f:
            cu_src = f.read()
        self.assertIn("__builtin_mxc_mma_16x16x16i8", cu_src)
        self.assertIn("#error", cu_src)

    def test_unfused_reference_zero_spill_stability_across_candidate_budgets(self) -> None:
        plat_240 = PerfModelingPlatform(self.meas_profile, max_candidates_per_dag=240)
        plat_2500 = PerfModelingPlatform(self.meas_profile, max_candidates_per_dag=2500)

        for oid, idx in [
            ("rec_c10_hierarchical_beam_sid_decode", 18),
            ("rec_c09_fibinet_bilinear_hadamard_cross", 15),
            ("llm_s01_rmsnorm", 18),
            ("llm_c09_prefix_radix_kv_tree_gather_attn", 7),
        ]:
            sp = generate_operator_configs(oid)[idx]
            r240 = plat_240.evaluate_kernel(sp)
            r2500 = plat_2500.evaluate_kernel(sp)
            self.assertEqual(r240.unfused_reference_eval.occupancy.spill_bytes_per_thread, 0)
            self.assertEqual(r2500.unfused_reference_eval.occupancy.spill_bytes_per_thread, 0)
            rel_diff = abs(r240.unfused_reference_latency_us - r2500.unfused_reference_latency_us) / max(1e-6, r2500.unfused_reference_latency_us)
            self.assertLess(rel_diff, 0.12, f"Budget instability on {oid}: {r240.unfused_reference_latency_us} vs {r2500.unfused_reference_latency_us}")

    def test_extreme_boundary_inputs_and_hard_pruning_errors(self) -> None:
        # 1. 退化极小维度 1x1x1 与质数非对齐维度 127x257x509 均正常求解且不穿透物理下界
        for m, n, k, align in [(1, 1, 1, 2), (127, 257, 509, 2)]:
            dag = AlgorithmicDAG(
                dag_id="edge_gemm",
                name="Edge GEMM",
                description="edge",
                axes=[
                    AxisSpec("M", m, AxisRole.PARALLEL, (16, 32)),
                    AxisSpec("N", n, AxisRole.PARALLEL, (16, 32)),
                    AxisSpec("K", k, AxisRole.REDUCTION, (16, 32)),
                ],
                stages=[
                    StageNode(
                        "main", "Main", StageKind.MMA_LOOP, ("M", "N", "K"),
                        StageOpCounts(per_iter_ops={"mma_auto": 2.0}),
                        [
                            TensorAccessSpec("A", "read", ("M", "K"), can_stage_in_smem=True),
                            TensorAccessSpec("B", "read", ("K", "N"), can_stage_in_smem=True),
                            TensorAccessSpec("C", "write", ("M", "N")),
                        ],
                    )
                ],
                movement_candidates=(MovementEngine.LDG_STS,),
                vector_width_bytes_candidates=(2, 4, 16),
                swizzle_candidates=(SwizzleMode.NONE,),
            )
            sp = KernelSpec(
                op_id="edge_case",
                name="Edge",
                domain=Domain.LLM_INFERENCE,
                difficulty=Difficulty.SIMPLE,
                config_id=f"{m}x{n}x{k}",
                description="edge",
                tensors=[
                    TensorContract("A", (m, k), DType.FP16, role="input", alignment_bytes=align),
                    TensorContract("B", (k, n), DType.FP16, role="weight", alignment_bytes=align),
                    TensorContract("C", (m, n), DType.FP16, role="output", alignment_bytes=align),
                ],
                candidate_dags=[dag],
                numerical_contract=NumericalContract(min_mul_dtype=DType.FP16, min_acc_dtype=DType.FP32),
            )
            rep = self.platform.evaluate_kernel(sp)
            self.assertGreaterEqual(rep.optimal_latency_us, rep.optimal_strategy.naive_lower_bound_us)
            self.assertGreaterEqual(rep.unfused_reference_latency_us, rep.optimal_latency_us)

            # 2. 超出 62.94 GiB 显存容量被硬约束 HBM_CAPACITY_EXCEEDED 拦截并抛出 ValueError
            sp_oom = replace(
                sp,
                tensors=[
                    TensorContract("Huge", (1024 * 1024, 65536), DType.FP16, role="input", alignment_bytes=16),
                ],
            )
            with self.assertRaises(ValueError):
                self.platform.evaluate_kernel(sp_oom)

    def test_sub16mib_mccl_collectives_monotonic_and_probe_exact(self) -> None:
        from perf_modeler.core.comm_overlap_model import estimate_comm_ideal_lb_us

        sizes = [64 * 1024, 256 * 1024, 512 * 1024, 1024 * 1024, 2 * 1024 * 1024, 4 * 1024 * 1024, 16 * 1024 * 1024]
        for prim in ("reducescatter", "allgather", "alltoall", "allreduce"):
            for w in (2, 4, 8):
                st = StageNode("c", "c", StageKind.COLLECTIVE_COMM, (), comm_primitive=prim, comm_world_size=w)
                vals = [estimate_comm_stage_us(st, float(sz), self.meas_profile) for sz in sizes]
                lbs = [estimate_comm_ideal_lb_us(st, float(sz), self.meas_profile) for sz in sizes]
                for i in range(len(sizes) - 1):
                    self.assertLess(
                        vals[i],
                        vals[i + 1],
                        f"Non-monotonic {prim} W={w} between {sizes[i]} ({vals[i]}) and {sizes[i+1]} ({vals[i+1]})",
                    )
                for sz, v_us, lb_us in zip(sizes, vals, lbs):
                    self.assertLessEqual(lb_us, v_us + 1e-6, f"Comm LB exceeded stage_us on {prim} W={w} sz={sz}")

        # 核验模块 4.2 AllReduce 2/4 卡在各采样点精确还原实测总耗时 S / B_alg(S)，无固定延迟重复累加
        for w, probe_lut in (
            (2, self.meas_profile.interconnect.collective_algbw_lut_gbs["allreduce_2gpu"]),
            (4, self.meas_profile.interconnect.collective_algbw_lut_gbs["allreduce_4gpu"]),
        ):
            st_ar = StageNode("ar", "ar", StageKind.COLLECTIVE_COMM, (), comm_primitive="allreduce", comm_world_size=w)
            for k_str, alg_bw in probe_lut.items():
                sz = float(k_str)
                expected_us = (sz / (alg_bw * 1e9)) * 1e6
                got_us = estimate_comm_stage_us(st_ar, sz, self.meas_profile)
                self.assertAlmostEqual(got_us, expected_us, places=2)

    def test_unfused_reference_constraint_validity_and_physical_workspace_conservation(self) -> None:
        from perf_modeler.core.unfused_reference_model import _build_expanded_unfused_spec

        # 1. FP32 HSTU 逐点注意力展开图必须满足 <=64KiB 片上共享内存硬约束且启用 TF32 Matrix Core
        sp_hstu = generate_operator_configs("rec_c03_hstu_jagged_rab_pointwise_attn")[4]
        rep_hstu = self.platform.evaluate_kernel(sp_hstu)
        exp_sp, exp_dag, exp_sig = _build_expanded_unfused_spec(
            sp_hstu,
            sp_hstu.candidate_dags[0],
            rep_hstu.unfused_reference_eval.strategy,
        )
        check_sp = replace(
            exp_sp,
            numerical_contract=replace(exp_sp.numerical_contract, min_mul_dtype=exp_sig.mul_dtype),
        )
        ok_h, code_h, _, occ_h = check_constraints_and_occupancy(check_sp, exp_dag, exp_sig, self.meas_profile)
        self.assertTrue(ok_h and occ_h is not None, f"Expanded HSTU violated constraint: {code_h}")
        self.assertLessEqual(occ_h.shared_mem_bytes_per_block, 65536)
        self.assertEqual(exp_sig.mul_dtype, DType.TF32)

        # 2. Sparse Row-Wise Adam 未融合展开中间缓冲不得突破 ParamTable 物理元素总量
        sp_adam = generate_operator_configs("rec_m10_adam_sparse_rowwise_update")[19]
        param_elems = sp_adam.tensor_map()["ParamTable"].num_elements
        rep_adam = self.platform.evaluate_kernel(sp_adam)
        dag_atom = next(d for d in sp_adam.candidate_dags if d.dag_id == "query_parallel_atomic_scatter")
        exp_adam_sp, _, _ = _build_expanded_unfused_spec(sp_adam, dag_atom, rep_adam.unfused_reference_eval.strategy)
        for t in exp_adam_sp.tensors:
            if t.name.startswith("__uf_elem_mid_"):
                self.assertLessEqual(t.num_elements, param_elems)

        # 3. 长序列 Prefill GQA (S_q >= 64, H_q > H_kv) 在未融合标准 SDPA 下执行 repeat_interleave 展开
        sp_gqa = generate_operator_configs("llm_m05_flash_attn_prefill_causal")[2]
        rep_gqa = self.platform.evaluate_kernel(sp_gqa)
        self.assertTrue(
            any("repeat_K" in b.stage_id for b in rep_gqa.unfused_reference_eval.stage_breakdowns)
        )
        self.assertGreater(rep_gqa.unfused_reference_latency_us, rep_gqa.optimal_latency_us)

    def test_fp32_implicit_gemm_conv_and_serial_recurrence_unrolling(self) -> None:
        # 1. FP32 空间卷积与分块 VAE 卷积启用 TF32 Matrix Core 而非回退标量 SIMT
        for oid, idx in [
            ("aigc_m01_conv2d_3x3_im2col_vs_implicit", 4),
            ("aigc_m03_conv3d_k3_causal_video_vae", 4),
            ("aigc_c10_video_vae_tiled_overlap_decode", 4),
        ]:
            sp_c = generate_operator_configs(oid)[idx]
            rep_c = self.platform.evaluate_kernel(sp_c)
            units = {b.dominant_compute_unit for b in rep_c.optimal_strategy.stage_breakdowns}
            self.assertIn("mma_tf32", units, f"Expected mma_tf32 on {oid} FP32, got {units}")

        # 2. 循环携带串行状态步进核在未融合路径按步展开，且 repeat_count 支持 JSON 无损往返
        for oid in (
            "rec_c04_dien_au_gru_sequential_scan",
            "aigc_c02_3dgs_tile_radix_rasterize_fwd",
            "llm_c05_mamba2_ssd_chunk_scan",
        ):
            sp_r = replace(generate_operator_configs(oid)[0], execution_mode=ExecutionMode.STANDALONE_GRAPH)
            rep_r = self.platform.evaluate_kernel(sp_r)
            self.assertGreater(rep_r.unfused_reference_latency_us, rep_r.optimal_latency_us * 1.3)

        st_rep = StageNode("s", "s", StageKind.SIMT_LOOP, ("M",), repeat_count=16)
        sp_base = generate_operator_configs("llm_s03_swiglu")[0]
        sp_mod = replace(
            sp_base,
            candidate_dags=[replace(sp_base.candidate_dags[0], stages=[replace(sp_base.candidate_dags[0].stages[0], repeat_count=16)])],
        )
        rt = KernelSpec.from_dict(json.loads(json.dumps(sp_mod.to_dict())))
        self.assertEqual(rt.candidate_dags[0].stages[0].repeat_count, 16)
        _ = st_rep

    def test_core_ast_zero_op_id_and_catalog_tensor_literals_and_modular_bounds(self) -> None:
        core_files = sorted(glob.glob(os.path.join(WS_ROOT, "perf_modeler", "core", "*.py")))
        self.assertGreaterEqual(len(core_files), 16)

        all_op_ids = set(OPERATOR_REGISTRY.keys())
        suite = generate_full_1800_suite()
        catalog_multi_char_tensors = {
            t.name for sp in suite for t in sp.tensors if len(t.name) >= 2
        } | {
            "K_Prefix", "V_Prefix", "K_Suffix", "V_Suffix", "RAB_Bias", "RelPosBias",
            "ModScale", "ModShift", "Q_Rope", "K_Rope", "Gamma", "Beta", "GN_Gamma",
            "GN_Beta", "PageTable", "KeySlots", "CosSinCache", "AlibiSlopes",
        }

        for path in core_files:
            with open(path, "r", encoding="utf-8") as f:
                src = f.read()
            tree = ast.parse(src, path)
            lines_cnt = len(src.splitlines())
            base_name = os.path.basename(path)

            # 核验未融合展开子模块拆分行数 <= 400 且所有函数 <= 250 行
            if base_name.startswith("unfused_"):
                self.assertLessEqual(lines_cnt, 400, f"{base_name} exceeds 400 lines ({lines_cnt})")
                for fn in (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
                    fn_len = (fn.end_lineno or fn.lineno) - fn.lineno + 1
                    self.assertLessEqual(fn_len, 250, f"{base_name}:{fn.name} exceeds 250 lines ({fn_len})")

            # 收集非文档字符串 AST 字符串常量，严禁出现任何算子 ID 或目录专有张量名
            docstring_nodes = set()
            for scope in ast.walk(tree):
                if isinstance(scope, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and scope.body:
                    first_stmt = scope.body[0]
                    if (
                        isinstance(first_stmt, ast.Expr)
                        and isinstance(first_stmt.value, ast.Constant)
                        and isinstance(first_stmt.value.value, str)
                    ):
                        docstring_nodes.add(id(first_stmt.value))

            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstring_nodes:
                    val = node.value
                    self.assertNotIn(val, all_op_ids, f"op_id literal '{val}' found in {base_name}:{node.lineno}")
                    for oid in all_op_ids:
                        self.assertNotIn(oid, val, f"op_id substring '{oid}' found in {base_name}:{node.lineno}")
                    self.assertNotIn(
                        val,
                        catalog_multi_char_tensors,
                        f"Catalog tensor literal '{val}' found in {base_name}:{node.lineno}",
                    )

        # 全仓 Python 模块零未使用顶层 import 扫描（覆盖 perf_modeler/**、examples/** 与全部重评脚本）
        all_py_files = (
            sorted(glob.glob(os.path.join(WS_ROOT, "perf_modeler", "**", "*.py"), recursive=True))
            + sorted(glob.glob(os.path.join(WS_ROOT, "examples", "*.py")))
            + [
                os.path.join(WS_ROOT, "scripts", "rescore_c550_verification.py"),
                os.path.join(WS_ROOT, "scripts", "rescore_qwen3_4b_replay.py"),
                os.path.join(WS_ROOT, "scripts", "rescore_qwen3_4b_single_ops.py"),
                os.path.join(WS_ROOT, "scripts", "rescore_qwen3_4b_vllm.py"),
            ]
        )
        for py_p in all_py_files:
            if os.path.basename(py_p) == "__init__.py":
                continue
            with open(py_p, "r", encoding="utf-8") as fp:
                py_tree = ast.parse(fp.read(), py_p)
            imported = {}
            for node in py_tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imported[alias.asname or alias.name.split(".")[0]] = node.lineno
                # Future statements configure the compiler and need no runtime name reference.
                elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
                    for alias in node.names:
                        if alias.name != "*":
                            imported[alias.asname or alias.name] = node.lineno
            used_names = {
                n.id for n in ast.walk(py_tree)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            }
            unused = {k: ln for k, ln in imported.items() if k not in used_names and not k.startswith("_")}
            self.assertEqual(unused, {}, f"Unused imports in {py_p}: {unused}")

    def test_external_kernelspec_json_arbitrary_tensor_renaming_invariance(self) -> None:
        cases = [
            ("llm_c01_spec_tree_paged_fp8_gqa", 10),
            ("llm_c07_chunked_vocab_logprob_entropy", 5),
            ("llm_c08_tp_gemm_reducescatter_overlap", 5),
            ("llm_c09_prefix_radix_kv_tree_gather_attn", 7),
            ("rec_c03_hstu_jagged_rab_pointwise_attn", 4),
            ("rec_c06_sharded_emb_alltoall_jagged_permute", 5),
            ("aigc_c06_ulysses_sp_alltoall_video_attn", 5),
            ("aigc_c09_dit_fused_adaln_gate_mlp_epilogue", 6),
            ("llm_m02_w4a16_group_dequant_gemm", 8),
            ("rec_m10_adam_sparse_rowwise_update", 15),
            ("llm_s02_fused_add_rmsnorm", 10),
            ("aigc_m10_fourier_hashgrid_nerf_encode", 5),
        ]
        for oid, idx in cases:
            orig_sp = generate_operator_configs(oid)[idx]
            rep_orig = self.platform.evaluate_kernel(orig_sp)

            # 同时对算子 ID、全部张量名、候选图 ID、坐标轴名、阶段 ID 与边 ID 执行匿名重命名
            raw_dict = json.loads(json.dumps(orig_sp.to_dict()))
            rename_map = {t["name"]: f"T_{i}" for i, t in enumerate(raw_dict["tensors"])}
            raw_dict["op_id"] = "external_custom_spec"
            raw_dict["name"] = "External Anonymous Spec"
            raw_dict["config_id"] = "anon_cfg"
            for t_entry in raw_dict["tensors"]:
                t_entry["name"] = rename_map[t_entry["name"]]
            for d_idx, dag_entry in enumerate(raw_dict["candidate_dags"]):
                dag_entry["dag_id"] = f"D_{d_idx}"
                dag_entry["name"] = f"AnonDAG_{d_idx}"
                ax_map = {a["name"]: f"AX_{ai}" for ai, a in enumerate(dag_entry["axes"])}
                st_map = {s["stage_id"]: f"ST_{si}" for si, s in enumerate(dag_entry["stages"])}
                ed_map = {e["edge_id"]: f"ED_{ei}" for ei, e in enumerate(dag_entry["edges"])}
                for a_entry in dag_entry["axes"]:
                    a_entry["name"] = ax_map[a_entry["name"]]
                for st_entry in dag_entry["stages"]:
                    st_entry["stage_id"] = st_map[st_entry["stage_id"]]
                    st_entry["name"] = f"Stage_{st_entry['stage_id']}"
                    st_entry["active_axes"] = [ax_map.get(x, x) for x in st_entry["active_axes"]]
                    if st_entry.get("reduction_axes") is not None:
                        st_entry["reduction_axes"] = [ax_map.get(x, x) for x in st_entry["reduction_axes"]]
                    if st_entry.get("overlapped_with_stage_id") in st_map:
                        st_entry["overlapped_with_stage_id"] = st_map[st_entry["overlapped_with_stage_id"]]
                    oc = st_entry["op_counts"]
                    if oc.get("tile_rescaling_axis") in ax_map:
                        oc["tile_rescaling_axis"] = ax_map[oc["tile_rescaling_axis"]]
                    for acc_entry in st_entry["accesses"]:
                        if acc_entry["tensor_name"] in rename_map:
                            acc_entry["tensor_name"] = rename_map[acc_entry["tensor_name"]]
                        acc_entry["indexed_axes"] = [ax_map.get(x, x) for x in acc_entry["indexed_axes"]]
                for e_entry in dag_entry["edges"]:
                    e_entry["edge_id"] = ed_map[e_entry["edge_id"]]
                    e_entry["src_stage_id"] = st_map.get(e_entry["src_stage_id"], e_entry["src_stage_id"])
                    e_entry["dst_stage_id"] = st_map.get(e_entry["dst_stage_id"], e_entry["dst_stage_id"])
                    e_entry["indexed_axes"] = [ax_map.get(x, x) for x in e_entry["indexed_axes"]]

            ext_sp = KernelSpec.from_dict(json.loads(json.dumps(raw_dict)))
            rep_ext = self.platform.evaluate_kernel(ext_sp)

            self.assertAlmostEqual(
                rep_orig.optimal_latency_us,
                rep_ext.optimal_latency_us,
                places=4,
                msg=f"Optimal latency changed after full identifier renaming on {oid}",
            )
            self.assertAlmostEqual(
                rep_orig.unfused_reference_latency_us,
                rep_ext.unfused_reference_latency_us,
                places=4,
                msg=f"Unfused reference latency changed after full identifier renaming on {oid}",
            )

    def test_primary_bucket_budget_stability_gemm_attn_and_key_regressions(self) -> None:
        plat_240 = PerfModelingPlatform(self.meas_profile, max_candidates_per_dag=240)
        plat_2500 = PerfModelingPlatform(self.meas_profile, max_candidates_per_dag=2500)

        # 1. 跨大矩阵 GEMM、D=128 注意力、4B 对齐/NCHW 卷积、低比特量化 GEMM、束搜索与跨机 USP 的 240 vs 2500 预算稳定性 <= 5%
        for oid, idx in [
            ("llm_s06_qkv_fused_gemm", 17),
            ("aigc_m04_dit_cross_attention_t5", 16),
            ("llm_m05_flash_attn_prefill_causal", 17),
            ("rec_c03_hstu_jagged_rab_pointwise_attn", 17),
            ("rec_c10_hierarchical_beam_sid_decode", 0),
            ("rec_c10_hierarchical_beam_sid_decode", 5),
            ("aigc_m01_conv2d_3x3_im2col_vs_implicit", 16),
            ("aigc_s04_conv2d_k1_pointwise", 16),
            ("llm_m02_w4a16_group_dequant_gemm", 11),
            ("llm_m01_w8a16_dequant_gemm", 11),
            ("aigc_c07_usp_hybrid_ring_ulysses_dit_attn", 11),
            ("llm_c01_spec_tree_paged_fp8_gqa", 11),
            ("llm_c04_chunked_prefill_mixed_paged_attn", 0),
            ("rec_m09_batch_topk_ann_rerank", 16),
            ("rec_m09_batch_topk_ann_rerank", 17),
        ]:
            sp = replace(generate_operator_configs(oid)[idx], execution_mode=ExecutionMode.STANDALONE_GRAPH)
            r240 = plat_240.evaluate_kernel(sp)
            r2500 = plat_2500.evaluate_kernel(sp)
            opt_gap = abs(r240.optimal_latency_us - r2500.optimal_latency_us) / max(1e-6, r2500.optimal_latency_us)
            ref_gap = abs(r240.unfused_reference_latency_us - r2500.unfused_reference_latency_us) / max(
                1e-6, r2500.unfused_reference_latency_us
            )
            self.assertLessEqual(
                opt_gap, 0.05, f"Optimal budget starvation on {oid}[{idx}]: 240={r240.optimal_latency_us} vs 2500={r2500.optimal_latency_us}"
            )
            self.assertLessEqual(
                ref_gap, 0.05, f"Unfused budget starvation on {oid}[{idx}]: 240={r240.unfused_reference_latency_us} vs 2500={r2500.unfused_reference_latency_us}"
            )

        # 核验 4096^3 FP16 GEMM 在 max_candidates=240 下精确命中 GM=8 / 534.931us 极值点
        sp_gemm_4k = replace(generate_operator_configs("llm_s06_qkv_fused_gemm")[17], execution_mode=ExecutionMode.STANDALONE_GRAPH)
        r_gemm_240 = plat_240.evaluate_kernel(sp_gemm_4k)
        self.assertEqual(r_gemm_240.optimal_strategy.strategy.group_m, 8)
        self.assertAlmostEqual(r_gemm_240.optimal_latency_us, 534.931, places=2)

        # 2. s_q == 1 单查询注意力 (M_q 跨度 1) 常驻寄存器免占 Shared 且计入寄存器预算，保持 >=4 Blocks/CU 高驻留
        for sq1_idx in (6, 14):
            sp_sq1 = replace(generate_operator_configs("rec_m04_din_target_attention")[sq1_idx], execution_mode=ExecutionMode.STANDALONE_GRAPH)
            rep_sq1 = plat_240.evaluate_kernel(sp_sq1)
            self.assertLessEqual(rep_sq1.optimal_strategy.occupancy.shared_mem_bytes_per_block, 32768)
            self.assertGreaterEqual(rep_sq1.optimal_strategy.occupancy.blocks_per_cu_residency, 4)

        # 3. 关键算子机制回归：llm_c05 (Mamba-2 SSD)、llm_s08 (大词表嵌入收集)、llm_c03 EP16 (跨机 RoCE 混合 EP)
        sp_c05 = replace(generate_operator_configs("llm_c05_mamba2_ssd_chunk_scan")[10], execution_mode=ExecutionMode.STANDALONE_GRAPH)
        r_c05_240 = plat_240.evaluate_kernel(sp_c05)
        r_c05_2500 = plat_2500.evaluate_kernel(sp_c05)
        self.assertAlmostEqual(r_c05_240.optimal_latency_us, r_c05_2500.optimal_latency_us, places=2)
        self.assertGreater(r_c05_240.unfused_reference_latency_us, r_c05_240.optimal_latency_us * 2.0)

        sp_s08 = replace(generate_operator_configs("llm_s08_token_embedding_gather")[17], execution_mode=ExecutionMode.STANDALONE_GRAPH)
        r_s08 = plat_240.evaluate_kernel(sp_s08)
        self.assertGreaterEqual(r_s08.unfused_reference_latency_us, r_s08.optimal_latency_us)
        self.assertGreaterEqual(r_s08.optimal_latency_us, r_s08.optimal_strategy.naive_lower_bound_us)
        self.assertLess(abs(r_s08.unfused_reference_latency_us - 212.736) / 212.736, 0.15)

        sp_c03_ep16 = generate_operator_configs("llm_c03_moe_ep_hybrid_dispatch_combine")[2]
        self.assertIn("EP16", sp_c03_ep16.config_id)
        r_ep16_240 = plat_240.evaluate_kernel(sp_c03_ep16)
        r_ep16_2500 = plat_2500.evaluate_kernel(sp_c03_ep16)
        self.assertEqual(r_ep16_240.optimal_strategy.strategy.alloc_storage_override, StorageSpace.HBM_FINEGRAINED)
        self.assertAlmostEqual(r_ep16_240.optimal_latency_us, r_ep16_2500.optimal_latency_us, places=2)
        self.assertLess(abs(r_ep16_240.unfused_reference_latency_us - 1285.376) / 1285.376, 0.25)

    def test_workbench_http_server_endpoints_and_bad_query_handling(self) -> None:
        from perf_modeler import cli

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()

        prof_path = os.path.join(WS_ROOT, "profiles", "c550_measured_profile.json")
        srv_thr = threading.Thread(
            target=cli._cmd_serve,
            args=(Namespace(profile=prof_path, port=port),),
            daemon=True,
        )
        srv_thr.start()
        time.sleep(0.35)

        base = f"http://127.0.0.1:{port}"
        html = urllib.request.urlopen(base + "/").read().decode("utf-8")
        self.assertIn("unfused_reference_latency_us", html)

        ops_doc = json.loads(urllib.request.urlopen(base + "/api/ops").read().decode("utf-8"))
        self.assertEqual(len(ops_doc["operators"]), 90)

        spec_doc = json.loads(urllib.request.urlopen(base + "/api/spec?op_id=llm_s03_swiglu&cfg=0").read().decode("utf-8"))
        self.assertEqual(spec_doc["op_id"], "llm_s03_swiglu")

        eval_doc = json.loads(urllib.request.urlopen(base + "/api/evaluate?op_id=llm_s03_swiglu&cfg=0").read().decode("utf-8"))
        self.assertGreater(eval_doc["optimal_latency_us"], 0.0)

        for bad_url in (
            base + "/api/spec?op_id=llm_s03_swiglu&cfg=invalid_int",
            base + "/api/evaluate?op_id=llm_s03_swiglu&cfg=invalid_int",
        ):
            with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                urllib.request.urlopen(bad_url)
            self.assertEqual(ctx_err.exception.code, 400)
            ctx_err.exception.close()

        req = urllib.request.Request(
            base + "/api/evaluate_custom",
            data=json.dumps(spec_doc).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        custom_doc = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
        self.assertAlmostEqual(custom_doc["optimal_latency_us"], eval_doc["optimal_latency_us"], places=4)

    def test_rescore_script_graph_mode_mapping_and_markdown_no_control_chars(self) -> None:
        rescore_p = os.path.join(WS_ROOT, "scripts", "rescore_c550_verification.py")
        with open(rescore_p, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertIn('"graph"', src)
        md_p = os.path.join(WS_ROOT, "build", "c550_verification_rescored_comparison.md")
        if os.path.exists(md_p):
            with open(md_p, "rb") as fb:
                raw_bytes = fb.read()
            self.assertNotIn(b"\r", raw_bytes, "Carriage-return control byte found in rescored Markdown report")

    def test_workspace_wide_zero_forbidden_similes(self) -> None:
        forbidden = [
            "\u5c31\u50cf",
            "\u597d\u6bd4",
            "\u72b9\u5982",
            "\u4eff\u4f5b",
            "\u5982\u540c",
            "\u5b9b\u5982",
            "\u6728\u6876",
            "\u4e07\u91d1\u6cb9",
            "\u94f6\u5f39",
            "\u6253\u6bd4\u65b9",
        ]
        scan_patterns = [
            os.path.join(WS_ROOT, "perf_modeler", "**", "*.py"),
            os.path.join(WS_ROOT, "examples", "*.py"),
            os.path.join(WS_ROOT, "c550_supplement_probes", "*.cu"),
            os.path.join(WS_ROOT, "c550_supplement_probes", "*.py"),
            os.path.join(WS_ROOT, "scripts", "*.py"),
            os.path.join(WS_ROOT, "README.md"),
            os.path.join(WS_ROOT, "docs", "03_C550性能建模与寻优平台架构与推导规范.md"),
            os.path.join(WS_ROOT, "docs", "05_代码架构深度解析与核心模块Review指南.md"),
            os.path.join(WS_ROOT, "docs", "C550部署与测量记录.md"),
            os.path.join(WS_ROOT, "build", "qwen3_4b_single_ops_rescored.md"),
            os.path.join(WS_ROOT, "build", "qwen3_4b_vllm_rescored.md"),
            os.path.join(WS_ROOT, "build", "qwen3_8b_vllm_rescored.md"),
            os.path.join(WS_ROOT, "build", "qwen3_32b_tp2_vllm_rescored.md"),
            os.path.join(WS_ROOT, "build", "uni3sim_qwen3_32b_tp2_c550_comparison.md"),
        ]
        checked_files = 0
        for pat in scan_patterns:
            for path in glob.glob(pat, recursive=True):
                if os.path.basename(path) in {
                    "test_generalization_and_mechanisms.py",
                    "test_platform_and_generalization.py",
                    "test_catalog_fidelity_and_c550_runner.py",
                    "test_physical_layout_timeline_and_qwen.py",
                    "test_single_ops_extractor_and_vllm.py",
                }:
                    continue
                checked_files += 1
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()
                for word in forbidden:
                    self.assertNotIn(word, text, f"Forbidden analogy term '{word}' found in {path}")
        self.assertGreaterEqual(checked_files, 30)


if __name__ == "__main__":
    unittest.main()
