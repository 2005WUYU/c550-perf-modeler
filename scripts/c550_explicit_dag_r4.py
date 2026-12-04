"""Round 4 blind single-operator benchmark for the MetaX C550."""

import argparse
import ctypes
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
from statistics import median
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build/explicit_dag_rounds/round4"
PROFILE_PATH = ROOT / "profiles/c550_operator_profile.json"

CONTAINER = "c550-probe-qwen-vllm-020"
HOST_STAGE = os.environ.get("C550_STAGE_ROOT", "/tmp") + "/tmp_ex_dag_r4"
CONTAINER_STAGE = "/tmp/tmp_ex_dag_r4"


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def explicit_specs():
    """Describe the six operators and their executable schedule spaces."""
    from perf_modeler.schemas.kernel_schema import (
        AlgorithmicDAG, AxisSpec, KernelSpec, NumericalContract, StageNode,
        StageOpCounts, TensorAccessSpec, TensorContract, TensorEdge as DAGDataEdge,
    )
    from perf_modeler.schemas.types import (
        AxisRole, Difficulty, Domain, DType, ExecutionMode, MovementEngine,
        ReductionPolicy, ResidencePolicy, StageKind, SwizzleMode, WaitPolicy,
    )

    bf16, fp16, fp32 = DType.BF16, DType.FP16, DType.FP32
    par, red = AxisRole.PARALLEL, AxisRole.REDUCTION
    keep, replay, spill = (ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.REREAD_SOURCE,
                          ResidencePolicy.MATERIALIZE_GLOBAL)
    stream = ExecutionMode.STREAM_AMORTIZED
    llm = Domain.LLM_INFERENCE

    # One lane owns both NeoX half-packets. Each K value is loaded once,
    # then contributes to the outputs at d and d^64 within this lane.
    thd, td = ("Tok", "Head", "Dim"), ("Tok", "Dim")
    rope = KernelSpec(
        "ex_r4_op1_strided_rope_kv_write", "Strided NeoX RoPE KV write",
        llm, Difficulty.SIMPLE, "t384_h8_d128_bf16",
        "Rotate the K slice of a packed QKV tensor in FP32, then store a contiguous BF16 result.",
        [TensorContract("K_in", (384, 8, 128), bf16, alignment_bytes=128, physical_strides=(4608, 128, 1)),
         TensorContract("Cos", (384, 128), bf16, physical_strides=(128, 1)),
         TensorContract("Sin", (384, 128), bf16, physical_strides=(128, 1)),
         TensorContract("K_out", (384, 8, 128), bf16, role="output", physical_strides=(1024, 128, 1))],
        [AlgorithmicDAG(
            "neox_half_pairs", "NeoX half-pair rotation", "Cos and Sin are shared by all eight heads of a token.",
            [AxisSpec("Tok", 384, par, (1,)), AxisSpec("Head", 8, par, (1, 4, 8)),
             AxisSpec("Dim", 128, par, (128,))],
            [StageNode(
                "rotate_write", "Rotate and store both half-packets", StageKind.SIMT_LOOP, thd,
                StageOpCounts({"vfma_f32": 2.0, "valu_f32": 1.0, "cvt": 4.0}),
                [TensorAccessSpec("K_in", "read", thd), TensorAccessSpec("Cos", "read", td),
                 TensorAccessSpec("Sin", "read", td), TensorAccessSpec("K_out", "write", thd)],
            )], block_threads_candidates=(64, 128, 256), vector_width_bytes_candidates=(16, 4, 2),
            mul_dtype_candidates=(fp32,), acc_dtype_candidates=(fp32,),
        )], NumericalContract(fp32, fp32), execution_mode=stream,
    )

    rows_cols, rows, cols = ("Rows", "Cols"), ("Rows",), ("Cols",)
    moments_layout = ((1024, 2), (2, 1), 128)
    mid_row = DAGDataEdge("mid_row", "reduce_moments", "apply_gn_silu", rows_cols, fp32,
                          allowed_residences=(keep, replay, spill))
    gn_graphs = []
    # Specialize the edge payload and input projections for each placement.
    # A split carries only the two statistics across the kernel boundary.
    for policy in mid_row.allowed_residences:
        apply_reads = [TensorAccessSpec("Gamma", "read", cols), TensorAccessSpec("Beta", "read", cols)]
        if policy == spill:
            # Between launches the only stored result is two FP32 values per row.
            # The second kernel also reads its FP16 input again.
            edges = [replace(
                mid_row, indexed_axes=rows,
                elements_per_point=2, allowed_residences=(spill,),
                producer_layout=moments_layout, consumer_layout=moments_layout,
            )]
            apply_reads.insert(0, TensorAccessSpec("X", "read", rows_cols))
        else:
            edges = [
                DAGDataEdge("moments", "reduce_moments", "apply_gn_silu", rows, fp32,
                            elements_per_point=2, allowed_residences=(keep,)),
                replace(mid_row, allowed_residences=(policy,)),
            ]
        gn_graphs.append(AlgorithmicDAG(
            f"groupnorm_{policy.value}", "GroupNorm and SiLU", "One CTA reduces 2048 values per group.",
            [AxisSpec("Rows", 1024, par, (1,)), AxisSpec("Cols", 2048, red, (2048,))],
            [StageNode(
                "reduce_moments", "Compute mean and inverse standard deviation", StageKind.REDUCTION_LOOP,
                rows_cols, StageOpCounts({"vfma_f32": 2.0, "valu_f32": 1.0 + 5.0 / 2048,
                                          "sfu_rsqrt": 1.0 / 2048, "cvt": 1.0}),
                [TensorAccessSpec("X", "read", rows_cols, repeatable_on_reread=(policy == replay))],
                reduction_axes=cols,
            ), StageNode(
                "apply_gn_silu", "Normalize, apply affine parameters and SiLU", StageKind.SIMT_LOOP,
                rows_cols, StageOpCounts({"sfu_exp2": 1.0, "sfu_rcp": 1.0, "vfma_f32": 2.0,
                                          "valu_f32": 2.0, "cvt": 3.0 if policy == keep else 4.0}),
                [*apply_reads, TensorAccessSpec("Out", "write", rows_cols)], reduction_axes=(),
            )], edges, block_threads_candidates=(256,), vector_width_bytes_candidates=(16,),
            mul_dtype_candidates=(fp32,), acc_dtype_candidates=(fp32,),
        ))
    groupnorm = KernelSpec(
        "ex_r4_op2_groupnorm_silu", "GroupNorm + SiLU", Domain.AIGC, Difficulty.MEDIUM,
        "b32_g32_c2048_fp16", "Normalize each of 1024 groups with eps=1e-5 and 2048 affine coefficients.",
        [TensorContract("X", (1024, 2048), fp16, physical_strides=(2048, 1)),
         TensorContract("Gamma", (2048,), fp16, role="weight", physical_strides=(1,)),
         TensorContract("Beta", (2048,), fp16, role="weight", physical_strides=(1,)),
         TensorContract("Out", (1024, 2048), fp16, role="output", physical_strides=(2048, 1))],
        gn_graphs, NumericalContract(fp32, fp32), execution_mode=stream,
    )

    head_rms = KernelSpec(
        "ex_r4_op3_multihead_qk_rmsnorm", "Per-head QK RMSNorm", llm, Difficulty.SIMPLE,
        "t512_h24_d128_bf16", "Normalize each 128-channel head independently with eps=1e-6.",
        [TensorContract("X", (512, 24, 128), bf16, physical_strides=(3072, 128, 1)),
         TensorContract("Gamma", (128,), bf16, role="weight", physical_strides=(1,)),
         TensorContract("Out", (12288, 128), bf16, role="output", physical_strides=(128, 1))],
        [AlgorithmicDAG(
            "packed_head_rms", "Pack independent heads within a CTA", "Rows flatten token and head.",
            [AxisSpec("Rows", 12288, par, (1, 4, 8)), AxisSpec("Cols", 128, red, (128,))],
            [StageNode(
                "head_rms", "Reduce squares within each head", StageKind.REDUCTION_LOOP, rows_cols,
                StageOpCounts({"vfma_f32": 2.0 + 2.0 / 128, "sfu_rsqrt": 1.0 / 128, "cvt": 1.0}),
                [TensorAccessSpec("X", "read", rows_cols, repeatable_on_reread=True)], reduction_axes=cols,
            ), StageNode(
                "apply_head_rms", "Scale each head and apply gamma", StageKind.SIMT_LOOP, rows_cols,
                StageOpCounts({"valu_f32": 2.0, "cvt": 3.0}),
                [TensorAccessSpec("Gamma", "read", cols), TensorAccessSpec("Out", "write", rows_cols)],
                reduction_axes=(),
            )],
            [DAGDataEdge("inv_rms", "head_rms", "apply_head_rms", rows, fp32, allowed_residences=(keep,)),
             DAGDataEdge("mid_row", "head_rms", "apply_head_rms", rows_cols, bf16,
                         allowed_residences=(keep, replay))],
            block_threads_candidates=(64, 128, 256), vector_width_bytes_candidates=(16, 4),
            mul_dtype_candidates=(fp32,), acc_dtype_candidates=(fp32,),
        )], NumericalContract(fp32, fp32), execution_mode=stream,
    )

    qd = ("Q", "D")
    pool_layout = ((768, 256), (256, 1), 128)
    bag_graphs = []
    for width, policy in ((16, keep), (16, spill), (4, keep)):
        bag_graphs.append(AlgorithmicDAG(
            f"bag_mean_rms_{width}B_{policy.value}", "Embedding bag mean and RMSNorm",
            "Accumulate each gathered column in FP32. Keep its pooled value through normalization.",
            [AxisSpec("Q", 768, par, (1,)), AxisSpec("D", 256, par, (256,)),
             AxisSpec("L", 16, red, (16,))],
            [StageNode(
                "gather_mean", "Gather 16 table rows and average", StageKind.GATHER_SCATTER, ("Q", "L", "D"),
                StageOpCounts({"valu_f32": 1.0 + 1.0 / 16, "cvt": 1.0}),
                [TensorAccessSpec("Indices", "read", ("Q", "L")),
                 TensorAccessSpec("Table", "read", ("Q", "L", "D"), is_indirect_gather=True)],
                reduction_axes=("L",),
            ), StageNode(
                "bag_rms", "Reduce squares over pooled channels", StageKind.REDUCTION_LOOP, qd,
                StageOpCounts({"vfma_f32": 2.0 + 2.0 / 256, "sfu_rsqrt": 1.0 / 256}), [],
                reduction_axes=("D",),
            ), StageNode(
                "apply_bag_rms", "Scale the pooled vector and apply gamma", StageKind.SIMT_LOOP, qd,
                StageOpCounts({"valu_f32": 2.0, "cvt": 2.0}),
                [TensorAccessSpec("Gamma", "read", ("D",)), TensorAccessSpec("Out", "write", qd)],
                reduction_axes=(),
            )],
            [DAGDataEdge("pooled", "gather_mean", "bag_rms", qd, fp32, allowed_residences=(policy,),
                         producer_layout=pool_layout, consumer_layout=pool_layout),
             DAGDataEdge("pooled_values", "bag_rms", "apply_bag_rms", qd, fp32, allowed_residences=(keep,)),
             DAGDataEdge("inv_rms", "bag_rms", "apply_bag_rms", ("Q",), fp32, allowed_residences=(keep,))],
            block_threads_candidates=(64,), vector_width_bytes_candidates=(width,),
            mul_dtype_candidates=(fp32,), acc_dtype_candidates=(fp32,),
        ))
    bag_norm = KernelSpec(
        "ex_r4_op4_bag_mean_rmsnorm", "Embedding bag mean + RMSNorm", Domain.SEARCH_REC, Difficulty.MEDIUM,
        "q768_l16_d256_t65536_bf16", "Mean-pool 16 embeddings, then RMS-normalize the FP32 pool with eps=1e-6.",
        [TensorContract("Table", (65536, 256), bf16, role="weight", physical_strides=(256, 1)),
         TensorContract("Indices", (768, 16), DType.INT32, physical_strides=(16, 1)),
         TensorContract("Gamma", (256,), bf16, role="weight", physical_strides=(1,)),
         TensorContract("Out", (768, 256), bf16, role="output", physical_strides=(256, 1))],
        bag_graphs, NumericalContract(fp32, fp32), execution_mode=stream,
    )

    tec = ("Tok", "Exp", "Col")
    moe = KernelSpec(
        "ex_r4_op5_moe_swiglu_combine", "Top-6 MoE SwiGLU combine", llm, Difficulty.MEDIUM,
        "t640_e6_c1536_bf16", "Accumulate six router-weighted SwiGLU expert activations in FP32.",
        [TensorContract("Gate", (640, 6, 1536), bf16, physical_strides=(9216, 1536, 1)),
         TensorContract("Up", (640, 6, 1536), bf16, physical_strides=(9216, 1536, 1)),
         TensorContract("Weights", (640, 6), fp32, physical_strides=(6, 1)),
         TensorContract("Out", (640, 1536), bf16, role="output", physical_strides=(1536, 1))],
        [AlgorithmicDAG(
            "swiglu_expert_sum", "Serial top-6 reduction per output lane", "Tile the contiguous output channels.",
            [AxisSpec("Tok", 640, par, (1,)), AxisSpec("Col", 1536, par, (256, 512, 1536)),
             AxisSpec("Exp", 6, red, (6,))],
            [StageNode(
                "weighted_swiglu", "Sum weighted SwiGLU values over experts", StageKind.SIMT_LOOP, tec,
                StageOpCounts({"sfu_exp2": 1.0, "sfu_rcp": 1.0, "valu_f32": 1.0,
                               "vfma_f32": 2.0, "cvt": 2.0 + 1.0 / 6}),
                [TensorAccessSpec("Gate", "read", tec), TensorAccessSpec("Up", "read", tec),
                 TensorAccessSpec("Weights", "read", ("Tok", "Exp")),
                 TensorAccessSpec("Out", "write", ("Tok", "Col"))], reduction_axes=("Exp",),
            )], block_threads_candidates=(64, 128, 256), vector_width_bytes_candidates=(16, 4, 2),
            mul_dtype_candidates=(fp32,), acc_dtype_candidates=(fp32,),
        )], NumericalContract(fp32, fp32), execution_mode=stream,
    )

    q_proj, kv_proj = ("BG", "M_q", "D"), ("BG", "S_kv", "D")
    gqa_graphs = []
    for splits, stages, engine in ((4, 2, MovementEngine.BSM_DIRECT), (4, 1, MovementEngine.LDG_STS),
                                  (1, 2, MovementEngine.BSM_DIRECT)):
        gqa_graphs.append(AlgorithmicDAG(
            f"gqa_split{splits}_s{stages}_{engine.value}", "Folded-head online GQA",
            "Each KV group serves four query heads. Each CTA streams 32-token K/V panels.",
            [AxisSpec("BG", 24, AxisRole.BATCH, (1,)), AxisSpec("M_q", 4, par, (4,)),
             AxisSpec("D", 128, par, (128,)), AxisSpec("S_kv", 3072, red, (32,))],
            [StageNode(
                "attn_main", "Online QK, softmax and PV", StageKind.MMA_LOOP, ("BG", "M_q", "D", "S_kv"),
                StageOpCounts(
                    {"mma_auto": 4.0, "sfu_exp2": 1.0 / 128, "valu_f32": 4.0 / 128,
                     "cvt": 1.0 / 128, "vfma_f32": 2.0 / 32},
                    tile_rescaling_unit="sfu_exp2", tile_rescaling_axis="S_kv",
                    tile_rescaling_ops_per_step=1.0 / 128,
                ),
                [TensorAccessSpec("Q", "read", q_proj, can_stage_in_smem=True),
                 TensorAccessSpec("K", "read", kv_proj, can_stage_in_smem=True),
                 TensorAccessSpec("V", "read", kv_proj, bytes_per_point=2, can_stage_in_smem=True),
                 TensorAccessSpec("O", "write", q_proj)], reduction_axes=("S_kv",),
            )], block_threads_candidates=(256,), split_k_candidates=(splits,), pipeline_stages_candidates=(stages,),
            movement_candidates=(engine,), vector_width_bytes_candidates=(16,),
            wait_policy_candidates=(WaitPolicy.DEFERRED if stages == 2 else WaitPolicy.IMMEDIATE,),
            reduction_candidates=(ReductionPolicy.SPLIT_K_DETERMINISTIC if splits > 1 else ReductionPolicy.WAVE_SHUFFLE,),
            swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,), mul_dtype_candidates=(bf16,), acc_dtype_candidates=(fp32,),
        ))
    gqa = KernelSpec(
        "ex_r4_op6_gqa_4to1_kv3072", "4:1 GQA decode, 3072 KV tokens", llm, Difficulty.COMPLEX,
        "b6_hq16_hkv4_sq1_skv3072_d128_bf16", "One query token attends to all 3072 KV positions, scaled by 1/sqrt(128).",
        [TensorContract("Q", (6, 16, 1, 128), bf16, physical_strides=(2048, 128, 128, 1)),
         TensorContract("K", (6, 4, 3072, 128), bf16, physical_strides=(1572864, 393216, 128, 1)),
         TensorContract("V", (6, 4, 3072, 128), bf16, physical_strides=(1572864, 393216, 128, 1)),
         TensorContract("O", (6, 16, 1, 128), bf16, role="output", physical_strides=(2048, 128, 128, 1))],
        gqa_graphs, NumericalContract(bf16, fp32), execution_mode=stream,
    )
    return [rope, groupnorm, head_rms, bag_norm, moe, gqa]


def select_schedules(op_num, report):
    """Keep the blind winner first and choose controls from evaluated legal points."""
    from perf_modeler.schemas.types import MovementEngine, ResidencePolicy

    opt = report.optimal_strategy
    winner = opt.strategy
    ranked = report.top_k_equivalent_cluster

    def first(predicate):
        return next(e for e in ranked if predicate(e.strategy))

    if op_num == 1:
        return [opt] + [first(lambda p: p.vector_width_bytes == width)
                        for width in (16, 4, 2) if width != winner.vector_width_bytes]

    if op_num == 2:
        policies = (ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.REREAD_SOURCE,
                    ResidencePolicy.MATERIALIZE_GLOBAL)
        return [opt] + [first(lambda p: p.residence_dict()["mid_row"] == policy)
                        for policy in policies if policy != winner.residence_dict()["mid_row"]]

    if op_num == 3:
        def row_geometry(point, rows, width):
            return (point.tile_dict()["Rows"] == rows and point.block_threads == 64
                    and point.vector_width_bytes == width)

        def row_control(rows, width, residence):
            return first(lambda p: row_geometry(p, rows, width) and p.residence_dict()["mid_row"] == residence)

        retain, reread = ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.REREAD_SOURCE
        if row_geometry(winner, 4, 16):
            return [opt, row_control(1, 16, reread), row_control(4, 4, retain)]
        if winner.tile_dict()["Rows"] == 1 and winner.vector_width_bytes == 4:
            return [opt, row_control(4, 16, retain), row_control(1, 16, reread)]
        return [opt, row_control(4, 16, retain), row_control(1, 4, reread)]

    if op_num == 4:
        def family(p):
            return (p.residence_dict()["pooled"], p.vector_width_bytes)
        families = ((ResidencePolicy.REGISTER_RETAIN, 16), (ResidencePolicy.MATERIALIZE_GLOBAL, 16),
                    (ResidencePolicy.REGISTER_RETAIN, 4))
        return [opt] + [first(lambda p: family(p) == f) for f in families if f != family(winner)]

    if op_num == 5:
        tile, width = winner.tile_dict()["Col"], winner.vector_width_bytes
        other_width = 4 if width == 16 else 16
        other_tile = 256 if tile == 1536 else 1536
        def control(col_tile, vec_bytes):
            return first(lambda p: p.tile_dict()["Col"] == col_tile and p.vector_width_bytes == vec_bytes
                         and p.block_threads == winner.block_threads)
        return [opt, control(tile, other_width), control(other_tile, width)]

    def pipeline(p):
        return (p.split_k, p.pipeline_stages, p.movement_engine)
    pipelines = ((4, 2, MovementEngine.BSM_DIRECT), (4, 1, MovementEngine.LDG_STS),
                 (1, 2, MovementEngine.BSM_DIRECT))
    return [opt] + [first(lambda p: pipeline(p) == s) for s in pipelines if s != pipeline(winner)]


def build_plan():
    sys.path.insert(0, str(ROOT))
    from perf_modeler.core.engine import PerfModelingPlatform
    from perf_modeler.schemas.profile_schema import HardwareProfile

    profile = HardwareProfile.load_json(str(PROFILE_PATH))
    # Request every legal evaluation so controls retain their own stage-level timings.
    platform = PerfModelingPlatform(profile, top_k_limit=sys.maxsize)
    dispatch_us = profile.quota.launch_overhead_device_us
    cases = []
    for op_num, spec in enumerate(explicit_specs(), 1):
        report = platform.evaluate_kernel(spec)
        spec_file = OUT / "kernel_specs" / f"{spec.op_id}.json"
        write_json(spec_file, spec.to_dict())
        tol = {"atol": 2e-3, "rtol": 2e-3 if op_num == 2 else 1.6e-2}
        records = []
        for index, estimate in enumerate(select_schedules(op_num, report)):
            key = ("strategy_opt", "strategy_alt1", "strategy_alt2")[index]
            point = estimate.strategy
            total, lower = estimate.predicted_latency_us, estimate.naive_lower_bound_us
            stages, occ = estimate.stage_breakdowns, estimate.occupancy
            launches = []
            for stage in stages:
                if stage.device_kernel_launches:
                    local = point.for_stage(stage.stage_id)
                    launches.append({
                        "stage_id": stage.stage_id, "grid_blocks": stage.grid_blocks,
                        "block_threads": local.block_threads, "vector_width_bytes": local.vector_width_bytes,
                        "tile_sizes": local.tile_dict(),
                    })
            if op_num == 6 and point.split_k > 1:
                # The partial CTAs partition sequence panels; one wave per real
                # output head combines its FP32 max, denominator and numerator.
                merge_grid = math.prod(spec.tensor_map()["O"].shape[:-1])
                launches.append({"stage_id": "combine", "grid_blocks": merge_grid, "block_threads": profile.quota.wave_size})
            records.append({
                "key": key, "variant_idx": index, "label": point.short_summary(),
                "strategy_summary": point.short_summary(), "dag_id": point.dag_id, "tile_sizes": point.tile_dict(),
                "vector_width_bytes": point.vector_width_bytes, "pipeline_stages": point.pipeline_stages,
                "group_m": point.group_m, "movement_engine": point.movement_engine.value,
                "edge_residences": {name: mode.value for name, mode in point.edge_residences},
                "reduction_policy": point.reduction_policy.value, "split_k": point.split_k,
                "wave_role": point.wave_role_mode.value, "wait_policy": point.wait_policy.value,
                "swizzle_mode": point.swizzle_mode.value, "panel_group_size": point.panel_group_size,
                "matrix_accumulation": point.matrix_accumulation, "cta_k_groups": point.cta_k_groups,
                "cta_k_segment_panels": point.cta_k_segment_panels,
                "stage_tile_sizes": {name: dict(tiles) for name, tiles in point.stage_tile_sizes},
                "block_threads": launches[0]["block_threads"], "grid_blocks": launches[0]["grid_blocks"],
                "num_launches": len(launches), "launches": launches,
                "shared_mem_bytes": occ.shared_mem_bytes_per_block, "live_registers": occ.live_registers_per_thread,
                "blocks_per_cu": occ.blocks_per_cu_residency, "predicted_body_us": round(total - len(launches) * dispatch_us, 3),
                "predicted_stream_us": round(total, 3), "naive_lb_us": round(lower, 3),
                "modeled_hbm_bytes": round(sum(s.hbm_bytes for s in stages), 1), "stages": [asdict(s) for s in stages],
            })

        print(f"[Plan R4] {spec.op_id} ({report.valid_candidates_evaluated} valid): "
              + " | ".join(f"{c['key']}={c['predicted_body_us']}us "
                           f"(grid={c['grid_blocks']}x{c['block_threads']}, nl={c['num_launches']})" for c in records),
              flush=True)
        cases.append({
            "op_num": op_num, "op_id": spec.op_id, "name": spec.name, "domain": spec.domain.value,
            "difficulty": spec.difficulty.value, "config_id": spec.config_id, "description": spec.description,
            "kernel_spec_file": str(spec_file.relative_to(ROOT)),
            "kernel_spec_sha256": hashlib.sha256(spec_file.read_bytes()).hexdigest(),
            "valid_candidates_evaluated": report.valid_candidates_evaluated,
            "pruned_candidates_count": report.pruned_candidates_count,
            "unfused_reference_stream_us": report.unfused_reference_latency_us, "tolerances": tol, "candidates": records,
        })
    write_json(OUT / "plan_r4.json", {
        "suite_id": "explicit_dag_round4", "profile_id": profile.profile_id,
        "launch_overhead_device_us": dispatch_us, "created_utc": datetime.now(timezone.utc).isoformat(), "cases": cases,
    })


def compile_maca():
    gcc_major = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    cmd = [
        "mxcc", f"-gcc-version={gcc_major}", "-x", "maca", "-offload-arch=xcore1002",
        "-O3", "-std=c++17", "-ffp-contract=off", "-fPIC", "-shared",
        "c550_explicit_dag_r4.cu", "-lmcruntime", "-o", "libex_dag_r4.so",
    ]
    subprocess.run(cmd, check=True)


class LaunchPlan(ctypes.Structure):
    # Field order is the C ABI shared with ex_r4_launch.
    _fields_ = [(name, ctypes.c_int) for name in (
        "grid", "threads", "tile_m", "tile_n", "tile_k", "stages", "split_k",
        "vec_bytes", "use_bsm", "residence", "group_m", "deferred", "second_grid",
        "second_threads", "panels_per_wait", "accumulation", "segment_panels", "operand_bytes",
        "second_vec_bytes",
    )]


def launch_plan(op_num, cand):
    axes = {
        1: ("Tok", "Head", "Dim"), 2: ("Rows", "Cols"), 3: ("Rows", "Cols"),
        4: ("Q", "D", "L"), 5: ("Tok", "Col", "Exp"), 6: ("M_q", "S_kv", "D"),
    }[op_num]
    first, *following = cand["launches"]
    tiles = [first["tile_sizes"][axis] for axis in axes]
    tiles.extend([1] * (3 - len(tiles)))
    residence = 0
    if op_num in (2, 3, 4):
        edge = "pooled" if op_num == 4 else "mid_row"
        codes = {"register_retain": 1, "reread_source": 2, "materialize_global": 3}
        residence = codes[cand["edge_residences"][edge]]
    second = following[0] if following else {}
    return LaunchPlan(
        first["grid_blocks"], first["block_threads"], *tiles, cand["pipeline_stages"],
        cand["split_k"], first["vector_width_bytes"], cand["movement_engine"] == "bsm_direct",
        residence, cand["group_m"], cand["wait_policy"] == "deferred",
        second.get("grid_blocks", 0), second.get("block_threads", 0),
        1, 0, 0, 0, second.get("vector_width_bytes", 0),
    )


def benchmark_case(op_num, device="cuda"):
    """Return MACA inputs, output, workspace, rounded FP64 oracle, and framework calls."""
    import torch
    import torch.nn.functional as F

    bf16, fp16, fp32 = torch.bfloat16, torch.float16, torch.float32

    def rand(*shape, dtype=bf16):
        return torch.randn(*shape, device=device, dtype=dtype)

    workspace = None
    compile_target = None
    if op_num == 1:
        # 20 Q heads, 8 K heads, 8 V heads in the same token record.
        packed = rand(384, 36, 128)
        k = packed[:, 20:28, :]
        angle = rand(384, 128, dtype=fp32)
        cosine, sine = angle.cos().to(bf16), angle.sin().to(bf16)

        def eager():
            lo, hi = k.float().chunk(2, dim=-1)
            rotated = torch.cat((-hi, lo), dim=-1)
            return (k.float() * cosine.float()[:, None, :] + rotated * sine.float()[:, None, :]).to(bf16)

        kd, cd, sd = k.double(), cosine.double()[:, None, :], sine.double()[:, None, :]
        lo, hi = kd.chunk(2, dim=-1)
        ref = torch.cat((lo * cd[..., :64] - hi * sd[..., :64],
                         hi * cd[..., 64:] + lo * sd[..., 64:]), dim=-1)
        inputs = k, cosine, sine
        name, dtype = "K_out", bf16

    elif op_num == 2:
        x = rand(32, 32, 2048, dtype=fp16).view(1024, 2048)
        gamma, beta = rand(2048, dtype=fp16) * 0.2 + 1.0, rand(2048, dtype=fp16) * 0.1

        def eager():
            # One group occupies each row; the affine operands vary down the column axis.
            norm = F.layer_norm(x.float(), (2048,), gamma.float(), beta.float(), eps=1e-5)
            return F.silu(norm).to(fp16)

        xd = x.double()
        centered = xd - xd.mean(dim=-1, keepdim=True)
        norm = centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + 1e-5)
        ref = F.silu(norm * gamma.double() + beta.double())
        inputs = x, gamma, beta
        workspace = torch.empty((1024, 2), device=device, dtype=fp32)
        name, dtype = "Out", fp16

    elif op_num == 3:
        x, gamma = rand(512, 24, 128), rand(128) * 0.2 + 1.0

        def eager():
            return F.rms_norm(x.view(12288, 128).float(), (128,), gamma.float(), eps=1e-6).to(bf16)

        xd = x.double().view(12288, 128)
        ref = xd * torch.rsqrt(xd.square().mean(dim=-1, keepdim=True) + 1e-6) * gamma.double()
        inputs = x, gamma, None
        name, dtype = "Out", bf16

    elif op_num == 4:
        table, gamma = rand(65536, 256), rand(256) * 0.2 + 1.0
        indices = torch.randint(65536, (768, 16), dtype=torch.int32, device=device)

        def eager():
            rows = table.index_select(0, indices.flatten().long()).reshape(768, 16, 256)
            return F.rms_norm(rows.float().mean(dim=1), (256,), gamma.float(), eps=1e-6).to(bf16)

        pooled = table[indices.long()].double().mean(dim=1)
        ref = pooled * torch.rsqrt(pooled.square().mean(dim=-1, keepdim=True) + 1e-6) * gamma.double()
        inputs = table, indices, gamma
        workspace = torch.empty((768, 256), device=device, dtype=fp32)
        name, dtype = "Out", bf16

    elif op_num == 5:
        gate, up = rand(640, 6, 1536), rand(640, 6, 1536)
        weights = rand(640, 6, dtype=fp32).softmax(dim=1)

        def eager():
            activated = F.silu(gate.float()) * up.float()
            return (weights.unsqueeze(-1) * activated).sum(dim=1).to(bf16)

        gd = gate.double()
        ref = (weights.double().unsqueeze(-1) * (gd * gd.sigmoid() * up.double())).sum(dim=1)
        inputs = gate, up, weights
        name, dtype = "Out", bf16

    elif op_num == 6:
        q = rand(6, 16, 1, 128) * 0.5
        k, v = rand(6, 4, 3072, 128) * 0.5, rand(6, 4, 3072, 128) * 0.5

        def eager():
            return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

        def compile_target():
            return torch.ops.aten.scaled_dot_product_attention.default(q, k, v, enable_gqa=True)

        qd = q.double().reshape(24, 4, 128)
        kd, vd = (t.double().reshape(24, 3072, 128) for t in (k, v))
        prob = torch.softmax((qd @ kd.transpose(1, 2)) / math.sqrt(128), dim=-1)
        ref = (prob @ vd).reshape_as(q)
        inputs = q, k, v
        workspace = torch.empty((96, 4, 130), device=device, dtype=fp32)
        name, dtype = "O", bf16
    else:
        raise ValueError(op_num)

    out = torch.empty(ref.shape, dtype=dtype, device=device)
    return inputs, {name: out}, workspace, {name: ref.to(dtype).float()}, eager, compile_target or eager


def run_container_benchmarks():
    import torch
    from probe_trace_utils import profile as kineto_profile, representative

    plan = json.loads(Path("plan_r4.json").read_bytes())
    lib = ctypes.CDLL(str(Path("libex_dag_r4.so").resolve()))
    lib.ex_r4_launch.argtypes = [ctypes.c_int, ctypes.POINTER(LaunchPlan)] + [ctypes.c_void_p] * 7
    lib.ex_r4_launch.restype = ctypes.c_int
    torch.manual_seed(2029)
    torch.cuda.manual_seed_all(2029)
    l2_flush_buf = torch.zeros(64 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")

    def flush_l2():
        l2_flush_buf.add_(1)
        torch.cuda.synchronize()

    def summarize_samples(samples, check_info, launches):
        kernel_samples = [
            [e for e in invocation if e["details"].get("kind") == "kernel"]
            for invocation in samples
        ]
        if len(samples) != 15 or not all(kernel_samples):
            raise RuntimeError("Expected a device kernel trace for each of 15 invocations")
        med_body, body_us, rep_events = representative(kernel_samples)
        span_us = [
            round(max(e["start_us"] + e["duration_us"] for e in events)
                  - min(e["start_us"] for e in events), 3)
            for events in kernel_samples
        ]
        geometry_ok = None
        if launches is not None:
            expected = [([s["grid_blocks"], 1, 1], [s["block_threads"], 1, 1]) for s in launches]
            geometry_ok = all(
                [(e["details"].get("grid"), e["details"].get("block")) for e in events] == expected
                for events in kernel_samples
            )
        return {
            **check_info,
            "median_body_us": round(med_body, 3), "median_span_us": round(median(span_us), 3),
            "all_body_us": [round(x, 3) for x in body_us], "all_span_us": span_us,
            "kernel_count": len(rep_events), "geometry_exact_match": geometry_ok,
            "kernels": [{
                "name": e["name"], "duration_us": round(e["duration_us"], 3),
                "grid": e["details"].get("grid"), "block": e["details"].get("block"),
                "registers_per_thread": e["details"].get("registers per thread"),
                "shared_memory_bytes": e["details"].get("shared memory"),
            } for e in rep_events],
        }

    def verify_output(actual, refs, tol):
        values = actual if isinstance(actual, tuple) else (actual,)
        checks = {}
        for (name, ref), tensor in zip(refs.items(), values, strict=True):
            diff = (tensor.float() - ref).abs()
            allowed = tol["atol"] + tol["rtol"] * ref.abs()
            checks[name] = {
                "outside_count": int((~(diff <= allowed)).sum().item()),
                "max_abs_err": round(diff.max().item(), 7),
            }
        outside = sum(c["outside_count"] for c in checks.values())
        return {
            "precision_ok": outside == 0, "outside_count": outside,
            "max_abs_err": max(c["max_abs_err"] for c in checks.values()), "outputs": checks,
        }

    def ptr(t):
        return t.data_ptr() if t is not None else None

    stream = torch.cuda.current_stream().cuda_stream
    results_rows = []
    for case in plan["cases"]:
        op_num, op_id = case["op_num"], case["op_id"]
        inputs, outputs, workspace, refs, eager, compile_target = benchmark_case(op_num)
        out, = outputs.values()
        args = (*map(ptr, inputs), None, ptr(workspace), ptr(out), stream)
        compiled = torch.compile(compile_target, fullgraph=True, backend="inductor")
        callables, checks, expected_geom = {}, {}, {}

        for cand in case["candidates"]:
            key = cand["key"]
            fields = launch_plan(op_num, cand)

            def runner(params=fields, args=args, op=op_num, returned=out):
                rc = lib.ex_r4_launch(op, ctypes.byref(params), *args)
                if rc:
                    raise RuntimeError(f"ex_r4_launch failed for op {op} (status {rc})")
                return returned

            for t in outputs.values():
                t.fill_(float("nan"))
            checks[key] = verify_output(runner(), refs, case["tolerances"])
            if not checks[key]["precision_ok"]:
                raise RuntimeError(f"Precision failure on {op_id} {key}: {checks[key]}")
            callables[key] = runner
            expected_geom[key] = cand["launches"]

        for name, fn in (("pytorch_eager", eager), ("torch_compile", compiled)):
            checks[name] = verify_output(fn(), refs, case["tolerances"])
            callables[name] = fn

        traced = kineto_profile(callables, repeats=15, prepare=flush_l2)
        measured = {}
        for key, samples in traced.items():
            measured[key] = summarize_samples(samples, checks[key], expected_geom.get(key))
            if measured[key]["geometry_exact_match"] is False:
                raise RuntimeError(f"Geometry mismatch on {op_id} {key}: {measured[key]['kernels']}")

        cand_evals = []
        for cand in case["candidates"]:
            k = cand["key"]
            m = measured[k]
            pred_b = cand["predicted_body_us"]
            meas_b = m["median_body_us"]
            meas_s = m["median_span_us"]
            ape_body = round(100.0 * abs(pred_b - meas_b) / meas_b, 2)
            cand_evals.append({
                **cand,
                "measured_body_us": meas_b,
                "measured_span_us": meas_s,
                "ape_body_pct": ape_body,
                "precision_ok": m["precision_ok"],
                "outputs": m["outputs"],
                "all_body_us": m["all_body_us"],
                "all_span_us": m["all_span_us"],
                "max_abs_err": m["max_abs_err"],
                "geometry_exact_match": m["geometry_exact_match"],
                "kernels": m["kernels"],
            })

        best_meas_span = min(c["measured_span_us"] for c in cand_evals)
        best_meas_body = min(c["measured_body_us"] for c in cand_evals)
        opt_rec = cand_evals[0]
        top1_hit_span = opt_rec["measured_span_us"] <= best_meas_span * 1.01
        top1_hit_body = opt_rec["measured_body_us"] <= best_meas_body * 1.01
        regret_span_pct = round(100.0 * (opt_rec["measured_span_us"] - best_meas_span) / best_meas_span, 2)

        pairwise_ok = 0
        pairwise_total = 0
        for i in range(len(cand_evals)):
            for j in range(i + 1, len(cand_evals)):
                pairwise_total += 1
                p_diff = cand_evals[i]["predicted_stream_us"] - cand_evals[j]["predicted_stream_us"]
                m_diff = cand_evals[i]["measured_span_us"] - cand_evals[j]["measured_span_us"]
                if p_diff * m_diff > 0 or abs(m_diff) <= 0.15:
                    pairwise_ok += 1

        print(
            f"[C550 R4] {op_id}: "
            f"opt pred={opt_rec['predicted_body_us']}us vs meas={opt_rec['measured_body_us']}us (span={opt_rec['measured_span_us']}us, APE={opt_rec['ape_body_pct']}%) | "
            f"alt1={cand_evals[1]['measured_body_us']}us (span={cand_evals[1]['measured_span_us']}us) | "
            f"alt2={cand_evals[2]['measured_body_us']}us (span={cand_evals[2]['measured_span_us']}us) | "
            f"eager={measured['pytorch_eager']['median_span_us']}us | compile={measured['torch_compile']['median_span_us']}us",
            flush=True,
        )

        results_rows.append({
            "op_num": op_num,
            "op_id": op_id,
            "name": case["name"],
            "domain": case["domain"],
            "difficulty": case["difficulty"],
            "config_id": case["config_id"],
            "kernel_spec_file": case["kernel_spec_file"],
            "kernel_spec_sha256": case["kernel_spec_sha256"],
            "valid_candidates_evaluated": case["valid_candidates_evaluated"],
            "top1_hit_span": top1_hit_span,
            "top1_hit_body": top1_hit_body,
            "regret_span_pct": regret_span_pct,
            "pairwise_correct": pairwise_ok,
            "pairwise_total": pairwise_total,
            "speedup_vs_eager": round(measured["pytorch_eager"]["median_span_us"] / opt_rec["measured_span_us"], 3),
            "speedup_vs_compile": round(measured["torch_compile"]["median_span_us"] / opt_rec["measured_span_us"], 3),
            "candidates": cand_evals,
            "baselines": {
                "pytorch_eager": measured["pytorch_eager"],
                "torch_compile": measured["torch_compile"],
            },
        })

    meta = {
        "suite_id": "explicit_dag_round4",
        "profile_id": plan["profile_id"],
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "device_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "physical_gpu": os.environ.get("EX_DAG_GPU"),
        "physical_pci": os.environ.get("EX_DAG_PCI"),
        "rows": results_rows,
    }
    write_json(Path("device_results_r4.json"), meta)


def find_idle_gpu():
    raw = subprocess.check_output(["mx-smi"], text=True)
    boards = re.findall(r"^\|\s*\d+\s+MetaX C550\s*\|\s*(\d+)\s+\w+\s*\|\s*(\S+)\s*\|", raw, re.M)
    proc_table = raw.partition("| Process:")[2]
    occupied = set(re.findall(r"^\|\s*(\d+)\s+\d+\s+", proc_table, re.M))
    for gpu, pci in boards:
        if gpu in occupied:
            continue
        card = subprocess.check_output(["mx-smi", "-i", gpu], text=True)
        if "no process found" in card.partition("| Process:")[2].lower():
            return int(gpu), pci
    raise RuntimeError("No idle MetaX C550 GPU available on node")


def run_on_node():
    subprocess.run(
        ["docker", "exec", "-w", CONTAINER_STAGE, CONTAINER,
         "sh", "-ec", 'export PATH="/opt/conda/bin:$PATH"; /opt/conda/bin/python3 -B c550_explicit_dag_r4.py _compile'],
        check=True,
    )
    print("Compiled libex_dag_r4.so for xcore1002", flush=True)

    gpu, pci = find_idle_gpu()
    print(f"Selected idle C550 GPU {gpu} ({pci})", flush=True)
    scratch = CONTAINER_STAGE
    env_flags = [
        f"MACA_VISIBLE_DEVICES={gpu}",
        f"CUDA_VISIBLE_DEVICES={gpu}",
        f"EX_DAG_GPU={gpu}",
        f"EX_DAG_PCI={pci}",
        f"HOME={scratch}/home",
        f"TMPDIR={scratch}/tmp",
        f"TORCHINDUCTOR_CACHE_DIR={scratch}/cache/inductor",
        f"TRITON_CACHE_DIR={scratch}/cache/triton",
        "PYTHONDONTWRITEBYTECODE=1",
    ]
    cmd = ["docker", "exec", "-w", scratch]
    for e in env_flags:
        cmd += ["-e", e]
    cmd += [
        CONTAINER, "sh", "-ec",
        'export PATH="/opt/conda/bin:$PATH"; exec /opt/conda/bin/python3 -B c550_explicit_dag_r4.py _bench',
    ]
    subprocess.run(cmd, check=True)


def evaluate_remote():
    def fleet(*args):
        command = [sys.executable, str(ROOT / "work/vllm-c550/fleet.py"), "110", *map(str, args)]
        proc = subprocess.run(
            command, cwd=ROOT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        if proc.returncode:
            raise RuntimeError(proc.stdout.strip() or f"fleet {args[0]} failed")
        return proc.stdout.strip()

    def host(cmd, timeout=180):
        return fleet("exec", cmd, "--timeout", timeout)

    def container_cmd(inner):
        return shlex.join(["docker", "exec", CONTAINER, "sh", "-ec", inner])

    # Stage the plan produced by the same schedules as the source being uploaded.
    build_plan()
    plan_file = OUT / "plan_r4.json"

    script_path = Path(__file__).resolve()
    cu_path = script_path.with_suffix(".cu")
    host_owned = False
    container_owned = False
    try:
        host(f"mkdir -m 700 {HOST_STAGE}")
        host_owned = True
        host(container_cmd(f"mkdir -m 700 {CONTAINER_STAGE}"))
        container_owned = True
        host(container_cmd(f"mkdir {CONTAINER_STAGE}/home {CONTAINER_STAGE}/tmp {CONTAINER_STAGE}/cache"))

        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            probe_patched = Path(tmp) / "probe_trace_utils.py"
            probe_patched.write_text(
                (ROOT / "scripts/probe_trace_utils.py").read_text(encoding="utf-8").replace(
                    "from perf_modeler.c550_harness.operator_trace import",
                    "from operator_trace import",
                ),
                encoding="utf-8",
            )
            fleet(
                "put", HOST_STAGE,
                script_path, cu_path, plan_file,
                probe_patched, ROOT / "perf_modeler/c550_harness/operator_trace.py",
            )

        host(f"docker cp {HOST_STAGE}/. {CONTAINER}:{CONTAINER_STAGE}/")
        out_log = host(f"cd {HOST_STAGE} && PYTHONDONTWRITEBYTECODE=1 python3 -B {script_path.name} _node", timeout=1800)
        print(out_log, flush=True)

        host(f"docker cp {CONTAINER}:{CONTAINER_STAGE}/device_results_r4.json {HOST_STAGE}/device_results_r4.json")
        b64_out = host(
            f"python3 -c \"import base64,gzip,hashlib,pathlib; raw=pathlib.Path('{HOST_STAGE}/device_results_r4.json').read_bytes(); "
            f"print('B64_START:' + hashlib.sha256(raw).hexdigest() + ':' + base64.b64encode(gzip.compress(raw)).decode() + ':B64_END')\""
        )
        m = re.search(r"B64_START:([0-9a-f]{64}):([A-Za-z0-9+/=]+):B64_END", b64_out)
        if not m:
            raise RuntimeError(f"Failed to retrieve compressed JSON payload: {b64_out[:400]}")
        import base64
        import gzip
        raw_json = gzip.decompress(base64.b64decode(m.group(2)))
        if hashlib.sha256(raw_json).hexdigest() != m.group(1):
            raise RuntimeError("SHA256 mismatch on downloaded device_results_r4.json")
        (OUT / "results_r4.json").write_bytes(raw_json)
    finally:
        if container_owned:
            try:
                host(container_cmd(f"rm -rf -- {CONTAINER_STAGE}"))
            except Exception as exc:
                print(f"Warning cleaning container stage: {exc}", flush=True)
        if host_owned:
            try:
                host(f"rm -rf -- {HOST_STAGE}")
            except Exception as exc:
                print(f"Warning cleaning host stage: {exc}", flush=True)

    print(f"Saved Round 4 results to {OUT / 'results_r4.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "eval", "_node", "_compile", "_bench"))
    args = parser.parse_args()
    if args.mode == "plan":
        build_plan()
    elif args.mode == "eval":
        evaluate_remote()
    elif args.mode == "_node":
        run_on_node()
    elif args.mode == "_compile":
        compile_maca()
    elif args.mode == "_bench":
        run_container_benchmarks()


if __name__ == "__main__":
    main()
