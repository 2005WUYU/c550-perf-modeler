"""Round 6 blind single-operator benchmark for the MetaX C550.

Local verification of the initial suite used Clang 17 CUDA with typed MACA
intrinsic declarations. Optimized device IR covered 109 kernel instantiations
with zero variable-divisor integer divisions or remainders. Host launch capture
matched all 18 selected schedules. Independent CPU PyTorch FP64 formulas agreed
on all 5,296,640 output values after BF16/FP16 rounding. C550 device precision,
Kineto launch traces and timing are collected by the separate eval command.
"""

import argparse
import ctypes
from dataclasses import asdict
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
OUT = ROOT / "build/explicit_dag_rounds/round6"
PROFILE_PATH = ROOT / "profiles/c550_operator_profile.json"

CONTAINER = "c550-probe-qwen-vllm-020"
HOST_STAGE = os.environ.get("C550_STAGE_ROOT", "/tmp") + "/tmp_ex_dag_r6"
CONTAINER_STAGE = "/tmp/tmp_ex_dag_r6"


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def explicit_specs():
    """Construct the logical operators and the schedule spaces supported by the MACA launcher."""
    from perf_modeler.schemas.kernel_schema import (
        AlgorithmicDAG, AxisSpec, KernelSpec, NumericalContract, StageNode, StageOpCounts,
        TensorAccessSpec, TensorContract, TensorEdge,
    )
    from perf_modeler.schemas.types import (
        AxisRole, Difficulty, Domain, DType, ExecutionMode, MovementEngine, ReductionPolicy,
        ResidencePolicy, StageKind, SwizzleMode, WaitPolicy,
    )

    bf16, fp16, fp32 = DType.BF16, DType.FP16, DType.FP32
    par, red = AxisRole.PARALLEL, AxisRole.REDUCTION
    keep, reread, spill = (ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.REREAD_SOURCE,
                           ResidencePolicy.MATERIALIZE_GLOBAL)
    stream = ExecutionMode.STREAM_AMORTIZED
    simt_precision = dict(mul_dtype_candidates=(fp32,), acc_dtype_candidates=(fp32,))
    llm = Domain.LLM_INFERENCE

    def dense(name, shape, dtype, role="input"):
        strides = tuple(math.prod(shape[i + 1:]) for i in range(len(shape)))
        return TensorContract(name, shape, dtype, role=role, physical_strides=strides)

    row, col, rc = ("Rows",), ("Cols",), ("Rows", "Cols")
    rms_graphs = []
    for width, threads, policy in ((16, 256, keep), (16, 128, keep), (4, 256, keep), (16, 256, reread)):
        replay = policy == reread
        # Each lane forms h and accumulates h² with two FMAs. After the CTA
        # reduction every lane computes the same mean, epsilon and inverse RMS.
        row_finalizations = threads / 3072
        apply_ops = {"valu_f32": 2, "cvt": 2}
        if replay:
            apply_ops.update(vfma_f32=2, cvt=5)
        rms_graphs.append(AlgorithmicDAG(
            f"scaled_res_rms_{width}B_t{threads}_{policy.value}", "Channel-scaled residual RMSNorm",
            "One CTA owns one row. The output pass retains h or forms it again from its three source tensors.",
            [AxisSpec("Rows", 640, par, (1,)), AxisSpec("Cols", 3072, red, (3072,))],
            [StageNode("residual_rms", "Form h and reduce its squares", StageKind.REDUCTION_LOOP, rc,
                       StageOpCounts({"vfma_f32": 4, "valu_f32": 2 * row_finalizations,
                                      "sfu_rsqrt": row_finalizations, "cvt": 3}),
                       [TensorAccessSpec("X", "read", rc, repeatable_on_reread=replay),
                        TensorAccessSpec("Residual", "read", rc, repeatable_on_reread=replay),
                        TensorAccessSpec("PostScale", "read", col, repeatable_on_reread=replay)], reduction_axes=col),
             StageNode("apply_rms", "Apply inverse RMS and gamma", StageKind.SIMT_LOOP, rc, StageOpCounts(apply_ops),
                       [TensorAccessSpec("Gamma", "read", col), TensorAccessSpec("Out", "write", rc)],
                       reduction_axes=())],
            [TensorEdge("inv_rms", "residual_rms", "apply_rms", row, fp32, allowed_residences=(keep,)),
             TensorEdge("mid_row", "residual_rms", "apply_rms", rc, fp32, allowed_residences=(policy,))],
            block_threads_candidates=(threads,), vector_width_bytes_candidates=(width,), **simt_precision,
        ))
    rms = KernelSpec(
        "ex_r6_op1_scaled_res_rmsnorm", "Channel-scaled residual RMSNorm", llm, Difficulty.MEDIUM,
        "r640_c3072_bf16", "Form h = Residual + PostScale * X and write h * rsqrt(mean(h²) + 1e-6) * Gamma.",
        [dense("X", (640, 3072), bf16), dense("Residual", (640, 3072), bf16),
         dense("PostScale", (3072,), bf16, "weight"), dense("Gamma", (3072,), bf16, "weight"),
         dense("Out", (640, 3072), bf16, "output")],
        rms_graphs, NumericalContract(fp32, fp32), execution_mode=stream,
    )

    logsoftmax_graphs = []
    for width, policy in ((16, keep), (16, reread), (4, keep)):
        replay = policy == reread
        # Average 14 scaled logits per lane. All 256 lanes then merge six
        # shuffle partners and three wave partials before finalizing their LSE.
        per_lane = 3584 / 256
        merges = 1 + (6 + 3) / per_lane
        logsoftmax_graphs.append(AlgorithmicDAG(
            f"temp_online_{width}B_t256_{policy.value}", "Temperature-scaled online log-softmax",
            "Each lane streams scaled logits and merges (maximum, shifted mass) before computing logsumexp.",
            [AxisSpec("Rows", 512, par, (1,)), AxisSpec("Cols", 3584, red, (3584,))],
            [StageNode("online_stats", "Merge maxima and shifted sums, then take the log-sum-exp",
                       StageKind.REDUCTION_LOOP, rc,
                       StageOpCounts({"sfu_exp2": merges, "vfma_f32": 2 * merges,
                                      "valu_f32": 1 + 3 * merges + 1 / per_lane,
                                      "sfu_log2": 1 / per_lane, "cvt": 1}),
                       [TensorAccessSpec("Logits", "read", rc, repeatable_on_reread=replay)], reduction_axes=col),
             StageNode("apply_logsoftmax", "Subtract the row log-sum-exp", StageKind.SIMT_LOOP, rc,
                       StageOpCounts({"valu_f32": 1 + int(replay), "cvt": 1 + int(replay)}),
                       [TensorAccessSpec("Out", "write", rc)], reduction_axes=())],
            [TensorEdge("row_lse", "online_stats", "apply_logsoftmax", row, fp32, allowed_residences=(keep,)),
             TensorEdge("mid_row", "online_stats", "apply_logsoftmax", rc, fp32, allowed_residences=(policy,))],
            block_threads_candidates=(256,), vector_width_bytes_candidates=(width,), **simt_precision,
        ))
    logsoftmax = KernelSpec(
        "ex_r6_op2_temp_online_logsoftmax", "Temperature-scaled online log-softmax", llm, Difficulty.MEDIUM,
        "r512_c3584_bf16", "Scale logits by 1.42857143f in FP32, then write z - logsumexp(z) row-wise.",
        [dense("Logits", (512, 3584), bf16), dense("Out", (512, 3584), bf16, "output")],
        logsoftmax_graphs, NumericalContract(fp32, fp32), execution_mode=stream,
    )

    btc, bc = ("B", "T", "C"), ("B", "C")
    dit = KernelSpec(
        "ex_r6_op3_video_dit_gate_gelu_res", "Video-DiT bias, gated fast-GELU and residual",
        Domain.AIGC, Difficulty.SIMPLE, "b16_t24_c2048_fp16",
        "Add per-clip bias to X, apply tanh-GELU, multiply by the per-clip gate and add Res.",
        [dense("X", (16, 24, 2048), fp16), dense("Res", (16, 24, 2048), fp16),
         dense("BiasGate", (16, 2, 2048), fp16), dense("Out", (16, 24, 2048), fp16, "output")],
        [AlgorithmicDAG(
            "temporal_gate_gelu", "Temporal broadcast fast-GELU", "Reuse both bias and gate across a tile of frames.",
            [AxisSpec("B", 16, par, (1,)), AxisSpec("T", 24, par, (1, 4, 24)),
             AxisSpec("C", 2048, par, (256, 512, 2048))],
            # The B,T,C output projection preserves all axes. The launcher
            # traverses an explicit frame/channel tile for every CTA.
            [StageNode("gate_gelu_res", "Apply bias, fast-GELU, gate and residual", StageKind.SIMT_LOOP, btc,
                       # X, Res and Out convert once per element. Bias and gate
                       # convert once per channel per temporal tile (B*C*T_tiles).
                       StageOpCounts({"vfma_f32": 6, "valu_f32": 9, "sfu_exp2": 1, "sfu_rcp": 1, "cvt": 3},
                                     tile_rescaling_unit="cvt", tile_rescaling_axis="T",
                                     tile_rescaling_ops_per_step=2 / 24),
                       [TensorAccessSpec("X", "read", btc), TensorAccessSpec("Res", "read", btc),
                        TensorAccessSpec("BiasGate", "read", bc, elements_per_point=2),
                        TensorAccessSpec("Out", "write", btc)])],
            block_threads_candidates=(128, 256), vector_width_bytes_candidates=(16, 4, 2), **simt_precision,
        )], NumericalContract(fp32, fp32), execution_mode=stream,
    )

    qd, ql, qld = ("Q", "D"), ("Q", "L"), ("Q", "L", "D")
    pool_layout = ((896, 192), (192, 1), 128)
    bag_graphs = []
    for width, policy in ((16, keep), (16, spill), (4, keep)):
        # Each Q,D result has 16 gathers and one SiLU. The optional global
        # edge carries the activated result in a contiguous FP32 workspace.
        bag_graphs.append(AlgorithmicDAG(
            f"bag_silu_{width}B_{policy.value}", "EmbeddingBag, SiLU and RMSNorm",
            "Gather sixteen 384-byte rows per query, apply SiLU to the sum, then RMS-normalize all 192 channels.",
            [AxisSpec("Q", 896, par, (1,)), AxisSpec("D", 192, par, (192,)), AxisSpec("L", 16, red, (16,))],
            [StageNode("gather_silu", "Sum table rows and activate the pooled channels", StageKind.GATHER_SCATTER, qld,
                       StageOpCounts({"valu_f32": 1 + 2 / 16, "cvt": 1, "sfu_exp2": 1 / 16, "sfu_rcp": 1 / 16}),
                       [TensorAccessSpec("Indices", "read", ql),
                        TensorAccessSpec("Table", "read", qld, is_indirect_gather=True)],
                       reduction_axes=("L",)),
             StageNode("reduce_squares", "Compute the inverse RMS of the activated sum", StageKind.REDUCTION_LOOP, qd,
                       StageOpCounts({"vfma_f32": 2, "valu_f32": 2 * 64 / 192, "sfu_rsqrt": 64 / 192}), [],
                       reduction_axes=("D",)),
             StageNode("apply_rms", "Scale h by inverse RMS and gamma", StageKind.SIMT_LOOP, qd,
                       StageOpCounts({"valu_f32": 2, "cvt": 2}),
                       [TensorAccessSpec("Gamma", "read", ("D",)), TensorAccessSpec("Out", "write", qd)],
                       reduction_axes=())],
            [TensorEdge("pooled", "gather_silu", "reduce_squares", qd, fp32, allowed_residences=(policy,),
                        producer_layout=pool_layout, consumer_layout=pool_layout),
             TensorEdge("activated", "reduce_squares", "apply_rms", qd, fp32, allowed_residences=(keep,)),
             TensorEdge("inv_rms", "reduce_squares", "apply_rms", ("Q",), fp32, allowed_residences=(keep,))],
            block_threads_candidates=(64,), vector_width_bytes_candidates=(width,), **simt_precision,
        ))
    bag = KernelSpec(
        "ex_r6_op4_bag_silu_rmsnorm_d192", "EmbeddingBag sum, SiLU and RMSNorm", Domain.SEARCH_REC,
        Difficulty.MEDIUM, "q896_l16_d192_t65536_bf16",
        "For each bag form h = SiLU(sum(Table[Indices])), then write h * rsqrt(mean(h²) + 1e-6) * Gamma.",
        [dense("Table", (65536, 192), bf16, "weight"), dense("Indices", (896, 16), DType.INT32),
         dense("Gamma", (192,), bf16, "weight"), dense("Out", (896, 192), bf16, "output")],
        bag_graphs, NumericalContract(fp32, fp32), execution_mode=stream,
    )

    tec = ("Tok", "Exp", "Col")
    moe = KernelSpec(
        "ex_r6_op5_moe_swiglu_combine_top8", "Top-8 router-weighted SwiGLU combine", llm, Difficulty.MEDIUM,
        "t512_e8_c1024_bf16", "Accumulate weight * SiLU(Gate) * Up across eight experts in FP32.",
        [dense("Gate", (512, 8, 1024), bf16), dense("Up", (512, 8, 1024), bf16),
         dense("Weights", (512, 8), fp32), dense("Out", (512, 1024), bf16, "output")],
        [AlgorithmicDAG(
            "swiglu_expert_sum", "Serial top-8 reduction", "Each CTA owns contiguous output channels of one token.",
            [AxisSpec("Tok", 512, par, (1,)), AxisSpec("Col", 1024, par, (256, 512, 1024)),
             AxisSpec("Exp", 8, red, (8,))],
            [StageNode("weighted_swiglu", "Accumulate weighted SwiGLU", StageKind.SIMT_LOOP, tec,
                       StageOpCounts({"sfu_exp2": 1, "sfu_rcp": 1, "vfma_f32": 2, "valu_f32": 3,
                                      "cvt": 2 + 1 / 8}),
                       [TensorAccessSpec("Gate", "read", tec), TensorAccessSpec("Up", "read", tec),
                        TensorAccessSpec("Weights", "read", ("Tok", "Exp")),
                        TensorAccessSpec("Out", "write", ("Tok", "Col"))], reduction_axes=("Exp",))],
            block_threads_candidates=(64, 128, 256), vector_width_bytes_candidates=(16, 4, 2), **simt_precision,
        )], NumericalContract(fp32, fp32), execution_mode=stream,
    )

    q_axes, kv_axes = ("BG", "M_q", "D"), ("BG", "S_kv", "D")
    direct, staged = MovementEngine.BSM_DIRECT, MovementEngine.LDG_STS
    gqa_graphs = []
    for splits, depth, engine in ((4, 2, direct), (8, 2, direct), (4, 1, staged), (1, 2, direct)):
        gqa_graphs.append(AlgorithmicDAG(
            f"gqa_split{splits}_s{depth}_{engine.value}", "Folded-head online GQA",
            "Each KV group shares 32-token panels across five query heads.",
            [AxisSpec("BG", 20, AxisRole.BATCH, (1,)), AxisSpec("M_q", 5, par, (5,)),
             AxisSpec("D", 128, par, (128,)), AxisSpec("S_kv", 3584, red, (32,))],
            [StageNode("attn_main", "Online QK, softmax and PV", StageKind.MMA_LOOP, ("BG", "M_q", "D", "S_kv"),
                       StageOpCounts({"mma_auto": 4, "sfu_exp2": 1 / 128, "valu_f32": 4 / 128,
                                      "cvt": 1 / 128, "vfma_f32": 2 / 32},
                                     tile_rescaling_unit="sfu_exp2", tile_rescaling_axis="S_kv",
                                     tile_rescaling_ops_per_step=1 / 128),
                       [TensorAccessSpec("Q", "read", q_axes), TensorAccessSpec("K", "read", kv_axes, can_stage_in_smem=True),
                        TensorAccessSpec("V", "read", kv_axes, can_stage_in_smem=True),
                        TensorAccessSpec("O", "write", q_axes)], reduction_axes=("S_kv",))],
            block_threads_candidates=(256,), vector_width_bytes_candidates=(16,),
            split_k_candidates=(splits,), pipeline_stages_candidates=(depth,), movement_candidates=(engine,),
            wait_policy_candidates=(WaitPolicy.DEFERRED if depth == 2 else WaitPolicy.IMMEDIATE,),
            reduction_candidates=(ReductionPolicy.SPLIT_K_DETERMINISTIC if splits > 1 else ReductionPolicy.WAVE_SHUFFLE,),
            swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,), mul_dtype_candidates=(bf16,), acc_dtype_candidates=(fp32,),
        ))
    gqa = KernelSpec(
        "ex_r6_op6_gqa_5to1_kv3584", "5:1 GQA decode, 3584 KV tokens", llm, Difficulty.COMPLEX,
        "b5_hq20_hkv4_sq1_skv3584_d128_bf16", "Scaled dot-product attention with five queries per KV head.",
        [dense("Q", (5, 20, 1, 128), bf16), dense("K", (5, 4, 3584, 128), bf16),
         dense("V", (5, 4, 3584, 128), bf16), dense("O", (5, 20, 1, 128), bf16, "output")],
        gqa_graphs, NumericalContract(bf16, fp32), execution_mode=stream,
    )
    return [rms, logsoftmax, dit, bag, moe, gqa]


def select_schedules(op_num, report):
    """Keep the blind winner and choose controls before collecting device timings."""
    from perf_modeler.schemas.types import MovementEngine, ResidencePolicy

    opt = report.optimal_strategy
    winner = opt.strategy
    ranked = report.top_k_equivalent_cluster

    def first(predicate):
        return next(e for e in ranked if predicate(e.strategy))

    if op_num == 1:
        # Pair the reread variant with its exact retain counterpart when possible.
        # Keep the best model-ranked retain with a different packet width or CTA size.
        retain = ResidencePolicy.REGISTER_RETAIN
        reread = first(lambda p: p.residence_dict()["mid_row"] == ResidencePolicy.REREAD_SOURCE)
        matched = first(lambda p: p.residence_dict()["mid_row"] == retain
                        and (p.vector_width_bytes, p.block_threads) == (16, 256))
        different = first(lambda p: p.residence_dict()["mid_row"] == retain
                          and (p.vector_width_bytes, p.block_threads) != (16, 256))
        if winner.residence_dict()["mid_row"] != retain:
            return [opt, matched, different]
        other = different if (winner.vector_width_bytes, winner.block_threads) == (16, 256) else matched
        return [opt, reread, other]

    if op_num in (2, 4):
        edge = "pooled" if op_num == 4 else "mid_row"
        second = ResidencePolicy.MATERIALIZE_GLOBAL if op_num == 4 else ResidencePolicy.REREAD_SOURCE
        families = ((16, ResidencePolicy.REGISTER_RETAIN), (16, second), (4, ResidencePolicy.REGISTER_RETAIN))

        def family(p):
            return p.vector_width_bytes, p.residence_dict()[edge]

        return [opt] + [first(lambda p: family(p) == target) for target in families if family(winner) != target]

    if op_num in (3, 5):
        # Change temporal reuse (DiT) or the CTA's output stripe (MoE) and packet
        # width independently whenever the blind winner uses a control width.
        axis = "T" if op_num == 3 else "Col"
        tile, width = winner.tile_dict()[axis], winner.vector_width_bytes
        if op_num == 3:
            control_tile = 24 if tile == 1 else 1
        else:
            control_tile = 512 if tile == 1024 else 1024
        control_width = 4 if width == 16 else 16

        def control(axis_tile, packet):
            return first(lambda p: p.block_threads == winner.block_threads and p.vector_width_bytes == packet
                         and p.tile_dict() == {**winner.tile_dict(), axis: axis_tile})

        return [opt, control(tile, control_width), control(control_tile, 4 if width == 2 else width)]

    direct, staged = MovementEngine.BSM_DIRECT, MovementEngine.LDG_STS
    if winner.movement_engine == staged:
        other_pipeline = first(lambda p: p.movement_engine == direct and p.split_k == winner.split_k)
    else:
        other_pipeline = first(lambda p: p.movement_engine == staged)
    other_split = first(lambda p: p.movement_engine == direct and p.split_k != winner.split_k)
    return [opt, other_pipeline, other_split]


def launch_geometry(op_num, point):
    """CTA coverage implied by the MACA indexing and its fixed reductions."""
    tile = point.tile_dict()
    if op_num == 1:
        return [(640, point.block_threads)]
    if op_num == 2:
        return [(512, point.block_threads)]
    if op_num == 3:
        return [(16 * (24 // tile["T"]) * (2048 // tile["C"]), point.block_threads)]
    if op_num == 4:
        launches = 2 if point.residence_dict()["pooled"].value == "materialize_global" else 1
        return [(896, 64)] * launches
    if op_num == 5:
        return [(512 * (1024 // tile["Col"]), point.block_threads)]
    return [(20 * point.split_k, 256)] + ([(100, 64)] if point.split_k > 1 else [])


def build_plan():
    sys.path.insert(0, str(ROOT))
    from perf_modeler.core.engine import PerfModelingPlatform
    from perf_modeler.schemas.profile_schema import HardwareProfile

    profile = HardwareProfile.load_json(str(PROFILE_PATH))
    platform = PerfModelingPlatform(profile, top_k_limit=sys.maxsize)
    dispatch_us = profile.quota.launch_overhead_device_us
    cases = []
    for op_num, spec in enumerate(explicit_specs(), 1):
        report = platform.evaluate_kernel(spec)
        spec_file = OUT / "kernel_specs" / f"{spec.op_id}.json"
        write_json(spec_file, spec.to_dict())
        # Compare against the FP64 oracle rounded once to the output dtype.
        # GQA also rounds panel probabilities to BF16 before the PV MMA.
        if op_num == 2:
            tol = {"atol": 3e-6, "rtol": 0.009}
        elif op_num == 6:
            tol = {"atol": 2.5e-4, "rtol": 0.016}
        elif op_num == 3:
            tol = {"atol": 1e-5, "rtol": 0.0012}
        else:
            tol = {"atol": 2e-6, "rtol": 0.009}
        records = []
        for index, estimate in enumerate(select_schedules(op_num, report)):
            key = ("strategy_opt", "strategy_alt1", "strategy_alt2")[index]
            point = estimate.strategy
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
                heads = math.prod(spec.tensor_map()["O"].shape[:-1])
                launches.append({"stage_id": "combine", "grid_blocks": heads, "block_threads": profile.quota.wave_size})
            geometry = [(s["grid_blocks"], s["block_threads"]) for s in launches]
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
                "plan_geometry_matches_source": geometry == launch_geometry(op_num, point),
                "shared_mem_bytes": occ.shared_mem_bytes_per_block, "live_registers": occ.live_registers_per_thread,
                "blocks_per_cu": occ.blocks_per_cu_residency,
                "predicted_body_us": round(estimate.predicted_latency_us - len(launches) * dispatch_us, 3),
                "predicted_stream_us": round(estimate.predicted_latency_us, 3),
                "naive_lb_us": round(estimate.naive_lower_bound_us, 3),
                "modeled_hbm_bytes": round(sum(s.hbm_bytes for s in stages), 1), "stages": [asdict(s) for s in stages],
            })

        print(f"[Plan R6] {spec.op_id} ({report.valid_candidates_evaluated} valid): "
              + " | ".join(f"{c['key']}={c['predicted_stream_us']}us stream "
                           f"({', '.join(str(s['grid_blocks']) + 'x' + str(s['block_threads']) for s in c['launches'])})"
                           for c in records), flush=True)
        cases.append({
            "op_num": op_num, "op_id": spec.op_id, "name": spec.name, "domain": spec.domain.value,
            "difficulty": spec.difficulty.value, "config_id": spec.config_id, "description": spec.description,
            "kernel_spec_file": str(spec_file.relative_to(ROOT)),
            "kernel_spec_sha256": hashlib.sha256(spec_file.read_bytes()).hexdigest(),
            "valid_candidates_evaluated": report.valid_candidates_evaluated,
            "pruned_candidates_count": report.pruned_candidates_count,
            "best_predicted_stream_us_by_dag": {k: round(v, 3) for k, v in report.best_per_dag_comparison.items()},
            "unfused_reference_stream_us": report.unfused_reference_latency_us, "tolerances": tol, "candidates": records,
        })
    selected = [c for case in cases for c in case["candidates"]]
    write_json(OUT / "plan_r6.json", {
        "suite_id": "explicit_dag_round6", "profile_id": profile.profile_id,
        "launch_overhead_device_us": dispatch_us, "created_utc": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "operators": len(cases), "valid_candidates_evaluated": sum(c["valid_candidates_evaluated"] for c in cases),
            "selected_schedules": len(selected),
            "model_geometry_matches_source": sum(c["plan_geometry_matches_source"] for c in selected),
            "optimal_predicted_stream_us": {c["op_id"]: c["candidates"][0]["predicted_stream_us"] for c in cases},
            "device_verification": "Pending eval: rounded FP64 outputs and per-invocation Kineto geometry_exact_match.",
        }, "cases": cases,
    })


def compile_maca():
    gcc_major = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    cmd = [
        "mxcc", f"-gcc-version={gcc_major}", "-x", "maca", "-offload-arch=xcore1002",
        "-O3", "-std=c++17", "-ffp-contract=off", "-fPIC", "-shared",
        "c550_explicit_dag_r6.cu", "-lmcruntime", "-o", "libex_dag_r6.so",
    ]
    subprocess.run(cmd, check=True)


class LaunchPlan(ctypes.Structure):
    # Field order is the C ABI shared with ex_r6_launch.
    _fields_ = [(name, ctypes.c_int) for name in (
        "grid", "threads", "tile_m", "tile_n", "tile_k", "stages", "split_k",
        "vec_bytes", "use_bsm", "residence", "group_m", "deferred", "second_grid",
        "second_threads", "panels_per_wait", "accumulation", "segment_panels", "operand_bytes",
        "second_vec_bytes",
    )]


def launch_plan(op_num, cand):
    axes = {
        1: ("Rows", "Cols"), 2: ("Rows", "Cols"), 3: ("B", "T", "C"),
        4: ("Q", "D", "L"), 5: ("Tok", "Col", "Exp"), 6: ("M_q", "S_kv", "D"),
    }[op_num]
    first, *following = cand["launches"]
    tiles = [first["tile_sizes"][axis] for axis in axes]
    tiles.extend([1] * (3 - len(tiles)))
    residence = 0
    if op_num in (1, 2, 4):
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
        x, residual = rand(640, 3072), rand(640, 3072)
        scale, gamma = rand(3072), rand(3072) * 0.2 + 1.0

        def eager():
            h = residual.float() + scale.float() * x.float()
            return F.rms_norm(h, (3072,), gamma.float(), eps=1e-6).to(bf16)

        h = residual.double() + scale.double() * x.double()
        ref = h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + 1e-6) * gamma.double()
        inputs = x, residual, scale, gamma
        name, dtype = "Out", bf16

    elif op_num == 2:
        logits = rand(512, 3584) * 3.0
        inv_temp = ctypes.c_float(1.42857143).value

        def eager():
            return F.log_softmax(logits.float() * inv_temp, dim=-1).to(bf16)

        z = logits.double() * inv_temp
        ref = z - torch.logsumexp(z, dim=-1, keepdim=True)
        inputs = (logits,)
        name, dtype = "Out", bf16

    elif op_num == 3:
        x, res = rand(16, 24, 2048, dtype=fp16), rand(16, 24, 2048, dtype=fp16)
        bias_gate = rand(16, 2, 2048, dtype=fp16)

        def eager():
            bias, gate = bias_gate.float().split(1, dim=1)
            return (res.float() + gate * F.gelu(x.float() + bias, approximate="tanh")).to(fp16)

        bias, gate = bias_gate.double().split(1, dim=1)
        h = x.double() + bias
        gelu = 0.5 * h * (1.0 + (math.sqrt(2.0 / math.pi) * (h + 0.044715 * h.pow(3))).tanh())
        ref = res.double() + gate * gelu
        inputs = x, res, bias_gate
        name, dtype = "Out", fp16

    elif op_num == 4:
        table = rand(65536, 192)
        indices = torch.randint(65536, (896, 16), dtype=torch.int32, device=device)
        gamma = rand(192) * 0.2 + 1.0

        def eager():
            pooled = table[indices.long()].float().sum(dim=1)
            return F.rms_norm(F.silu(pooled), (192,), gamma.float(), eps=1e-6).to(bf16)

        pooled = table[indices.long()].double().sum(dim=1)
        h = pooled * pooled.sigmoid()
        ref = h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + 1e-6) * gamma.double()
        inputs = table, indices, gamma
        workspace = torch.empty((896, 192), device=device, dtype=fp32)
        name, dtype = "Out", bf16

    elif op_num == 5:
        gate, up = rand(512, 8, 1024), rand(512, 8, 1024)
        weights = rand(512, 8, dtype=fp32).softmax(dim=1)

        def eager():
            terms = (weights.unsqueeze(-1) * F.silu(gate.float())) * up.float()
            return terms.sum(dim=1).to(bf16)

        gd = gate.double()
        ref = (weights.double().unsqueeze(-1) * (gd * gd.sigmoid()) * up.double()).sum(dim=1)
        inputs = gate, up, weights
        name, dtype = "Out", bf16

    elif op_num == 6:
        q = rand(5, 20, 1, 128) * 0.5
        k, v = rand(5, 4, 3584, 128) * 0.5, rand(5, 4, 3584, 128) * 0.5

        def eager():
            return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

        def compile_target():
            return torch.ops.aten.scaled_dot_product_attention.default(q, k, v, enable_gqa=True)

        qd = q.double().reshape(20, 5, 128)
        kd, vd = (t.double().reshape(20, 3584, 128) for t in (k, v))
        prob = torch.softmax((qd @ kd.transpose(1, 2)) / math.sqrt(128), dim=-1)
        ref = (prob @ vd).reshape_as(q)
        inputs = q, k, v
        # One numerator vector, maximum and denominator per query head and split.
        workspace = torch.empty(100 * 8 * 130, device=device, dtype=fp32)
        name, dtype = "O", bf16
    else:
        raise ValueError(op_num)

    out = torch.empty(ref.shape, dtype=dtype, device=device)
    return inputs, {name: out}, workspace, {name: ref.to(dtype).float()}, eager, compile_target or eager


def run_container_benchmarks():
    import torch
    from probe_trace_utils import profile as kineto_profile, representative

    plan = json.loads(Path("plan_r6.json").read_bytes())
    lib = ctypes.CDLL(str(Path("libex_dag_r6.so").resolve()))
    lib.ex_r6_launch.argtypes = [ctypes.c_int, ctypes.POINTER(LaunchPlan)] + [ctypes.c_void_p] * 8
    lib.ex_r6_launch.restype = ctypes.c_int
    torch.manual_seed(2031)
    torch.cuda.manual_seed_all(2031)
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
        operands = [ptr(t) for t in inputs] + [None] * (5 - len(inputs))
        args = (*operands, ptr(workspace), ptr(out), stream)
        compiled = torch.compile(compile_target, fullgraph=True, backend="inductor")
        callables, checks, expected_geom = {}, {}, {}

        for cand in case["candidates"]:
            key = cand["key"]
            fields = launch_plan(op_num, cand)

            def runner(params=fields, args=args, op=op_num, returned=out):
                rc = lib.ex_r6_launch(op, ctypes.byref(params), *args)
                if rc:
                    raise RuntimeError(f"ex_r6_launch failed for op {op} (status {rc})")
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
            f"[C550 R6] {op_id}: "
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
        "suite_id": "explicit_dag_round6",
        "profile_id": plan["profile_id"],
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "device_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "physical_gpu": os.environ.get("EX_DAG_GPU"),
        "physical_pci": os.environ.get("EX_DAG_PCI"),
        "rows": results_rows,
    }
    write_json(Path("device_results_r6.json"), meta)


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
         "sh", "-ec", 'export PATH="/opt/conda/bin:$PATH"; /opt/conda/bin/python3 -B c550_explicit_dag_r6.py _compile'],
        check=True,
    )
    print("Compiled libex_dag_r6.so for xcore1002", flush=True)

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
        'export PATH="/opt/conda/bin:$PATH"; exec /opt/conda/bin/python3 -B c550_explicit_dag_r6.py _bench',
    ]
    subprocess.run(cmd, check=True)


def evaluate_remote():
    import base64
    import gzip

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
    plan_file = OUT / "plan_r6.json"

    script_path = Path(__file__).resolve()
    cu_path = script_path.with_suffix(".cu")
    host_stage = shlex.quote(HOST_STAGE)
    host_owned = False
    container_owned = False
    try:
        host(f"mkdir -m 700 {host_stage}")
        host_owned = True
        host(container_cmd(f"mkdir -m 700 {CONTAINER_STAGE}"))
        container_owned = True
        host(container_cmd(f"mkdir {CONTAINER_STAGE}/home {CONTAINER_STAGE}/tmp {CONTAINER_STAGE}/cache"))

        probe = ROOT / "scripts/probe_trace_utils.py"
        files = {path.name: path.read_text(encoding="utf-8") for path in (
            script_path, cu_path, plan_file, ROOT / "perf_modeler/c550_harness/operator_trace.py",
        )}
        files[probe.name] = probe.read_text(encoding="utf-8").replace(
            "from perf_modeler.c550_harness.operator_trace import", "from operator_trace import",
        )
        raw = json.dumps(files, ensure_ascii=False).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            packet = Path(tmp) / "suite_r6.b64"
            packet.write_bytes(base64.b64encode(gzip.compress(raw)))
            fleet("put", HOST_STAGE, packet)
        unpack = """import base64, gzip, hashlib, json, sys
from pathlib import Path
packet = Path(sys.argv[1])
raw = gzip.decompress(base64.b64decode(packet.read_bytes(), validate=True))
if hashlib.sha256(raw).hexdigest() != sys.argv[2]:
    raise ValueError("SHA256 mismatch on uploaded Round 6 suite")
for name, contents in json.loads(raw).items():
    Path(name).write_text(contents, encoding="utf-8")
packet.unlink()
"""
        host(f"cd {host_stage} && " + shlex.join(["python3", "-c", unpack, packet.name, digest]))

        host(f"docker cp {host_stage}/. {CONTAINER}:{CONTAINER_STAGE}/")
        out_log = host(f"cd {host_stage} && PYTHONDONTWRITEBYTECODE=1 python3 -B {script_path.name} _node", timeout=1800)
        print(out_log, flush=True)

        host(f"docker cp {CONTAINER}:{CONTAINER_STAGE}/device_results_r6.json {host_stage}/device_results_r6.json")
        encode = (
            "import base64,gzip,hashlib,pathlib,sys; raw=pathlib.Path(sys.argv[1]).read_bytes(); "
            "print('B64_START:' + hashlib.sha256(raw).hexdigest() + ':' + "
            "base64.b64encode(gzip.compress(raw)).decode() + ':B64_END')"
        )
        b64_out = host(shlex.join(["python3", "-c", encode, HOST_STAGE + "/device_results_r6.json"]))
        m = re.search(r"B64_START:([0-9a-f]{64}):([A-Za-z0-9+/=]+):B64_END", b64_out)
        if not m:
            raise RuntimeError(f"Failed to retrieve compressed JSON payload: {b64_out[:400]}")
        raw_json = gzip.decompress(base64.b64decode(m.group(2), validate=True))
        if hashlib.sha256(raw_json).hexdigest() != m.group(1):
            raise RuntimeError("SHA256 mismatch on downloaded device_results_r6.json")
        (OUT / "results_r6.json").write_bytes(raw_json)
    finally:
        if container_owned:
            try:
                host(container_cmd(f"rm -rf -- {CONTAINER_STAGE}"))
            except Exception as exc:
                print(f"Warning cleaning container stage: {exc}", flush=True)
        if host_owned:
            try:
                host(f"rm -rf -- {host_stage}")
            except Exception as exc:
                print(f"Warning cleaning host stage: {exc}", flush=True)

    print(f"Saved Round 6 results to {OUT / 'results_r6.json'}", flush=True)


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
