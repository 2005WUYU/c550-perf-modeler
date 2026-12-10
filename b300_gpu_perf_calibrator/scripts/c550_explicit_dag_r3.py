"""Round 3 single-operator explicit DAG benchmark on MetaX C550.

Plan six operators locally, then measure the selected MACA schedules and the
PyTorch eager and Inductor implementations with the same device inputs.
"""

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
OUT = ROOT / "build/explicit_dag_rounds/round3"
PROFILE_PATH = ROOT / "profiles/c550_operator_profile.json"

CONTAINER = "c550-probe-qwen-vllm-020"
HOST_STAGE = os.environ.get("C550_STAGE_ROOT", "/tmp") + "/tmp_ex_dag_r3"
CONTAINER_STAGE = "/tmp/tmp_ex_dag_r3"


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def contiguous(tensor):
    strides = tuple(math.prod(tensor.shape[i + 1:]) for i in range(len(tensor.shape)))
    return replace(tensor, physical_strides=strides, alignment_bytes=128)


def build_explicit_specs_and_candidates():
    sys.path.insert(0, str(ROOT))
    from perf_modeler.catalog.templates import (
        make_attention_spec, make_gemm_or_quant_gemm_spec, make_norm_or_softmax_spec,
    )
    from perf_modeler.core.engine import PerfModelingPlatform
    from perf_modeler.schemas.kernel_schema import (
        AlgorithmicDAG, AxisSpec, KernelSpec, NumericalContract, StageNode,
        StageOpCounts, StrategyPoint, TensorAccessSpec, TensorContract,
    )
    from perf_modeler.schemas.profile_schema import HardwareProfile
    from perf_modeler.schemas.types import (
        AxisRole, Difficulty, Domain, DType, ExecutionMode, MovementEngine,
        ReductionPolicy, ResidencePolicy, StageKind, SwizzleMode, WaitPolicy, WaveRoleMode,
    )

    profile = HardwareProfile.load_json(str(PROFILE_PATH))
    plat = PerfModelingPlatform(profile)
    stream = ExecutionMode.STREAM_AMORTIZED
    llm = Domain.LLM_INFERENCE
    bf16, fp32 = DType.BF16, DType.FP32
    wave = ReductionPolicy.WAVE_SHUFFLE
    retain = ResidencePolicy.REGISTER_RETAIN
    reread = ResidencePolicy.REREAD_SOURCE
    materialize = ResidencePolicy.MATERIALIZE_GLOBAL

    def distinct_controls(winner, *controls):
        # A control can itself win the blind search. Keep two different physical
        # schedules in that case, in the original control preference order.
        selected, seen = [], set()
        for point in (winner, *controls):
            schedule = (point.tile_sizes, point.vector_width_bytes, point.block_threads, point.edge_residences)
            if schedule not in seen:
                seen.add(schedule)
                selected.append(point)
            if len(selected) == 3:
                break
        return selected

    n = 320 * 4096
    names = ("Up", "Gate", "Res", "Out")
    swiglu = AlgorithmicDAG(
        "swiglu_residual", "SwiGLU with residual", "Contiguous vector packs per CTA",
        [AxisSpec("N", n, AxisRole.PARALLEL, (1024, 2048, 4096))],
        [StageNode(
            "swiglu", "SiLU(Gate) * Up + Res", StageKind.SIMT_LOOP, ("N",),
            StageOpCounts(per_iter_ops={
                "vfma_f32": 2.0, "valu_f32": 1.0, "sfu_exp2": 1.0, "sfu_rcp": 1.0, "cvt": 4.0,
            }),
            [TensorAccessSpec(name, "write" if name == "Out" else "read", ("N",)) for name in names],
        )],
        block_threads_candidates=(128, 256, 512), vector_width_bytes_candidates=(16, 4, 2),
    )
    spec1 = KernelSpec(
        "ex_r3_op1_swiglu_res", "SwiGLU + residual [320, 4096] BF16", llm,
        Difficulty.SIMPLE, "320x4096_bf16", "Out = silu(Gate) * Up + Res",
        [contiguous(TensorContract(name, (n,), bf16, role="output" if name == "Out" else "input"))
         for name in names], [swiglu], numerical_contract=NumericalContract(bf16, fp32), execution_mode=stream,
    )
    rep1 = plat.evaluate_kernel(spec1)
    opt1 = rep1.optimal_strategy.strategy
    controls1 = [
        StrategyPoint(swiglu.dag_id, (("N", 1024),), threads,
                      vector_width_bytes=width, mul_dtype=bf16, acc_dtype=fp32)
        for width, threads in ((4, 256), (2, 512), (16, 128))
    ]
    cands1 = distinct_controls(opt1, *controls1)

    def row_ctas(base, allowed):
        dag, = base.candidate_dags
        edge, = dag.edges
        return replace(
            dag, axes=[replace(a, tile_candidates=(1,)) if a.name == "Rows" else a for a in dag.axes],
            edges=[replace(edge, allowed_residences=allowed)], reduction_candidates=(wave,), split_k_candidates=(1,),
        )

    def row_control(dag, policy, width):
        return StrategyPoint(dag.dag_id, tuple((a.name, a.tile_candidates[0]) for a in dag.axes),
                             256, edge_residences=(("mid_row", policy),), vector_width_bytes=width,
                             mul_dtype=dag.edges[0].elem_dtype, acc_dtype=fp32)

    base2 = make_norm_or_softmax_spec(
        op_id="ex_r3_op2_res_rmsnorm_dual", name="Residual + RMSNorm, dual output [512, 3584] BF16",
        domain=llm, difficulty=Difficulty.MEDIUM, config_id="512x3584_bf16",
        description="ResOut = BF16(X + Residual); Out = RMSNorm(ResOut, eps=1e-6) * Gamma",
        rows=512, cols=3584, dtype=bf16, has_residual=True,
    )
    dag2 = row_ctas(base2, (retain, reread, materialize))
    stats, norm = dag2.stages
    # The returned BF16 residual is also the producer's materialized edge.
    residual_store, = (a for a in norm.accesses if a.tensor_name == "ResOut")
    dag2 = replace(dag2, stages=[
        replace(stats, accesses=[*stats.accesses, residual_store], reduction_axes=("Cols",)),
        replace(norm, accesses=[a for a in norm.accesses if a != residual_store]),
    ])
    spec2 = replace(base2, tensors=list(map(contiguous, base2.tensors)), candidate_dags=[dag2],
                    tags={"materialized_edge_stores": {"mid_row": "ResOut"}}, execution_mode=stream)
    rep2 = plat.evaluate_kernel(spec2)
    row_apply = row_control(dag2, materialize, 16)
    # The independent apply kernel assigns a full row to its CTA and
    # broadcasts that row's inverse RMS while processing the BF16 packs.
    row_apply = replace(row_apply, stage_tile_sizes=(("apply_norm", row_apply.tile_sizes),))
    cands2 = distinct_controls(rep2.optimal_strategy.strategy, row_control(dag2, reread, 16),
                               row_apply, row_control(dag2, retain, 16))

    base3 = make_norm_or_softmax_spec(
        op_id="ex_r3_op3_wide_ln_silu", name="LayerNorm + SiLU [160, 6144] FP32",
        domain=llm, difficulty=Difficulty.MEDIUM, config_id="160x6144_fp32",
        description="SiLU((X - mean) * rsqrt(variance + 1e-5) * Gamma + Beta)",
        rows=160, cols=6144, dtype=fp32, two_stats=True, has_beta=True,
        epilogue_ops={"valu_f32": 2.0, "sfu_exp2": 1.0, "sfu_rcp": 1.0, "vfma_f32": 1.0},
    )
    dag3 = row_ctas(base3, (retain, reread))
    spec3 = replace(base3, tensors=list(map(contiguous, base3.tensors)), candidate_dags=[dag3], execution_mode=stream)
    rep3 = plat.evaluate_kernel(spec3)
    cands3 = distinct_controls(rep3.optimal_strategy.strategy, row_control(dag3, reread, 16),
                               row_control(dag3, reread, 4), row_control(dag3, retain, 16))

    # 16B packs cover either one full output row or one third of a row.
    # The 4B control covers a full row. Rank all three pairings in one search.
    bag = AlgorithmicDAG(
        "weighted_bag_vec16", "Weighted bag sum", "Gather a table row for each weighted bag entry",
        [AxisSpec("Q", 512, AxisRole.PARALLEL, (1,)), AxisSpec("D", 192, AxisRole.PARALLEL, (64, 192)),
         AxisSpec("L", 24, AxisRole.REDUCTION, (24,))],
        [StageNode(
            "weighted_bag", "Weighted sum over L", StageKind.GATHER_SCATTER, ("Q", "L", "D"),
            StageOpCounts(per_iter_ops={"vfma_f32": 2.0, "cvt": 1.0 + 1.0 / 24}),
            [TensorAccessSpec("Indices", "read", ("Q", "L"), 4),
             TensorAccessSpec("Weights", "read", ("Q", "L"), 4),
             TensorAccessSpec("Table", "read", ("Q", "L", "D"), 2, is_indirect_gather=True),
             TensorAccessSpec("Out", "write", ("Q", "D"), 2)], reduction_axes=("L",),
        )], block_threads_candidates=(128, 256), vector_width_bytes_candidates=(16,),
        mul_dtype_candidates=(fp32,),
    )
    bag4 = replace(bag, dag_id="weighted_bag_vec4", vector_width_bytes_candidates=(4,),
                   axes=[replace(a, tile_candidates=(192,)) if a.name == "D" else a for a in bag.axes])
    spec4 = KernelSpec(
        "ex_r3_op4_weighted_emb_bag", "Weighted EmbeddingBag [512, 24, 192] BF16",
        Domain.SEARCH_REC, Difficulty.MEDIUM, "q512_l24_d192_t49152",
        "Pool 24 weighted BF16 embeddings from a 49152-row table into each BF16 output row",
        list(map(contiguous, [
            TensorContract("Table", (49152, 192), bf16, role="weight"),
            TensorContract("Indices", (512, 24), DType.INT32), TensorContract("Weights", (512, 24), fp32),
            TensorContract("Out", (512, 192), bf16, role="output"),
        ])), [bag, bag4], numerical_contract=NumericalContract(fp32, fp32), execution_mode=stream,
    )
    rep4 = plat.evaluate_kernel(spec4)
    opt4 = rep4.optimal_strategy.strategy
    cands4 = [opt4]
    for width, d in ((16, 192), (16, 64), (4, 192)):
        if (width, d) != (opt4.vector_width_bytes, opt4.tile_dict()["D"]):
            cands4.append(replace(opt4, dag_id=(bag if width == 16 else bag4).dag_id,
                                  tile_sizes=(("Q", 1), ("D", d), ("L", 24)), vector_width_bytes=width))

    base5 = make_gemm_or_quant_gemm_spec(
        op_id="ex_r3_op5_asym_gemm", name="Asymmetric BF16 GEMM [512, 3072, 1536]",
        domain=llm, difficulty=Difficulty.MEDIUM, config_id="m512_n3072_k1536_bf16",
        description="C = A @ B.T with contiguous row-major A, B and C and FP32 MMA accumulation",
        m=512, n=3072, k=1536, act_dtype=bf16,
    )
    dag5, = base5.candidate_dags
    mm, = dag5.stages
    dag5 = replace(
        dag5, axes=[replace(a, tile_candidates=tiles) for a, tiles in
                    zip(dag5.axes, ((64, 128), (64, 128, 256), (32, 64)))],
        stages=[replace(mm, accesses=[replace(a, indexed_axes=("N", "K")) if a.tensor_name == "B" else a
                                      for a in mm.accesses])], wave_role_candidates=(WaveRoleMode.SAME_WAVE,),
        reduction_candidates=(wave,), split_k_candidates=(1,), mul_dtype_candidates=(bf16,),
    )
    spec5 = replace(base5, tensors=[contiguous(replace(t, shape=(3072, 1536)) if t.name == "B" else t)
                                    for t in base5.tensors], candidate_dags=[dag5], execution_mode=stream)
    rep5 = plat.evaluate_kernel(spec5)
    opt5 = rep5.optimal_strategy.strategy
    bsm, ldg = MovementEngine.BSM_DIRECT, MovementEngine.LDG_STS

    def gemm_control(side, tk, threads, stages, engine, group):
        return StrategyPoint(
            dag5.dag_id, (("M", side), ("N", side), ("K", tk)), threads,
            group_m=group, pipeline_stages=stages, movement_engine=engine, vector_width_bytes=16,
            wait_policy=WaitPolicy.DEFERRED if stages == 2 else WaitPolicy.IMMEDIATE,
            swizzle_mode=SwizzleMode.GLOBAL_SRC_XOR, mul_dtype=bf16, acc_dtype=fp32,
        )

    # Compare a deep BSM pipeline to the small single-buffer tile.
    # Substitute the 32-deep LDG pipeline if the winner already uses either control.
    deep = gemm_control(128, 64, 512, 2, bsm, 8)
    small = gemm_control(64, 32, 128, 1, ldg, 1)
    pipelined = gemm_control(128, 32, 512, 2, ldg, 8)

    def gemm_family(point):
        return (point.tile_sizes, point.pipeline_stages, point.movement_engine)

    cands5 = [opt5] + [p for p in (deep, small, pipelined) if gemm_family(p) != gemm_family(opt5)][:2]

    base6 = make_attention_spec(
        op_id="ex_r3_op6_gqa_7to1_kv2048", name="7:1 GQA decode, 2048 KV tokens",
        domain=llm, difficulty=Difficulty.COMPLEX, config_id="b4_hq28_hkv4_skv2048_d128_bf16",
        description="One query token and seven query heads per KV head; online QK-softmax-PV",
        batch=4, h_q=28, h_kv=4, s_q=1, s_kv=2048, head_dim=128, q_dtype=bf16,
    )
    dag6, = base6.candidate_dags
    dag6 = replace(
        dag6, axes=[replace(a, tile_candidates={"M_q": (7,), "S_kv": (32,)}.get(a.name, a.tile_candidates))
                    for a in dag6.axes], wave_role_candidates=(WaveRoleMode.SAME_WAVE,),
        block_threads_candidates=(256,), vector_width_bytes_candidates=(16,),
    )
    # Hold CTA geometry fixed and rank only the three split/pipeline pairings.
    gqa_dags = [
        replace(
            dag6, dag_id=f"{dag6.dag_id}_split{split}_s{stages}_{engine.value}",
            split_k_candidates=(split,), pipeline_stages_candidates=(stages,), movement_candidates=(engine,),
            wait_policy_candidates=(WaitPolicy.IMMEDIATE if stages == 1 else WaitPolicy.DEFERRED,),
            reduction_candidates=(wave if split == 1 else ReductionPolicy.SPLIT_K_DETERMINISTIC,),
            is_framework_baseline=(split == 1),
        )
        for split, stages, engine in ((8, 1, ldg), (8, 2, bsm), (1, 2, bsm))
    ]
    spec6 = replace(
        base6, tensors=[contiguous(replace(t, shape=(4, 28, 1, 128) if t.name in ("Q", "O")
                                           else (4, 4, 2048, 128))) for t in base6.tensors],
        candidate_dags=gqa_dags, execution_mode=stream,
    )
    rep6 = plat.evaluate_kernel(spec6)
    opt6 = rep6.optimal_strategy.strategy
    cands6 = [opt6] + [rep6.best_per_dag_points[d.dag_id] for d in gqa_dags if d.dag_id != opt6.dag_id]

    return profile, [
        (1, spec1, rep1, cands1, {"atol": 2e-3, "rtol": 1.6e-2}),
        (2, spec2, rep2, cands2, {"atol": 2e-3, "rtol": 1.6e-2}),
        (3, spec3, rep3, cands3, {"atol": 1e-5, "rtol": 1e-4}),
        (4, spec4, rep4, cands4, {"atol": 2e-3, "rtol": 1.6e-2}),
        (5, spec5, rep5, cands5, {"atol": 1.6e-2, "rtol": 1.6e-2}),
        (6, spec6, rep6, cands6, {"atol": 2e-3, "rtol": 1.6e-2}),
    ]


def build_plan():
    sys.path.insert(0, str(ROOT))
    from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
    from perf_modeler.core.cost_estimator import evaluate_strategy_cost

    profile, entries = build_explicit_specs_and_candidates()
    dispatch_us = profile.quota.launch_overhead_device_us
    cases = []
    for op_num, spec, report, candidates, tol in entries:
        spec_file = OUT / "kernel_specs" / f"{spec.op_id}.json"
        write_json(spec_file, spec.to_dict())
        dags = {dag.dag_id: dag for dag in spec.candidate_dags}
        records = []
        for index, point in enumerate(candidates):
            key = ("strategy_opt", "strategy_alt1", "strategy_alt2")[index]
            dag = dags[point.dag_id]
            if index == 0:
                estimate = report.optimal_strategy
                occ = estimate.occupancy
                total, lower, stages = estimate.predicted_latency_us, estimate.naive_lower_bound_us, estimate.stage_breakdowns
            else:
                ok, code, detail, occ = check_constraints_and_occupancy(
                    spec=spec, dag=dag, strategy=point, profile=profile,
                )
                if not ok:
                    raise ValueError(f"{spec.op_id} {key}: {code} {detail}")
                total, lower, stages = evaluate_strategy_cost(
                    spec=spec, dag=dag, strategy=point, occ=occ, profile=profile,
                )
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

        print(f"[Plan R3] {spec.op_id} ({report.valid_candidates_evaluated} valid): "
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
    write_json(OUT / "plan_r3.json", {
        "suite_id": "explicit_dag_round3", "profile_id": profile.profile_id,
        "launch_overhead_device_us": dispatch_us, "created_utc": datetime.now(timezone.utc).isoformat(), "cases": cases,
    })


def compile_maca():
    gcc_major = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    cmd = [
        "mxcc", f"-gcc-version={gcc_major}", "-x", "maca", "-offload-arch=xcore1002",
        "-O3", "-std=c++17", "-ffp-contract=off", "-fPIC", "-shared",
        "c550_explicit_dag_r3.cu", "-lmcruntime", "-o", "libex_dag_r3.so",
    ]
    subprocess.run(cmd, check=True)


class LaunchPlan(ctypes.Structure):
    # Field order is the C ABI shared with ex_r3_launch.
    _fields_ = [(name, ctypes.c_int) for name in (
        "grid", "threads", "tile_m", "tile_n", "tile_k", "stages", "split_k",
        "vec_bytes", "use_bsm", "residence", "group_m", "deferred", "second_grid",
        "second_threads", "panels_per_wait", "accumulation", "segment_panels", "operand_bytes",
        "second_vec_bytes",
    )]


def launch_plan(op_num, cand):
    axes = {
        1: ("N",), 2: ("Rows", "Cols"), 3: ("Rows", "Cols"), 4: ("D",),
        5: ("M", "N", "K"), 6: ("M_q", "S_kv", "D"),
    }[op_num]
    first = cand["launches"][0]
    tiles = [first["tile_sizes"][axis] for axis in axes]
    tiles.extend([1] * (3 - len(tiles)))
    residence = 0
    if op_num in (2, 3):
        codes = {"register_retain": 1, "reread_source": 2, "materialize_global": 3}
        residence = codes[cand["edge_residences"]["mid_row"]]
    second_grid, second_threads, second_vec_bytes = 0, 0, 0
    if len(cand["launches"]) > 1:
        second = cand["launches"][1]
        second_grid, second_threads = second["grid_blocks"], second["block_threads"]
        second_vec_bytes = second.get("vector_width_bytes", 0)
    panels_per_wait, accumulation, segment_panels, operand_bytes = 1, 0, 0, 0
    if op_num == 5:
        loop = cand["stages"][0]["matrix_loop"]
        panels_per_wait = loop.get("producer_schedule", {}).get("panels_per_wait", 1)
        modes = {"mma_carry": 0, "k16_fp32_add": 1, "k16_kahan": 2, "cta_split_k": 3}
        accumulation = modes[cand["matrix_accumulation"]]
        segment_panels = cand["cta_k_segment_panels"]
        if accumulation == 3:
            operand_bytes = 16
        else:
            operand_bytes = {"lds64": 8, "lds128": 16}[loop["shared_operand_issue"]["selected_feed"]]
    return LaunchPlan(
        cand["grid_blocks"], cand["block_threads"], *tiles, cand["pipeline_stages"],
        cand["split_k"], first["vector_width_bytes"], cand["movement_engine"] == "bsm_direct",
        residence, cand["group_m"], cand["wait_policy"] == "deferred", second_grid, second_threads,
        panels_per_wait, accumulation, segment_panels, operand_bytes, second_vec_bytes,
    )


def benchmark_case(op_num, device="cuda"):
    import torch
    import torch.nn.functional as F

    bf16 = torch.bfloat16
    fp32 = torch.float32

    def rand(*shape, dtype=bf16):
        return torch.randn(*shape, device=device, dtype=dtype)

    def bf16_reference(x):
        return x.to(bf16).float()

    workspace = None
    compile_target = None
    if op_num == 1:
        up, gate, res = (rand(320 * 4096) for _ in range(3))

        def eager():
            return (F.silu(gate.float()) * up.float() + res.float()).to(bf16)

        inputs = (up, gate, res)
        outputs = {"Out": torch.empty_like(up)}
        refs = {"Out": bf16_reference(F.silu(gate.double()) * up.double() + res.double())}

    elif op_num == 2:
        x, residual = rand(512, 3584), rand(512, 3584)
        gamma = rand(3584) * 0.2 + 1.0

        def eager():
            res_out = x + residual
            y = F.rms_norm(res_out.float(), (3584,), gamma.float(), eps=1e-6)
            return res_out, y.to(bf16)

        inputs = (x, residual, gamma)
        outputs = {"ResOut": torch.empty_like(x), "Out": torch.empty_like(x)}
        workspace = torch.empty(512, device=device, dtype=fp32)
        res_ref = (x.double() + residual.double()).to(bf16)
        rd = res_ref.double()
        norm = rd * torch.rsqrt(rd.square().mean(dim=-1, keepdim=True) + 1e-6)
        refs = {"ResOut": res_ref.float(), "Out": bf16_reference(norm * gamma.double())}

    elif op_num == 3:
        x = rand(160, 6144, dtype=fp32)
        gamma = rand(6144, dtype=fp32) * 0.2 + 1.0
        beta = rand(6144, dtype=fp32) * 0.1

        def eager():
            return F.silu(F.layer_norm(x, (6144,), gamma, beta, eps=1e-5))

        inputs = (x, gamma, beta)
        outputs = {"Out": torch.empty_like(x)}
        xd = x.double()
        centered = xd - xd.mean(dim=-1, keepdim=True)
        norm = centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + 1e-5)
        refs = {"Out": F.silu(norm * gamma.double() + beta.double()).float()}

    elif op_num == 4:
        table = rand(49152, 192)
        indices = torch.randint(49152, (512, 24), dtype=torch.int32, device=device)
        weights = rand(512, 24, dtype=fp32)

        def eager():
            gathered = table[indices].float()
            return (gathered * weights.unsqueeze(-1)).sum(dim=1).to(bf16)

        inputs = (table, indices, weights)
        outputs = {"Out": torch.empty(512, 192, dtype=bf16, device=device)}
        rows = table.index_select(0, indices.flatten().long()).double().reshape(512, 24, 192)
        refs = {"Out": bf16_reference((rows * weights.double().unsqueeze(-1)).sum(dim=1))}

    elif op_num == 5:
        a, b = rand(512, 1536) * 0.25, rand(3072, 1536) * 0.25

        def eager():
            return F.linear(a, b)

        inputs = (a, b, None)
        outputs = {"Out": torch.empty(512, 3072, dtype=bf16, device=device)}
        refs = {"Out": bf16_reference(a.double() @ b.double().t())}

    elif op_num == 6:
        q = rand(4, 28, 1, 128) * 0.5
        k, v = rand(4, 4, 2048, 128) * 0.5, rand(4, 4, 2048, 128) * 0.5

        def eager():
            return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

        def compile_target():
            return torch.ops.aten.scaled_dot_product_attention.default(q, k, v, enable_gqa=True)

        inputs = (q, k, v)
        outputs = {"O": torch.empty_like(q)}
        workspace = torch.empty(112 * 8 * (128 + 2), device=device, dtype=fp32)
        # Each of the 16 KV groups serves seven distinct queries.
        qd = q.double().reshape(16, 7, 128)
        kd, vd = (t.double().reshape(16, 2048, 128) for t in (k, v))
        prob = torch.softmax((qd @ kd.transpose(1, 2)) / math.sqrt(128), dim=-1)
        refs = {"O": bf16_reference((prob @ vd).reshape_as(q))}
    else:
        raise ValueError(op_num)

    return inputs, outputs, workspace, refs, eager, compile_target or eager


def run_container_benchmarks():
    import torch
    from probe_trace_utils import profile as kineto_profile, representative

    plan = json.loads(Path("plan_r3.json").read_bytes())
    lib = ctypes.CDLL(str(Path("libex_dag_r3.so").resolve()))
    lib.ex_r3_launch.argtypes = [ctypes.c_int, ctypes.POINTER(LaunchPlan)] + [ctypes.c_void_p] * 7
    lib.ex_r3_launch.restype = ctypes.c_int
    torch.manual_seed(2028)
    torch.cuda.manual_seed_all(2028)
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
            allowed = 0.0 if name == "ResOut" else tol["atol"] + tol["rtol"] * ref.abs()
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
        result = tuple(outputs.values()) if op_num == 2 else next(iter(outputs.values()))
        out = outputs["O"] if op_num == 6 else outputs["Out"]
        args = (*map(ptr, inputs), ptr(outputs.get("ResOut")), ptr(workspace), ptr(out), stream)
        compiled = torch.compile(compile_target, fullgraph=True, backend="inductor")
        callables, checks, expected_geom = {}, {}, {}

        for cand in case["candidates"]:
            key = cand["key"]
            fields = launch_plan(op_num, cand)

            def runner(params=fields, args=args, op=op_num, returned=result):
                rc = lib.ex_r3_launch(op, ctypes.byref(params), *args)
                if rc:
                    raise RuntimeError(f"ex_r3_launch failed for op {op} (status {rc})")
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
            f"[C550 R3] {op_id}: "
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
        "suite_id": "explicit_dag_round3",
        "profile_id": plan["profile_id"],
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "device_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "physical_gpu": os.environ.get("EX_DAG_GPU"),
        "physical_pci": os.environ.get("EX_DAG_PCI"),
        "rows": results_rows,
    }
    write_json(Path("device_results_r3.json"), meta)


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
         "sh", "-ec", 'export PATH="/opt/conda/bin:$PATH"; /opt/conda/bin/python3 -B c550_explicit_dag_r3.py _compile'],
        check=True,
    )
    print("Compiled libex_dag_r3.so for xcore1002", flush=True)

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
        'export PATH="/opt/conda/bin:$PATH"; exec /opt/conda/bin/python3 -B c550_explicit_dag_r3.py _bench',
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
    plan_file = OUT / "plan_r3.json"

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

        host(f"docker cp {CONTAINER}:{CONTAINER_STAGE}/device_results_r3.json {HOST_STAGE}/device_results_r3.json")
        b64_out = host(
            f"python3 -c \"import base64,gzip,hashlib,pathlib; raw=pathlib.Path('{HOST_STAGE}/device_results_r3.json').read_bytes(); "
            f"print('B64_START:' + hashlib.sha256(raw).hexdigest() + ':' + base64.b64encode(gzip.compress(raw)).decode() + ':B64_END')\""
        )
        m = re.search(r"B64_START:([0-9a-f]{64}):([A-Za-z0-9+/=]+):B64_END", b64_out)
        if not m:
            raise RuntimeError(f"Failed to retrieve compressed JSON payload: {b64_out[:400]}")
        import base64
        import gzip
        raw_json = gzip.decompress(base64.b64decode(m.group(2)))
        if hashlib.sha256(raw_json).hexdigest() != m.group(1):
            raise RuntimeError("SHA256 mismatch on downloaded device_results_r3.json")
        (OUT / "results_r3.json").write_bytes(raw_json)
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

    print(f"Saved Round 3 results to {OUT / 'results_r3.json'}", flush=True)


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
