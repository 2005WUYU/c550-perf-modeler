"""Round 1 single-operator explicit AlgorithmicDAG evaluation on MetaX C550.

Strictly constructs complete explicit KernelSpec + AlgorithmicDAG objects directly
(zero reliance on perf_modeler.extractor or evaluate_source), evaluates both
PerfModelingPlatform's autonomous #1 strategy and 2 competing strategies per operator,
and measures real C550 Kineto latency against PyTorch Eager and torch.compile.
"""

import argparse
import ctypes
from dataclasses import asdict, replace
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
from statistics import median
import subprocess
import sys
import tarfile
import tempfile
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build/explicit_dag_rounds/round1"
PROFILE_PATH = ROOT / "profiles/c550_operator_profile.json"

CONTAINER = "c550-probe-qwen-vllm-020"
HOST_STAGE = os.environ.get("C550_STAGE_ROOT", "/tmp") + "/tmp_ex_dag_r1"
CONTAINER_STAGE = "/tmp/tmp_ex_dag_r1"


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def build_explicit_specs_and_candidates():
    sys.path.insert(0, str(ROOT))
    from perf_modeler.schemas.profile_schema import HardwareProfile
    from perf_modeler.schemas.types import (
        AxisRole, Difficulty, Domain, DType, ExecutionMode,
        MovementEngine, ReductionPolicy, ResidencePolicy,
        StageKind, SwizzleMode, WaitPolicy,
    )
    from perf_modeler.schemas.kernel_schema import (
        AlgorithmicDAG, AxisSpec, KernelSpec, NumericalContract,
        StageNode, StageOpCounts, StrategyPoint, TensorAccessSpec,
        TensorContract, TensorEdge,
    )
    from perf_modeler.catalog.templates import (
        make_gather_scatter_or_emb_spec,
        make_gemm_or_quant_gemm_spec,
        make_norm_or_softmax_spec,
    )
    from perf_modeler.core import tiled_transpose
    from perf_modeler.core.engine import PerfModelingPlatform

    profile = HardwareProfile.load_json(str(PROFILE_PATH))
    plat = PerfModelingPlatform(profile)

    # Op 1: Fused GeGLU + Residual [448, 3584] BF16
    n1 = 448 * 3584
    spec1 = KernelSpec(
        op_id="ex_r1_op1_geglu_res",
        name="Fused GeGLU + Residual [448, 3584] BF16",
        domain=Domain.LLM_INFERENCE,
        difficulty=Difficulty.SIMPLE,
        config_id="448x3584_bf16",
        description="Single-pass vectorized GeGLU (exact tanh) + residual add over [448, 3584] BF16",
        tensors=[
            TensorContract("X", (n1,), DType.BF16, role="input", physical_strides=(1,), alignment_bytes=128),
            TensorContract("Gate", (n1,), DType.BF16, role="input", physical_strides=(1,), alignment_bytes=128),
            TensorContract("Res", (n1,), DType.BF16, role="input", physical_strides=(1,), alignment_bytes=128),
            TensorContract("Out", (n1,), DType.BF16, role="output", physical_strides=(1,), alignment_bytes=128),
        ],
        candidate_dags=[
            AlgorithmicDAG(
                dag_id="stream_geglu_simt",
                name="Streaming GeGLU + Residual SIMT",
                description="Coalesced streaming SIMT loop with exact tanh GeGLU + residual",
                axes=[AxisSpec("N", n1, AxisRole.PARALLEL, (1024, 2048, 4096))],
                stages=[
                    StageNode(
                        stage_id="geglu_body",
                        name="GeGLU + Residual SIMT Loop",
                        kind=StageKind.SIMT_LOOP,
                        active_axes=("N",),
                        op_counts=StageOpCounts(
                            per_iter_ops={"vfma_f32": 6.0, "valu_f32": 2.0, "sfu_tanh": 1.0, "cvt": 4.0}
                        ),
                        accesses=[
                            TensorAccessSpec("X", "read", ("N",)),
                            TensorAccessSpec("Gate", "read", ("N",)),
                            TensorAccessSpec("Res", "read", ("N",)),
                            TensorAccessSpec("Out", "write", ("N",)),
                        ],
                    )
                ],
                block_threads_candidates=(128, 256, 512),
                vector_width_bytes_candidates=(16, 8, 4, 2),
                use_fast_approx_trig_candidates=(False,),
            )
        ],
        numerical_contract=NumericalContract(
            min_mul_dtype=DType.BF16, min_acc_dtype=DType.FP32, require_exact_trig=True
        ),
        execution_mode=ExecutionMode.STREAM_AMORTIZED,
    )
    rep1 = plat.evaluate_kernel(spec1)
    opt1 = rep1.optimal_strategy.strategy
    cands1 = [
        ("strategy_opt", "16B uint4 (thr=128)", opt1),
        ("strategy_alt1", "4B uint32 (thr=256)", replace(opt1, tile_sizes=(("N", 1024),), block_threads=256, vector_width_bytes=4)),
        ("strategy_alt2", "2B scalar (thr=512)", replace(opt1, tile_sizes=(("N", 1024),), block_threads=512, vector_width_bytes=2)),
    ]

    # Op 2: Non-Contiguous Strided View LayerNorm [384, 2560] (X stride=[3072, 1]) BF16
    spec2 = KernelSpec(
        op_id="ex_r1_op2_strided_ln",
        name="Strided View LayerNorm [384, 2560] (stride 3072) BF16",
        domain=Domain.LLM_INFERENCE,
        difficulty=Difficulty.MEDIUM,
        config_id="384x2560_s3072_bf16",
        description="LayerNorm on non-contiguous [384, 2560] slice (row_stride=3072) writing contiguous [384, 2560]",
        tensors=[
            TensorContract("X", (384, 2560), DType.BF16, role="input", physical_strides=(3072, 1), alignment_bytes=128),
            TensorContract("Gamma", (2560,), DType.BF16, role="weight", physical_strides=(1,), alignment_bytes=128),
            TensorContract("Beta", (2560,), DType.BF16, role="weight", physical_strides=(1,), alignment_bytes=128),
            TensorContract("Out", (384, 2560), DType.BF16, role="output", physical_strides=(2560, 1), alignment_bytes=128),
        ],
        candidate_dags=[
            AlgorithmicDAG(
                dag_id="two_pass_reduce_norm",
                name="Two-Pass Mean/Var LayerNorm",
                description="Pass 1 sum & sum_sq reduction -> Pass 2 affine normalize",
                axes=[
                    AxisSpec("Rows", 384, AxisRole.PARALLEL, (1, 2)),
                    AxisSpec("Cols", 2560, AxisRole.REDUCTION, (2560,)),
                ],
                stages=[
                    StageNode(
                        "reduce_stats", "Mean & Variance Reduction", StageKind.REDUCTION_LOOP, ("Rows", "Cols"),
                        StageOpCounts(per_iter_ops={"vfma_f32": 4.0, "cvt": 1.0}),
                        [TensorAccessSpec("X", "read", ("Rows", "Cols"), repeatable_on_reread=True)],
                    ),
                    StageNode(
                        "apply_norm", "Affine Normalize & Contiguous Write", StageKind.SIMT_LOOP, ("Rows", "Cols"),
                        StageOpCounts(per_iter_ops={"vfma_f32": 3.0, "sfu_rsqrt": 1.0 / 2560.0, "cvt": 3.0}),
                        [
                            TensorAccessSpec("Gamma", "read", ("Cols",)),
                            TensorAccessSpec("Beta", "read", ("Cols",)),
                            TensorAccessSpec("Out", "write", ("Rows", "Cols")),
                        ],
                    ),
                ],
                edges=[
                    TensorEdge(
                        "mid_row", "reduce_stats", "apply_norm", ("Rows", "Cols"), DType.FP32,
                        allowed_residences=(ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.REREAD_SOURCE),
                    )
                ],
                block_threads_candidates=(128, 256, 512),
                vector_width_bytes_candidates=(16, 8, 4),
                reduction_candidates=(ReductionPolicy.WAVE_SHUFFLE, ReductionPolicy.SPLIT_K_DETERMINISTIC),
                split_k_candidates=(1, 2, 4),
            )
        ],
        numerical_contract=NumericalContract(min_mul_dtype=DType.BF16, min_acc_dtype=DType.FP32),
        execution_mode=ExecutionMode.STREAM_AMORTIZED,
    )
    rep2 = plat.evaluate_kernel(spec2)
    opt2 = rep2.optimal_strategy.strategy
    cands2 = [
        ("strategy_opt", "register_retain + 16B (thr=512)", opt2),
        ("strategy_alt1", "reread_source + 16B (thr=256)", replace(opt2, edge_residences=(("mid_row", ResidencePolicy.REREAD_SOURCE),), block_threads=256, vector_width_bytes=16)),
        ("strategy_alt2", "reread_source + 4B (thr=256)", replace(opt2, edge_residences=(("mid_row", ResidencePolicy.REREAD_SOURCE),), block_threads=256, vector_width_bytes=4)),
    ]

    # Op 3: Long-Row FP32 RMSNorm [24, 24576] FP32
    spec3_base = make_norm_or_softmax_spec(
        op_id="ex_r1_op3_long_rmsnorm",
        name="Long-Row FP32 RMSNorm [24, 24576]",
        domain=Domain.LLM_INFERENCE,
        difficulty=Difficulty.MEDIUM,
        config_id="24x24576_fp32",
        description="RMSNorm over [24, 24576] FP32 rows (Split-K CU occupancy vs single-CTA register retain)",
        rows=24,
        cols=24576,
        dtype=DType.FP32,
    )
    spec3_tensors = [
        replace(t, physical_strides=tuple(math.prod(t.shape[i + 1:]) for i in range(len(t.shape))))
        for t in spec3_base.tensors
    ]
    spec3 = replace(spec3_base, tensors=spec3_tensors, execution_mode=ExecutionMode.STREAM_AMORTIZED)
    rep3 = plat.evaluate_kernel(spec3)
    opt3 = rep3.optimal_strategy.strategy
    cands3 = [
        ("strategy_opt", "split_k=8 + reread 16B (grid=192, 2 launches)", opt3),
        ("strategy_alt1", "split_k=1 + register_retain 16B (grid=24)", replace(opt3, reduction_policy=ReductionPolicy.WAVE_SHUFFLE, split_k=1, edge_residences=(("mid_row", ResidencePolicy.REGISTER_RETAIN),), block_threads=512, vector_width_bytes=16)),
        ("strategy_alt2", "split_k=1 + reread 4B scalar (grid=24)", replace(opt3, reduction_policy=ReductionPolicy.WAVE_SHUFFLE, split_k=1, edge_residences=(("mid_row", ResidencePolicy.REREAD_SOURCE),), block_threads=256, vector_width_bytes=4)),
    ]

    # Op 4: 2D Matrix Transpose [1536, 2048] FP32 (strides (1, 1536) -> (2048, 1))
    src_t = TensorContract("Src", (1536, 2048), DType.FP32, role="input", physical_strides=(1, 1536), alignment_bytes=128)
    dst_t = TensorContract("Dst", (1536, 2048), DType.FP32, role="output", physical_strides=(2048, 1), alignment_bytes=128)
    dag4_plain = AlgorithmicDAG(
        dag_id="transpose_plain",
        name="Direct Global Matrix Transpose",
        description="Direct global memory transpose without shared tile",
        axes=[
            AxisSpec("R", 1536, AxisRole.PARALLEL, (16, 32, 64)),
            AxisSpec("C", 2048, AxisRole.PARALLEL, (16, 32, 64)),
        ],
        stages=[
            StageNode(
                "copy_2d", "2D Transpose Copy", StageKind.SIMT_LOOP, ("R", "C"),
                StageOpCounts(per_iter_ops={}),
                [TensorAccessSpec("Src", "read", ("R", "C")), TensorAccessSpec("Dst", "write", ("R", "C"))],
            )
        ],
        block_threads_candidates=(128, 256),
        vector_width_bytes_candidates=(4,),
        is_framework_baseline=True,
    )
    dag4_smem = tiled_transpose.candidate(dag4_plain, {"Src": src_t, "Dst": dst_t})
    spec4 = KernelSpec(
        op_id="ex_r1_op4_transpose",
        name="2D Matrix Transpose [1536, 2048] FP32",
        domain=Domain.LLM_INFERENCE,
        difficulty=Difficulty.SIMPLE,
        config_id="1536x2048_fp32",
        description="Physical 2D matrix transpose from (1, 1536) strides to (2048, 1) strides",
        tensors=[src_t, dst_t],
        candidate_dags=[dag4_smem, dag4_plain],
        numerical_contract=NumericalContract(min_mul_dtype=DType.FP32, min_acc_dtype=DType.FP32),
        execution_mode=ExecutionMode.STREAM_AMORTIZED,
    )
    rep4 = plat.evaluate_kernel(spec4)
    opt4 = rep4.optimal_strategy.strategy
    cands4 = [
        ("strategy_opt", "shared_tile 32x32 padded (thr=128)", opt4),
        ("strategy_alt1", "shared_tile 16x16 padded (thr=256)", replace(opt4, tile_sizes=(("R", 16), ("C", 16)), block_threads=256)),
        ("strategy_alt2", "transpose_plain direct (no SMEM, thr=128)", StrategyPoint("transpose_plain", (("R", 32), ("C", 32)), 128, movement_engine=MovementEngine.LSU_SCALAR_VEC, swizzle_mode=SwizzleMode.NONE, vector_width_bytes=4, mul_dtype=DType.FP32, acc_dtype=DType.FP32)),
    ]

    # Op 5: EmbeddingBag Sum Pooling [640, 16, 256] table=[32768, 256] BF16
    spec5_base = make_gather_scatter_or_emb_spec(
        op_id="ex_r1_op5_emb_bag",
        name="EmbeddingBag Sum Pooling [640, 16, 256] BF16",
        domain=Domain.SEARCH_REC,
        difficulty=Difficulty.MEDIUM,
        config_id="640x16x256_bf16",
        description="Indirect gather from [32768, 256] BF16 table and bag=16 sum reduction",
        batch_queries=640,
        bag_len=16,
        emb_dim=256,
        num_rows_or_bins=32768,
        dtype=DType.BF16,
    )
    spec5_tensors = [
        replace(t, physical_strides=tuple(math.prod(t.shape[i + 1:]) for i in range(len(t.shape))), alignment_bytes=128)
        for t in spec5_base.tensors
    ]
    spec5 = replace(spec5_base, tensors=spec5_tensors, execution_mode=ExecutionMode.STREAM_AMORTIZED)
    rep5 = plat.evaluate_kernel(spec5)
    opt5 = rep5.optimal_strategy.strategy
    cands5 = [
        ("strategy_opt", "D_tile=64, 16B uint4, wave_shuffle (grid=2560, thr=128)", opt5),
        ("strategy_alt1", "D_tile=256, 8B uint2, wave_shuffle (grid=640, thr=256)", replace(opt5, tile_sizes=(("Q", 1), ("D", 256), ("L", 16)), block_threads=256, vector_width_bytes=8)),
        ("strategy_alt2", "D_tile=256, 4B uint32, wave_shuffle (grid=640, thr=256)", replace(opt5, tile_sizes=(("Q", 1), ("D", 256), ("L", 16)), block_threads=256, vector_width_bytes=4)),
    ]

    # Op 6: Dense BF16 GEMM [768, 2048, 2048] (C[768,2048] = A[768,2048] @ B[2048,2048]^T)
    spec6_base = make_gemm_or_quant_gemm_spec(
        op_id="ex_r1_op6_gemm",
        name="Dense BF16 GEMM [768, 2048, 2048]",
        domain=Domain.LLM_INFERENCE,
        difficulty=Difficulty.MEDIUM,
        config_id="768x2048x2048_bf16",
        description="C[768, 2048] = A[768, 2048] @ B[2048, 2048]^T in BF16 with FP32 MMA accumulation",
        batch_or_groups=1,
        m=768,
        n=2048,
        k=2048,
        act_dtype=DType.BF16,
    )
    spec6_tensors = [replace(t, physical_strides=(2048, 1), alignment_bytes=128) for t in spec6_base.tensors]
    dag6 = spec6_base.candidate_dags[0]
    st6 = dag6.stages[0]
    accs6 = [replace(a, indexed_axes=("N", "K")) if a.tensor_name == "B" else a for a in st6.accesses]
    dag6 = replace(dag6, stages=[replace(st6, accesses=accs6)])
    spec6 = replace(spec6_base, tensors=spec6_tensors, candidate_dags=[dag6], execution_mode=ExecutionMode.STREAM_AMORTIZED)
    rep6 = plat.evaluate_kernel(spec6)
    opt6 = rep6.optimal_strategy.strategy
    cands6 = [
        ("strategy_opt", "128x128x32 ldg_sts+xor s=2 GM=8 (32KiB 2-CTA/CU, thr=512)", opt6),
        ("strategy_alt1", "128x128x64 bsm_direct+xor s=2 GM=8 (64KiB 1-CTA/CU, thr=512)", replace(opt6, tile_sizes=(("M", 128), ("N", 128), ("K", 64)), movement_engine=MovementEngine.BSM_DIRECT)),
        ("strategy_alt2", "64x64x32 ldg_sts s=1 GM=1 (8KiB unpipelined, thr=128)", replace(opt6, tile_sizes=(("M", 64), ("N", 64), ("K", 32)), block_threads=128, group_m=1, pipeline_stages=1, wait_policy=WaitPolicy.IMMEDIATE, movement_engine=MovementEngine.LDG_STS)),
    ]

    return profile, [
        (1, spec1, rep1, cands1, {"atol": 1e-3, "rtol": 1.6e-2}),
        (2, spec2, rep2, cands2, {"atol": 1e-3, "rtol": 1.6e-2}),
        (3, spec3, rep3, cands3, {"atol": 1e-5, "rtol": 5e-3}),
        (4, spec4, rep4, cands4, {"atol": 0.0, "rtol": 0.0}),
        (5, spec5, rep5, cands5, {"atol": 1e-2, "rtol": 1.6e-2}),
        (6, spec6, rep6, cands6, {"atol": 1.6e-2, "rtol": 1.6e-2}),
    ]


def build_plan():
    sys.path.insert(0, str(ROOT))
    from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
    from perf_modeler.core.cost_estimator import evaluate_strategy_cost

    profile, entries = build_explicit_specs_and_candidates()
    one_dispatch = profile.quota.launch_overhead_device_us
    spec_dir = OUT / "kernel_specs"
    spec_dir.mkdir(parents=True, exist_ok=True)

    cases = []
    for op_num, spec, rep, cands, tol in entries:
        spec_dict = spec.to_dict()
        spec_file = spec_dir / f"{spec.op_id}.json"
        write_json(spec_file, spec_dict)
        spec_sha = hashlib.sha256(spec_file.read_bytes()).hexdigest()

        dag_map = {d.dag_id: d for d in spec.candidate_dags}
        cand_records = []
        for variant_idx, (key, label, sigma) in enumerate(cands):
            dag = dag_map[sigma.dag_id]
            ok, v_code, v_detail, occ = check_constraints_and_occupancy(
                spec=spec, dag=dag, strategy=sigma, profile=profile
            )
            if not ok or occ is None:
                raise RuntimeError(f"{spec.op_id} {key} invalid: {v_code} {v_detail}")
            tot_us, lb_us, sbs = evaluate_strategy_cost(
                spec=spec, dag=dag, strategy=sigma, occ=occ, profile=profile
            )
            num_launches = sum(sb.device_kernel_launches or 0 for sb in sbs)
            body_us = round(tot_us - num_launches * one_dispatch, 3)
            hbm_bytes = round(sum(sb.hbm_bytes for sb in sbs), 1)
            cand_records.append({
                "key": key,
                "variant_idx": variant_idx,
                "label": label,
                "strategy_summary": sigma.short_summary(),
                "dag_id": sigma.dag_id,
                "tile_sizes": dict(sigma.tile_sizes),
                "block_threads": sigma.block_threads,
                "grid_blocks": occ.grid_blocks,
                "num_launches": num_launches,
                "shared_mem_bytes": occ.shared_mem_bytes_per_block,
                "live_registers": occ.live_registers_per_thread,
                "blocks_per_cu": occ.blocks_per_cu_residency,
                "predicted_body_us": body_us,
                "predicted_stream_us": round(tot_us, 3),
                "naive_lb_us": round(lb_us, 3),
                "modeled_hbm_bytes": hbm_bytes,
                "stages": [asdict(sb) for sb in sbs],
            })

        print(
            f"[Plan R1] Op{op_num} {spec.op_id} ({rep.valid_candidates_evaluated} valid): "
            + " | ".join(f"{c['key']}={c['predicted_body_us']}us (grid={c['grid_blocks']}x{c['block_threads']})" for c in cand_records),
            flush=True,
        )
        cases.append({
            "op_num": op_num,
            "op_id": spec.op_id,
            "name": spec.name,
            "domain": spec.domain.value,
            "difficulty": spec.difficulty.value,
            "config_id": spec.config_id,
            "description": spec.description,
            "kernel_spec_file": str(spec_file.relative_to(ROOT)),
            "kernel_spec_sha256": spec_sha,
            "valid_candidates_evaluated": rep.valid_candidates_evaluated,
            "pruned_candidates_count": rep.pruned_candidates_count,
            "unfused_reference_stream_us": rep.unfused_reference_latency_us,
            "tolerances": tol,
            "candidates": cand_records,
        })

    plan_payload = {
        "suite_id": "explicit_dag_round1",
        "profile_id": profile.profile_id,
        "launch_overhead_device_us": one_dispatch,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cases": cases,
    }
    write_json(OUT / "plan_r1.json", plan_payload)


def compile_maca():
    gcc_major = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    cmd = [
        "mxcc", f"-gcc-version={gcc_major}", "-x", "maca", "-offload-arch=xcore1002",
        "-O3", "-std=c++17", "-ffp-contract=off", "-fPIC", "-shared",
        "c550_explicit_dag_r1.cu", "-lmcruntime", "-o", "libex_dag_r1.so",
    ]
    subprocess.run(cmd, check=True)


def run_container_benchmarks():
    import torch
    import torch.nn.functional as F
    from probe_trace_utils import profile as kineto_profile, representative

    plan = json.loads(Path("plan_r1.json").read_bytes())
    lib = ctypes.CDLL(str(Path("libex_dag_r1.so").resolve()))
    lib.ex_r1_launch.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.ex_r1_launch.restype = ctypes.c_int

    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    l2_flush_buf = torch.zeros(64 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")

    def flush_l2():
        l2_flush_buf.add_(1)
        torch.cuda.synchronize()

    def summarize_samples(samples, check_info, expected_launches=None):
        if len(samples) != 15:
            raise RuntimeError(f"Expected 15 Kineto samples, got {len(samples)}")
        kernel_samples = []
        span_samples = []
        for inv in samples:
            kerns = [e for e in inv if e["details"].get("kind") == "kernel"]
            if not kerns:
                raise RuntimeError("No device kernel captured in invocation")
            kernel_samples.append(kerns)
            t0 = min(e["start_us"] for e in kerns)
            t1 = max(e["start_us"] + e["duration_us"] for e in kerns)
            span_samples.append(round(t1 - t0, 3))

        med_body, body_list, rep_events = representative(kernel_samples)
        med_span = round(median(span_samples), 3)
        kern_records = []
        for ev in rep_events:
            d = ev["details"]
            kern_records.append({
                "name": ev["name"],
                "duration_us": round(ev["duration_us"], 3),
                "grid": d.get("grid"),
                "block": d.get("block"),
                "registers_per_thread": d.get("registers per thread"),
                "shared_memory_bytes": d.get("shared memory"),
            })

        geom_ok = True
        if expected_launches is not None:
            for sample_kerns in kernel_samples:
                if len(sample_kerns) != expected_launches["num_launches"]:
                    geom_ok = False
                    break
                for sk in sample_kerns:
                    if sk["details"].get("grid") != [expected_launches["grid_blocks"], 1, 1]:
                        geom_ok = False
                    if sk["details"].get("block") != [expected_launches["block_threads"], 1, 1]:
                        geom_ok = False

        return {
            **check_info,
            "median_body_us": round(med_body, 3),
            "median_span_us": med_span,
            "all_body_us": [round(x, 3) for x in body_list],
            "all_span_us": span_samples,
            "kernel_count": len(kern_records),
            "geometry_exact_match": geom_ok if expected_launches is not None else None,
            "kernels": kern_records,
        }

    def verify_output(actual, ref_fp32, tol):
        act_f = actual.float()
        diff = (act_f - ref_fp32).abs()
        allowed = tol["atol"] + tol["rtol"] * ref_fp32.abs()
        ok_mask = torch.isfinite(act_f) & torch.isfinite(ref_fp32) & (diff <= allowed)
        outside = int((~ok_mask).sum().item())
        max_abs = float(diff.max().item())
        return {
            "precision_ok": outside == 0,
            "outside_count": outside,
            "max_abs_err": round(max_abs, 7),
        }

    results_rows = []
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    for case in plan["cases"]:
        op_num = case["op_num"]
        op_id = case["op_id"]
        tol = case["tolerances"]

        if op_num == 1:
            n1 = 448 * 3584
            x = torch.randn(n1, device="cuda", dtype=torch.bfloat16)
            gate = torch.randn(n1, device="cuda", dtype=torch.bfloat16)
            res = torch.randn(n1, device="cuda", dtype=torch.bfloat16)
            out_buf = torch.empty_like(x)

            def eager_fn(x=x, gate=gate, res=res):
                return (F.gelu(gate.float(), approximate="tanh") * x.float() + res.float()).to(torch.bfloat16)

            ref_fp32 = F.gelu(gate.double(), approximate="tanh") * x.double() + res.double()
            ref_fp32 = ref_fp32.to(torch.bfloat16).float()
            p0, p1, p2, ws = x.data_ptr(), gate.data_ptr(), res.data_ptr(), 0

        elif op_num == 2:
            backing = torch.randn(384, 3072, device="cuda", dtype=torch.bfloat16) * 0.8 + 0.15
            x = backing[:, :2560]
            assert x.stride() == (3072, 1) and x.data_ptr() % 128 == 0
            gamma = torch.randn(2560, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
            beta = torch.randn(2560, device="cuda", dtype=torch.bfloat16) * 0.1
            out_buf = torch.empty(384, 2560, device="cuda", dtype=torch.bfloat16)

            def eager_fn(x=x, gamma=gamma, beta=beta):
                return F.layer_norm(x, (2560,), gamma, beta, 1e-5)

            xd = x.double()
            md = xd.mean(dim=-1, keepdim=True)
            vd = ((xd - md) ** 2).mean(dim=-1, keepdim=True)
            ref_fp32 = (((xd - md) * torch.rsqrt(vd + 1e-5)) * gamma.double() + beta.double()).to(torch.bfloat16).float()
            p0, p1, p2, ws = x.data_ptr(), gamma.data_ptr(), beta.data_ptr(), 0

        elif op_num == 3:
            x = torch.randn(24, 24576, device="cuda", dtype=torch.float32)
            gamma = torch.randn(24576, device="cuda", dtype=torch.float32) * 0.2 + 1.0
            ws_t = torch.empty(24 * 8, device="cuda", dtype=torch.float32)
            out_buf = torch.empty_like(x)

            def eager_fn(x=x, gamma=gamma):
                return F.rms_norm(x, (24576,), gamma, 1e-6)

            xd = x.double()
            inv = torch.rsqrt((xd * xd).mean(dim=-1, keepdim=True) + 1e-6)
            ref_fp32 = (xd * inv * gamma.double()).float()
            p0, p1, p2, ws = x.data_ptr(), gamma.data_ptr(), 0, ws_t.data_ptr()

        elif op_num == 4:
            base_src = torch.randn(2048, 1536, device="cuda", dtype=torch.float32)
            src = base_src.t()
            assert src.shape == (1536, 2048) and src.stride() == (1, 1536) and src.data_ptr() % 128 == 0
            out_buf = torch.empty(1536, 2048, device="cuda", dtype=torch.float32)

            def eager_fn(src=src):
                return src.contiguous()

            ref_fp32 = src.contiguous().float()
            p0, p1, p2, ws = src.data_ptr(), 0, 0, 0

        elif op_num == 5:
            table = torch.randn(32768, 256, device="cuda", dtype=torch.bfloat16) * 0.5
            indices = torch.randint(0, 32768, (640, 16), device="cuda", dtype=torch.int32)
            out_buf = torch.empty(640, 256, device="cuda", dtype=torch.bfloat16)

            def eager_fn(indices=indices, table=table):
                return F.embedding_bag(indices, table, mode="sum")

            ref_fp32 = table[indices.long()].double().sum(dim=1).to(torch.bfloat16).float()
            p0, p1, p2, ws = indices.data_ptr(), table.data_ptr(), 0, 0

        elif op_num == 6:
            a = torch.randn(768, 2048, device="cuda", dtype=torch.bfloat16) * 0.25
            b = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16) * 0.25
            out_buf = torch.empty(768, 2048, device="cuda", dtype=torch.bfloat16)

            def eager_fn(a=a, b=b):
                return F.linear(a, b)

            ref_fp32 = (a.float() @ b.float().t()).to(torch.bfloat16).float()
            p0, p1, p2, ws = a.data_ptr(), b.data_ptr(), 0, 0
        else:
            raise ValueError(op_num)

        compiled_fn = torch.compile(eager_fn, fullgraph=True, backend="inductor")

        callables = {}
        checks = {}
        expected_geom = {}

        for cand in case["candidates"]:
            key = cand["key"]
            v_idx = cand["variant_idx"]
            gx = cand["grid_blocks"]
            bt = cand["block_threads"]

            def make_maca_runner(op_n=op_num, vi=v_idx, g=gx, b_thr=bt, p_0=p0, p_1=p1, p_2=p2, w_s=ws, ob=out_buf):
                def _run():
                    rc = lib.ex_r1_launch(
                        op_n, vi, g, b_thr,
                        ctypes.c_void_p(p_0), ctypes.c_void_p(p_1), ctypes.c_void_p(p_2),
                        ctypes.c_void_p(w_s), ctypes.c_void_p(ob.data_ptr()), stream_ptr,
                    )
                    if rc != 0:
                        raise RuntimeError(f"ex_r1_launch failed op={op_n} var={vi} rc={rc}")
                    return ob
                return _run

            runner = make_maca_runner()
            out_buf.zero_()
            y = runner()
            torch.cuda.synchronize()
            checks[key] = verify_output(y, ref_fp32, tol)
            if not checks[key]["precision_ok"]:
                raise RuntimeError(f"Precision failure on {op_id} {key}: {checks[key]}")
            callables[key] = runner
            expected_geom[key] = {
                "num_launches": cand["num_launches"],
                "grid_blocks": gx,
                "block_threads": bt,
            }

        # Verify eager & torch.compile precision
        y_eager = eager_fn()
        torch.cuda.synchronize()
        checks["pytorch_eager"] = verify_output(y_eager, ref_fp32, tol)
        callables["pytorch_eager"] = eager_fn

        for _ in range(3):
            y_comp = compiled_fn()
        torch.cuda.synchronize()
        checks["torch_compile"] = verify_output(y_comp, ref_fp32, tol)
        callables["torch_compile"] = compiled_fn

        traced = kineto_profile(callables, repeats=15, prepare=flush_l2)
        measured = {}
        for name, samples in traced.items():
            measured[name] = summarize_samples(samples, checks[name], expected_geom.get(name))
            if name in expected_geom and not measured[name]["geometry_exact_match"]:
                raise RuntimeError(f"Geometry mismatch on {op_id} {name}: {measured[name]['kernels']}")

        # Compute ranking & prediction metrics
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
            f"[C550 R1] {op_id}: "
            f"opt pred={opt_rec['predicted_body_us']}us vs meas={opt_rec['measured_body_us']}us (span={opt_rec['measured_span_us']}us, APE={opt_rec['ape_body_pct']}%) | "
            f"alt1={cand_evals[1]['measured_body_us']}us | alt2={cand_evals[2]['measured_body_us']}us | "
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
        "suite_id": "explicit_dag_round1",
        "profile_id": plan["profile_id"],
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "device_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "physical_gpu": os.environ.get("EX_DAG_GPU"),
        "physical_pci": os.environ.get("EX_DAG_PCI"),
        "rows": results_rows,
    }
    write_json(Path("device_results_r1.json"), meta)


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
    # Step 1: compile on CPU inside container
    subprocess.run(
        ["docker", "exec", "-w", CONTAINER_STAGE, CONTAINER,
         "sh", "-ec", 'export PATH="/opt/conda/bin:$PATH"; /opt/conda/bin/python3 -B c550_explicit_dag_r1.py _compile'],
        check=True,
    )
    print("Compiled libex_dag_r1.so for xcore1002", flush=True)

    # Step 2: pick idle GPU right before capture and run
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
        'export PATH="/opt/conda/bin:$PATH"; exec /opt/conda/bin/python3 -B c550_explicit_dag_r1.py _bench',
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

    plan_file = OUT / "plan_r1.json"
    if not plan_file.is_file():
        build_plan()

    script_path = Path(__file__).resolve()
    cu_path = script_path.with_suffix(".cu")
    host_owned = False
    container_owned = False
    try:
        host(f"rm -rf {HOST_STAGE} && mkdir -m 700 -p {HOST_STAGE}")
        host_owned = True
        host(container_cmd(f"rm -rf {CONTAINER_STAGE} && mkdir -m 700 -p {CONTAINER_STAGE}/home {CONTAINER_STAGE}/tmp {CONTAINER_STAGE}/cache"))
        container_owned = True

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

        host(f"docker cp {CONTAINER}:{CONTAINER_STAGE}/device_results_r1.json {HOST_STAGE}/device_results_r1.json")
        fleet("get", f"{HOST_STAGE}/device_results_r1.json", OUT / "results_r1.json")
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

    print(f"Saved Round 1 results to {OUT / 'results_r1.json'}", flush=True)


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
