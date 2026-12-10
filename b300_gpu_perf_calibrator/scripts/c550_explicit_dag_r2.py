"""Round 2 single-operator explicit AlgorithmicDAG evaluation on MetaX C550.

Evaluates 6 additional distinct single operators across AIGC/DiT and LLM inference
(18 explicit-DAG MACA candidate strategies + PyTorch Eager + torch.compile Inductor)
with zero reliance on perf_modeler.extractor or evaluate_source.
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
OUT = ROOT / "build/explicit_dag_rounds/round2"
PROFILE_PATH = ROOT / "profiles/c550_operator_profile.json"

CONTAINER = "c550-probe-qwen-vllm-020"
HOST_STAGE = os.environ.get("C550_STAGE_ROOT", "/tmp") + "/tmp_ex_dag_r2"
CONTAINER_STAGE = "/tmp/tmp_ex_dag_r2"


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def build_explicit_specs_and_candidates():
    sys.path.insert(0, str(ROOT))
    from perf_modeler.schemas.profile_schema import HardwareProfile
    from perf_modeler.schemas.types import (
        AxisRole, Difficulty, Domain, DType, ExecutionMode,
        MovementEngine, ReductionPolicy, ResidencePolicy,
        StageKind, WaitPolicy,
    )
    from perf_modeler.schemas.kernel_schema import (
        AlgorithmicDAG, AxisSpec, KernelSpec, NumericalContract,
        StageNode, StageOpCounts, TensorAccessSpec, TensorContract, TensorEdge,
    )
    from perf_modeler.catalog.templates import (
        make_attention_spec,
        make_norm_or_softmax_spec,
    )
    from perf_modeler.core.engine import PerfModelingPlatform

    profile = HardwareProfile.load_json(str(PROFILE_PATH))
    plat = PerfModelingPlatform(profile)

    def make_adaln_spec(op_id: str, rows: int, cols: int) -> KernelSpec:
        return KernelSpec(
            op_id=op_id,
            name=f"DiT AdaLN-Zero + SiLU + Residual Gate [{rows}, {cols}] BF16",
            domain=Domain.AIGC,
            difficulty=Difficulty.MEDIUM,
            config_id=f"{rows}x{cols}_bf16",
            description=f"Fused LayerNorm + (1+scale)*norm + shift + res + gate*silu(mod) on [{rows}, {cols}] BF16",
            tensors=[
                TensorContract("X", (rows, cols), DType.BF16, role="input", physical_strides=(cols, 1), alignment_bytes=128),
                TensorContract("Scale", (rows, cols), DType.BF16, role="input", physical_strides=(cols, 1), alignment_bytes=128),
                TensorContract("Shift", (rows, cols), DType.BF16, role="input", physical_strides=(cols, 1), alignment_bytes=128),
                TensorContract("Gate", (rows, cols), DType.BF16, role="input", physical_strides=(cols, 1), alignment_bytes=128),
                TensorContract("Res", (rows, cols), DType.BF16, role="input", physical_strides=(cols, 1), alignment_bytes=128),
                TensorContract("Out", (rows, cols), DType.BF16, role="output", physical_strides=(cols, 1), alignment_bytes=128),
            ],
            candidate_dags=[
                AlgorithmicDAG(
                    dag_id="two_pass_adaln_zero",
                    name="Two-Pass AdaLN-Zero Modulation & Gated Residual",
                    description="Pass 1 row mean/var reduction -> Pass 2 affine modulate + SiLU + gated residual",
                    axes=[
                        AxisSpec("Rows", rows, AxisRole.PARALLEL, (1, 2)),
                        AxisSpec("Cols", cols, AxisRole.REDUCTION, (cols,)),
                    ],
                    stages=[
                        StageNode(
                            "reduce_stats", "Row Mean & Variance Reduction", StageKind.REDUCTION_LOOP, ("Rows", "Cols"),
                            StageOpCounts(per_iter_ops={"vfma_f32": 4.0, "cvt": 1.0}),
                            [TensorAccessSpec("X", "read", ("Rows", "Cols"), repeatable_on_reread=True)],
                        ),
                        StageNode(
                            "apply_adaln_gate", "Modulate + SiLU + Gate + Residual", StageKind.SIMT_LOOP, ("Rows", "Cols"),
                            StageOpCounts(per_iter_ops={
                                "vfma_f32": 6.0, "sfu_exp2": 1.0, "sfu_rcp": 1.0,
                                "sfu_rsqrt": 1.0 / float(cols), "cvt": 5.0,
                            }),
                            [
                                TensorAccessSpec("Scale", "read", ("Rows", "Cols")),
                                TensorAccessSpec("Shift", "read", ("Rows", "Cols")),
                                TensorAccessSpec("Gate", "read", ("Rows", "Cols")),
                                TensorAccessSpec("Res", "read", ("Rows", "Cols")),
                                TensorAccessSpec("Out", "write", ("Rows", "Cols")),
                            ],
                        ),
                    ],
                    edges=[
                        TensorEdge(
                            "mid_row", "reduce_stats", "apply_adaln_gate", ("Rows", "Cols"), DType.FP32,
                            allowed_residences=(
                                ResidencePolicy.REGISTER_RETAIN,
                                ResidencePolicy.REREAD_SOURCE,
                                ResidencePolicy.MATERIALIZE_GLOBAL,
                            ),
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

    # Op 1: DiT AdaLN-Zero Small [256, 1536] BF16
    spec1 = make_adaln_spec("ex_r2_op1_adaln_zero_small", 256, 1536)
    rep1 = plat.evaluate_kernel(spec1)
    opt1 = rep1.optimal_strategy.strategy
    cands1 = [
        ("strategy_opt", "register_retain + 16B (thr=512)", opt1),
        ("strategy_alt1", "reread_source + 16B (thr=256)", replace(opt1, edge_residences=(("mid_row", ResidencePolicy.REREAD_SOURCE),), block_threads=256)),
        ("strategy_alt2", "materialize_global FP32 (2 launches, thr=256)", replace(opt1, edge_residences=(("mid_row", ResidencePolicy.MATERIALIZE_GLOBAL),), block_threads=256)),
    ]

    # Op 2: DiT AdaLN-Zero Large [512, 4096] BF16 (25.17 MB IO > L2)
    spec2 = make_adaln_spec("ex_r2_op2_adaln_zero_large", 512, 4096)
    rep2 = plat.evaluate_kernel(spec2)
    opt2 = rep2.optimal_strategy.strategy
    cands2 = [
        ("strategy_opt", "register_retain + 16B (thr=512)", opt2),
        ("strategy_alt1", "reread_source + 16B (thr=256)", replace(opt2, edge_residences=(("mid_row", ResidencePolicy.REREAD_SOURCE),), block_threads=256)),
        ("strategy_alt2", "reread_source + 4B (thr=256)", replace(opt2, edge_residences=(("mid_row", ResidencePolicy.REREAD_SOURCE),), block_threads=256, vector_width_bytes=4)),
    ]

    # Op 3: Row Softmax [640, 3072] BF16
    spec3_base = make_norm_or_softmax_spec(
        op_id="ex_r2_op3_softmax",
        name="Row Softmax [640, 3072] BF16",
        domain=Domain.LLM_INFERENCE,
        difficulty=Difficulty.MEDIUM,
        config_id="640x3072_bf16",
        description="Numerically stable row Softmax over [640, 3072] BF16",
        rows=640,
        cols=3072,
        dtype=DType.BF16,
        is_softmax=True,
    )
    spec3 = replace(
        spec3_base,
        tensors=[replace(t, physical_strides=(3072, 1), alignment_bytes=128) for t in spec3_base.tensors],
        execution_mode=ExecutionMode.STREAM_AMORTIZED,
    )
    rep3 = plat.evaluate_kernel(spec3)
    opt3 = rep3.optimal_strategy.strategy
    cands3 = [
        ("strategy_opt", "register_retain + 16B (thr=256)", opt3),
        ("strategy_alt1", "reread_source + 16B online max/sum (thr=256)", replace(opt3, edge_residences=(("mid_row", ResidencePolicy.REREAD_SOURCE),), block_threads=256)),
        ("strategy_alt2", "reread_source + 4B online max/sum (thr=256)", replace(opt3, edge_residences=(("mid_row", ResidencePolicy.REREAD_SOURCE),), block_threads=256, vector_width_bytes=4)),
    ]

    # Op 4: Strided QKNorm + RoPE [256, 32, 128] (Q strides=(6144, 128, 1)) BF16
    spec4 = KernelSpec(
        op_id="ex_r2_op4_strided_qknorm_rope",
        name="Strided QKNorm + RoPE [256, 32, 128] (stride 6144) BF16",
        domain=Domain.LLM_INFERENCE,
        difficulty=Difficulty.MEDIUM,
        config_id="256x32x128_s6144_bf16",
        description="Per-head RMSNorm + Rotary Embedding over non-contiguous QKV slice",
        tensors=[
            TensorContract("Q", (256, 32, 128), DType.BF16, role="input", physical_strides=(6144, 128, 1), alignment_bytes=128),
            TensorContract("Cos", (256, 128), DType.BF16, role="input", physical_strides=(128, 1), alignment_bytes=128),
            TensorContract("Sin", (256, 128), DType.BF16, role="input", physical_strides=(128, 1), alignment_bytes=128),
            TensorContract("Weight", (128,), DType.BF16, role="weight", physical_strides=(1,), alignment_bytes=128),
            TensorContract("Out", (256, 32, 128), DType.BF16, role="output", physical_strides=(4096, 128, 1), alignment_bytes=128),
        ],
        candidate_dags=[
            AlgorithmicDAG(
                dag_id="head_rmsnorm_rope",
                name="Fused Head RMSNorm + RoPE",
                description="Pass 1 per-head sum-sq reduction -> Pass 2 RMS scale + NeoX RoPE rotation",
                axes=[
                    AxisSpec("Tok", 256, AxisRole.PARALLEL, (1,)),
                    AxisSpec("Head", 32, AxisRole.PARALLEL, (4, 8, 16, 32)),
                    AxisSpec("D", 128, AxisRole.REDUCTION, (128,)),
                ],
                stages=[
                    StageNode(
                        "q_rmsnorm", "Per-Head RMSNorm", StageKind.REDUCTION_LOOP, ("Tok", "Head", "D"),
                        StageOpCounts(per_iter_ops={"vfma_f32": 2.0, "cvt": 1.0}),
                        [TensorAccessSpec("Q", "read", ("Tok", "Head", "D"), repeatable_on_reread=True)],
                    ),
                    StageNode(
                        "rope_apply", "Scale + RoPE Half-Rotation", StageKind.SIMT_LOOP, ("Tok", "Head", "D"),
                        StageOpCounts(per_iter_ops={"vfma_f32": 3.0, "sfu_rsqrt": 1.0 / 128.0, "cvt": 4.0}),
                        [
                            TensorAccessSpec("Weight", "read", ("D",)),
                            TensorAccessSpec("Cos", "read", ("Tok", "D")),
                            TensorAccessSpec("Sin", "read", ("Tok", "D")),
                            TensorAccessSpec("Out", "write", ("Tok", "Head", "D")),
                        ],
                    ),
                ],
                edges=[
                    TensorEdge(
                        "norm_q", "q_rmsnorm", "rope_apply", ("Tok", "Head", "D"), DType.FP32,
                        allowed_residences=(ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.REREAD_SOURCE),
                    )
                ],
                block_threads_candidates=(128, 256, 512),
                vector_width_bytes_candidates=(16, 8, 4),
                reduction_candidates=(ReductionPolicy.WAVE_SHUFFLE,),
                split_k_candidates=(1,),
            )
        ],
        numerical_contract=NumericalContract(min_mul_dtype=DType.BF16, min_acc_dtype=DType.FP32),
        execution_mode=ExecutionMode.STREAM_AMORTIZED,
    )
    rep4 = plat.evaluate_kernel(spec4)
    opt4 = rep4.optimal_strategy.strategy
    cands4 = [
        ("strategy_opt", "Head=8 register_retain subwave shfl + 16B (grid=1024, thr=128)", opt4),
        ("strategy_alt1", "Head=4 reread_source + SMEM + 16B (grid=2048, thr=256)", replace(opt4, tile_sizes=(("Tok", 1), ("Head", 4), ("D", 128)), edge_residences=(("norm_q", ResidencePolicy.REREAD_SOURCE),), block_threads=256, vector_width_bytes=16)),
        ("strategy_alt2", "Head=4 reread_source + SMEM + 4B (grid=2048, thr=256)", replace(opt4, tile_sizes=(("Tok", 1), ("Head", 4), ("D", 128)), edge_residences=(("norm_q", ResidencePolicy.REREAD_SOURCE),), block_threads=256, vector_width_bytes=4)),
    ]

    # Op 5: MoE Router Softmax + Top-6 Combine [384, 6, 2048] BF16
    spec5 = KernelSpec(
        op_id="ex_r2_op5_moe_combine",
        name="MoE Router Softmax + Top-6 Combine [384, 6, 2048] BF16",
        domain=Domain.LLM_INFERENCE,
        difficulty=Difficulty.MEDIUM,
        config_id="384x6x2048_bf16",
        description="Row Softmax over [384, 6] logits + weighted reduction over [384, 6, 2048] expert outputs",
        tensors=[
            TensorContract("ExpertOut", (384, 6, 2048), DType.BF16, role="input", physical_strides=(12288, 2048, 1), alignment_bytes=128),
            TensorContract("Logits", (384, 6), DType.BF16, role="input", physical_strides=(6, 1), alignment_bytes=16),
            TensorContract("Out", (384, 2048), DType.BF16, role="output", physical_strides=(2048, 1), alignment_bytes=128),
        ],
        candidate_dags=[
            AlgorithmicDAG(
                dag_id="moe_softmax_combine",
                name="Fused Router Softmax + Expert Combine",
                description="Coalesced column-tiled weighted K=6 reduction",
                axes=[
                    AxisSpec("Tok", 384, AxisRole.PARALLEL, (1,)),
                    AxisSpec("Col", 2048, AxisRole.PARALLEL, (256, 512, 1024, 2048)),
                    AxisSpec("K", 6, AxisRole.REDUCTION, (6,), grid_parallel=False),
                ],
                stages=[
                    StageNode(
                        "weighted_combine", "Softmax(K=6) + Weighted Expert Sum", StageKind.REDUCTION_LOOP, ("Tok", "Col", "K"),
                        StageOpCounts(per_iter_ops={"vfma_f32": 2.0, "sfu_exp2": 2.0 / 2048.0, "cvt": 1.0}),
                        [
                            TensorAccessSpec("Logits", "read", ("Tok", "K")),
                            TensorAccessSpec("ExpertOut", "read", ("Tok", "K", "Col")),
                            TensorAccessSpec("Out", "write", ("Tok", "Col")),
                        ],
                    )
                ],
                block_threads_candidates=(128, 256),
                vector_width_bytes_candidates=(16, 8, 4),
                reduction_candidates=(ReductionPolicy.WAVE_SHUFFLE,),
                split_k_candidates=(1,),
            )
        ],
        numerical_contract=NumericalContract(min_mul_dtype=DType.BF16, min_acc_dtype=DType.FP32),
        execution_mode=ExecutionMode.STREAM_AMORTIZED,
    )
    rep5 = plat.evaluate_kernel(spec5)
    opt5 = rep5.optimal_strategy.strategy
    cands5 = [
        ("strategy_opt", "Col_tile=256, 16B uint4 (grid=3072, thr=128)", opt5),
        ("strategy_alt1", "Col_tile=1024, 16B uint4 (grid=768, thr=256)", replace(opt5, tile_sizes=(("Tok", 1), ("Col", 1024), ("K", 6)), block_threads=256, vector_width_bytes=16)),
        ("strategy_alt2", "Col_tile=512, 4B uint32 (grid=1536, thr=256)", replace(opt5, tile_sizes=(("Tok", 1), ("Col", 512), ("K", 6)), block_threads=256, vector_width_bytes=4)),
    ]

    # Op 6: GQA 8:1 Decode Attention [B=8, Hq=32, Hkv=4, Skv=1536, D=128] BF16
    spec6_base = make_attention_spec(
        op_id="ex_r2_op6_gqa_decode",
        name="GQA 8:1 Decode Attention [8, 32, 1, 128] Skv=1536 BF16",
        domain=Domain.LLM_INFERENCE,
        difficulty=Difficulty.COMPLEX,
        config_id="b8_hq32_hkv4_skv1536_bf16",
        description="GQA 8:1 Decode Split-KV FlashAttention with MMA_16x16x16 + BSM direct",
        batch=8,
        s_q=1,
        s_kv=1536,
        h_q=32,
        h_kv=4,
        head_dim=128,
        q_dtype=DType.BF16,
    )
    dag6 = spec6_base.candidate_dags[0]
    axes6 = [AxisSpec("S_kv", 1536, AxisRole.REDUCTION, (32, 64)) if a.name == "S_kv" else a for a in dag6.axes]
    dag6 = replace(dag6, axes=axes6, split_k_candidates=(1, 4, 8))
    spec6_tensors = [
        replace(t, physical_strides=tuple(math.prod(t.shape[i + 1:]) for i in range(len(t.shape))), alignment_bytes=128)
        for t in spec6_base.tensors
    ]
    spec6 = replace(spec6_base, tensors=spec6_tensors, candidate_dags=[dag6], execution_mode=ExecutionMode.STREAM_AMORTIZED)
    rep6 = plat.evaluate_kernel(spec6)
    opt6 = rep6.optimal_strategy.strategy
    cands6 = [
        ("strategy_opt", "split_k=8 + bsm_direct+xor s=2 (grid=256, 2 launches)", opt6),
        ("strategy_alt1", "split_k=1 + bsm_direct+xor s=2 (grid=32, 1 launch, CU under-util)", replace(opt6, reduction_policy=ReductionPolicy.WAVE_SHUFFLE, split_k=1)),
        ("strategy_alt2", "split_k=8 + ldg_sts s=1 (grid=256, 2 launches, unpipelined)", replace(opt6, pipeline_stages=1, wait_policy=WaitPolicy.IMMEDIATE, movement_engine=MovementEngine.LDG_STS)),
    ]

    return profile, [
        (1, spec1, rep1, cands1, {"atol": 2e-3, "rtol": 1.6e-2}),
        (2, spec2, rep2, cands2, {"atol": 2e-3, "rtol": 1.6e-2}),
        (3, spec3, rep3, cands3, {"atol": 1e-3, "rtol": 1.6e-2}),
        (4, spec4, rep4, cands4, {"atol": 2e-3, "rtol": 1.6e-2}),
        (5, spec5, rep5, cands5, {"atol": 2e-3, "rtol": 1.6e-2}),
        (6, spec6, rep6, cands6, {"atol": 2e-3, "rtol": 1.6e-2}),
    ]


def build_plan():
    sys.path.insert(0, str(ROOT))
    from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
    from perf_modeler.core.cost_estimator import evaluate_strategy_cost
    from perf_modeler.schemas.types import StageKind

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
            if num_launches == 1 and sigma.split_k > 1 and any(st.kind == StageKind.MMA_LOOP for st in dag.stages):
                num_launches = 2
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
            f"[Plan R2] Op{op_num} {spec.op_id} ({rep.valid_candidates_evaluated} valid): "
            + " | ".join(f"{c['key']}={c['predicted_body_us']}us (grid={c['grid_blocks']}x{c['block_threads']}, nl={c['num_launches']})" for c in cand_records),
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
        "suite_id": "explicit_dag_round2",
        "profile_id": profile.profile_id,
        "launch_overhead_device_us": one_dispatch,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cases": cases,
    }
    write_json(OUT / "plan_r2.json", plan_payload)


def compile_maca():
    gcc_major = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    cmd = [
        "mxcc", f"-gcc-version={gcc_major}", "-x", "maca", "-offload-arch=xcore1002",
        "-O3", "-std=c++17", "-ffp-contract=off", "-fPIC", "-shared",
        "c550_explicit_dag_r2.cu", "-lmcruntime", "-o", "libex_dag_r2.so",
    ]
    subprocess.run(cmd, check=True)


def run_container_benchmarks():
    import torch
    import torch.nn.functional as F
    from probe_trace_utils import profile as kineto_profile, representative

    plan = json.loads(Path("plan_r2.json").read_bytes())
    lib = ctypes.CDLL(str(Path("libex_dag_r2.so").resolve()))
    lib.ex_r2_launch.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.ex_r2_launch.restype = ctypes.c_int

    torch.manual_seed(2027)
    torch.cuda.manual_seed_all(2027)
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

        if op_num in (1, 2):
            rows, cols = (256, 1536) if op_num == 1 else (512, 4096)
            x = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16) * 0.8 + 0.1
            sc = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16) * 0.2
            sh = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16) * 0.1
            gt = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16) * 0.5
            rs = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16) * 0.5
            ws_t = torch.empty(rows * cols, device="cuda", dtype=torch.float32) if op_num == 1 else None
            out_buf = torch.empty(rows, cols, device="cuda", dtype=torch.bfloat16)

            def eager_fn(x=x, sc=sc, sh=sh, gt=gt, rs=rs):
                xf = x.float()
                m = xf.mean(dim=-1, keepdim=True)
                v = ((xf - m) ** 2).mean(dim=-1, keepdim=True)
                norm = (xf - m) * torch.rsqrt(v + 1e-6)
                mod = norm * (1.0 + sc.float()) + sh.float()
                return (rs.float() + gt.float() * F.silu(mod)).to(torch.bfloat16)

            xd = x.double()
            md = xd.mean(dim=-1, keepdim=True)
            vd = ((xd - md) ** 2).mean(dim=-1, keepdim=True)
            normd = (xd - md) * torch.rsqrt(vd + 1e-6)
            modd = normd * (1.0 + sc.double()) + sh.double()
            ref_fp32 = (rs.double() + gt.double() * F.silu(modd)).to(torch.bfloat16).float()
            p0, p1, p2, p3, p4 = x.data_ptr(), sc.data_ptr(), sh.data_ptr(), gt.data_ptr(), rs.data_ptr()
            ws = ws_t.data_ptr() if ws_t is not None else 0

        elif op_num == 3:
            x = torch.randn(640, 3072, device="cuda", dtype=torch.bfloat16)
            out_buf = torch.empty_like(x)

            def eager_fn(x=x):
                return F.softmax(x, dim=-1)

            ref_fp32 = F.softmax(x.double(), dim=-1).to(torch.bfloat16).float()
            p0, p1, p2, p3, p4, ws = x.data_ptr(), 0, 0, 0, 0, 0

        elif op_num == 4:
            qkv_pack = torch.randn(256, 6144, device="cuda", dtype=torch.bfloat16)
            q = qkv_pack[:, :4096].view(256, 32, 128)
            assert q.stride() == (6144, 128, 1) and q.data_ptr() % 128 == 0
            cos_t = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16) * 0.5
            sin_t = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16) * 0.5
            weight = torch.randn(128, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
            out_buf = torch.empty(256, 32, 128, device="cuda", dtype=torch.bfloat16)

            def eager_fn(q=q, cos_t=cos_t, sin_t=sin_t, weight=weight):
                qf = q.float()
                inv = torch.rsqrt((qf * qf).mean(dim=-1, keepdim=True) + 1e-6)
                h = qf * inv * weight.float()
                h1, h2 = h[..., :64], h[..., 64:]
                rot = torch.cat((-h2, h1), dim=-1)
                return (h * cos_t.float().unsqueeze(1) + rot * sin_t.float().unsqueeze(1)).to(torch.bfloat16)

            qd = q.double()
            invd = torch.rsqrt((qd * qd).mean(dim=-1, keepdim=True) + 1e-6)
            hd = qd * invd * weight.double()
            rot_d = torch.cat((-hd[..., 64:], hd[..., :64]), dim=-1)
            ref_fp32 = (hd * cos_t.double().unsqueeze(1) + rot_d * sin_t.double().unsqueeze(1)).to(torch.bfloat16).float()
            p0, p1, p2, p3, p4, ws = q.data_ptr(), cos_t.data_ptr(), sin_t.data_ptr(), weight.data_ptr(), 0, 0

        elif op_num == 5:
            expert_out = torch.randn(384, 6, 2048, device="cuda", dtype=torch.bfloat16) * 0.5
            logits = torch.randn(384, 6, device="cuda", dtype=torch.bfloat16)
            out_buf = torch.empty(384, 2048, device="cuda", dtype=torch.bfloat16)

            def eager_fn(expert_out=expert_out, logits=logits):
                probs = F.softmax(logits.float(), dim=-1).unsqueeze(-1)
                return (expert_out.float() * probs).sum(dim=1).to(torch.bfloat16)

            probs_d = F.softmax(logits.double(), dim=-1).unsqueeze(-1)
            ref_fp32 = (expert_out.double() * probs_d).sum(dim=1).to(torch.bfloat16).float()
            p0, p1, p2, p3, p4, ws = expert_out.data_ptr(), logits.data_ptr(), 0, 0, 0, 0

        elif op_num == 6:
            q = torch.randn(8, 32, 1, 128, device="cuda", dtype=torch.bfloat16) * 0.5
            k = torch.randn(8, 4, 1536, 128, device="cuda", dtype=torch.bfloat16) * 0.5
            v = torch.randn(8, 4, 1536, 128, device="cuda", dtype=torch.bfloat16) * 0.5
            ws_t = torch.empty(256 * 8 * 130, device="cuda", dtype=torch.float32)
            out_buf = torch.empty_like(q)

            def eager_fn(q=q, k=k, v=v):
                return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

            def compile_target_fn(q=q, k=k, v=v):
                return torch.ops.aten.scaled_dot_product_attention.default(q, k, v, enable_gqa=True)

            qd = q.double()
            kd = k.double().repeat_interleave(8, dim=1)
            vd = v.double().repeat_interleave(8, dim=1)
            att = torch.softmax((qd @ kd.transpose(-1, -2)) / math.sqrt(128.0), dim=-1)
            ref_fp32 = (att @ vd).to(torch.bfloat16).float()
            p0, p1, p2, p3, p4, ws = q.data_ptr(), k.data_ptr(), v.data_ptr(), 0, 0, ws_t.data_ptr()
        else:
            raise ValueError(op_num)

        compiled_fn = torch.compile(
            compile_target_fn if op_num == 6 else eager_fn,
            fullgraph=True,
            backend="inductor",
        )

        callables = {}
        checks = {}
        expected_geom = {}

        for cand in case["candidates"]:
            key = cand["key"]
            v_idx = cand["variant_idx"]
            gx = cand["grid_blocks"]
            bt = cand["block_threads"]

            def make_maca_runner(
                op_n=op_num, vi=v_idx, g=gx, b_thr=bt,
                a0=p0, a1=p1, a2=p2, a3=p3, a4=p4, w_s=ws, ob=out_buf
            ):
                def _run():
                    rc = lib.ex_r2_launch(
                        op_n, vi, g, b_thr,
                        ctypes.c_void_p(a0), ctypes.c_void_p(a1), ctypes.c_void_p(a2),
                        ctypes.c_void_p(a3), ctypes.c_void_p(a4),
                        ctypes.c_void_p(w_s), ctypes.c_void_p(ob.data_ptr()), stream_ptr,
                    )
                    if rc != 0:
                        raise RuntimeError(f"ex_r2_launch failed op={op_n} var={vi} rc={rc}")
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
            f"[C550 R2] {op_id}: "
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
        "suite_id": "explicit_dag_round2",
        "profile_id": plan["profile_id"],
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "device_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "physical_gpu": os.environ.get("EX_DAG_GPU"),
        "physical_pci": os.environ.get("EX_DAG_PCI"),
        "rows": results_rows,
    }
    write_json(Path("device_results_r2.json"), meta)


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
         "sh", "-ec", 'export PATH="/opt/conda/bin:$PATH"; /opt/conda/bin/python3 -B c550_explicit_dag_r2.py _compile'],
        check=True,
    )
    print("Compiled libex_dag_r2.so for xcore1002", flush=True)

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
        'export PATH="/opt/conda/bin:$PATH"; exec /opt/conda/bin/python3 -B c550_explicit_dag_r2.py _bench',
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

    plan_file = OUT / "plan_r2.json"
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

        host(f"docker cp {CONTAINER}:{CONTAINER_STAGE}/device_results_r2.json {HOST_STAGE}/device_results_r2.json")
        fleet("get", f"{HOST_STAGE}/device_results_r2.json", OUT / "results_r2.json")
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

    print(f"Saved Round 2 results to {OUT / 'results_r2.json'}", flush=True)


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
