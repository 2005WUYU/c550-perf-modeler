"""Read-only sanitized Partition W (154-program W3+W4) regression importer.

Constructs two strictly separated artifacts:
1. `partition_w_blind_manifest.json`:
   Hardware-agnostic `OperatorSpec` + declared/reconstructed `ProgramPlan` with
   deterministic salted opaque IDs and permuted candidate order. Contains ZERO
   timings, compiler register/occupancy metadata, external library baselines,
   previous v3 latency predictions, or `cand0..candN` rank identifiers.
2. `partition_w_scorer_key.json`:
   Sealed ground-truth timings, verification flags, baseline timings, and
   per-kernel compiled realization metadata keyed by `opaque_id` for the
   independent scorer and diagnostic attribution track.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from gpu_perf_sim.op_sim.plans import (
    DependencyEdge,
    GridPlan,
    InstructionGroup,
    KernelPlan,
    LiveValueEstimate,
    LoopPhase,
    MemoryAccess,
    ProgramPlan,
)
from gpu_perf_sim.op_sim.specs import (
    ExecutionContext,
    NumericalContract,
    OperatorSpec,
    TensorSpec,
    dtype_bitwidth,
)

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_V3_REPO_ROOT = PROJECT_ROOT.parent
DEFAULT_V3_LOCK1_DESIGN_PATH = (
    DEFAULT_V3_REPO_ROOT
    / "c550_machine_opt"
    / "profiles"
    / "manifests"
    / "v3_lock1_partition_w_design.json"
)
DEFAULT_V3_FROZEN_MANIFEST_PATH = (
    DEFAULT_V3_REPO_ROOT
    / "c550_machine_opt"
    / "profiles"
    / "manifests"
    / "v3_lock2_partition_w_frozen_manifest.json"
)
DEFAULT_V3_LIVE_RESULTS_PATH = (
    DEFAULT_V3_REPO_ROOT
    / "c550_machine_opt"
    / "live_probes"
    / "results"
    / "partition_w3_w4_live_codegen_gpu0.json"
)
DEFAULT_MANIFEST_OUT_DIR = PROJECT_ROOT / "validation" / "regression" / "manifests"

BLIND_MANIFEST_FILENAME = "partition_w_blind_manifest.json"
SCORER_KEY_FILENAME = "partition_w_scorer_key.json"
BLIND_OPAQUE_ID_SALT = "gpu_perf_sim_phase2_partition_w_blind_v1"

PROHIBITED_BLIND_TOKENS: Tuple[str, ...] = (
    "num_regs",
    "num_mt_regs",
    "num_st_regs",
    "mt_regs",
    "st_regs",
    "max_warps_per_peu",
    "occupancy",
    "active_blocks_per_cu",
    "blocks_per_cu",
    "t_body",
    "t_full",
    "measured",
    "median_us",
    "iqr_us",
    "v3_pred",
    "v3_111",
    "pred_body",
    "pred_full",
    "l_ref",
    "cand0",
    "cand1",
    "cand2",
    "cand3",
    "cand4",
    "cand5",
    "cand6",
    "cand7",
    "cand8",
    "cand9",
    "batch_n",
    "mcblas",
    "external_baseline",
    "regret",
    "spill",
    "private_size",
    "asm_summary",
    "runtime_kernel_attrs",
    "mandatory_realization",
    "mandatory_isa",
    "max_abs_err",
    "max_rel_err",
    "gpu_binary_timeout",
    "cu_rel_path",
    "cu_sha256",
    "c550",
    "bsm_direct",
    "bsm_bytes",
    "bsm_stage",
)

PROHIBITED_BLIND_REGEXES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("cand_rank_id", re.compile(r"cand\d+", re.IGNORECASE)),
    ("legacy_plan_kernel_id", re.compile(r"k0_\d+", re.IGNORECASE)),
    ("cu_source_filename", re.compile(r"\.cu(?:$|[^a-zA-Z0-9])", re.IGNORECASE)),
)

_CPP_TYPE_BYTES: Dict[str, int] = {
    "float": 4,
    "int": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "uint16_t": 2,
    "__half": 2,
    "__maca_bfloat16": 2,
    "uint4": 16,
    "float4": 16,
    "C550Vec4F32": 16,
    "C550Vec4I32": 16,
    "C550Vec2U32": 8,
    "uint2": 8,
    "float2": 8,
    "int64_t": 8,
    "uint64_t": 8,
}


def _elem_bytes(dtype: str) -> int:
    return dtype_bitwidth(dtype) // 8


def build_partition_w_operator_specs() -> Dict[str, OperatorSpec]:
    """Construct hardware-agnostic OperatorSpec definitions for all 22 W3+W4 cases."""
    specs: Dict[str, OperatorSpec] = {}

    def _add_contraction(cid: str, m: int, n: int, k: int, dt: str) -> None:
        eb = _elem_bytes(dt)
        specs[cid] = OperatorSpec(
            operator_id=cid,
            family="contraction",
            tensors=(
                TensorSpec("A", (m, k), dt, is_input=True, is_output=False),
                TensorSpec("B", (n, k), dt, is_input=True, is_output=False),
                TensorSpec("C", (m, n), dt, is_input=False, is_output=True),
            ),
            params={
                "M": m,
                "N": n,
                "K": k,
                "trans_a": False,
                "trans_b": True,
                "contraction_kind": "nt_row_major",
            },
            numerical_contract=NumericalContract(
                compute_dtype=dt,
                accum_dtype="fp32",
                output_dtype=dt,
            ),
            compulsory_flops=2 * m * n * k,
            compulsory_read_bytes=(m * k + n * k) * eb,
            compulsory_write_bytes=m * n * eb,
        )

    _add_contraction("w3_gemm_fp16_1x6144x4096", 1, 6144, 4096, "fp16")
    _add_contraction("w3_gemm_bf16_6x4096x6144", 6, 4096, 6144, "bf16")
    _add_contraction("w3_gemm_fp16_12x3072x4096", 12, 3072, 4096, "fp16")
    _add_contraction("w3_gemm_bf16_16x6144x2048", 16, 6144, 2048, "bf16")
    _add_contraction("w3_gemm_fp32_4x4096x2048", 4, 4096, 2048, "fp32")

    def _add_row_norm(cid: str, rows: int, cols: int, mode: str, dt: str) -> None:
        eb = _elem_bytes(dt)
        if mode == "rms":
            specs[cid] = OperatorSpec(
                operator_id=cid,
                family="norm_fused",
                tensors=(
                    TensorSpec("X", (rows, cols), dt, is_input=True, is_output=False),
                    TensorSpec("G", (cols,), dt, is_input=True, is_output=False),
                    TensorSpec("Y", (rows, cols), dt, is_input=False, is_output=True),
                ),
                params={"rows": rows, "cols": cols, "norm_kind": "rmsnorm", "eps": 1e-6},
                numerical_contract=NumericalContract(dt, "fp32", dt),
                compulsory_flops=rows * (4 * cols + 2),
                compulsory_read_bytes=(rows * cols + cols) * eb,
                compulsory_write_bytes=rows * cols * eb,
            )
        elif mode == "layernorm":
            specs[cid] = OperatorSpec(
                operator_id=cid,
                family="norm_fused",
                tensors=(
                    TensorSpec("X", (rows, cols), dt, is_input=True, is_output=False),
                    TensorSpec("G", (cols,), dt, is_input=True, is_output=False),
                    TensorSpec("B", (cols,), dt, is_input=True, is_output=False),
                    TensorSpec("Y", (rows, cols), dt, is_input=False, is_output=True),
                ),
                params={"rows": rows, "cols": cols, "norm_kind": "layernorm", "eps": 1e-5},
                numerical_contract=NumericalContract(dt, "fp32", dt),
                compulsory_flops=rows * (8 * cols + 3),
                compulsory_read_bytes=(rows * cols + 2 * cols) * eb,
                compulsory_write_bytes=rows * cols * eb,
            )
        else:
            specs[cid] = OperatorSpec(
                operator_id=cid,
                family="reduction",
                tensors=(
                    TensorSpec("X", (rows, cols), dt, is_input=True, is_output=False),
                    TensorSpec("Y", (rows, cols), dt, is_input=False, is_output=True),
                ),
                params={"rows": rows, "cols": cols, "reduction_kind": "softmax"},
                numerical_contract=NumericalContract(dt, "fp32", dt),
                compulsory_flops=rows * (5 * cols),
                compulsory_read_bytes=rows * cols * eb,
                compulsory_write_bytes=rows * cols * eb,
            )

    _add_row_norm("w3_rmsnorm_fp32_96x12288", 96, 12288, "rms", "fp32")
    _add_row_norm("w3_layernorm_fp32_24x49152", 24, 49152, "layernorm", "fp32")
    _add_row_norm("w3_softmax_fp32_128x8192", 128, 8192, "softmax", "fp32")
    _add_row_norm("w4_multihead_qk_rmsnorm_9600x128", 9600, 128, "rms", "bf16")

    def _add_mixed_red(cid: str, tokens: int, e_dim: int, col_dim: int, gated: str, fam: str) -> None:
        act_flops = 4 if gated == "swiglu" else 6
        specs[cid] = OperatorSpec(
            operator_id=cid,
            family=fam,
            tensors=(
                TensorSpec("U", (tokens, e_dim, col_dim), "bf16", is_input=True, is_output=False),
                TensorSpec("V", (tokens, e_dim, col_dim), "bf16", is_input=True, is_output=False),
                TensorSpec("W", (tokens, e_dim), "fp32", is_input=True, is_output=False),
                TensorSpec("Y", (tokens, col_dim), "bf16", is_input=False, is_output=True),
            ),
            params={
                "tokens": tokens,
                "reduction_ways": e_dim,
                "cols": col_dim,
                "gated_activation": gated,
            },
            numerical_contract=NumericalContract("fp32", "fp32", "bf16"),
            compulsory_flops=tokens * e_dim * col_dim * (act_flops + 3),
            compulsory_read_bytes=tokens * e_dim * col_dim * 2 * 2 + tokens * e_dim * 4,
            compulsory_write_bytes=tokens * col_dim * 2,
        )

    _add_mixed_red("w3_mixed_red_bf16_256x5x1536", 256, 5, 1536, "swiglu", "reduction")
    _add_mixed_red("w3_mixed_red_bf16_512x10x1024", 512, 10, 1024, "swiglu", "reduction")
    _add_mixed_red("w3_mixed_red_bf16_320x14x768", 320, 14, 768, "swiglu", "reduction")
    _add_mixed_red("w3_mixed_red_bf16_384x6x640", 384, 6, 640, "swiglu", "reduction")
    _add_mixed_red("w4_moe_swiglu_combine_top6_320x6x1280", 320, 6, 1280, "swiglu", "moe_combine")
    _add_mixed_red("w4_moe_geglu_combine_top5_448x5x1024", 448, 5, 1024, "geglu", "moe_combine")

    def _add_gqa(cid: str, b: int, h_kv: int, group_ratio: int, sq: int, skv: int, d: int) -> None:
        h_q = h_kv * group_ratio
        qk_pv_flops = 4 * b * h_q * sq * skv * d
        softmax_flops = 5 * b * h_q * sq * skv
        specs[cid] = OperatorSpec(
            operator_id=cid,
            family="attention",
            tensors=(
                TensorSpec("Q", (b, h_q, sq, d), "bf16", is_input=True, is_output=False),
                TensorSpec("K", (b, h_kv, skv, d), "bf16", is_input=True, is_output=False),
                TensorSpec("V", (b, h_kv, skv, d), "bf16", is_input=True, is_output=False),
                TensorSpec("O", (b, h_q, sq, d), "bf16", is_input=False, is_output=True),
            ),
            params={
                "batch_size": b,
                "num_q_heads": h_q,
                "num_kv_heads": h_kv,
                "group_ratio": group_ratio,
                "seq_len_q": sq,
                "seq_len_kv": skv,
                "head_dim": d,
                "is_causal": False,
            },
            numerical_contract=NumericalContract("bf16", "fp32", "bf16"),
            compulsory_flops=qk_pv_flops + softmax_flops,
            compulsory_read_bytes=(b * h_q * sq * d + 2 * b * h_kv * skv * d) * 2,
            compulsory_write_bytes=(b * h_q * sq * d) * 2,
        )

    _add_gqa("w4_gqa_3to1_kv2560_bf16", 2, 4, 3, 64, 2560, 128)
    _add_gqa("w4_gqa_8to1_kv3072_bf16", 2, 4, 8, 64, 3072, 128)

    # w4_strided_rope_kv_scatter_aligned
    t_rope, h_rope, d_rope = 512, 8, 64
    specs["w4_strided_rope_kv_scatter_aligned"] = OperatorSpec(
        operator_id="w4_strided_rope_kv_scatter_aligned",
        family="elementwise_fused",
        tensors=(
            TensorSpec("X", (t_rope, h_rope, d_rope), "bf16", is_input=True, is_output=False),
            TensorSpec("Cos", (t_rope, d_rope), "fp32", is_input=True, is_output=False),
            TensorSpec("Sin", (t_rope, d_rope), "fp32", is_input=True, is_output=False),
            TensorSpec("Slot", (t_rope,), "int32", is_input=True, is_output=False),
            TensorSpec(
                "KV_cache",
                (t_rope, h_rope, d_rope),
                "bf16",
                strides=(2048, 256, 1),
                layout="strided",
                alignment_bytes=128,
                is_input=False,
                is_output=True,
            ),
        ),
        params={
            "tokens": t_rope,
            "heads": h_rope,
            "head_dim": d_rope,
            "op_kind": "strided_rope_kv_scatter",
            "slot_is_permutation": True,
        },
        numerical_contract=NumericalContract("fp32", "fp32", "bf16"),
        compulsory_flops=t_rope * h_rope * d_rope * 3,
        compulsory_read_bytes=(t_rope * h_rope * d_rope * 2) + (2 * t_rope * d_rope * 4) + (t_rope * 4),
        compulsory_write_bytes=t_rope * h_rope * d_rope * 2,
    )

    # w4_weighted_gather_layernorm_bf16
    m_wg, l_wg, v_wg, d_wg = 512, 16, 4096, 256
    specs["w4_weighted_gather_layernorm_bf16"] = OperatorSpec(
        operator_id="w4_weighted_gather_layernorm_bf16",
        family="gather_norm",
        tensors=(
            TensorSpec("Table", (v_wg, d_wg), "bf16", is_input=True, is_output=False),
            TensorSpec("Idx", (m_wg, l_wg), "int32", is_input=True, is_output=False),
            TensorSpec("Wgt", (m_wg, l_wg), "fp32", is_input=True, is_output=False),
            TensorSpec("Gamma", (d_wg,), "fp32", is_input=True, is_output=False),
            TensorSpec("Out", (m_wg, d_wg), "bf16", is_input=False, is_output=True),
        ),
        params={
            "rows": m_wg,
            "bag_length": l_wg,
            "vocab_rows": v_wg,
            "cols": d_wg,
            "eps": 1e-5,
            "nominal_gather_read_bytes": m_wg * l_wg * d_wg * 2,
        },
        numerical_contract=NumericalContract("fp32", "fp32", "bf16"),
        compulsory_flops=m_wg * (2 * l_wg * d_wg + 7 * d_wg + 3),
        # Strict lower bound on unconstrained [0, V-1] index table requires at least 1 distinct row
        compulsory_read_bytes=(m_wg * l_wg * 4) + (m_wg * l_wg * 4) + (d_wg * 4) + (d_wg * 2),
        compulsory_write_bytes=m_wg * d_wg * 2,
    )

    # w4_dit_adaln_gelu_res_bf16
    b_dit, s_dit, d_dit = 16, 256, 1536
    specs["w4_dit_adaln_gelu_res_bf16"] = OperatorSpec(
        operator_id="w4_dit_adaln_gelu_res_bf16",
        family="elementwise_fused",
        tensors=(
            TensorSpec("X", (b_dit, s_dit, d_dit), "bf16", is_input=True, is_output=False),
            TensorSpec("Res", (b_dit, s_dit, d_dit), "bf16", is_input=True, is_output=False),
            TensorSpec("Scale", (b_dit, d_dit), "bf16", is_input=True, is_output=False),
            TensorSpec("Shift", (b_dit, d_dit), "bf16", is_input=True, is_output=False),
            TensorSpec("Gate", (b_dit, d_dit), "bf16", is_input=True, is_output=False),
            TensorSpec("Y", (b_dit, s_dit, d_dit), "bf16", is_input=False, is_output=True),
        ),
        params={
            "batch_size": b_dit,
            "seq_len": s_dit,
            "cols": d_dit,
            "op_kind": "adaln_tanh_gelu_residual",
        },
        numerical_contract=NumericalContract("fp32", "fp32", "bf16"),
        compulsory_flops=b_dit * s_dit * d_dit * 10,
        compulsory_read_bytes=(2 * b_dit * s_dit * d_dit + 3 * b_dit * d_dit) * 2,
        compulsory_write_bytes=(b_dit * s_dit * d_dit) * 2,
    )

    # w4_softcap_online_softmax_fp32
    r_sc, c_sc = 256, 4096
    specs["w4_softcap_online_softmax_fp32"] = OperatorSpec(
        operator_id="w4_softcap_online_softmax_fp32",
        family="reduction",
        tensors=(
            TensorSpec("X", (r_sc, c_sc), "fp32", is_input=True, is_output=False),
            TensorSpec("Y", (r_sc, c_sc), "fp32", is_input=False, is_output=True),
        ),
        params={"rows": r_sc, "cols": c_sc, "reduction_kind": "softcap_softmax", "softcap": 30.0},
        numerical_contract=NumericalContract("fp32", "fp32", "fp32"),
        compulsory_flops=r_sc * c_sc * 8,
        compulsory_read_bytes=r_sc * c_sc * 4,
        compulsory_write_bytes=r_sc * c_sc * 4,
    )

    # w4_gated_residual_rmsnorm_bf16
    r_gr, c_gr = 512, 3072
    specs["w4_gated_residual_rmsnorm_bf16"] = OperatorSpec(
        operator_id="w4_gated_residual_rmsnorm_bf16",
        family="norm_fused",
        tensors=(
            TensorSpec("X", (r_gr, c_gr), "bf16", is_input=True, is_output=False),
            TensorSpec("Res", (r_gr, c_gr), "bf16", is_input=True, is_output=False),
            TensorSpec("Gate", (r_gr, c_gr), "bf16", is_input=True, is_output=False),
            TensorSpec("Gamma", (c_gr,), "bf16", is_input=True, is_output=False),
            TensorSpec("Y", (r_gr, c_gr), "bf16", is_input=False, is_output=True),
        ),
        params={
            "rows": r_gr,
            "cols": c_gr,
            "norm_kind": "gated_residual_rmsnorm",
            "eps": 1e-6,
            "gate_activation": "silu",
        },
        numerical_contract=NumericalContract("fp32", "fp32", "bf16"),
        compulsory_flops=r_gr * (10 * c_gr + 2),
        compulsory_read_bytes=(3 * r_gr * c_gr + c_gr) * 2,
        compulsory_write_bytes=r_gr * c_gr * 2,
    )

    return specs


def _sanitize_movement_mode(raw_me: str) -> str:
    if raw_me == "bsm_direct":
        return "async_global_to_shared"
    if raw_me == "ldg_sts":
        return "sync_global_to_shared"
    return "direct_global_to_register"


def _sanitize_rewrites(raw_rewrites: Sequence[str]) -> Tuple[str, ...]:
    out: List[str] = []
    for rw in raw_rewrites:
        if rw == "bsm_stage":
            out.append("shared_stage")
        else:
            out.append(str(rw))
    return tuple(out)


def _extract_cu_kernels_facts(cu_text: str) -> Dict[str, Any]:
    """Read-only structural extraction from frozen C++ source (ZERO compiled/timing metadata)."""
    tmps = [
        (m.group(1), int(m.group(2)))
        for m in re.finditer(r"mcMalloc\(&(d_tmp\d+),\s*(\d+)ULL\)", cu_text)
    ]
    launches = [
        (int(m.group(2)), int(m.group(5)), int(m.group(8)))
        for m in re.finditer(
            r"(c550_k_\d+)<<<dim3\((\d+),\s*(\d+),\s*(\d+)\),\s*dim3\((\d+),\s*(\d+),\s*(\d+)\),\s*(\d+)",
            cu_text,
        )
    ]
    ks = list(
        re.finditer(
            r'extern "C" __global__ __launch_bounds__\((\d+)\) void (c550_k_\d+)\(([^)]*)\)\s*\{',
            cu_text,
        )
    )
    kernels_info: List[Dict[str, Any]] = []
    for idx, km in enumerate(ks):
        start = km.end()
        end = ks[idx + 1].start() if idx + 1 < len(ks) else cu_text.find("#include <algorithm>", start)
        body = cu_text[start:end]
        grid_ctas, block_threads, dyn_smem = launches[idx]

        m_rg = re.search(
            r"const int64_t _par_vol = (\d+)LL;\s*const int64_t _row_groups = \(_par_vol \+ (\d+)LL - 1LL\) / \2LL;",
            body,
        )
        m_tot_cta = re.search(r"const int64_t (_total_tasks|_par_vol|_rows|_total_tiles) = (\d+)LL;", body)
        m_tot_thr = re.search(r"const int64_t (_total_v|_total_vec|_total) = (\d+)LL;", body)
        if m_rg:
            par_vol = int(m_rg.group(1))
            rows_per_cta = int(m_rg.group(2))
            cta_tasks = (par_vol + rows_per_cta - 1) // rows_per_cta
            thr_tasks = cta_tasks * block_threads
            productive_ctas = min(grid_ctas, cta_tasks)
            task_kind = "row_group"
        elif m_tot_cta:
            cta_tasks = int(m_tot_cta.group(2))
            thr_tasks = cta_tasks * block_threads
            rows_per_cta = 1
            productive_ctas = min(grid_ctas, cta_tasks)
            task_kind = m_tot_cta.group(1)
        elif m_tot_thr:
            thr_tasks = int(m_tot_thr.group(2))
            rows_per_cta = 1
            cta_tasks = (thr_tasks + block_threads - 1) // block_threads
            productive_ctas = min(grid_ctas, cta_tasks)
            task_kind = m_tot_thr.group(1)
        else:
            raise ValueError(f"Unable to parse task count in kernel index {idx}")

        smem_static_bytes = 0
        for sm in re.finditer(r"__shared__\s+(?:__align__\(\d+\)\s+)?(\w+)\s+\w+\[(\d+)\];", body):
            tname, arr_len = sm.group(1), int(sm.group(2))
            smem_static_bytes += _CPP_TYPE_BYTES[tname] * arr_len

        syncthreads_cnt = body.count("__syncthreads()") + body.count("__builtin_mxc_barrier_inst()")
        shuffle_calls = len(re.findall(r"c550_wave_shfl_xor", body))
        uses_async_smem = "c550_ldg_b128_bsm" in body
        red_lambdas = [
            (mr.group(1), int(mr.group(2)))
            for mr in re.finditer(r"for \(int64_t (_red_\w+) = 0; \1 < (\d+)LL; \+\+\1\)", body)
        ]

        m_bm = re.search(r"_m_base = _tm \* (\d+)LL;", body)
        m_bn = re.search(r"_n_base = _tn \* (\d+)LL;", body)
        m_ks = re.search(r"_k_step = (\d+)LL;", body)
        m_pf = re.search(r"for \(int _pf = 0; _pf < (\d+); \+\+_pf\)", body)
        m_kt_step = re.search(r"_a_ld_base\[_c\] \+ \(_k_start \+ \(_kt \+ 1\) \* (\d+)\)", body)
        m_kb_step = re.search(r"_kb \+= (\d+)LL", body)
        m_bq = re.search(r"_q_base = _qt \* (\d+)LL;", body)
        m_bkv = re.search(r"_kv_base \+= (\d+)LL", body)
        m_mc = re.search(r"for \(int _mc = 0; _mc < (\d+); \+\+_mc\)", body)
        m_bch = re.search(r"_b_ld_base\[(\d+)\]", body)
        m_rdiv = re.search(r"const int _row = _v / (\d+);", body)
        m_kp = re.search(r"for \(int _kp = 0; _kp < (\d+); \+\+_kp\)", body)
        m_tsb = re.search(r"const int _nl = _eb % (\d+);", body) if "_sb_u16" in body else None
        m_apf = re.search(r"float _a_pf\[(\d+)\]\[(\d+)\]\[(\d+)\]", body)
        m_bpf = re.search(r"float _b_pf\[(\d+)\]\[(\d+)\]\[(\d+)\]", body)
        m_kl = re.search(r"_k_lane = _lane % (\d+);", body)

        # Declared local array float-equivalent register words
        local_array_words = 0
        for am in re.finditer(
            r"^\s*(?:const\s+)?(float|C550Vec4F32|C550Vec2U32|uint4|uint2|uint16_t)\s+(_acc|_a_pf|_b_pf|_ret_reg|_let_v_0|_o_frag|_s_frag|_p_frag|_qd|_b_vecs|_af0|_af1)\b([^;]*);",
            body,
            flags=re.MULTILINE,
        ):
            btype, _, dims_str = am.group(1), am.group(2), am.group(3)
            dims = [int(d) for d in re.findall(r"\[(\d+)\]", dims_str)]
            cnt = 1
            for d in dims:
                cnt *= d
            words_per_elem = max(1, _CPP_TYPE_BYTES[btype] // 4)
            local_array_words += cnt * words_per_elem

        kernels_info.append(
            {
                "grid_ctas": grid_ctas,
                "block_threads": block_threads,
                "dyn_smem_bytes": dyn_smem,
                "cta_tasks": cta_tasks,
                "thr_tasks": thr_tasks,
                "rows_per_cta": rows_per_cta,
                "productive_ctas": productive_ctas,
                "task_kind": task_kind,
                "smem_static_bytes": smem_static_bytes,
                "syncthreads_cnt": syncthreads_cnt,
                "shuffle_calls": shuffle_calls,
                "uses_async_smem": uses_async_smem,
                "red_lambdas": red_lambdas,
                "tile_m": int(m_bm.group(1)) if m_bm else None,
                "tile_n": int(m_bn.group(1)) if m_bn else None,
                "k_step": int(m_ks.group(1)) if m_ks else None,
                "pf_unroll": int(m_pf.group(1)) if m_pf else 1,
                "kt_step": int(m_kt_step.group(1)) if m_kt_step else None,
                "kb_step": int(m_kb_step.group(1)) if m_kb_step else None,
                "tile_q": int(m_bq.group(1)) if m_bq else None,
                "tile_kv": int(m_bkv.group(1)) if m_bkv else None,
                "mc_trips": int(m_mc.group(1)) if m_mc else 1,
                "b_ld_ch": int(m_bch.group(1)) if m_bch else 0,
                "row_div": int(m_rdiv.group(1)) if m_rdiv else 0,
                "kp_trips": int(m_kp.group(1)) if m_kp else 0,
                "unused_vec_loop": "_k_aligned_end_unused" in body,
                "transposed_sb_cols": int(m_tsb.group(1)) if m_tsb else 0,
                "a_pf_shape": tuple(int(x) for x in m_apf.groups()) if m_apf else None,
                "b_pf_shape": tuple(int(x) for x in m_bpf.groups()) if m_bpf else None,
                "k_lanes": int(m_kl.group(1)) if m_kl else None,
                "has_let_v0_retain": ("_let_v_0[" in body or "_ret_reg[" in body),
                "uses_uint4_loads": "reinterpret_cast<const uint4*>" in body,
                "scalar_arg_t0_reread": "arg_t0[((" in body,
                "local_array_words": local_array_words,
            }
        )

    return {"scratch_buffers": tmps, "kernels": kernels_info}


def _classify_declaration_only(
    op_spec: OperatorSpec,
    strategy_sig: Mapping[str, Any],
) -> Tuple[bool, str]:
    """Determine objectively whether (OperatorSpec, strategy_sig) alone uniquely specifies the program."""
    split_k = int(strategy_sig["split_k"])
    rewrites = set(strategy_sig.get("rewrites", ()))
    if split_k > 1:
        return False, "undisclosed_secondary_kernel_and_split_schedule_in_frozen_source"
    if "bsm_stage" in rewrites:
        return False, "undisclosed_shared_staging_pass2_global_reread_in_frozen_source"
    if op_spec.family == "contraction":
        return False, "undisclosed_contraction_tile_and_prefetch_parameters_in_frozen_source"
    if op_spec.family == "attention":
        return False, "undisclosed_attention_tile_and_productive_cta_mask_in_frozen_source"
    return True, "complete_from_declared_strategy"


def _build_contraction_plan(
    opaque_id: str,
    op_spec: OperatorSpec,
    sig: Mapping[str, Any],
    cu_facts: Mapping[str, Any],
) -> Tuple[KernelPlan, ...]:
    m = int(op_spec.params["M"])
    n = int(op_spec.params["N"])
    k = int(op_spec.params["K"])
    dt = op_spec.numerical_contract.compute_dtype
    eb = _elem_bytes(dt)
    split_k = int(sig["split_k"])
    unit = str(sig["primary_unit"])
    k0_f = cu_facts["kernels"][0]

    grid0 = int(k0_f["grid_ctas"])
    bt0 = int(k0_f["block_threads"])
    prod0 = int(k0_f["productive_ctas"])
    waves0 = max(1, bt0 // 64)
    tile_n = int(k0_f["tile_n"] or max(16, n // max(1, grid0 // split_k)))
    tile_m = int(k0_f["tile_m"] or m)
    k_per_split = (k + split_k - 1) // split_k

    is_mma = unit.startswith("mma")
    mc_trips = int(k0_f.get("mc_trips") or 1)
    trans_cols = int(k0_f.get("transposed_sb_cols") or 0)
    uses_staged_smem = bool(is_mma and (k0_f["uses_async_smem"] or k0_f["smem_static_bytes"] >= 4096 or trans_cols > 0))
    if k0_f["uses_async_smem"]:
        staging_mode: Optional[str] = "async_global_to_shared"
    elif uses_staged_smem:
        staging_mode = "sync_global_to_shared"
    else:
        staging_mode = None

    vec_b = 16
    epilogue_shfl_dep = 0
    epilogue_shfl_cnt = 0
    epilogue_reduce_extra_ops = 0
    kl = 1
    rows_per_lane = min(m, tile_m)
    cols_per_lane = max(1, tile_n // 64)
    if is_mma:
        unvec = bool(k0_f.get("unused_vec_loop", False))
        if uses_staged_smem and trans_cols > 0:
            step_k = 32
            iters = max(1, k_per_split // step_k) * mc_trips
            mma_per_wave_iter = max(
                1, (max(16, tile_m) // 16) * max(1, (tile_n // waves0) // 16) * max(1, step_k // 16)
            )
            vec_b = eb
            cta_span_b = max(eb, (64 // trans_cols) * eb)
            indep_groups = 1
            insts0: Tuple[InstructionGroup, ...] = (
                InstructionGroup("stage_pack_alu", "alu", 160.0, "lane_step", "int32", 16, waves0),
                InstructionGroup("smem_frag_lds", "shared_load", 4.0, "lane_step", "b128", 2, waves0),
                InstructionGroup(
                    group_id="main_mma",
                    op_class="mma",
                    count_per_wave=float(mma_per_wave_iter),
                    unit_kind="matrix_wave_inst",
                    dtype=dt,
                    dependency_depth=mma_per_wave_iter,
                    active_waves_per_cta=waves0,
                ),
            )
        elif uses_staged_smem:
            rdiv = int(k0_f.get("row_div") or 8)
            b_ch = int(k0_f.get("b_ld_ch") or 2)
            step_k = int(k0_f["kt_step"] or k0_f["kb_step"] or (rdiv * max(1, 16 // eb)))
            iters = max(1, k_per_split // step_k) * mc_trips
            kp_trips = int(k0_f.get("kp_trips") or max(1, step_k // 32))
            mma_per_wave_iter = max(
                1, (max(16, tile_m) // 16) * max(1, (tile_n // waves0) // 16) * max(1, step_k // 16)
            )
            vec_b = 16
            cta_span_b = rdiv * 16
            indep_groups = max(1, b_ch)
            insts0 = (
                InstructionGroup(
                    "smem_frag_lds",
                    "shared_load",
                    float(2 * kp_trips),
                    "lane_step",
                    "b128",
                    kp_trips,
                    waves0,
                ),
                InstructionGroup(
                    group_id="main_mma",
                    op_class="mma",
                    count_per_wave=float(mma_per_wave_iter),
                    unit_kind="matrix_wave_inst",
                    dtype=dt,
                    dependency_depth=mma_per_wave_iter,
                    active_waves_per_cta=waves0,
                ),
            )
        elif unvec:
            step_k = 16
            iters = max(1, k_per_split // step_k) * mc_trips
            mma_per_wave_iter = max(
                1, (max(16, tile_m) // 16) * max(1, (tile_n // waves0) // 16) * max(1, step_k // 16)
            )
            vec_b = eb
            cta_span_b = 4 * eb
            indep_groups = 1
            insts0 = (
                InstructionGroup("reg_pack_alu", "alu", 160.0, "lane_step", "int32", 16, waves0),
                InstructionGroup(
                    group_id="main_mma",
                    op_class="mma",
                    count_per_wave=float(mma_per_wave_iter),
                    unit_kind="matrix_wave_inst",
                    dtype=dt,
                    dependency_depth=mma_per_wave_iter,
                    active_waves_per_cta=waves0,
                ),
            )
        else:
            step_k = int(k0_f["kb_step"] or 32)
            iters = max(1, k_per_split // step_k) * mc_trips
            mma_per_wave_iter = max(
                1, (max(16, tile_m) // 16) * max(1, (tile_n // waves0) // 16) * max(1, step_k // 16)
            )
            vec_b = 16
            cta_span_b = 64
            indep_groups = max(1, (tile_n // waves0) // 16)
            insts0 = (
                InstructionGroup(
                    group_id="main_mma",
                    op_class="mma",
                    count_per_wave=float(mma_per_wave_iter),
                    unit_kind="matrix_wave_inst",
                    dtype=dt,
                    dependency_depth=mma_per_wave_iter,
                    active_waves_per_cta=waves0,
                ),
            )
        acc_words = max(4, mma_per_wave_iter * 2)
        frag_words = 8 if uses_staged_smem else 12
        pf_words = 0 if uses_staged_smem else 8
        red_words = 0
        barriers_iter = 1 if uses_staged_smem else 0
        shuffles_iter = 0
        b_issued_per_cta = tile_n * k_per_split * eb * mc_trips
        a_issued_per_cta = min(m, tile_m) * k_per_split * eb
    else:
        pf_u = int(k0_f["pf_unroll"] or 1)
        kl = int(k0_f.get("k_lanes") or 8)
        apf = k0_f.get("a_pf_shape")
        bpf = k0_f.get("b_pf_shape")
        vec_elems = int(bpf[2]) if bpf else max(1, 16 // eb)
        cols_per_lane = int(bpf[1]) if bpf else max(1, tile_n // max(1, 64 // kl))
        rows_per_lane = int(apf[1]) if apf else min(m, tile_m)
        raw_k_step = int(k0_f["k_step"] or (waves0 * kl * vec_elems))
        step_k = raw_k_step * pf_u
        iters = max(1, k_per_split // step_k) * mc_trips
        fma_per_lane_iter = cols_per_lane * vec_elems * pf_u * rows_per_lane
        vfma_inst_list: List[InstructionGroup] = []
        if eb == 2:
            vfma_inst_list.append(
                InstructionGroup(
                    group_id="unpack_cvt",
                    op_class="cvt",
                    count_per_wave=float((rows_per_lane + cols_per_lane) * vec_elems * pf_u),
                    unit_kind="lane_step",
                    dtype="fp16" if dt == "fp16" else "bf16",
                    dependency_depth=2,
                    active_waves_per_cta=waves0,
                )
            )
        vfma_inst_list.append(
            InstructionGroup(
                group_id="main_vfma",
                op_class="fma",
                count_per_wave=float(fma_per_lane_iter),
                unit_kind="lane_step",
                dtype="fp32",
                dependency_depth=max(1, vec_elems * pf_u),
                active_waves_per_cta=waves0,
            )
        )
        insts0 = tuple(vfma_inst_list)
        acc_words = cols_per_lane * rows_per_lane
        frag_words = vec_elems * rows_per_lane * pf_u
        pf_words = cols_per_lane * vec_elems * pf_u
        red_words = 2
        barriers_iter = 0
        shuffles_iter = 0
        wave_row_span_b = kl * 16
        cta_span_b = wave_row_span_b if wave_row_span_b < 128 else (raw_k_step * eb)
        indep_groups = min(8, max(1, cols_per_lane * pf_u))
        b_issued_per_cta = tile_n * k_per_split * eb * mc_trips
        a_issued_per_cta = min(m, tile_m) * k_per_split * eb
        epilogue_shfl_dep = max(1, int(round(math.log2(max(2, kl))))) if kl > 1 else 0
        n_independent_acc = rows_per_lane * cols_per_lane
        epilogue_shfl_cnt = n_independent_acc * epilogue_shfl_dep
        epilogue_reduce_extra_ops = epilogue_shfl_cnt + (waves0 if waves0 > 1 else 0) * max(1, (rows_per_lane * tile_n) // max(1, bt0))

    row_pitch = k * eb
    n_tiles = max(1, (n + tile_n - 1) // tile_n)
    m_tiles = max(1, (m + tile_m - 1) // tile_m)
    logical_shape0 = (m_tiles * n_tiles, split_k) if split_k > 1 else (m_tiles * n_tiles,)
    mapping0 = "split_fastest" if split_k > 1 else "tile_fastest"
    pat_b = ("swizzled" if trans_cols == 0 else "strided") if uses_staged_smem else "strided"
    declared_scratch_alloc_bytes = (
        int(cu_facts["scratch_buffers"][0][1])
        if (split_k > 1 and cu_facts["scratch_buffers"])
        else (m * n * split_k * 4 if split_k > 1 else 0)
    )

    mem_a = MemoryAccess(
        access_id="read_A",
        allocation_id="A",
        direction="staged_global_to_shared" if uses_staged_smem else "read",
        element_bytes=eb,
        vector_bytes_per_lane=vec_b,
        lane_address_pattern=("swizzled" if trans_cols == 0 else "strided") if uses_staged_smem else "broadcast",
        active_lanes_per_wave=min(64, max(8, min(m, tile_m) * 8)),
        row_pitch_bytes=row_pitch,
        cta_contiguous_span_bytes=min(row_pitch, cta_span_b),
        wave_stride_bytes=min(row_pitch, max(vec_b, cta_span_b // waves0)),
        cta_stride_bytes=k_per_split * eb if split_k > 1 else row_pitch,
        unique_bytes=m * k * eb,
        allocated_bytes=m * k * eb,
        issued_bytes_per_cta=a_issued_per_cta,
        issued_byte_scope="per_cta_per_phase",
        buffer_id="smem_stage_a" if uses_staged_smem else "",
        access_role="payload",
        independent_load_groups=1,
        broadcast_factor=float(n_tiles),
        allocation_ownership="input",
    )
    mem_b = MemoryAccess(
        access_id="read_B",
        allocation_id="B",
        direction="staged_global_to_shared" if uses_staged_smem else "read",
        element_bytes=eb,
        vector_bytes_per_lane=vec_b,
        lane_address_pattern=pat_b,
        active_lanes_per_wave=64,
        row_pitch_bytes=row_pitch,
        cta_contiguous_span_bytes=min(row_pitch, cta_span_b),
        wave_stride_bytes=min(row_pitch, max(vec_b, cta_span_b // waves0)),
        cta_stride_bytes=k_per_split * eb if split_k > 1 else tile_n * row_pitch,
        unique_bytes=n * k * eb,
        allocated_bytes=n * k * eb,
        issued_bytes_per_cta=b_issued_per_cta,
        issued_byte_scope="per_cta_per_phase",
        buffer_id="smem_stage_b" if uses_staged_smem else "",
        access_role="payload",
        independent_load_groups=indep_groups,
        broadcast_factor=float(m_tiles),
        allocation_ownership="input",
    )

    loop0 = LoopPhase(
        phase_id="k_reduction_loop",
        iterations=iters,
        instructions=insts0,
        memory_accesses=(mem_a, mem_b),
        edges=(
            DependencyEdge("read_B", "main_mma" if is_mma else "main_vfma", iter_distance=0, kind="memory_wait"),
        ),
        barriers_per_iter=barriers_iter,
        barrier_waves=waves0 if barriers_iter > 0 else None,
        shuffles_per_iter=shuffles_iter,
        shuffle_instruction_count=shuffles_iter,
        shuffle_dependency_depth=shuffles_iter,
        staging_mode=staging_mode,
        staging_depth=int(sig["pipeline_stages"]) if uses_staged_smem else 1,
        recomputation_multiplier=1,
    )

    out_elem_bytes = 4 if split_k > 1 else eb
    out_alloc = "scratch_partial" if split_k > 1 else "C"
    out_total_bytes = m * n * split_k * 4 if split_k > 1 else m * n * eb
    out_alloc_bytes = declared_scratch_alloc_bytes if split_k > 1 else out_total_bytes
    epilogue_mems: List[MemoryAccess] = []
    epilogue_edges: List[DependencyEdge] = []
    if not is_mma and waves0 > 1:
        n_lanes_per_wave = max(1, 64 // max(1, kl))
        valid_cols_tile = min(tile_n, n_lanes_per_wave * cols_per_lane)
        valid_rows_tile = min(m, rows_per_lane)
        smem_red_alloc = max(
            int(k0_f["smem_static_bytes"]),
            waves0 * rows_per_lane * valid_cols_tile * 4,
        )
        smem_write_per_iter = waves0 * rows_per_lane * valid_cols_tile * 4
        smem_read_per_iter = waves0 * valid_rows_tile * valid_cols_tile * 4
        epilogue_mems.append(
            MemoryAccess(
                access_id="smem_red_write",
                allocation_id="smem_reduction",
                direction="shared_write",
                element_bytes=4,
                vector_bytes_per_lane=4,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=n_lanes_per_wave,
                row_pitch_bytes=tile_n * 4,
                cta_contiguous_span_bytes=valid_cols_tile * 4,
                unique_bytes=smem_red_alloc,
                allocated_bytes=smem_red_alloc,
                issued_bytes_per_cta=smem_write_per_iter,
                issued_byte_scope="per_cta_per_iteration",
                buffer_id="smem_red",
                access_role="reduction_shared",
                allocation_ownership="scratch",
            )
        )
        epilogue_mems.append(
            MemoryAccess(
                access_id="smem_red_read",
                allocation_id="smem_reduction",
                direction="shared_read",
                element_bytes=4,
                vector_bytes_per_lane=4,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=min(64, valid_rows_tile * valid_cols_tile),
                row_pitch_bytes=tile_n * 4,
                cta_contiguous_span_bytes=valid_cols_tile * 4,
                unique_bytes=smem_red_alloc,
                allocated_bytes=smem_red_alloc,
                issued_bytes_per_cta=smem_read_per_iter,
                issued_byte_scope="per_cta_per_iteration",
                buffer_id="smem_red",
                access_role="reduction_shared",
                allocation_ownership="scratch",
            )
        )
        epilogue_edges.extend(
            [
                DependencyEdge("smem_red_write", "smem_red_read", iter_distance=0, kind="barrier"),
                DependencyEdge("smem_red_read", "epilogue_reduce_store", iter_distance=0, kind="data"),
                DependencyEdge("epilogue_reduce_store", "write_partial_or_out", iter_distance=0, kind="data"),
            ]
        )

    epilogue_mems.append(
        MemoryAccess(
            access_id="write_partial_or_out",
            allocation_id=out_alloc,
            direction="write",
            element_bytes=out_elem_bytes,
            vector_bytes_per_lane=out_elem_bytes if not is_mma else min(16, out_elem_bytes * 4),
            lane_address_pattern="contiguous",
            active_lanes_per_wave=min(64, tile_n),
            row_pitch_bytes=n * out_elem_bytes,
            cta_contiguous_span_bytes=tile_n * out_elem_bytes,
            unique_bytes=out_total_bytes,
            allocated_bytes=out_alloc_bytes,
            issued_bytes_per_cta=max(1, math.ceil((min(m, tile_m) * tile_n * out_elem_bytes) / float(mc_trips))),
            issued_byte_scope="per_cta_per_iteration",
            access_role="scratch" if split_k > 1 else "payload",
            allocation_ownership="scratch" if split_k > 1 else "output",
        )
    )

    epilogue0 = LoopPhase(
        phase_id="cta_epilogue_store",
        iterations=mc_trips,
        instructions=(
            InstructionGroup(
                group_id="epilogue_reduce_store",
                op_class="fma",
                count_per_wave=float(max(4, tile_n // waves0) + epilogue_reduce_extra_ops),
                unit_kind="lane_step",
                dtype="fp32",
                dependency_depth=3 if not is_mma else 1,
                active_waves_per_cta=waves0,
            ),
        ),
        memory_accesses=tuple(epilogue_mems),
        edges=tuple(epilogue_edges),
        barriers_per_iter=2 if (not is_mma and waves0 > 1) else (1 if uses_staged_smem else 0),
        barrier_waves=waves0 if (not is_mma and waves0 > 1) or uses_staged_smem else None,
        shuffles_per_iter=epilogue_shfl_dep if not is_mma else 0,
        shuffle_instruction_count=epilogue_shfl_cnt if not is_mma else 0,
        shuffle_dependency_depth=epilogue_shfl_dep if not is_mma else 0,
        shuffle_width=max(2, kl) if (not is_mma and kl > 1) else None,
    )

    live0 = LiveValueEstimate(
        accumulator_words=acc_words,
        fragment_words=frag_words,
        prefetch_words=pf_words,
        reduction_words=red_words,
        index_words=12,
        control_words=8,
        scalar_words=24,
        shared_static_bytes=int(k0_f["smem_static_bytes"]),
        shared_dynamic_bytes=int(k0_f["dyn_smem_bytes"]),
        working_dtype="fp32",
        unroll_factor=int(k0_f["pf_unroll"] or 1),
        pipeline_depth=int(sig["pipeline_stages"]),
    )

    kp0 = KernelPlan(
        kernel_id=f"{opaque_id}_stage0",
        role="main" if split_k > 1 else "single",
        grid=GridPlan(
            grid_shape=(grid0, 1, 1),
            threads_per_cta=bt0,
            logical_task_shape=logical_shape0,
            productive_ctas=prod0,
            cta_index_mapping=mapping0,
            active_predicate_fraction=1.0,
        ),
        live_values=live0,
        prologue_phases=(),
        loop_phases=(loop0,),
        epilogue_phases=(epilogue0,),
        scratch_read_bytes=0,
        scratch_write_bytes=out_total_bytes if split_k > 1 else 0,
        execution_provenance="source_conditioned",
    )

    if split_k == 1:
        return (kp0,)

    k1_f = cu_facts["kernels"][1]
    grid1 = int(k1_f["grid_ctas"])
    bt1 = int(k1_f["block_threads"])
    prod1 = int(k1_f["productive_ctas"])
    waves1 = max(1, bt1 // 64)
    vec_tasks1 = (
        int(k1_f["thr_tasks"])
        if k1_f["task_kind"] in {"_total_v", "_total_vec", "_total"}
        else max(1, m * (n // 4))
    )
    trips1 = max(1, math.ceil(vec_tasks1 / max(1, prod1 * bt1)))
    scratch_bytes = m * n * split_k * 4
    out_bytes = m * n * eb

    loop1 = LoopPhase(
        phase_id="split_k_merge_loop",
        iterations=trips1,
        instructions=(
            InstructionGroup(
                group_id="merge_accum",
                op_class="fma",
                count_per_wave=float(split_k * 4),
                unit_kind="lane_step",
                dtype="fp32",
                dependency_depth=split_k,
                active_waves_per_cta=waves1,
            ),
        ),
        memory_accesses=(
            MemoryAccess(
                access_id="read_scratch_partials",
                allocation_id="scratch_partial",
                direction="read",
                element_bytes=4,
                vector_bytes_per_lane=16,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=min(64, max(1, vec_tasks1 // max(1, prod1))),
                row_pitch_bytes=m * n * 4,
                cta_contiguous_span_bytes=min(m * n * 4, bt1 * 16),
                unique_bytes=scratch_bytes,
                allocated_bytes=declared_scratch_alloc_bytes,
                issued_bytes_per_cta=math.ceil(scratch_bytes / max(1, prod1)),
                issued_byte_scope="per_cta_per_phase",
                access_role="scratch",
                independent_load_groups=min(4, split_k),
                allocation_ownership="scratch",
            ),
            MemoryAccess(
                access_id="write_C",
                allocation_id="C",
                direction="write",
                element_bytes=eb,
                vector_bytes_per_lane=4 * eb,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=min(64, max(1, vec_tasks1 // max(1, prod1))),
                row_pitch_bytes=n * eb,
                cta_contiguous_span_bytes=min(m * n * eb, bt1 * 4 * eb),
                unique_bytes=out_bytes,
                allocated_bytes=out_bytes,
                issued_bytes_per_cta=math.ceil(out_bytes / max(1, prod1)),
                issued_byte_scope="per_cta_per_phase",
                access_role="payload",
                allocation_ownership="output",
            ),
        ),
        edges=(DependencyEdge("read_scratch_partials", "merge_accum", kind="memory_wait"),),
    )

    kp1 = KernelPlan(
        kernel_id=f"{opaque_id}_stage1",
        role="merge",
        grid=GridPlan(
            grid_shape=(grid1, 1, 1),
            threads_per_cta=bt1,
            logical_task_shape=(max(1, vec_tasks1),),
            productive_ctas=prod1,
            cta_index_mapping="linear",
            active_predicate_fraction=min(1.0, vec_tasks1 / float(max(1, prod1 * bt1))),
        ),
        live_values=LiveValueEstimate(
            accumulator_words=4,
            fragment_words=8,
            prefetch_words=4,
            reduction_words=0,
            index_words=8,
            control_words=6,
            scalar_words=16,
            shared_static_bytes=int(k1_f["smem_static_bytes"]),
            shared_dynamic_bytes=0,
            working_dtype="fp32",
            unroll_factor=min(16, split_k),
            pipeline_depth=1,
        ),
        loop_phases=(loop1,),
        scratch_read_bytes=scratch_bytes,
        scratch_write_bytes=0,
        execution_provenance="source_conditioned",
    )
    return (kp0, kp1)


def _build_attention_plan(
    opaque_id: str,
    op_spec: OperatorSpec,
    sig: Mapping[str, Any],
    cu_facts: Mapping[str, Any],
) -> Tuple[KernelPlan, ...]:
    b = int(op_spec.params["batch_size"])
    h_q = int(op_spec.params["num_q_heads"])
    h_kv = int(op_spec.params["num_kv_heads"])
    group_ratio = int(op_spec.params["group_ratio"])
    sq = int(op_spec.params["seq_len_q"])
    skv = int(op_spec.params["seq_len_kv"])
    d = int(op_spec.params["head_dim"])
    split_kv = int(sig["split_k"])

    k0_f = cu_facts["kernels"][0]
    grid0 = int(k0_f["grid_ctas"])
    bt0 = int(k0_f["block_threads"])
    prod0 = int(k0_f["productive_ctas"])
    waves0 = max(1, bt0 // 64)
    tile_q = int(k0_f["tile_q"] or 64)
    tile_kv = int(k0_f["tile_kv"] or 32)
    q_tiles = max(1, (sq + tile_q - 1) // tile_q)
    kv_per_split = (skv + split_kv - 1) // split_kv
    kv_iters = max(1, (kv_per_split + tile_kv - 1) // tile_kv)

    q_tile_bytes = tile_q * d * 2
    kv_tile_bytes = tile_kv * d * 2
    q_total_bytes = b * h_q * sq * d * 2
    kv_total_bytes = b * h_kv * skv * d * 2

    prologue0 = LoopPhase(
        phase_id="load_q_tile",
        iterations=1,
        instructions=(),
        memory_accesses=(
            MemoryAccess(
                access_id="stage_Q",
                allocation_id="Q",
                direction="staged_global_to_shared",
                element_bytes=2,
                vector_bytes_per_lane=16,
                lane_address_pattern="swizzled",
                active_lanes_per_wave=64,
                row_pitch_bytes=d * 2,
                cta_contiguous_span_bytes=d * 2,
                unique_bytes=q_total_bytes,
                allocated_bytes=q_total_bytes,
                issued_bytes_per_cta=q_tile_bytes,
                issued_byte_scope="per_cta_per_iteration",
                buffer_id="smem_q",
                access_role="payload",
                broadcast_factor=float(split_kv),
                allocation_ownership="input",
            ),
        ),
        barriers_per_iter=1,
        barrier_waves=waves0,
        staging_mode="async_global_to_shared",
        staging_depth=1,
    )

    # Per KV tile: shared-memory QK/PV fragment loads + 16 QK MMA + online softmax + 16 PV MMA
    qk_mma = (d // 16) * (tile_kv // 16)
    pv_mma = (tile_kv // 16) * (d // 16)
    qk_lds_cnt = float((d // 16) * (1 + (tile_kv // 16)))
    pv_lds_cnt = float(2 * tile_kv)
    loop0 = LoopPhase(
        phase_id="online_kv_recurrence_loop",
        iterations=kv_iters,
        instructions=(
            InstructionGroup(
                group_id="qk_smem_lds",
                op_class="shared_load",
                count_per_wave=qk_lds_cnt,
                unit_kind="lane_step",
                dtype="fp64",
                dependency_depth=d // 16,
                active_waves_per_cta=waves0,
            ),
            InstructionGroup(
                group_id="qk_mma",
                op_class="mma",
                count_per_wave=float(qk_mma),
                unit_kind="matrix_wave_inst",
                dtype="bf16",
                dependency_depth=d // 16,
                active_waves_per_cta=waves0,
            ),
            InstructionGroup(
                group_id="online_softmax_exp",
                op_class="sfu_exp",
                count_per_wave=float(1 + (tile_kv // 4)),
                unit_kind="lane_step",
                dtype="fp32",
                dependency_depth=1 + (tile_kv // 4),
                active_waves_per_cta=waves0,
            ),
            InstructionGroup(
                group_id="online_rescale_fma",
                op_class="fma",
                count_per_wave=float((d // 4) + (tile_kv // 2)),
                unit_kind="lane_step",
                dtype="fp32",
                dependency_depth=4,
                active_waves_per_cta=waves0,
            ),
            InstructionGroup(
                group_id="p_frag_bf16_cvt",
                op_class="bf16_cvt_fp32",
                count_per_wave=float(tile_kv // 4),
                unit_kind="lane_step",
                dtype="bf16",
                dependency_depth=max(1, tile_kv // 8),
                active_waves_per_cta=waves0,
            ),
            InstructionGroup(
                group_id="pv_smem_lds",
                op_class="shared_load",
                count_per_wave=pv_lds_cnt,
                unit_kind="lane_step",
                dtype="bf16",
                dependency_depth=tile_kv // 2,
                active_waves_per_cta=waves0,
            ),
            InstructionGroup(
                group_id="pv_pack_alu",
                op_class="alu",
                count_per_wave=float(tile_kv * 4),
                unit_kind="lane_step",
                dtype="int32",
                dependency_depth=8,
                active_waves_per_cta=waves0,
            ),
            InstructionGroup(
                group_id="pv_mma",
                op_class="mma",
                count_per_wave=float(pv_mma),
                unit_kind="matrix_wave_inst",
                dtype="bf16",
                dependency_depth=tile_kv // 16,
                active_waves_per_cta=waves0,
            ),
        ),
        memory_accesses=(
            MemoryAccess(
                access_id="stage_K",
                allocation_id="K",
                direction="staged_global_to_shared",
                element_bytes=2,
                vector_bytes_per_lane=16,
                lane_address_pattern="swizzled",
                active_lanes_per_wave=64,
                row_pitch_bytes=d * 2,
                cta_contiguous_span_bytes=d * 2,
                unique_bytes=kv_total_bytes,
                allocated_bytes=kv_total_bytes,
                issued_bytes_per_cta=kv_tile_bytes,
                issued_byte_scope="per_cta_per_iteration",
                buffer_id="smem_kv",
                access_role="payload",
                broadcast_factor=float(group_ratio * q_tiles),
                allocation_ownership="input",
            ),
            MemoryAccess(
                access_id="stage_V",
                allocation_id="V",
                direction="staged_global_to_shared",
                element_bytes=2,
                vector_bytes_per_lane=16,
                lane_address_pattern="swizzled",
                active_lanes_per_wave=64,
                row_pitch_bytes=d * 2,
                cta_contiguous_span_bytes=d * 2,
                unique_bytes=kv_total_bytes,
                allocated_bytes=kv_total_bytes,
                issued_bytes_per_cta=kv_tile_bytes,
                issued_byte_scope="per_cta_per_iteration",
                buffer_id="smem_kv",
                access_role="payload",
                broadcast_factor=float(group_ratio * q_tiles),
                allocation_ownership="input",
            ),
        ),
        edges=(
            DependencyEdge("stage_K", "qk_smem_lds", iter_distance=0, kind="barrier"),
            DependencyEdge("qk_smem_lds", "qk_mma", iter_distance=0, kind="data"),
            DependencyEdge("qk_smem_lds", "stage_V", iter_distance=0, kind="buffer_reuse"),
            DependencyEdge("qk_mma", "online_softmax_exp", iter_distance=0, kind="data"),
            DependencyEdge("online_softmax_exp", "online_rescale_fma", iter_distance=0, kind="reduction"),
            DependencyEdge("online_softmax_exp", "p_frag_bf16_cvt", iter_distance=0, kind="data"),
            DependencyEdge("p_frag_bf16_cvt", "pv_mma", iter_distance=0, kind="data"),
            DependencyEdge("stage_V", "pv_smem_lds", iter_distance=0, kind="barrier"),
            DependencyEdge("pv_smem_lds", "pv_pack_alu", iter_distance=0, kind="data"),
            DependencyEdge("pv_smem_lds", "stage_K", iter_distance=1, kind="buffer_reuse"),
            DependencyEdge("pv_pack_alu", "pv_mma", iter_distance=0, kind="data"),
            DependencyEdge("online_rescale_fma", "pv_mma", iter_distance=0, kind="data"),
            DependencyEdge("pv_mma", "online_rescale_fma", iter_distance=1, kind="data"),
        ),
        barriers_per_iter=4,
        barrier_waves=waves0,
        shuffles_per_iter=4,
        shuffle_instruction_count=4,
        shuffle_dependency_depth=4,
        shuffle_width=64,
        staging_mode="async_global_to_shared",
        staging_depth=1,
        recomputation_multiplier=1,
    )

    scratch_o_bytes = b * h_q * sq * split_kv * d * 4 if split_kv > 1 else 0
    scratch_ml_bytes = b * h_q * sq * split_kv * 2 * 4 if split_kv > 1 else 0
    declared_tmp0_bytes = (
        int(cu_facts["scratch_buffers"][0][1])
        if (split_kv > 1 and len(cu_facts["scratch_buffers"]) >= 1)
        else scratch_o_bytes
    )
    declared_tmp1_bytes = (
        int(cu_facts["scratch_buffers"][1][1])
        if (split_kv > 1 and len(cu_facts["scratch_buffers"]) >= 2)
        else scratch_ml_bytes
    )
    total_scratch_w = scratch_o_bytes + scratch_ml_bytes
    out_o_bytes = b * h_q * sq * d * 2

    if split_kv > 1:
        epilogue0_mems: Tuple[MemoryAccess, ...] = (
            MemoryAccess(
                access_id="write_attn_lse_metadata",
                allocation_id="scratch_attn_lse",
                direction="write",
                element_bytes=4,
                vector_bytes_per_lane=8,
                lane_address_pattern="strided",
                active_lanes_per_wave=16,
                row_pitch_bytes=split_kv * 2 * 4,
                cta_contiguous_span_bytes=8,
                unique_bytes=scratch_ml_bytes,
                allocated_bytes=declared_tmp1_bytes,
                issued_bytes_per_cta=tile_q * 2 * 4,
                issued_byte_scope="per_cta_per_iteration",
                access_role="metadata",
                allocation_ownership="scratch",
            ),
            MemoryAccess(
                access_id="write_attn_out",
                allocation_id="scratch_attn_partial",
                direction="write",
                element_bytes=4,
                vector_bytes_per_lane=4,
                lane_address_pattern="strided",
                active_lanes_per_wave=64,
                row_pitch_bytes=d * 4,
                cta_contiguous_span_bytes=d * 4,
                unique_bytes=scratch_o_bytes,
                allocated_bytes=declared_tmp0_bytes,
                issued_bytes_per_cta=tile_q * d * 4,
                issued_byte_scope="per_cta_per_iteration",
                access_role="scratch",
                allocation_ownership="scratch",
            ),
        )
    else:
        epilogue0_mems = (
            MemoryAccess(
                access_id="write_attn_out",
                allocation_id="O",
                direction="write",
                element_bytes=2,
                vector_bytes_per_lane=2,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=64,
                row_pitch_bytes=d * 2,
                cta_contiguous_span_bytes=d * 2,
                unique_bytes=out_o_bytes,
                allocated_bytes=out_o_bytes,
                issued_bytes_per_cta=tile_q * d * 2,
                issued_byte_scope="per_cta_per_iteration",
                access_role="payload",
                allocation_ownership="output",
            ),
        )

    epilogue0 = LoopPhase(
        phase_id="store_attention_output_or_partial",
        iterations=1,
        instructions=(
            InstructionGroup(
                group_id="epilogue_norm_or_store",
                op_class="fma",
                count_per_wave=float(d // 4 if split_kv > 1 else (d // 4) + 4),
                unit_kind="lane_step",
                dtype="fp32",
                dependency_depth=2 if split_kv > 1 else 6,
                active_waves_per_cta=waves0,
            ),
        )
        + (
            (
                InstructionGroup(
                    group_id="epilogue_out_bf16_cvt",
                    op_class="bf16_cvt_fp32",
                    count_per_wave=float(d // 4),
                    unit_kind="lane_step",
                    dtype="bf16",
                    dependency_depth=4,
                    active_waves_per_cta=waves0,
                ),
            )
            if split_kv == 1
            else ()
        ),
        memory_accesses=epilogue0_mems,
    )

    logical_shape0 = (b * h_q * q_tiles, split_kv) if split_kv > 1 else (b * h_q * q_tiles,)
    kp0 = KernelPlan(
        kernel_id=f"{opaque_id}_stage0",
        role="main" if split_kv > 1 else "single",
        grid=GridPlan(
            grid_shape=(grid0, 1, 1),
            threads_per_cta=bt0,
            logical_task_shape=logical_shape0,
            productive_ctas=prod0,
            cta_index_mapping="split_fastest" if split_kv > 1 else "row_fastest",
            active_predicate_fraction=1.0,
        ),
        live_values=LiveValueEstimate(
            accumulator_words=32,
            fragment_words=16,
            prefetch_words=8,
            reduction_words=4,
            index_words=12,
            control_words=8,
            scalar_words=28,
            shared_static_bytes=int(k0_f["smem_static_bytes"]),
            shared_dynamic_bytes=0,
            working_dtype="fp32",
            unroll_factor=1,
            pipeline_depth=2,
        ),
        prologue_phases=(prologue0,),
        loop_phases=(loop0,),
        epilogue_phases=(epilogue0,),
        scratch_read_bytes=0,
        scratch_write_bytes=total_scratch_w,
        execution_provenance="source_conditioned",
    )

    if split_kv == 1:
        return (kp0,)

    k1_f = cu_facts["kernels"][1]
    grid1 = int(k1_f["grid_ctas"])
    bt1 = int(k1_f["block_threads"])
    prod1 = int(k1_f["productive_ctas"])
    waves1 = max(1, bt1 // 64)
    total_rows = b * h_q * sq
    rows_per_prod_cta = max(1, math.ceil(total_rows / max(1, prod1)))
    active_frac1 = min(1.0, (d // 4) / float(bt1))

    meta_phase1 = LoopPhase(
        phase_id="gqa_combine_lse_metadata_loop",
        iterations=rows_per_prod_cta,
        instructions=(
            InstructionGroup(
                group_id="combine_max_reduce",
                op_class="fma",
                count_per_wave=float(split_kv),
                unit_kind="lane_step",
                dtype="fp32",
                dependency_depth=split_kv,
                active_waves_per_cta=waves1,
            ),
            InstructionGroup(
                group_id="combine_lse_exp",
                op_class="sfu_exp",
                count_per_wave=float(split_kv),
                unit_kind="lane_step",
                dtype="fp32",
                dependency_depth=1,
                active_waves_per_cta=waves1,
            ),
            InstructionGroup(
                group_id="combine_lse_sum_fma",
                op_class="fma",
                count_per_wave=float(split_kv * 2 + 4),
                unit_kind="lane_step",
                dtype="fp32",
                dependency_depth=split_kv + 2,
                active_waves_per_cta=waves1,
            ),
        ),
        memory_accesses=(
            MemoryAccess(
                access_id="read_lse_max_pass",
                allocation_id="scratch_attn_lse",
                direction="read",
                element_bytes=4,
                vector_bytes_per_lane=4,
                lane_address_pattern="broadcast",
                active_lanes_per_wave=64,
                row_pitch_bytes=split_kv * 2 * 4,
                cta_contiguous_span_bytes=split_kv * 2 * 4,
                unique_bytes=scratch_ml_bytes,
                allocated_bytes=declared_tmp1_bytes,
                issued_bytes_per_cta=split_kv * 4,
                issued_byte_scope="per_cta_per_iteration",
                access_role="metadata",
                allocation_ownership="scratch",
            ),
            MemoryAccess(
                access_id="read_lse_sum_pass",
                allocation_id="scratch_attn_lse",
                direction="read",
                element_bytes=4,
                vector_bytes_per_lane=8,
                lane_address_pattern="broadcast",
                active_lanes_per_wave=64,
                row_pitch_bytes=split_kv * 2 * 4,
                cta_contiguous_span_bytes=split_kv * 2 * 4,
                unique_bytes=scratch_ml_bytes,
                allocated_bytes=declared_tmp1_bytes,
                issued_bytes_per_cta=split_kv * 2 * 4,
                issued_byte_scope="per_cta_per_iteration",
                access_role="metadata",
                allocation_ownership="scratch",
            ),
        ),
        edges=(
            DependencyEdge("read_lse_max_pass", "combine_max_reduce", kind="memory_wait"),
            DependencyEdge("combine_max_reduce", "read_lse_sum_pass", kind="control"),
            DependencyEdge("read_lse_sum_pass", "combine_lse_exp", kind="memory_wait"),
            DependencyEdge("combine_lse_exp", "combine_lse_sum_fma", kind="data"),
        ),
    )

    vec_phase1 = LoopPhase(
        phase_id="gqa_combine_partial_output_loop",
        iterations=rows_per_prod_cta,
        instructions=(
            InstructionGroup(
                group_id="combine_partial_fma",
                op_class="fma",
                count_per_wave=float(split_kv * 4 + 4),
                unit_kind="lane_step",
                dtype="fp32",
                dependency_depth=split_kv + 1,
                active_waves_per_cta=1,
            ),
            InstructionGroup(
                group_id="combine_out_bf16_cvt",
                op_class="bf16_cvt_fp32",
                count_per_wave=4.0,
                unit_kind="lane_step",
                dtype="bf16",
                dependency_depth=4,
                active_waves_per_cta=1,
            ),
        ),
        memory_accesses=(
            MemoryAccess(
                access_id="read_partial_O",
                allocation_id="scratch_attn_partial",
                direction="read",
                element_bytes=4,
                vector_bytes_per_lane=16,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=min(64, d // 4),
                row_pitch_bytes=d * 4,
                cta_contiguous_span_bytes=d * 4,
                unique_bytes=scratch_o_bytes,
                allocated_bytes=declared_tmp0_bytes,
                issued_bytes_per_cta=split_kv * d * 4,
                issued_byte_scope="per_cta_per_iteration",
                access_role="scratch",
                allocation_ownership="scratch",
            ),
            MemoryAccess(
                access_id="write_O",
                allocation_id="O",
                direction="write",
                element_bytes=2,
                vector_bytes_per_lane=8,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=min(64, d // 4),
                row_pitch_bytes=d * 2,
                cta_contiguous_span_bytes=d * 2,
                unique_bytes=total_rows * d * 2,
                allocated_bytes=total_rows * d * 2,
                issued_bytes_per_cta=d * 2,
                issued_byte_scope="per_cta_per_iteration",
                access_role="payload",
                allocation_ownership="output",
            ),
        ),
        edges=(
            DependencyEdge("read_partial_O", "combine_partial_fma", kind="memory_wait"),
            DependencyEdge("combine_partial_fma", "combine_out_bf16_cvt", kind="data"),
            DependencyEdge("combine_out_bf16_cvt", "write_O", kind="data"),
        ),
    )

    kp1 = KernelPlan(
        kernel_id=f"{opaque_id}_stage1",
        role="combine",
        grid=GridPlan(
            grid_shape=(grid1, 1, 1),
            threads_per_cta=bt1,
            logical_task_shape=(total_rows,),
            productive_ctas=prod1,
            cta_index_mapping="row_fastest",
            active_predicate_fraction=active_frac1,
        ),
        live_values=LiveValueEstimate(
            accumulator_words=4,
            fragment_words=8,
            prefetch_words=split_kv,
            reduction_words=2,
            index_words=8,
            control_words=6,
            scalar_words=20,
            shared_static_bytes=int(k1_f["smem_static_bytes"]),
            shared_dynamic_bytes=0,
            working_dtype="fp32",
            unroll_factor=split_kv,
            pipeline_depth=1,
        ),
        loop_phases=(meta_phase1, vec_phase1),
        scratch_read_bytes=total_scratch_w,
        scratch_write_bytes=0,
        execution_provenance="source_conditioned",
    )
    return (kp0, kp1)


def _build_mixed_reduction_plan(
    opaque_id: str,
    op_spec: OperatorSpec,
    sig: Mapping[str, Any],
    decl_only: bool,
) -> Tuple[KernelPlan, ...]:
    tokens = int(op_spec.params["tokens"])
    e_dim = int(op_spec.params["reduction_ways"])
    cols = int(op_spec.params["cols"])
    gated = str(op_spec.params["gated_activation"])
    cta_count = int(sig["cta_count"])
    bt = int(sig["block_threads"])
    e_lanes = int(sig["e_lanes"])
    rewrites = set(sig.get("rewrites", ()))
    waves = max(1, bt // 64)

    sfu_op = "sfu_exp" if gated == "swiglu" else "sfu_tanh"
    prov = "declaration_only" if decl_only else "source_conditioned"

    if "wave_shuffle_1d" in rewrites:
        rows_per_cta = max(1, bt // 64)
        total_groups = (tokens * cols + rows_per_cta - 1) // rows_per_cta
        prod_ctas = min(cta_count, total_groups)
        outer_trips = max(1, math.ceil(total_groups / max(1, prod_ctas)))
        e_trips = max(1, math.ceil(e_dim / 64))
        active_lanes = min(64, e_dim)
        active_frac = active_lanes / 64.0
        # Non-CSE scalar strided access across E (stride = cols * 2 bytes)
        loop0 = LoopPhase(
            phase_id="strided_1d_shuffle_reduction",
            iterations=outer_trips * e_trips,
            instructions=(
                InstructionGroup("act_sfu", sfu_op, 1.0, "lane_step", "fp32", 1, waves),
                InstructionGroup("gated_fma", "fma", 5.0, "lane_step", "fp32", 3, waves),
            ),
            memory_accesses=(
                MemoryAccess(
                    access_id="read_U_strided",
                    allocation_id="U",
                    direction="read",
                    element_bytes=2,
                    vector_bytes_per_lane=2,
                    lane_address_pattern="strided",
                    active_lanes_per_wave=active_lanes,
                    row_pitch_bytes=cols * 2,
                    cta_contiguous_span_bytes=rows_per_cta * 2,
                    wave_stride_bytes=cols * 2,
                    unique_bytes=tokens * e_dim * cols * 2,
                    allocated_bytes=tokens * e_dim * cols * 2,
                    issued_bytes_per_cta=outer_trips * rows_per_cta * e_dim * 4,
                    issued_byte_scope="per_cta_per_phase",
                    access_role="payload",
                    gather_unique_lines_per_wave=active_lanes,
                    allocation_ownership="input",
                ),
                MemoryAccess(
                    access_id="read_V_strided",
                    allocation_id="V",
                    direction="read",
                    element_bytes=2,
                    vector_bytes_per_lane=2,
                    lane_address_pattern="strided",
                    active_lanes_per_wave=active_lanes,
                    row_pitch_bytes=cols * 2,
                    cta_contiguous_span_bytes=rows_per_cta * 2,
                    wave_stride_bytes=cols * 2,
                    unique_bytes=tokens * e_dim * cols * 2,
                    allocated_bytes=tokens * e_dim * cols * 2,
                    issued_bytes_per_cta=outer_trips * rows_per_cta * e_dim * 2,
                    issued_byte_scope="per_cta_per_phase",
                    access_role="payload",
                    gather_unique_lines_per_wave=active_lanes,
                    allocation_ownership="input",
                ),
                MemoryAccess(
                    access_id="write_Y_scalar",
                    allocation_id="Y",
                    direction="write",
                    element_bytes=2,
                    vector_bytes_per_lane=2,
                    lane_address_pattern="strided",
                    active_lanes_per_wave=1,
                    row_pitch_bytes=cols * 2,
                    cta_contiguous_span_bytes=rows_per_cta * 2,
                    unique_bytes=tokens * cols * 2,
                    allocated_bytes=tokens * cols * 2,
                    issued_bytes_per_cta=outer_trips * rows_per_cta * 2,
                    issued_byte_scope="per_cta_per_phase",
                    access_role="payload",
                    allocation_ownership="output",
                ),
            ),
            shuffles_per_iter=6,
            shuffle_instruction_count=6,
            shuffle_dependency_depth=6,
            shuffle_width=64,
        )
        smem_b = rows_per_cta * 4
        acc_w, frag_w = 2, 4
        task_shape = (tokens * cols,)
    elif "serial_register" in rewrites:
        total_v = tokens * (cols // 8)
        cta_tasks = (total_v + bt - 1) // bt
        prod_ctas = min(cta_count, cta_tasks)
        outer_trips = max(1, math.ceil(total_v / max(1, prod_ctas * bt)))
        active_frac = min(1.0, total_v / float(max(1, prod_ctas * bt)))
        loop0 = LoopPhase(
            phase_id="serial_e_coalesced_vec8_loop",
            iterations=outer_trips * e_dim,
            instructions=(
                InstructionGroup("act_sfu", sfu_op, 8.0, "lane_step", "fp32", 2, waves),
                InstructionGroup("gated_fma", "fma", 32.0, "lane_step", "fp32", 4, waves),
            ),
            memory_accesses=(
                MemoryAccess(
                    access_id="read_U_vec8",
                    allocation_id="U",
                    direction="read",
                    element_bytes=2,
                    vector_bytes_per_lane=16,
                    lane_address_pattern="contiguous",
                    active_lanes_per_wave=64,
                    row_pitch_bytes=cols * 2,
                    cta_contiguous_span_bytes=min(cols * 2, bt * 16),
                    unique_bytes=tokens * e_dim * cols * 2,
                    allocated_bytes=tokens * e_dim * cols * 2,
                    issued_bytes_per_cta=outer_trips * bt * e_dim * 16,
                    issued_byte_scope="per_cta_per_phase",
                    access_role="payload",
                    independent_load_groups=2,
                    allocation_ownership="input",
                ),
                MemoryAccess(
                    access_id="read_V_vec8",
                    allocation_id="V",
                    direction="read",
                    element_bytes=2,
                    vector_bytes_per_lane=16,
                    lane_address_pattern="contiguous",
                    active_lanes_per_wave=64,
                    row_pitch_bytes=cols * 2,
                    cta_contiguous_span_bytes=min(cols * 2, bt * 16),
                    unique_bytes=tokens * e_dim * cols * 2,
                    allocated_bytes=tokens * e_dim * cols * 2,
                    issued_bytes_per_cta=outer_trips * bt * e_dim * 16,
                    issued_byte_scope="per_cta_per_phase",
                    access_role="payload",
                    independent_load_groups=2,
                    allocation_ownership="input",
                ),
                MemoryAccess(
                    access_id="read_W",
                    allocation_id="W",
                    direction="read",
                    element_bytes=4,
                    vector_bytes_per_lane=4,
                    lane_address_pattern="broadcast",
                    active_lanes_per_wave=64,
                    row_pitch_bytes=e_dim * 4,
                    cta_contiguous_span_bytes=4,
                    unique_bytes=tokens * e_dim * 4,
                    allocated_bytes=tokens * e_dim * 4,
                    issued_bytes_per_cta=outer_trips * e_dim * 4,
                    issued_byte_scope="per_cta_per_phase",
                    access_role="payload",
                    allocation_ownership="input",
                ),
            ),
        )
        smem_b = 0
        acc_w, frag_w = 8, 16
        task_shape = (total_v,)
    else:
        # wave_shuffle_2d_coalesced
        c_lanes_cta = max(1, bt // e_lanes)
        cols_per_tile = c_lanes_cta * 8
        col_tiles = (cols + cols_per_tile - 1) // cols_per_tile
        total_tiles = tokens * col_tiles
        prod_ctas = min(cta_count, total_tiles)
        outer_trips = max(1, math.ceil(total_tiles / max(1, prod_ctas)))
        e_trips = max(1, math.ceil(e_dim / e_lanes))
        active_e = min(e_lanes, e_dim)
        c_lanes_wave = max(1, 64 // min(64, e_lanes))
        active_lanes = min(64, c_lanes_wave * min(active_e, 64 // c_lanes_wave))
        valid_col_frac = min(1.0, cols / float(col_tiles * cols_per_tile))
        active_frac = min(1.0, (active_e / float(e_lanes)) * valid_col_frac)
        shfl_dep = max(0, int(round(math.log2(min(64, e_lanes))))) if e_lanes > 1 else 0
        shfl_steps = shfl_dep * 8
        smem_b = (bt // 64) * c_lanes_wave * 8 * 4 if e_lanes > 64 else 0
        barriers_ep = 2 if e_lanes > 64 else 0

        loop0 = LoopPhase(
            phase_id="coalesced_2d_e_reduction_loop",
            iterations=outer_trips * e_trips,
            instructions=(
                InstructionGroup("act_sfu", sfu_op, 8.0, "lane_step", "fp32", 2, waves),
                InstructionGroup("unpack_cvt", "cvt", 16.0, "lane_step", "bf16", 2, waves),
                InstructionGroup(
                    "gated_fma",
                    "fma",
                    float(64 if gated == "swiglu" else 32),
                    "lane_step",
                    "fp32",
                    8 if gated == "swiglu" else 4,
                    waves,
                ),
            ),
            memory_accesses=(
                MemoryAccess(
                    access_id="read_U_2d",
                    allocation_id="U",
                    direction="read",
                    element_bytes=2,
                    vector_bytes_per_lane=16,
                    lane_address_pattern="contiguous",
                    active_lanes_per_wave=active_lanes,
                    row_pitch_bytes=cols * 2,
                    cta_contiguous_span_bytes=min(cols * 2, c_lanes_cta * 16),
                    wave_stride_bytes=cols * 2,
                    unique_bytes=tokens * e_dim * cols * 2,
                    allocated_bytes=tokens * e_dim * cols * 2,
                    issued_bytes_per_cta=outer_trips * e_dim * min(cols, cols_per_tile) * 2,
                    issued_byte_scope="per_cta_per_phase",
                    access_role="payload",
                    independent_load_groups=2,
                    allocation_ownership="input",
                ),
                MemoryAccess(
                    access_id="read_V_2d",
                    allocation_id="V",
                    direction="read",
                    element_bytes=2,
                    vector_bytes_per_lane=16,
                    lane_address_pattern="contiguous",
                    active_lanes_per_wave=active_lanes,
                    row_pitch_bytes=cols * 2,
                    cta_contiguous_span_bytes=min(cols * 2, c_lanes_cta * 16),
                    wave_stride_bytes=cols * 2,
                    unique_bytes=tokens * e_dim * cols * 2,
                    allocated_bytes=tokens * e_dim * cols * 2,
                    issued_bytes_per_cta=outer_trips * e_dim * min(cols, cols_per_tile) * 2,
                    issued_byte_scope="per_cta_per_phase",
                    access_role="payload",
                    independent_load_groups=2,
                    allocation_ownership="input",
                ),
                MemoryAccess(
                    access_id="read_W_2d",
                    allocation_id="W",
                    direction="read",
                    element_bytes=4,
                    vector_bytes_per_lane=4,
                    lane_address_pattern="broadcast",
                    active_lanes_per_wave=active_lanes,
                    row_pitch_bytes=e_dim * 4,
                    cta_contiguous_span_bytes=min(e_dim, e_lanes) * 4,
                    unique_bytes=tokens * e_dim * 4,
                    allocated_bytes=tokens * e_dim * 4,
                    issued_bytes_per_cta=outer_trips * e_dim * 4,
                    issued_byte_scope="per_cta_per_phase",
                    access_role="payload",
                    allocation_ownership="input",
                ),
            ),
            barriers_per_iter=0,
            shuffles_per_iter=0,
        )
        epilogue0 = LoopPhase(
            phase_id="shuffle_reduce_and_store_Y",
            iterations=outer_trips,
            instructions=(
                InstructionGroup("shuffle_add", "fma", float(max(8, shfl_steps)), "lane_step", "fp32", max(1, shfl_dep), waves),
            ),
            memory_accesses=(
                MemoryAccess(
                    access_id="write_Y_vec8",
                    allocation_id="Y",
                    direction="write",
                    element_bytes=2,
                    vector_bytes_per_lane=16,
                    lane_address_pattern="contiguous",
                    active_lanes_per_wave=c_lanes_wave,
                    row_pitch_bytes=cols * 2,
                    cta_contiguous_span_bytes=min(cols * 2, cols_per_tile * 2),
                    unique_bytes=tokens * cols * 2,
                    allocated_bytes=tokens * cols * 2,
                    issued_bytes_per_cta=outer_trips * min(cols, cols_per_tile) * 2,
                    issued_byte_scope="per_cta_per_phase",
                    access_role="payload",
                    allocation_ownership="output",
                ),
            ),
            barriers_per_iter=barriers_ep,
            barrier_waves=waves if barriers_ep > 0 else None,
            shuffles_per_iter=shfl_dep,
            shuffle_instruction_count=shfl_steps,
            shuffle_dependency_depth=shfl_dep,
            shuffle_width=min(64, max(2, e_lanes)) if shfl_steps > 0 else None,
        )
        kp = KernelPlan(
            kernel_id=f"{opaque_id}_stage0",
            role="single",
            grid=GridPlan(
                grid_shape=(cta_count, 1, 1),
                threads_per_cta=bt,
                logical_task_shape=(tokens, col_tiles),
                productive_ctas=prod_ctas,
                cta_index_mapping="row_fastest",
                active_predicate_fraction=max(0.01, active_frac),
            ),
            live_values=LiveValueEstimate(
                accumulator_words=8,
                fragment_words=16,
                prefetch_words=4,
                reduction_words=4,
                index_words=8,
                control_words=6,
                scalar_words=20,
                shared_static_bytes=smem_b,
                shared_dynamic_bytes=0,
                working_dtype="fp32",
            ),
            loop_phases=(loop0,),
            epilogue_phases=(epilogue0,),
            execution_provenance=prov,
        )
        return (kp,)

    ep_simple = LoopPhase(
        phase_id="store_Y",
        iterations=outer_trips,
        instructions=(),
        memory_accesses=(
            MemoryAccess(
                access_id="write_Y",
                allocation_id="Y",
                direction="write",
                element_bytes=2,
                vector_bytes_per_lane=16 if "serial_register" in rewrites else 2,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=64 if "serial_register" in rewrites else 1,
                row_pitch_bytes=cols * 2,
                cta_contiguous_span_bytes=min(cols * 2, bt * 16),
                unique_bytes=tokens * cols * 2,
                allocated_bytes=tokens * cols * 2,
                issued_bytes_per_cta=math.ceil(tokens * cols * 2 / max(1, prod_ctas)),
                issued_byte_scope="per_cta_per_phase",
                access_role="payload",
                allocation_ownership="output",
            ),
        ),
    )
    kp = KernelPlan(
        kernel_id=f"{opaque_id}_stage0",
        role="single",
        grid=GridPlan(
            grid_shape=(cta_count, 1, 1),
            threads_per_cta=bt,
            logical_task_shape=task_shape,
            productive_ctas=prod_ctas,
            cta_index_mapping="linear",
            active_predicate_fraction=max(0.01, active_frac),
        ),
        live_values=LiveValueEstimate(
            accumulator_words=acc_w,
            fragment_words=frag_w,
            prefetch_words=4,
            reduction_words=2,
            index_words=8,
            control_words=6,
            scalar_words=20,
            shared_static_bytes=smem_b,
            shared_dynamic_bytes=0,
            working_dtype="fp32",
        ),
        loop_phases=(loop0,),
        epilogue_phases=() if "wave_shuffle_1d" in rewrites else (ep_simple,),
        execution_provenance=prov,
    )
    return (kp,)


def _build_elementwise_or_scatter_plan(
    opaque_id: str,
    op_spec: OperatorSpec,
    sig: Mapping[str, Any],
    decl_only: bool,
) -> Tuple[KernelPlan, ...]:
    cta_count = int(sig["cta_count"])
    bt = int(sig["block_threads"])
    waves = max(1, bt // 64)
    prov = "declaration_only" if decl_only else "source_conditioned"

    if op_spec.params.get("op_kind") == "strided_rope_kv_scatter":
        t_r = int(op_spec.params["tokens"])
        h_r = int(op_spec.params["heads"])
        d_r = int(op_spec.params["head_dim"])
        total_elems = t_r * h_r * d_r
        prod_ctas = min(cta_count, (total_elems + bt - 1) // bt)
        trips = max(1, math.ceil(total_elems / max(1, prod_ctas * bt)))
        loop0 = LoopPhase(
            phase_id="strided_rope_scatter_loop",
            iterations=trips,
            instructions=(
                InstructionGroup("rope_fma", "fma", 3.0, "lane_step", "fp32", 2, waves),
                InstructionGroup("addr_mod", "alu", 4.0, "lane_step", "int32", 2, waves),
            ),
            memory_accesses=(
                MemoryAccess(
                    access_id="read_X_pair",
                    allocation_id="X",
                    direction="read",
                    element_bytes=2,
                    vector_bytes_per_lane=2,
                    lane_address_pattern="contiguous",
                    active_lanes_per_wave=64,
                    row_pitch_bytes=d_r * 2,
                    cta_contiguous_span_bytes=d_r * 2,
                    unique_bytes=total_elems * 2,
                    allocated_bytes=total_elems * 2,
                    issued_bytes_per_cta=bt * 4,
                    issued_byte_scope="per_cta_per_iteration",
                    access_role="payload",
                    allocation_ownership="input",
                ),
                MemoryAccess(
                    access_id="read_Cos_Sin",
                    allocation_id="Cos",
                    direction="read",
                    element_bytes=4,
                    vector_bytes_per_lane=4,
                    lane_address_pattern="contiguous",
                    active_lanes_per_wave=64,
                    row_pitch_bytes=d_r * 4,
                    cta_contiguous_span_bytes=d_r * 4,
                    unique_bytes=2 * t_r * d_r * 4,
                    allocated_bytes=2 * t_r * d_r * 4,
                    issued_bytes_per_cta=bt * 8,
                    issued_byte_scope="per_cta_per_iteration",
                    access_role="payload",
                    broadcast_factor=float(h_r),
                    allocation_ownership="input",
                ),
                MemoryAccess(
                    access_id="read_Slot",
                    allocation_id="Slot",
                    direction="read",
                    element_bytes=4,
                    vector_bytes_per_lane=4,
                    lane_address_pattern="broadcast",
                    active_lanes_per_wave=64,
                    row_pitch_bytes=t_r * 4,
                    cta_contiguous_span_bytes=4,
                    unique_bytes=t_r * 4,
                    allocated_bytes=t_r * 4,
                    issued_bytes_per_cta=4,
                    issued_byte_scope="per_cta_per_iteration",
                    access_role="metadata",
                    broadcast_factor=float(h_r * d_r),
                    allocation_ownership="input",
                ),
                MemoryAccess(
                    access_id="scatter_KV_cache",
                    allocation_id="KV_cache",
                    direction="write",
                    element_bytes=2,
                    vector_bytes_per_lane=2,
                    lane_address_pattern="indirect_scatter",
                    active_lanes_per_wave=64,
                    row_pitch_bytes=2048 * 2,
                    cta_contiguous_span_bytes=d_r * 2,
                    wave_stride_bytes=256 * 2,
                    unique_bytes=total_elems * 2,
                    allocated_bytes=t_r * 2048 * 2,
                    issued_bytes_per_cta=bt * 2,
                    issued_byte_scope="per_cta_per_iteration",
                    access_role="payload",
                    is_indirect=True,
                    gather_unique_lines_per_wave=1,
                    allocation_ownership="output",
                    address_dependency_kind="indexed_lookup",
                    lane_local_pattern="contiguous",
                ),
            ),
        )
        kp = KernelPlan(
            kernel_id=f"{opaque_id}_stage0",
            role="single",
            grid=GridPlan(
                grid_shape=(cta_count, 1, 1),
                threads_per_cta=bt,
                logical_task_shape=(t_r, h_r, d_r),
                productive_ctas=prod_ctas,
                cta_index_mapping="linear",
                active_predicate_fraction=1.0,
            ),
            live_values=LiveValueEstimate(
                accumulator_words=2,
                fragment_words=6,
                prefetch_words=0,
                reduction_words=0,
                index_words=8,
                control_words=4,
                scalar_words=16,
            ),
            loop_phases=(loop0,),
            execution_provenance=prov,
        )
        return (kp,)

    # w4_dit_adaln_gelu_res_bf16
    b_d = int(op_spec.params["batch_size"])
    s_d = int(op_spec.params["seq_len"])
    c_d = int(op_spec.params["cols"])
    total_elems = b_d * s_d * c_d
    total_vec = total_elems // 8
    prod_ctas = min(cta_count, (total_vec + bt - 1) // bt)
    trips = max(1, math.ceil(total_vec / max(1, prod_ctas * bt)))

    loop0 = LoopPhase(
        phase_id="adaln_gelu_residual_vec8_loop",
        iterations=trips,
        instructions=(
            InstructionGroup("adaln_idx_alu", "alu", 36.0, "lane_step", "int32", 8, waves),
            InstructionGroup("adaln_in_cvt", "cvt", 40.0, "lane_step", "bf16", 2, waves),
            InstructionGroup("gelu_tanh", "sfu_tanh", 8.0, "bundle_call", "fp32", 8, waves),
            InstructionGroup("adaln_fma", "fma", 48.0, "lane_step", "fp32", 6, waves),
            InstructionGroup("adaln_out_cvt", "bf16_cvt_fp32", 16.0, "lane_step", "bf16", 4, waves),
        ),
        memory_accesses=(
            MemoryAccess(
                access_id="read_X_Res",
                allocation_id="X",
                direction="read",
                element_bytes=2,
                vector_bytes_per_lane=16,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=64,
                row_pitch_bytes=c_d * 2,
                cta_contiguous_span_bytes=bt * 16,
                unique_bytes=2 * total_elems * 2,
                allocated_bytes=2 * total_elems * 2,
                issued_bytes_per_cta=bt * 32,
                issued_byte_scope="per_cta_per_iteration",
                access_role="payload",
                independent_load_groups=2,
                allocation_ownership="input",
            ),
            MemoryAccess(
                access_id="read_Scale_Shift_Gate",
                allocation_id="Scale",
                direction="read",
                element_bytes=2,
                vector_bytes_per_lane=16,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=64,
                row_pitch_bytes=c_d * 2,
                cta_contiguous_span_bytes=min(c_d * 2, bt * 16),
                unique_bytes=3 * b_d * c_d * 2,
                allocated_bytes=3 * b_d * c_d * 2,
                issued_bytes_per_cta=bt * 48,
                issued_byte_scope="per_cta_per_iteration",
                access_role="payload",
                independent_load_groups=3,
                broadcast_factor=float(s_d),
                allocation_ownership="input",
            ),
            MemoryAccess(
                access_id="write_Y",
                allocation_id="Y",
                direction="write",
                element_bytes=2,
                vector_bytes_per_lane=16,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=64,
                row_pitch_bytes=c_d * 2,
                cta_contiguous_span_bytes=bt * 16,
                unique_bytes=total_elems * 2,
                allocated_bytes=total_elems * 2,
                issued_bytes_per_cta=bt * 16,
                issued_byte_scope="per_cta_per_iteration",
                access_role="payload",
                allocation_ownership="output",
            ),
        ),
        edges=(DependencyEdge("read_X_Res", "gelu_tanh", kind="memory_wait"),),
    )

    kp = KernelPlan(
        kernel_id=f"{opaque_id}_stage0",
        role="single",
        grid=GridPlan(
            grid_shape=(cta_count, 1, 1),
            threads_per_cta=bt,
            logical_task_shape=(total_vec,),
            productive_ctas=prod_ctas,
            cta_index_mapping="linear",
            active_predicate_fraction=1.0,
        ),
        live_values=LiveValueEstimate(
            accumulator_words=8,
            fragment_words=40,
            prefetch_words=0,
            reduction_words=0,
            index_words=10,
            control_words=6,
            scalar_words=20,
        ),
        loop_phases=(loop0,),
        execution_provenance=prov,
    )
    return (kp,)


def _build_row_norm_or_gather_plan(
    opaque_id: str,
    op_spec: OperatorSpec,
    sig: Mapping[str, Any],
    cu_facts: Mapping[str, Any],
    decl_only: bool,
) -> Tuple[KernelPlan, ...]:
    rows = int(op_spec.params["rows"])
    cols = int(op_spec.params["cols"])
    dt = op_spec.numerical_contract.output_dtype
    eb = _elem_bytes(dt)
    split_k = int(sig["split_k"])
    cta_count = int(sig["cta_count"])
    bt = int(sig["block_threads"])
    rewrites = set(sig.get("rewrites", ()))
    prov = "declaration_only" if decl_only else "source_conditioned"

    is_gather = op_spec.family == "gather_norm"
    bag_len = int(op_spec.params.get("bag_length", 1))
    is_two_moment = (
        op_spec.params.get("norm_kind") == "layernorm"
        or op_spec.params.get("reduction_kind") in {"softmax", "softcap_softmax"}
        or is_gather
    )
    is_gated_res = op_spec.params.get("norm_kind") == "gated_residual_rmsnorm"
    is_softcap = op_spec.params.get("reduction_kind") == "softcap_softmax"

    if split_k == 1:
        rows_per_cta = max(1, rows // min(rows, cta_count))
        threads_per_row = max(1, bt // rows_per_cta)
        waves_per_row = max(1, threads_per_row // 64)
        waves_cta = max(1, bt // 64)
        vec_w = 4 if (eb == 4 or is_gather) else 8
        total_row_groups = (rows + rows_per_cta - 1) // rows_per_cta
        prod_ctas = min(cta_count, total_row_groups)
        outer_rg_trips = max(1, math.ceil(total_row_groups / max(1, prod_ctas)))
        needed_threads_per_row = max(1, math.ceil(cols / vec_w))
        active_threads_row = min(threads_per_row, needed_threads_per_row)
        active_frac = min(1.0, (active_threads_row * rows_per_cta) / float(bt))
        col_trips = max(1, math.ceil(cols / (threads_per_row * vec_w)))
        active_waves_cta = max(1, math.ceil((active_threads_row * rows_per_cta) / 64.0))

        retained_trips = 0
        if (
            "register_retain" in rewrites
            or (is_gather and col_trips == 1)
            or (not decl_only and bool(cu_facts["kernels"][0].get("has_let_v0_retain")))
        ):
            retained_trips = col_trips
        elif "partial_retain_168" in rewrites:
            retained_trips = min(col_trips, 16)
        elif "partial_retain_128" in rewrites:
            retained_trips = min(col_trips, 12)
        reread_trips = col_trips - retained_trips

        if "bsm_stage" in rewrites:
            smem_static = int(cu_facts["kernels"][0]["smem_static_bytes"])
            reread_trips = 0 if bool(cu_facts["kernels"][0].get("has_let_v0_retain")) else col_trips
        else:
            num_stats = 2 if is_two_moment else 1
            smem_static = waves_cta * num_stats * 4

        if is_gather:
            table_bytes = int(op_spec.params.get("vocab_rows", rows)) * cols * 2
            nominal_gather_bytes = rows * bag_len * cols * 2
            table_unique_bytes = min(table_bytes, nominal_gather_bytes)
            pass1_insts: Tuple[InstructionGroup, ...] = (
                InstructionGroup(
                    "gather_bag_fma",
                    "fma",
                    float(bag_len * vec_w + vec_w),
                    "lane_step",
                    "fp32",
                    bag_len,
                    active_waves_cta,
                ),
            )
            pass1_mems: Tuple[MemoryAccess, ...] = (
                MemoryAccess(
                    access_id="read_Idx_Wgt",
                    allocation_id="Idx",
                    direction="read",
                    element_bytes=4,
                    vector_bytes_per_lane=4,
                    lane_address_pattern="broadcast",
                    active_lanes_per_wave=min(64, active_threads_row),
                    row_pitch_bytes=bag_len * 4,
                    cta_contiguous_span_bytes=bag_len * 4,
                    unique_bytes=rows * bag_len * 8,
                    allocated_bytes=rows * bag_len * 8,
                    issued_bytes_per_cta=outer_rg_trips * rows_per_cta * bag_len * 8,
                    issued_byte_scope="per_cta_per_phase",
                    access_role="metadata",
                    allocation_ownership="input",
                    address_dependency_kind="independent",
                ),
                MemoryAccess(
                    access_id="gather_Table",
                    allocation_id="Table",
                    direction="read",
                    element_bytes=2,
                    vector_bytes_per_lane=vec_w * 2,
                    lane_address_pattern="indirect_gather",
                    active_lanes_per_wave=min(64, active_threads_row),
                    row_pitch_bytes=cols * 2,
                    cta_contiguous_span_bytes=cols * 2,
                    unique_bytes=table_unique_bytes,
                    allocated_bytes=table_bytes,
                    issued_bytes_per_cta=outer_rg_trips * rows_per_cta * bag_len * cols * 2,
                    issued_byte_scope="per_cta_per_phase",
                    access_role="payload",
                    is_indirect=True,
                    gather_unique_lines_per_wave=max(1, (min(64, active_threads_row) * vec_w * 2 + 127) // 128),
                    allocation_ownership="input",
                    address_dependency_kind="indexed_lookup",
                ),
            )
        else:
            in_streams = 2 if is_gated_res else 1
            extra_insts: List[InstructionGroup] = []
            if eb == 2:
                extra_insts.append(
                    InstructionGroup("pass1_in_cvt", "cvt", float(vec_w * in_streams), "lane_step", "bf16", 2, active_waves_cta)
                )
            extra_insts.append(
                InstructionGroup("pass1_fma", "fma", float(vec_w * 2), "lane_step", "fp32", 2, active_waves_cta)
            )
            if is_softcap:
                extra_insts.append(
                    InstructionGroup("softcap_tanh", "sfu_tanh", float(vec_w), "bundle_call", "fp32", vec_w, active_waves_cta)
                )
            pass1_insts = tuple(extra_insts)
            pass1_mems = (
                MemoryAccess(
                    access_id="read_X_pass1",
                    allocation_id="X",
                    direction="read",
                    element_bytes=eb,
                    vector_bytes_per_lane=vec_w * eb,
                    lane_address_pattern="contiguous",
                    active_lanes_per_wave=min(64, active_threads_row),
                    row_pitch_bytes=cols * eb,
                    cta_contiguous_span_bytes=min(cols * eb, active_threads_row * vec_w * eb),
                    unique_bytes=in_streams * rows * cols * eb,
                    allocated_bytes=in_streams * rows * cols * eb,
                    issued_bytes_per_cta=outer_rg_trips * in_streams * rows_per_cta * cols * eb,
                    issued_byte_scope="per_cta_per_phase",
                    access_role="payload",
                    independent_load_groups=in_streams,
                    allocation_ownership="input",
                ),
            )

        num_moments = 2 if is_two_moment else 1
        num_red_barriers = (2 if waves_per_row > 1 else 0) * num_moments
        if waves_per_row > 1:
            num_red_barriers += 1
        shfl_stages = 2 if waves_per_row > 1 else 1
        num_shuffles = shfl_stages * 6 * num_moments
        shfl_dep_row = shfl_stages * 6

        phase1 = LoopPhase(
            phase_id="row_reduction_pass1",
            iterations=outer_rg_trips * col_trips,
            instructions=pass1_insts,
            memory_accesses=pass1_mems,
            barriers_per_iter=0,
            shuffles_per_iter=0,
            staging_mode="shared_stage" if "bsm_stage" in rewrites else None,
        )

        # Pass 2 (normalize + optional reread + write output)
        is_softmax_family = op_spec.params.get("reduction_kind") in {"softmax", "softcap_softmax"}
        p2_insts: List[InstructionGroup] = [
            InstructionGroup(
                "norm_epilogue_fma",
                "fma",
                float(vec_w * (7 if (is_softmax_family or is_gated_res) else 3)),
                "lane_step",
                "fp32",
                6 if (is_softmax_family or is_gated_res) else 2,
                active_waves_cta,
            )
        ]
        if is_softmax_family:
            p2_insts.append(
                InstructionGroup("softmax_exp", "sfu_exp", float(vec_w * 2), "lane_step", "fp32", vec_w, active_waves_cta)
            )
        elif is_gated_res:
            if eb == 2:
                p2_insts.append(
                    InstructionGroup(
                        "gated_in_cvt",
                        "cvt",
                        float(vec_w * (2 + (2 if reread_trips > 0 else 0))),
                        "lane_step",
                        "bf16",
                        2,
                        active_waves_cta,
                    )
                )
            p2_insts.append(
                InstructionGroup("silu_gate_exp", "sfu_exp", float(vec_w), "lane_step", "fp32", vec_w, active_waves_cta)
            )
            p2_insts.append(
                InstructionGroup("gated_out_cvt", "bf16_cvt_fp32", float(vec_w * 2), "lane_step", "bf16", 4, active_waves_cta)
            )

        p2_mems: List[MemoryAccess] = []
        if reread_trips > 0:
            if is_gather:
                table_bytes_p2 = int(op_spec.params.get("vocab_rows", rows)) * cols * 2
                nominal_gather_bytes_p2 = rows * bag_len * cols * 2
                p2_mems.append(
                    MemoryAccess(
                        access_id="reread_Table_pass2",
                        allocation_id="Table",
                        direction="read",
                        element_bytes=2,
                        vector_bytes_per_lane=vec_w * 2,
                        lane_address_pattern="indirect_gather",
                        active_lanes_per_wave=min(64, active_threads_row),
                        row_pitch_bytes=cols * 2,
                        cta_contiguous_span_bytes=cols * 2,
                        unique_bytes=min(table_bytes_p2, nominal_gather_bytes_p2),
                        allocated_bytes=table_bytes_p2,
                        issued_bytes_per_cta=outer_rg_trips * rows_per_cta * bag_len * cols * 2 * (1 + (1 if is_two_moment else 0)),
                        issued_byte_scope="per_cta_per_phase",
                        access_role="payload",
                        is_indirect=True,
                        allocation_ownership="input",
                        address_dependency_kind="indexed_lookup",
                    )
                )
            else:
                reread_mult = 2 if (is_two_moment and "recompute_reread" in rewrites) else 1
                reread_bytes_row = reread_trips * threads_per_row * vec_w * eb * reread_mult
                p2_mems.append(
                    MemoryAccess(
                        access_id="reread_X_pass2",
                        allocation_id="X",
                        direction="read",
                        element_bytes=eb,
                        vector_bytes_per_lane=vec_w * eb,
                        lane_address_pattern="contiguous",
                        active_lanes_per_wave=min(64, active_threads_row),
                        row_pitch_bytes=cols * eb,
                        cta_contiguous_span_bytes=min(cols * eb, active_threads_row * vec_w * eb),
                        unique_bytes=rows * cols * eb,
                        allocated_bytes=rows * cols * eb,
                        issued_bytes_per_cta=outer_rg_trips * rows_per_cta * min(cols * eb * reread_mult, reread_bytes_row),
                        issued_byte_scope="per_cta_per_phase",
                        access_role="payload",
                        allocation_ownership="input",
                    )
                )

        if is_gated_res:
            p2_mems.append(
                MemoryAccess(
                    access_id="read_Gate",
                    allocation_id="Gate",
                    direction="read",
                    element_bytes=eb,
                    vector_bytes_per_lane=vec_w * eb,
                    lane_address_pattern="contiguous",
                    active_lanes_per_wave=min(64, active_threads_row),
                    row_pitch_bytes=cols * eb,
                    cta_contiguous_span_bytes=min(cols * eb, active_threads_row * vec_w * eb),
                    unique_bytes=rows * cols * eb,
                    allocated_bytes=rows * cols * eb,
                    issued_bytes_per_cta=outer_rg_trips * rows_per_cta * cols * eb,
                    issued_byte_scope="per_cta_per_phase",
                    access_role="payload",
                    allocation_ownership="input",
                )
            )

        p2_mems.append(
            MemoryAccess(
                access_id="write_norm_out",
                allocation_id=op_spec.outputs[0].name,
                direction="write",
                element_bytes=eb,
                vector_bytes_per_lane=vec_w * eb,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=min(64, active_threads_row),
                row_pitch_bytes=cols * eb,
                cta_contiguous_span_bytes=min(cols * eb, active_threads_row * vec_w * eb),
                unique_bytes=rows * cols * eb,
                allocated_bytes=rows * cols * eb,
                issued_bytes_per_cta=outer_rg_trips * rows_per_cta * cols * eb,
                issued_byte_scope="per_cta_per_phase",
                access_role="payload",
                allocation_ownership="output",
            )
        )

        red_sync_insts: Tuple[InstructionGroup, ...] = (
            ()
            if is_softmax_family
            else (InstructionGroup("stat_inv_rsqrt", "sfu_rsqrt", 1.0, "lane_step", "fp32", 1, 1),)
        )
        red_sync_phase = LoopPhase(
            phase_id="cross_wave_reduction_sync",
            iterations=outer_rg_trips,
            instructions=red_sync_insts,
            memory_accesses=(),
            barriers_per_iter=num_red_barriers,
            barrier_waves=waves_cta if num_red_barriers > 0 else None,
            shuffles_per_iter=shfl_dep_row,
            shuffle_instruction_count=num_shuffles,
            shuffle_dependency_depth=shfl_dep_row,
            shuffle_width=64,
        )

        epilogue0 = LoopPhase(
            phase_id="cross_wave_reduce_and_normalize_pass2",
            iterations=outer_rg_trips * col_trips,
            instructions=tuple(p2_insts),
            memory_accesses=tuple(p2_mems),
            barriers_per_iter=0,
            shuffles_per_iter=0,
        )

        kp0 = KernelPlan(
            kernel_id=f"{opaque_id}_stage0",
            role="single",
            grid=GridPlan(
                grid_shape=(cta_count, 1, 1),
                threads_per_cta=bt,
                logical_task_shape=(rows,),
                productive_ctas=prod_ctas,
                cta_index_mapping="row_fastest",
                active_predicate_fraction=max(0.01, active_frac),
            ),
            live_values=LiveValueEstimate(
                accumulator_words=2 if is_two_moment else 1,
                fragment_words=vec_w * 2,
                prefetch_words=retained_trips * vec_w,
                reduction_words=2,
                index_words=8,
                control_words=6,
                scalar_words=20,
                shared_static_bytes=smem_static,
                shared_dynamic_bytes=0,
                working_dtype="fp32",
            ),
            loop_phases=(phase1, red_sync_phase),
            epilogue_phases=(epilogue0,),
            execution_provenance=prov,
        )
        return (kp0,)

    # Two-kernel split_reread + split_reduction (always source_conditioned!)
    k0_f = cu_facts["kernels"][0]
    k1_f = cu_facts["kernels"][1]
    grid0, bt0, prod0 = int(k0_f["grid_ctas"]), int(k0_f["block_threads"]), int(k0_f["productive_ctas"])
    grid1, bt1, prod1 = int(k1_f["grid_ctas"]), int(k1_f["block_threads"]), int(k1_f["productive_ctas"])
    waves0 = max(1, bt0 // 64)
    waves1 = max(1, bt1 // 64)
    cols_per_split = (cols + split_k - 1) // split_k
    uses_u4_0 = bool(k0_f.get("uses_uint4_loads", True))
    vec_k0 = (4 if eb == 4 else 8) if (is_gather or uses_u4_0) else 1
    active_threads0 = min(bt0, max(1, cols_per_split // vec_k0))
    active_lanes0 = min(64, active_threads0)
    active_frac0 = min(1.0, active_threads0 / float(bt0))
    trips0 = max(1, math.ceil(cols_per_split / (bt0 * vec_k0)))
    in_streams0 = 2 if is_gated_res else 1

    # Nested recomputation multiplicity in pass 1 for 2-moment split reductions!
    if is_gather and k0_f["red_lambdas"]:
        # 1 (Bag for sum) + 2 (Bag for (x-mu)^2) + 2 * cols (inner _red_d loop for mu twice!) = 2*cols + 3
        recomp_mult0 = 2 * cols + 3
        base_op = "fma"
        base_steps_per_elem = bag_len * 2
    elif k0_f["red_lambdas"]:
        red_len = max(val for _, val in k0_f["red_lambdas"])
        if op_spec.params.get("norm_kind") == "layernorm":
            recomp_mult0 = 2 * red_len + 1
            base_op = "fma"
            base_steps_per_elem = 2
        else:
            # softmax or softcap_softmax recomputes row-wide max (1 tanhf per inner step!) for every split element
            recomp_mult0 = red_len + 1
            base_op = "sfu_tanh" if is_softcap else "fma"
            base_steps_per_elem = 1 if is_softcap else 2
    else:
        recomp_mult0 = 1
        base_op = "fma"
        base_steps_per_elem = 3 if is_gated_res else 2

    num_stats = 2 if is_two_moment else 1
    scratch_bytes = rows * split_k * num_stats * 4
    declared_stats_alloc_bytes = (
        int(cu_facts["scratch_buffers"][0][1])
        if cu_facts["scratch_buffers"]
        else scratch_bytes
    )

    active_w_p1 = max(1, math.ceil(active_threads0 / 64.0))
    p1_insts: List[InstructionGroup] = [
        InstructionGroup(
            "split_pass1_body",
            base_op,
            float(vec_k0 * base_steps_per_elem),
            "bundle_call" if base_op == "sfu_tanh" else "lane_step",
            "fp32",
            vec_k0 * base_steps_per_elem,
            active_w_p1,
        )
    ]
    if not is_gather and eb == 2:
        p1_insts.append(
            InstructionGroup(
                "split_pass1_in_cvt",
                "cvt",
                float(vec_k0 * in_streams0),
                "lane_step",
                "bf16",
                2,
                active_w_p1,
            )
        )
    if is_gather and k0_f["red_lambdas"]:
        p1_insts.append(
            InstructionGroup(
                "split_pass1_gather_cvt",
                "cvt",
                float(vec_k0 * bag_len),
                "lane_step",
                "bf16",
                vec_k0 * bag_len,
                active_w_p1,
            )
        )
        p1_insts.append(
            InstructionGroup(
                "split_pass1_gather_addr_alu",
                "alu",
                float(vec_k0 * bag_len * 7),
                "lane_step",
                "int32",
                vec_k0 * bag_len,
                active_w_p1,
            )
        )
    if is_softcap:
        p1_insts.append(
            InstructionGroup(
                "split_pass1_exp",
                "sfu_exp",
                float(vec_k0) / float(max(1, recomp_mult0)),
                "lane_step",
                "fp32",
                1,
                1,
            )
        )

    issued_per_cta_iter0 = vec_k0 * active_threads0 * (bag_len * 2 if is_gather else (eb * in_streams0))
    if is_gather:
        p1_in_alloc = int(op_spec.params.get("vocab_rows", rows)) * cols * 2
        p1_in_unique = min(p1_in_alloc, rows * bag_len * cols * 2)
    else:
        p1_in_unique = in_streams0 * rows * cols * eb
        p1_in_alloc = p1_in_unique
    loop0 = LoopPhase(
        phase_id="split_reduction_pass1_loop",
        iterations=trips0,
        instructions=tuple(p1_insts),
        memory_accesses=(
            MemoryAccess(
                access_id="read_split_pass1",
                allocation_id="Table" if is_gather else "X",
                direction="read",
                element_bytes=2 if is_gather else eb,
                vector_bytes_per_lane=2 if (recomp_mult0 > 1 and is_gather) else vec_k0 * eb,
                lane_address_pattern="indirect_gather" if is_gather else "contiguous",
                active_lanes_per_wave=active_lanes0,
                row_pitch_bytes=cols * (2 if is_gather else eb),
                cta_contiguous_span_bytes=min(cols, active_threads0 * vec_k0) * (2 if is_gather else eb),
                unique_bytes=p1_in_unique,
                allocated_bytes=p1_in_alloc,
                issued_bytes_per_cta=issued_per_cta_iter0,
                issued_byte_scope="per_cta_per_iteration",
                access_role="payload",
                independent_load_groups=1 if is_gather else in_streams0,
                is_indirect=is_gather,
                allocation_ownership="input",
                address_dependency_kind="indexed_lookup" if is_gather else "independent",
            ),
        ),
        barriers_per_iter=0,
        shuffles_per_iter=0,
        recomputation_multiplier=recomp_mult0,
    )
    stats_tasks_per_cta0 = max(1, math.ceil((rows * split_k) / max(1, prod0)))
    ep0_split = LoopPhase(
        phase_id="split_reduction_pass1_sync",
        iterations=stats_tasks_per_cta0,
        instructions=(),
        memory_accesses=(
            MemoryAccess(
                access_id="write_split_stats",
                allocation_id="scratch_stats",
                direction="write",
                element_bytes=4,
                vector_bytes_per_lane=num_stats * 4,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=1,
                row_pitch_bytes=split_k * num_stats * 4,
                cta_contiguous_span_bytes=num_stats * 4,
                unique_bytes=scratch_bytes,
                allocated_bytes=declared_stats_alloc_bytes,
                issued_bytes_per_cta=num_stats * 4,
                issued_byte_scope="per_cta_per_iteration",
                access_role="metadata",
                allocation_ownership="scratch",
            ),
        ),
        barriers_per_iter=2,
        barrier_waves=waves0,
        shuffles_per_iter=12,
        shuffle_instruction_count=12 * num_stats,
        shuffle_dependency_depth=12,
        shuffle_width=64,
    )

    kp0 = KernelPlan(
        kernel_id=f"{opaque_id}_stage0",
        role="reduction_pass1",
        grid=GridPlan(
            grid_shape=(grid0, 1, 1),
            threads_per_cta=bt0,
            logical_task_shape=(rows, split_k),
            productive_ctas=prod0,
            cta_index_mapping="split_fastest",
            active_predicate_fraction=max(0.01, active_frac0),
        ),
        live_values=LiveValueEstimate(
            accumulator_words=num_stats + 2,
            fragment_words=vec_k0 * 2,
            prefetch_words=0,
            reduction_words=4,
            index_words=10,
            control_words=6,
            scalar_words=24,
            shared_static_bytes=int(k0_f["smem_static_bytes"]),
            shared_dynamic_bytes=0,
            working_dtype="fp32",
        ),
        loop_phases=(loop0,),
        epilogue_phases=(ep0_split,),
        scratch_read_bytes=0,
        scratch_write_bytes=scratch_bytes,
        execution_provenance="source_conditioned",
    )

    vec_k1 = 4 if (eb == 4 or is_gather) else 8
    trips1 = max(1, math.ceil(cols / (bt1 * vec_k1)))
    active_threads1 = min(bt1, max(1, cols // vec_k1))
    is_softmax_split = op_spec.params.get("reduction_kind") in {"softmax", "softcap_softmax"}
    p2_insts_split: List[InstructionGroup] = [
        InstructionGroup(
            "split_pass2_norm_fma",
            "fma",
            float(vec_k1 * ((bag_len * 2 + 3) if is_gather else (8 if (is_softmax_split or is_gated_res) else 4))),
            "lane_step",
            "fp32",
            bag_len if is_gather else (6 if (is_softmax_split or is_gated_res) else 2),
            waves1,
        )
    ]
    if is_softcap:
        p2_insts_split.append(InstructionGroup("split_pass2_tanh", "sfu_tanh", float(vec_k1), "bundle_call", "fp32", vec_k1, waves1))
    if is_softmax_split or is_gated_res:
        p2_insts_split.append(InstructionGroup("split_pass2_exp", "sfu_exp", float(vec_k1), "lane_step", "fp32", vec_k1, waves1))
    if is_gated_res and eb == 2:
        p2_insts_split.append(InstructionGroup("split_pass2_in_cvt", "cvt", float(vec_k1 * 4), "lane_step", "bf16", 2, waves1))
        p2_insts_split.append(InstructionGroup("split_pass2_out_cvt", "bf16_cvt_fp32", float(vec_k1 * 2), "lane_step", "bf16", 4, waves1))

    rows_per_cta1 = max(1, math.ceil(rows / max(1, prod1)))
    scalar_reread_k1 = bool(k1_f.get("scalar_arg_t0_reread", False)) and not is_gather
    loop1_mems: List[MemoryAccess] = []
    if scalar_reread_k1 and is_gated_res:
        loop1_mems.append(
            MemoryAccess(
                access_id="reread_X_Res_scalar",
                allocation_id="X",
                direction="read",
                element_bytes=eb,
                vector_bytes_per_lane=eb,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=min(64, active_threads1),
                row_pitch_bytes=cols * eb,
                cta_contiguous_span_bytes=cols * eb,
                unique_bytes=2 * rows * cols * eb,
                allocated_bytes=2 * rows * cols * eb,
                issued_bytes_per_cta=rows_per_cta1 * 2 * cols * eb,
                issued_byte_scope="per_cta_per_phase",
                access_role="payload",
                allocation_ownership="input",
            )
        )
        loop1_mems.append(
            MemoryAccess(
                access_id="read_Gate_pass2",
                allocation_id="Gate",
                direction="read",
                element_bytes=eb,
                vector_bytes_per_lane=vec_k1 * eb,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=min(64, active_threads1),
                row_pitch_bytes=cols * eb,
                cta_contiguous_span_bytes=cols * eb,
                unique_bytes=rows * cols * eb,
                allocated_bytes=rows * cols * eb,
                issued_bytes_per_cta=rows_per_cta1 * cols * eb,
                issued_byte_scope="per_cta_per_phase",
                access_role="payload",
                allocation_ownership="input",
            )
        )
    else:
        if is_gather:
            reread_alloc1 = int(op_spec.params.get("vocab_rows", rows)) * cols * 2
            reread_uniq1 = min(reread_alloc1, rows * bag_len * cols * 2)
        else:
            reread_uniq1 = rows * cols * eb * (3 if is_gated_res else 1)
            reread_alloc1 = reread_uniq1
        loop1_mems.append(
            MemoryAccess(
                access_id="reread_input_pass2",
                allocation_id="Table" if is_gather else "X",
                direction="read",
                element_bytes=2 if is_gather else eb,
                vector_bytes_per_lane=4 if is_gather else (eb if scalar_reread_k1 else vec_k1 * eb),
                lane_address_pattern="indirect_gather" if is_gather else "contiguous",
                active_lanes_per_wave=min(64, active_threads1),
                row_pitch_bytes=cols * (2 if is_gather else eb),
                cta_contiguous_span_bytes=cols * (2 if is_gather else eb),
                unique_bytes=reread_uniq1,
                allocated_bytes=reread_alloc1,
                issued_bytes_per_cta=rows_per_cta1 * ((bag_len * cols * 2) if is_gather else (cols * eb * (3 if is_gated_res else 1))),
                issued_byte_scope="per_cta_per_phase",
                access_role="payload",
                is_indirect=is_gather,
                allocation_ownership="input",
                address_dependency_kind="indexed_lookup" if is_gather else "independent",
            )
        )
    loop1_mems.append(
        MemoryAccess(
            access_id="write_final_out",
            allocation_id=op_spec.outputs[0].name,
            direction="write",
            element_bytes=eb,
            vector_bytes_per_lane=vec_k1 * eb,
            lane_address_pattern="contiguous",
            active_lanes_per_wave=min(64, active_threads1),
            row_pitch_bytes=cols * eb,
            cta_contiguous_span_bytes=cols * eb,
            unique_bytes=rows * cols * eb,
            allocated_bytes=rows * cols * eb,
            issued_bytes_per_cta=rows_per_cta1 * cols * eb,
            issued_byte_scope="per_cta_per_phase",
            access_role="payload",
            allocation_ownership="output",
        )
    )

    loop1 = LoopPhase(
        phase_id="split_merge_and_reread_normalize_loop",
        iterations=rows_per_cta1 * trips1,
        instructions=tuple(p2_insts_split),
        memory_accesses=tuple(loop1_mems),
        barriers_per_iter=0,
        shuffles_per_iter=0,
    )
    ep1_insts: Tuple[InstructionGroup, ...] = (
        ()
        if is_softmax_split
        else (InstructionGroup("split_merge_inv_rsqrt", "sfu_rsqrt", 1.0, "lane_step", "fp32", 1, 1),)
    )
    ep1_split = LoopPhase(
        phase_id="split_merge_sync",
        iterations=rows_per_cta1,
        instructions=ep1_insts,
        memory_accesses=(
            MemoryAccess(
                access_id="read_split_stats",
                allocation_id="scratch_stats",
                direction="read",
                element_bytes=4,
                vector_bytes_per_lane=4,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=min(64, split_k),
                row_pitch_bytes=split_k * num_stats * 4,
                cta_contiguous_span_bytes=split_k * num_stats * 4,
                unique_bytes=scratch_bytes,
                allocated_bytes=declared_stats_alloc_bytes,
                issued_bytes_per_cta=split_k * num_stats * 4,
                issued_byte_scope="per_cta_per_iteration",
                access_role="metadata",
                allocation_ownership="scratch",
            ),
        ),
        barriers_per_iter=2,
        barrier_waves=waves1,
        shuffles_per_iter=6,
        shuffle_instruction_count=6 * num_stats,
        shuffle_dependency_depth=6,
        shuffle_width=64,
    )

    kp1 = KernelPlan(
        kernel_id=f"{opaque_id}_stage1",
        role="reduction_pass2",
        grid=GridPlan(
            grid_shape=(grid1, 1, 1),
            threads_per_cta=bt1,
            logical_task_shape=(rows,),
            productive_ctas=prod1,
            cta_index_mapping="row_fastest",
            active_predicate_fraction=min(1.0, active_threads1 / float(bt1)),
        ),
        live_values=LiveValueEstimate(
            accumulator_words=num_stats + 2,
            fragment_words=vec_k1 * 2,
            prefetch_words=0,
            reduction_words=2,
            index_words=8,
            control_words=6,
            scalar_words=20,
            shared_static_bytes=int(k1_f["smem_static_bytes"]),
            shared_dynamic_bytes=0,
            working_dtype="fp32",
        ),
        prologue_phases=(ep1_split,),
        loop_phases=(loop1,),
        scratch_read_bytes=scratch_bytes,
        scratch_write_bytes=0,
        execution_provenance="source_conditioned",
    )
    return (kp0, kp1)


def _compute_opaque_id(case_id: str, canonical_sig: Mapping[str, Any]) -> str:
    payload = json.dumps(
        {
            "salt": BLIND_OPAQUE_ID_SALT,
            "case_id": case_id,
            "canonical_sig": canonical_sig,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    # RFC 4648 base32 uses [a-z2-7], eliminating hex digits 0/1/50 patterns such as c550/cand0/k0_
    b32 = base64.b32encode(digest).decode("ascii").lower().rstrip("=")
    return f"prog_{b32[:26]}"


def _infer_batch_n(executed: bool, t_full_median_us: Optional[float]) -> Optional[int]:
    if not executed or t_full_median_us is None:
        return None
    if t_full_median_us < 250.0:
        return 16
    if t_full_median_us < 1500.0:
        return 8
    return 4


def audit_blind_manifest_zero_leakage(blind_manifest: Mapping[str, Any]) -> List[str]:
    """Recursively scan every dictionary key and string value for prohibited leakage tokens."""
    violations: List[str] = []
    lowered_tokens = [(tok, tok.lower()) for tok in PROHIBITED_BLIND_TOKENS]

    def _check_str(text: str, json_path: str, kind: str) -> None:
        low = text.lower()
        for orig_tok, low_tok in lowered_tokens:
            if low_tok in low:
                violations.append(
                    f"{json_path} ({kind}) contains prohibited token {orig_tok!r}: {text!r}"
                )
        for label, rx in PROHIBITED_BLIND_REGEXES:
            if rx.search(text):
                violations.append(
                    f"{json_path} ({kind}) matches prohibited pattern {label!r}: {text!r}"
                )

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, Mapping):
            for k, v in node.items():
                k_str = str(k)
                child_path = f"{path}.{k_str}"
                _check_str(k_str, child_path, "key")
                _walk(v, child_path)
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")
        elif isinstance(node, str):
            _check_str(node, path, "value")

    _walk(blind_manifest, "$")
    return violations


def _derive_lock2_cache_protocol(
    frozen_cands: Sequence[Mapping[str, Any]],
    lock1_case: Mapping[str, Any],
) -> str:
    """Derive canonical ExecutionContext.cache_protocol strictly from pre-execution Lock-2 `cold_ring`."""
    rings = {
        int(fc["cold_ring"])
        for fc in frozen_cands
        if fc.get("cold_ring") is not None
    }
    if len(rings) > 1:
        raise ValueError(f"Inconsistent predeclared cold_ring values within case: {sorted(rings)}")
    if len(rings) == 1:
        ring_sz = next(iter(rings))
        return "warm_cache" if ring_sz == 1 else "rotate_all"

    raw_regime = str(lock1_case.get("cache_regime") or "").strip().lower()
    if raw_regime in {"warm_single", "warm", "warm_cache", "l2_resident"}:
        return "warm_cache"
    return "rotate_all"


def import_partition_w_corpus(
    frozen_manifest_path: Path = DEFAULT_V3_FROZEN_MANIFEST_PATH,
    live_results_path: Path = DEFAULT_V3_LIVE_RESULTS_PATH,
    v3_repo_root: Path = DEFAULT_V3_REPO_ROOT,
    lock1_design_path: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Read frozen Partition W manifests + .cu sources and build sanitized blind & scorer JSON payloads."""
    resolved_lock1_path = (
        lock1_design_path
        if lock1_design_path is not None
        else (v3_repo_root / "c550_machine_opt" / "profiles" / "manifests" / "v3_lock1_partition_w_design.json")
    )
    lock1_design = json.loads(resolved_lock1_path.read_text(encoding="utf-8"))
    frozen = json.loads(frozen_manifest_path.read_text(encoding="utf-8"))
    live = json.loads(live_results_path.read_text(encoding="utf-8"))

    lock1_cases: Dict[str, Mapping[str, Any]] = {
        str(c["case_id"]): c
        for part_key in ("W3", "W4")
        for c in lock1_design.get("cases", {}).get(part_key, ())
    }
    pools: Mapping[str, Sequence[Mapping[str, Any]]] = frozen["frozen_w3_w4_candidate_pools"]
    live_cases: Dict[str, Mapping[str, Any]] = {**live["W3"], **live["W4"]}
    op_specs = build_partition_w_operator_specs()

    if (
        set(pools.keys()) != set(op_specs.keys())
        or set(pools.keys()) != set(live_cases.keys())
        or set(pools.keys()) != set(lock1_cases.keys())
    ):
        raise ValueError("Mismatch among Lock-1 design, frozen candidate pools, live W3/W4 cases, and OperatorSpec table")

    blind_cases: List[Dict[str, Any]] = []
    scorer_programs: Dict[str, Dict[str, Any]] = {}
    seen_opaque_ids: set[str] = set()

    total_programs = 0
    verified_programs = 0
    realization_matched_programs = 0
    unexecuted_programs = 0
    verify_failed_programs = 0
    verified_1k = 0
    verified_2k = 0
    verified_launches = 0
    total_launches = 0
    decl_only_all = 0
    src_cond_all = 0
    decl_only_verified = 0
    src_cond_verified = 0
    decl_only_verified_launches = 0
    src_cond_verified_launches = 0
    valid_cases = 0
    multichoice_cases = 0

    for case_id, cands in pools.items():
        op_spec = op_specs[case_id]
        live_case = live_cases[case_id]
        live_map = {str(c["cand_id"]): c for c in live_case["candidates"]}
        ext_base = live_case.get("external_baseline") or {}
        mcblas_body_us = ext_base.get("t_body_median_us")
        mcblas_full_us = ext_base.get("t_full_median_us")

        cache_proto = _derive_lock2_cache_protocol(cands, lock1_cases[case_id])
        exec_ctx = ExecutionContext(
            context_id=f"{case_id}_stream_ctx",
            timing_mode="stream_amortized",
            cache_protocol=cache_proto,
        )

        case_blind_candidates: List[Dict[str, Any]] = []
        case_verified_count = 0

        for orig_rank, f_cand in enumerate(cands):
            total_programs += 1
            cand_name = str(f_cand["cand_id"])
            l_cand = live_map[cand_name]

            cu_path = v3_repo_root / str(f_cand["cu_rel_path"])
            cu_bytes = cu_path.read_bytes()
            actual_sha = hashlib.sha256(cu_bytes).hexdigest()
            if actual_sha != str(f_cand["cu_sha256"]):
                raise ValueError(f"Frozen .cu SHA-256 mismatch on {cand_name}")
            cu_facts = _extract_cu_kernels_facts(cu_bytes.decode("utf-8"))

            sig = f_cand["strategy_sig"]
            sanitized_me = _sanitize_movement_mode(str(sig["movement_engine"]))
            sanitized_rw = _sanitize_rewrites(sig.get("rewrites", ()))
            decl_only, prov_reason = _classify_declaration_only(op_spec, sig)

            canonical_sig = {
                "primary_unit": str(sig["primary_unit"]),
                "movement_mode": sanitized_me,
                "pipeline_stages": int(sig["pipeline_stages"]),
                "split_k": int(sig["split_k"]),
                "lane_mapping": str(sig["lane_mapping"]),
                "e_lanes": int(sig["e_lanes"]),
                "cta_count": int(sig["cta_count"]),
                "block_threads": int(sig["block_threads"]),
                "rewrites": list(sanitized_rw),
            }
            opaque_id = _compute_opaque_id(case_id, canonical_sig)
            if opaque_id in seen_opaque_ids:
                raise ValueError(f"Duplicate opaque_id collision detected: {opaque_id}")
            seen_opaque_ids.add(opaque_id)

            if op_spec.family == "contraction":
                kernels = _build_contraction_plan(opaque_id, op_spec, sig, cu_facts)
            elif op_spec.family == "attention":
                kernels = _build_attention_plan(opaque_id, op_spec, sig, cu_facts)
            elif op_spec.params.get("reduction_ways") is not None:
                kernels = _build_mixed_reduction_plan(opaque_id, op_spec, sig, decl_only)
            elif op_spec.family == "elementwise_fused":
                kernels = _build_elementwise_or_scatter_plan(opaque_id, op_spec, sig, decl_only)
            else:
                kernels = _build_row_norm_or_gather_plan(opaque_id, op_spec, sig, cu_facts, decl_only)

            # Internal cross-check: reconstructed kernel launches and productive CTAs must match actual source
            emitted_geoms = f_cand["emitted_launch_geometry"]
            if len(kernels) != len(emitted_geoms):
                raise AssertionError(
                    f"Kernel count mismatch on {cand_name}: plan={len(kernels)} vs emitted={len(emitted_geoms)}"
                )
            for k_idx, (kp, eg, kf) in enumerate(zip(kernels, emitted_geoms, cu_facts["kernels"])):
                if kp.grid.launched_ctas != int(eg["grid_dims"][0]):
                    raise AssertionError(
                        f"Launched CTA mismatch on {cand_name} k{k_idx}: {kp.grid.launched_ctas} vs {eg['grid_dims'][0]}"
                    )
                if kp.grid.threads_per_cta != int(eg["block_dims"][0]):
                    raise AssertionError(
                        f"Threads/CTA mismatch on {cand_name} k{k_idx}: {kp.grid.threads_per_cta} vs {eg['block_dims'][0]}"
                    )
                if kp.grid.productive_ctas != int(kf["productive_ctas"]):
                    raise AssertionError(
                        f"Productive CTA mismatch on {cand_name} k{k_idx}: {kp.grid.productive_ctas} vs {kf['productive_ctas']}"
                    )

            strategy_family = f"{op_spec.family}_{sig['primary_unit']}_{sanitized_me}"
            prog_plan = ProgramPlan(
                plan_id=opaque_id,
                operator_id=case_id,
                strategy_family=strategy_family,
                kernels=kernels,
                description=f"Sanitized {len(kernels)}-stage schedule for {case_id}",
                metadata={
                    "declared_strategy": canonical_sig,
                    "execution_provenance": "declaration_only" if decl_only else "source_conditioned",
                    "provenance_reason": prov_reason,
                },
            )

            case_blind_candidates.append(
                {
                    "opaque_id": opaque_id,
                    "program_plan": prog_plan.to_dict(),
                }
            )

            executed = bool(l_cand.get("executed", False))
            verified = bool(l_cand.get("verified", False))
            mandatory_isa = bool(
                l_cand.get(
                    "mandatory_realization_passed",
                    f_cand.get("mandatory_realization_passed", False),
                )
            )
            nk = len(kernels)
            total_launches += nk

            if prog_plan.execution_provenance == "declaration_only":
                decl_only_all += 1
            else:
                src_cond_all += 1

            if not executed:
                unexecuted_programs += 1
            elif not verified:
                verify_failed_programs += 1
            else:
                verified_programs += 1
                case_verified_count += 1
                verified_launches += nk
                if nk == 1:
                    verified_1k += 1
                elif nk == 2:
                    verified_2k += 1
                if mandatory_isa:
                    realization_matched_programs += 1
                if prog_plan.execution_provenance == "declaration_only":
                    decl_only_verified += 1
                    decl_only_verified_launches += nk
                else:
                    src_cond_verified += 1
                    src_cond_verified_launches += nk

            t_body_us = l_cand.get("t_body_median_us") if executed else None
            t_full_us = l_cand.get("t_full_median_us") if executed else None
            batch_n = _infer_batch_n(executed, t_full_us)

            asm_list = f_cand.get("asm_summary") or []
            rt_list = l_cand.get("runtime_kernel_attrs") or []
            per_kernel_meta: List[Dict[str, Any]] = []
            for k_idx, kp in enumerate(kernels):
                asm_k = asm_list[k_idx] if k_idx < len(asm_list) else {}
                rt_k = rt_list[k_idx] if k_idx < len(rt_list) else {}
                per_kernel_meta.append(
                    {
                        "kernel_index": k_idx,
                        "orig_kernel_id": asm_k.get("kernel_id") or rt_k.get("kernel_id"),
                        "num_regs": rt_k.get("num_regs"),
                        "mt_regs": asm_k.get("num_mt_regs"),
                        "st_regs": None,
                        "shared_bytes": (
                            rt_k.get("shared_bytes")
                            if rt_k.get("shared_bytes") is not None
                            else asm_k.get("bsm_bytes")
                        ),
                        "local_bytes": rt_k.get("local_bytes", asm_k.get("private_size")),
                        "spills": asm_k.get("spill_op_count", 0),
                        "runtime_occupancy_max_blocks_per_cu": rt_k.get("active_blocks_per_cu"),
                        "launched_ctas": kp.grid.launched_ctas,
                        "productive_ctas": kp.grid.productive_ctas,
                        "threads_per_cta": kp.grid.threads_per_cta,
                        "mma_total_count": asm_k.get("mma_total_count"),
                        "ldg_b128_count": asm_k.get("ldg_b128_count"),
                        "ldg_b128_bsm_count": asm_k.get("ldg_b128_bsm_count"),
                        "sm_bperm_b32_count": asm_k.get("sm_bperm_b32_count"),
                    }
                )

            scorer_programs[opaque_id] = {
                "opaque_id": opaque_id,
                "case_id": case_id,
                "partition": str(live_case["partition"]),
                "cand_name": cand_name,
                "plan_kernel_id": str(f_cand["plan_kernel_id"]),
                "original_v3_rank": orig_rank,
                "cu_sha256": actual_sha,
                "executed": executed,
                "verified": verified,
                "mandatory_isa_passed": mandatory_isa,
                "execution_error": l_cand.get("error"),
                "max_abs_err": l_cand.get("max_abs_err"),
                "max_rel_err": l_cand.get("max_rel_err"),
                "T_body_us": t_body_us,
                "T_body_iqr_us": l_cand.get("t_body_iqr_us") if executed else None,
                "T_full_us": t_full_us,
                "T_full_iqr_us": l_cand.get("t_full_iqr_us") if executed else None,
                "batch_n": batch_n,
                "cold_ring": int(f_cand.get("cold_ring", live_case.get("cold_ring", 1))),
                "v3_pred_body_us": f_cand.get("v3_111_pred_body_us"),
                "v3_pred_full_us": f_cand.get("v3_111_pred_full_us"),
                "v3_modeled_blocks_per_cu": sig.get("blocks_per_cu"),
                "mcblas_body_us": mcblas_body_us,
                "mcblas_full_us": mcblas_full_us,
                "n_kernels": nk,
                "launched_ctas": [kp.grid.launched_ctas for kp in kernels],
                "productive_ctas": [kp.grid.productive_ctas for kp in kernels],
                "execution_provenance": prog_plan.execution_provenance,
                "per_kernel": per_kernel_meta,
            }

        if case_verified_count >= 1:
            valid_cases += 1
        if case_verified_count >= 2:
            multichoice_cases += 1

        # Permute candidate order deterministically by salted opaque_id (destroys cand0..N sort order
        # and guarantees 100% invariance to input candidate ordering).
        shuffled_candidates = sorted(case_blind_candidates, key=lambda item: str(item["opaque_id"]))
        blind_cases.append(
            {
                "case_id": case_id,
                "operator_spec": op_spec.to_dict(),
                "execution_context": exec_ctx.to_dict(),
                "candidates": shuffled_candidates,
            }
        )

    blind_manifest: Dict[str, Any] = {
        "schema_version": "1.0",
        "manifest_kind": "partition_w_sanitized_blind_schedules",
        "total_cases": len(blind_cases),
        "total_programs": total_programs,
        "cases": blind_cases,
    }

    leakage_violations = audit_blind_manifest_zero_leakage(blind_manifest)
    if leakage_violations:
        raise ValueError(
            f"Blind manifest failed zero-leakage audit ({len(leakage_violations)} violations):\n"
            + "\n".join(leakage_violations[:20])
        )

    scorer_key: Dict[str, Any] = {
        "schema_version": "1.0",
        "manifest_kind": "partition_w_sealed_scorer_and_diagnostic_key",
        "source_lock1_sha256": frozen.get("lock1_sha256"),
        "source_lock2a_sha256": frozen.get("lock2a_sha256"),
        "summary": {
            "total_cases": len(blind_cases),
            "valid_cases": valid_cases,
            "multi_choice_cases": multichoice_cases,
            "total_programs": total_programs,
            "verified_programs": verified_programs,
            "realization_matched_programs": realization_matched_programs,
            "unexecuted_programs": unexecuted_programs,
            "verification_failed_programs": verify_failed_programs,
            "verified_single_kernel_programs": verified_1k,
            "verified_two_kernel_programs": verified_2k,
            "verified_kernel_launches": verified_launches,
            "total_kernel_launches": total_launches,
            "declaration_only_programs_all": decl_only_all,
            "source_conditioned_programs_all": src_cond_all,
            "declaration_only_programs_verified": decl_only_verified,
            "source_conditioned_programs_verified": src_cond_verified,
            "declaration_only_launches_verified": decl_only_verified_launches,
            "source_conditioned_launches_verified": src_cond_verified_launches,
        },
        "programs": dict(sorted(scorer_programs.items())),
    }

    return blind_manifest, scorer_key


def write_partition_w_manifests(
    out_dir: Path = DEFAULT_MANIFEST_OUT_DIR,
    frozen_manifest_path: Path = DEFAULT_V3_FROZEN_MANIFEST_PATH,
    live_results_path: Path = DEFAULT_V3_LIVE_RESULTS_PATH,
    v3_repo_root: Path = DEFAULT_V3_REPO_ROOT,
    lock1_design_path: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """Import Partition W corpus, verify zero leakage, and write separated blind and scorer JSON files."""
    blind_manifest, scorer_key = import_partition_w_corpus(
        frozen_manifest_path=frozen_manifest_path,
        live_results_path=live_results_path,
        v3_repo_root=v3_repo_root,
        lock1_design_path=lock1_design_path,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    blind_path = out_dir / BLIND_MANIFEST_FILENAME
    scorer_path = out_dir / SCORER_KEY_FILENAME

    blind_path.write_text(json.dumps(blind_manifest, indent=2) + "\n", encoding="utf-8")
    scorer_path.write_text(json.dumps(scorer_key, indent=2) + "\n", encoding="utf-8")
    return blind_path, scorer_path


if __name__ == "__main__":
    b_path, s_path = write_partition_w_manifests()
    s_data = json.loads(s_path.read_text(encoding="utf-8"))
    print(f"Wrote blind manifest: {b_path}")
    print(f"Wrote scorer key:     {s_path}")
    print("Summary:", json.dumps(s_data["summary"], indent=2))
