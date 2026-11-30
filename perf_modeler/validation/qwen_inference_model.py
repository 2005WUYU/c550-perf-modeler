"""基于真实算子派发元数据将 Kineto ATen 叶节点映射至统一 C550 物理代价模型 (Qwen Inference Route Adapter)。

设计准则（防过拟合与零真值泄漏）：
1. 仅读取输入张量形状、数值类型、多维物理步幅、标量常量参数及派发核函数符号/网格配置（不含任何实测耗时或计数器）；
2. 完整填充 TensorContract.physical_strides，并按 ATen TensorIterator 规则推导输出张量物理步幅
   （显式预分配输出保留原步幅；全秩稠密同置换输入保留置换物理布局；其余新建输出采用行连续步幅）；
3. 同时支持逐调用设备核体耗时预测与整步主机-设备单流生产者-消费者时间线仿真。
"""

import ast
from collections import Counter
from dataclasses import asdict, replace
from functools import lru_cache
import heapq
import json
from math import ceil, prod
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..core.comm_overlap_model import calibrated_mccl_protocol, estimate_comm_stage_us, mccl_protocol_from_symbol
from ..core.constraint_pruner import check_constraints_and_occupancy
from ..core.cost_estimator import evaluate_strategy_cost
from ..core.strategy_generator import generate_candidate_strategies
from ..core.host_device_timeline import (
    HostDeviceKernelEvent,
    HostDeviceTimelineConfig,
    TimelineStepResult,
    simulate_grouped_step_timeline,
    simulate_ordered_stream_timeline,
)
from ..core.tensor_iterator import (
    TensorIteratorOperand,
    split_tensor_iterator_32bit,
)
from ..schemas.kernel_schema import (
    AlgorithmicDAG,
    AxisSpec,
    DynamicStats,
    KernelSpec,
    NumericalContract,
    StageNode,
    StageOpCounts,
    TensorAccessSpec,
    TensorContract,
)
from ..schemas.profile_schema import HardwareProfile
from ..schemas.types import (
    AxisRole,
    Difficulty,
    Domain,
    DType,
    ExecutionMode,
    MemoryLayout,
    MovementEngine,
    ReductionPolicy,
    StageKind,
    StorageSpace,
    SwizzleMode,
    WaitPolicy,
)


class Unmapped(ValueError):
    """算子操作数或派发元数据不足以唯一确定底层物理执行路径。"""


_DTYPES: Dict[str, DType] = {
    "c10::BFloat16": DType.BF16,
    "c10::Half": DType.FP16,
    "c10::Float8_e4m3fn": DType.FP8_E4M3,
    "c10::Float8_e4m3fnuz": DType.FP8_E4M3,
    "c10::Float8_e5m2": DType.FP8_E5M2,
    "c10::Float8_e5m2fnuz": DType.FP8_E5M2,
    "float": DType.FP32,
    "double": DType.FP64,
    "long int": DType.INT64,
    "long": DType.INT64,
    "int": DType.INT32,
    "signed char": DType.INT8,
    "char": DType.INT8,
    "int8_t": DType.INT8,
    "bool": DType.UINT8,
    "unsigned char": DType.UINT8,
    "uint8_t": DType.UINT8,
}


def _row_contiguous_strides(shape: Sequence[int]) -> Tuple[int, ...]:
    if not shape:
        return ()
    out = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        out[i] = acc
        acc *= max(1, int(shape[i]))
    return tuple(out)


def _axis(name: str, size: int, tile: int, role: AxisRole = AxisRole.PARALLEL) -> AxisSpec:
    return AxisSpec(name, max(1, int(size)), role, (max(1, int(tile)),))


def _tensor(
    name: str,
    shape: Sequence[int],
    dtype: DType,
    strides: Sequence[int] = (),
    role: str = "input",
    matrix: bool = False,
    alignment_bytes: int = 128,
) -> TensorContract:
    shp = tuple(int(d) for d in shape)
    phys_st: Optional[Tuple[int, ...]] = (
        tuple(int(s) for s in strides) if (strides and len(strides) == len(shp)) else (
            () if len(shp) == 0 else None
        )
    )
    varying = [int(s) for d, s in zip(shp, strides) if int(d) > 1 and int(s) > 0]
    lane_stride = min(varying, default=1) if matrix else next(reversed(varying), 1)
    column = len(shp) >= 2 and len(strides) == len(shp) and int(strides[-2]) == 1 and int(strides[-1]) > 1
    return TensorContract(
        name=name,
        shape=shp,
        dtype=dtype,
        role=role,
        alignment_bytes=max(1, int(alignment_bytes)),
        stride_elements=max(1, lane_stride),
        layout=MemoryLayout.COL_MAJOR if column else MemoryLayout.ROW_MAJOR,
        physical_strides=phys_st,
    )


def _operand(sig: Dict[str, Any], i: int, name: str, **kwargs: Any) -> TensorContract:
    typ = sig["input_types"][i]
    if typ not in _DTYPES:
        raise Unmapped(f"Operand {i} type {typ!r} has no tensor dtype mapping")
    return _tensor(name, sig["input_dims"][i], _DTYPES[typ], sig["input_strides"][i], **kwargs)


def _val(sig: Dict[str, Any], i: int) -> Any:
    return ast.literal_eval(str(sig["concrete_inputs"][i]))


def _broadcast(shapes: Sequence[Sequence[int]]) -> Tuple[int, ...]:
    out: List[int] = []
    for i in range(1, max((len(s) for s in shapes), default=0) + 1):
        sizes = {int(s[-i]) for s in shapes if len(s) >= i and int(s[-i]) != 1}
        if len(sizes) > 1:
            raise Unmapped(f"Incompatible tensor broadcast shapes {shapes}")
        out.append(next(iter(sizes), 1))
    return tuple(reversed(out))


def _infer_pointwise_output_strides(
    out_shape: Tuple[int, ...],
    reads: Sequence[Tuple[TensorContract, Sequence[int]]],
) -> Tuple[int, ...]:
    """还原 ATen TensorIterator 新建输出张量步幅规则：全秩稠密同置换输入保留其物理布局，否则分配行连续布局。"""
    if not out_shape:
        return ()
    full_dense_inputs = [
        t
        for t, _ in reads
        if t.shape == out_shape and t.physical_strides is not None and t.is_physically_dense()
    ]
    if full_dense_inputs:
        ref_order = full_dense_inputs[0].physical_axis_order()
        if ref_order is not None and all(t.physical_axis_order() == ref_order for t in full_dense_inputs[1:]):
            assert full_dense_inputs[0].physical_strides is not None
            return full_dense_inputs[0].physical_strides
    return _row_contiguous_strides(out_shape)


def _blocks(activity: Dict[str, Any]) -> int:
    return max(1, int(prod(activity.get("grid") or (1,))))


def _spec(
    sig: Dict[str, Any],
    family: str,
    pathway: str,
    tensors: List[TensorContract],
    axes: List[AxisSpec],
    stage: StageNode,
    meta: Dict[str, Any],
    activity: Dict[str, Any],
    *,
    mul: Optional[DType] = None,
    acc: DType = DType.FP32,
    vector_widths: Tuple[int, ...] = (16, 4),
    **strategy: Any,
) -> Tuple[KernelSpec, Dict[str, Any]]:
    op = sig["op"]
    dtype = mul or tensors[0].dtype
    threads = max(64, int(prod(activity.get("block") or (256,))))
    dag = AlgorithmicDAG(
        dag_id=family,
        name=pathway,
        description=pathway,
        axes=axes,
        stages=[stage],
        is_framework_baseline=True,
        block_threads_candidates=(threads,),
        vector_width_bytes_candidates=vector_widths,
        mul_dtype_candidates=(dtype,),
        acc_dtype_candidates=(acc,),
        **strategy,
    )
    return (
        KernelSpec(
            op_id=op,
            name=op,
            domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.SIMPLE,
            config_id=family,
            description=pathway,
            tensors=tensors,
            candidate_dags=[dag],
            numerical_contract=NumericalContract(dtype, acc),
            execution_mode=ExecutionMode.STREAM_AMORTIZED,
        ),
        meta,
    )


def _access(tensor: TensorContract, mode: str, axes: Sequence[str], **kw: Any) -> TensorAccessSpec:
    return TensorAccessSpec(tensor.name, mode, tuple(axes), **kw)


def _project(
    full_shape: Sequence[int],
    shape: Sequence[int],
    strides: Sequence[int],
    names: Sequence[str],
) -> Tuple[str, ...]:
    offset = len(full_shape) - len(shape)
    return tuple(
        names[offset + i]
        for i, size in enumerate(shape)
        if int(size) > 1 and (not strides or int(strides[i]) != 0)
    )


def _resolve_pointwise_vector_widths(
    symbol: str,
    out_dtype: DType,
    reads: Sequence[Tuple[TensorContract, Sequence[int]]],
) -> Tuple[int, ...]:
    out_b = max(1, int(round(out_dtype.bytes_exact)))
    non_scalar_bs = [out_b] + [
        max(1, int(round(t.dtype.bytes_exact)))
        for t, _ in reads
        if t.num_elements > 1
    ]
    dom_b = max(non_scalar_bs)
    min_b = min(non_scalar_bs)
    if "triu_tril" in symbol:
        return (min(4, out_b),)
    if "at::native::elementwise_kernel<" in symbol:
        return (min(4, min_b),)
    if "unrolled_elementwise_kernel_copy_cast_no_align" in symbol or "LoadWithCast" in symbol:
        return (min(4, min_b),)
    if "unrolled_elementwise_kernel_copy_cast" in symbol:
        narrow_vec_elems = 2 if dom_b >= 8 else 4
        return (max(4, min(16, min_b * narrow_vec_elems)),)
    return (16, 4)


def _elementwise(
    sig: Dict[str, Any],
    route: Dict[str, Any],
    reads: List[Tuple[TensorContract, Sequence[int]]],
    out: TensorContract,
    out_shape: Sequence[int],
    ops: Dict[str, float],
    family: str,
    path: str,
    *,
    vector_widths: Optional[Tuple[int, ...]] = None,
) -> Tuple[KernelSpec, Dict[str, Any]]:
    shp = tuple(int(d) for d in out_shape)
    blocks = _blocks(route)
    target = ceil(max(1, prod(shp)) / blocks)
    names = [f"D{i}" for i in range(len(shp))]
    read_projs = [_project(shp, t.shape, st, names) for t, st in reads]
    non_scalar_projs = [proj for proj, (t, _) in zip(read_projs, reads) if t.num_elements > 1]

    order = list(reversed(range(len(names))))
    if "broadcast" in route.get("name", "").lower() and len(non_scalar_projs) >= 2 and shp:
        threads = max(64, int(prod(route.get("block") or (256,))))
        shared_set = set(non_scalar_projs[0]).intersection(*non_scalar_projs[1:])
        bcast_dims = [i for i, nm in enumerate(names) if nm not in shared_set]
        shared_dims = [i for i, nm in enumerate(names) if nm in shared_set]
        shared_vol = prod(max(1, shp[i]) for i in shared_dims) if shared_dims else 1
        if bcast_dims and shared_dims and blocks <= ceil(shared_vol / threads):
            order = bcast_dims + list(reversed(shared_dims))

    tile_by_idx: Dict[int, int] = {}
    for i in order:
        tile = min(max(1, shp[i]), max(1, target))
        tile_by_idx[i] = tile
        target = max(1, target // max(1, tile))
    axes: List[AxisSpec] = [_axis(names[i], max(1, shp[i]), tile_by_idx[i]) for i in range(len(names))]
    if not axes:
        axes = [_axis("Scalar", 1, 1)]
    accesses = [_access(t, "read", proj) for (t, _), proj in zip(reads, read_projs)]
    accesses.append(_access(out, "write", [ax.name for ax in axes] if shp else ()))
    eff_ops = dict(ops)
    sym_name = route.get("name", "")
    if family == "copy_cast":
        if "LoadWithCast" in sym_name:
            eff_ops["ialu_u32"] = eff_ops.get("ialu_u32", 0.0) + 20.0
        elif "copy_cast_no_align" in sym_name:
            eff_ops["ialu_u32"] = eff_ops.get("ialu_u32", 0.0) + 4.0
    st_node = StageNode(
        stage_id=family,
        name=path,
        kind=StageKind.SIMT_LOOP,
        active_axes=tuple(a.name for a in axes),
        op_counts=StageOpCounts(eff_ops),
        accesses=accesses,
        reduction_axes=(),
    )
    all_tensors = [t for t, _ in reads] + [out]
    min_t_align = min((t.alignment_bytes for t in all_tensors), default=128)
    raw_vw = vector_widths or _resolve_pointwise_vector_widths(route.get("name", ""), out.dtype, reads)
    vw = tuple(sorted({max(1, min(v, min_t_align)) for v in raw_vw}, reverse=True))
    meta = {
        "output_shape": shp,
        "output_dtype": out.dtype.value,
        "output_strides": out.physical_strides,
        "points": prod(shp) if shp else 1,
        "read_shapes": [t.shape for t, _ in reads],
    }
    return _spec(
        sig,
        family,
        path,
        all_tensors,
        axes,
        st_node,
        meta,
        route,
        vector_widths=vw,
    )


def _pointwise(
    sig: Dict[str, Any],
    routes: Sequence[Dict[str, Any]],
    base: str,
) -> List[Tuple[KernelSpec, Dict[str, Any]]]:
    indices = [i for i, typ in enumerate(sig["input_types"]) if typ in _DTYPES]
    out_i: Optional[int] = None
    if base == "copy_":
        out_i, indices = 0, [1]
    elif base == "add_":
        out_i = 0
    elif base == "where" and sig["op"].endswith("_out"):
        out_i, indices = indices[-1], indices[:-1]
    elif base == "fill_":
        out_i, indices = 0, []

    reads = [(_operand(sig, i, f"input_{i}"), sig["input_strides"][i]) for i in indices]
    explicit_out_st = sig.get("output_strides")
    if out_i is not None:
        out = _operand(sig, out_i, "output", role="output")
    else:
        shape = _broadcast([t.shape for t, _ in reads])
        if base == "where":
            dtype = reads[1][0].dtype
        elif base == "isneginf":
            dtype = DType.UINT8
        else:
            dtype = next((t.dtype for t, _ in reads if t.shape), reads[0][0].dtype)
        out_strides = tuple(int(s) for s in explicit_out_st) if explicit_out_st is not None else _infer_pointwise_output_strides(shape, reads)
        out = _tensor("output", shape, dtype, strides=out_strides, role="output")

    unit = "valu_f32" if out.dtype.is_floating else "ialu_u32"
    if base == "pow":
        if _val(sig, 1) != 2:
            raise Unmapped("Only observed square exponent is represented")
        ops: Dict[str, float] = {"vfma_f32": 1.0}
    elif base == "copy_":
        ops = {"cvt": 1.0} if reads[0][0].dtype != out.dtype else {}
    elif base == "tril":
        ops = {"ialu_u32": 10.0, "imad_u32": 4.0}
    else:
        ops = {
            "mul": {unit: 1.0},
            "add": {unit: 1.0},
            "add_": {unit: 1.0},
            "sub": {unit: 1.0},
            "sub_": {unit: 1.0},
            "lt": {"ialu_u32": 1.0},
            "gt": {"ialu_u32": 1.0},
            "eq": {"ialu_u32": 1.0},
            "ne": {"ialu_u32": 1.0},
            "neg": {unit: 1.0},
            "silu": {"sfu_exp2": 1.0, "sfu_rcp": 1.0, "valu_f32": 3.0},
            "rsqrt": {"sfu_rsqrt": 1.0},
            "cos": {"sfu_trig": 1.0},
            "sin": {"sfu_trig": 1.0},
            "fill_": {},
            "zero_": {},
            "where": {"ialu_u32": 2.0},
            "isneginf": {"valu_f32": 1.0},
        }[base]
    family = "copy_cast" if base == "copy_" and ops else ("device_copy" if base == "copy_" else "pointwise")
    if len(routes) == 1:
        return [_elementwise(sig, routes[0], reads, out, out.shape, ops, family, sig["op"])]

    if any(r.get("kind") == "gpu_memcpy" for r in routes):
        raise Unmapped("Mixed DMA and kernel activities in pointwise call")
    out_eb = max(1, int(round(out.dtype.bytes_exact)))
    out_st_full = out.physical_strides if out.physical_strides is not None else _row_contiguous_strides(out.shape)
    ti_ops = [TensorIteratorOperand(out.shape, out_st_full, out_eb, out.alignment_bytes)] + [
        TensorIteratorOperand(
            t.shape,
            tuple(int(s) for s in st) if st else _row_contiguous_strides(t.shape),
            max(1, int(round(t.dtype.bytes_exact))),
            t.alignment_bytes,
        )
        for t, st in reads
    ]
    slices = split_tensor_iterator_32bit(out.shape, ti_ops, coalesce=True)
    if len(slices) != len(routes):
        slices = split_tensor_iterator_32bit(out.shape, ti_ops, coalesce=False)
    if len(slices) != len(routes):
        raise Unmapped(f"TensorIterator 32-bit partition count {len(slices)} != dispatched routes {len(routes)}")

    dom_eb = max([out_eb] + [max(1, int(round(t.dtype.bytes_exact))) for t, _ in reads if t.num_elements > 1])
    parts: List[Tuple[KernelSpec, Dict[str, Any]]] = []
    for sl, r_act in zip(slices, routes):
        out_align_s = min(128, max(1, (sl.operand_align_bytes[0] // out_eb) * dom_eb))
        if len(sl.shape) == len(out.shape):
            out_s = _tensor("output", sl.shape, out.dtype, strides=out_st_full, role="output", alignment_bytes=out_align_s)
        else:
            out_s = _tensor("output", sl.shape, out.dtype, strides=sl.operand_strides_elems[0], role="output", alignment_bytes=out_align_s)
        reads_s: List[Tuple[TensorContract, Sequence[int]]] = []
        for k_idx, (t_k, orig_st_k) in enumerate(reads):
            if t_k.num_elements <= 1:
                reads_s.append((t_k, orig_st_k))
                continue
            rk_eb = max(1, int(round(t_k.dtype.bytes_exact)))
            rk_align = min(128, max(1, (sl.operand_align_bytes[1 + k_idx] // rk_eb) * dom_eb))
            if len(sl.shape) == len(out.shape):
                pad = len(sl.shape) - len(t_k.shape)
                new_rk_shape = tuple(
                    sl.shape[pad + j] if int(t_k.shape[j]) > 1 else int(t_k.shape[j])
                    for j in range(len(t_k.shape))
                )
                new_rk_st = tuple(int(s) for s in orig_st_k) if orig_st_k else _row_contiguous_strides(new_rk_shape)
                reads_s.append((_tensor(t_k.name, new_rk_shape, t_k.dtype, strides=new_rk_st, alignment_bytes=rk_align), new_rk_st))
            else:
                op_st = sl.operand_strides_elems[1 + k_idx]
                first_nz = next((idx for idx, st_v in enumerate(op_st) if st_v != 0), len(op_st))
                if first_nz >= len(op_st):
                    sub_shp: Tuple[int, ...] = (1,)
                    sub_st: Tuple[int, ...] = (0,)
                else:
                    sub_st = tuple(int(v) for v in op_st[first_nz:])
                    sub_shp = tuple(
                        1 if st_v == 0 else int(sz)
                        for sz, st_v in zip(sl.shape[first_nz:], sub_st)
                    )
                reads_s.append((_tensor(t_k.name, sub_shp, t_k.dtype, strides=sub_st, alignment_bytes=rk_align), sub_st))
        parts.append(_elementwise(sig, r_act, reads_s, out_s, sl.shape, ops, family, sig["op"]))
    return parts


def _parse_mcblas_tiles(
    symbol: str,
    grid: Sequence[int],
    m: int,
    n: int,
    k: int,
    mul: DType,
) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], bool, Tuple[int, ...]]:
    grid_xy = max(1, int(grid[0]) * (int(grid[1]) if len(grid) >= 2 else 1)) if grid else 1
    min_hk = {DType.TF32: 8, DType.FP32: 4, DType.FP64: 4}.get(mul, 16)
    if "gemm_full_" in symbol:
        m_wk = re.search(r"gemm_full_\d+m\d+n(\d+)k_", symbol)
        m_tn = re.search(r"_(\d+)x(\d+)_\d+$", symbol)
        wk = int(m_wk.group(1)) if m_wk else 1
        bk = max(1, min(k, wk * min_hk))
        if m_tn:
            t0, t1 = int(m_tn.group(1)), int(m_tn.group(2))
            if ceil(m / max(1, t1)) * ceil(n / max(1, t0)) == grid_xy:
                return (max(1, min(m, t1)),), (max(1, min(n, t0)),), (bk,), True, (1,)
            if ceil(m / max(1, t0)) * ceil(n / max(1, t1)) == grid_xy:
                return (max(1, min(m, t0)),), (max(1, min(n, t1)),), (bk,), True, (1,)
            return (max(1, min(m, t1)),), (max(1, min(n, t0)),), (bk,), True, (1,)
        return (max(1, min(m, 64)),), (max(1, min(n, 64)),), (bk,), True, (1,)

    m_std = re.search(r"gemm_[nt]{2}_(\d+)x(\d+)x(\d+)_", symbol)
    if m_std:
        t0, t1, tk = int(m_std.group(1)), int(m_std.group(2)), int(m_std.group(3))
        m_stg = re.search(r"_(\d+)stage_", symbol)
        elem_b = mul.bytes_exact
        if m_stg:
            stg = max(1, int(m_stg.group(1)))
            bk_stage = max(min_hk, tk // stg)
            while bk_stage > min_hk and (t0 + t1) * bk_stage * elem_b * stg > 65536.0:
                bk_stage //= 2
            kc: Tuple[int, ...] = (max(1, min(k, bk_stage)),)
            pipe_stages: Tuple[int, ...] = (stg,)
        else:
            cand_ks_set = set()
            for stg_c in (1, 2):
                bk_c = max(min_hk, tk // stg_c)
                while bk_c > min_hk and (t0 + t1) * bk_c * elem_b * stg_c > 65536.0:
                    bk_c //= 2
                cand_ks_set.add(max(1, min(k, bk_c)))
            kc = tuple(sorted(cand_ks_set)) or (max(1, min(k, min_hk)),)
            pipe_stages = (1, 2)
        if ceil(m / max(1, t1)) * ceil(n / max(1, t0)) == grid_xy:
            return (max(1, min(m, t1)),), (max(1, min(n, t0)),), kc, False, pipe_stages
        if ceil(m / max(1, t0)) * ceil(n / max(1, t1)) == grid_xy:
            return (max(1, min(m, t0)),), (max(1, min(n, t1)),), kc, False, pipe_stages
        return (max(1, min(m, min(t0, t1))),), (max(1, min(n, max(t0, t1))),), kc, False, pipe_stages

    m_cands = tuple(sorted({max(1, min(m, t)) for t in (16, 32, 64, 128, 256)}))
    n_cands = tuple(sorted({max(1, min(n, t)) for t in (16, 32, 64, 128, 256)}))
    k_cands = tuple(sorted({max(1, min(k, t)) for t in (16, 32, 64, 128)}))
    return m_cands, n_cands, k_cands, False, (1, 2)


def _gemm(sig: Dict[str, Any], routes: Sequence[Dict[str, Any]], base: str) -> Tuple[KernelSpec, Dict[str, Any]]:
    offset = int(base == "addmm")
    a = _operand(sig, offset, "A", matrix=True)
    b = _operand(sig, offset + 1, "B", role="weight", matrix=True)
    a_shape, b_shape = a.shape, b.shape
    if a_shape[:-2] != b_shape[:-2] or a_shape[-1] != b_shape[-2] or len(a_shape) not in (2, 3):
        raise Unmapped("ATen matrix dimensions do not specify a dense (batched) product")
    batch = prod(a_shape[:-2])
    m, n, k = a_shape[-2], b_shape[-1], a_shape[-1]
    route = next((x for x in routes if "gem" in x["name"].lower()), None)
    if route is None:
        raise Unmapped("BLAS kernel symbol unavailable for selecting GEMV or GEMM and its math mode")
    symbol = route["name"].lower()
    simt = "gemv" in symbol
    mul = DType.TF32 if "tf32gemm" in symbol else a.dtype
    if "gemm" not in symbol and not simt:
        raise Unmapped("Unknown BLAS contraction implementation")
    merge = any("devdstelementwiseadd" in x["name"].lower() for x in routes)
    if len(routes) != 1 + int(merge):
        raise Unmapped("Unidentified auxiliary BLAS launch")
    split = int(route["grid"][2]) if merge else 1
    if merge and (split <= 1 or batch != 1):
        raise Unmapped("Split-K partition count is ambiguous in BLAS grid.z")

    output_shape = (*a_shape[:-2], m, n)
    out = _tensor("C", output_shape, a.dtype, strides=_row_contiguous_strides(output_shape), role="output")
    mats = [a, b, out]
    bn = ("B",) if len(a_shape) == 3 else ()

    is_full_fallback = False
    pipe_stages: Tuple[int, ...] = (1, 2)
    if simt:
        output_tile = max(1, ceil(batch * m * n / _blocks(route)))
        m_gw = re.search(r"gemvt_wave_kernel<\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)", symbol)
        if m_gw:
            thr_gw = max(64, int(m_gw.group(1)))
            k_unroll = max(1, int(m_gw.group(3)))
            kt_val = min(k, thr_gw * k_unroll)
        else:
            kt_val = min(k, 64)
        mt, nt, kt = ((1, min(n, output_tile), kt_val) if n != 1 else (min(m, output_tile), 1, kt_val))
    else:
        mt, nt, kt = min(m, 64), min(n, 64), min(k, 32)
    axes = ([_axis("B", batch, 1, AxisRole.BATCH)] if bn else []) + [
        _axis("M", m, mt),
        _axis("N", n, nt),
        _axis("K", k, kt, AxisRole.REDUCTION),
    ]
    if not simt:
        mc, nc, kc, is_full_fallback, pipe_stages = _parse_mcblas_tiles(symbol, route.get("grid") or (), m, n, k, mul)
        axes[-3].tile_candidates = mc
        axes[-2].tile_candidates = nc
        axes[-1].tile_candidates = kc

    accesses = [
        _access(a, "read", (*bn, "M", "K"), can_stage_in_smem=not simt),
        _access(b, "read", (*bn, "K", "N"), can_stage_in_smem=not simt),
        _access(out, "write", (*bn, "M", "N")),
    ]
    ops: Dict[str, float] = {"vfma_f32" if simt else "mma_auto": 2.0}
    if offset:
        c = _operand(sig, 0, "bias")
        if _val(sig, 3) != 0:
            mats.append(c)
            accesses.append(
                _access(c, "read", _project(output_shape, c.shape, sig["input_strides"][0], (*bn, "M", "N")))
            )
            ops["valu_f32"] = 1.0 / max(1, k)
        if _val(sig, 4) != 1:
            ops["valu_f32"] = ops.get("valu_f32", 0.0) + 1.0 / max(1, k)
    kind = StageKind.REDUCTION_LOOP if simt else StageKind.MMA_LOOP
    path = "mcBLAS vector GEMV" if simt else "mcBLAS matrix-core GEMM"
    if merge:
        path += " + partial-sum reduction"
    st_node = StageNode(
        stage_id="contraction",
        name=path,
        kind=kind,
        active_axes=(*bn, "M", "N", "K"),
        op_counts=StageOpCounts(ops),
        accesses=accesses,
        reduction_axes=("K",),
    )
    simt_vw = (16,)
    if simt:
        if "gemvn" in symbol:
            simt_vw = (4,)
        else:
            m_sg = re.search(r"sgemvt_kernel<\s*(?:true|false)\s*,\s*\d+\s*,\s*\d+\s*,\s*(\d+)", symbol)
            if m_sg:
                simt_vw = (max(4, min(16, int(m_sg.group(1)) * 4)),)
    a_elem_b = max(1, int(round(a.dtype.bytes_exact)))
    if simt:
        strategy: Dict[str, Any] = {"vector_widths": simt_vw}
    elif is_full_fallback:
        strategy = dict(
            movement_candidates=(MovementEngine.LDG_STS,),
            pipeline_stages_candidates=(1,),
            group_m_candidates=(1,),
            swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
            wait_policy_candidates=(WaitPolicy.IMMEDIATE,),
            vector_widths=(min(4, a_elem_b),),
        )
    else:
        strategy = dict(
            movement_candidates=(MovementEngine.LDG_STS, MovementEngine.BSM_DIRECT),
            pipeline_stages_candidates=pipe_stages,
            group_m_candidates=(1, 4, 8),
            swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
            wait_policy_candidates=(WaitPolicy.DEFERRED,),
            vector_widths=(16, min(4, a_elem_b)) if a_elem_b < 16 else (16,),
        )
    if merge:
        strategy.update(
            reduction_candidates=(ReductionPolicy.SPLIT_K_DETERMINISTIC,),
            split_k_candidates=(split,),
        )
    geom = dict(
        batch=batch,
        m=m,
        n=n,
        k=k,
        split_k=split,
        multiply_dtype=mul.value,
        accumulator="fp32",
        output_shape=output_shape,
        flops=2 * batch * m * n * k,
    )
    spec, geometry = _spec(sig, "gemv" if simt else "gemm", path, mats, axes, st_node, geom, route,
                           mul=mul, **strategy)
    resources = {key: route[key] for key in ("registers_per_thread", "shared_memory_bytes")
                 if route.get(key) is not None}
    if resources:
        spec.tags["compiled_resources"] = resources
        geometry["compiled_resources"] = resources
    return spec, geometry


def _gemm_launches(sig, routes, base):
    main, geometry = _gemm(sig, routes, base)
    split = geometry["split_k"]
    if base != "mm" or split == 1:
        return [(main, geometry)]
    # One independent grid writes FP32 partial matrices. The second grid reads
    # their common (row, column) coordinates, adds them and converts the result.
    merge = next(r for r in routes if "devdstelementwiseadd" in r["name"].lower())
    m, n = geometry["m"], geometry["n"]
    dst = main.tensor_map()["C"]
    out = _tensor("C", (m, n), dst.dtype, strides=(n, 1), role="output")
    main.tags["separate_split_k_reduction"] = True
    main_dag = main.candidate_dags[0]
    main_dag.name = main_dag.stages[0].name = "mcBLAS split-K GEMM partials"
    dst.dtype = DType.FP32
    next(a for a in main_dag.stages[0].accesses if a.tensor_name == "C").bytes_per_point = 4 * split

    grid, block = merge["grid"], merge["block"]
    rows_per_block = block[1] if len(block) > 1 else 1
    grid_rows = grid[1] if len(grid) > 1 else 1
    if ceil(n / block[0]) == grid[0] and ceil(m / rows_per_block) == grid_rows:
        shape, names, tiles = (m, n), ("M", "N"), (rows_per_block, block[0])
    else:
        shape, names, tiles = (m * n,), ("output",), (ceil(m * n / _blocks(merge)),)
    axes = [_axis(name, extent, tile) for name, extent, tile in zip(names, shape, tiles)]
    partials = [_tensor(f"partial_{part}", shape, DType.FP32, strides=_row_contiguous_strides(shape))
                for part in range(split)]
    out.shape, out.physical_strides = shape, _row_contiguous_strides(shape)
    accesses = [_access(t, "read", names) for t in partials] + [_access(out, "write", names)]
    stage = StageNode("split_k_merge", "mcBLAS DevDstElementwiseAdd", StageKind.SIMT_LOOP, names,
                      StageOpCounts({"valu_f32": split - 1, "cvt": float(out.dtype != DType.FP32)}), accesses)
    workspace_bytes = m * n * split * 4
    geometry["partial_workspace_bytes"] = workspace_bytes
    merge_geometry = {"input_planes": split, "partial_workspace_bytes": workspace_bytes,
                      "output_shape": (m, n), "grid": grid, "block": block}
    merge_spec, _ = _spec(sig, "gemm", stage.name, partials + [out], axes, stage, merge_geometry, merge,
                          mul=DType.FP32, vector_widths=(int(out.dtype.bytes_exact),),
                          movement_candidates=(MovementEngine.LDG_STS,))
    merge_spec.tags["split_k_workspace_reader"] = workspace_bytes
    merge_spec.tags["compiled_resources"] = {key: merge[key] for key in ("registers_per_thread", "shared_memory_bytes")
                                             if merge.get(key) is not None}
    return [(main, geometry), (merge_spec, merge_geometry)]


def _reduce_single(
    sig: Dict[str, Any],
    route: Dict[str, Any],
    base: str,
    x: TensorContract,
    dims: Tuple[int, ...],
) -> Tuple[KernelSpec, Dict[str, Any]]:
    cols = max(1, prod(x.shape[i] for i in dims))
    reduced_shape = tuple(s for i, s in enumerate(x.shape) if i not in dims)
    rows = max(1, prod(reduced_shape))
    softmax = base == "_softmax"
    keepdim = (not softmax) and len(sig.get("concrete_inputs") or ()) > 2 and bool(_val(sig, 2))
    outshape = (
        x.shape
        if softmax
        else (tuple(1 if i in dims else s for i, s in enumerate(x.shape)) if keepdim else reduced_shape)
    )
    dt = {"all": DType.UINT8, "argmax": DType.INT64}.get(base, x.dtype)
    y = _tensor("output", outshape, dt, strides=_row_contiguous_strides(outshape), role="output")
    raw_grid = route.get("grid") or (1,)
    if softmax:
        out_blocks = _blocks(route)
        split_k = 1
    else:
        gx = max(1, int(raw_grid[0])) if len(raw_grid) >= 1 else 1
        gz = max(1, int(raw_grid[2])) if len(raw_grid) >= 3 else 1
        out_blocks = gx * gz
        split_k = max(1, int(raw_grid[1])) if len(raw_grid) >= 2 else 1
    row_tile = max(1, ceil(rows / out_blocks))
    axes = [_axis("R", rows, row_tile), _axis("C", cols, min(cols, 256), AxisRole.REDUCTION)]
    red_unit = "valu_f32" if x.dtype.is_floating else "ialu_u32"
    ops: Dict[str, float] = dict(
        {
            "mean": {"valu_f32": 1.0 + 1.0 / cols},
            "sum": {red_unit: 1.0},
            "max": {red_unit: 1.0},
            "min": {red_unit: 1.0},
            "amax": {red_unit: 1.0},
            "_softmax": {"sfu_exp2": 1.0, "valu_f32": 4.0, "sfu_rcp": 1.0 / cols},
            "all": {"ialu_u32": 2.0},
            "argmax": {"valu_f32": 1.0, "ialu_u32": 2.0},
        }[base]
    )
    sym = route.get("name", "")
    sym_lo = sym.lower()
    elem_b = max(1, int(round(x.dtype.bytes_exact)))
    is_block_softmax = softmax and ("cunn_softmaxforward" in sym_lo) and ("no_shm" not in sym_lo)
    m_vt = re.search(
        r"inputperoutputcontinuousreducekernel<.+?,\s*(\d+)\s*,\s*(?:true|false)\s*,\s*(?:true|false)\s*,",
        sym_lo,
    )
    if m_vt:
        vt0 = max(1, int(m_vt.group(1)))
        vw = (max(1, min(16, vt0 * elem_b, x.alignment_bytes)),)
        if vt0 < 4:
            ops["ialu_u32"] = ops.get("ialu_u32", 0.0) + 6.0 / float(vt0)
    elif base == "all":
        vw = (16,) if ("vectorized" in sym_lo or (x.is_physically_dense() and cols >= 64 and cols % 16 == 0)) else (min(4, elem_b),)
    elif softmax or "vectorized" in sym_lo or "cunn_softmax" in sym_lo:
        vw = (min(16, x.alignment_bytes),)
    else:
        vw = (max(4, min(16, elem_b * 4, x.alignment_bytes)),)

    if is_block_softmax:
        threads = max(64, int(prod(route.get("block") or (512,))))
        b_res_est = max(1, min(16, 2048 // threads))
        active_cu_ws = min(rows, 104 * b_res_est) * cols * x.dtype.bytes_exact
        l2_eff_b = 8388608.0 * 0.85
        l2_pass_hit = 0.25 * min(1.0, (l2_eff_b / max(1.0, active_cu_ws)) ** 2)
        x_read_bpp: Optional[float] = x.dtype.bytes_exact * (3.0 - 2.0 * l2_pass_hit)
    else:
        x_read_bpp = None

    st_node = StageNode(
        stage_id=base,
        name=sig["op"],
        kind=StageKind.REDUCTION_LOOP,
        active_axes=("R", "C"),
        op_counts=StageOpCounts(ops),
        accesses=[
            _access(x, "read", ("R", "C"), bytes_per_point=x_read_bpp),
            _access(y, "write", ("R", "C") if softmax else ("R",)),
        ],
        reduction_axes=("C",),
    )
    extra_strat: Dict[str, Any] = {}
    if split_k > 1:
        extra_strat.update(
            reduction_candidates=(ReductionPolicy.SPLIT_K_DETERMINISTIC,),
            split_k_candidates=(split_k,),
        )
    return _spec(
        sig,
        "softmax" if softmax else "reduction",
        sig["op"],
        [x, y],
        axes,
        st_node,
        dict(rows=rows, reduction_extent=cols, split_k=split_k, dims=dims, output_shape=outshape, output_dtype=dt.value),
        route,
        vector_widths=vw,
        **extra_strat,
    )


def _reduce(sig: Dict[str, Any], compute_routes: Sequence[Dict[str, Any]], base: str) -> List[Tuple[KernelSpec, Dict[str, Any]]]:
    x = _operand(sig, 0, "input")
    conc = sig.get("concrete_inputs") or ()
    if len(conc) > 1 and str(conc[1]) != "":
        dim = _val(sig, 1)
        dims = tuple((d % max(1, len(x.shape))) for d in (dim if isinstance(dim, list) else [dim]))
    else:
        dims = tuple(range(len(x.shape)))
    if len(compute_routes) == 1:
        return [_reduce_single(sig, compute_routes[0], base, x, dims)]

    if base == "_softmax":
        raise Unmapped("Unexpected multi-kernel softmax route")
    dt = {"all": DType.UINT8, "argmax": DType.INT64}.get(base, x.dtype)
    reduced_shape = tuple(s for i, s in enumerate(x.shape) if i not in dims)
    red_contig = _row_contiguous_strides(reduced_shape)
    red_iter = iter(red_contig)
    out_full_st = tuple(0 if i in dims else int(next(red_iter)) for i in range(len(x.shape)))
    x_st = x.physical_strides if x.physical_strides is not None else _row_contiguous_strides(x.shape)
    out_eb = max(1, int(round(dt.bytes_exact)))
    x_eb = max(1, int(round(x.dtype.bytes_exact)))
    ti_ops = [
        TensorIteratorOperand(x.shape, out_full_st, out_eb, 128),
        TensorIteratorOperand(x.shape, x_st, x_eb, x.alignment_bytes),
    ]
    slices = split_tensor_iterator_32bit(x.shape, ti_ops, coalesce=True)
    if len(slices) != len(compute_routes):
        slices = split_tensor_iterator_32bit(x.shape, ti_ops, coalesce=False)
    if len(slices) != len(compute_routes):
        raise Unmapped(f"Reduction TensorIterator partition count {len(slices)} != dispatched routes {len(compute_routes)}")

    parts: List[Tuple[KernelSpec, Dict[str, Any]]] = []
    for sl, r_act in zip(slices, compute_routes):
        if len(sl.shape) == len(x.shape):
            x_s = _tensor("input", sl.shape, x.dtype, strides=x_st, alignment_bytes=sl.operand_align_bytes[1])
            dims_s = dims
        else:
            x_s = _tensor(
                "input",
                sl.shape,
                x.dtype,
                strides=sl.operand_strides_elems[1],
                alignment_bytes=sl.operand_align_bytes[1],
            )
            dims_s = tuple(idx for idx, st0 in enumerate(sl.operand_strides_elems[0]) if st0 == 0) or (len(sl.shape) - 1,)
        parts.append(_reduce_single(sig, r_act, base, x_s, dims_s))
    return parts


def _cat(sig: Dict[str, Any], route: Dict[str, Any]) -> Tuple[KernelSpec, Dict[str, Any]]:
    raw_shapes = sig["input_dims"][0]
    axis = _val(sig, 1)
    shapes = [s for s in raw_shapes if prod(s)]
    if not shapes:
        raise Unmapped("No materialized cat input")
    axis_norm = axis % len(shapes[0])
    outshape = list(shapes[0])
    outshape[axis_norm] = sum(s[axis_norm] for s in shapes)

    members = (sig.get("tensor_list_inputs") or {}).get("0", [])
    dtypes = {d["dtype"] for d in members if prod(d["shape"])}
    if len(dtypes) == 1:
        dt = {"torch.float32": DType.FP32, "torch.bfloat16": DType.BF16, "torch.float16": DType.FP16}[dtypes.pop()]
    else:
        match = re.search(r"[<,]\s*(c10::BFloat16|c10::Half|float|double|long int|int)(?:,|>)", route["name"])
        if not match or dtypes:
            raise Unmapped("TensorList element type is ambiguous")
        dt = _DTYPES[match.group(1)]

    y = _tensor("output", outshape, dt, strides=_row_contiguous_strides(outshape), role="output")
    n = prod(outshape)
    st_inputs = [st for st, shape in zip(sig["input_strides"][0], raw_shapes) if prod(shape)]
    inputs = [_tensor("segment", shape, dt, st) for shape, st in zip(shapes, st_inputs)]
    stride = max(t.stride_elements for t in inputs)
    elem_b = max(1, min(4, int(round(dt.bytes_exact))))
    sym_cat = route.get("name", "").lower()
    if stride == 1 and ("transpose12_copy" in sym_cat or "aligned16" in sym_cat):
        cat_vw = 16
        cat_align = 16
    elif stride == 1 and all(int(s[-1]) * dt.bytes_exact >= 64 and int(int(s[-1]) * dt.bytes_exact) % 4 == 0 for s in shapes):
        cat_vw = 4
        cat_align = 4
    else:
        cat_vw = elem_b
        cat_align = elem_b
    x = TensorContract("disjoint_input_segments", (n,), dt, stride_elements=stride, alignment_bytes=cat_align)

    grid = route.get("grid") or [1, 1, 1]
    eff_blocks = _blocks(route)
    max_seg = max(prod(s) for s in shapes)
    if len(grid) >= 2 and int(grid[1]) == len(shapes) and len(shapes) > 1 and max_seg > 0.80 * n:
        # MACA_CatArrayBatchedCopy 按 grid.y 均分输入张量槽位；当过去 KV 占 >80% 元素时仅单个 grid.y 承担主干搬运
        eff_blocks = max(1, int(grid[0]))

    names = ("E",)
    st_node = StageNode(
        stage_id="cat",
        name=sig["op"],
        kind=StageKind.SIMT_LOOP,
        active_axes=names,
        op_counts=StageOpCounts({"ialu_u32": 14.0, "imad_u32": 6.0}),
        accesses=[_access(x, "read", names), _access(y, "write", names)],
    )
    return _spec(
        sig,
        "concatenate",
        "ATen segment copy",
        [x, y],
        [_axis("E", n, ceil(n / eff_blocks))],
        st_node,
        dict(
            segment_shapes=shapes,
            segment_strides=st_inputs,
            axis=axis_norm,
            output_shape=outshape,
            dtype=dt.value,
        ),
        route,
        vector_widths=(cat_vw,),
    )


def _gather(sig: Dict[str, Any], route: Dict[str, Any], base: str) -> Tuple[KernelSpec, Dict[str, Any]]:
    x = _operand(sig, 0, "table")
    idx = _operand(sig, 2, "index")
    if _val(sig, 1) != 0 or len(x.shape) != 2:
        raise Unmapped("Embedding adapter requires dim=0 and a two-dimensional table")
    width = x.shape[1]
    rows = idx.num_elements if base == "index_select" else idx.shape[0]
    if base == "gather" and (idx.shape != (rows, width) or sig["input_strides"][2][-1] != 0):
        raise Unmapped("Gather index is not row-wise broadcast")
    out = _tensor("output", (rows, width), x.dtype, strides=(width, 1), role="output")
    axes = [_axis("R", rows, 1), _axis("C", width, max(1, ceil(rows * width / _blocks(route))))]
    elem_b = max(1, min(4, int(round(x.dtype.bytes_exact))))
    st_node = StageNode(
        stage_id="embedding",
        name=sig["op"],
        kind=StageKind.GATHER_SCATTER,
        active_axes=("R", "C"),
        op_counts=StageOpCounts({"ialu_u32": 4.0}),
        accesses=[
            _access(idx, "read", ("R",)),
            _access(x, "read", ("R", "C"), is_indirect_gather=True),
            _access(out, "write", ("R", "C")),
        ],
    )
    return _spec(
        sig,
        "embedding",
        sig["op"],
        [x, idx, out],
        axes,
        st_node,
        dict(table_shape=x.shape, lookup_rows=rows, width=width),
        route,
        vector_widths=(elem_b,),
    )


def _dma(sig: Dict[str, Any], route: Dict[str, Any]) -> Tuple[KernelSpec, Dict[str, Any]]:
    lower = (route.get("name") or "").lower()
    # Kineto's copy-kind prefix can say HtoA even for Device -> Device.
    endpoints = re.search(r"\((\w+)\s*->\s*(\w+)\)", lower)
    spaces = {"host": "h", "pinned": "h", "pageable": "h", "array": "d", "device": "d"}
    if endpoints and all(side in spaces for side in endpoints.groups()):
        direction = "2".join(spaces[side] for side in endpoints.groups())
    else:
        direction = next((d for key, d in (("htod", "h2d"), ("dtoh", "d2h"),
                                           ("dtod", "d2d"), ("htoa", "h2d"),
                                           ("atoh", "d2h")) if key in lower), None)
    raw_bytes = route.get("bytes")
    if not raw_bytes and sig.get("input_dims") and sig.get("input_types"):
        t0 = sig["input_types"][0]
        if t0 in _DTYPES:
            raw_bytes = int(round(max(1, prod(sig["input_dims"][0])) * _DTYPES[t0].bytes_exact))
    if direction not in ("h2d", "d2h", "d2d") or not raw_bytes:
        raise Unmapped("DMA direction or payload size not recorded")
    if direction in {"h2d", "d2h"} and "pageable" in lower:
        direction = f"{direction}_pageable"
    n = int(raw_bytes)
    x = _tensor("payload", (n,), DType.UINT8, strides=(1,))
    st_node = StageNode("dma", direction, StageKind.DMA_COPY, (), comm_primitive=direction, comm_Payload_bytes=float(n))
    return _spec(sig, "dma", direction, [x], [_axis("E", n, 256)], st_node, dict(payload_bytes=n, direction=direction), route)


def filter_mixed_attention_q_kv_lens(
    sig: Dict[str, Any],
    routes: Sequence[Dict[str, Any]],
    q_lens: Sequence[int],
    kv_lens: Sequence[int],
) -> Tuple[List[int], List[int]]:
    """当混批调度步同时包含分块预填充 (q_i > 1) 与解码 (q_i == 1) 请求时，按实际内核派发职责精准拆分请求子集。"""
    ql = [max(1, int(v)) for v in q_lens]
    kvl = [max(1, int(v)) for v in kv_lens]
    if len(ql) != len(kvl) or len(ql) <= 1:
        return ql, kvl
    has_pref = any(q > 1 for q in ql)
    has_dec = any(q == 1 for q in ql)
    if not (has_pref and has_dec):
        return ql, kvl

    has_combine = any("combine_kernel" in (r.get("name") or "").lower() for r in routes)
    split_r = next(
        (
            r
            for r in routes
            if "flash_fwd_" in (r.get("name") or "").lower()
        ),
        routes[0] if routes else {},
    )
    sym_lo = (split_r.get("name") or "").lower()
    m_tr = re.search(r"flash_fwd_kernel_traits<\s*\d+\s*,\s*(\d+)", sym_lo)
    bm_tr = int(m_tr.group(1)) if m_tr else 128
    op_nm = sig.get("op") or ""
    is_decode_call = has_combine or (op_nm == "vllm::unified_attention_with_output") or (bm_tr <= 16)
    if is_decode_call:
        dec_pairs = [(q, kv) for q, kv in zip(ql, kvl) if q == 1]
        return ([p[0] for p in dec_pairs], [p[1] for p in dec_pairs]) if dec_pairs else (ql, kvl)

    pref_pairs = [(q, kv) for q, kv in zip(ql, kvl) if q > 1]
    if not pref_pairs:
        return ql, kvl
    dims = sig.get("input_dims") or []
    if dims and len(dims[0]) >= 3:
        total_q_tensor = int(dims[0][0])
        if total_q_tensor == sum(ql) and total_q_tensor != sum(q for q, _ in pref_pairs):
            return ql, kvl
    return [p[0] for p in pref_pairs], [p[1] for p in pref_pairs]


def _infer_flash_attention_dims_and_lengths(
    sig: Dict[str, Any],
    routes: Sequence[Dict[str, Any]],
) -> Tuple[int, int, int, int, int, int, DType, List[int], List[int], Dict[str, Any], Optional[Dict[str, Any]], Optional[re.Match[str]]]:
    """从显式张量契约、调度长度或核符号/网格几何统一解析 FlashAttention 头维度与每请求 (q_len, kv_len)。"""
    split_route = next(
        (
            r
            for r in routes
            if "flash_fwd_splitkv_kernel" in (r.get("name") or "").lower()
            or "flash_fwd_kernel" in (r.get("name") or "").lower()
        ),
        routes[0],
    )
    combine_route = next((r for r in routes if "combine_kernel" in (r.get("name") or "").lower()), None)
    sym_lo = (split_route.get("name") or "").lower()
    m_tr = re.search(r"flash_fwd_kernel_traits<\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)", sym_lo)
    d_head = int(sig.get("model_head_dim") or (int(m_tr.group(1)) if m_tr else 128))
    block_m = int(m_tr.group(2)) if m_tr else 128
    block_n = int(m_tr.group(3)) if m_tr else 64
    n_warps = int(m_tr.group(4)) if m_tr else 4
    dt = DType.FP16 if "half_t" in sym_lo else DType.BF16

    ctx_hq = int(sig.get("model_num_q_heads") or 0)
    ctx_hkv = int(sig.get("model_num_kv_heads") or 0)
    ctx_hid = int(sig.get("model_hidden_size") or 0)
    if ctx_hq <= 0 and ctx_hid >= d_head:
        ctx_hq = max(1, ctx_hid // max(1, d_head))

    dims = sig.get("input_dims") or []
    if dims and len(dims[0]) >= 3:
        total_q = max(1, int(dims[0][0]))
        h_q = max(1, int(dims[0][-2]))
        d_head = max(1, int(dims[0][-1]))
        h_kv = (
            max(1, int(dims[1][-2]))
            if len(dims) >= 2 and len(dims[1]) >= 3
            else (ctx_hkv if ctx_hkv > 0 else max(1, h_q // 4))
        )
        if sig.get("input_types") and sig["input_types"][0] in _DTYPES:
            dt = _DTYPES[sig["input_types"][0]]
    else:
        grid_s = split_route.get("grid") or [1, 8, 1]
        if combine_route is not None:
            cg = combine_route.get("grid") or [4, 1, 1]
            cb_lo = (combine_route.get("name") or "").lower()
            m_cb = re.search(r"flash_fwd_kernel_traits<[^>]+>\s*,\s*(\d+)", cb_lo)
            k_block_m = max(1, int(m_cb.group(1))) if m_cb else 8
            if sig.get("vllm_q_lens"):
                ql_tmp, _ = filter_mixed_attention_q_kv_lens(
                    sig, routes, sig["vllm_q_lens"], sig.get("vllm_kv_lens") or sig["vllm_q_lens"]
                )
                b_est = max(1, sum(max(1, int(x)) for x in ql_tmp))
            elif ctx_hkv > 0 and len(grid_s) >= 2:
                b_est = max(1, int(grid_s[1]) // ctx_hkv)
            else:
                hq_guess = ctx_hq if ctx_hq > 0 else 32
                b_est = max(1, int(cg[0]) // max(1, ceil(hq_guess / k_block_m)))
            total_q = b_est
            h_kv = ctx_hkv if ctx_hkv > 0 else (max(1, int(grid_s[1]) // b_est) if len(grid_s) >= 2 else 8)
            h_q = ctx_hq if ctx_hq > 0 else max(h_kv, ceil((int(cg[0]) * k_block_m) / max(1, b_est)))
        else:
            h_q = ctx_hq if ctx_hq > 0 else max(1, int(grid_s[0]))
            h_kv = ctx_hkv if ctx_hkv > 0 else max(1, h_q // 4)
            b_est = max(1, int(grid_s[2])) if len(grid_s) >= 3 else 1
            total_q = b_est * max(1, int(grid_s[1])) * block_m

    q_lens_meta = sig.get("vllm_q_lens")
    kv_lens_meta = sig.get("vllm_kv_lens")
    if q_lens_meta and kv_lens_meta:
        q_lens, kv_lens = filter_mixed_attention_q_kv_lens(sig, routes, q_lens_meta, kv_lens_meta)
    else:
        if len(dims) >= 4 and dims[3] and int(dims[3][0]) >= 2:
            b_sz_i = int(dims[3][0]) - 1
        elif len(dims) >= 16 and dims[15] and len(dims[15]) >= 1:
            b_sz_i = max(1, int(dims[15][0]))
        else:
            b_sz_i = max(1, total_q) if combine_route is not None else 1
        s_q_avg = max(1, total_q // max(1, b_sz_i))
        conc = sig.get("concrete_inputs") or ()
        if len(conc) > 6 and str(conc[6]) not in ("", "None"):
            s_kv_avg = max(s_q_avg, int(_val(sig, 6)))
        elif combine_route is not None:
            grid_s = split_route.get("grid") or [1, 8, 1]
            n_splits_est = int(grid_s[2]) if len(grid_s) >= 3 else 1
            s_kv_avg = max(s_q_avg, n_splits_est * 88)
        else:
            s_kv_avg = s_q_avg
        q_lens = [s_q_avg] * b_sz_i
        kv_lens = [s_kv_avg] * b_sz_i

    return h_q, h_kv, d_head, block_m, block_n, n_warps, dt, q_lens, kv_lens, split_route, combine_route, m_tr


def _flash_attention(sig: Dict[str, Any], routes: Sequence[Dict[str, Any]]) -> List[Tuple[KernelSpec, Dict[str, Any]]]:
    """物理映射 FlashAttention-2 (Prefill 单核因果在线重缩放 + Decode Split-KV 双核归约合并)。"""
    (
        h_q,
        h_kv,
        d_head,
        block_m,
        block_n,
        n_warps,
        dt,
        q_lens,
        kv_lens,
        split_route,
        combine_route,
        m_tr,
    ) = _infer_flash_attention_dims_and_lengths(sig, routes)
    b_sz = max(1, len(q_lens))
    sym_lo = (split_route.get("name") or "").lower()

    gqa = max(1, h_q // max(1, h_kv))
    is_causal = True
    conc = sig.get("concrete_inputs") or ()
    if len(conc) > 9 and str(conc[9]) in ("True", "False"):
        is_causal = str(conc[9]) == "True"
    elif "> , false," in sym_lo or ">, false," in sym_lo:
        is_causal = False

    if combine_route is None and max(q_lens) > 16:
        # Prefill / 块级在线重缩放 FlashAttention-2 (Is_Q_in_regs=true, Share_Q_K_smem=true)
        is_homog_batch = len(set(q_lens)) <= 1 and len(set(kv_lens)) <= 1
        valid_kv_sum = 0
        max_tiles = 1
        sum_tiles = 0
        tot_num_m = 0
        for q_r, kv_r in zip(q_lens, kv_lens):
            num_m_r = max(1, ceil(q_r / block_m))
            tot_num_m += num_m_r
            skv_prefix_r = max(0, kv_r - q_r)
            for m_i in range(num_m_r):
                q_hi = min(q_r, (m_i + 1) * block_m)
                max_kv = min(kv_r, skv_prefix_r + q_hi) if is_causal else kv_r
                n_tiles_i = max(1, ceil(max_kv / block_n))
                max_tiles = max(max_tiles, n_tiles_i)
                sum_tiles += n_tiles_i
                valid_kv_sum += min(kv_r, n_tiles_i * block_n)
        eff_skv = max(1, int(round(valid_kv_sum / float(max(1, tot_num_m)))))
        skew = (max_tiles / max(1.0, sum_tiles / float(max(1, tot_num_m)))) if is_causal else 1.0

        if is_homog_batch:
            s_q = max(1, q_lens[0])
            s_kv = max(1, kv_lens[0])
            bh_ext = b_sz * h_kv
            sq_ext = max(1, ceil(s_q / block_m)) * block_m
            q_shape = (bh_ext, gqa, s_q, d_head)
            kv_shape = (bh_ext, s_kv, d_head)
        else:
            sum_q = max(1, sum(q_lens))
            sum_kv = max(1, sum(kv_lens))
            bh_ext = h_kv
            sq_ext = tot_num_m * block_m
            q_shape = (bh_ext, gqa, sum_q, d_head)
            kv_shape = (bh_ext, sum_kv, d_head)

        q_t = _tensor("Q", q_shape, dt, strides=_row_contiguous_strides(q_shape))
        k_t = _tensor("K", kv_shape, dt, strides=_row_contiguous_strides(kv_shape))
        v_t = _tensor("V", kv_shape, dt, strides=_row_contiguous_strides(kv_shape))
        o_t = _tensor("O", q_shape, dt, strides=_row_contiguous_strides(q_shape), role="output")
        axes = [
            _axis("BHkv", bh_ext, 1, AxisRole.BATCH),
            _axis("Gq", gqa, 1, AxisRole.BATCH),
            _axis("Sq", sq_ext, block_m, AxisRole.PARALLEL),
            _axis("D", d_head, d_head, AxisRole.PARALLEL),
            _axis("Skv", eff_skv, min(eff_skv, block_n), AxisRole.REDUCTION),
        ]
        st_fa = StageNode(
            stage_id="flash_prefill",
            name="flash_fwd_splitkv_kernel",
            kind=StageKind.MMA_LOOP,
            active_axes=("BHkv", "Gq", "Sq", "D", "Skv"),
            op_counts=StageOpCounts(
                per_iter_ops={
                    "mma_auto": 4.0,
                    "sfu_exp2": 1.0 / float(d_head),
                    "cvt": 1.0 / float(d_head),
                    "valu_f32": 5.0 / float(d_head),
                    "ialu_u32": (2.0 / float(d_head)) if is_causal else 0.0,
                    "shfl": 0.5 / float(d_head),
                },
                tile_rescaling_unit="valu_f32",
                tile_rescaling_axis="Skv",
                tile_rescaling_ops_per_step=2.0,
            ),
            accesses=[
                _access(q_t, "read", ("BHkv", "Gq", "Sq", "D"), can_stage_in_smem=False),
                _access(k_t, "read", ("BHkv", "Skv", "D"), can_stage_in_smem=True),
                _access(v_t, "read", ("BHkv", "Skv", "D"), can_stage_in_smem=True),
                _access(o_t, "write", ("BHkv", "Gq", "Sq", "D")),
            ],
            reduction_axes=("Skv",),
        )
        sp_fa, meta_fa = _spec(
            sig,
            "flash_attn",
            "FlashAttention-2 causal prefill",
            [q_t, k_t, v_t, o_t],
            axes,
            st_fa,
            dict(batch=b_sz, q_lens=q_lens, kv_lens=kv_lens, heads_q=h_q, heads_kv=h_kv, head_dim=d_head, causal=is_causal),
            {"block": [n_warps * 64, 1, 1]},
            mul=dt,
            vector_widths=(16,),
            movement_candidates=(MovementEngine.BSM_DIRECT, MovementEngine.LDG_STS),
            pipeline_stages_candidates=(1,),
            wait_policy_candidates=(WaitPolicy.IMMEDIATE,),
            swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
        )
        sp_fa.dynamic_stats = DynamicStats(sync_skew_ratio=skew)
        return [(sp_fa, meta_fa)]

    # Decode / 小查询 Split-KV 双阶段归约（单 Wave 64t + 16x16x16 MMA 将 gqa 个 Q 头拼入 M=16 + 整页块取整）
    grid_s = split_route.get("grid") or [1, b_sz * h_kv, 1]
    num_splits = max(1, int(grid_s[2])) if len(grid_s) >= 3 else 1
    bn_dec = max(16, block_n) if m_tr is None else max(1, block_n)
    bm_dec = max(16, block_m if m_tr is not None else 16)
    warps_dec = max(1, n_warps if m_tr is not None else 1)

    pages_list = [max(1, ceil(kv_r / bn_dec)) for kv_r in kv_lens]
    pps_list = [max(1, ceil(p / num_splits)) for p in pages_list]
    act_splits_list = [max(1, ceil(p / pps)) for p, pps in zip(pages_list, pps_list)]
    max_pps = max(pps_list)
    total_actual_kv = sum(p * bn_dec for p in pages_list)
    bh_kv = max(1, b_sz * h_kv)
    max_q_dec = max(1, max(q_lens))
    tot_q_dec = max(b_sz, sum(q_lens))
    gx_obs = max(1, int(grid_s[0])) if grid_s else 1
    q_rows_per_kv = max(1, max_q_dec * gqa)
    mq_tiles = max(gx_obs, ceil(q_rows_per_kv / bm_dec))
    mq_ext = mq_tiles * bm_dec
    is_homog_kv = len(set(pages_list)) <= 1

    if is_homog_kv:
        bh_ext = bh_kv
        eff_splits = max(1, max(act_splits_list))
        skv_padded = max_pps * bn_dec
        avg_pps_act = sum(pages_list) / float(max(1, sum(act_splits_list)))
        skew_s1 = max(1.0, max_pps / max(0.5, avg_pps_act))
        kv_fill_ratio = min(1.0, total_actual_kv / float(max(1, b_sz * eff_splits * skv_padded)))
        q_read_scale = 1.0
        op_fill = 1.0
    else:
        bh_ext = max(1, h_kv)
        eff_splits = max(1, sum(act_splits_list))
        avg_pps_act = sum(pages_list) / float(eff_splits)
        skv_padded = max(bn_dec, int(ceil(avg_pps_act)) * bn_dec)
        kv_fill_ratio = min(1.0, total_actual_kv / float(max(1, eff_splits * skv_padded)))
        q_read_scale = float(bh_kv) / float(bh_ext)
        op_fill = kv_fill_ratio

        n_cu = max(1, int(sig.get("hw_cu_count", 104)))
        canon_work = sorted(zip(pages_list, pps_list, act_splits_list), reverse=True)
        max_act_z = max(act_splits_list)
        cu_heap = [0] * n_cu
        heapq.heapify(cu_heap)
        total_work_pages = 0
        total_active_ctas = 0
        for z_idx in range(max_act_z):
            for pages_r, pps_r, act_s in canon_work:
                if z_idx >= act_s:
                    continue
                w_pages = min(pps_r, max(1, pages_r - z_idx * pps_r))
                cta_cnt = bh_ext * mq_tiles
                total_work_pages += w_pages * cta_cnt
                total_active_ctas += cta_cnt
                for _ in range(cta_cnt):
                    heapq.heapreplace(cu_heap, cu_heap[0] + w_pages)
        max_cu_pages = max(cu_heap)
        act_cu_cnt = min(n_cu, max(1, total_active_ctas))
        avg_cu_pages = total_work_pages / float(act_cu_cnt)
        cu_work_ratio = max(1.0, max_cu_pages / max(1e-6, avg_cu_pages))

        smem_tile_k = min(skv_padded, max(16, bn_dec))
        raw_smem_b = 2.0 * 2.0 * smem_tile_k * d_head * (dt.bytes_exact * kv_fill_ratio)
        aligned_smem_b = max(512, ((int(ceil(raw_smem_b)) + 511) // 512) * 512)
        b_res_est = max(1, min(16, 32 // warps_dec, 65536 // aligned_smem_b))
        b_max_est = max(1, ceil(total_active_ctas / float(n_cu)))
        waves_est = max(1, ceil(b_max_est / float(b_res_est)))
        skew_s1 = 1.0 + (cu_work_ratio - 1.0) * waves_est

    q_d = _tensor("Q", (bh_kv, q_rows_per_kv, d_head), dt, strides=(q_rows_per_kv * d_head, d_head, 1))
    if q_d.logical_bytes <= 262144:
        q_d.storage = StorageSpace.L2_HOT
    k_d = _tensor(
        "K",
        (bh_ext, eff_splits, skv_padded, d_head),
        dt,
        strides=_row_contiguous_strides((bh_ext, eff_splits, skv_padded, d_head)),
    )
    v_d = _tensor(
        "V",
        (bh_ext, eff_splits, skv_padded, d_head),
        dt,
        strides=_row_contiguous_strides((bh_ext, eff_splits, skv_padded, d_head)),
    )
    btable = _tensor("block_table", (b_sz, max(pages_list)), DType.INT32, strides=(max(pages_list), 1))
    out_dt_s1 = DType.FP32 if combine_route is not None else dt
    o_part_splits = max(num_splits, eff_splits)
    o_part = _tensor(
        "O_accum",
        (bh_ext, o_part_splits, q_rows_per_kv, d_head),
        out_dt_s1,
        strides=_row_contiguous_strides((bh_ext, o_part_splits, q_rows_per_kv, d_head)),
        role="output",
    )
    q_proj_ratio = float(q_rows_per_kv) / float(mq_ext)
    lse_bpp = (4.0 * q_proj_ratio / float(d_head)) if combine_route is not None else 0.0
    gqa_rescale = float(gqa) / 4.0
    axes_s1 = [
        _axis("BHkv", bh_ext, 1, AxisRole.BATCH),
        _axis("Split", eff_splits, 1, AxisRole.BATCH),
        _axis("Mq", mq_ext, bm_dec, AxisRole.PARALLEL),
        _axis("D", d_head, d_head, AxisRole.PARALLEL),
        _axis("Skv", skv_padded, min(skv_padded, max(16, bn_dec)), AxisRole.REDUCTION),
    ]
    st_s1 = StageNode(
        stage_id="flash_splitkv",
        name="flash_fwd_splitkv_kernel",
        kind=StageKind.MMA_LOOP,
        active_axes=("BHkv", "Split", "Mq", "D", "Skv"),
        op_counts=StageOpCounts(
            per_iter_ops={
                "mma_auto": 4.0 * op_fill,
                "sfu_exp2": (1.0 * gqa_rescale * op_fill) / float(d_head),
                "cvt": (1.0 * op_fill) / float(d_head),
                "valu_f32": (((5.0 * gqa_rescale) / float(d_head)) + ((2.0 * gqa_rescale) / float(max(1, bn_dec)))) * op_fill,
                "ialu_u32": (10.0 * op_fill) / float(d_head),
                "shfl": (0.5 * op_fill) / float(d_head),
            }
        ),
        accesses=[
            _access(q_d, "read", ("BHkv", "Mq", "D"), bytes_per_point=dt.bytes_exact * q_proj_ratio * q_read_scale, can_stage_in_smem=False),
            _access(
                btable,
                "read",
                ("BHkv", "Split", "Skv"),
                bytes_per_point=(4.0 * op_fill) / float(max(1, bn_dec * d_head)),
                is_indirect_gather=True,
            ),
            _access(
                k_d,
                "read",
                ("BHkv", "Split", "Skv", "D"),
                bytes_per_point=dt.bytes_exact * kv_fill_ratio,
                can_stage_in_smem=True,
            ),
            _access(
                v_d,
                "read",
                ("BHkv", "Split", "Skv", "D"),
                bytes_per_point=dt.bytes_exact * kv_fill_ratio,
                can_stage_in_smem=True,
            ),
            _access(
                o_part,
                "write",
                ("BHkv", "Split", "Mq", "D"),
                bytes_per_point=out_dt_s1.bytes_exact * q_proj_ratio + lse_bpp,
            ),
        ],
        reduction_axes=("Skv",),
    )
    sp_s1, meta_s1 = _spec(
        sig,
        "flash_attn_splitkv",
        "FlashAttention-2 split-KV stage",
        [q_d, btable, k_d, v_d, o_part],
        axes_s1,
        st_s1,
        dict(
            batch=b_sz,
            q_lens=q_lens,
            kv_lens=kv_lens,
            num_splits=num_splits,
            pages_per_split=max_pps,
            heads_q=h_q,
            heads_kv=h_kv,
            head_dim=d_head,
        ),
        {"block": [warps_dec * 64, 1, 1]},
        mul=dt,
        vector_widths=(16,),
        movement_candidates=(MovementEngine.BSM_DIRECT,),
        pipeline_stages_candidates=(2,),
        wait_policy_candidates=(WaitPolicy.DEFERRED,),
        swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
    )
    sp_s1.dynamic_stats = DynamicStats(sync_skew_ratio=skew_s1)
    parts_out: List[Tuple[KernelSpec, Dict[str, Any]]] = [(sp_s1, meta_s1)]

    if combine_route is not None:
        out_rows = max(1, tot_q_dec * h_q * d_head)
        c_blocks = _blocks(combine_route)
        r_tile = max(1, ceil(out_rows / c_blocks))
        in_comb = _tensor("O_accum_in", (num_splits, out_rows), DType.FP32, strides=(out_rows, 1))
        lse_comb = _tensor("LSE_in", (num_splits, tot_q_dec * h_q), DType.FP32, strides=(tot_q_dec * h_q, 1))
        if (in_comb.logical_bytes + lse_comb.logical_bytes) <= 8388608.0 * 0.85:
            in_comb.storage = StorageSpace.L2_HOT
            lse_comb.storage = StorageSpace.L2_HOT
        out_comb = _tensor("O_final", (out_rows,), dt, strides=(1,), role="output")
        st_s2 = StageNode(
            stage_id="flash_combine",
            name="flash_fwd_splitkv_combine_kernel",
            kind=StageKind.REDUCTION_LOOP,
            active_axes=("R", "C"),
            op_counts=StageOpCounts(
                {
                    "sfu_exp2": 2.0 / float(d_head),
                    "vfma_f32": 2.0,
                    "ialu_u32": 10.8,
                    "shfl": 0.5,
                    "cvt": 2.0 / float(max(1, num_splits)),
                }
            ),
            accesses=[
                _access(in_comb, "read", ("C", "R")),
                _access(lse_comb, "read", ("C", "R"), bytes_per_point=4.0 / float(d_head), can_stage_in_smem=True),
                _access(out_comb, "write", ("R",)),
            ],
            reduction_axes=("C",),
            independent_ptr_codegen=True,
        )
        sp_s2, meta_s2 = _spec(
            sig,
            "flash_attn_combine",
            "FlashAttention-2 split-KV combine",
            [in_comb, lse_comb, out_comb],
            [_axis("R", out_rows, r_tile), _axis("C", num_splits, num_splits, AxisRole.REDUCTION)],
            st_s2,
            dict(rows=out_rows, num_splits=num_splits, ctas=c_blocks),
            combine_route,
            mul=DType.FP32,
            vector_widths=(16,),
            movement_candidates=(MovementEngine.LDG_STS,),
        )
        parts_out.append((sp_s2, meta_s2))
    return parts_out


def _reshape_and_cache_flash(
    sig: Dict[str, Any],
    route: Dict[str, Any],
    *,
    vector_widths_override: Optional[Tuple[int, ...]] = None,
) -> Tuple[KernelSpec, Dict[str, Any]]:
    dims = sig.get("input_dims") or []
    types = sig.get("input_types") or []
    if dims and len(dims[0]) == 3:
        t_tok, h_kv, d_head = max(1, int(dims[0][0])), max(1, int(dims[0][1])), max(1, int(dims[0][2]))
        dt = _DTYPES.get(types[0] if types else "c10::BFloat16", DType.BF16)
    else:
        t_tok = _blocks(route)
        h_kv = max(1, int(sig.get("model_num_kv_heads") or 8))
        d_head = max(1, int(sig.get("model_head_dim") or 128))
        dt = DType.BF16
    cache_dt = _DTYPES.get(types[2], dt) if (len(types) >= 3 and types[2] in _DTYPES) else dt
    row_elems = h_kv * d_head
    elem_b = max(1, int(round(dt.bytes_exact)))
    out_elem_b = max(1, int(round(cache_dt.bytes_exact)))
    k_st0 = int(sig["input_strides"][0][0]) if (sig.get("input_strides") and sig["input_strides"][0]) else row_elems * 6
    v_st0 = int(sig["input_strides"][1][0]) if (sig.get("input_strides") and len(sig["input_strides"]) >= 2 and sig["input_strides"][1]) else row_elems * 6
    max_st0 = max(row_elems, k_st0, v_st0)
    k_in = _tensor("K_in", (t_tok, row_elems), dt, strides=(max(row_elems, k_st0), 1))
    v_in = _tensor("V_in", (t_tok, row_elems), dt, strides=(max(row_elems, v_st0), 1))
    slots = _tensor("slot_mapping", (t_tok,), DType.INT64, strides=(1,))
    qkv_span_b = float(t_tok) * float(max_st0) * dt.bytes_exact
    if qkv_span_b <= 262144.0:
        k_in.storage = StorageSpace.L2_HOT
        v_in.storage = StorageSpace.L2_HOT
        slots.storage = StorageSpace.L2_HOT
    k_out = _tensor("K_cache_slice", (t_tok, row_elems), cache_dt, strides=(row_elems, 1), role="output")
    v_out = _tensor("V_cache_slice", (t_tok, row_elems), cache_dt, strides=(row_elems, 1), role="output")
    if vector_widths_override is not None:
        vw = vector_widths_override
    else:
        r_nm = route.get("name") or ""
        is_scalar_tpl = "reshape_and_cache_flash_kernel<" in r_nm and "vec" not in r_nm.lower()
        vw = (min(elem_b, out_elem_b),) if is_scalar_tpl else (16,)
    vec_elems = max(1, int(vw[0]) // max(1, min(elem_b, out_elem_b)))
    raw_threads = max(64, int(prod(route.get("block") or (min(512, row_elems),))))
    active_threads = max(1, min(raw_threads, max(1, row_elems // vec_elems)))
    iters_per_thread = max(1.0, float(row_elems) / float(active_threads * vec_elems))
    amort = iters_per_thread * float(vec_elems)
    r_tile = max(1, ceil(t_tok / _blocks(route)))
    axes = [_axis("T", t_tok, r_tile), _axis("C", row_elems, row_elems)]
    per_ops: Dict[str, float] = {
        "ialu_u32": (28.0 / amort) + (10.0 / float(vec_elems)),
        "imad_u32": (6.0 / amort) + (4.0 / float(vec_elems)),
    }
    if cache_dt != dt:
        per_ops["cvt"] = 2.0 / float(vec_elems)
    st_node = StageNode(
        stage_id="kv_cache_write",
        name="reshape_and_cache_flash",
        kind=StageKind.GATHER_SCATTER,
        active_axes=("T", "C"),
        op_counts=StageOpCounts(per_ops),
        accesses=[
            _access(slots, "read", ("T",)),
            _access(k_in, "read", ("T", "C")),
            _access(v_in, "read", ("T", "C")),
            _access(k_out, "write", ("T", "C"), is_indirect_gather=True),
            _access(v_out, "write", ("T", "C"), is_indirect_gather=True),
        ],
    )
    return _spec(
        sig,
        "kv_cache_write",
        "vLLM paged KV cache write",
        [k_in, v_in, slots, k_out, v_out],
        axes,
        st_node,
        dict(tokens=t_tok, heads_kv=h_kv, head_dim=d_head, iters_per_thread=round(iters_per_thread, 3)),
        route,
        mul=cache_dt,
        vector_widths=vw,
    )


def _inductor_triton(sig: Dict[str, Any], route: Dict[str, Any]) -> Tuple[KernelSpec, Dict[str, Any]]:
    """物理映射 TorchInductor 编译生成的 triton_poi_fused_* 与 triton_red_fused_* 融合内核。"""
    op_name = sig.get("op") or route.get("name") or "triton_fused"
    op_lo = op_name.lower()
    dims = sig.get("input_dims") or []
    types = sig.get("input_types") or []
    strides = sig.get("input_strides") or []
    t_args = [
        (
            i,
            tuple(int(x) for x in dims[i]),
            _DTYPES[types[i]],
            (
                tuple(int(s) for s in strides[i])
                if (i < len(strides) and strides[i] and len(strides[i]) == len(dims[i]))
                else _row_contiguous_strides(tuple(int(x) for x in dims[i]))
            ),
        )
        for i in range(min(len(dims), len(types)))
        if types[i] in _DTYPES and dims[i]
    ]
    blocks = _blocks(route)
    threads = max(64, int(prod(route.get("block") or (256,))))
    ctx_hidden = max(0, int(sig.get("model_hidden_size") or 0))
    ctx_inter = max(0, int(sig.get("model_intermediate_size") or 0))
    q_tok_ctx = sum(max(1, int(x)) for x in sig["vllm_q_lens"]) if sig.get("vllm_q_lens") else 0

    if "embedding_rms_norm" in op_lo:
        t_tok = max(1, int(t_args[0][1][0])) if t_args else (q_tok_ctx if q_tok_ctx > 0 else blocks)
        vocab_rows = max(1, int(t_args[1][1][0])) if len(t_args) >= 2 and len(t_args[1][1]) >= 2 else 151936
        d_col = max(1, int(t_args[1][1][-1])) if len(t_args) >= 2 else (ctx_hidden if ctx_hidden > 0 else max(256, threads * 8))
        dt = t_args[1][2] if len(t_args) >= 2 else DType.BF16
        idx_t = _tensor("ids", (t_tok,), DType.INT32, strides=(1,))
        tbl_t = _tensor("embed", (vocab_rows, d_col), dt, strides=(d_col, 1))
        w_t = _tensor("weight", (d_col,), dt, strides=(1,))
        o0 = _tensor("out_res", (t_tok, d_col), dt, strides=(d_col, 1), role="output")
        o1 = _tensor("out_norm", (t_tok, d_col), dt, strides=(d_col, 1), role="output")
        if o0.logical_bytes + o1.logical_bytes <= 262144:
            idx_t.storage = StorageSpace.L2_HOT
            o0.storage = StorageSpace.L2_HOT
            o1.storage = StorageSpace.L2_HOT
        axes = [_axis("R", t_tok, max(1, ceil(t_tok / blocks))), _axis("C", d_col, min(d_col, 256), AxisRole.REDUCTION)]
        st_node = StageNode(
            stage_id="embedding_rmsnorm",
            name=op_name,
            kind=StageKind.REDUCTION_LOOP,
            active_axes=("R", "C"),
            op_counts=StageOpCounts({"vfma_f32": 1.0, "valu_f32": 2.0, "sfu_rsqrt": 1.0 / max(1, d_col)}),
            accesses=[
                _access(idx_t, "read", ("R",)),
                _access(tbl_t, "read", ("R", "C"), is_indirect_gather=True),
                _access(w_t, "read", ("C",)),
                _access(o0, "write", ("R", "C")),
                _access(o1, "write", ("R", "C")),
            ],
            reduction_axes=("C",),
            independent_ptr_codegen=True,
        )
        return _spec(sig, "inductor_red", op_name, [idx_t, tbl_t, w_t, o0, o1], axes, st_node, dict(tokens=t_tok, hidden=d_col), route, mul=dt, vector_widths=(16,))

    if "embedding" in op_lo and "rotary" not in op_lo and not any(len(item[1]) >= 3 for item in t_args):
        two_d_args = [item for item in t_args if len(item[1]) == 2]
        one_d_ids = [item for item in t_args if len(item[1]) == 1 and item[2] in (DType.INT32, DType.INT64)]
        d_col_hint = max(1, int(two_d_args[0][1][1])) if two_d_args else (ctx_hidden if ctx_hidden > 0 else 5120)
        conc_numel = 0
        for c_val in (sig.get("concrete_inputs") or []):
            if isinstance(c_val, str) and c_val.isdigit() and int(c_val) >= d_col_hint and int(c_val) % d_col_hint == 0:
                conc_numel = int(c_val)
                break
        t_tok_hint = (
            max(1, int(one_d_ids[0][1][0]))
            if one_d_ids
            else (max(1, conc_numel // d_col_hint) if conc_numel > 0 else q_tok_ctx)
        )
        if two_d_args:
            if t_tok_hint > 0 and len(two_d_args) >= 2:
                non_act_2d = [item for item in two_d_args if int(item[1][0]) != t_tok_hint]
                tbl_item = (
                    max(non_act_2d, key=lambda item: (item[1][0], prod(item[1])))
                    if non_act_2d
                    else max(two_d_args, key=lambda item: (item[1][0], prod(item[1])))
                )
            else:
                tbl_item = max(two_d_args, key=lambda item: (item[1][0], prod(item[1])))
            vocab_rows = max(1, int(tbl_item[1][0]))
            d_col = max(1, int(tbl_item[1][1]))
            dt = tbl_item[2]
        else:
            tbl_item = None
            vocab_rows = 75968
            d_col = d_col_hint
            dt = DType.BF16

        act_2d = [
            item
            for item in two_d_args
            if item[1][1] == d_col and (tbl_item is None or item[0] != tbl_item[0])
        ]
        if one_d_ids:
            t_tok = max(1, int(one_d_ids[0][1][0]))
        elif act_2d:
            t_tok = max(1, int(act_2d[0][1][0]))
        elif conc_numel > 0:
            t_tok = max(1, conc_numel // d_col)
        elif q_tok_ctx > 0:
            t_tok = q_tok_ctx
        else:
            t_tok = max(1, int(round((blocks * threads * 8) / float(max(1, d_col)))))

        id_dt = one_d_ids[0][2] if one_d_ids else DType.INT32
        tot_pts = max(1, t_tok * d_col)
        e_tile = max(1, ceil(tot_pts / blocks))
        idx_t = _tensor("ids", (t_tok,), id_dt, strides=(1,))
        tbl_t = _tensor("embed", (vocab_rows, d_col), dt, strides=(d_col, 1))
        out_t = _tensor("out_embed", (tot_pts,), dt, strides=(1,), role="output")
        if out_t.logical_bytes <= 262144:
            idx_t.storage = StorageSpace.L2_HOT
            out_t.storage = StorageSpace.L2_HOT

        is_tp_masked = ("all_reduce" in op_lo) or ("masked_fill" in op_lo) or ("bitwise" in op_lo)
        tp_deg = max(1, int(sig.get("tp_size") or sig.get("world_size") or (2 if (is_tp_masked and vocab_rows <= 100000) else 1)))
        active_row_frac = (1.0 / float(tp_deg)) if is_tp_masked else 1.0
        tbl_bpp = dt.bytes_exact * active_row_frac

        axes = [_axis("E", tot_pts, e_tile)]
        st_emb = StageNode(
            stage_id="inductor_embedding",
            name=op_name,
            kind=StageKind.GATHER_SCATTER,
            active_axes=("E",),
            op_counts=StageOpCounts({"ialu_u32": 6.0 if is_tp_masked else 3.0, "valu_f32": 1.0}),
            accesses=[
                _access(idx_t, "read", ("E",), bytes_per_point=id_dt.bytes_exact / float(max(1, d_col))),
                _access(tbl_t, "read", ("E",), bytes_per_point=tbl_bpp, is_indirect_gather=True),
                _access(out_t, "write", ("E",)),
            ],
            independent_ptr_codegen=True,
        )
        sp_emb, meta_emb = _spec(
            sig,
            "inductor_poi",
            op_name,
            [idx_t, tbl_t, out_t],
            axes,
            st_emb,
            dict(tokens=t_tok, vocab_rows=vocab_rows, hidden=d_col, tp_masked=is_tp_masked),
            route,
            mul=dt,
            vector_widths=(16,),
        )
        sp_emb.dynamic_stats = DynamicStats(working_set_hot_bytes=min(float(tbl_t.logical_bytes), 0.5 * 8388608.0))
        return sp_emb, meta_emb

    if "add_mean_mul_pow_rsqrt" in op_lo:
        if t_args and len(t_args[0][1]) == 2:
            t_tok, d_col = max(1, int(t_args[0][1][0])), max(1, int(t_args[0][1][1]))
            dt = t_args[0][2]
            w_pos = next((idx for idx, (_, shp, _, _) in enumerate(t_args) if shp == (d_col,)), len(t_args))
            n_before = sum(1 for _, shp, _, _ in t_args[:w_pos] if shp == (t_tok, d_col))
            n_after = sum(1 for _, shp, _, _ in t_args[w_pos + 1 :] if shp == (t_tok, d_col))
        else:
            t_tok = q_tok_ctx if q_tok_ctx > 0 else blocks
            d_col = ctx_hidden if ctx_hidden > 0 else max(256, threads * 8)
            dt = DType.BF16
            n_before = 3 if op_lo.endswith("_2") else 2
            n_after = 2 if op_lo.endswith("_2") else 1
        if n_before <= 2:
            # 单轮寄存器驻留归约 + 首参数原地残差写回 (in_out_ptr0: 1R+1W, in_ptr0: 1R, out_ptr0: 1W => 4 趟)
            n_reads = 2
            n_writes = max(2, 1 + n_after)
        else:
            # 多输入超单轮寄存器预算触发 Triton 双循环重读 + 原地残差写回 (n_after==0 时 6 趟，n_after==2 时 7 趟)
            n_reads = n_before + 1
            n_writes = 2 if n_after == 0 else (n_after + 1)
        elem_b = max(1, int(round(dt.bytes_exact)))
        total_act_b = float((n_reads + n_writes) * t_tok * d_col * elem_b)
        is_hot_ws = total_act_b <= 393216.0
        tensors: List[TensorContract] = []
        accs: List[TensorAccessSpec] = []
        for r_i in range(n_reads):
            tr = _tensor(f"in_{r_i}", (t_tok, d_col), dt, strides=(d_col, 1))
            if is_hot_ws:
                tr.storage = StorageSpace.L2_HOT
            tensors.append(tr)
            accs.append(_access(tr, "read", ("R", "C")))
        w_t = _tensor("weight", (d_col,), dt, strides=(1,))
        if is_hot_ws:
            w_t.storage = StorageSpace.L2_HOT
        tensors.append(w_t)
        accs.append(_access(w_t, "read", ("C",)))
        for w_i in range(n_writes):
            tw = _tensor(f"out_{w_i}", (t_tok, d_col), dt, strides=(d_col, 1), role="output")
            if is_hot_ws:
                tw.storage = StorageSpace.L2_HOT
            tensors.append(tw)
            accs.append(_access(tw, "write", ("R", "C")))
        axes = [_axis("R", t_tok, max(1, ceil(t_tok / blocks))), _axis("C", d_col, min(d_col, 512), AxisRole.REDUCTION)]
        st_node = StageNode(
            stage_id="fused_res_rmsnorm",
            name=op_name,
            kind=StageKind.REDUCTION_LOOP,
            active_axes=("R", "C"),
            op_counts=StageOpCounts({"vfma_f32": 1.0, "valu_f32": 3.0, "sfu_rsqrt": 1.0 / max(1, d_col)}),
            accesses=accs,
            reduction_axes=("C",),
            independent_ptr_codegen=True,
        )
        return _spec(sig, "inductor_red", op_name, tensors, axes, st_node, dict(tokens=t_tok, hidden=d_col, full_buffers=n_reads + n_writes), route, mul=dt, vector_widths=(16,))

    if "triton_red_fused_rms_norm" in op_lo:
        d_head = max(1, int(sig.get("model_head_dim") or 128))
        ctx_h_kv = max(1, int(sig.get("model_num_kv_heads") or 8))
        ctx_h_q = max(1, int(sig.get("model_num_q_heads") or (ctx_hidden // d_head if ctx_hidden >= d_head else 32)))
        if len(t_args) >= 2 and len(t_args[1][1]) >= 2:
            t_tok, h_cnt = max(1, int(t_args[1][1][0])), max(1, int(t_args[1][1][1]))
            dt = t_args[0][2]
        else:
            h_cnt = ctx_h_kv if op_lo.endswith(("_2", "_4")) else ctx_h_q
            t_tok = q_tok_ctx if q_tok_ctx > 0 else max(1, blocks if blocks <= 4 else (blocks * 64) // h_cnt)
            dt = DType.BF16
        default_qkv_st = (ctx_h_q + 2 * ctx_h_kv) * d_head
        qkv_stride = (
            max(h_cnt * d_head, int(t_args[0][3][0]))
            if (t_args and t_args[0][3])
            else (max(h_cnt * d_head, int(t_args[0][1][-1])) if t_args else max(h_cnt * d_head, default_qkv_st))
        )
        th = max(1, t_tok * h_cnt)
        rows_per_cta = max(1, ceil(th / blocks))
        elem_b = max(1, int(round(dt.bytes_exact)))
        cta_pack_b = max(elem_b, (rows_per_cta * d_head * elem_b) // threads)
        row_lane_pack_b = (
            max(elem_b, (d_head * elem_b) // 32)
            if threads > d_head * 2
            else 16
        )
        raw_max_vw = min(16, cta_pack_b, row_lane_pack_b)
        vw_rms = 16 if raw_max_vw >= 16 else (8 if raw_max_vw >= 8 else (4 if raw_max_vw >= 4 else elem_b))

        x_in = _tensor("qkv_slice", (t_tok, h_cnt, d_head), dt, strides=(qkv_stride, d_head, 1))
        rstd_out = _tensor("rstd", (t_tok, h_cnt), DType.FP32, strides=(h_cnt, 1), role="output")
        if x_in.logical_bytes + rstd_out.logical_bytes <= 262144:
            x_in.storage = StorageSpace.L2_HOT
            rstd_out.storage = StorageSpace.L2_HOT
        t_tile = max(1, rows_per_cta // h_cnt) if rows_per_cta >= h_cnt else 1
        h_tile = h_cnt if rows_per_cta >= h_cnt else min(h_cnt, rows_per_cta)
        axes = [
            _axis("T", t_tok, t_tile),
            _axis("H", h_cnt, h_tile),
            _axis("C", d_head, d_head, AxisRole.REDUCTION),
        ]
        st_node = StageNode(
            stage_id="qk_rstd",
            name=op_name,
            kind=StageKind.REDUCTION_LOOP,
            active_axes=("T", "H", "C"),
            op_counts=StageOpCounts({"vfma_f32": 1.0, "valu_f32": 1.0, "sfu_rsqrt": 1.0 / d_head}),
            accesses=[_access(x_in, "read", ("T", "H", "C")), _access(rstd_out, "write", ("T", "H"))],
            reduction_axes=("C",),
            independent_ptr_codegen=True,
        )
        return _spec(sig, "inductor_red", op_name, [x_in, rstd_out], axes, st_node, dict(tokens=t_tok, heads=h_cnt, head_dim=d_head), route, mul=dt, vector_widths=(vw_rms,))

    if "triton_poi_fused_add_mul_sub" in op_lo:
        d_head = max(1, int(sig.get("model_head_dim") or 128))
        ctx_h_kv = max(1, int(sig.get("model_num_kv_heads") or 8))
        ctx_h_q = max(1, int(sig.get("model_num_q_heads") or (ctx_hidden // d_head if ctx_hidden >= d_head else 32)))
        if len(t_args) >= 6 and len(t_args[-1][1]) == 3:
            t_tok, h_cnt, half_d = max(1, int(t_args[-1][1][0])), max(1, int(t_args[-1][1][1])), max(1, int(t_args[-1][1][2]))
            d_head = half_d * 2
            dt = t_args[0][2]
        else:
            h_cnt = ctx_h_kv if op_lo.endswith(("_3", "_5")) else ctx_h_q
            t_tok = (
                q_tok_ctx
                if q_tok_ctx > 0
                else max(1, (blocks * threads) // max(1, h_cnt * max(1, d_head // 2)))
            )
            dt = DType.BF16
        default_qkv_st = (ctx_h_q + 2 * ctx_h_kv) * d_head
        qkv_stride = (
            max(h_cnt * d_head, int(t_args[0][3][0]))
            if (t_args and t_args[0][3])
            else max(h_cnt * d_head, default_qkv_st)
        )
        cos_rows = max(t_tok, int(t_args[4][1][0])) if (len(t_args) >= 5 and len(t_args[4][1]) == 2) else max(t_tok, 40960)
        x_in = _tensor("qk_in", (t_tok, h_cnt, d_head), dt, strides=(qkv_stride, d_head, 1))
        rstd_in = _tensor("rstd", (t_tok, h_cnt), DType.FP32, strides=(h_cnt, 1))
        pos_in = _tensor("positions", (t_tok,), DType.INT64, strides=(1,))
        cs_tbl = _tensor("cos_sin", (cos_rows, d_head), dt, strides=(d_head, 1))
        w_in = _tensor("weight", (d_head,), dt, strides=(1,))
        x_out = _tensor("qk_out", (t_tok, h_cnt, d_head), dt, strides=(h_cnt * d_head, d_head, 1), role="output")
        if x_in.logical_bytes + x_out.logical_bytes <= 262144:
            for t_hot in (x_in, rstd_in, pos_in, w_in, x_out):
                t_hot.storage = StorageSpace.L2_HOT
        tot_rows = max(1, t_tok * h_cnt)
        rows_per_cta = max(1, ceil(tot_rows / blocks))
        t_tile = max(1, rows_per_cta // h_cnt) if rows_per_cta >= h_cnt else 1
        h_tile = h_cnt if rows_per_cta >= h_cnt else min(h_cnt, rows_per_cta)
        axes = [_axis("T", t_tok, t_tile), _axis("H", h_cnt, h_tile), _axis("D", d_head, d_head)]
        st_node = StageNode(
            stage_id="qk_rope_norm",
            name=op_name,
            kind=StageKind.SIMT_LOOP,
            active_axes=("T", "H", "D"),
            op_counts=StageOpCounts({"valu_f32": 8.0, "ialu_u32": 6.0, "cvt": 2.0}),
            accesses=[
                _access(x_in, "read", ("T", "H", "D")),
                _access(rstd_in, "read", ("T", "H")),
                _access(pos_in, "read", ("T",)),
                _access(cs_tbl, "read", ("T", "D"), is_indirect_gather=True),
                _access(w_in, "read", ("D",)),
                _access(x_out, "write", ("T", "H", "D")),
            ],
            reduction_axes=(),
            independent_ptr_codegen=True,
        )
        return _spec(sig, "inductor_poi", op_name, [x_in, rstd_in, pos_in, cs_tbl, w_in, x_out], axes, st_node, dict(tokens=t_tok, heads=h_cnt, head_dim=d_head), route, mul=dt, vector_widths=(8,))

    if "mul_silu" in op_lo:
        if len(t_args) >= 2 and len(t_args[1][1]) == 2:
            t_tok, inter = max(1, int(t_args[1][1][0])), max(1, int(t_args[1][1][1]))
            dt = t_args[0][2]
        else:
            if ctx_inter > 0:
                inter = ctx_inter
                t_tok = q_tok_ctx if q_tok_ctx > 0 else max(1, int(round((blocks * threads * 8) / float(inter))))
            elif q_tok_ctx > 0:
                t_tok = q_tok_ctx
                inter = max(256, (blocks * threads * 8) // t_tok)
            else:
                inter = max(1024, blocks * threads * 8)
                t_tok = 1
            dt = DType.BF16
        tot_pts = max(1, t_tok * inter)
        gu_in = _tensor("gate_up", (tot_pts,), dt, strides=(1,))
        act_out = _tensor("act_out", (tot_pts,), dt, strides=(1,), role="output")
        if gu_in.logical_bytes * 2.0 + act_out.logical_bytes <= 262144:
            gu_in.storage = StorageSpace.L2_HOT
            act_out.storage = StorageSpace.L2_HOT
        st_node = StageNode(
            stage_id="swiglu",
            name=op_name,
            kind=StageKind.SIMT_LOOP,
            active_axes=("E",),
            op_counts=StageOpCounts({"sfu_exp2": 1.0, "sfu_rcp": 1.0, "valu_f32": 4.0}),
            accesses=[
                _access(gu_in, "read", ("E",), bytes_per_point=dt.bytes_exact * 2.0),
                _access(act_out, "write", ("E",)),
            ],
            reduction_axes=(),
            independent_ptr_codegen=True,
        )
        return _spec(sig, "inductor_poi", op_name, [gu_in, act_out], [_axis("E", tot_pts, max(1, ceil(tot_pts / blocks)))], st_node, dict(tokens=t_tok, intermediate=inter), route, mul=dt, vector_widths=(16,))

    # 通用 Inductor triton_red_* / triton_poi_* 兜底物理映射（过滤静态大权重表，优先匹配网格激活迭代域）
    if t_args:
        max_arg = max(t_args, key=lambda item: prod(item[1]))
        launch_iter_cap = max(1, blocks * threads * 16)
        if "triton_red_" not in op_lo and len(t_args) >= 2 and prod(max_arg[1]) > launch_iter_cap:
            non_table = [
                item
                for item in t_args
                if prod(item[1]) <= launch_iter_cap and item[2] not in (DType.INT32, DType.INT64)
            ] or [item for item in t_args if prod(item[1]) <= launch_iter_cap]
            if non_table:
                chosen = max(non_table, key=lambda item: prod(item[1]))
            else:
                chosen = min(t_args, key=lambda item: abs(prod(item[1]) - blocks * threads * 8))
        else:
            chosen = max_arg
        shp = chosen[1]
        dt = chosen[2]
    else:
        shp = (max(1, blocks * threads),)
        dt = DType.BF16
    if "triton_red_" in op_lo and len(shp) >= 2:
        rows, cols = max(1, prod(shp[:-1])), max(1, shp[-1])
        x_g = _tensor("in_0", (rows, cols), dt, strides=(cols, 1))
        y_g = _tensor("out_0", (rows, cols), dt, strides=(cols, 1), role="output")
        if x_g.logical_bytes + y_g.logical_bytes <= 262144:
            x_g.storage = StorageSpace.L2_HOT
            y_g.storage = StorageSpace.L2_HOT
        st_g = StageNode(
            stage_id="triton_red_generic",
            name=op_name,
            kind=StageKind.REDUCTION_LOOP,
            active_axes=("R", "C"),
            op_counts=StageOpCounts({"valu_f32": 3.0}),
            accesses=[_access(x_g, "read", ("R", "C")), _access(y_g, "write", ("R", "C"))],
            reduction_axes=("C",),
            independent_ptr_codegen=True,
        )
        return _spec(sig, "inductor_red", op_name, [x_g, y_g], [_axis("R", rows, max(1, ceil(rows / blocks))), _axis("C", cols, min(cols, 256), AxisRole.REDUCTION)], st_g, dict(shape=shp), route, mul=dt, vector_widths=(16,))

    tot_n = max(1, prod(shp))
    x_p = _tensor("in_0", (tot_n,), dt, strides=(1,))
    y_p = _tensor("out_0", (tot_n,), dt, strides=(1,), role="output")
    if x_p.logical_bytes + y_p.logical_bytes <= 262144:
        x_p.storage = StorageSpace.L2_HOT
        y_p.storage = StorageSpace.L2_HOT
    st_p = StageNode(
        stage_id="triton_poi_generic",
        name=op_name,
        kind=StageKind.SIMT_LOOP,
        active_axes=("E",),
        op_counts=StageOpCounts({"valu_f32": 2.0}),
        accesses=[_access(x_p, "read", ("E",)), _access(y_p, "write", ("E",))],
        reduction_axes=(),
        independent_ptr_codegen=True,
    )
    return _spec(sig, "inductor_poi", op_name, [x_p, y_p], [_axis("E", tot_n, max(1, ceil(tot_n / blocks)))], st_p, dict(points=tot_n), route, mul=dt, vector_widths=(16,))


def _index_tensor(sig: Dict[str, Any], route: Dict[str, Any]) -> Tuple[KernelSpec, Dict[str, Any]]:
    x = _operand(sig, 0, "source")
    width = x.shape[-1] if len(x.shape) >= 2 else 1
    table_rows = max(1, prod(x.shape[:-1])) if len(x.shape) >= 2 else x.num_elements
    blocks = _blocks(route)
    threads = max(64, int(prod(route.get("block") or (128,))))
    est_rows = max(1, min(table_rows, ceil((blocks * threads * 4) / float(max(1, width)))))
    if blocks == 1 and width == 1:
        est_rows = 1
    elif len(x.shape) >= 2 and blocks * threads >= width:
        est_rows = max(1, min(table_rows, (blocks * threads * 4) // max(1, width * 4)))
    idx = _tensor("indices", (est_rows,), DType.INT64, strides=(1,))
    out = _tensor("output", (est_rows, width) if width > 1 else (est_rows,), x.dtype, strides=(width, 1) if width > 1 else (1,), role="output")
    axes = [_axis("R", est_rows, 1), _axis("C", width, max(1, ceil((est_rows * width) / blocks)))]
    elem_b = max(1, min(4, int(round(x.dtype.bytes_exact))))
    st_node = StageNode(
        stage_id="index_tensor",
        name=sig["op"],
        kind=StageKind.GATHER_SCATTER,
        active_axes=("R", "C"),
        op_counts=StageOpCounts({"ialu_u32": 4.0}),
        accesses=[
            _access(idx, "read", ("R",)),
            _access(x, "read", ("R", "C") if width > 1 else ("R",), is_indirect_gather=True),
            _access(out, "write", ("R", "C") if width > 1 else ("R",)),
        ],
    )
    return _spec(sig, "index_gather", sig["op"], [x, idx, out], axes, st_node, dict(rows=est_rows, width=width), route, vector_widths=(elem_b,))


def _cumsum(sig: Dict[str, Any], routes: Sequence[Dict[str, Any]]) -> List[Tuple[KernelSpec, Dict[str, Any]]]:
    x = _operand(sig, 0, "input")
    n = max(1, x.num_elements)
    y = _tensor("output", x.shape or (1,), x.dtype, strides=_row_contiguous_strides(x.shape or (1,)), role="output")
    parts: List[Tuple[KernelSpec, Dict[str, Any]]] = []
    for r in routes:
        nm_lo = (r.get("name") or "").lower()
        if "initkernel" in nm_lo:
            st_tile = _tensor("tile_state", (max(1, _blocks(r)),), DType.INT32, strides=(1,), role="output")
            parts.append(_elementwise(sig, r, [], st_tile, st_tile.shape, {}, "scan_init", "cub::DeviceScanInitKernel", vector_widths=(4,)))
        else:
            parts.append(_elementwise(sig, r, [(x, sig["input_strides"][0])], y, y.shape, {"ialu_u32": 4.0}, "scan", "cub::DeviceScanKernel", vector_widths=(4,)))
    return parts


def _memset(sig: Dict[str, Any], route: Dict[str, Any]) -> Tuple[KernelSpec, Dict[str, Any]]:
    raw_b = route.get("bytes")
    if not raw_b and sig.get("input_dims") and sig.get("input_types"):
        t0 = sig["input_types"][0]
        if t0 in _DTYPES:
            raw_b = int(round(max(1, prod(sig["input_dims"][0])) * _DTYPES[t0].bytes_exact))
    n = max(4, int(raw_b or 4))
    y = _tensor("memset_buf", (n,), DType.UINT8, strides=(1,), role="output")
    return _elementwise(sig, {"kind": "kernel", "name": "gpu_memset", "grid": [max(1, ceil(n / 4096)), 1, 1], "block": [256, 1, 1]}, [], y, (n,), {}, "memset", "gpu_memset")


def _scatter(sig: Dict[str, Any], route: Dict[str, Any]) -> Tuple[KernelSpec, Dict[str, Any]]:
    """物理映射 aten::scatter_.src / aten::scatter 一维（或末维连续行）直接索引赋值路径。"""
    target = _operand(sig, 0, "target", role="inout")
    dim = int(_val(sig, 1))
    index = _operand(sig, 2, "indices")
    src = _operand(sig, 3, "src")
    norm_dim = dim % max(1, len(target.shape))
    if norm_dim != 0 or src.shape != index.shape or len(target.shape) != len(index.shape):
        raise Unmapped("scatter tensor layout does not match direct dim-0 indexed assignment")
    if len(target.shape) == 1:
        count = max(1, index.num_elements)
        elem_b = max(1, min(16, int(round(src.dtype.bytes_exact))))
        st_node = StageNode(
            stage_id="scatter_assign",
            name="ATen scatter indexed assignment",
            kind=StageKind.GATHER_SCATTER,
            active_axes=("E",),
            op_counts=StageOpCounts({"ialu_u32": 3.0}),
            accesses=[
                _access(index, "read", ("E",)),
                _access(src, "read", ("E",)),
                _access(target, "write", ("E",), is_indirect_gather=True),
            ],
        )
        axes = [_axis("E", count, max(1, ceil(count / _blocks(route))))]
        return _spec(
            sig,
            "scatter",
            "ATen indexed assignment",
            [index, src, target],
            axes,
            st_node,
            dict(items=count, target_elements=target.num_elements, index_axis=norm_dim, aggregation="assign", atomic=False),
            route,
            vector_widths=(elem_b,),
        )
    if len(target.shape) == 2 and target.shape[1] == index.shape[1]:
        rows, cols = max(1, index.shape[0]), max(1, index.shape[1])
        elem_b = max(1, min(16, int(round(src.dtype.bytes_exact))))
        st_node = StageNode(
            stage_id="scatter_assign",
            name="ATen scatter 2D indexed assignment",
            kind=StageKind.GATHER_SCATTER,
            active_axes=("R", "C"),
            op_counts=StageOpCounts({"ialu_u32": 4.0}),
            accesses=[
                _access(index, "read", ("R", "C")),
                _access(src, "read", ("R", "C")),
                _access(target, "write", ("R", "C"), is_indirect_gather=True),
            ],
        )
        axes = [_axis("R", rows, 1), _axis("C", cols, max(1, ceil((rows * cols) / _blocks(route))))]
        return _spec(
            sig,
            "scatter",
            "ATen indexed assignment",
            [index, src, target],
            axes,
            st_node,
            dict(rows=rows, cols=cols, target_shape=target.shape, index_axis=norm_dim),
            route,
            vector_widths=(elem_b,),
        )
    raise Unmapped("scatter higher-rank tensor layout requires explicit stride decomposition")


def _slot_branch_spec(
    sig: Dict[str, Any],
    threads: int,
    branch_name: str,
    programs: int,
    length: int,
    tile: int,
    kv_block: int,
    distributed: bool,
) -> Tuple[KernelSpec, Dict[str, Any]]:
    """构造 vLLM _compute_slot_mapping_kernel 单个请求映射支路 (map) 或尾部填充支路 (pad) 的物理规格。"""
    axes = [_axis("R", programs, 1), _axis("E", length, min(length, max(1, tile)))]
    axes[1].grid_parallel = distributed
    shape = (programs, length)
    result = _tensor("slots", shape, DType.INT64, strides=(length, 1), role="output")
    tensors = [result]
    accesses = [_access(result, "write", ("R", "E"))]
    ops: Dict[str, float] = {"ialu_u32": 1.0}
    vw = 16
    if branch_name == "map":
        pos = _tensor("positions", shape, DType.INT64, strides=(length, 1))
        if programs * length <= 64:
            pos.storage = StorageSpace.L2_HOT
        table = _tensor(
            "kv_table",
            (programs, max(1, ceil(length / max(1, kv_block)))),
            DType.INT32,
            strides=(max(1, ceil(length / max(1, kv_block))), 1),
        )
        starts = _tensor("query_starts", (programs + 1,), DType.INT32, strides=(1,))
        starts.storage = StorageSpace.L2_HOT
        tensors.extend([pos, table, starts])
        accesses.extend(
            [
                _access(pos, "read", ("R", "E")),
                _access(table, "read", ("R", "E"), bytes_per_point=4.0 / float(min(length, max(1, kv_block)))),
                _access(starts, "read", ("R",), bytes_per_point=8.0),
            ]
        )
        ops = {"ialu_u32": 5.0, "imad_u32": 1.0}
        vw = 8
    st_node = StageNode(
        stage_id=f"slot_{branch_name}",
        name=f"slot mapping / {branch_name}",
        kind=StageKind.SIMT_LOOP,
        active_axes=("R", "E"),
        op_counts=StageOpCounts(ops),
        accesses=accesses,
        independent_ptr_codegen=True,
    )
    return _spec(
        sig,
        f"slot_{branch_name}",
        f"slot mapping / {branch_name}",
        tensors,
        axes,
        st_node,
        dict(programs=programs, tokens_per_request=length, lane_tile=tile, cta_parallel_tokens=distributed),
        {"block": [max(64, int(threads)), 1, 1]},
        vector_widths=(vw,),
    )


def _estimate_blas_route_n(route: Dict[str, Any], sym_lo: str) -> Optional[int]:
    blocks = _blocks(route)
    g = route.get("grid") or [blocks, 1, 1]
    grid_xy = max(1, int(g[0]) * (int(g[1]) if len(g) >= 2 else 1))
    if "gemvt" in sym_lo or "gemvn" in sym_lo:
        m_gw = re.search(r"gemvt_wave_kernel<\s*\d+\s*,\s*(\d+)", sym_lo)
        m_gt = re.search(r"gemvt_kernel<\s*\d+\s*,\s*(\d+)", sym_lo)
        m_nt = re.search(r"_n(\d+)_k(\d+)", sym_lo)
        if m_gw:
            n_tile = max(1, int(m_gw.group(1)))
        elif m_gt:
            n_tile = max(1, int(m_gt.group(1)))
        elif m_nt:
            n_tile = max(1, int(m_nt.group(1)))
        else:
            n_tile = 8 if blocks >= 512 else 32
        return max(64, blocks * n_tile)
    m_std = re.search(r"gemm_[nt]{2}_(\d+)x(\d+)x(\d+)", sym_lo)
    if m_std:
        n_tile = max(int(m_std.group(1)), int(m_std.group(2)))
        return max(64, grid_xy * n_tile)
    return None


def _enrich_graph_sig_from_routes(sig: Dict[str, Any], routes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """在无显式张量签名的整图/子图活动序列上，利用跨算子网格几何一致性自动推断批次与模型主干维度。"""
    enriched = dict(sig)
    t_batch = sum(max(1, int(x)) for x in enriched["vllm_q_lens"]) if enriched.get("vllm_q_lens") else 0
    if t_batch <= 0:
        for r in routes:
            nm = (r.get("name") or "").lower()
            gr = r.get("grid") or [1, 1, 1]
            if "reshape_and_cache_flash" in nm or "embedding_rms_norm" in nm or "add_mean_mul_pow_rsqrt" in nm:
                t_batch = max(1, int(gr[0]))
                break
        if t_batch <= 0:
            for r in routes:
                nm = (r.get("name") or "").lower()
                if "combine_kernel" in nm:
                    gr = r.get("grid") or [4, 1, 1]
                    t_batch = max(1, int(gr[0]) // 4)
                    break
    if t_batch > 0 and not enriched.get("vllm_q_lens"):
        enriched["vllm_q_lens"] = [1] * t_batch

    blas_ns: List[int] = []
    d_head_obs = int(enriched.get("model_head_dim") or 0)
    h_kv_obs = int(enriched.get("model_num_kv_heads") or 0)
    for r in routes:
        nm = (r.get("name") or "").lower()
        n_val = _estimate_blas_route_n(r, nm)
        if n_val is not None:
            blas_ns.append(n_val)
        if d_head_obs <= 0 and "flash_fwd_" in nm:
            m_tr = re.search(r"flash_fwd_kernel_traits<\s*(\d+)", nm)
            if m_tr:
                d_head_obs = max(1, int(m_tr.group(1)))
        if h_kv_obs <= 0 and "flash_fwd_splitkv_kernel" in nm:
            gr = r.get("grid") or [1, 8, 1]
            if len(gr) >= 2 and t_batch > 0:
                h_kv_obs = max(1, int(gr[1]) // t_batch)

    n_counts = Counter(blas_ns)
    ctx_h = int(enriched.get("model_hidden_size") or 0)
    if ctx_h <= 0 and n_counts:
        ctx_h = n_counts.most_common(1)[0][0]
    if ctx_h > 0:
        enriched["model_hidden_size"] = ctx_h

    ctx_i = int(enriched.get("model_intermediate_size") or 0)
    if ctx_i <= 0 and n_counts and ctx_h > 0:
        rep_larger = [n_v for n_v, cnt in n_counts.items() if n_v > ctx_h and (cnt >= 2 or len(n_counts) <= 3)]
        if rep_larger:
            ctx_i = max(rep_larger) // 2
    if ctx_i > 0:
        enriched["model_intermediate_size"] = ctx_i

    d_head_eff = d_head_obs if d_head_obs > 0 else 128
    enriched.setdefault("model_head_dim", d_head_eff)
    if h_kv_obs > 0:
        enriched.setdefault("model_num_kv_heads", h_kv_obs)

    if not enriched.get("model_num_q_heads") and ctx_h > 0:
        h_kv_eff = int(enriched.get("model_num_kv_heads") or max(1, ctx_h // (4 * d_head_eff)))
        qkv_cands = [
            n_v
            for n_v, cnt in n_counts.items()
            if cnt >= 2 and n_v != ctx_h and n_v != 2 * ctx_i and n_v > 2 * h_kv_eff * d_head_eff and n_v % d_head_eff == 0
        ]
        if qkv_cands:
            hq_est = max(h_kv_eff, (qkv_cands[0] // d_head_eff) - 2 * h_kv_eff)
        else:
            hq_est = max(h_kv_eff, ctx_h // d_head_eff)
        enriched["model_num_q_heads"] = hq_est

    return enriched


def _infer_blas_fallback_dims(
    sig: Dict[str, Any],
    route: Dict[str, Any],
    sym_lo: str,
    *,
    is_splitk: bool = False,
    prev_kind_or_name: str = "",
) -> Tuple[int, int, int]:
    """在缺失显式张量契约的独立子图节点上，优先根据模型上下文元数据或核符号瓦片与网格几何推断 (M, N, K)。"""
    blocks = _blocks(route)
    g = route.get("grid") or [blocks, 1, 1]
    grid_xy = max(1, int(g[0]) * (int(g[1]) if len(g) >= 2 else 1))
    sk = max(1, int(g[2])) if (is_splitk and len(g) >= 3) else 1
    ctx_h = max(0, int(sig.get("model_hidden_size") or 0))
    ctx_i = max(0, int(sig.get("model_intermediate_size") or 0))
    ctx_hq = max(0, int(sig.get("model_num_q_heads") or 0))
    ctx_dh = max(1, int(sig.get("model_head_dim") or 128))
    q_lens = sig.get("vllm_q_lens") or []
    m_batch = max(1, sum(int(x) for x in q_lens)) if q_lens else 0

    def _resolve_k(n_val: int, tk_hint: int) -> int:
        if "mul_silu" in prev_kind_or_name and ctx_i > 0:
            return ctx_i
        if any(tag in prev_kind_or_name for tag in ("flash_fwd", "combine_kernel", "gpu_memcpy")) and ctx_hq > 0:
            return ctx_hq * ctx_dh
        if is_splitk and sk >= 4 and ctx_i > 0 and (ctx_h <= 0 or n_val == ctx_h):
            return ctx_i
        if ctx_h > 0:
            return ctx_h
        if ctx_i > 0:
            return ctx_i
        return max(256, sk * max(256, tk_hint * 8)) if tk_hint > 0 else max(256, min(8192, n_val))

    if "gemvt" in sym_lo or "gemvn" in sym_lo:
        n_est = _estimate_blas_route_n(route, sym_lo) or max(64, blocks * 8)
        return 1, n_est, _resolve_k(n_est, 0)

    m_std = re.search(r"gemm_[nt]{2}_(\d+)x(\d+)x(\d+)", sym_lo)
    if m_std:
        t0, t1, tk = int(m_std.group(1)), int(m_std.group(2)), int(m_std.group(3))
        n_tile = max(t0, t1)
        n_est = max(64, grid_xy * n_tile)
        m_est = m_batch if m_batch > 0 else 2
        return m_est, n_est, _resolve_k(n_est, tk)
    return max(2, m_batch), max(256, grid_xy * 64), (ctx_h if ctx_h > 0 else 4096)


def _parse_collective_contract(sig: Dict[str, Any], route: Dict[str, Any]) -> Tuple[str, str, int, int, int, str]:
    """从算子签名或底层 MCCL 设备符号解析集合通信原语、协议、通信域卡数、单卡字节与标定载荷字节。"""
    op_lo = (sig.get("op") or "").lower()
    sym_lo = (route.get("name") or "").lower()

    if "allgather" in sym_lo or "all_gather" in op_lo or "allgather" in op_lo:
        prim = "allgather"
        op_tag = "all_gather"
    elif "reducescatter" in sym_lo or "reduce_scatter" in op_lo or "reducescatter" in op_lo:
        prim = "reducescatter"
        op_tag = "reduce_scatter"
    else:
        prim = "allreduce"
        op_tag = "all_reduce"

    proto = mccl_protocol_from_symbol(sym_lo, str(sig.get("protocol") or "auto"))

    meta = route.get("device_collective") or sig.get("device_collective") or {}
    fc_group = re.search(r"_fc(\d+)(?:_|$)", sym_lo)
    world = max(2, int(meta.get("Group size") or sig.get("world_size") or sig.get("tp_size")
                       or (fc_group.group(1) if fc_group else 2)))

    dims = sig.get("input_dims") or []
    types = sig.get("input_types") or []
    if meta.get("In msg nelems") is not None:
        m_dt = str(meta.get("dtype") or "bf16").lower()
        if m_dt in ("float", "fp32", "float32", "int", "int32"):
            eb = 4
        elif m_dt in ("int64", "long", "double", "fp64"):
            eb = 8
        elif m_dt in ("int8", "uint8", "char", "fp8"):
            eb = 1
        else:
            eb = 2
        in_n = max(1, int(meta["In msg nelems"]))
        raw_bytes = in_n * eb
        if prim == "allgather":
            out_n = int(meta.get("Out msg nelems") or (in_n * world))
            payload_bytes = max(raw_bytes, out_n * eb)
        else:
            payload_bytes = raw_bytes
    elif dims and dims[0]:
        dt0 = _DTYPES.get(types[0] if types else "c10::BFloat16", DType.BF16)
        b0 = max(2, int(round(max(1, prod(int(x) for x in dims[0])) * dt0.bytes_exact)))
        if prim == "allgather" and len(dims) >= 2 and dims[1]:
            dt1 = _DTYPES.get(types[1] if len(types) >= 2 else "c10::BFloat16", dt0)
            b1 = max(2, int(round(max(1, prod(int(x) for x in dims[1])) * dt1.bytes_exact)))
            if max(b0, b1) >= min(b0, b1) * world:
                raw_bytes = min(b0, b1)
                payload_bytes = max(b0, b1)
            else:
                raw_bytes = b0
                payload_bytes = b0 * world
        else:
            raw_bytes = b0
            payload_bytes = b0 * (world if prim == "allgather" else 1)
    elif route.get("bytes"):
        raw_bytes = max(2, int(route["bytes"]))
        payload_bytes = raw_bytes * (world if prim == "allgather" else 1)
    else:
        q_tok = (
            max(1, int(sig["physical_tokens"]))
            if sig.get("physical_tokens")
            else (sum(max(1, int(x)) for x in sig["vllm_q_lens"]) if sig.get("vllm_q_lens") else 1)
        )
        if prim == "allgather":
            width = max(1, (int(sig["model_vocab_size"]) // max(1, world)) if sig.get("model_vocab_size") else 75968)
        else:
            width = max(1, int(sig.get("model_hidden_size") or 5120))
        raw_bytes = q_tok * width * 2
        payload_bytes = raw_bytes * (world if prim == "allgather" else 1)

    return prim, op_tag, world, raw_bytes, payload_bytes, proto


def _is_collective_call(sig: Dict[str, Any], route: Dict[str, Any]) -> bool:
    op_lo = (sig.get("op") or "").lower()
    sym_lo = (route.get("name") or "").lower()
    if sym_lo.startswith("mcclkernel_"):
        return True
    if any(
        tag in op_lo
        for tag in (
            "vllm::all_reduce",
            "vllm::all_gather",
            "c10d::allreduce",
            "c10d::allgather",
            "c10d::_allgather_base",
            "c10d::reduce_scatter",
            "c10d::_reduce_scatter_base",
            "mccl:all_reduce",
            "mccl:all_gather",
        )
    ):
        return True
    return False


def _runtime_custom_activity(sig: Dict[str, Any], route: Dict[str, Any]) -> Tuple[KernelSpec, Dict[str, Any]]:
    """物理映射无 ATen 张量包装的底层运行时单算子活动（如 _compute_slot_mapping_kernel、子图节点）。"""
    if route.get("kind") == "gpu_memcpy":
        return _dma(sig, route)
    if route.get("kind") == "gpu_memset":
        return _memset(sig, route)
    sym = route.get("name") or ""
    sym_lo = sym.lower()
    if sym_lo.startswith("mcclkernel_"):
        prim, op_tag, world, raw_bytes, payload_bytes, proto = _parse_collective_contract(sig, route)
        dummy_buf = _tensor("comm_buf", (max(1, payload_bytes // 2),), DType.BF16, strides=(1,), role="inout")
        st_c = StageNode(
            stage_id="mccl_collective",
            name=f"mccl_{op_tag}_tp{world}",
            kind=StageKind.COLLECTIVE_COMM,
            active_axes=(),
            comm_primitive=prim,
            comm_world_size=world,
            comm_Payload_bytes=float(payload_bytes),
        )
        sp_c, meta_c = _spec(
            sig,
            f"mccl_{op_tag}",
            f"MCCL {op_tag} (TP={world})",
            [dummy_buf],
            [_axis("E", 1, 1)],
            st_c,
            dict(op=op_tag, world_size=world, raw_bytes=raw_bytes, payload_bytes=payload_bytes, protocol=proto),
            route,
        )
        return sp_c, meta_c
    if "reshape_and_cache_flash" in sym_lo:
        return _reshape_and_cache_flash(sig, route)
    if "flash_fwd_" in sym_lo:
        return _flash_attention(sig, [route])[0]
    if sym_lo.startswith("triton_"):
        sub_sig = dict(sig, op=sym, input_dims=[], input_types=[], input_strides=[], concrete_inputs=[])
        return _inductor_triton(sub_sig, route)
    if "gemvt" in sym_lo or "gemvn" in sym_lo or "gemm_" in sym_lo:
        m_est, n_est, k_est = _infer_blas_fallback_dims(sig, route, sym_lo, is_splitk=False)
        synth_sig = {
            "op": "aten::mm.out",
            "input_dims": [[m_est, k_est], [k_est, n_est], [m_est, n_est]],
            "input_types": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16"],
            "input_strides": [[k_est, 1], [1, k_est], [n_est, 1]],
            "concrete_inputs": ["", "", ""],
        }
        return _gemm(synth_sig, [route], "mm")
    blocks = _blocks(route)
    threads = max(64, int(prod(route.get("block") or (256,))))
    n_pts = max(1, blocks * threads)
    x = _tensor("in_buf", (n_pts,), DType.INT64, strides=(1,))
    y = _tensor("out_buf", (n_pts,), DType.INT64, strides=(1,), role="output")
    return _elementwise(sig, route, [(x, (1,))], y, (n_pts,), {"ialu_u32": 6.0}, "runtime_kernel", sym or sig["op"], vector_widths=(8,))


def _runtime_graph_launch(sig: Dict[str, Any], routes: Sequence[Dict[str, Any]]) -> List[Tuple[KernelSpec, Dict[str, Any]]]:
    """当直接向 predict 传入 [runtime mcGraphLaunch] 子内核序列时，按物理节点序列逐项映射（含 Split-K 合并对折叠）。"""
    ctx_sig = _enrich_graph_sig_from_routes(sig, routes)
    parts: List[Tuple[KernelSpec, Dict[str, Any]]] = []
    idx = 0
    n_r = len(routes)
    prev_tag = ""
    while idx < n_r:
        r = routes[idx]
        nm_lo = (r.get("name") or "").lower()
        r_tag = "gpu_memcpy" if r.get("kind") == "gpu_memcpy" else nm_lo
        if (
            idx + 1 < n_r
            and "flash_fwd_splitkv_kernel" in nm_lo
            and "combine_kernel" in (routes[idx + 1].get("name") or "").lower()
        ):
            parts.extend(_flash_attention(ctx_sig, [r, routes[idx + 1]]))
            prev_tag = (routes[idx + 1].get("name") or "").lower()
            idx += 2
            continue
        if (
            idx + 1 < n_r
            and "gemm_" in nm_lo
            and "devdstelementwiseadd" in (routes[idx + 1].get("name") or "").lower()
        ):
            m_est, n_est, k_est = _infer_blas_fallback_dims(
                ctx_sig, r, nm_lo, is_splitk=True, prev_kind_or_name=prev_tag
            )
            synth_sig = {
                "op": "aten::mm.out",
                "input_dims": [[m_est, k_est], [k_est, n_est], [m_est, n_est]],
                "input_types": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16"],
                "input_strides": [[k_est, 1], [1, k_est], [n_est, 1]],
                "concrete_inputs": ["", "", ""],
            }
            parts.extend(_gemm_launches(synth_sig, [r, routes[idx + 1]], "mm"))
            prev_tag = nm_lo
            idx += 2
            continue
        if "gemm_" in nm_lo or "gemvt" in nm_lo or "gemvn" in nm_lo:
            m_est, n_est, k_est = _infer_blas_fallback_dims(
                ctx_sig, r, nm_lo, is_splitk=False, prev_kind_or_name=prev_tag
            )
            synth_sig = {
                "op": "aten::mm.out",
                "input_dims": [[m_est, k_est], [k_est, n_est], [m_est, n_est]],
                "input_types": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16"],
                "input_strides": [[k_est, 1], [1, k_est], [n_est, 1]],
                "concrete_inputs": ["", "", ""],
            }
            parts.append(_gemm(synth_sig, [r], "mm"))
            prev_tag = nm_lo
            idx += 1
            continue
        parts.append(_runtime_custom_activity(ctx_sig, r))
        prev_tag = r_tag
        idx += 1
    return parts


def _build(sig: Dict[str, Any], routes: Sequence[Dict[str, Any]]) -> List[Tuple[KernelSpec, Dict[str, Any]]]:
    op_full = sig.get("op") or ""
    base = op_full.split("::")[-1].split(".")[0]
    if not routes:
        raise Unmapped("No directly owned GPU activity; descendants or host-only work are accounted separately")
    if len(routes) == 1 and routes[0]["kind"] == "gpu_memcpy":
        return [_dma(sig, routes[0])]
    if len(routes) == 1 and routes[0]["kind"] == "gpu_memset":
        return [_memset(sig, routes[0])]
    if op_full.startswith("[runtime ") or op_full == "[device activity]":
        if len(routes) == 1:
            return [_runtime_custom_activity(sig, routes[0])]
        return _runtime_graph_launch(sig, routes)
    if op_full in ("FlashAttnVarlenFunc", "vllm::unified_attention_with_output") or any(
        "flash_fwd_" in (r.get("name") or "").lower() for r in routes
    ):
        return _flash_attention(sig, routes)
    if base == "reshape_and_cache_flash" or any("reshape_and_cache_flash" in (r.get("name") or "").lower() for r in routes):
        return [_reshape_and_cache_flash(sig, routes[0])]
    if op_full.startswith("triton_") or any((r.get("name") or "").lower().startswith("triton_") for r in routes):
        return [_inductor_triton(sig, r) for r in routes]
    if not sig.get("input_dims") or not sig.get("input_types") or not sig.get("input_strides"):
        raise Unmapped("Input shapes, dtypes or strides absent from ATen trace")
    if base in ("mm", "bmm", "addmm"):
        return _gemm_launches(sig, routes, base)
    if base in ("mean", "sum", "max", "min", "amax", "_softmax", "all", "argmax"):
        compute = [r for r in routes if "semaphores_reset" not in r["name"]]
        if not compute:
            raise Unmapped("No reduction compute activity in aggregate row")
        parts: List[Tuple[KernelSpec, Dict[str, Any]]] = []
        for reset in (r for r in routes if "semaphores_reset" in r["name"]):
            n = int(compute[0]["grid"][0])
            y = _tensor("semaphores", (n,), DType.INT32, strides=(1,), role="output")
            parts.append(_elementwise(sig, reset, [], y, y.shape, {}, "semaphore_reset", "reduction semaphore reset"))
        parts.extend(_reduce(sig, compute, base))
        return parts
    if base == "cumsum":
        return _cumsum(sig, routes)
    if base in (
        "mul",
        "add",
        "add_",
        "sub",
        "sub_",
        "lt",
        "gt",
        "eq",
        "ne",
        "pow",
        "silu",
        "rsqrt",
        "cos",
        "sin",
        "neg",
        "fill_",
        "zero_",
        "tril",
        "where",
        "isneginf",
        "copy_",
    ):
        return _pointwise(sig, routes, base)
    if len(routes) != 1:
        raise Unmapped("Multiple device routes cannot be assigned to one invocation from this aggregate")
    route = routes[0]
    if base in ("scatter", "scatter_"):
        return [_scatter(sig, route)]
    if base == "cat":
        return [_cat(sig, route)]
    if base == "index":
        return [_index_tensor(sig, route)]
    if base in ("index_select", "gather"):
        return [_gather(sig, route, base)]
    if base == "arange":
        start, stop, step = (_val(sig, i) for i in range(3))
        n = max(1, ceil((stop - start) / step))
        y = _tensor("output", (n,), _DTYPES[sig["input_types"][3]], strides=(1,), role="output")
        return [_elementwise(sig, route, [], y, y.shape, {"imad_u32": 2.0}, "arange", sig["op"], vector_widths=(4,))]
    if "scaled_dot_product" in base:
        raise Unmapped("Default math attention is scored via its executed QK/softmax/PV, GQA expansion and cast leaves")
    raise Unmapped(f"No physical primitive mapping for {sig['op']}")


def _relax_single_stage_dag(sp: KernelSpec, *, tile_pool: Tuple[int, ...] = (128, 512, 2048, 4096)) -> KernelSpec:
    dag = sp.candidate_dags[0]
    par_axes = [ax for ax in dag.axes if ax.role != AxisRole.REDUCTION]
    if par_axes:
        if dag.stages[0].kind == StageKind.REDUCTION_LOOP:
            tot_par = prod(ax.extent for ax in par_axes)
            if tot_par > 104:
                target_ax = par_axes[-1]
                ext = target_ax.extent
                max_safe_rt = max(1, min(ext, 4, tot_par // 104))
                target_ax.tile_candidates = tuple(sorted({1, *target_ax.tile_candidates, max_safe_rt}))
        else:
            target_ax = par_axes[-1]
            ext = target_ax.extent
            target_ax.tile_candidates = tuple(
                sorted({max(1, min(ext, t)) for t in (*target_ax.tile_candidates, *tile_pool)})
            )
            tot_outer = prod(ax.extent for ax in par_axes[:-1])
            if tot_outer > 104:
                for ax in par_axes[:-1]:
                    if ax.extent > 1:
                        ax.tile_candidates = tuple(sorted({1, *ax.tile_candidates, min(ax.extent, 4)}))
    dag.block_threads_candidates = tuple(sorted({256, *dag.block_threads_candidates}))
    return sp


_FLASH_TRAITS_RE = re.compile(r"(flash_fwd_kernel_traits<\s*\d+\s*,\s*)(\d+)(\s*,\s*)(\d+)", re.I)


def _build_optimal_plans(sig: Dict[str, Any], routes: Sequence[Dict[str, Any]]) -> List[List[KernelSpec]]:
    """构造不受框架次优派发约束的同数学语义硬件寻优候选执行计划集。"""
    op_full = sig.get("op") or ""
    base = op_full.split("::")[-1].split(".")[0]
    if len(routes) == 1 and routes[0].get("kind") == "gpu_memcpy":
        r0 = dict(routes[0])
        nm_lo = (r0.get("name") or "").lower()
        if "pageable" in nm_lo:
            r0["name"] = nm_lo.replace("pageable", "pinned")
        sp_dma, _ = _dma(sig, r0)
        return [[sp_dma]]

    dummy_route = {"kind": "kernel", "name": "optimal_search", "grid": [104, 1, 1], "block": [256, 1, 1], "bytes": None}

    if op_full in ("FlashAttnVarlenFunc", "vllm::unified_attention_with_output") or any(
        "flash_fwd_" in (r.get("name") or "").lower() for r in routes
    ):
        if not routes:
            return []
        (
            hq_fa,
            _hkv_fa,
            dh_fa,
            _bm_fa,
            _bn_fa,
            _nw_fa,
            _dt_fa,
            ql_f,
            kvl_f,
            split_r_fa,
            comb_r_fa,
            _m_tr_fa,
        ) = _infer_flash_attention_dims_and_lengths(sig, routes)
        sig_f = dict(sig, vllm_q_lens=ql_f, vllm_kv_lens=kvl_f)
        main_r = dict(split_r_fa)
        comb_r = dict(comb_r_fa) if comb_r_fa is not None else None
        fa_plans: List[List[KernelSpec]] = []
        if comb_r is None and max(ql_f) > 16:
            orig_nm = main_r.get("name") or f"flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<{dh_fa}, 128, 64, 4>>"
            for bm, bn in ((64, 32), (64, 64), (128, 32), (128, 64)):
                cand_nm, n_sub = _FLASH_TRAITS_RE.subn(lambda m: f"{m[1]}{bm}{m[3]}{bn}", orig_nm)
                if not n_sub:
                    cand_nm = f"flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<{dh_fa}, {bm}, {bn}, 4>>"
                sp_list = [sp for sp, _ in _flash_attention(sig_f, [dict(main_r, name=cand_nm)])]
                fa_plans.append(sp_list)
            return fa_plans
        if max(ql_f) <= 16 or comb_r is not None:
            b_dec = max(1, len(ql_f))
            max_kv_dec = max(kvl_f)
            base_grid = list(main_r.get("grid") or [1, b_dec * 8, 1])
            while len(base_grid) < 3:
                base_grid.append(1)
            obs_splits = max(1, int(base_grid[2]))
            split_pool = sorted({1, 2, 4, 8, 16, 32, 64, obs_splits})
            max_safe_c_ctas = max(4, min(104, (b_dec * hq_fa * dh_fa) // 16))
            obs_c_ctas = _blocks(comb_r) if comb_r is not None else max(4, 4 * b_dec)
            comb_ctas_pool = sorted(
                {
                    min(max_safe_c_ctas, obs_c_ctas),
                    min(max_safe_c_ctas, max(4, 4 * b_dec)),
                    min(max_safe_c_ctas, max(32, 32 * b_dec)),
                    max_safe_c_ctas,
                }
            )
            for sp_cnt in split_pool:
                if sp_cnt > max_kv_dec:
                    continue
                g_cand = list(base_grid)
                g_cand[2] = sp_cnt
                r_s1 = dict(main_r, grid=g_cand)
                if sp_cnt == 1:
                    fa_plans.append([sp for sp, _ in _flash_attention(sig_f, [r_s1])])
                else:
                    c_base = comb_r if comb_r is not None else {"kind": "kernel", "name": "flash_fwd_splitkv_combine_kernel", "grid": [obs_c_ctas, 1, 1], "block": [256, 1, 1]}
                    for c_cta in comb_ctas_pool:
                        r_s2 = dict(c_base, grid=[c_cta, 1, 1])
                        fa_plans.append([sp for sp, _ in _flash_attention(sig_f, [r_s1, r_s2])])
            return fa_plans

    if base == "reshape_and_cache_flash" or any("reshape_and_cache_flash" in (r.get("name") or "").lower() for r in routes):
        r_ref = dict(routes[0]) if routes else dummy_route
        sp_kv16, _ = _reshape_and_cache_flash(sig, r_ref, vector_widths_override=(16,))
        return [[sp_kv16]]

    if op_full.startswith("triton_") or any((r.get("name") or "").lower().startswith("triton_") for r in routes):
        r_tr = dict(routes[0]) if routes else dummy_route
        sp_tr, _ = _inductor_triton(sig, r_tr)
        sp_tr_opt = _relax_single_stage_dag(sp_tr)
        return [[sp_tr_opt]]

    if not sig.get("input_dims") or not sig.get("input_types") or not sig.get("input_strides"):
        return []

    if base in ("mm", "bmm", "addmm"):
        offset = int(base == "addmm")
        a = _operand(sig, offset, "A", matrix=True)
        b = _operand(sig, offset + 1, "B", role="weight", matrix=True)
        a_shape, b_shape = a.shape, b.shape
        if a_shape[:-2] != b_shape[:-2] or a_shape[-1] != b_shape[-2] or len(a_shape) not in (2, 3):
            return []
        batch = prod(a_shape[:-2])
        m, n, k = a_shape[-2], b_shape[-1], a_shape[-1]
        is_tf32 = any("tf32gemm" in (r.get("name") or "").lower() for r in routes)
        mul = DType.TF32 if is_tf32 else a.dtype
        output_shape = (*a_shape[:-2], m, n)
        out = _tensor("C", output_shape, a.dtype, strides=_row_contiguous_strides(output_shape), role="output")
        mats = [a, b, out]
        bn = ("B",) if len(a_shape) == 3 else ()
        a_elem_b = max(1, int(round(a.dtype.bytes_exact)))
        best_vw = min(16, max(a_elem_b, min(a.alignment_bytes, b.alignment_bytes)))

        def _make_bias_ops_and_mats(is_simt: bool) -> Tuple[List[TensorContract], List[TensorAccessSpec], Dict[str, float]]:
            m_list = list(mats)
            accs = [
                _access(a, "read", (*bn, "M", "K"), can_stage_in_smem=not is_simt),
                _access(b, "read", (*bn, "K", "N"), can_stage_in_smem=not is_simt),
                _access(out, "write", (*bn, "M", "N")),
            ]
            op_d: Dict[str, float] = {"vfma_f32" if is_simt else "mma_auto": 2.0}
            if offset:
                c = _operand(sig, 0, "bias")
                if _val(sig, 3) != 0:
                    m_list.append(c)
                    accs.append(_access(c, "read", _project(output_shape, c.shape, sig["input_strides"][0], (*bn, "M", "N"))))
                    op_d["valu_f32"] = 1.0 / max(1, k)
                if _val(sig, 4) != 1:
                    op_d["valu_f32"] = op_d.get("valu_f32", 0.0) + 1.0 / max(1, k)
            return m_list, accs, op_d

        plans: List[List[KernelSpec]] = []
        m_mats, m_accs, m_ops = _make_bias_ops_and_mats(False)
        m_pool = (64, 128, 256) if m >= 64 else (16, 32, 64)
        n_pool = (64, 128, 256) if n >= 64 else (32, 64)
        k_pool = (32, 64, 128) if m < 64 else (32, 64)
        m_axes = ([_axis("B", batch, 1, AxisRole.BATCH)] if bn else []) + [
            AxisSpec("M", max(1, m), AxisRole.PARALLEL, tuple(sorted({max(1, min(m, t)) for t in m_pool}))),
            AxisSpec("N", max(1, n), AxisRole.PARALLEL, tuple(sorted({max(1, min(n, t)) for t in n_pool}))),
            AxisSpec("K", max(1, k), AxisRole.REDUCTION, tuple(sorted({max(1, min(k, t)) for t in k_pool}))),
        ]
        sk_cands = (1, 4) if (batch == 1 and ceil(m / 64) * ceil(n / 64) < 104 and k >= 1024) else (1,)
        red_cands = (
            (ReductionPolicy.WAVE_SHUFFLE, ReductionPolicy.SPLIT_K_DETERMINISTIC)
            if len(sk_cands) > 1
            else (ReductionPolicy.WAVE_SHUFFLE,)
        )
        pipe_cands = (1, 2, 4)
        grp_cands = (1, 8) if (m >= 64 and n >= 64) else (1,)
        st_mma = StageNode(
            stage_id="contraction",
            name="optimal matrix-core GEMM",
            kind=StageKind.MMA_LOOP,
            active_axes=(*bn, "M", "N", "K"),
            op_counts=StageOpCounts(m_ops),
            accesses=m_accs,
            reduction_axes=("K",),
        )
        sp_mma, _ = _spec(
            sig,
            "gemm",
            "optimal matrix-core GEMM",
            m_mats,
            m_axes,
            st_mma,
            {},
            dummy_route,
            mul=mul,
            vector_widths=(best_vw,),
            movement_candidates=(MovementEngine.LDG_STS, MovementEngine.BSM_DIRECT),
            pipeline_stages_candidates=pipe_cands,
            group_m_candidates=grp_cands,
            swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
            wait_policy_candidates=(WaitPolicy.DEFERRED,),
            reduction_candidates=red_cands,
            split_k_candidates=sk_cands,
        )
        sp_mma.candidate_dags[0].block_threads_candidates = (128, 256)
        plans.append([sp_mma])

        if batch == 1 and m == 1:
            v_mats, v_accs, v_ops = _make_bias_ops_and_mats(True)
            v_axes = [
                AxisSpec("M", 1, AxisRole.PARALLEL, (1,)),
                AxisSpec("N", max(1, n), AxisRole.PARALLEL, tuple(sorted({max(1, min(n, t)) for t in (2, 8, 16, 32, 64)}))),
                AxisSpec("K", max(1, k), AxisRole.REDUCTION, tuple(sorted({max(1, min(k, t)) for t in (64, 256, 512)}))),
            ]
            st_gemv = StageNode(
                stage_id="contraction",
                name="optimal vector GEMV",
                kind=StageKind.REDUCTION_LOOP,
                active_axes=("M", "N", "K"),
                op_counts=StageOpCounts(v_ops),
                accesses=v_accs,
                reduction_axes=("K",),
            )
            sp_gemv, _ = _spec(
                sig,
                "gemv",
                "optimal vector GEMV",
                v_mats,
                v_axes,
                st_gemv,
                {},
                dummy_route,
                mul=mul,
                vector_widths=(best_vw,),
            )
            sp_gemv.candidate_dags[0].block_threads_candidates = (64, 128, 256)
            plans.append([sp_gemv])
        return plans

    if base in ("mean", "sum", "max", "min", "amax", "_softmax", "all", "argmax"):
        x = _operand(sig, 0, "input")
        conc = sig.get("concrete_inputs") or ()
        if len(conc) > 1 and str(conc[1]) != "":
            dim = _val(sig, 1)
            dims = tuple((d % max(1, len(x.shape))) for d in (dim if isinstance(dim, list) else [dim]))
        else:
            dims = tuple(range(len(x.shape)))
        cols = max(1, prod(x.shape[i] for i in dims))
        reduced_shape = tuple(s for i, s in enumerate(x.shape) if i not in dims)
        rows = max(1, prod(reduced_shape))
        softmax = base == "_softmax"
        keepdim = (not softmax) and len(conc) > 2 and bool(_val(sig, 2))
        outshape = (
            x.shape
            if softmax
            else (tuple(1 if i in dims else s for i, s in enumerate(x.shape)) if keepdim else reduced_shape)
        )
        dt = {"all": DType.UINT8, "argmax": DType.INT64}.get(base, x.dtype)
        y = _tensor("output", outshape, dt, strides=_row_contiguous_strides(outshape), role="output")
        elem_b = max(1, int(round(x.dtype.bytes_exact)))
        vw_opt = (max(elem_b, min(16, x.alignment_bytes)),)
        red_unit = "valu_f32" if x.dtype.is_floating else "ialu_u32"
        base_ops: Dict[str, float] = dict(
            {
                "mean": {"valu_f32": 1.0 + 1.0 / cols},
                "sum": {red_unit: 1.0},
                "max": {red_unit: 1.0},
                "min": {red_unit: 1.0},
                "amax": {red_unit: 1.0},
                "_softmax": {"sfu_exp2": 1.0, "valu_f32": 4.0, "sfu_rcp": 1.0 / cols},
                "all": {"ialu_u32": 2.0},
                "argmax": {"valu_f32": 1.0, "ialu_u32": 2.0},
            }[base]
        )
        if softmax and cols <= 4096:
            active_cu_ws = min(rows, 104 * 8) * cols * x.dtype.bytes_exact
            l2_pass_hit = 0.25 * min(1.0, ((8388608.0 * 0.85) / max(1.0, active_cu_ws)) ** 2)
            x_read_bpp: Optional[float] = x.dtype.bytes_exact * (3.0 - 2.0 * l2_pass_hit)
        else:
            x_read_bpp = None

        st_red = StageNode(
            stage_id=base,
            name=sig["op"],
            kind=StageKind.REDUCTION_LOOP,
            active_axes=("R", "C"),
            op_counts=StageOpCounts(base_ops),
            accesses=[
                _access(x, "read", ("R", "C"), bytes_per_point=x_read_bpp),
                _access(y, "write", ("R", "C") if softmax else ("R",)),
            ],
            reduction_axes=("C",),
        )
        axes_single = [
            AxisSpec("R", rows, AxisRole.PARALLEL, tuple(sorted({max(1, min(rows, t)) for t in (1, 4, 8)}))),
            AxisSpec("C", cols, AxisRole.REDUCTION, (min(cols, 256),)),
        ]
        sp_single, _ = _spec(
            sig,
            "softmax" if softmax else "reduction",
            sig["op"],
            [x, y],
            axes_single,
            st_red,
            {},
            dummy_route,
            vector_widths=vw_opt,
        )
        sp_single.candidate_dags[0].block_threads_candidates = (256, 512)
        red_plans: List[List[KernelSpec]] = [[sp_single]]

        if not softmax and cols >= 1024 and rows < 208:
            sk_cands = tuple(sk for sk in (8, 16, 32, 64) if sk <= max(8, cols // 256)) or (4,)
            sem_y = _tensor("semaphores", (rows,), DType.INT32, strides=(1,), role="output")
            sp_reset, _ = _elementwise(
                sig,
                {"kind": "kernel", "name": "semaphores_reset", "grid": [max(1, ceil(rows / 128)), 1, 1], "block": [128, 1, 1]},
                [],
                sem_y,
                sem_y.shape,
                {},
                "semaphore_reset",
                "reduction semaphore reset",
            )
            axes_sk = [
                AxisSpec("R", rows, AxisRole.PARALLEL, tuple(sorted({max(1, min(rows, t)) for t in (1, 2)}))),
                AxisSpec("C", cols, AxisRole.REDUCTION, (min(cols, 256),)),
            ]
            sp_sk, _ = _spec(
                sig,
                "reduction",
                sig["op"],
                [x, y],
                axes_sk,
                st_red,
                {},
                dummy_route,
                vector_widths=vw_opt,
                reduction_candidates=(ReductionPolicy.SPLIT_K_DETERMINISTIC,),
                split_k_candidates=sk_cands,
            )
            sp_sk.candidate_dags[0].block_threads_candidates = (256,)
            red_plans.append([sp_reset, sp_sk])
        return red_plans

    if base in (
        "mul",
        "add",
        "add_",
        "sub",
        "sub_",
        "lt",
        "gt",
        "eq",
        "ne",
        "pow",
        "silu",
        "rsqrt",
        "cos",
        "sin",
        "neg",
        "fill_",
        "zero_",
        "tril",
        "where",
        "isneginf",
        "copy_",
    ):
        synth_name = (
            "triu_tril_kernel"
            if base == "tril"
            else ("unrolled_elementwise_kernel_copy_cast" if base == "copy_" else "vectorized_elementwise_kernel")
        )
        synth_route = {"kind": "kernel", "name": synth_name, "grid": [416, 1, 1], "block": [256, 1, 1], "bytes": None}
        pw_parts = _pointwise(sig, [synth_route], base)
        return [[_relax_single_stage_dag(sp) for sp, _ in pw_parts]]

    if base == "cat":
        synth_cat = {"kind": "kernel", "name": "CatArrayBatchedCopy_aligned16", "grid": [416, 1, 1], "block": [256, 1, 1]}
        sp_cat, _ = _cat(sig, synth_cat)
        return [[_relax_single_stage_dag(sp_cat)]]

    if base in ("index_select", "gather"):
        sp_gat, _ = _gather(sig, dummy_route, base)
        return [[_relax_single_stage_dag(sp_gat)]]

    if base in ("scatter", "scatter_"):
        sp_sc, _ = _scatter(sig, dummy_route)
        return [[_relax_single_stage_dag(sp_sc)]]

    if base == "arange":
        start, stop, step = (_val(sig, i) for i in range(3))
        n = max(1, ceil((stop - start) / step))
        y = _tensor("output", (n,), _DTYPES[sig["input_types"][3]], strides=(1,), role="output")
        sp_ar, _ = _elementwise(sig, dummy_route, [], y, y.shape, {"imad_u32": 2.0}, "arange", sig["op"], vector_widths=(16, 4))
        return [[_relax_single_stage_dag(sp_ar)]]

    return []


class QwenInferenceModel:
    """严格无耗时真值输入的 LLM 逐调用设备耗时与请求级主机-设备时间线预测器。"""

    def __init__(self, profile_path: Optional[str] = None) -> None:
        path = profile_path or str(Path(__file__).resolve().parents[2] / "profiles/c550_measured_profile.json")
        self.profile = HardwareProfile.load_json(str(path))
        self.timeline_config = HostDeviceTimelineConfig.from_profile(self.profile)
        self._opt_spec_cache: Dict[str, Optional[Tuple[float, float, str]]] = {}
        self._obs_spec_cache: Dict[str, Tuple[float, Any, float, str]] = {}

    def predict(
        self,
        signature: Dict[str, Any],
        *,
        component: str = "",
        activities: Sequence[Dict[str, Any]] = (),
        output_strides: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        del component
        sig = {
            k: signature.get(k)
            for k in (
                "op",
                "input_dims",
                "input_types",
                "input_strides",
                "concrete_inputs",
                "tensor_list_inputs",
                "vllm_q_lens",
                "vllm_kv_lens",
                "slot_contract",
                "slot_source_sha256",
                "max_num_tokens",
                "model_vocab_size",
                "model_hidden_size",
                "model_intermediate_size",
                "model_num_q_heads",
                "model_num_kv_heads",
                "model_head_dim",
                "device_collective",
                "tp_size",
                "world_size",
                "physical_tokens",
                "is_graph",
                "protocol",
            )
            if k in signature or k in ("op", "input_dims", "input_types", "input_strides", "concrete_inputs", "tensor_list_inputs")
        }
        if output_strides is not None:
            sig["output_strides"] = [int(s) for s in output_strides]
        routes = [
            {
                k: r.get(k)
                for k in ("kind", "name", "grid", "block", "bytes", "device_collective",
                          "registers_per_thread", "shared_memory_bytes")
                if k in r or k in ("kind", "name", "grid", "block", "bytes")
            }
            for r in activities
        ]
        return self._predict(json.dumps([sig, routes], separators=(",", ":")))

    def predict_step_timeline(
        self,
        events: Sequence[HostDeviceKernelEvent],
        *,
        trailing_metadata_calls: int = 0,
        is_prefill_first_step: bool = False,
    ) -> TimelineStepResult:
        """按真实有序设备事件序列评估单步主机-设备生产者-消费者端到端耗时。"""
        return simulate_ordered_stream_timeline(
            events,
            self.timeline_config,
            trailing_metadata_calls=trailing_metadata_calls,
            is_prefill_first_step=is_prefill_first_step,
        )

    def predict_grouped_step_timeline(
        self,
        kernel_body_groups: Sequence[Tuple[int, float]],
        *,
        total_aten_calls: int,
        is_prefill_first_step: bool = False,
    ) -> TimelineStepResult:
        """基于路由聚合计数与总 ATen 调用数评估单步主机-设备时间线耗时。"""
        return simulate_grouped_step_timeline(
            kernel_body_groups=kernel_body_groups,
            total_aten_calls=total_aten_calls,
            config=self.timeline_config,
            is_prefill_first_step=is_prefill_first_step,
        )

    @staticmethod
    def _extra_merge_launch(dag: AlgorithmicDAG, split_k: int) -> int:
        return int(split_k > 1 and dag.stages[0].kind != StageKind.REDUCTION_LOOP)

    def _eval_optimal_single_spec(self, sp_o: KernelSpec) -> Optional[Tuple[float, float, str]]:
        sp_key = json.dumps(sp_o.to_dict(), separators=(",", ":"))
        if sp_key in self._opt_spec_cache:
            return self._opt_spec_cache[sp_key]
        dag_o = sp_o.candidate_dags[0]
        cands = generate_candidate_strategies(spec=sp_o, max_candidates_per_dag=64)
        best_dur: Optional[float] = None
        best_sigma = None
        for sigma in cands:
            ok, _, _, occ = check_constraints_and_occupancy(
                spec=sp_o,
                dag=dag_o,
                strategy=sigma,
                profile=self.profile,
            )
            if not ok or occ is None:
                continue
            dur_c, _, _ = evaluate_strategy_cost(
                sp_o, dag_o, sigma, occ, self.profile, force_unfused_stages=True
            )
            if best_dur is None or dur_c < best_dur:
                best_dur = dur_c
                best_sigma = sigma
        if best_dur is None or best_sigma is None:
            self._opt_spec_cache[sp_key] = None
            return None
        # Split-K 额外合并核启动与传输开销已包含在 dur_c (traffic.split_merge_us) 中，
        # 仅扣除主调用单次启动开销，保持单核与多核候选总设备耗时排序口径一致
        nl_o = int(dag_o.stages[0].kind != StageKind.DMA_COPY)
        launch_o = self.profile.quota.launch_overhead_device_us * nl_o
        out_val = (best_dur, launch_o, best_sigma.short_summary())
        self._opt_spec_cache[sp_key] = out_val
        return out_val

    def _eval_observed_single_spec(self, sp: KernelSpec) -> Tuple[float, Any, float, str]:
        # This entry prices the kernel grid in the activity. Only the separate
        # optimal search may replace the framework's work ownership and grid.
        sp = replace(sp, tags={**sp.tags, "fixed_framework_dispatch": True})
        sp_key = json.dumps(sp.to_dict(), separators=(",", ":"))
        if sp_key in self._obs_spec_cache:
            return self._obs_spec_cache[sp_key]
        dag = sp.candidate_dags[0]
        cands = generate_candidate_strategies(spec=sp, max_candidates_per_dag=240)
        best_sel: Optional[float] = None
        best_sigma = None
        best_occ = None
        for sigma in cands:
            ok, _, _, occ = check_constraints_and_occupancy(
                spec=sp,
                dag=dag,
                strategy=sigma,
                profile=self.profile,
                compiled_resources=sp.tags.get("compiled_resources"),
            )
            if not ok or occ is None:
                continue
            sel_us, _, _ = evaluate_strategy_cost(sp, dag, sigma, occ, self.profile)
            if best_sel is None or sel_us < best_sel:
                best_sel = sel_us
                best_sigma = sigma
                best_occ = occ
        if best_sigma is None or best_occ is None:
            raise ValueError(f"All candidates pruned for {sp.op_id}")
        dur_m, _, brks_m = evaluate_strategy_cost(
            sp, dag, best_sigma, best_occ, self.profile, force_unfused_stages=True
        )
        nlaunch_m = int(dag.stages[0].kind != StageKind.DMA_COPY)
        pl_m = self.profile.quota.launch_overhead_device_us * nlaunch_m
        out_obs = (dur_m, brks_m, pl_m, best_sigma.short_summary())
        self._obs_spec_cache[sp_key] = out_obs
        return out_obs

    def _predict_slot_mapping(self, sig: Dict[str, Any], route: Dict[str, Any]) -> Dict[str, Any]:
        """原生建模 vLLM _compute_slot_mapping_kernel（支持显式 slot_contract 或从 vllm_q_lens + grid 自动推断）。"""
        ctrl = sig.get("slot_contract")
        grid = route.get("grid") or [2, 1, 1]
        g_x = max(1, int(grid[0]))
        threads = max(64, int(prod(route.get("block") or (256,))))
        raw_ql = [max(1, int(x)) for x in (sig.get("vllm_q_lens") or [])]

        if ctrl is not None:
            valid = int(ctrl["num_tokens"])
            total = int(ctrl["max_num_tokens"])
            kv_block = max(1, int(ctrl.get("block_size", 16)))
            chunk = max(64, int(ctrl.get("BLOCK_SIZE", 1024)))
            cp_ws = int(ctrl.get("TOTAL_CP_WORLD_SIZE", 1))
            if valid <= 0 or total < valid or g_x < 2 or cp_ws != 1:
                return self._unmapped("slot_contract control arguments are invalid or unsupported CP world size")
            if raw_ql:
                qlens = raw_ql
                if sum(qlens) > valid or len(qlens) + 1 != g_x:
                    return self._unmapped("slot_contract control arguments do not match scheduled q_lens or grid.x")
            else:
                n_reqs = g_x - 1
                if valid < n_reqs:
                    return self._unmapped("slot_contract num_tokens smaller than active request CTAs")
                q_base, q_rem = divmod(valid, n_reqs)
                qlens = [q_base + (1 if i < q_rem else 0) for i in range(n_reqs)]
        else:
            if raw_ql:
                qlens = raw_ql[: max(1, g_x - 1)] if (g_x >= 2 and len(raw_ql) > g_x - 1) else raw_ql
            else:
                qlens = [1] * (max(1, g_x - 1) if g_x >= 2 else 1)
            valid = max(1, sum(qlens))
            has_pad_cta = g_x >= len(qlens) + 1
            default_max_tok = max(valid, int(sig.get("max_num_tokens") or (8192 if has_pad_cta else valid)))
            total = default_max_tok if has_pad_cta else valid
            kv_block = 16
            chunk = 1024

        def _eval_plan(tot_toks: int, tile: int, distributed: bool, thr: int) -> Dict[str, Any]:
            branches = [("map", cnt, ln) for ln, cnt in Counter(qlens).items()]
            if tot_toks > valid:
                branches.append(("pad", 1, tot_toks - valid))
            branches_out: List[Tuple[Dict[str, Any], Dict[str, Any], str]] = []
            for b_nm, num_p, ln_p in branches:
                sp_b, geom_b = _slot_branch_spec(sig, thr, b_nm, num_p, ln_p, tile, kv_block, distributed)
                dur_b, brks_b, launch_b, desc_b = self._eval_observed_single_spec(sp_b)
                cold_header_us = (
                    8.0 * self.profile.memory.hbm_zero_load_latency_ns * 1e-3
                    if (b_nm == "map" and num_p * ln_p > 64)
                    else 0.0
                )
                for st_b in brks_b:
                    f_dict = asdict(st_b)
                    f_dict["branch_device_body_us"] = max(0.1, dur_b - launch_b + cold_header_us)
                    branches_out.append((f_dict, geom_b, desc_b))
            hbm_floor = sum(x[0]["hbm_bytes"] for x in branches_out) / (
                self.profile.memory.hbm_peak_bw_1r1w_vec4_gbs * 1000.0
            )
            body_p = max(hbm_floor, *(x[0]["branch_device_body_us"] for x in branches_out))
            return dict(
                device=round(body_p, 3),
                desc=" || ".join(x[2] for x in branches_out),
                stages=[x[0] for x in branches_out],
                geom=[x[1] for x in branches_out],
            )

        curr = _eval_plan(total, chunk, False, threads)
        if max(qlens) > 16:
            opt_padded = valid
        else:
            bucket_w = max(8, 1 << (max(1, valid) - 1).bit_length())
            opt_padded = min(total, max(valid, bucket_w))
        cand_plans = [curr] + [
            _eval_plan(opt_padded, tl, True, th)
            for tl in (128, 256, 512, 1024)
            for th in (128, 256)
        ]
        best = min(cand_plans, key=lambda r: r["device"])
        launch_u = round(self.profile.quota.launch_overhead_device_us, 3)
        body_u = curr["device"]
        opt_body_u = min(body_u, best["device"])
        subopt_x = round(body_u / max(0.1, opt_body_u), 2)
        meta_out: Dict[str, Any] = dict(
            num_tokens=valid,
            max_num_tokens=total,
            opt_padded_tokens=opt_padded,
            q_lens=qlens,
            kv_block=kv_block,
            captured_block_size=chunk,
            grid=grid,
            block=route.get("block"),
            branches=curr["geom"],
        )
        if sig.get("slot_source_sha256"):
            meta_out["source_sha256"] = sig["slot_source_sha256"]
        return dict(
            status="modeled",
            family="slot_mapping",
            predicted_us=round(body_u + launch_u, 3),
            stream_total_us=round(body_u + launch_u, 3),
            device_body_us=body_u,
            optimal_body_us=opt_body_u,
            optimal_strategy=best["desc"] if opt_body_u < body_u - 1e-6 else curr["desc"],
            dispatch_suboptimality_x=subopt_x,
            sub_kernel_body_us=[body_u],
            launch_us=launch_u,
            engine_launch_sync_us=launch_u,
            stock_unfused_us=round(body_u + launch_u, 3),
            stock_unfused_stages=[s["stage_id"] for s in curr["stages"]],
            stock_unfused_body_us=body_u,
            stock_unfused_launch_us=launch_u,
            stock_unfused_floor_us=0.0,
            stages=curr["stages"],
            optimal_stages=best["stages"],
            geometry=meta_out,
            optimal_geometry=best["geom"],
            pathway="paged KV slot mapping",
            strategies=[curr["desc"]],
            reason=None,
        )

    @lru_cache(maxsize=8192)
    def _predict_optimal(self, opt_key: str) -> Optional[Tuple[float, float, str]]:
        sig, opt_routes = json.loads(opt_key)
        try:
            plans = _build_optimal_plans(sig, opt_routes)
        except (Unmapped, ValueError, IndexError, TypeError, KeyError):
            return None
        if not plans:
            return None
        best_total: Optional[float] = None
        best_launch = 0.0
        best_summary = ""
        for plan in plans:
            plan_total = 0.0
            plan_launch = 0.0
            plan_strats: List[str] = []
            valid_plan = True
            for sp_o in plan:
                res_o = self._eval_optimal_single_spec(sp_o)
                if res_o is None:
                    valid_plan = False
                    break
                dur_o, launch_o, summary_o = res_o
                plan_launch += launch_o
                plan_total += dur_o
                plan_strats.append(summary_o)
            if not valid_plan:
                continue
            # 候选计划严格按包含全部子核启动开销在内的总耗时 plan_total 排序，防止多核方案白省启动开销
            if best_total is None or plan_total < best_total:
                best_total = plan_total
                best_launch = plan_launch
                best_summary = " + ".join(plan_strats)
        if best_total is None:
            return None
        return (best_total, best_launch, best_summary)

    def _predict_collective(self, sig: Dict[str, Any], route: Dict[str, Any]) -> Dict[str, Any]:
        """双口径评估集合通信调用：device_body_us 返回纯设备核耗时，predicted_us/stream_total_us 返回独立事件包络耗时。"""
        prim, op_tag, world, raw_bytes, payload_bytes, proto = _parse_collective_contract(sig, route)
        if proto == "auto" and not route.get("name"):
            message = sig.get("device_collective") or {}
            dtype = message.get("dtype") or next(iter(sig.get("input_types") or []), "")
            # Shape-only calls target the calibrated node. Honor a different
            # physical fabric when the collective contract supplies one.
            proto = calibrated_mccl_protocol(
                self.profile, op_tag, world, raw_bytes, str(dtype), link=message.get("link", "metaxlink"),
                physical_topology=message.get("physical_topology", "fully_connected"),
                mccl_package_version=message.get("mccl_package_version"),
                reduction=message.get("reduction") or sig.get("reduction") or "sum",
            )
        st_comm = StageNode(
            stage_id="mccl_collective",
            name=f"mccl_{op_tag}_tp{world}",
            kind=StageKind.COLLECTIVE_COMM,
            active_axes=(),
            comm_primitive=prim,
            comm_world_size=world,
            comm_Payload_bytes=float(payload_bytes),
        )
        event_us = round(
            estimate_comm_stage_us(st_comm, float(payload_bytes), self.profile, execution_scope="standalone_event"),
            3,
        )
        body_us = round(
            estimate_comm_stage_us(
                st_comm,
                float(payload_bytes),
                self.profile,
                execution_scope="device_kernel",
                protocol=proto,
            ),
            3,
        )
        launch_u = round(max(0.0, event_us - body_us), 3)

        ic = self.profile.interconnect
        if prim == "allreduce" and world == 2 and payload_bytes <= 262144:
            oneshot_dev_us = max(
                1.0,
                (ic.p2p_min_latency_us - self.profile.quota.standalone_event_envelope_us)
                + 0.5 * self.profile.quota.launch_overhead_graph_us
                + (float(payload_bytes) / (max(1.0, ic.p2p_uni_bw_gbs) * 1e9)) * 1e6,
            )
            opt_body_us = round(min(body_us, oneshot_dev_us), 3)
            opt_strat = (
                "custom_p2p_oneshot_allreduce"
                if opt_body_us < body_us - 0.05
                else f"MCCL {op_tag} ({proto})"
            )
        else:
            opt_body_us = body_us
            opt_strat = f"MCCL {op_tag} ({proto})"

        subopt_x = round(body_us / max(0.1, opt_body_us), 2)
        fam_map = {
            "allreduce": "MCCL AllReduce",
            "allgather": "MCCL AllGather",
            "reducescatter": "MCCL ReduceScatter",
        }
        st_dict = dict(
            stage_id="mccl_collective",
            stage_name=f"mccl_{op_tag}_tp{world}",
            hbm_bytes=float(payload_bytes),
            l2_bytes=0.0,
            smem_bytes=0.0,
            spill_bytes=0.0,
            effective_hbm_bw_gbs=round(float(payload_bytes) / max(1e-3, body_us) / 1000.0, 2),
            l2_hit_ratio=0.0,
            mem_net_us=0.0,
            comp_net_us=0.0,
            atomic_net_us=0.0,
            comm_net_us=body_us,
            spill_penalty_us=0.0,
            pipe_fill_drain_us=0.0,
            launch_sync_us=launch_u,
            stage_total_us=event_us,
            arithmetic_intensity_flop_per_byte=0.0,
            dominant_compute_unit="mccl_metaxlink",
            logical_flops=0.0,
        )
        geom = dict(
            op=op_tag,
            world_size=world,
            raw_bytes=raw_bytes,
            payload_bytes=payload_bytes,
            protocol=proto,
            grid=route.get("grid"),
            block=route.get("block"),
        )
        return dict(
            status="modeled",
            family=fam_map.get(prim, f"mccl_{op_tag}"),
            predicted_us=event_us,
            stream_total_us=event_us,
            device_body_us=body_us,
            optimal_body_us=opt_body_us,
            optimal_strategy=opt_strat,
            dispatch_suboptimality_x=subopt_x,
            sub_kernel_body_us=[body_us],
            launch_us=launch_u,
            engine_launch_sync_us=launch_u,
            stock_unfused_us=event_us,
            stock_unfused_stages=["mccl_collective"],
            stock_unfused_body_us=body_us,
            stock_unfused_launch_us=launch_u,
            stock_unfused_floor_us=0.0,
            stages=[st_dict],
            geometry=geom,
            pathway=f"MCCL {op_tag} (TP={world}, protocol={proto})",
            strategies=[f"MCCL {op_tag} ({proto})"],
            reason=None,
        )

    @lru_cache(maxsize=8192)
    def _predict(self, key: str) -> Dict[str, Any]:
        sig, routes = json.loads(key)
        if routes and len(routes) == 1 and (
            sig.get("slot_contract") is not None
            or "_compute_slot_mapping_kernel" in (routes[0].get("name") or "")
        ):
            try:
                return self._predict_slot_mapping(sig, routes[0])
            except (Unmapped, ValueError, IndexError, TypeError, KeyError) as exc:
                return self._unmapped(str(exc))
        if _is_collective_call(sig, routes[0] if routes else {}):
            if not routes or len(routes) == 1:
                try:
                    return self._predict_collective(sig, routes[0] if routes else {})
                except (Unmapped, ValueError, IndexError, TypeError, KeyError) as exc:
                    return self._unmapped(str(exc))
        try:
            parts = _build(sig, routes)
        except (Unmapped, ValueError, IndexError, TypeError, KeyError) as exc:
            return self._unmapped(str(exc))

        geometry, pathways, stages, stock_stages, strategies = [], [], [], [], []
        part_bodies: List[float] = []
        total, launch, stock_us, stock_launch, stock_floor = 0.0, 0.0, 0.0, 0.0, 0.0
        for sp, geom in parts:
            dag = sp.candidate_dags[0]
            if dag.stages and dag.stages[0].kind == StageKind.COLLECTIVE_COMM:
                st_c0 = dag.stages[0]
                proto_c0 = str((geom or {}).get("protocol") or "auto")
                b_c0 = round(
                    estimate_comm_stage_us(
                        st_c0,
                        float(st_c0.comm_Payload_bytes),
                        self.profile,
                        execution_scope="device_kernel",
                        protocol=proto_c0,
                    ),
                    3,
                )
                l_c0 = round(self.profile.quota.launch_overhead_graph_us, 3)
                d_c0 = round(b_c0 + l_c0, 3)
                launch += l_c0
                total += d_c0
                part_bodies.append(b_c0)
                stock_us += d_c0
                stock_launch += l_c0
                stock_stages.append(st_c0.stage_id)
                stages.append(
                    dict(
                        stage_id=st_c0.stage_id,
                        stage_name=st_c0.name,
                        hbm_bytes=float(st_c0.comm_Payload_bytes),
                        l2_bytes=0.0,
                        smem_bytes=0.0,
                        spill_bytes=0.0,
                        effective_hbm_bw_gbs=round(float(st_c0.comm_Payload_bytes) / max(1e-3, b_c0) / 1000.0, 2),
                        l2_hit_ratio=0.0,
                        mem_net_us=0.0,
                        comp_net_us=0.0,
                        atomic_net_us=0.0,
                        comm_net_us=b_c0,
                        spill_penalty_us=0.0,
                        pipe_fill_drain_us=0.0,
                        launch_sync_us=l_c0,
                        stage_total_us=d_c0,
                        arithmetic_intensity_flop_per_byte=0.0,
                        dominant_compute_unit="mccl_metaxlink",
                        logical_flops=0.0,
                    )
                )
                pathways.append(dag.name)
                geometry.append(geom)
                strategies.append(f"{st_c0.name}({proto_c0})")
                continue
            try:
                duration, breakdowns, part_launch, strat_summary = self._eval_observed_single_spec(sp)
            except ValueError as exc:
                return self._unmapped(str(exc))
            if len(dag.stages) == 1 and dag.stages[0].comm_primitive in ("d2d", "h2d", "d2h"):
                dma = dag.stages[0]
                body = estimate_comm_stage_us(dma, dma.comm_Payload_bytes, self.profile,
                                              execution_scope="device_kernel")
                # Return the single-transfer Event estimate separately from the activity time.
                duration = estimate_comm_stage_us(dma, dma.comm_Payload_bytes, self.profile,
                                                  execution_scope="standalone_event")
                part_launch = duration - body
                if len(parts) > 1:
                    part_launch = self.profile.quota.launch_overhead_graph_us
                    duration = body + part_launch
                breakdowns[0].hbm_bytes = 2.0 * dma.comm_Payload_bytes
                breakdowns[0].effective_hbm_bw_gbs = round(2.0 * dma.comm_Payload_bytes / (body * 1000.0), 3) if body else 0.0
                breakdowns[0].comm_net_us = round(body, 3)
                breakdowns[0].launch_sync_us = round(part_launch, 3)
                breakdowns[0].stage_total_us = round(duration, 3)
            launch += part_launch
            total += duration
            part_bodies.append(round(max(0.05, duration - part_launch), 3))
            stock_us += duration
            stock_launch += sum(s.launch_sync_us for s in breakdowns)
            stock_floor += max(0.0, duration - sum(s.stage_total_us for s in breakdowns))
            stock_stages.extend(s.stage_id for s in breakdowns)
            stages.extend(asdict(s) for s in breakdowns)
            pathways.append(dag.name)
            geometry.append(geom)
            strategies.append(strat_summary)

        launch = round(launch, 3)
        body_us = round(max(0.1, total - launch), 3)
        is_dma_only = len(routes) == 1 and routes[0].get("kind") == "gpu_memcpy"
        op_full = sig.get("op") or ""
        base_op = op_full.split("::")[-1].split(".")[0]
        if is_dma_only:
            opt_routes_hint = routes
        elif base_op in ("mm", "bmm", "addmm") and any("tf32gemm" in (r.get("name") or "").lower() for r in routes):
            opt_routes_hint = [{"name": "tf32gemm"}]
        elif (
            op_full in ("FlashAttnVarlenFunc", "vllm::unified_attention_with_output")
            or base_op == "reshape_and_cache_flash"
            or op_full.startswith("triton_")
            or any(
                "flash_fwd_" in (r.get("name") or "").lower()
                or "reshape_and_cache_flash" in (r.get("name") or "").lower()
                or (r.get("name") or "").lower().startswith("triton_")
                for r in routes
            )
        ):
            opt_routes_hint = routes
        else:
            opt_routes_hint = []
        opt_res = self._predict_optimal(json.dumps([sig, opt_routes_hint], separators=(",", ":")))
        if opt_res is not None:
            opt_total, opt_launch, opt_strat = opt_res
            cand_opt_body = max(0.1, opt_total - opt_launch)
        else:
            opt_total, cand_opt_body, opt_strat = total, body_us, ""
        if opt_res is not None and opt_total < total - 1e-6 and cand_opt_body < body_us - 1e-6:
            optimal_body_us = round(cand_opt_body, 3)
            optimal_strategy = opt_strat
        else:
            optimal_body_us = body_us
            optimal_strategy = " + ".join(strategies)
        dispatch_suboptimality_x = round(body_us / max(0.1, optimal_body_us), 2)

        return dict(
            status="modeled",
            family=parts[-1][0].candidate_dags[0].dag_id,
            predicted_us=round(total, 3),
            stream_total_us=round(total, 3),
            device_body_us=body_us,
            optimal_body_us=optimal_body_us,
            optimal_strategy=optimal_strategy,
            dispatch_suboptimality_x=dispatch_suboptimality_x,
            sub_kernel_body_us=part_bodies,
            launch_us=launch,
            engine_launch_sync_us=round(sum(s["launch_sync_us"] for s in stages), 3),
            stock_unfused_us=round(stock_us, 3),
            stock_unfused_stages=stock_stages,
            stock_unfused_body_us=round(max(0.1, stock_us - stock_launch), 3),
            stock_unfused_launch_us=round(stock_launch, 3),
            stock_unfused_floor_us=round(stock_floor, 3),
            stages=stages,
            geometry=({**geometry[0], "launches": geometry}
                      if base_op == "mm" and len(geometry) > 1 and "partial_workspace_bytes" in geometry[0]
                      else geometry[0] if len(geometry) == 1 else geometry),
            pathway=" + ".join(pathways),
            strategies=strategies,
            reason=None,
        )

    @staticmethod
    def _unmapped(reason: str) -> Dict[str, Any]:
        return dict(
            status="unmapped",
            reason=reason,
            family=None,
            predicted_us=None,
            stream_total_us=None,
            device_body_us=None,
            optimal_body_us=None,
            optimal_strategy=None,
            dispatch_suboptimality_x=None,
            sub_kernel_body_us=[],
            launch_us=None,
            engine_launch_sync_us=None,
            stages=[],
            pathway=None,
            geometry=None,
        )
