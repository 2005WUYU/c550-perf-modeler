"""Hardware-parameterized generic algebraic lowering from AnalyzedWorkload to ProgramPlan."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import functools
import hashlib
import itertools
import math
import re
from types import MappingProxyType
from typing import Any, Callable, Dict, FrozenSet, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from gpu_perf_sim.analysis import (
    AccessInfo,
    AnalyzedWorkload,
    ContractionInfo,
    ReductionInfo,
    ScanInfo,
    StatementAnalysis,
    simplify_index,
)
from gpu_perf_sim.op_sim.compute import lookup_staged_transfer_mode
from gpu_perf_sim.analysis.semantics import _infer_expr_dtype
from gpu_perf_sim.strategy.register_pressure import matrix_lane_words
from gpu_perf_sim.op_sim.plans import (
    AccessRelation,
    DependencyEdge,
    GridPlan,
    InstructionGroup,
    KernelPlan,
    LiveValueEstimate,
    LoopPhase,
    MemoryAccess,
    ProgramPlan,
    RealizationObligation,
    ReductionAssociationContract,
    TaskMapping,
)
from gpu_perf_sim.op_sim.profile import HardwareProfile
from gpu_perf_sim.op_sim.residency import evaluate_residency
from gpu_perf_sim.op_sim.specs import (
    DTYPE_BITS,
    ExecutionContext,
    NumericalContract as OpNumericalContract,
    OperatorSpec,
    TemporaryAllocation,
    TensorSpec,
)
from gpu_perf_sim.spec import (
    AddIndex,
    AxisRef,
    Binary,
    BitExtract,
    Collective,
    ConstInt,
    DType,
    Expr,
    FloorDivIndex,
    Fold,
    IndexExpr,
    IndirectIndex,
    LetBinding,
    LinearIndex,
    Load,
    ModIndex,
    MulIndex,
    Scan,
    SegmentedAxis,
    SignExtend,
    StateAt,
    StateSlot,
    Statement,
    StoreOutput,
    TensorView,
    Unary,
    Update,
    ValueToIndex,
    Var,
    canonicalize_index,
    free_axes_ordered,
    index_referenced_axes,
    walk_ast_scoped,
)
from gpu_perf_sim.strategy.legality import (
    DISTRIBUTED_UNSUPPORTED_MSG,
    LEGALITY_VERIFIER_VERSION,
    LegalityCertificate,
    _expr_has_nested_folds_or_outer_reduction_dep,
    _is_contraction_reassoc_permitted,
    _is_pure_linear_homogeneous_sum_expr,
    _is_reduction_reassoc_permitted,
    verify_plan_legality,
)
from gpu_perf_sim.strategy.transforms import (
    LocalFacts,
    Rewrite,
    RewriteSite,
    SiteId,
    SiteIdentifier,
    ValuePort,
    discover_local_rewrites,
    make_identity_rewrite,
)

GRAMMAR_VERSION: str = "v5.2-r2.5b"

# The former 4096-plan limit budgeted the same amount for a single kernel
# and a multi-kernel pipeline. Charge kernel instances instead, retaining
# room for 4096 two-kernel plans. This limits materialization work only;
# exhaustive audits ignore it and numeric evaluation has its own budget.
_AUTO_MATERIALIZATION_KERNEL_BUDGET = 2 * 4096

_CANONICAL_DTYPE_ALIASES: Dict[str, str] = {
    "f16": "fp16",
    "fp16": "fp16",
    "fp16x2": "fp16",
    "bf16": "bf16",
    "f32": "fp32",
    "fp32": "fp32",
    "tf32": "tf32",
    "f64": "fp64",
    "fp64": "fp64",
    "i8": "int8",
    "int8": "int8",
    "u8": "uint8",
    "uint8": "uint8",
    "i16": "int16",
    "int16": "int16",
    "u16": "uint16",
    "uint16": "uint16",
    "i32": "int32",
    "int32": "int32",
    "u32": "uint32",
    "uint32": "uint32",
    "i64": "int64",
    "int64": "int64",
    "u64": "uint64",
    "uint64": "uint64",
    "f8": "fp8",
    "fp8": "fp8",
    "e4m3": "fp8_e4m3",
    "fp8_e4m3": "fp8_e4m3",
    "e5m2": "fp8_e5m2",
    "fp8_e5m2": "fp8_e5m2",
    "int4": "int4",
    "uint4": "uint4",
    "bool": "bool",
}

_MATH_FLOP_KEYS: Tuple[str, ...] = (
    "contraction_flops",
    "fma",
    "add",
    "mul",
    "div",
    "max_min",
    "neg_abs",
    "exp",
    "log",
    "sqrt",
    "rsqrt",
    "rcp",
    "tanh",
    "trig",
)


def _ceil_div(num: int, den: int) -> int:
    if num <= 0:
        return 0
    return (num + den - 1) // den


def _align_up(val: int, quantum: int = 128) -> int:
    if val <= 0:
        return 0
    return ((val + quantum - 1) // quantum) * quantum


def _canon_dtype_str(raw: str) -> str:
    clean = raw.strip().lower()
    return _CANONICAL_DTYPE_ALIASES.get(clean, clean)


def _parse_mode_dtype(mode_id: str, entry: Mapping[str, Any]) -> str:
    raw_in = str(entry.get("input_dtype") or "").strip().lower()
    if raw_in:
        return _canon_dtype_str(raw_in)
    for tok in re.split(r"[^a-z0-9_]+", mode_id.strip().lower()):
        if tok in _CANONICAL_DTYPE_ALIASES:
            return _CANONICAL_DTYPE_ALIASES[tok]
        for sub in tok.split("_"):
            if sub in _CANONICAL_DTYPE_ALIASES:
                return _CANONICAL_DTYPE_ALIASES[sub]
    return "unknown"


@dataclass(frozen=True)
class MatrixModeCapability:
    """Target matrix execution mode extracted strictly from HardwareProfile.core['matrix_modes']."""

    mode_id: str
    input_dtype: str
    accum_dtype: str
    tile_m: int
    tile_n: int
    tile_k: int
    ops_per_cycle_per_cu: float
    math_ops_per_wave_inst: float
    supported: bool


@dataclass(frozen=True)
class ExtractedHardwareCapabilities:
    """Portable hardware parameters extracted strictly from HardwareProfile."""

    cu_count: int
    wave_width: int
    max_threads_per_block: int
    max_shared_bytes_per_block: int
    device_memory_bytes: Optional[int]
    matrix_modes: Tuple[MatrixModeCapability, ...]
    async_staged_depths: Tuple[int, ...]
    sync_staged_depths: Tuple[int, ...]
    supported_simt_keys: Tuple[str, ...]
    read_sector_bytes: Optional[int]
    write_sector_bytes: Optional[int]
    frontier_wave_capacities: Tuple[int, ...] = ()


@dataclass(frozen=True)
class ReductionResult:
    """Typed site-specific reduction value preserving domain, dtypes, combine op, and partial ports."""

    site_id: SiteIdentifier
    reduction_domain: Tuple[str, ...]
    mul_dtype: DType
    acc_dtype: DType
    combine: str
    identity: float
    partial_result_ports: Tuple[str, ...]
    downstream_consumers: Tuple[str, ...] = ()


def extract_hardware_capabilities(hw: HardwareProfile) -> ExtractedHardwareCapabilities:
    """Extract all lowering-relevant physical capabilities strictly from `hw` with zero fabricated defaults."""
    if not isinstance(hw, HardwareProfile):
        raise TypeError("hw must be a HardwareProfile")

    cu_count = hw.compute_unit_count
    wave_width = hw.wave_width
    if cu_count is None or cu_count < 1:
        raise ValueError("HardwareProfile.compute_unit_count must be a positive integer")
    if wave_width is None or wave_width < 1:
        raise ValueError("HardwareProfile.wave_width must be a positive integer")

    mt_ev = hw.core.get("max_threads_per_block")
    ms_ev = hw.core.get("max_shared_bytes_per_block")
    if (
        mt_ev is None
        or mt_ev.support != "supported"
        or not isinstance(mt_ev.value, int)
        or isinstance(mt_ev.value, bool)
    ):
        raise ValueError("HardwareProfile.core['max_threads_per_block'] must carry a supported integer")
    if (
        ms_ev is None
        or ms_ev.support != "supported"
        or not isinstance(ms_ev.value, int)
        or isinstance(ms_ev.value, bool)
    ):
        raise ValueError("HardwareProfile.core['max_shared_bytes_per_block'] must carry a supported integer")
    max_threads = int(mt_ev.value)
    max_shared = int(ms_ev.value)

    dm_ev = hw.core.get("device_memory_bytes")
    dev_mem: Optional[int] = None
    if (
        dm_ev is not None
        and dm_ev.support == "supported"
        and isinstance(dm_ev.value, int)
        and not isinstance(dm_ev.value, bool)
        and dm_ev.value > 0
    ):
        dev_mem = int(dm_ev.value)

    # Extract matrix modes strictly without defaulting missing support or fabricating tile dimensions
    matrix_caps: List[MatrixModeCapability] = []
    mm_ev = hw.core.get("matrix_modes")
    if mm_ev is not None and mm_ev.support == "supported" and isinstance(mm_ev.value, Mapping):
        for mode_id, rec in mm_ev.value.items():
            if not isinstance(rec, Mapping):
                continue
            explicit_sup = str(rec.get("support", "")).strip().lower() == "supported"
            in_dt = _parse_mode_dtype(str(mode_id), rec)
            raw_acc = str(rec.get("accumulator_dtype") or "").strip().lower()
            acc_dt = _canon_dtype_str(raw_acc) if raw_acc else "unknown"
            raw_mnk = rec.get("tile_mnk")
            has_valid_mnk = (
                isinstance(raw_mnk, (list, tuple))
                and len(raw_mnk) == 3
                and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in raw_mnk)
            )
            if has_valid_mnk:
                assert isinstance(raw_mnk, (list, tuple))
                tm, tn, tk = int(raw_mnk[0]), int(raw_mnk[1]), int(raw_mnk[2])
            else:
                tm, tn, tk = 0, 0, 0
            is_sup = bool(explicit_sup and has_valid_mnk and acc_dt != "unknown" and in_dt != "unknown")
            ops_cyc = float(rec.get("ops_per_cycle_per_cu") or 0.0)
            mops_inst = float(rec.get("math_ops_per_wave_inst") or 1.0)
            matrix_caps.append(
                MatrixModeCapability(
                    mode_id=str(mode_id),
                    input_dtype=in_dt,
                    accum_dtype=acc_dt,
                    tile_m=tm,
                    tile_n=tn,
                    tile_k=tk,
                    ops_per_cycle_per_cu=ops_cyc,
                    math_ops_per_wave_inst=mops_inst,
                    supported=is_sup,
                )
            )

    async_depths: List[int] = []
    sync_depths: List[int] = []
    for d in (1, 2, 3):
        a_info = lookup_staged_transfer_mode("global", "shared", d, hw, prefer_async=True, async_capable=True)
        if a_info is not None and bool(a_info.get("is_async", False)):
            async_depths.append(d)
    for d in (1, 2):
        s_info = lookup_staged_transfer_mode("global", "shared", d, hw, prefer_async=False, async_capable=False)
        if s_info is not None and not bool(s_info.get("is_async", False)):
            sync_depths.append(d)

    simt_keys: List[str] = []
    ir_ev = hw.core.get("instruction_rate")
    if ir_ev is not None and ir_ev.support == "supported" and isinstance(ir_ev.value, Mapping):
        for ik, irec in ir_ev.value.items():
            if isinstance(irec, Mapping) and str(irec.get("support", "")).strip().lower() == "supported":
                simt_keys.append(str(ik))

    r_sec: Optional[int] = None
    w_sec: Optional[int] = None
    tx_mod = hw.refinements.transaction_model
    if isinstance(tx_mod, Mapping) and str(tx_mod.get("support", "")).strip().lower() == "supported":
        rs_raw = tx_mod.get("read_sector_bytes")
        ws_raw = tx_mod.get("write_sector_bytes")
        if isinstance(rs_raw, int) and not isinstance(rs_raw, bool) and rs_raw > 0:
            r_sec = int(rs_raw)
        if isinstance(ws_raw, int) and not isinstance(ws_raw, bool) and ws_raw > 0:
            w_sec = int(ws_raw)

    frontier_w_caps: Set[int] = set()
    rf_ev = hw.core.get("residency_frontier")
    if rf_ev is not None and rf_ev.support == "supported" and isinstance(rf_ev.value, Mapping):
        rf_map = rf_ev.value
        p_cu = rf_map.get("partitions_per_cu")
        mw_part = rf_map.get("max_waves_per_partition")
        if (
            isinstance(p_cu, int)
            and not isinstance(p_cu, bool)
            and p_cu > 0
            and isinstance(mw_part, int)
            and not isinstance(mw_part, bool)
            and mw_part > 0
        ):
            for k_w in range(1, mw_part + 1):
                frontier_w_caps.add(int(p_cu) * k_w)
        for obs in rf_map.get("cliff_observations", ()) or ():
            if isinstance(obs, Mapping):
                r_thr = obs.get("threads", obs.get("threads_per_cta", wave_width))
                r_cap = obs.get("B_model_capacity", obs.get("capacity_blocks_per_cu", obs.get("B_observed_peak", 0)))
                if isinstance(r_thr, int) and isinstance(r_cap, int) and r_thr > 0 and r_cap > 0:
                    frontier_w_caps.add(int(r_cap) * _ceil_div(int(r_thr), int(wave_width)))

    return ExtractedHardwareCapabilities(
        cu_count=int(cu_count),
        wave_width=int(wave_width),
        max_threads_per_block=max_threads,
        max_shared_bytes_per_block=max_shared,
        device_memory_bytes=dev_mem,
        matrix_modes=tuple(matrix_caps),
        async_staged_depths=tuple(async_depths),
        sync_staged_depths=tuple(sync_depths),
        supported_simt_keys=tuple(simt_keys),
        read_sector_bytes=r_sec,
        write_sector_bytes=w_sec,
        frontier_wave_capacities=tuple(sorted(frontier_w_caps)),
    )


def _derive_occupancy_clamps(
    nat_cap: int,
    waves_cta: int,
    hw_caps: ExtractedHardwareCapabilities,
) -> List[Optional[int]]:
    """Derive realizable CTA/CU residency clamps strictly from profile residency frontier cliffs."""
    clamps: List[Optional[int]] = [None]
    allowed_cliffs = {1, 2, 4, 5}
    derived: Set[int] = {1, 2}
    for w_cap in hw_caps.frontier_wave_capacities:
        b_cap = w_cap // max(1, waves_cta)
        if b_cap in allowed_cliffs:
            derived.add(b_cap)
    for c_lim in sorted(derived):
        if 1 <= c_lim < nat_cap:
            clamps.append(c_lim)
    return clamps


def _match_supported_matrix_modes(
    mul_dtype: DType,
    acc_dtype: DType,
    allow_tf32: bool,
    hw_caps: ExtractedHardwareCapabilities,
) -> Tuple[MatrixModeCapability, ...]:
    """Return ALL supported compatible matrix modes (never pruning lower-throughput modes upstream)."""
    dt_str = _canon_dtype_str(mul_dtype.value)
    allowed_inputs: Set[str] = {dt_str}
    if dt_str in {"fp8_e4m3", "fp8_e5m2"}:
        allowed_inputs.add("fp8")
    if dt_str == "fp32" and allow_tf32:
        allowed_inputs.add("tf32")

    req_acc_bits = acc_dtype.bits
    matched: List[MatrixModeCapability] = []
    for mm in hw_caps.matrix_modes:
        if not mm.supported or mm.tile_m <= 0 or mm.tile_n <= 0 or mm.tile_k <= 0:
            continue
        in_ok = mm.input_dtype in allowed_inputs or (
            mm.input_dtype in {"fp8_e4m3", "fp8_e5m2"} and dt_str == "fp8"
        )
        if not in_ok:
            continue
        mm_is_int = mm.accum_dtype in {"int32", "uint32", "int64", "uint64"}
        if mm_is_int != acc_dtype.is_integer:
            continue
        mm_acc_bits = 64 if "64" in mm.accum_dtype else (16 if "16" in mm.accum_dtype else 32)
        if mm_acc_bits < req_acc_bits:
            continue
        matched.append(mm)

    matched.sort(key=lambda m: (-m.ops_per_cycle_per_cu, m.mode_id))
    return tuple(matched)


def _local_tensor_shape(tv: TensorView, analyzed: AnalyzedWorkload) -> Tuple[int, ...]:
    sharding = tv.ownership.sharding
    if not sharding:
        return tv.shape
    out: List[int] = []
    for dim, ext in enumerate(tv.shape):
        m_ax = sharding[dim] if dim < len(sharding) else None
        if m_ax is not None:
            div = analyzed.spec.mesh.axis_size(m_ax)
            out.append(_ceil_div(ext, div) if ext > 0 else 0)
        else:
            out.append(ext)
    return tuple(out)


def _local_tensor_signed_strides_bits(tv: TensorView, local_shape: Tuple[int, ...]) -> Tuple[int, ...]:
    """Preserve exact signed tensor strides in bits (positive, zero, or negative)."""
    if tv.strides_bits is not None and local_shape == tv.shape:
        return tuple(int(s) for s in tv.strides_bits)
    if not local_shape:
        return ()
    eb = tv.element_bits()
    strides = [0] * len(local_shape)
    running = eb
    for d in range(len(local_shape) - 1, -1, -1):
        strides[d] = running
        running *= max(1, local_shape[d])
    return tuple(strides)


def _local_tensor_magnitude_strides_bits(signed_strides: Tuple[int, ...]) -> Tuple[int, ...]:
    return tuple(abs(int(s)) for s in signed_strides)


def workload_to_operator_spec(analyzed: AnalyzedWorkload) -> OperatorSpec:
    """Bridge pure-math `AnalyzedWorkload` to `op_sim.specs.OperatorSpec` with `family='generic'`."""
    if not isinstance(analyzed, AnalyzedWorkload):
        raise TypeError("analyzed must be an AnalyzedWorkload")

    spec = analyzed.spec
    t_specs: List[TensorSpec] = []
    first_out_dtype: Optional[str] = None
    first_in_dtype: Optional[str] = None

    for tv in spec.tensors:
        loc_shape = _local_tensor_shape(tv, analyzed)
        eb = tv.element_bits()
        strides_elems: Optional[Tuple[int, ...]] = None
        layout = "contiguous"
        if tv.strides_bits is not None and loc_shape == tv.shape:
            if all(s >= 0 and s % eb == 0 for s in tv.strides_bits):
                strides_elems = tuple(s // eb for s in tv.strides_bits)
                contig_bits = _local_tensor_signed_strides_bits(
                    TensorView(tv.name, tv.shape, tv.dtype, tv.role),
                    loc_shape,
                )
                if tv.strides_bits != contig_bits:
                    layout = "strided"
            elif any(s < 0 for s in tv.strides_bits):
                layout = "negative_strided"
            else:
                layout = "bit_strided"

        dt_val = tv.dtype.value
        is_in = tv.role in ("input", "inout")
        is_out = tv.role in ("output", "inout")
        if is_in and first_in_dtype is None:
            first_in_dtype = dt_val
        if is_out and first_out_dtype is None:
            first_out_dtype = dt_val

        t_specs.append(
            TensorSpec(
                name=tv.name,
                shape=loc_shape,
                dtype=dt_val,
                strides=strides_elems,
                layout=layout,
                alignment_bytes=max(1, tv.effective_alignment_bytes() or tv.base_alignment_bytes),
                is_input=is_in,
                is_output=is_out,
                is_persistent_state=(tv.role == "inout"),
            )
        )

    if analyzed.contractions:
        comp_dt = sorted(
            analyzed.contractions,
            key=lambda c: (-c.mul_dtype.bits, c.mul_dtype.value),
        )[0].mul_dtype.value
    elif analyzed.scans:
        comp_dt = analyzed.scans[0].slot_dtypes[0].value
    elif first_out_dtype is not None:
        comp_dt = first_out_dtype
    elif first_in_dtype is not None:
        comp_dt = first_in_dtype
    else:
        comp_dt = spec.numerics.allowed_mul_dtypes[0].value

    acc_dt = spec.numerics.accum_dtype.value
    out_dt = first_out_dtype if first_out_dtype is not None else acc_dt

    op_num = OpNumericalContract(
        compute_dtype=comp_dt,
        accum_dtype=acc_dt,
        output_dtype=out_dt,
        allow_tf32=spec.numerics.allow_tf32,
        require_deterministic_reduction=(
            spec.numerics.require_deterministic_reduction
            or spec.numerics.require_bitwise_determinism
        ),
    )

    total_flops_f = sum(
        float(analyzed.total_logical_op_counts.get(k, 0.0)) for k in _MATH_FLOP_KEYS
    )
    compulsory_flops = max(0, int(round(total_flops_f)))
    compulsory_read_bytes = _ceil_div(analyzed.compulsory_read_bits, 8)
    compulsory_write_bytes = _ceil_div(analyzed.compulsory_write_bits, 8)

    return OperatorSpec(
        operator_id=spec.name,
        family="generic",
        tensors=tuple(t_specs),
        params={"grammar_version": GRAMMAR_VERSION},
        numerical_contract=op_num,
        compulsory_flops=compulsory_flops,
        compulsory_read_bytes=compulsory_read_bytes,
        compulsory_write_bytes=compulsory_write_bytes,
    )


# ---------------------------------------------------------------------------
# Intermediate LetBinding Typing, Contraction Reduction-Axis Closure & Sites
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _IntermediateBufferDesc:
    var_name: str
    slot_name: Optional[str]
    allocation_id: str
    shape: Tuple[int, ...]
    axes: Tuple[str, ...]
    dtype: DType
    producer_stmt: int
    consumer_stmts: Tuple[int, ...]

    @property
    def element_bits(self) -> int:
        return self.dtype.bits

    @property
    def logical_bytes(self) -> int:
        elems = math.prod(self.shape) if self.shape else 1
        return _ceil_div(elems * self.dtype.bits, 8)

    @property
    def aligned_bytes(self) -> int:
        return _align_up(max(16, self.logical_bytes), 128)

    @property
    def strides_bits(self) -> Tuple[int, ...]:
        if not self.shape:
            return ()
        eb = self.dtype.bits
        strides = [0] * len(self.shape)
        running = eb
        for d in range(len(self.shape) - 1, -1, -1):
            strides[d] = running
            running *= max(1, self.shape[d])
        return tuple(strides)


def _infer_let_buffers(analyzed: AnalyzedWorkload) -> Dict[Tuple[str, Optional[str]], _IntermediateBufferDesc]:
    """Infer exact logical shapes, dtypes, and consumer sets for all LetBinding intermediates."""
    spec = analyzed.spec
    out: Dict[Tuple[str, Optional[str]], _IntermediateBufferDesc] = {}

    var_consumers: Dict[Tuple[str, Optional[str]], List[int]] = {}
    for c_idx, stmt in enumerate(spec.body):
        if isinstance(stmt, Collective):
            continue
        for node, _ in walk_ast_scoped(stmt.expr):
            if isinstance(node, Var):
                lst = var_consumers.setdefault((node.name, None), [])
                if c_idx not in lst:
                    lst.append(c_idx)
            elif isinstance(node, StateAt):
                lst = var_consumers.setdefault((node.scan_ref, node.slot), [])
                if c_idx not in lst:
                    lst.append(c_idx)
                lst_all = var_consumers.setdefault((node.scan_ref, None), [])
                if c_idx not in lst_all:
                    lst_all.append(c_idx)

    for s_idx, (stmt, sa) in enumerate(zip(spec.body, analyzed.statements)):
        if not isinstance(stmt, LetBinding):
            continue
        dom_axes = stmt.domain.axes
        if isinstance(stmt.expr, Scan):
            sc = stmt.expr
            prefix_axes = (sc.axis,) if sc.emit == "prefix" else ()
            for sl in sc.slots:
                sl_axes = dom_axes + prefix_axes + tuple(a.name for a in sl.axes)
                sl_shape_list: List[int] = [analyzed.axis_map[a].extent for a in dom_axes + prefix_axes]
                sl_shape_list.extend(a.extent for a in sl.axes)
                sl_shape = tuple(sl_shape_list) if sl_shape_list else (1,)
                cons = tuple(
                    var_consumers.get(
                        (stmt.name, sl.name),
                        var_consumers.get((stmt.name, None), []),
                    )
                )
                alloc_id = (
                    f"tmp_let_{stmt.name}"
                    if len(sc.slots) == 1
                    else f"tmp_let_{stmt.name}__{sl.name}"
                )
                desc = _IntermediateBufferDesc(
                    var_name=stmt.name,
                    slot_name=sl.name,
                    allocation_id=alloc_id,
                    shape=sl_shape,
                    axes=sl_axes,
                    dtype=sl.dtype,
                    producer_stmt=s_idx,
                    consumer_stmts=cons,
                )
                out[(stmt.name, sl.name)] = desc
                if len(sc.slots) == 1:
                    out[(stmt.name, None)] = desc
            continue

        if stmt.value_dtype is not None:
            dt = stmt.value_dtype
        elif sa.contractions:
            dt = sorted(
                sa.contractions,
                key=lambda c: (-c.acc_dtype.bits, c.acc_dtype.value),
            )[0].acc_dtype
        elif sa.accesses:
            dt = sa.accesses[0].elem_dtype
            if sa.reductions and dt.bits < spec.numerics.accum_dtype.bits and dt.is_floating:
                dt = spec.numerics.accum_dtype
        else:
            dt = spec.numerics.accum_dtype

        extra_axes: Tuple[str, ...] = ()
        if isinstance(stmt.expr, Fold) and stmt.expr.emit == "prefix":
            extra_axes = stmt.expr.axes
        buf_axes = dom_axes + extra_axes
        buf_shape = tuple(analyzed.axis_map[a].extent for a in buf_axes) if buf_axes else (1,)
        cons = tuple(var_consumers.get((stmt.name, None), []))
        out[(stmt.name, None)] = _IntermediateBufferDesc(
            var_name=stmt.name,
            slot_name=None,
            allocation_id=f"tmp_let_{stmt.name}",
            shape=buf_shape,
            axes=buf_axes,
            dtype=dt,
            producer_stmt=s_idx,
            consumer_stmts=cons,
        )

    return out


def _effective_contraction_reduction(
    c_info: ContractionInfo,
    c_ord: int,
    analyzed: AnalyzedWorkload,
) -> Tuple[Tuple[str, ...], int, int, Optional[Fold]]:
    """Resolve complete contraction reduction axes, extent, active MACs, and AST Fold node.

    Guarantees unilateral Fold axes (e.g. `sum_{k,q} A[i,k]*B[k,q,j]`) are never dropped.
    """
    s_idx = c_info.stmt_index
    sa = analyzed.statements[s_idx]
    stmt = analyzed.spec.body[s_idx]

    fold_nodes: List[Fold] = []
    if not isinstance(stmt, Collective):
        for node, _ in walk_ast_scoped(stmt.expr):
            if isinstance(node, Fold) and node.combine == "sum" and node.emit == "final":
                fold_nodes.append(node)

    matched_fold: Optional[Fold] = None
    if c_ord < len(fold_nodes) and set(c_info.k_axes).issubset(set(fold_nodes[c_ord].axes)):
        matched_fold = fold_nodes[c_ord]
    else:
        for fn in fold_nodes:
            if set(c_info.k_axes).issubset(set(fn.axes)):
                matched_fold = fn
                break

    if matched_fold is not None:
        eff_k_axes = tuple(dict.fromkeys(list(c_info.k_axes) + list(matched_fold.axes)))
    else:
        con_reds = [r for r in sa.reductions if r.is_contraction]
        if c_ord < len(con_reds):
            eff_k_axes = tuple(dict.fromkeys(list(c_info.k_axes) + list(con_reds[c_ord].reduction_axes)))
        else:
            eff_k_axes = c_info.k_axes

    eff_k_ext = math.prod(
        max(1, analyzed.axis_map[a].extent) for a in eff_k_axes if a in analyzed.axis_map
    ) if eff_k_axes else max(1, c_info.k_extent)

    est_macs = int(round(c_info.active_macs.estimate))
    if not c_info.has_segmented_domain and sa.domain_stats.active_points > 0:
        geom_macs = sa.domain_stats.active_points * eff_k_ext
        if geom_macs > est_macs:
            est_macs = geom_macs

    return eff_k_axes, eff_k_ext, est_macs, matched_fold


def _stmt_target_label(stmt: Statement, sa: StatementAnalysis, seen_counts: Dict[str, int]) -> str:
    if isinstance(stmt, LetBinding):
        base = stmt.name
    elif isinstance(stmt, StoreOutput):
        base = stmt.tensor
    elif isinstance(stmt, Update):
        base = stmt.target
    elif isinstance(stmt, Collective):
        base = stmt.output_ref
    else:
        base = f"stmt_{sa.stmt_index}"
    occ = seen_counts.get(base, 0)
    seen_counts[base] = occ + 1
    return base if occ == 0 else f"{base}#{occ}"


def _edge_is_domain_compatible(
    si: StatementAnalysis,
    sj: StatementAnalysis,
    stmt_i: Statement,
    stmt_j: Statement,
    analyzed: AnalyzedWorkload,
) -> Tuple[bool, bool]:
    """Return `(producer_domain_compatible, has_aliasing_update)` for dependence edge `(i, j)`."""
    if si.is_collective or sj.is_collective:
        return False, False

    has_update_alias = bool(si.updates or sj.updates)
    wi_bases = set(si.writes_bases)
    wj_bases = set(sj.writes_bases)
    ri_bases = set(si.reads_bases)
    if (ri_bases & wj_bases) or (wi_bases & wj_bases):
        has_update_alias = True

    if has_update_alias:
        return False, True

    if not si.reductions and not si.contractions and not si.scans:
        if isinstance(stmt_i, LetBinding) and stmt_i.name in sj.reads_vars:
            return True, False
        if isinstance(stmt_i, StoreOutput):
            if si.domain_stats.axes == sj.domain_stats.axes:
                return True, False
        return False, False

    shared_axes = set(analyzed.dependencies.parallel_chunk_axes.get((si.stmt_index, sj.stmt_index), ()))
    si_axes = set(si.domain_stats.axes)
    if not si_axes.issubset(shared_axes):
        return False, False

    if si.contractions and sj.contractions:
        return False, False

    if si.scans:
        if not sj.reductions and not sj.contractions and not sj.scans:
            return True, False
        return False, False

    if si.contractions:
        if not sj.reductions and not sj.contractions and not sj.scans:
            return True, False
        return False, False

    if si.reductions:
        return True, False

    return False, False


def extract_rewrite_sites(
    analyzed: AnalyzedWorkload,
) -> Tuple[Tuple[RewriteSite, ...], Dict[Tuple[int, int], SiteId], Dict[int, SiteId]]:
    """Extract target-independent local `RewriteSite`s with immutable structural `SiteId`s."""
    spec = analyzed.spec
    live_output_names = {
        tv.name for tv in spec.tensors if tv.role in ("output", "inout")
    }
    let_buffers = _infer_let_buffers(analyzed)

    seen_labels: Dict[str, int] = {}
    stmt_labels: Dict[int, str] = {}
    for s_idx, (stmt, sa) in enumerate(zip(spec.body, analyzed.statements)):
        stmt_labels[s_idx] = _stmt_target_label(stmt, sa, seen_labels)

    consumer_count_by_stmt: Dict[int, int] = {i: 0 for i in range(len(analyzed.statements))}
    for u, v in analyzed.dependencies.edges:
        su = analyzed.statements[u]
        sv = analyzed.statements[v]
        if su.writes_var is not None and su.writes_var in sv.reads_vars:
            consumer_count_by_stmt[u] += 1
        elif set(su.writes_bases) & set(sv.reads_bases):
            consumer_count_by_stmt[u] += 1

    sites: List[RewriteSite] = []
    edge_site_map: Dict[Tuple[int, int], SiteId] = {}
    inter_site_map: Dict[int, SiteId] = {}

    for s_idx, (stmt, sa) in enumerate(zip(spec.body, analyzed.statements)):
        if sa.is_collective:
            continue
        lbl = stmt_labels[s_idx]
        in_ports: List[ValuePort] = []
        seen_in_ports: Set[str] = set()
        for acc in sa.accesses:
            if acc.role in ("read", "indirect_table") and acc.tensor_name not in seen_in_ports:
                seen_in_ports.add(acc.tensor_name)
                in_ports.append(
                    ValuePort(
                        port_id=acc.tensor_name,
                        dtype=acc.elem_dtype,
                        shape_axes=acc.referenced_axes,
                        is_live_output=(acc.tensor_name in live_output_names),
                        consumer_count=1,
                    )
                )
        for rv in sa.reads_vars:
            if rv not in seen_in_ports:
                seen_in_ports.add(rv)
                b_desc = let_buffers.get((rv, None))
                v_dt = b_desc.dtype if b_desc is not None else spec.numerics.accum_dtype
                v_axes = b_desc.axes if b_desc is not None else sa.domain_stats.axes
                in_ports.append(
                    ValuePort(
                        port_id=rv,
                        dtype=v_dt,
                        shape_axes=v_axes,
                        is_live_output=False,
                        consumer_count=max(1, len(b_desc.consumer_stmts) if b_desc else 1),
                    )
                )

        is_live = False
        out_port_id = lbl
        out_dt = spec.numerics.accum_dtype
        if isinstance(stmt, StoreOutput):
            is_live = stmt.tensor in live_output_names
            out_port_id = stmt.tensor
            out_dt = analyzed.tensor_map[stmt.tensor].dtype
        elif isinstance(stmt, Update):
            is_live = stmt.target in live_output_names
            out_port_id = stmt.target
            out_dt = analyzed.tensor_map[stmt.target].dtype
        elif isinstance(stmt, LetBinding):
            b_desc = let_buffers.get((stmt.name, None))
            if b_desc is not None:
                out_dt = b_desc.dtype
            out_port_id = stmt.name

        out_port = ValuePort(
            port_id=out_port_id,
            dtype=out_dt,
            shape_axes=sa.domain_stats.axes,
            is_live_output=is_live,
            consumer_count=max(1 if is_live else 0, consumer_count_by_stmt[s_idx]),
            has_alias_conflict=bool(sa.updates),
        )

        for c_ord, c_info in enumerate(sa.contractions):
            eff_k_axes, _, eff_macs, _ = _effective_contraction_reduction(c_info, c_ord, analyzed)
            c_site_id = SiteId(
                statement_index=s_idx,
                expression_path=("contraction", str(c_ord)),
                binder_id=lbl,
                result_port=out_port_id,
            )
            sites.append(
                RewriteSite(
                    site_id=c_site_id,
                    site_kind="bilinear_reduction",
                    root=c_info.target_name,
                    inputs=tuple(in_ports),
                    outputs=(out_port,),
                    facts=LocalFacts(
                        domain_axes=sa.domain_stats.axes,
                        reduction_axes=eff_k_axes,
                        active_points=eff_macs,
                        is_bilinear_reduction=True,
                        combine_op="sum",
                        has_dependence_cycle=False,
                        producer_domain_compatible=True,
                        has_aliasing_update=bool(sa.updates),
                        extra={"fixed_order": (not c_info.reassociation_permitted)},
                    ),
                    numerics=spec.numerics,
                )
            )

        non_con_ord = 0
        for r_info in sa.reductions:
            if r_info.is_contraction:
                continue
            r_site_id = SiteId(
                statement_index=s_idx,
                expression_path=("reduction", str(non_con_ord)),
                binder_id=lbl,
                result_port=out_port_id,
            )
            non_con_ord += 1
            sites.append(
                RewriteSite(
                    site_id=r_site_id,
                    site_kind="reduction",
                    root=r_info.target_name,
                    inputs=tuple(in_ports),
                    outputs=(out_port,),
                    facts=LocalFacts(
                        domain_axes=r_info.parallel_axes,
                        reduction_axes=r_info.reduction_axes,
                        active_points=r_info.active_points,
                        is_bilinear_reduction=False,
                        combine_op=r_info.combine,
                        has_dependence_cycle=(r_info.emit == "prefix"),
                        producer_domain_compatible=True,
                        has_aliasing_update=bool(sa.updates),
                        extra={"fixed_order": (r_info.order == "fixed" or r_info.emit == "prefix")},
                    ),
                    numerics=spec.numerics,
                )
            )

        if isinstance(stmt, LetBinding):
            cons_edges = [(u, v) for u, v in analyzed.dependencies.edges if u == s_idx]
            dom_compat = bool(cons_edges) and all(
                _edge_is_domain_compatible(
                    sa,
                    analyzed.statements[v],
                    stmt,
                    spec.body[v],
                    analyzed,
                )[0]
                for _, v in cons_edges
            )
            has_alias_upd = any(
                _edge_is_domain_compatible(
                    sa,
                    analyzed.statements[v],
                    stmt,
                    spec.body[v],
                    analyzed,
                )[1]
                for _, v in cons_edges
            )
            iv_site_id = SiteId(
                statement_index=s_idx,
                expression_path=("intermediate",),
                binder_id=stmt.name,
                result_port=stmt.name,
            )
            inter_site_map[s_idx] = iv_site_id
            sites.append(
                RewriteSite(
                    site_id=iv_site_id,
                    site_kind="intermediate_value",
                    root=stmt.name,
                    inputs=tuple(in_ports),
                    outputs=(
                        ValuePort(
                            port_id=stmt.name,
                            dtype=out_dt,
                            shape_axes=sa.domain_stats.axes,
                            is_live_output=False,
                            consumer_count=consumer_count_by_stmt[s_idx],
                            has_alias_conflict=has_alias_upd,
                        ),
                    ),
                    facts=LocalFacts(
                        domain_axes=sa.domain_stats.axes,
                        reduction_axes=(),
                        active_points=sa.domain_stats.active_points,
                        is_bilinear_reduction=False,
                        combine_op=None,
                        has_dependence_cycle=False,
                        producer_domain_compatible=dom_compat,
                        has_aliasing_update=has_alias_upd,
                    ),
                    numerics=spec.numerics,
                )
            )

    for u, v in analyzed.dependencies.edges:
        su = analyzed.statements[u]
        sv = analyzed.statements[v]
        stmt_u = spec.body[u]
        stmt_v = spec.body[v]
        dom_compat, alias_upd = _edge_is_domain_compatible(su, sv, stmt_u, stmt_v, analyzed)

        prod_is_live = False
        prod_port_name = stmt_labels[u]
        prod_dt = spec.numerics.accum_dtype
        if isinstance(stmt_u, StoreOutput):
            prod_port_name = stmt_u.tensor
            prod_is_live = stmt_u.tensor in live_output_names
            prod_dt = analyzed.tensor_map[stmt_u.tensor].dtype
        elif isinstance(stmt_u, Update):
            prod_port_name = stmt_u.target
            prod_is_live = stmt_u.target in live_output_names
            prod_dt = analyzed.tensor_map[stmt_u.target].dtype
        elif isinstance(stmt_u, LetBinding):
            prod_port_name = stmt_u.name
            b_desc = let_buffers.get((stmt_u.name, None))
            if b_desc is not None:
                prod_dt = b_desc.dtype

        cons_port_name = stmt_labels[v]
        if isinstance(stmt_v, StoreOutput):
            cons_port_name = stmt_v.tensor
        elif isinstance(stmt_v, Update):
            cons_port_name = stmt_v.target
        elif isinstance(stmt_v, LetBinding):
            cons_port_name = stmt_v.name

        edge_site_id = SiteId(
            statement_index=u,
            expression_path=("edge", f"delta_{v - u}", stmt_labels[v]),
            binder_id=prod_port_name,
            result_port=cons_port_name,
        )
        edge_site_map[(u, v)] = edge_site_id
        edge_out_port = ValuePort(
            port_id=prod_port_name,
            dtype=prod_dt,
            shape_axes=su.domain_stats.axes,
            is_live_output=prod_is_live,
            consumer_count=max(1, consumer_count_by_stmt[u]),
            has_alias_conflict=alias_upd,
        )
        sites.append(
            RewriteSite(
                site_id=edge_site_id,
                site_kind="producer_consumer_edge",
                root=(stmt_labels[u], stmt_labels[v]),
                inputs=(edge_out_port,),
                outputs=(edge_out_port,),
                facts=LocalFacts(
                    domain_axes=sv.domain_stats.axes,
                    reduction_axes=(),
                    active_points=sv.domain_stats.active_points,
                    is_bilinear_reduction=False,
                    combine_op=None,
                    has_dependence_cycle=False,
                    producer_domain_compatible=dom_compat,
                    has_aliasing_update=alias_upd,
                ),
                numerics=spec.numerics,
            ),
        )

    return tuple(sites), edge_site_map, inter_site_map


# ---------------------------------------------------------------------------
# Multi-Statement DAG Region Partitioning (Certified Powerset / Bounded Lazy)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _RegionPartition:
    regions: Tuple[Tuple[int, ...], ...]
    applied_rewrites: Tuple[Rewrite, ...]


def _build_region_partitions(
    analyzed: AnalyzedWorkload,
    rewrites_by_site: Mapping[SiteIdentifier, Tuple[Rewrite, ...]],
    edge_site_map: Mapping[Tuple[int, int], SiteId],
    inter_site_map: Mapping[int, SiteId],
    sites_by_id: Mapping[SiteIdentifier, RewriteSite],
    *,
    max_edge_powerset_bits: int = 10,
) -> Tuple[Tuple[_RegionPartition, ...], bool]:
    """Construct unfused baseline AND certified fused DAG region partitions.

    Returns `(partitions, partitions_complete)` without silent greedy cutoffs.
    """
    num_stmts = len(analyzed.statements)
    if num_stmts == 0:
        return (), True

    baseline_rws: List[Rewrite] = [
        make_identity_rewrite(sites_by_id[sid]) for sid in edge_site_map.values()
    ]
    unfused = _RegionPartition(
        regions=tuple((i,) for i in range(num_stmts)),
        applied_rewrites=tuple(baseline_rws),
    )
    if num_stmts == 1:
        return (unfused,), True

    fusible_edges: List[Tuple[Tuple[int, int], Rewrite]] = []
    for edge, sid in edge_site_map.items():
        for rw in rewrites_by_site.get(sid, ()):
            if rw.rule_id == "producer_consumer_fusion":
                fusible_edges.append((edge, rw))
                break

    if not fusible_edges:
        return (unfused,), True

    def _try_partition_from_selected(
        selected: Sequence[Tuple[Tuple[int, int], Rewrite]]
    ) -> Optional[_RegionPartition]:
        parent = list(range(num_stmts))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for (u, v), _ in selected:
            ru, rv = _find(u), _find(v)
            if ru != rv:
                if ru < rv:
                    parent[rv] = ru
                else:
                    parent[ru] = rv

        comp_map: Dict[int, List[int]] = {}
        for i in range(num_stmts):
            comp_map.setdefault(_find(i), []).append(i)

        # Single-statement regions may carry multiple primitives natively; multi-statement fusions
        # do not merge distinct contractions or scans across separate statements.
        for members in comp_map.values():
            if len(members) <= 1:
                continue
            stmts_with_con = sum(1 for m in members if analyzed.statements[m].contractions)
            stmts_with_scn = sum(1 for m in members if analyzed.statements[m].scans)
            if stmts_with_con > 1 or stmts_with_scn > 1 or (stmts_with_con >= 1 and stmts_with_scn >= 1):
                return None

        comp_ids = sorted(comp_map.keys())
        comp_of = {i: _find(i) for i in range(num_stmts)}
        q_adj: Dict[int, Set[int]] = {cid: set() for cid in comp_ids}
        q_indeg: Dict[int, int] = {cid: 0 for cid in comp_ids}
        for u, v in analyzed.dependencies.edges:
            cu, cv = comp_of[u], comp_of[v]
            if cu != cv and cv not in q_adj[cu]:
                q_adj[cu].add(cv)
                q_indeg[cv] += 1

        ready = sorted([cid for cid in comp_ids if q_indeg[cid] == 0])
        topo_comps: List[int] = []
        while ready:
            cur = ready.pop(0)
            topo_comps.append(cur)
            for nxt in sorted(q_adj[cur]):
                q_indeg[nxt] -= 1
                if q_indeg[nxt] == 0:
                    ready.append(nxt)
                    ready.sort()

        if len(topo_comps) != len(comp_ids):
            return None

        ordered_regions = tuple(tuple(sorted(comp_map[cid])) for cid in topo_comps)
        region_of_stmt: Dict[int, int] = {}
        for r_idx, reg in enumerate(ordered_regions):
            for s_idx in reg:
                region_of_stmt[s_idx] = r_idx

        selected_map = {e: rw for e, rw in selected}
        app_rws: List[Rewrite] = []
        for edge, sid in edge_site_map.items():
            u, v = edge
            if region_of_stmt[u] == region_of_stmt[v] and edge in selected_map:
                app_rws.append(selected_map[edge])
            else:
                app_rws.append(make_identity_rewrite(sites_by_id[sid]))

        for s_idx, iv_sid in inter_site_map.items():
            cons_stmts = [v for u, v in analyzed.dependencies.edges if u == s_idx]
            if cons_stmts and all(region_of_stmt[v] == region_of_stmt[s_idx] for v in cons_stmts):
                for rw in rewrites_by_site.get(iv_sid, ()):
                    if rw.rule_id == "intermediate_elimination":
                        app_rws.append(rw)
                        break

        return _RegionPartition(
            regions=ordered_regions,
            applied_rewrites=tuple(app_rws),
        )

    partitions: List[_RegionPartition] = [unfused]
    seen_region_keys: Set[Tuple[Tuple[int, ...], ...]] = {unfused.regions}

    if len(fusible_edges) <= max_edge_powerset_bits:
        for r_len in range(len(fusible_edges), 0, -1):
            for combo in itertools.combinations(fusible_edges, r_len):
                part = _try_partition_from_selected(combo)
                if part is not None and part.regions not in seen_region_keys:
                    seen_region_keys.add(part.regions)
                    partitions.append(part)
        return tuple(partitions), True

    # Bounded powerset enumeration with explicit incompleteness certification (never hidden!)
    inspected_combos = 0
    combo_cap = 1 << max_edge_powerset_bits
    greedy_sel: List[Tuple[Tuple[int, int], Rewrite]] = []
    for item in fusible_edges:
        probe = greedy_sel + [item]
        if _try_partition_from_selected(probe) is not None:
            greedy_sel = probe
    if greedy_sel:
        g_part = _try_partition_from_selected(greedy_sel)
        if g_part is not None and g_part.regions not in seen_region_keys:
            seen_region_keys.add(g_part.regions)
            partitions.append(g_part)

    for r_len in (1, 2, len(fusible_edges) - 1):
        if r_len <= 0 or r_len > len(fusible_edges):
            continue
        for combo in itertools.combinations(fusible_edges, r_len):
            inspected_combos += 1
            if inspected_combos > combo_cap:
                break
            part = _try_partition_from_selected(combo)
            if part is not None and part.regions not in seen_region_keys:
                seen_region_keys.add(part.regions)
                partitions.append(part)
        if inspected_combos > combo_cap:
            break

    return tuple(partitions), False


# ---------------------------------------------------------------------------
# Exact AccessRelation, Projected Coordinate Sets & MemoryAccess Synthesis
# ---------------------------------------------------------------------------


def _try_affine_index(ix: IndexExpr) -> Optional[Tuple[Dict[str, int], int]]:
    norm = canonicalize_index(ix)
    if isinstance(norm, ConstInt):
        return {}, norm.value
    if isinstance(norm, AxisRef):
        return {norm.name: 1}, 0
    if isinstance(norm, LinearIndex):
        coeffs: Dict[str, int] = {}
        for ax_name, coeff in norm.terms:
            nv = coeffs.get(ax_name, 0) + coeff
            if nv == 0:
                coeffs.pop(ax_name, None)
            else:
                coeffs[ax_name] = nv
        return coeffs, norm.offset
    return None


def _serialize_index_expr(ix: IndexExpr) -> Dict[str, Any]:
    """Serialize R1 `IndexExpr` preserving exact signed affine offsets, divisors, moduli, and taps."""
    norm = simplify_index(ix)
    aff = _try_affine_index(norm)
    if aff is not None:
        coeffs, off = aff
        return {
            "kind": "affine",
            "terms": tuple((ax_n, int(c_v)) for ax_n, c_v in coeffs.items()),
            "offset": int(off),
        }
    if isinstance(norm, FloorDivIndex):
        return {
            "kind": "floordiv",
            "dividend": _serialize_index_expr(norm.expr),
            "divisor": int(norm.divisor),
        }
    if isinstance(norm, ModIndex):
        return {
            "kind": "mod",
            "dividend": _serialize_index_expr(norm.expr),
            "modulus": int(norm.modulus),
        }
    if isinstance(norm, AddIndex):
        return {
            "kind": "add",
            "left": _serialize_index_expr(norm.left),
            "right": _serialize_index_expr(norm.right),
        }
    if isinstance(norm, MulIndex):
        return {
            "kind": "mul",
            "left": _serialize_index_expr(norm.left),
            "right": _serialize_index_expr(norm.right),
        }
    if isinstance(norm, IndirectIndex):
        return {
            "kind": "indirect",
            "table": norm.table,
            "args": tuple(_serialize_index_expr(a) for a in norm.args),
        }
    if isinstance(norm, ValueToIndex):
        return {
            "kind": "value_to_index",
            "axes": tuple(free_axes_ordered(norm)),
        }
    return {
        "kind": "general",
        "axes": tuple(index_referenced_axes(norm)),
    }


def _exact_1d_affine_projection(
    aff_taps: Sequence[Tuple[Dict[str, int], int]],
    axis_window_extents: Mapping[str, int],
    d_cap: int,
) -> Tuple[int, int, int]:
    """Compute `(bounding_window, distinct_count, min_adjacent_gap)` for `U = union_t {sum c_i x_i + off_t}`."""
    if d_cap <= 0:
        return 0, 0, 1
    if not aff_taps:
        return min(1, d_cap), min(1, d_cap), 1

    # O(1) exact closed form for single-tap <=1-axis affine projections (c*x + off)
    if len(aff_taps) == 1:
        c_map0 = aff_taps[0][0]
        if len(c_map0) == 0:
            return min(1, d_cap), min(1, d_cap), 1
        if len(c_map0) == 1:
            ax0, c0 = next(iter(c_map0.items()))
            w0 = max(1, axis_window_extents.get(ax0, 1))
            abs_c0 = abs(int(c0))
            if w0 <= 1 or abs_c0 == 0:
                return min(1, d_cap), min(1, d_cap), 1
            b_span0 = min(d_cap, (w0 - 1) * abs_c0 + 1)
            dist_cnt0 = min(d_cap, w0)
            return b_span0, dist_cnt0, max(1, abs_c0)

    total_work = 0
    can_enumerate = True
    for c_map, _ in aff_taps:
        tap_pts = 1
        for ax_n in c_map:
            w = max(1, axis_window_extents.get(ax_n, 1))
            tap_pts *= w
            if tap_pts > 65536:
                can_enumerate = False
                break
        total_work += tap_pts
        if not can_enumerate or total_work > 65536:
            can_enumerate = False
            break

    if can_enumerate:
        all_coords: Set[int] = set()
        for c_map, off in aff_taps:
            pts: Set[int] = {int(off)}
            for ax_n, c_val in c_map.items():
                w = max(1, axis_window_extents.get(ax_n, 1))
                if w == 1 or c_val == 0:
                    continue
                pts = {p + c_val * idx for p in pts for idx in range(w)}
            all_coords |= pts

        if not all_coords:
            return min(1, d_cap), min(1, d_cap), 1
        lo = min(all_coords)
        hi = max(all_coords)
        b_span = min(d_cap, max(1, hi - lo + 1))
        dist_cnt = min(d_cap, len(all_coords))
        if len(all_coords) >= 2:
            ordered = sorted(all_coords)
            min_gap = min(ordered[i + 1] - ordered[i] for i in range(len(ordered) - 1))
        else:
            min_gap = 1
        return b_span, dist_cnt, max(1, min_gap)

    # Analytical fallback for >65,536-point 1D windows
    merged_coeffs: Dict[str, int] = {}
    offsets: List[int] = []
    for c_map, off in aff_taps:
        offsets.append(off)
        for ax_n, c_val in c_map.items():
            prev = merged_coeffs.get(ax_n)
            if prev is None or abs(c_val) > abs(prev):
                merged_coeffs[ax_n] = c_val
    span = sum(
        (max(1, axis_window_extents.get(ax_n, 1)) - 1) * abs(c_val)
        for ax_n, c_val in merged_coeffs.items()
    )
    off_span = (max(offsets) - min(offsets)) if len(offsets) >= 2 else 0
    b_span = min(d_cap, max(1, span + off_span + 1))
    g_val = 0
    for c_val in merged_coeffs.values():
        g_val = math.gcd(g_val, abs(c_val))
    for i in range(1, len(offsets)):
        g_val = math.gcd(g_val, abs(offsets[i] - offsets[0]))
    min_gap = max(1, g_val)
    if len(merged_coeffs) == 1 and len(aff_taps) == 1:
        only_ax = next(iter(merged_coeffs.keys()))
        dist_cnt = min(d_cap, max(1, axis_window_extents.get(only_ax, 1)))
    else:
        dist_cnt = min(d_cap, _ceil_div(b_span, min_gap))
    return b_span, dist_cnt, min_gap


def _serialize_index_tuples(
    rank: int,
    index_tuples: Sequence[Tuple[IndexExpr, ...]],
    eff_signed: Sequence[int],
) -> Tuple[Mapping[str, Any], ...]:
    serialized_taps: List[Dict[str, Any]] = []
    for t_idx, tup in enumerate(index_tuples):
        dim_descs: List[Dict[str, Any]] = []
        for d_i in range(min(rank, len(tup))):
            d_desc = _serialize_index_expr(tup[d_i])
            d_desc["signed_stride_bits"] = int(eff_signed[d_i]) if d_i < len(eff_signed) else 0
            dim_descs.append(d_desc)
        serialized_taps.append(
            {
                "tap_index": t_idx,
                "dims": tuple(dim_descs),
            }
        )
    return tuple(serialized_taps)


def _eval_quasi_affine_index(
    ix: IndexExpr,
    env: Mapping[str, int],
) -> Optional[int]:
    """Evaluate a pure quasi-affine IndexExpr at integer coordinate environment `env`."""
    if isinstance(ix, ConstInt):
        return int(ix.value)
    if isinstance(ix, AxisRef):
        return int(env.get(ix.name, 0))
    if isinstance(ix, LinearIndex):
        acc = int(ix.offset)
        for ax_name, coeff in ix.terms:
            acc += int(coeff) * int(env.get(ax_name, 0))
        return acc
    if isinstance(ix, AddIndex):
        lv = _eval_quasi_affine_index(ix.left, env)
        rv = _eval_quasi_affine_index(ix.right, env)
        if lv is None or rv is None:
            return None
        return lv + rv
    if isinstance(ix, MulIndex):
        lv = _eval_quasi_affine_index(ix.left, env)
        rv = _eval_quasi_affine_index(ix.right, env)
        if lv is None or rv is None:
            return None
        return lv * rv
    if isinstance(ix, FloorDivIndex):
        ev = _eval_quasi_affine_index(ix.expr, env)
        if ev is None or ix.divisor == 0:
            return None
        return ev // int(ix.divisor)
    if isinstance(ix, ModIndex):
        ev = _eval_quasi_affine_index(ix.expr, env)
        if ev is None or ix.modulus == 0:
            return None
        return ev % int(ix.modulus)
    return None


def _index_has_dynamic_lookup(ix: IndexExpr) -> bool:
    for node, _ in walk_ast_scoped(ix):
        if isinstance(node, (IndirectIndex, ValueToIndex)):
            return True
    return False


def _compute_exact_joint_cta_distinct_elements(
    tensor_shape: Tuple[int, ...],
    index_tuples: Sequence[Tuple[IndexExpr, ...]],
    axis_window_extents: Mapping[str, int],
    dim_distinct_out: Sequence[int],
) -> int:
    """Compute exact or rank-bounded joint distinct accessed elements across coupled dimensions.

    Never multiplies marginal cardinalities unless dimensions have proven pairwise-disjoint free axes.
    """
    rank = len(tensor_shape)
    if rank == 0 or not dim_distinct_out:
        return 1
    if any(d <= 0 for d in tensor_shape):
        return 0
    cap_elems = math.prod(tensor_shape)
    if not index_tuples:
        return min(cap_elems, math.prod(dim_distinct_out))

    simp_tuples: List[Tuple[IndexExpr, ...]] = [
        tuple(simplify_index(tup[d]) if d < len(tup) else ConstInt(0) for d in range(rank))
        for tup in index_tuples
    ]
    dim_axes: List[Set[str]] = [set() for _ in range(rank)]
    dim_dynamic: List[bool] = [False] * rank
    for tup in simp_tuples:
        for d in range(rank):
            dim_axes[d].update(index_referenced_axes(tup[d]))
            if _index_has_dynamic_lookup(tup[d]):
                dim_dynamic[d] = True

    # Proven independence fast path: single tap site, zero dynamic lookups, pairwise-disjoint axes across dims
    if len(simp_tuples) == 1 and not any(dim_dynamic):
        total_axis_occurrences = sum(len(s) for s in dim_axes)
        union_axes = set().union(*dim_axes) if dim_axes else set()
        if total_axis_occurrences == len(union_axes):
            return min(cap_elems, math.prod(dim_distinct_out))

    # Build connected components of coupled dimensions
    parent = list(range(rank))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for d1 in range(rank):
        for d2 in range(d1 + 1, rank):
            if dim_axes[d1] & dim_axes[d2]:
                _union(d1, d2)

    if len(simp_tuples) > 1:
        varying_dims = [
            d
            for d in range(rank)
            if len({repr(tup[d]) for tup in simp_tuples}) > 1
        ]
        for v_i in range(1, len(varying_dims)):
            _union(varying_dims[0], varying_dims[v_i])

    comps: Dict[int, List[int]] = {}
    for d in range(rank):
        comps.setdefault(_find(d), []).append(d)

    total_joint = 1
    for comp_dims in comps.values():
        comp_cap = math.prod(tensor_shape[d] for d in comp_dims)
        if len(comp_dims) == 1 and len(simp_tuples) <= 1 and not dim_dynamic[comp_dims[0]]:
            total_joint *= min(comp_cap, dim_distinct_out[comp_dims[0]])
            continue
        if any(dim_dynamic[d] for d in comp_dims):
            total_joint *= min(comp_cap, math.prod(dim_distinct_out[d] for d in comp_dims))
            continue

        comp_axes = sorted(set().union(*(dim_axes[d] for d in comp_dims)))
        comp_exts = [max(1, int(axis_window_extents.get(a, 1))) for a in comp_axes]
        comp_vol = math.prod(comp_exts) if comp_exts else 1
        if comp_vol * max(1, len(simp_tuples)) <= 65536:
            seen_coords: Set[Tuple[int, ...]] = set()
            if not comp_axes:
                env_empty: Dict[str, int] = {}
                for tup in simp_tuples:
                    vals = tuple(_eval_quasi_affine_index(tup[d], env_empty) for d in comp_dims)
                    if all(v is not None for v in vals):
                        seen_coords.add(vals)  # type: ignore[arg-type]
            else:
                for pt in itertools.product(*(range(w) for w in comp_exts)):
                    env = dict(zip(comp_axes, pt))
                    for tup in simp_tuples:
                        vals = tuple(_eval_quasi_affine_index(tup[d], env) for d in comp_dims)
                        if all(v is not None for v in vals):
                            seen_coords.add(vals)  # type: ignore[arg-type]
            comp_dist = min(comp_cap, max(1, len(seen_coords))) if seen_coords else 1
        else:
            marg_prod = math.prod(dim_distinct_out[d] for d in comp_dims)
            dom_upper = comp_vol * max(1, len(simp_tuples))
            comp_dist = min(comp_cap, marg_prod, max(1, dom_upper))
        total_joint *= comp_dist

    return min(cap_elems, max(1, total_joint))


def _build_access_relation(
    *,
    allocation_id: str,
    tensor_shape: Tuple[int, ...],
    tensor_strides_bits: Tuple[int, ...],
    signed_strides_bits: Optional[Tuple[int, ...]] = None,
    element_bits: int,
    origin_bits: int,
    index_tuples: Sequence[Tuple[IndexExpr, ...]],
    axis_window_extents: Mapping[str, int],
    loop_step_by_axis: Mapping[str, int],
    access_class: str,
    allocation_version: int = 0,
    wave_lane_mapping: Optional[Mapping[str, Any]] = None,
    movement_contract: str = "direct_register",
    cache_domain_id: str = "l2:0",
    precomputed_index_sites: Optional[Tuple[Mapping[str, Any], ...]] = None,
    storage_base: Optional[str] = None,
    segment_lengths: Tuple[Tuple[str, Tuple[int, ...]], ...] = (),
) -> Tuple[AccessRelation, Tuple[int, ...]]:
    """Derive exact AccessRelation and per-dimension minimum coordinate gaps."""
    rank = len(tensor_shape)
    eff_signed = signed_strides_bits if signed_strides_bits is not None else tensor_strides_bits
    eff_base = storage_base if storage_base is not None else allocation_id

    serialized_taps = (
        precomputed_index_sites
        if precomputed_index_sites is not None
        else _serialize_index_tuples(rank, index_tuples, eff_signed)
    )

    if rank == 0:
        ar0 = AccessRelation(
            allocation_id=allocation_id,
            tensor_shape=(),
            tensor_strides_bits=(),
            element_bits=element_bits,
            origin_bits=origin_bits,
            access_class=access_class,
            allocation_version=allocation_version,
            index_sites=tuple(serialized_taps),
            wave_lane_mapping=wave_lane_mapping,
            movement_contract=movement_contract,
            cache_domain_id=cache_domain_id,
            dim_distinct_counts=(),
            cta_distinct_elements=1,
            storage_base=eff_base,
            segment_lengths=segment_lengths,
        )
        return ar0, ()

    dim_strides_out: List[Tuple[Tuple[str, int], ...]] = []
    dim_divisors_out: List[Tuple[Tuple[str, int], ...]] = []
    dim_windows_out: List[int] = []
    dim_distinct_out: List[int] = []
    dim_steps_out: List[int] = []
    dim_gaps_out: List[int] = []

    for d in range(rank):
        d_cap = tensor_shape[d]
        d_exprs = [
            simplify_index(tup[d])
            for tup in index_tuples
            if d < len(tup)
        ]
        if not d_exprs:
            dim_strides_out.append(())
            dim_divisors_out.append(())
            w0 = min(1, d_cap)
            dim_windows_out.append(w0)
            dim_distinct_out.append(w0)
            dim_steps_out.append(0)
            dim_gaps_out.append(1)
            continue

        # 1. Purely affine across all tap sites -> exact Minkowski coordinate set U_d!
        aff_list = [_try_affine_index(ix) for ix in d_exprs]
        if all(a is not None for a in aff_list):
            typed_affs = [a for a in aff_list if a is not None]
            merged_coeffs: Dict[str, int] = {}
            for c_map, _ in typed_affs:
                for ax_n, c_val in c_map.items():
                    prev = merged_coeffs.get(ax_n)
                    if prev is None or abs(c_val) > abs(prev):
                        merged_coeffs[ax_n] = c_val

            win_d, dist_d, gap_d = _exact_1d_affine_projection(
                typed_affs,
                axis_window_extents,
                d_cap,
            )
            step_d = sum(
                loop_step_by_axis.get(ax_n, 0) * abs(c_val)
                for ax_n, c_val in merged_coeffs.items()
            )
            dim_strides_out.append(tuple(merged_coeffs.items()))
            dim_divisors_out.append(())
            dim_windows_out.append(win_d)
            dim_distinct_out.append(dist_d)
            dim_steps_out.append(step_d)
            dim_gaps_out.append(gap_d)
            continue

        # 2. FloorDivIndex (e.g. (i + 3) // 4 offset quotient, k // 8 sub-byte word, or k // G scale)
        if all(isinstance(ix, FloorDivIndex) for ix in d_exprs):
            fd0 = d_exprs[0]
            assert isinstance(fd0, FloorDivIndex)
            div_val = fd0.divisor
            inner_affs = [_try_affine_index(ix.expr) for ix in d_exprs if isinstance(ix, FloorDivIndex)]
            if all(ia is not None for ia in inner_affs) and inner_affs and div_val != 0:
                merged_c: Dict[str, int] = {}
                q_los: List[int] = []
                q_his: List[int] = []
                for ix_fd, ia in zip(d_exprs, inner_affs):
                    assert isinstance(ix_fd, FloorDivIndex) and ia is not None
                    c_map_i, off_i = ia
                    d_i = ix_fd.divisor
                    lo_inner = int(off_i)
                    hi_inner = int(off_i)
                    for ax_n, c_val in c_map_i.items():
                        prev = merged_c.get(ax_n)
                        if prev is None or abs(c_val) > abs(prev):
                            merged_c[ax_n] = c_val
                        span_ax = max(1, int(axis_window_extents.get(ax_n, 1))) - 1
                        if c_val >= 0:
                            hi_inner += int(c_val) * span_ax
                        else:
                            lo_inner += int(c_val) * span_ax
                    q_a = lo_inner // d_i
                    q_b = hi_inner // d_i
                    q_los.append(min(q_a, q_b))
                    q_his.append(max(q_a, q_b))

                raw_win = max(1, max(q_his) - min(q_los) + 1)
                fd_axes = sorted(merged_c.keys())
                fd_exts = [max(1, int(axis_window_extents.get(a, 1))) for a in fd_axes]
                fd_vol = math.prod(fd_exts) if fd_exts else 1
                gap_fd = 1
                if fd_vol * len(d_exprs) <= 65536:
                    vals_fd: Set[int] = set()
                    if not fd_axes:
                        for ix_fd in d_exprs:
                            v0 = _eval_quasi_affine_index(ix_fd, {})
                            if v0 is not None:
                                vals_fd.add(v0)
                    else:
                        for pt in itertools.product(*(range(w) for w in fd_exts)):
                            env_fd = dict(zip(fd_axes, pt))
                            for ix_fd in d_exprs:
                                v_pt = _eval_quasi_affine_index(ix_fd, env_fd)
                                if v_pt is not None:
                                    vals_fd.add(v_pt)
                    if vals_fd:
                        raw_win = max(1, max(vals_fd) - min(vals_fd) + 1)
                        raw_dist = len(vals_fd)
                        if len(vals_fd) >= 2:
                            ord_fd = sorted(vals_fd)
                            gap_fd = max(1, min(ord_fd[i + 1] - ord_fd[i] for i in range(len(ord_fd) - 1)))
                    else:
                        raw_dist = raw_win
                else:
                    if all(abs(c_v) <= abs(div_val) for c_v in merged_c.values()) and len(d_exprs) == 1:
                        raw_dist = raw_win
                    else:
                        raw_dist = min(raw_win, fd_vol * len(d_exprs))

                inner_step = sum(
                    loop_step_by_axis.get(ax_n, 0) * abs(c_val)
                    for ax_n, c_val in merged_c.items()
                )
                step_d = max(1, inner_step // abs(div_val)) if inner_step > 0 else 0
                w_clamped = min(d_cap, max(1, raw_win)) if d_cap > 0 else 0
                dist_clamped = min(d_cap, max(1, raw_dist)) if d_cap > 0 else 0
                dim_strides_out.append(tuple(merged_c.items()))
                dim_divisors_out.append(tuple((ax_n, div_val) for ax_n in merged_c))
                dim_windows_out.append(w_clamped)
                dim_distinct_out.append(dist_clamped)
                dim_steps_out.append(step_d)
                dim_gaps_out.append(gap_fd)
                continue

        # 3. General quasi-affine / ModIndex / block-paged or direct IndirectIndex / ValueToIndex
        strides_pairs: List[Tuple[str, int]] = []
        divisor_pairs: List[Tuple[str, int]] = []
        seen_s_axes: Set[str] = set()
        seen_d_axes: Set[Tuple[str, int]] = set()
        max_mod: Optional[int] = None
        block_page_size = 1

        for ix in d_exprs:
            if (
                isinstance(ix, AddIndex)
                and isinstance(ix.left, MulIndex)
                and isinstance(ix.left.left, ConstInt)
                and isinstance(ix.right, ModIndex)
            ):
                block_page_size = max(block_page_size, abs(ix.left.left.value))
            for node, _ in walk_ast_scoped(ix):
                if isinstance(node, LinearIndex):
                    for ax_n, c_val in node.terms:
                        if ax_n not in seen_s_axes:
                            seen_s_axes.add(ax_n)
                            strides_pairs.append((ax_n, c_val))
                elif isinstance(node, AxisRef):
                    if node.name not in seen_s_axes:
                        seen_s_axes.add(node.name)
                        strides_pairs.append((node.name, 1))
                elif isinstance(node, FloorDivIndex):
                    for ax_n in index_referenced_axes(node.expr):
                        if (ax_n, node.divisor) not in seen_d_axes:
                            seen_d_axes.add((ax_n, node.divisor))
                            divisor_pairs.append((ax_n, node.divisor))
                elif isinstance(node, ModIndex):
                    max_mod = node.modulus if max_mod is None else max(max_mod, node.modulus)

        ref_axes: List[str] = []
        for ix in d_exprs:
            for ax_n in index_referenced_axes(ix):
                if ax_n not in ref_axes:
                    ref_axes.append(ax_n)

        if max_mod is not None and all(isinstance(ix, ModIndex) for ix in d_exprs):
            inner_pts = math.prod(max(1, axis_window_extents.get(a, 1)) for a in ref_axes) if ref_axes else 1
            raw_win = min(max_mod, inner_pts)
        elif block_page_size > 1 and divisor_pairs:
            ax_p, div_p = divisor_pairs[0]
            w_p = max(1, axis_window_extents.get(ax_p, 1))
            n_pages = _ceil_div(w_p, div_p)
            raw_win = n_pages * block_page_size
        else:
            raw_win = math.prod(max(1, axis_window_extents.get(a, 1)) for a in ref_axes) if ref_axes else 1

        step_d = sum(loop_step_by_axis.get(a, 0) for a in ref_axes)
        raw_dist_gen = raw_win
        gap_gen = 1
        if not any(_index_has_dynamic_lookup(ix) for ix in d_exprs):
            gen_exts = [max(1, int(axis_window_extents.get(a, 1))) for a in ref_axes]
            gen_vol = math.prod(gen_exts) if gen_exts else 1
            if gen_vol * len(d_exprs) <= 65536:
                vals_gen: Set[int] = set()
                if not ref_axes:
                    for ix_g in d_exprs:
                        vg0 = _eval_quasi_affine_index(ix_g, {})
                        if vg0 is not None:
                            vals_gen.add(vg0)
                else:
                    for pt in itertools.product(*(range(w) for w in gen_exts)):
                        env_g = dict(zip(ref_axes, pt))
                        for ix_g in d_exprs:
                            vgp = _eval_quasi_affine_index(ix_g, env_g)
                            if vgp is not None:
                                vals_gen.add(vgp)
                if vals_gen:
                    raw_win = max(1, max(vals_gen) - min(vals_gen) + 1)
                    raw_dist_gen = len(vals_gen)
                    if len(vals_gen) >= 2:
                        ord_g = sorted(vals_gen)
                        gap_gen = max(1, min(ord_g[i + 1] - ord_g[i] for i in range(len(ord_g) - 1)))
        w_clamped = min(d_cap, max(1, raw_win)) if d_cap > 0 else 0
        dist_gen_clamped = min(d_cap, max(1, raw_dist_gen)) if d_cap > 0 else 0
        dim_strides_out.append(tuple(strides_pairs))
        dim_divisors_out.append(tuple(divisor_pairs))
        dim_windows_out.append(w_clamped)
        dim_distinct_out.append(dist_gen_clamped)
        dim_steps_out.append(step_d)
        dim_gaps_out.append(gap_gen)

    cta_dist_elems = _compute_exact_joint_cta_distinct_elements(
        tensor_shape=tensor_shape,
        index_tuples=index_tuples,
        axis_window_extents=axis_window_extents,
        dim_distinct_out=dim_distinct_out,
    )
    ar = AccessRelation(
        allocation_id=allocation_id,
        tensor_shape=tensor_shape,
        tensor_strides_bits=tensor_strides_bits,
        element_bits=element_bits,
        origin_bits=origin_bits,
        dim_axis_strides=tuple(dim_strides_out),
        dim_axis_divisors=tuple(dim_divisors_out),
        dim_window_extents=tuple(dim_windows_out),
        dim_loop_step=tuple(dim_steps_out),
        access_class=access_class,
        allocation_version=allocation_version,
        index_sites=tuple(serialized_taps),
        wave_lane_mapping=wave_lane_mapping,
        movement_contract=movement_contract,
        cache_domain_id=cache_domain_id,
        dim_distinct_counts=tuple(dim_distinct_out),
        cta_distinct_elements=cta_dist_elems,
        storage_base=eff_base,
        segment_lengths=segment_lengths,
    )
    return ar, tuple(dim_gaps_out)


@dataclass(frozen=True)
class _RegionAccessDescriptor:
    allocation_id: str
    direction: str
    ownership: str
    access_role: str
    shape: Tuple[int, ...]
    strides_bits: Tuple[int, ...]
    signed_strides_bits: Tuple[int, ...]
    element_bits: int
    origin_bits: int
    alignment_bytes: int
    index_tuples: Tuple[Tuple[IndexExpr, ...], ...]
    index_class: str
    has_indirect: bool
    indirect_depth: int
    contiguous_axis: Optional[str]
    referenced_axes: Tuple[str, ...]
    unique_bytes: int
    allocated_bytes: int
    allocation_version: int = 0
    serialized_index_sites: Optional[Tuple[Mapping[str, Any], ...]] = None
    storage_base: Optional[str] = None
    segment_lengths: Tuple[Tuple[str, Tuple[int, ...]], ...] = ()

    def __post_init__(self) -> None:
        if self.storage_base is None:
            object.__setattr__(self, "storage_base", self.allocation_id)
        if self.serialized_index_sites is None:
            object.__setattr__(
                self,
                "serialized_index_sites",
                _serialize_index_tuples(len(self.shape), self.index_tuples, self.signed_strides_bits),
            )


def _collect_region_io_descriptors(
    region_stmts: Tuple[int, ...],
    analyzed: AnalyzedWorkload,
    let_buffers: Mapping[Tuple[str, Optional[str]], _IntermediateBufferDesc],
    *,
    phase_stmts: Optional[Tuple[int, ...]] = None,
) -> Tuple[Tuple[_RegionAccessDescriptor, ...], Tuple[_RegionAccessDescriptor, ...]]:
    """Collect physical accesses of an execution phase with whole-region visibility.

    A value defined inside the region stays internal even when used in another
    phase. Tensor accesses, in contrast, belong only to their executing sites.
    """
    spec = analyzed.spec
    sites = region_stmts if phase_stmts is None else phase_stmts
    region_set = set(region_stmts)
    min_region_stmt = min(region_stmts)
    internal_let_names = {
        spec.body[s_idx].name
        for s_idx in region_stmts
        if isinstance(spec.body[s_idx], LetBinding)
    }
    internal_written_tensors = {
        spec.body[s_idx].tensor
        for s_idx in region_stmts
        if isinstance(spec.body[s_idx], StoreOutput)
    }

    # Compute allocation version before and after this region for updated persistent tensors
    prior_updates_by_tensor: Dict[str, int] = {}
    for s_prev in range(min_region_stmt):
        for wb in analyzed.statements[s_prev].writes_bases:
            prior_updates_by_tensor[wb] = prior_updates_by_tensor.get(wb, 0) + 1

    read_index_sites: Dict[str, List[Tuple[IndexExpr, ...]]] = {}
    table_index_sites: Dict[str, List[Tuple[IndexExpr, ...]]] = {}
    write_index_sites: Dict[str, List[Tuple[IndexExpr, ...]]] = {}
    update_index_sites: Dict[str, List[Tuple[IndexExpr, ...]]] = {}
    ext_var_sites: Dict[Tuple[str, Optional[str]], List[Tuple[IndexExpr, ...]]] = {}

    for s_idx in sites:
        stmt = spec.body[s_idx]
        if isinstance(stmt, Collective):
            continue
        for node, _ in walk_ast_scoped(stmt.expr, initial_axes=stmt.domain.axes):
            if isinstance(node, Load):
                if node.tensor in internal_written_tensors:
                    continue
                read_index_sites.setdefault(node.tensor, []).append(node.indices)
            elif isinstance(node, IndirectIndex):
                if node.table not in internal_written_tensors:
                    table_index_sites.setdefault(node.table, []).append(node.args)
            elif isinstance(node, Var):
                if node.name not in internal_let_names:
                    ext_var_sites.setdefault((node.name, None), []).append(node.indices)
            elif isinstance(node, StateAt):
                if node.scan_ref not in internal_let_names:
                    b_desc = let_buffers.get((node.scan_ref, node.slot))
                    if b_desc is not None:
                        if len(node.indices) == len(b_desc.shape):
                            ix_tup = node.indices
                        else:
                            n_outer = max(0, len(b_desc.shape) - len(node.indices))
                            outer_ix = tuple(AxisRef(a) for a in b_desc.axes[:n_outer])
                            ix_tup = outer_ix + node.indices
                        ext_var_sites.setdefault((node.scan_ref, node.slot), []).append(ix_tup)

        if isinstance(stmt, StoreOutput):
            for ix in stmt.indices:
                for node, _ in walk_ast_scoped(ix):
                    if isinstance(node, IndirectIndex) and node.table not in internal_written_tensors:
                        table_index_sites.setdefault(node.table, []).append(node.args)
            write_index_sites.setdefault(stmt.tensor, []).append(stmt.indices)
        elif isinstance(stmt, Update):
            for ix in stmt.indices:
                for node, _ in walk_ast_scoped(ix):
                    if isinstance(node, IndirectIndex) and node.table not in internal_written_tensors:
                        table_index_sites.setdefault(node.table, []).append(node.args)
            update_index_sites.setdefault(stmt.target, []).append(stmt.indices)

    acc_infos_by_key: Dict[Tuple[str, str], List[AccessInfo]] = {}
    for s_idx in sites:
        sa = analyzed.statements[s_idx]
        for ai in sa.accesses:
            acc_infos_by_key.setdefault((ai.tensor_name, ai.role), []).append(ai)

    reads: List[_RegionAccessDescriptor] = []
    writes: List[_RegionAccessDescriptor] = []

    def _make_tv_desc(
        t_name: str,
        role_key: str,
        direction: str,
        access_role: str,
        sites_list: Sequence[Tuple[IndexExpr, ...]],
        ver_offset: int = 0,
    ) -> _RegionAccessDescriptor:
        tv = analyzed.tensor_map[t_name]
        loc_shape = _local_tensor_shape(tv, analyzed)
        signed_strides = _local_tensor_signed_strides_bits(tv, loc_shape)
        mag_strides = _local_tensor_magnitude_strides_bits(signed_strides)
        eb = tv.element_bits()
        shard_f = 1
        if tv.ownership.sharding:
            for m_ax in tv.ownership.sharding:
                if m_ax is not None:
                    shard_f *= spec.mesh.axis_size(m_ax)

        infos = acc_infos_by_key.get((t_name, role_key), [])
        if infos:
            max_distinct = max(_ceil_div(ai.distinct_elements, shard_f) for ai in infos)
            idx_cls = infos[0].index_class
            has_ind = any(ai.has_indirect for ai in infos)
            ind_depth = max(ai.indirect_depth for ai in infos)
            contig_ax = infos[0].contiguous_axis
            ref_axes: List[str] = []
            for ai in infos:
                for a in ai.referenced_axes:
                    if a not in ref_axes:
                        ref_axes.append(a)
        else:
            max_distinct = math.prod(loc_shape) if loc_shape else 1
            idx_cls = "affine"
            has_ind = False
            ind_depth = 0
            contig_ax = None
            ref_axes = []

        cap_elems = math.prod(loc_shape) if loc_shape else 1
        cap_bytes = _ceil_div(cap_elems * eb, 8)
        uniq_bytes = min(cap_bytes, _ceil_div(max_distinct * eb, 8))
        own = (
            "persistent_state"
            if tv.role == "inout"
            else ("output" if tv.role == "output" else "input")
        )
        alloc_ver = prior_updates_by_tensor.get(t_name, 0) + ver_offset
        seg_pairs: List[Tuple[str, Tuple[int, ...]]] = []
        if analyzed.binding is not None:
            for ax_r in ref_axes:
                decl_r = analyzed.axis_map.get(ax_r)
                if isinstance(decl_r, SegmentedAxis) and ax_r in analyzed.binding.segment_lengths:
                    seg_pairs.append((ax_r, tuple(analyzed.binding.segment_lengths[ax_r])))
        return _RegionAccessDescriptor(
            allocation_id=t_name,
            direction=direction,
            ownership=own,
            access_role=access_role,
            shape=loc_shape,
            strides_bits=mag_strides,
            signed_strides_bits=signed_strides,
            element_bits=eb,
            origin_bits=tv.origin_bits,
            alignment_bytes=max(1, tv.effective_alignment_bytes() or tv.base_alignment_bytes),
            index_tuples=tuple(sites_list),
            index_class=idx_cls,
            has_indirect=has_ind,
            indirect_depth=ind_depth,
            contiguous_axis=contig_ax,
            referenced_axes=tuple(ref_axes),
            unique_bytes=uniq_bytes,
            allocated_bytes=max(uniq_bytes, cap_bytes),
            allocation_version=alloc_ver,
            storage_base=(tv.base if tv.base is not None else t_name),
            segment_lengths=tuple(seg_pairs),
        )

    for tbl_name, tbl_sites in table_index_sites.items():
        reads.append(_make_tv_desc(tbl_name, "indirect_table", "read", "metadata", tbl_sites, 0))

    for r_name, r_sites in read_index_sites.items():
        reads.append(_make_tv_desc(r_name, "read", "read", "payload", r_sites, 0))

    for key, v_sites in ext_var_sites.items():
        b_desc = let_buffers.get(key)
        if b_desc is None:
            continue
        ref_axes_v: List[str] = []
        for tup in v_sites:
            for ix in tup:
                for a in index_referenced_axes(ix):
                    if a not in ref_axes_v:
                        ref_axes_v.append(a)
        contig_v = b_desc.axes[-1] if b_desc.axes else None
        reads.append(
            _RegionAccessDescriptor(
                allocation_id=b_desc.allocation_id,
                direction="read",
                ownership="scratch",
                access_role="scratch",
                shape=b_desc.shape,
                strides_bits=b_desc.strides_bits,
                signed_strides_bits=b_desc.strides_bits,
                element_bits=b_desc.element_bits,
                origin_bits=0,
                alignment_bytes=128,
                index_tuples=tuple(v_sites) if v_sites else ((ConstInt(0),),),
                index_class="affine",
                has_indirect=False,
                indirect_depth=0,
                contiguous_axis=contig_v,
                referenced_axes=tuple(ref_axes_v),
                unique_bytes=b_desc.logical_bytes,
                allocated_bytes=b_desc.aligned_bytes,
                allocation_version=1,
            )
        )

    for w_name, w_sites in write_index_sites.items():
        writes.append(_make_tv_desc(w_name, "write", "write", "payload", w_sites, 1))

    for u_name, u_sites in update_index_sites.items():
        writes.append(_make_tv_desc(u_name, "update", "rmw", "payload", u_sites, 1))

    for s_idx in sites:
        stmt = spec.body[s_idx]
        if not isinstance(stmt, LetBinding):
            continue
        if isinstance(stmt.expr, Scan):
            for sl in stmt.expr.slots:
                b_desc = let_buffers.get((stmt.name, sl.name))
                if b_desc is None:
                    continue
                if any(c_idx not in region_set for c_idx in b_desc.consumer_stmts):
                    ix_tup = tuple(AxisRef(a) for a in b_desc.axes) if b_desc.axes else (ConstInt(0),)
                    writes.append(
                        _RegionAccessDescriptor(
                            allocation_id=b_desc.allocation_id,
                            direction="write",
                            ownership="scratch",
                            access_role="scratch",
                            shape=b_desc.shape,
                            strides_bits=b_desc.strides_bits,
                            signed_strides_bits=b_desc.strides_bits,
                            element_bits=b_desc.element_bits,
                            origin_bits=0,
                            alignment_bytes=128,
                            index_tuples=(ix_tup,),
                            index_class="affine",
                            has_indirect=False,
                            indirect_depth=0,
                            contiguous_axis=(b_desc.axes[-1] if b_desc.axes else None),
                            referenced_axes=b_desc.axes,
                            unique_bytes=b_desc.logical_bytes,
                            allocated_bytes=b_desc.aligned_bytes,
                            allocation_version=1,
                        )
                    )
        else:
            b_desc = let_buffers.get((stmt.name, None))
            if b_desc is not None and any(c_idx not in region_set for c_idx in b_desc.consumer_stmts):
                ix_tup = tuple(AxisRef(a) for a in b_desc.axes) if b_desc.axes else (ConstInt(0),)
                writes.append(
                    _RegionAccessDescriptor(
                        allocation_id=b_desc.allocation_id,
                        direction="write",
                        ownership="scratch",
                        access_role="scratch",
                        shape=b_desc.shape,
                        strides_bits=b_desc.strides_bits,
                        signed_strides_bits=b_desc.strides_bits,
                        element_bits=b_desc.element_bits,
                        origin_bits=0,
                        alignment_bytes=128,
                        index_tuples=(ix_tup,),
                        index_class="affine",
                        has_indirect=False,
                        indirect_depth=0,
                        contiguous_axis=(b_desc.axes[-1] if b_desc.axes else None),
                        referenced_axes=b_desc.axes,
                        unique_bytes=b_desc.logical_bytes,
                        allocated_bytes=b_desc.aligned_bytes,
                        allocation_version=1,
                    )
                )

    return tuple(reads), tuple(writes)


def _instantiate_memory_access(
    desc: _RegionAccessDescriptor,
    *,
    access_id: str,
    wave_width: int,
    threads_per_cta: int,
    productive_ctas: int,
    iterations: int,
    axis_window_extents: Mapping[str, int],
    loop_step_by_axis: Mapping[str, int],
    preferred_vec_bytes: int,
    direction_override: Optional[str] = None,
    issued_byte_scope: str = "per_cta_per_iteration",
    buffer_id: str = "",
    movement_contract: str = "direct_register",
    wave_replication_factor: int = 1,
    wave_axis_partitions: Tuple[int, ...] = (),
    explicit_issued_bytes_per_cta: Optional[int] = None,
) -> MemoryAccess:
    """Instantiate a MemoryAccess with exact distinct footprint, row-segment pitch, and wave-lane geometry."""
    ar_base, dim_gaps = _build_access_relation(
        allocation_id=desc.allocation_id,
        tensor_shape=desc.shape,
        tensor_strides_bits=desc.strides_bits,
        signed_strides_bits=desc.signed_strides_bits,
        element_bits=desc.element_bits,
        origin_bits=desc.origin_bits,
        index_tuples=desc.index_tuples,
        axis_window_extents=axis_window_extents,
        loop_step_by_axis=loop_step_by_axis,
        access_class=desc.index_class,
        allocation_version=desc.allocation_version,
        movement_contract=movement_contract,
        precomputed_index_sites=desc.serialized_index_sites,
        storage_base=desc.storage_base,
        segment_lengths=desc.segment_lengths,
    )

    elem_bytes = max(1, _ceil_div(desc.element_bits, 8))
    eff_dir = direction_override if direction_override is not None else desc.direction

    dist_elems = max(1, int(ar_base.cta_distinct_elements or 1))
    dist_bytes = max(elem_bytes, _ceil_div(dist_elems * desc.element_bits, 8))

    if explicit_issued_bytes_per_cta is not None:
        issued_bytes = max(0 if desc.unique_bytes == 0 else elem_bytes, int(explicit_issued_bytes_per_cta))
    elif desc.unique_bytes == 0:
        issued_bytes = 0
    elif issued_byte_scope == "per_cta_per_phase":
        min_per_cta = _ceil_div(desc.unique_bytes, max(1, productive_ctas))
        issued_bytes = max(dist_bytes * max(1, wave_replication_factor), min_per_cta)
    else:
        min_per_cta_iter = _ceil_div(
            desc.unique_bytes,
            max(1, productive_ctas * max(1, iterations)),
        )
        # The distinct projection may describe one wave. The global
        # coverage floor already describes all waves of a CTA.
        issued_bytes = max(dist_bytes * max(1, wave_replication_factor), min_per_cta_iter)

    # Identify innermost unit-stride dimension and true outer pitch between contiguous segments
    rank = len(desc.shape)
    contig_dim: Optional[int] = None
    for d in range(rank - 1, -1, -1):
        if desc.signed_strides_bits[d] == desc.element_bits and (not dim_gaps or dim_gaps[d] == 1):
            contig_dim = d
            break

    vec_bytes = elem_bytes
    if not desc.has_indirect and contig_dim is not None and desc.contiguous_axis is not None:
        contig_elems = max(1, ar_base.dim_distinct_counts[contig_dim])
        contig_span_b = max(elem_bytes, _ceil_div(contig_elems * desc.element_bits, 8))
        for cand_v in (16, 8, 4, 2, 1):
            if (
                cand_v <= preferred_vec_bytes
                and cand_v >= elem_bytes
                and cand_v % elem_bytes == 0
                and desc.alignment_bytes >= cand_v
                and contig_span_b >= cand_v
            ):
                vec_bytes = cand_v
                break
    else:
        contig_span_b = elem_bytes

    active_lanes = (
        0
        if issued_bytes == 0
        else min(wave_width, threads_per_cta, max(1, issued_bytes // vec_bytes))
    )

    # Compute byte pitch to the next outer accessed segment (> contig_span_b)
    row_pitch_b = 0
    has_outer_multi_row = False
    if rank >= 2:
        outer_pitches: List[int] = []
        for d in range(rank):
            if d == contig_dim:
                continue
            if ar_base.dim_distinct_counts[d] > 1:
                has_outer_multi_row = True
                gap_d = dim_gaps[d] if d < len(dim_gaps) else 1
                p_b = max(elem_bytes, _ceil_div(abs(desc.signed_strides_bits[d]) * gap_d, 8))
                if p_b > contig_span_b:
                    outer_pitches.append(p_b)
        if outer_pitches:
            row_pitch_b = min(outer_pitches)
        else:
            row_pitch_b = max(elem_bytes, _ceil_div(desc.strides_bits[0], 8))
    elif rank == 1:
        gap_0 = dim_gaps[0] if dim_gaps else 1
        if gap_0 > 1:
            row_pitch_b = max(elem_bytes, _ceil_div(abs(desc.signed_strides_bits[0]) * gap_0, 8))
        else:
            row_pitch_b = max(elem_bytes, _ceil_div(desc.shape[0] * desc.element_bits, 8))

    has_nonunit_coord_gap = any(
        (dim_gaps[d] > 1 and ar_base.dim_distinct_counts[d] > 1)
        for d in range(min(rank, len(dim_gaps)))
    )
    wave_step_bytes = active_lanes * vec_bytes
    spans_disjoint_rows = (
        has_outer_multi_row
        and wave_step_bytes > contig_span_b
        and row_pitch_b > contig_span_b
    )

    if desc.has_indirect:
        pat = "indirect_scatter" if eff_dir in {"write", "rmw"} else "indirect_gather"
        addr_dep = "pointer_chase" if desc.indirect_depth >= 2 else "indexed_lookup"
        gather_lines = min(
            max(1, active_lanes),
            max(1, ar_base.dim_window_extents[0] if ar_base.dim_window_extents else 4),
        )
    elif desc.contiguous_axis is None and len(desc.referenced_axes) == 0:
        pat = "broadcast"
        addr_dep = "independent"
        gather_lines = 1
    elif desc.contiguous_axis is None or contig_dim is None or has_nonunit_coord_gap or spans_disjoint_rows:
        pat = "strided" if dist_elems > 1 else "broadcast"
        addr_dep = "independent"
        gather_lines = 1
    else:
        pat = "contiguous"
        addr_dep = "independent"
        gather_lines = 1

    lanes_per_seg = max(1, min(max(1, active_lanes), contig_span_b // vec_bytes))
    segs_per_wave = _ceil_div(max(1, active_lanes), lanes_per_seg)
    wave_map_meta = {
        "active_lanes_per_wave": active_lanes,
        "vector_bytes_per_lane": vec_bytes,
        "contiguous_lanes_per_segment": lanes_per_seg,
        "segments_per_wave": segs_per_wave,
        "row_pitch_bytes": row_pitch_b,
        "wave_replication_factor": wave_replication_factor,
    }
    if wave_axis_partitions:
        wave_map_meta["wave_axis_partitions"] = wave_axis_partitions
        wave_map_meta["wave_width"] = wave_width
    ar = AccessRelation(
        allocation_id=ar_base.allocation_id,
        tensor_shape=ar_base.tensor_shape,
        tensor_strides_bits=ar_base.tensor_strides_bits,
        element_bits=ar_base.element_bits,
        origin_bits=ar_base.origin_bits,
        dim_axis_strides=ar_base.dim_axis_strides,
        dim_axis_divisors=ar_base.dim_axis_divisors,
        dim_window_extents=ar_base.dim_window_extents,
        dim_loop_step=ar_base.dim_loop_step,
        access_class=ar_base.access_class,
        allocation_version=ar_base.allocation_version,
        index_sites=ar_base.index_sites,
        wave_lane_mapping=wave_map_meta,
        movement_contract=movement_contract,
        cache_domain_id=ar_base.cache_domain_id,
        dim_distinct_counts=ar_base.dim_distinct_counts,
        cta_distinct_elements=ar_base.cta_distinct_elements,
        storage_base=ar_base.storage_base,
        segment_lengths=ar_base.segment_lengths,
    )

    eff_wave_stride = (
        segs_per_wave * row_pitch_b
        if (pat == "strided" and row_pitch_b > contig_span_b)
        else max(vec_bytes, active_lanes * vec_bytes)
    )

    return MemoryAccess(
        access_id=access_id,
        allocation_id=desc.allocation_id,
        direction=eff_dir,
        element_bytes=elem_bytes,
        vector_bytes_per_lane=vec_bytes,
        lane_address_pattern=pat,
        active_lanes_per_wave=active_lanes,
        row_pitch_bytes=row_pitch_b,
        cta_contiguous_span_bytes=max(vec_bytes, contig_span_b),
        wave_stride_bytes=eff_wave_stride,
        cta_stride_bytes=issued_bytes,
        unique_bytes=desc.unique_bytes,
        allocated_bytes=max(desc.unique_bytes, desc.allocated_bytes),
        issued_bytes_per_cta=issued_bytes,
        issued_byte_scope=issued_byte_scope,
        buffer_id=buffer_id,
        access_role=desc.access_role,
        independent_load_groups=1,
        cache_policy="default",
        is_indirect=desc.has_indirect,
        gather_unique_lines_per_wave=max(1, gather_lines),
        broadcast_factor=float(max(1, wave_replication_factor)),
        allocation_ownership=desc.ownership,
        address_dependency_kind=addr_dep,
        access_relation=ar,
    )


def _make_shared_stage_accesses(
    *,
    phase_id: str,
    operand_tag: str,
    buffer_id: str,
    element_bytes: int,
    tile_bytes: int,
    allocated_smem_bytes: int,
    wave_read_bytes: int,
    wave_width: int,
    threads_per_cta: int,
) -> Tuple[MemoryAccess, MemoryAccess]:
    """Create explicit `(shared_write, shared_read)` MemoryAccesses for staged shared-memory reuse."""
    vec_w = 16 if (tile_bytes >= 16 and 16 % element_bytes == 0) else max(4, element_bytes)
    if vec_w % element_bytes != 0:
        vec_w = element_bytes
    lanes_w = min(wave_width, threads_per_cta, max(1, tile_bytes // vec_w))
    lanes_r = min(wave_width, threads_per_cta, max(1, wave_read_bytes // vec_w))
    cap_b = max(tile_bytes, allocated_smem_bytes)

    smem_w = MemoryAccess(
        access_id=f"{phase_id}_smem_write_{operand_tag}",
        allocation_id=buffer_id,
        direction="shared_write",
        element_bytes=element_bytes,
        vector_bytes_per_lane=vec_w,
        lane_address_pattern="contiguous",
        active_lanes_per_wave=lanes_w,
        cta_contiguous_span_bytes=max(vec_w, tile_bytes),
        wave_stride_bytes=lanes_w * vec_w,
        cta_stride_bytes=tile_bytes,
        unique_bytes=tile_bytes,
        allocated_bytes=cap_b,
        issued_bytes_per_cta=tile_bytes,
        issued_byte_scope="per_cta_per_iteration",
        buffer_id=buffer_id,
        access_role="payload",
        allocation_ownership="scratch",
    )
    smem_r = MemoryAccess(
        access_id=f"{phase_id}_smem_read_{operand_tag}",
        allocation_id=buffer_id,
        direction="shared_read",
        element_bytes=element_bytes,
        vector_bytes_per_lane=vec_w,
        lane_address_pattern="contiguous",
        active_lanes_per_wave=lanes_r,
        cta_contiguous_span_bytes=max(vec_w, tile_bytes),
        wave_stride_bytes=lanes_r * vec_w,
        cta_stride_bytes=wave_read_bytes,
        unique_bytes=tile_bytes,
        allocated_bytes=cap_b,
        issued_bytes_per_cta=wave_read_bytes,
        issued_byte_scope="per_cta_per_iteration",
        buffer_id=buffer_id,
        access_role="payload",
        allocation_ownership="scratch",
    )
    return smem_w, smem_r


# ---------------------------------------------------------------------------
# SIMT & Reduction-Combine Instruction Synthesis
# ---------------------------------------------------------------------------


def _make_combine_instruction_group(
    *,
    group_id: str,
    combine_op: str,
    count_per_wave: float,
    acc_dtype: DType,
    dependency_depth: int,
    hw_caps: ExtractedHardwareCapabilities,
) -> InstructionGroup:
    """Synthesize exact reduction/merge combine InstructionGroup matching `combine_op` and `acc_dtype`."""
    comb = combine_op.strip().lower()
    simt_set = {k.lower() for k in hw_caps.supported_simt_keys}
    is_int = acc_dtype.is_integer

    if is_int:
        dt_str = "uint32" if acc_dtype in {DType.UINT8, DType.UINT16, DType.UINT32, DType.UINT64} else "int32"
        if comb in simt_set:
            op_cls = comb
        elif comb == "sum":
            op_cls = "add"
        elif comb == "prod":
            op_cls = "mul" if ("int32_mul" in simt_set or "mul" in simt_set) else "int_alu"
        else:
            # max, min, and, or, xor on integer pipe
            op_cls = "int_alu"
    else:
        fp_canon = _canon_dtype_str(acc_dtype.value)
        if fp_canon == "fp16" and "fp16x2_fma" in simt_set:
            dt_str = "fp16"
        elif fp_canon == "bf16" and "bf16_fma" in simt_set:
            dt_str = "bf16"
        else:
            dt_str = "fp32"

        if comb in simt_set:
            op_cls = comb
        elif comb == "sum":
            op_cls = "add" if dt_str == "fp32" else "vector_fp"
        elif comb == "prod":
            op_cls = "mul" if dt_str == "fp32" else "vector_fp"
        else:
            # max, min on floating-point compare-select vector pipe
            op_cls = "vector_fp"

    return InstructionGroup(
        group_id=group_id,
        op_class=op_cls,
        count_per_wave=max(1e-6, float(count_per_wave)),
        unit_kind="lane_step",
        dtype=dt_str,
        dependency_depth=max(1, dependency_depth),
        resource_hint=f"combine:{comb}",
    )


def _synthesize_simt_instructions(
    op_counts: Mapping[str, float],
    *,
    phase_prefix: str,
    denom_waves: float,
    working_fp_dtype: str,
    hw_caps: ExtractedHardwareCapabilities,
    dependency_depth: int = 1,
    skip_contraction_flops: bool = True,
) -> Tuple[InstructionGroup, ...]:
    """Map target-independent logical op counts onto supported HardwareProfile instruction groups."""
    simt_set = {k.lower() for k in hw_caps.supported_simt_keys}
    groups: List[InstructionGroup] = []
    denom_wave = max(1.0, denom_waves)
    denom_lane = max(1.0, denom_waves * float(hw_caps.wave_width))

    fp_dt = _canon_dtype_str(working_fp_dtype)
    if fp_dt not in {"fp32", "fp16", "bf16"}:
        fp_dt = "fp32"

    fma_math_ops = float(op_counts.get("fma", 0.0))
    if not skip_contraction_flops:
        fma_math_ops += float(op_counts.get("contraction_flops", 0.0))

    vec_fp_ops = sum(
        float(op_counts.get(k, 0.0))
        for k in ("add", "mul", "max_min", "neg_abs", "cmp")
    )
    div_ops = float(op_counts.get("div", 0.0)) + float(op_counts.get("rcp", 0.0))
    rsqrt_ops = float(op_counts.get("rsqrt", 0.0)) + float(op_counts.get("sqrt", 0.0))
    if div_ops > 0.0:
        if "sfu_rcp" in simt_set:
            groups.append(
                InstructionGroup(
                    group_id=f"{phase_prefix}_sfu_rcp",
                    op_class="sfu_rcp",
                    count_per_wave=div_ops / denom_lane,
                    unit_kind="lane_step",
                    dtype="fp32",
                    dependency_depth=max(1, dependency_depth),
                )
            )
        elif "sfu_rsqrt" in simt_set:
            rsqrt_ops += div_ops
            vec_fp_ops += div_ops
        else:
            vec_fp_ops += 2.0 * div_ops

    if fma_math_ops > 0.0:
        fma_dt = fp_dt if (
            (fp_dt == "fp16" and "fp16x2_fma" in simt_set)
            or (fp_dt == "bf16" and "bf16_fma" in simt_set)
        ) else "fp32"
        groups.append(
            InstructionGroup(
                group_id=f"{phase_prefix}_fma",
                op_class="fma",
                count_per_wave=fma_math_ops / denom_wave,
                unit_kind="math_op",
                dtype=fma_dt,
                dependency_depth=max(1, dependency_depth),
            )
        )

    if vec_fp_ops > 0.0:
        alu_dt = fp_dt if (
            (fp_dt == "fp16" and "fp16x2_fma" in simt_set)
            or (fp_dt == "bf16" and "bf16_fma" in simt_set)
        ) else "fp32"
        groups.append(
            InstructionGroup(
                group_id=f"{phase_prefix}_fp_alu",
                op_class="vector_fp",
                count_per_wave=vec_fp_ops / denom_lane,
                unit_kind="lane_step",
                dtype=alu_dt,
                dependency_depth=max(1, dependency_depth),
            )
        )

    exp_ops = sum(float(op_counts.get(k, 0.0)) for k in ("exp", "log", "trig"))
    if exp_ops > 0.0:
        op_cls = "sfu_exp2" if "sfu_exp2" in simt_set else "fma"
        groups.append(
            InstructionGroup(
                group_id=f"{phase_prefix}_sfu_exp",
                op_class=op_cls,
                count_per_wave=exp_ops / denom_lane,
                unit_kind="lane_step",
                dtype="fp32",
                dependency_depth=1,
            )
        )

    if rsqrt_ops > 0.0:
        op_cls = "sfu_rsqrt" if "sfu_rsqrt" in simt_set else "fma"
        groups.append(
            InstructionGroup(
                group_id=f"{phase_prefix}_sfu_rsqrt",
                op_class=op_cls,
                count_per_wave=rsqrt_ops / denom_lane,
                unit_kind="lane_step",
                dtype="fp32",
                dependency_depth=1,
            )
        )

    tanh_ops = float(op_counts.get("tanh", 0.0))
    if tanh_ops > 0.0:
        op_cls = "sfu_tanh" if "sfu_tanh" in simt_set else "fma"
        groups.append(
            InstructionGroup(
                group_id=f"{phase_prefix}_sfu_tanh",
                op_class=op_cls,
                count_per_wave=tanh_ops / denom_lane,
                unit_kind="lane_step",
                dtype="fp32",
                dependency_depth=1,
            )
        )

    unpack_ops = float(op_counts.get("bit_extract", 0.0)) + float(op_counts.get("sign_extend", 0.0))
    if unpack_ops > 0.0:
        op_cls = "int32_bit_unpack" if "int32_bit_unpack" in simt_set else "int32_add"
        groups.append(
            InstructionGroup(
                group_id=f"{phase_prefix}_bit_unpack",
                op_class=op_cls,
                count_per_wave=unpack_ops / denom_lane,
                unit_kind="lane_step",
                dtype="int32",
                dependency_depth=1,
            )
        )

    cast_ops = float(op_counts.get("cast", 0.0))
    if cast_ops > 0.0:
        if fp_dt == "bf16" and "cvt_bf16_to_f32" in simt_set:
            c_cls, c_dt = "cvt_bf16_to_f32", "bf16"
        elif fp_dt == "fp16" and "cvt_f16_to_f32" in simt_set:
            c_cls, c_dt = "cvt_f16_to_f32", "fp16"
        else:
            c_cls, c_dt = "vector_fp", "fp32"
        groups.append(
            InstructionGroup(
                group_id=f"{phase_prefix}_cast",
                op_class=c_cls,
                count_per_wave=cast_ops / denom_lane,
                unit_kind="lane_step",
                dtype=c_dt,
                dependency_depth=1,
            )
        )

    int_alu_ops = sum(
        float(op_counts.get(k, 0.0)) for k in ("int_alu", "index_alu", "value_to_index")
    )
    if int_alu_ops > 0.0:
        groups.append(
            InstructionGroup(
                group_id=f"{phase_prefix}_int_alu",
                op_class="int32_add",
                count_per_wave=int_alu_ops / denom_lane,
                unit_kind="lane_step",
                dtype="int32",
                dependency_depth=1,
            )
        )

    int_mul_ops = float(op_counts.get("int_mul", 0.0))
    if int_mul_ops > 0.0:
        op_cls = "int32_mul" if "int32_mul" in simt_set else "int32_add"
        groups.append(
            InstructionGroup(
                group_id=f"{phase_prefix}_int_mul",
                op_class=op_cls,
                count_per_wave=int_mul_ops / denom_lane,
                unit_kind="lane_step",
                dtype="int32",
                dependency_depth=1,
            )
        )

    if not groups:
        groups.append(
            InstructionGroup(
                group_id=f"{phase_prefix}_addr_step",
                op_class="int32_add",
                count_per_wave=1.0,
                unit_kind="lane_step",
                dtype="int32",
                dependency_depth=1,
            )
        )

    return tuple(groups)


# ---------------------------------------------------------------------------
# Reusable Physical Tiling, Wave Decomposition & Realization Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _RegionScheduleOption:
    kernels: Tuple[KernelPlan, ...]
    internal_temporaries: Tuple[TemporaryAllocation, ...]
    output_events: Tuple[Tuple[str, str, str], ...]
    local_rewrites: Tuple[Rewrite, ...]
    obligations: Tuple[RealizationObligation, ...]
    strategy_tag: str
    params: Mapping[str, Any]


def _merge_region_op_counts(
    region_stmts: Sequence[int],
    analyzed: AnalyzedWorkload,
) -> Dict[str, float]:
    merged: Dict[str, float] = {}
    for s_idx in region_stmts:
        for k, v in analyzed.statements[s_idx].logical_op_counts.items():
            merged[k] = merged.get(k, 0.0) + float(v)
    return merged


def _decompose_tile_over_axes(
    axes: Tuple[str, ...],
    total_tile: int,
    analyzed: AnalyzedWorkload,
) -> Tuple[Tuple[str, ...], Tuple[int, ...], Tuple[int, ...]]:
    """Distribute `total_tile` over `axes` (innermost first), returning `(axes, grid_dims, tile_dims)`."""
    if not axes:
        return (), (), ()
    rem = max(1, total_tile)
    tile_dims = [1] * len(axes)
    grid_dims = [1] * len(axes)
    for idx in range(len(axes) - 1, -1, -1):
        ext = max(1, analyzed.axis_map[axes[idx]].extent)
        t_d = min(ext, rem)
        tile_dims[idx] = max(1, t_d)
        grid_dims[idx] = _ceil_div(ext, tile_dims[idx])
        rem = max(1, rem // tile_dims[idx])
    return axes, tuple(grid_dims), tuple(tile_dims)


def _active_bounds_and_segment_ref(
    task_axes: Tuple[str, ...],
    analyzed: AnalyzedWorkload,
) -> Tuple[Tuple[Tuple[int, int], ...], Optional[str], Tuple[Tuple[str, Tuple[int, ...]], ...]]:
    bounds: List[Tuple[int, int]] = []
    seg_ref: Optional[str] = None
    seg_lens_out: List[Tuple[str, Tuple[int, ...]]] = []
    for ax_n in task_axes:
        decl = analyzed.axis_map.get(ax_n)
        if isinstance(decl, SegmentedAxis):
            if seg_ref is None:
                seg_ref = ax_n
            if analyzed.binding is not None and ax_n in analyzed.binding.segment_lengths:
                lens = tuple(analyzed.binding.segment_lengths[ax_n])
                seg_lens_out.append((ax_n, lens))
                hi = max(lens) if lens else 0
            else:
                hi = decl.extent
            bounds.append((0, hi))
        elif decl is not None:
            bounds.append((0, decl.extent))
        else:
            bounds.append((0, 1))
    return tuple(bounds), seg_ref, tuple(seg_lens_out)


def _make_task_mapping(
    *,
    task_axes: Tuple[str, ...],
    task_grid_shape: Tuple[int, ...],
    tile_extents: Tuple[int, ...],
    analyzed: AnalyzedWorkload,
    order: str = "lexicographic",
    swizzle_group_size: int = 1,
    swizzle_major_axis: int = 0,
    swizzle_minor_axis: Optional[int] = None,
    split_axis: Optional[str] = None,
    split_factor: int = 1,
    split_order: str = "split_inner",
) -> TaskMapping:
    adb, seg_ref, seg_lens = _active_bounds_and_segment_ref(task_axes, analyzed)
    return TaskMapping(
        task_axes=task_axes,
        task_grid_shape=task_grid_shape,
        tile_extents=tile_extents,
        order=order,
        swizzle_group_size=swizzle_group_size,
        swizzle_major_axis=swizzle_major_axis,
        split_axis=split_axis,
        split_factor=split_factor,
        swizzle_minor_axis=swizzle_minor_axis,
        split_order=split_order,
        active_domain_bounds=adb,
        segment_binding_ref=seg_ref,
        segment_lengths=seg_lens,
    )


def _compute_productive_ctas_for_axes(
    task_axes: Tuple[str, ...],
    task_grid_shape: Tuple[int, ...],
    tile_extents: Tuple[int, ...],
    split_factor: int,
    analyzed: AnalyzedWorkload,
    active_domain_points: int,
) -> int:
    total_launched = math.prod(task_grid_shape) * split_factor if task_grid_shape else split_factor
    if active_domain_points <= 0:
        return 0
    if analyzed.binding is None:
        return max(1, total_launched)

    prod_tasks = 1
    used_seg = False
    for ax_n, g_d, t_d in zip(task_axes, task_grid_shape, tile_extents):
        decl = analyzed.axis_map.get(ax_n)
        if isinstance(decl, SegmentedAxis) and ax_n in analyzed.binding.segment_lengths and not used_seg:
            used_seg = True
            lengths = analyzed.binding.segment_lengths[ax_n]
            seg_tiles = sum(_ceil_div(L, t_d) for L in lengths if L > 0)
            if seg_tiles == 0:
                return 0
            parent_vol = math.prod(analyzed.axis_map[p].extent for p in decl.parent_axes) if decl.parent_axes else 1
            other_grid = max(1, (math.prod(task_grid_shape) // max(1, g_d * parent_vol)))
            return min(total_launched, max(1, seg_tiles * other_grid * split_factor))
        prod_tasks *= g_d
    return min(total_launched, max(1, prod_tasks * split_factor))


def _pack_3d_grid(task_grid_shape: Tuple[int, ...], split_factor: int = 1) -> Tuple[int, int, int]:
    dims = [d for d in task_grid_shape if d > 0]
    if split_factor > 1:
        dims.append(split_factor)
    if not dims:
        return (1, 1, 1)
    if len(dims) == 1:
        return (dims[0], 1, 1)
    if len(dims) == 2:
        return (dims[0], dims[1], 1)
    outer = 1
    for d in dims[2:]:
        outer *= d
    return (dims[0], dims[1], outer)


def _factor_wave_grid_2d(
    waves_cta: int,
    tm: int,
    tn: int,
    atom_m: int,
    atom_n: int,
) -> Tuple[int, int]:
    """Factor `waves_cta = wm * wn` into a balanced 2D wave subtile grid over `(tm, tn)`."""
    max_wm = max(1, tm // max(1, atom_m))
    max_wn = max(1, tn // max(1, atom_n))
    best_pair = (1, waves_cta)
    best_cost = float("inf")

    for wm in range(1, waves_cta + 1):
        if waves_cta % wm != 0:
            continue
        wn = waves_cta // wm
        penalty = 0.0
        if wm > max_wm:
            penalty += 1000.0 * float(wm - max_wm)
        if wn > max_wn:
            penalty += 1000.0 * float(wn - max_wn)
        sub_m = float(tm) / float(wm)
        sub_n = float(tn) / float(wn)
        cost = penalty + sub_m + sub_n + 0.01 * abs(sub_m - sub_n)
        if cost < best_cost:
            best_cost = cost
            best_pair = (wm, wn)
    return best_pair


def _wave_partitions(
    axes: Tuple[str, ...],
    tile: Tuple[int, ...],
    groups: Sequence[Tuple[Tuple[str, ...], Tuple[int, ...], int]],
) -> Tuple[int, ...]:
    """Prove that the wave rectangles partition the CTA in task-axis order.

    A flattened tile can cross an inner-axis boundary. Do not claim a
    rectangular decomposition when clipping or a remainder changes its shape.
    """
    factors = dict.fromkeys(axes, 1)
    spans = dict(zip(axes, tile))
    for dims, wave_tile, count in groups:
        product = 1
        for name, step in zip(dims, wave_tile):
            if name not in spans or step <= 0 or spans[name] % step:
                return ()
            parts = spans[name] // step
            factors[name] = parts
            product *= parts
        if product != count:
            return ()
    return tuple(factors[a] for a in axes)


def _statement_result_name(stmt: Statement, s_idx: int) -> str:
    if isinstance(stmt, StoreOutput):
        return stmt.tensor
    if isinstance(stmt, LetBinding):
        return stmt.name
    if isinstance(stmt, Update):
        return stmt.target
    if isinstance(stmt, Collective):
        return stmt.output_ref
    return f"stmt_{s_idx}"


def _build_region_obligations(
    region_stmts: Tuple[int, ...],
    analyzed: AnalyzedWorkload,
    kernels: Sequence[KernelPlan],
    local_rewrites: Sequence[Rewrite],
    *,
    per_contraction_phase_ids: Optional[Mapping[Tuple[int, int], Tuple[str, ...]]] = None,
) -> Tuple[RealizationObligation, ...]:
    """Construct complete semantic-to-physical RealizationObligation records for a lowered region."""
    internally_written = {
        analyzed.spec.body[s].tensor
        for s in region_stmts
        if isinstance(analyzed.spec.body[s], StoreOutput)
    }
    k_ids = tuple(kp.kernel_id for kp in kernels)
    p_ids = tuple(f"{kp.kernel_id}:{ph.phase_id}" for kp in kernels for ph in kp.all_phases)
    cert_ids = tuple(f"{rw.rule_id}@{rw.site_id}" for rw in local_rewrites)
    acc_pol = analyzed.spec.numerics.accumulation

    obls: List[RealizationObligation] = []
    for s_idx in region_stmts:
        sa = analyzed.statements[s_idx]
        stmt = analyzed.spec.body[s_idx]
        res_name = _statement_result_name(stmt, s_idx)
        ext_ins = tuple(
            dict.fromkeys(
                ai.tensor_name
                for ai in sa.accesses
                if ai.role in ("read", "indirect_table")
                and ai.tensor_name not in internally_written
                and ai.tensor_name in analyzed.tensor_map
                and analyzed.tensor_map[ai.tensor_name].role != "output"
                and ai.cardinality.lower_bound > 0
            )
        )

        if sa.contractions:
            for c_ord, c_info in enumerate(sa.contractions):
                _, eff_k_ext, eff_macs, fold_node = _effective_contraction_reduction(c_info, c_ord, analyzed)
                fold_tensors: Set[str] = set()
                if fold_node is not None:
                    for fn_node, _ in walk_ast_scoped(fold_node):
                        if isinstance(fn_node, Load):
                            fold_tensors.add(fn_node.tensor)
                        elif isinstance(fn_node, IndirectIndex):
                            fold_tensors.add(fn_node.table)
                if fold_tensors:
                    c_in = tuple(t for t in ext_ins if t in fold_tensors)
                else:
                    c_in = tuple(
                        t for t in ext_ins
                        if (not (c_info.lhs_refs or c_info.rhs_refs))
                        or t in set(c_info.lhs_refs) | set(c_info.rhs_refs)
                        or any(ai.tensor_name == t and ai.role == "indirect_table" for ai in sa.accesses)
                    )
                c_reassoc = _is_contraction_reassoc_permitted(c_info, analyzed.spec.numerics)
                c_assoc = (
                    ReductionAssociationContract.permutable(
                        allow_split=bool(c_reassoc and acc_pol.allow_split_reduction)
                    )
                    if c_reassoc
                    else ReductionAssociationContract.fixed_order()
                )
                site_pids = (
                    per_contraction_phase_ids[(s_idx, c_ord)]
                    if (per_contraction_phase_ids is not None and (s_idx, c_ord) in per_contraction_phase_ids)
                    else p_ids
                )
                obls.append(
                    RealizationObligation(
                        semantic_site_id=f"stmt:{s_idx}:contraction:{c_ord}",
                        statement_index=s_idx,
                        result_name=res_name,
                        required_domain_points=sa.domain_stats.active_points,
                        required_reduction_points=(eff_k_ext if sa.domain_stats.active_points > 0 else 0),
                        input_tensor_names=c_in,
                        physical_kernel_ids=k_ids,
                        physical_phase_ids=site_pids,
                        expected_combine_op="sum",
                        expected_min_compute_ops=(2.0 * float(eff_macs) if sa.domain_stats.active_points > 0 else 0.0),
                        transformation_certificate_ids=cert_ids,
                        reduction_association=c_assoc,
                    )
                )
            continue

        non_con_reds = [r for r in sa.reductions if not r.is_contraction]
        if non_con_reds:
            for r_ord, r_info in enumerate(non_con_reds):
                min_ops = float(max(0, r_info.active_points - r_info.parallel_volume))
                r_reassoc = _is_reduction_reassoc_permitted(r_info, analyzed.spec.numerics)
                r_assoc = (
                    ReductionAssociationContract.permutable(
                        allow_split=bool(r_reassoc and acc_pol.allow_split_reduction)
                    )
                    if r_reassoc
                    else ReductionAssociationContract.fixed_order()
                )
                obls.append(
                    RealizationObligation(
                        semantic_site_id=f"stmt:{s_idx}:reduction:{r_ord}",
                        statement_index=s_idx,
                        result_name=res_name,
                        required_domain_points=sa.domain_stats.active_points,
                        required_reduction_points=(r_info.reduction_volume if sa.domain_stats.active_points > 0 else 0),
                        input_tensor_names=ext_ins,
                        physical_kernel_ids=k_ids,
                        physical_phase_ids=p_ids,
                        expected_combine_op=r_info.combine,
                        expected_min_compute_ops=min_ops,
                        transformation_certificate_ids=cert_ids,
                        reduction_association=r_assoc,
                    )
                )
            continue

        if sa.scans:
            sc0 = sa.scans[0]
            steps_req = int(sc0.active_steps.lower_bound) if sa.domain_stats.active_points > 0 else 0
            obls.append(
                RealizationObligation(
                    semantic_site_id=f"stmt:{s_idx}:scan:0",
                    statement_index=s_idx,
                    result_name=res_name,
                    required_domain_points=sa.domain_stats.active_points,
                    required_reduction_points=steps_req,
                    input_tensor_names=ext_ins,
                    physical_kernel_ids=k_ids,
                    physical_phase_ids=p_ids,
                    expected_combine_op=None,
                    expected_min_compute_ops=float(steps_req),
                    transformation_certificate_ids=cert_ids,
                )
            )
            continue

        obls.append(
            RealizationObligation(
                semantic_site_id=f"stmt:{s_idx}:domain:0",
                statement_index=s_idx,
                result_name=res_name,
                required_domain_points=sa.domain_stats.active_points,
                required_reduction_points=1 if sa.domain_stats.active_points > 0 else 0,
                input_tensor_names=ext_ins,
                physical_kernel_ids=k_ids,
                physical_phase_ids=p_ids,
                expected_combine_op=None,
                expected_min_compute_ops=0.0,
                transformation_certificate_ids=cert_ids,
            )
        )

    return tuple(obls)


def _lower_empty_region(
    region_idx: int,
    region_stmts: Tuple[int, ...],
    analyzed: AnalyzedWorkload,
    hw_caps: ExtractedHardwareCapabilities,
    let_buffers: Mapping[Tuple[str, Optional[str]], _IntermediateBufferDesc],
) -> List[_RegionScheduleOption]:
    """Emit a single canonical 0-productive-CTA no-op schedule for an all-empty region."""
    _, writes = _collect_region_io_descriptors(region_stmts, analyzed, let_buffers)
    live_output_names = {tv.name for tv in analyzed.spec.tensors if tv.role in ("output", "inout")}
    primary_sa = analyzed.statements[region_stmts[-1]]
    dom_axes = primary_sa.domain_stats.axes
    if dom_axes:
        t_axes = dom_axes
        t_grid = tuple(1 for _ in dom_axes)
        t_tiles = tuple(max(1, analyzed.axis_map[a].extent) for a in dom_axes)
    else:
        ax0 = analyzed.spec.all_axes()[0].name if analyzed.spec.all_axes() else "empty_axis"
        t_axes, t_grid, t_tiles = (ax0,), (1,), (1,)

    threads = min(hw_caps.max_threads_per_block, hw_caps.wave_width)
    tm = _make_task_mapping(
        task_axes=t_axes,
        task_grid_shape=t_grid,
        tile_extents=t_tiles,
        analyzed=analyzed,
    )
    grid = GridPlan(
        grid_shape=(1, 1, 1),
        threads_per_cta=threads,
        logical_task_shape=t_grid,
        productive_ctas=0,
        cta_index_mapping="row_fastest",
        active_predicate_fraction=1e-4,
        task_mapping=tm,
    )

    k_id = f"r{region_idx}_k0_empty"
    p_id = f"{k_id}_noop_phase"
    ax_win = {a: 1 for a in t_axes}
    mems: List[MemoryAccess] = []
    prod_tensors: List[str] = []
    out_events: List[Tuple[str, str, str]] = []

    for w_idx, w_desc in enumerate(writes):
        zero_desc = _RegionAccessDescriptor(
            allocation_id=w_desc.allocation_id,
            direction=w_desc.direction,
            ownership=w_desc.ownership,
            access_role=w_desc.access_role,
            shape=w_desc.shape,
            strides_bits=w_desc.strides_bits,
            signed_strides_bits=w_desc.signed_strides_bits,
            element_bits=w_desc.element_bits,
            origin_bits=w_desc.origin_bits,
            alignment_bytes=w_desc.alignment_bytes,
            index_tuples=w_desc.index_tuples,
            index_class=w_desc.index_class,
            has_indirect=w_desc.has_indirect,
            indirect_depth=w_desc.indirect_depth,
            contiguous_axis=w_desc.contiguous_axis,
            referenced_axes=w_desc.referenced_axes,
            unique_bytes=0,
            allocated_bytes=w_desc.allocated_bytes,
            allocation_version=w_desc.allocation_version,
        )
        mw = _instantiate_memory_access(
            zero_desc,
            access_id=f"{p_id}_write_{w_idx}",
            wave_width=hw_caps.wave_width,
            threads_per_cta=threads,
            productive_ctas=0,
            iterations=0,
            axis_window_extents=ax_win,
            loop_step_by_axis={},
            preferred_vec_bytes=4,
            issued_byte_scope="per_cta_per_phase",
            explicit_issued_bytes_per_cta=0,
        )
        mems.append(mw)
        if w_desc.allocation_id in live_output_names:
            if w_desc.allocation_id not in prod_tensors:
                prod_tensors.append(w_desc.allocation_id)
            out_events.append((w_desc.allocation_id, k_id, p_id))

    phase = LoopPhase(
        phase_id=p_id,
        iterations=0,
        instructions=(
            InstructionGroup(
                group_id=f"{p_id}_noop",
                op_class="int32_add",
                count_per_wave=0.0,
                unit_kind="lane_step",
                dtype="int32",
                dependency_depth=0,
            ),
        ),
        memory_accesses=tuple(mems),
    )
    kp = KernelPlan(
        kernel_id=k_id,
        role="single",
        grid=grid,
        live_values=LiveValueEstimate(2, 2, 0, 0, 2, 2, working_dtype="fp32"),
        loop_phases=(phase,),
        produced_tensors=tuple(prod_tensors),
    )
    obls = _build_region_obligations(region_stmts, analyzed, (kp,), ())
    return [
        _RegionScheduleOption(
            kernels=(kp,),
            internal_temporaries=(),
            output_events=tuple(out_events),
            local_rewrites=(),
            obligations=obls,
            strategy_tag="empty_domain_noop",
            params={"threads": threads, "empty_region": True},
        )
    ]


def _make_split_merge_kernel(
    *,
    kernel_id: str,
    scratch_alloc_id: str,
    scratch_shape: Tuple[int, ...],
    scratch_bytes: int,
    scratch_aligned_bytes: int,
    acc_dtype: DType,
    combine_op: str,
    split_factor: int,
    out_axes: Tuple[str, ...],
    writes: Sequence[_RegionAccessDescriptor],
    live_output_names: Set[str],
    epilogue_op_counts: Mapping[str, float],
    hw_caps: ExtractedHardwareCapabilities,
    analyzed: AnalyzedWorkload,
) -> Tuple[KernelPlan, List[Tuple[str, str, str]]]:
    """Synthesize Pass-2 split-reduction merge kernel emitting the exact `combine_op`."""
    threads = min(hw_caps.max_threads_per_block, hw_caps.wave_width * 4)
    waves_cta = max(1, threads // hw_caps.wave_width)
    out_vol = math.prod(analyzed.axis_map[a].extent for a in out_axes) if out_axes else 1
    tile_elems = max(1, min(out_vol, threads * 2))

    if out_axes:
        t_axes, t_grid, t_tiles = _decompose_tile_over_axes(out_axes, tile_elems, analyzed)
    else:
        first_ax = analyzed.spec.all_axes()[0].name if analyzed.spec.all_axes() else "unit_axis"
        t_axes, t_grid, t_tiles = (first_ax,), (1,), (1,)

    tm = _make_task_mapping(
        task_axes=t_axes,
        task_grid_shape=t_grid,
        tile_extents=t_tiles,
        analyzed=analyzed,
        order="lexicographic",
    )
    prod_ctas = max(1, tm.total_tasks)
    grid = GridPlan(
        grid_shape=_pack_3d_grid(t_grid, 1),
        threads_per_cta=threads,
        logical_task_shape=t_grid,
        productive_ctas=prod_ctas,
        cta_index_mapping="row_fastest",
        task_mapping=tm,
    )

    ax_win = {a: t for a, t in zip(t_axes, t_tiles)}
    scratch_strides = _IntermediateBufferDesc(
        var_name="scratch",
        slot_name=None,
        allocation_id=scratch_alloc_id,
        shape=scratch_shape,
        axes=("__split__",) + out_axes,
        dtype=acc_dtype,
        producer_stmt=0,
        consumer_stmts=(),
    ).strides_bits

    ax_win_scratch = dict(ax_win)
    ax_win_scratch["__split__"] = split_factor
    ix_scratch = (AxisRef("__split__"),) + (
        tuple(AxisRef(a) for a in out_axes) if out_axes else (ConstInt(0),)
    )
    ar_scratch_read, _ = _build_access_relation(
        allocation_id=scratch_alloc_id,
        tensor_shape=scratch_shape,
        tensor_strides_bits=scratch_strides,
        signed_strides_bits=scratch_strides,
        element_bits=acc_dtype.bits,
        origin_bits=0,
        index_tuples=(ix_scratch,),
        axis_window_extents=ax_win_scratch,
        loop_step_by_axis={},
        access_class="affine",
        allocation_version=1,
    )
    elem_b = max(1, _ceil_div(acc_dtype.bits, 8))
    per_cta_r = max(elem_b, _ceil_div(scratch_bytes, prod_ctas))
    vec_r = 16 if (per_cta_r >= 16 and elem_b <= 4 and 16 % elem_b == 0) else elem_b
    mem_read = MemoryAccess(
        access_id=f"{kernel_id}_scratch_read",
        allocation_id=scratch_alloc_id,
        direction="read",
        element_bytes=elem_b,
        vector_bytes_per_lane=vec_r,
        lane_address_pattern="strided" if split_factor > 1 and out_vol > (per_cta_r // split_factor) else "contiguous",
        active_lanes_per_wave=min(hw_caps.wave_width, max(1, per_cta_r // vec_r)),
        row_pitch_bytes=max(vec_r, _ceil_div(out_vol * acc_dtype.bits, 8)),
        cta_contiguous_span_bytes=max(vec_r, per_cta_r // max(1, split_factor)),
        wave_stride_bytes=hw_caps.wave_width * vec_r,
        cta_stride_bytes=per_cta_r,
        unique_bytes=scratch_bytes,
        allocated_bytes=scratch_aligned_bytes,
        issued_bytes_per_cta=per_cta_r,
        issued_byte_scope="per_cta_per_phase",
        access_role="scratch",
        allocation_ownership="scratch",
        access_relation=ar_scratch_read,
    )

    denom_waves = float(prod_ctas * waves_cta)
    denom_lanes = max(1.0, denom_waves * float(hw_caps.wave_width))
    combine_total_ops = float(out_vol * max(1, split_factor - 1))
    combine_inst = _make_combine_instruction_group(
        group_id=f"{kernel_id}_merge_combine_{combine_op}",
        combine_op=combine_op,
        count_per_wave=combine_total_ops / denom_lanes,
        acc_dtype=acc_dtype,
        dependency_depth=max(1, split_factor - 1),
        hw_caps=hw_caps,
    )

    insts_list: List[InstructionGroup] = [combine_inst]
    clean_epi_ops = {k: v for k, v in epilogue_op_counts.items() if float(v) > 0.0}
    if clean_epi_ops:
        epi_synthesized = _synthesize_simt_instructions(
            clean_epi_ops,
            phase_prefix=f"{kernel_id}_epi",
            denom_waves=denom_waves,
            working_fp_dtype=acc_dtype.value,
            hw_caps=hw_caps,
            dependency_depth=1,
        )
        insts_list.extend(
            g for g in epi_synthesized if not g.group_id.endswith("_addr_step")
        )

    phase_id = f"{kernel_id}_merge_phase"
    mems: List[MemoryAccess] = [mem_read]
    prod_tensors: List[str] = []
    out_events: List[Tuple[str, str, str]] = []

    for w_idx, w_desc in enumerate(writes):
        m_w = _instantiate_memory_access(
            w_desc,
            access_id=f"{kernel_id}_write_{w_idx}",
            wave_width=hw_caps.wave_width,
            threads_per_cta=threads,
            productive_ctas=prod_ctas,
            iterations=1,
            axis_window_extents=ax_win,
            loop_step_by_axis={},
            preferred_vec_bytes=16,
            issued_byte_scope="per_cta_per_phase",
        )
        mems.append(m_w)
        if w_desc.allocation_id in live_output_names:
            if w_desc.allocation_id not in prod_tensors:
                prod_tensors.append(w_desc.allocation_id)
            out_events.append((w_desc.allocation_id, kernel_id, phase_id))

    phase = LoopPhase(
        phase_id=phase_id,
        iterations=1,
        instructions=tuple(insts_list),
        memory_accesses=tuple(mems),
    )
    live = LiveValueEstimate(
        accumulator_words=max(2, split_factor),
        fragment_words=4,
        prefetch_words=2,
        reduction_words=0,
        index_words=4,
        control_words=2,
        working_dtype=acc_dtype.value,
    )
    kp = KernelPlan(
        kernel_id=kernel_id,
        role="reduction_pass2",
        grid=grid,
        live_values=live,
        loop_phases=(phase,),
        scratch_read_bytes=scratch_bytes,
        produced_tensors=tuple(prod_tensors),
    )
    return kp, out_events


def _make_tuple_split_merge_kernel(
    *,
    kernel_id: str,
    partial_buffers: Sequence[Tuple[str, Tuple[int, ...], int, int, DType, str]],
    split_factor: int,
    out_axes: Tuple[str, ...],
    writes: Sequence[_RegionAccessDescriptor],
    live_output_names: Set[str],
    epilogue_op_counts: Mapping[str, float],
    hw_caps: ExtractedHardwareCapabilities,
    analyzed: AnalyzedWorkload,
) -> Tuple[KernelPlan, List[Tuple[str, str, str]]]:
    """Synthesize Pass-2 tuple partial-state merge + finalizer kernel `Y = F(oplus_s P_s)`."""
    threads = min(hw_caps.max_threads_per_block, hw_caps.wave_width * 4)
    waves_cta = max(1, threads // hw_caps.wave_width)
    out_vol = math.prod(analyzed.axis_map[a].extent for a in out_axes) if out_axes else 1
    tile_elems = max(1, min(out_vol, threads * 2))

    if out_axes:
        t_axes, t_grid, t_tiles = _decompose_tile_over_axes(out_axes, tile_elems, analyzed)
    else:
        first_ax = analyzed.spec.all_axes()[0].name if analyzed.spec.all_axes() else "unit_axis"
        t_axes, t_grid, t_tiles = (first_ax,), (1,), (1,)

    tm = _make_task_mapping(
        task_axes=t_axes,
        task_grid_shape=t_grid,
        tile_extents=t_tiles,
        analyzed=analyzed,
        order="lexicographic",
    )
    prod_ctas = max(1, tm.total_tasks)
    grid = GridPlan(
        grid_shape=_pack_3d_grid(t_grid, 1),
        threads_per_cta=threads,
        logical_task_shape=t_grid,
        productive_ctas=prod_ctas,
        cta_index_mapping="row_fastest",
        task_mapping=tm,
    )

    ax_win = {a: t for a, t in zip(t_axes, t_tiles)}
    ax_win_scratch = dict(ax_win)
    ax_win_scratch["__split__"] = split_factor
    ix_scratch = (AxisRef("__split__"),) + (
        tuple(AxisRef(a) for a in out_axes) if out_axes else (ConstInt(0),)
    )

    denom_waves = float(prod_ctas * waves_cta)
    denom_lanes = max(1.0, denom_waves * float(hw_caps.wave_width))
    combine_total_ops = float(out_vol * max(1, split_factor - 1))

    mems: List[MemoryAccess] = []
    insts_list: List[InstructionGroup] = []
    total_scratch_read = 0
    widest_acc_dt = partial_buffers[0][4]

    for b_idx, (sc_id, sc_shape, sc_bytes, sc_aligned, sc_dt, comb_op) in enumerate(partial_buffers):
        if sc_dt.bits > widest_acc_dt.bits:
            widest_acc_dt = sc_dt
        total_scratch_read += sc_bytes
        sc_strides = _IntermediateBufferDesc(
            var_name=f"scratch_{b_idx}",
            slot_name=None,
            allocation_id=sc_id,
            shape=sc_shape,
            axes=("__split__",) + out_axes,
            dtype=sc_dt,
            producer_stmt=0,
            consumer_stmts=(),
        ).strides_bits
        ar_sc_read, _ = _build_access_relation(
            allocation_id=sc_id,
            tensor_shape=sc_shape,
            tensor_strides_bits=sc_strides,
            signed_strides_bits=sc_strides,
            element_bits=sc_dt.bits,
            origin_bits=0,
            index_tuples=(ix_scratch,),
            axis_window_extents=ax_win_scratch,
            loop_step_by_axis={},
            access_class="affine",
            allocation_version=1,
        )
        elem_b = max(1, _ceil_div(sc_dt.bits, 8))
        per_cta_r = max(elem_b, _ceil_div(sc_bytes, prod_ctas))
        vec_r = 16 if (per_cta_r >= 16 and elem_b <= 4 and 16 % elem_b == 0) else elem_b
        mems.append(
            MemoryAccess(
                access_id=f"{kernel_id}_scratch_read_{b_idx}",
                allocation_id=sc_id,
                direction="read",
                element_bytes=elem_b,
                vector_bytes_per_lane=vec_r,
                lane_address_pattern=(
                    "strided" if split_factor > 1 and out_vol > (per_cta_r // split_factor) else "contiguous"
                ),
                active_lanes_per_wave=min(hw_caps.wave_width, max(1, per_cta_r // vec_r)),
                row_pitch_bytes=max(vec_r, _ceil_div(out_vol * sc_dt.bits, 8)),
                cta_contiguous_span_bytes=max(vec_r, per_cta_r // max(1, split_factor)),
                wave_stride_bytes=hw_caps.wave_width * vec_r,
                cta_stride_bytes=per_cta_r,
                unique_bytes=sc_bytes,
                allocated_bytes=sc_aligned,
                issued_bytes_per_cta=per_cta_r,
                issued_byte_scope="per_cta_per_phase",
                access_role="scratch",
                allocation_ownership="scratch",
                access_relation=ar_sc_read,
            )
        )
        insts_list.append(
            _make_combine_instruction_group(
                group_id=f"{kernel_id}_merge_combine_{b_idx}_{comb_op}",
                combine_op=comb_op,
                count_per_wave=combine_total_ops / denom_lanes,
                acc_dtype=sc_dt,
                dependency_depth=max(1, split_factor - 1),
                hw_caps=hw_caps,
            )
        )

    # Execute post-reduction finalizer F(x_0, ..., x_{m-1}) AFTER all partial merges complete
    clean_epi_ops = {k: v for k, v in epilogue_op_counts.items() if float(v) > 0.0}
    edges_list: List[DependencyEdge] = []
    if clean_epi_ops:
        epi_synthesized = [
            g
            for g in _synthesize_simt_instructions(
                clean_epi_ops,
                phase_prefix=f"{kernel_id}_finalizer",
                denom_waves=denom_waves,
                working_fp_dtype=widest_acc_dt.value,
                hw_caps=hw_caps,
                dependency_depth=1,
            )
            if not g.group_id.endswith("_addr_step")
        ]
        if epi_synthesized:
            for c_inst in insts_list:
                edges_list.append(
                    DependencyEdge(
                        src_id=c_inst.group_id,
                        dst_id=epi_synthesized[0].group_id,
                        iter_distance=0,
                        kind="data",
                    )
                )
            insts_list.extend(epi_synthesized)

    phase_id = f"{kernel_id}_merge_phase"
    prod_tensors: List[str] = []
    out_events: List[Tuple[str, str, str]] = []
    for w_idx, w_desc in enumerate(writes):
        m_w = _instantiate_memory_access(
            w_desc,
            access_id=f"{kernel_id}_write_{w_idx}",
            wave_width=hw_caps.wave_width,
            threads_per_cta=threads,
            productive_ctas=prod_ctas,
            iterations=1,
            axis_window_extents=ax_win,
            loop_step_by_axis={},
            preferred_vec_bytes=16,
            issued_byte_scope="per_cta_per_phase",
        )
        mems.append(m_w)
        if w_desc.allocation_id in live_output_names:
            if w_desc.allocation_id not in prod_tensors:
                prod_tensors.append(w_desc.allocation_id)
            out_events.append((w_desc.allocation_id, kernel_id, phase_id))

    phase = LoopPhase(
        phase_id=phase_id,
        iterations=1,
        instructions=tuple(insts_list),
        memory_accesses=tuple(mems),
        edges=tuple(edges_list),
    )
    live = LiveValueEstimate(
        accumulator_words=max(2, split_factor * len(partial_buffers)),
        fragment_words=max(4, 2 * len(partial_buffers)),
        prefetch_words=2,
        reduction_words=0,
        index_words=4,
        control_words=2,
        working_dtype=widest_acc_dt.value,
    )
    kp = KernelPlan(
        kernel_id=kernel_id,
        role="reduction_pass2",
        grid=grid,
        live_values=live,
        loop_phases=(phase,),
        scratch_read_bytes=total_scratch_read,
        produced_tensors=tuple(prod_tensors),
    )
    return kp, out_events


# ---------------------------------------------------------------------------
# Free-Axis-Invariance Decode & Pre-Op Hoisting for Bilinear Contractions
# ---------------------------------------------------------------------------


def _count_index_alu_nodes(ix: IndexExpr) -> int:
    cnt = 0
    for node, _ in walk_ast_scoped(ix):
        if isinstance(node, (FloorDivIndex, ModIndex, MulIndex, AddIndex)):
            cnt += 1
        elif isinstance(node, LinearIndex):
            non_unit = sum(1 for _, c in node.terms if abs(c) != 1)
            adds = max(0, len(node.terms) - 1) + (1 if node.offset != 0 else 0)
            cnt += non_unit + adds
    return cnt


def _extract_fold_pre_op_terms(
    fold_node: Optional[Fold],
    c_info: ContractionInfo,
) -> Tuple[Tuple[str, FrozenSet[str], float, bool], ...]:
    """Pre-extract AST pre-op terms `(op_key, free_axes, mult, is_native_widening)` once per contraction."""
    if fold_node is None:
        return ()

    body = fold_node.expr
    top_mul: Optional[Binary] = body if (isinstance(body, Binary) and body.op == "mul") else None
    native_widening_ids: Set[int] = set()
    if top_mul is not None and c_info.mul_dtype != c_info.acc_dtype:
        for side in (top_mul.lhs, top_mul.rhs):
            if isinstance(side, Unary) and side.op == "cast" and side.out_dtype == c_info.acc_dtype:
                native_widening_ids.add(id(side))

    terms: List[Tuple[str, FrozenSet[str], float, bool]] = []
    for node, _ in walk_ast_scoped(body):
        if top_mul is not None and id(node) == id(top_mul):
            continue
        is_nw = id(node) in native_widening_ids

        if isinstance(node, BitExtract):
            n_axes = frozenset(free_axes_ordered(node))
            terms.append(("bit_extract", n_axes, 1.0, False))
            idx_ops = _count_index_alu_nodes(node.bit_offset)
            if idx_ops > 0:
                terms.append(("index_alu", n_axes, float(idx_ops), False))
        elif isinstance(node, SignExtend):
            n_axes = frozenset(free_axes_ordered(node))
            terms.append(("sign_extend", n_axes, 1.0, False))
        elif isinstance(node, Unary):
            n_axes = frozenset(free_axes_ordered(node))
            op_k = "cast" if node.op == "cast" else (
                "neg_abs" if node.op in {"neg", "abs"} else node.op
            )
            terms.append((op_k, n_axes, 1.0, is_nw))
        elif isinstance(node, Binary):
            n_axes = frozenset(free_axes_ordered(node))
            op_k = "max_min" if node.op in {"max", "min"} else node.op
            terms.append((op_k, n_axes, 1.0, False))
        elif isinstance(node, Load):
            idx_ops = sum(_count_index_alu_nodes(ix) for ix in node.indices)
            if idx_ops > 0:
                n_axes = frozenset(free_axes_ordered(node))
                terms.append(("index_alu", n_axes, float(idx_ops), False))

    return tuple(terms)


def _eval_fold_pre_op_terms(
    pre_op_terms: Sequence[Tuple[str, FrozenSet[str], float, bool]],
    *,
    ax_win: Mapping[str, int],
    m_axes_set: Set[str],
    n_axes_set: Set[str],
    wave_grid_m: int,
    wave_grid_n: int,
    is_staged: bool,
    is_matrix_engine: bool,
    prod_ctas: int,
    k_iters: int,
) -> Dict[str, float]:
    """Evaluate physical loop pre-op counts in O(|terms|) without re-walking the AST."""
    if not pre_op_terms or prod_ctas <= 0 or k_iters <= 0:
        return {}

    hoisted_counts: Dict[str, float] = {}
    base_instances = float(prod_ctas * k_iters)
    for op_k, node_axes, mult, is_nw in pre_op_terms:
        if is_nw and is_matrix_engine:
            continue
        tile_pts = 1
        for ax_n in node_axes:
            tile_pts *= max(1, ax_win.get(ax_n, 1))
        if is_staged:
            rep = 1
        else:
            has_m = bool(node_axes & m_axes_set)
            has_n = bool(node_axes & n_axes_set)
            if not has_m and not has_n:
                rep = wave_grid_m * wave_grid_n
            elif not has_m:
                rep = wave_grid_m
            elif not has_n:
                rep = wave_grid_n
            else:
                rep = 1
        hoisted_counts[op_k] = hoisted_counts.get(op_k, 0.0) + base_instances * float(rep * tile_pts) * mult
    return hoisted_counts


def _compute_non_fold_epilogue_ops(
    region_stmts: Tuple[int, ...],
    analyzed: AnalyzedWorkload,
) -> Dict[str, float]:
    """Count statement arithmetic occurring outside contraction Fold bodies for epilogue synthesis."""
    epi_counts: Dict[str, float] = {}
    for s_idx in region_stmts:
        stmt = analyzed.spec.body[s_idx]
        sa = analyzed.statements[s_idx]
        if isinstance(stmt, Collective) or sa.domain_stats.active_points <= 0:
            continue
        dom_pts = float(sa.domain_stats.active_points)

        def _walk_outside_folds(expr: Expr) -> None:
            if isinstance(expr, Fold):
                return
            if isinstance(expr, Unary):
                op_k = "cast" if expr.op == "cast" else (
                    "neg_abs" if expr.op in {"neg", "abs"} else expr.op
                )
                epi_counts[op_k] = epi_counts.get(op_k, 0.0) + dom_pts
                _walk_outside_folds(expr.x)
            elif isinstance(expr, Binary):
                op_k = "max_min" if expr.op in {"max", "min"} else expr.op
                epi_counts[op_k] = epi_counts.get(op_k, 0.0) + dom_pts
                _walk_outside_folds(expr.lhs)
                _walk_outside_folds(expr.rhs)

        _walk_outside_folds(stmt.expr)
    return epi_counts


# ---------------------------------------------------------------------------
# Case A: Bilinear & Spatial-Stencil Contraction Lowering (1 or Multi-Term)
# ---------------------------------------------------------------------------


class _LazyRegionOption:
    """Deferred materialization wrapper for a `_RegionScheduleOption` with alpha-invariant sort key."""

    __slots__ = ("sort_key", "kernel_count", "structural_group", "_builder", "_cached")

    def __init__(
        self,
        sort_key: Tuple[Any, ...],
        builder: Optional[Callable[[], _RegionScheduleOption]] = None,
        eager: Optional[_RegionScheduleOption] = None,
        kernel_count: int = 1,
        structural_group: Tuple[Any, ...] = (),
    ) -> None:
        self.sort_key = sort_key
        self.kernel_count = kernel_count
        self.structural_group = structural_group
        self._builder = builder
        self._cached = eager

    def get(self) -> _RegionScheduleOption:
        if self._cached is None:
            assert self._builder is not None
            self._cached = self._builder()
        return self._cached


@dataclass(frozen=True)
class _ContractionLoweringMeta:
    ord_in_stmt: int
    c_info: ContractionInfo
    eff_k_axes: Tuple[str, ...]
    eff_k_ext: int
    eff_macs: int
    pre_op_terms: Tuple[Tuple[str, FrozenSet[str], float, bool], ...]
    tiling_rw: Optional[Rewrite]
    reassoc_rw: Optional[Rewrite]
    reduction_result: ReductionResult
    engine_specs: Tuple[Tuple[str, Optional[MatrixModeCapability]], ...]
    fold_allocs: FrozenSet[str]
    lhs_allocs: FrozenSet[str]
    rhs_allocs: FrozenSet[str]


def _extract_fold_operand_allocs(
    fold_node: Optional[Fold],
    c_sub: ContractionInfo,
    let_buffers: Mapping[Tuple[str, Optional[str]], _IntermediateBufferDesc],
) -> Tuple[FrozenSet[str], FrozenSet[str], FrozenSet[str]]:
    """Extract exact `(all_alloc_ids, lhs_alloc_ids, rhs_alloc_ids)` referenced inside one contraction Fold."""
    def _collect_expr_allocs(e: Expr) -> Set[str]:
        found: Set[str] = set()
        for node, _ in walk_ast_scoped(e):
            if isinstance(node, Load):
                found.add(node.tensor)
            elif isinstance(node, IndirectIndex):
                found.add(node.table)
            elif isinstance(node, Var):
                bd = let_buffers.get((node.name, None))
                found.add(bd.allocation_id if bd is not None else f"tmp_let_{node.name}")
                found.add(node.name)
            elif isinstance(node, StateAt):
                bd_s = let_buffers.get((node.scan_ref, node.slot))
                found.add(bd_s.allocation_id if bd_s is not None else f"tmp_let_{node.scan_ref}")
        return found

    lhs_set: Set[str] = set()
    rhs_set: Set[str] = set()
    for r in c_sub.lhs_refs:
        bd_l = let_buffers.get((r, None))
        lhs_set.add(bd_l.allocation_id if bd_l is not None else r)
        lhs_set.add(r)
    for r in c_sub.rhs_refs:
        bd_r = let_buffers.get((r, None))
        rhs_set.add(bd_r.allocation_id if bd_r is not None else r)
        rhs_set.add(r)

    all_set: Set[str] = set(lhs_set) | set(rhs_set)
    if fold_node is not None:
        all_set |= _collect_expr_allocs(fold_node)
        body = fold_node.expr
        while isinstance(body, Unary) and body.op == "cast":
            body = body.x
        if isinstance(body, Binary) and body.op == "mul":
            lhs_set |= _collect_expr_allocs(body.lhs)
            rhs_set |= _collect_expr_allocs(body.rhs)

    return frozenset(all_set), frozenset(lhs_set), frozenset(rhs_set)


def _should_stage_bilinear_operand(
    r_desc: _RegionAccessDescriptor,
    *,
    lhs_allocs: FrozenSet[str],
    rhs_allocs: FrozenSet[str],
    m_axes_set: Set[str],
    n_axes_set: Set[str],
    st_mode: Optional[str],
    st_scope: str,
) -> bool:
    if st_mode is None or st_scope == "direct_register":
        return False
    if r_desc.access_role != "payload" or r_desc.has_indirect:
        return False
    if st_scope == "stage_both":
        return True
    ref_set = set(r_desc.referenced_axes)
    has_m = bool(ref_set & m_axes_set)
    has_n = bool(ref_set & n_axes_set)
    is_lhs = (r_desc.allocation_id in lhs_allocs) or (has_m and not has_n)
    is_rhs = (r_desc.allocation_id in rhs_allocs) or (has_n and not has_m)
    if st_scope == "stage_lhs_only":
        return bool(is_lhs and not (is_rhs and not is_lhs))
    if st_scope == "stage_rhs_only":
        return bool(is_rhs and not (is_lhs and not is_rhs))
    return True


def _estimate_staged_operand_tile_bytes(
    r_desc: _RegionAccessDescriptor,
    *,
    ax_win_cta: Mapping[str, int],
    loop_steps: Mapping[str, int],
    prod_ctas: int,
    iterations: int,
) -> int:
    ar_probe, _ = _build_access_relation(
        allocation_id=r_desc.allocation_id,
        tensor_shape=r_desc.shape,
        tensor_strides_bits=r_desc.strides_bits,
        signed_strides_bits=r_desc.signed_strides_bits,
        element_bits=r_desc.element_bits,
        origin_bits=r_desc.origin_bits,
        index_tuples=r_desc.index_tuples,
        axis_window_extents=ax_win_cta,
        loop_step_by_axis=loop_steps,
        access_class=r_desc.index_class,
        allocation_version=r_desc.allocation_version,
        movement_contract="staged_shared",
        precomputed_index_sites=r_desc.serialized_index_sites,
        storage_base=r_desc.storage_base,
        segment_lengths=r_desc.segment_lengths,
    )
    elem_b = max(1, _ceil_div(r_desc.element_bits, 8))
    if r_desc.unique_bytes == 0:
        return elem_b
    dist_elems = max(1, int(ar_probe.cta_distinct_elements or 1))
    dist_bytes = max(elem_b, _ceil_div(dist_elems * r_desc.element_bits, 8))
    min_per_cta_iter = _ceil_div(
        r_desc.unique_bytes,
        max(1, prod_ctas * max(1, iterations)),
    )
    return max(elem_b, max(dist_bytes, min_per_cta_iter))


def _build_single_bilinear_option(
    *,
    region_idx: int,
    base_k_idx: int,
    region_stmts: Tuple[int, ...],
    analyzed: AnalyzedWorkload,
    hw_caps: ExtractedHardwareCapabilities,
    c_primary: ContractionInfo,
    primary_sa: StatementAnalysis,
    ordered_con_entries: Sequence[Tuple[_ContractionLoweringMeta, str, Optional[MatrixModeCapability]]],
    reads: Sequence[_RegionAccessDescriptor],
    writes: Sequence[_RegionAccessDescriptor],
    live_output_names: Set[str],
    epi_ops_outside_folds: Mapping[str, float],
    out_axes_all: Tuple[str, ...],
    m_axes_set: Set[str],
    n_axes_set: Set[str],
    b_axes: Tuple[str, ...],
    m_axes: Tuple[str, ...],
    n_axes: Tuple[str, ...],
    task_axes: Tuple[str, ...],
    task_grid: Tuple[int, ...],
    task_tiles: Tuple[int, ...],
    eng_summary_kind: str,
    eng_summary_tag: str,
    working_acc_dtype: DType,
    tm: int,
    tn: int,
    tk: int,
    st_mode: Optional[str],
    st_depth: int,
    st_scope: str,
    smem_dyn: int,
    threads: int,
    waves_cta: int,
    wave_gm: int,
    wave_gn: int,
    sub_m: int,
    sub_n: int,
    live_est: LiveValueEstimate,
    sw_ord: str,
    sw_g: int,
    split_k: int,
    split_ord: str,
    split_contract_mode: str,
    res_lim: Optional[int],
) -> _RegionScheduleOption:
    tm_order = (
        "swizzle_group"
        if sw_ord == "swizzle_group"
        else (split_ord if split_k > 1 else "lexicographic")
    )
    sw_maj = len(b_axes) if len(task_axes) > len(b_axes) else 0
    sub_m_tiles = _decompose_tile_over_axes(m_axes, sub_m, analyzed)[2]
    sub_n_tiles = _decompose_tile_over_axes(n_axes, sub_n, analyzed)[2]
    partitions = _wave_partitions(
        task_axes, task_tiles,
        ((m_axes, sub_m_tiles, wave_gm), (n_axes, sub_n_tiles, wave_gn)),
    )
    sw_min: Optional[int] = None
    if len(m_axes) >= 1 and len(n_axes) >= 1:
        cand_min = len(b_axes) + len(m_axes)
        if cand_min < len(task_axes) and cand_min != sw_maj:
            sw_min = cand_min

    first_k_axis = ordered_con_entries[0][0].eff_k_axes[0]
    task_map = _make_task_mapping(
        task_axes=task_axes,
        task_grid_shape=task_grid,
        tile_extents=task_tiles,
        analyzed=analyzed,
        order=tm_order,
        swizzle_group_size=sw_g,
        swizzle_major_axis=sw_maj,
        swizzle_minor_axis=sw_min,
        split_axis=(first_k_axis if split_k > 1 else None),
        split_factor=split_k,
        split_order=split_ord,
    )

    prod_ctas = _compute_productive_ctas_for_axes(
        task_axes,
        task_grid,
        task_tiles,
        split_k,
        analyzed,
        primary_sa.domain_stats.active_points,
    )
    cta_map_kind = (
        "interleaved"
        if sw_ord == "swizzle_group"
        else (
            ("split_fastest" if split_ord == "split_inner" else "tile_fastest")
            if split_k > 1
            else "row_fastest"
        )
    )
    act_frac = min(1.0, max(1e-4, primary_sa.domain_stats.active_fraction))
    grid = GridPlan(
        grid_shape=_pack_3d_grid(task_grid, split_k),
        threads_per_cta=threads,
        logical_task_shape=task_grid + ((split_k,) if split_k > 1 else ()),
        productive_ctas=prod_ctas,
        cta_index_mapping=cta_map_kind,
        active_predicate_fraction=act_frac,
        residency_limit=res_lim,
        task_mapping=task_map,
    )

    k0_id = f"r{region_idx}_k0"
    epi_pid = f"{k0_id}_epilogue"
    loop_phases: List[LoopPhase] = []
    used_read_allocs: Set[str] = set()
    loc_rws: List[Rewrite] = []
    per_con_phase_map: Dict[Tuple[int, int], List[str]] = {}
    actual_staged_smem_sum = 0

    for c_pos, (meta_c, sub_eng_kind, sub_mm_cap) in enumerate(ordered_con_entries):
        c_sub = meta_c.c_info
        eff_k_axes = meta_c.eff_k_axes
        eff_k_ext = meta_c.eff_k_ext
        eff_macs = meta_c.eff_macs
        pre_op_terms = meta_c.pre_op_terms

        if meta_c.tiling_rw is not None and meta_c.tiling_rw not in loc_rws:
            loc_rws.append(meta_c.tiling_rw)
        if split_k > 1 and meta_c.reassoc_rw is not None and meta_c.reassoc_rw not in loc_rws:
            loc_rws.append(meta_c.reassoc_rw)

        loop_pid = (
            f"{k0_id}_main_loop"
            if len(ordered_con_entries) == 1
            else f"{k0_id}_con{c_pos}_loop"
        )
        per_con_phase_map[(c_sub.stmt_index, meta_c.ord_in_stmt)] = [f"{k0_id}:{loop_pid}"]

        tot_k_sub = max(1, _ceil_div(eff_k_ext, tk))
        k_iters_sub = max(1, _ceil_div(tot_k_sub, split_k))

        ax_win_cta: Dict[str, int] = {a: t for a, t in zip(task_axes, task_tiles)}
        k_axes_decomp, _, k_tiles_decomp = _decompose_tile_over_axes(
            eff_k_axes, tk, analyzed
        )
        loop_steps: Dict[str, int] = {}
        for ka, kt in zip(k_axes_decomp, k_tiles_decomp):
            ax_win_cta[ka] = kt
            loop_steps[ka] = kt

        if len(ordered_con_entries) == 1:
            con_reads = list(reads)
        else:
            con_reads = [
                rd for rd in reads if rd.allocation_id in meta_c.fold_allocs
            ]

        loop_mems: List[MemoryAccess] = []
        loop_edges: List[DependencyEdge] = []
        meta_acc_ids: List[str] = []
        comp_wait_src_ids: List[str] = []
        phase_has_staged_operand = False

        for r_idx, r_desc in enumerate(con_reads):
            used_read_allocs.add(r_desc.allocation_id)
            ref_set = set(r_desc.referenced_axes)
            has_m_dep = bool(ref_set & m_axes_set)
            has_n_dep = bool(ref_set & n_axes_set)
            if not has_m_dep and not has_n_dep:
                wave_rep = wave_gm * wave_gn
            elif not has_m_dep:
                wave_rep = wave_gm
            elif not has_n_dep:
                wave_rep = wave_gn
            else:
                wave_rep = 1

            use_staged = _should_stage_bilinear_operand(
                r_desc,
                lhs_allocs=meta_c.lhs_allocs,
                rhs_allocs=meta_c.rhs_allocs,
                m_axes_set=m_axes_set,
                n_axes_set=n_axes_set,
                st_mode=st_mode,
                st_scope=st_scope,
            )
            if use_staged:
                phase_has_staged_operand = True
                m_acc = _instantiate_memory_access(
                    r_desc,
                    access_id=f"{loop_pid}_read_{r_idx}",
                    wave_width=hw_caps.wave_width,
                    threads_per_cta=threads,
                    productive_ctas=max(1, prod_ctas),
                    iterations=k_iters_sub,
                    axis_window_extents=ax_win_cta,
                    loop_step_by_axis=loop_steps,
                    preferred_vec_bytes=16,
                    direction_override="staged_global_to_shared",
                    issued_byte_scope="per_cta_per_iteration",
                    buffer_id=f"smem_stage_c{c_pos}_{r_idx}",
                    movement_contract="staged_shared",
                    wave_replication_factor=1,
                )
                loop_mems.append(m_acc)
                tile_b = max(m_acc.element_bytes, m_acc.issued_bytes_per_cta)
                buf_alloc_b = tile_b * st_depth
                actual_staged_smem_sum += buf_alloc_b
                smem_w, smem_r = _make_shared_stage_accesses(
                    phase_id=loop_pid,
                    operand_tag=f"r{r_idx}",
                    buffer_id=f"smem_stage_c{c_pos}_{r_idx}",
                    element_bytes=m_acc.element_bytes,
                    tile_bytes=tile_b,
                    allocated_smem_bytes=max(smem_dyn, buf_alloc_b),
                    wave_read_bytes=tile_b * max(1, wave_rep),
                    wave_width=hw_caps.wave_width,
                    threads_per_cta=threads,
                )
                loop_mems.append(smem_w)
                loop_mems.append(smem_r)
                loop_edges.append(
                    DependencyEdge(
                        src_id=m_acc.access_id,
                        dst_id=smem_w.access_id,
                        iter_distance=0,
                        kind="memory_wait",
                    )
                )
                loop_edges.append(
                    DependencyEdge(
                        src_id=smem_w.access_id,
                        dst_id=smem_r.access_id,
                        iter_distance=0,
                        kind="barrier",
                    )
                )
                comp_wait_src_ids.append(smem_r.access_id)
            else:
                ax_win_wave = dict(ax_win_cta)
                if r_desc.access_role == "payload" and not r_desc.has_indirect:
                    if has_m_dep and not has_n_dep and m_axes:
                        for ma, mt in zip(m_axes, sub_m_tiles):
                            ax_win_wave[ma] = mt
                    elif has_n_dep and not has_m_dep and n_axes:
                        for na, nt in zip(n_axes, sub_n_tiles):
                            ax_win_wave[na] = nt
                eff_rep = (
                    wave_gm * wave_gn
                    if (
                        r_desc.access_role == "payload"
                        and not r_desc.has_indirect
                        and ((has_m_dep and not has_n_dep) or (has_n_dep and not has_m_dep))
                    )
                    else (wave_rep if r_desc.access_role == "payload" else 1)
                )
                m_acc = _instantiate_memory_access(
                    r_desc,
                    access_id=f"{loop_pid}_read_{r_idx}",
                    wave_width=hw_caps.wave_width,
                    threads_per_cta=threads,
                    productive_ctas=max(1, prod_ctas),
                    iterations=k_iters_sub,
                    axis_window_extents=ax_win_wave,
                    loop_step_by_axis=loop_steps,
                    preferred_vec_bytes=16,
                    issued_byte_scope="per_cta_per_iteration",
                    movement_contract="direct_register",
                    wave_replication_factor=eff_rep,
                    wave_axis_partitions=(
                        partitions if eff_rep == waves_cta and eff_rep > 1
                        and not r_desc.has_indirect else ()
                    ),
                )
                loop_mems.append(m_acc)
                if r_desc.access_role == "metadata":
                    meta_acc_ids.append(m_acc.access_id)
                else:
                    comp_wait_src_ids.append(m_acc.access_id)
                    if r_desc.has_indirect and meta_acc_ids:
                        loop_edges.append(
                            DependencyEdge(
                                src_id=meta_acc_ids[-1],
                                dst_id=m_acc.access_id,
                                iter_distance=0,
                                kind="data",
                            )
                        )

        denom_loop_waves = float(max(1, prod_ctas) * k_iters_sub * waves_cta)
        loop_insts: List[InstructionGroup] = []

        loop_pre_ops = _eval_fold_pre_op_terms(
            pre_op_terms,
            ax_win=ax_win_cta,
            m_axes_set=m_axes_set,
            n_axes_set=n_axes_set,
            wave_grid_m=wave_gm,
            wave_grid_n=wave_gn,
            is_staged=phase_has_staged_operand,
            is_matrix_engine=(sub_eng_kind != "simt"),
            prod_ctas=max(1, prod_ctas),
            k_iters=k_iters_sub,
        )
        if loop_pre_ops:
            pre_synthesized = _synthesize_simt_instructions(
                loop_pre_ops,
                phase_prefix=loop_pid,
                denom_waves=denom_loop_waves,
                working_fp_dtype=c_sub.mul_dtype.value,
                hw_caps=hw_caps,
            )
            loop_insts.extend(pre_synthesized)

        main_comp_id = (
            f"{loop_pid}_mma" if sub_eng_kind != "simt" else f"{loop_pid}_simt_mac"
        )
        if sub_eng_kind == "matrix" and sub_mm_cap is not None:
            # Exact integer issued matrix instruction atoms (ZERO fractional atoms!)
            am, an, ak = sub_mm_cap.tile_m, sub_mm_cap.tile_n, sub_mm_cap.tile_k
            f_atom = max(int(round(sub_mm_cap.math_ops_per_wave_inst)), 2 * am * an * ak)
            sp_atoms_m = max(1, _ceil_div(tm, am))
            sp_atoms_n = max(1, _ceil_div(tn, an))
            k_atoms_iter = max(1, _ceil_div(tk, ak))
            act_wm = min(wave_gm, sp_atoms_m)
            act_wn = min(wave_gn, sp_atoms_n)
            act_waves = max(1, act_wm * act_wn)
            atoms_per_wave_iter = (
                _ceil_div(sp_atoms_m, act_wm)
                * _ceil_div(sp_atoms_n, act_wn)
                * k_atoms_iter
            )
            issued_ops_per_wave = float(atoms_per_wave_iter * f_atom)
            eff_act_waves_arg = (
                act_waves if (act_waves < waves_cta or act_frac < 1.0) else None
            )
            loop_insts.append(
                InstructionGroup(
                    group_id=main_comp_id,
                    op_class=sub_mm_cap.mode_id,
                    count_per_wave=issued_ops_per_wave,
                    unit_kind="matrix_math_op",
                    dtype=sub_mm_cap.input_dtype,
                    dependency_depth=k_atoms_iter,
                    active_waves_per_cta=eff_act_waves_arg,
                )
            )
        elif sub_eng_kind == "matrix_unsupported":
            total_con_flops_u = float(2 * eff_macs)
            loop_insts.append(
                InstructionGroup(
                    group_id=main_comp_id,
                    op_class="mma",
                    count_per_wave=max(1.0, total_con_flops_u / denom_loop_waves),
                    unit_kind="matrix_math_op",
                    dtype=c_sub.mul_dtype.value,
                    dependency_depth=1,
                )
            )
        else:
            sub_dt_c = _canon_dtype_str(c_sub.mul_dtype.value)
            simt_dt = sub_dt_c if sub_dt_c in {"fp32", "fp16", "bf16"} else "fp32"
            exact_wave_insts = max(1, prod_ctas) * k_iters_sub * waves_cta
            simt_ops_pw = float(_ceil_div(2 * eff_macs, exact_wave_insts))
            loop_insts.append(
                InstructionGroup(
                    group_id=main_comp_id,
                    op_class="fma",
                    count_per_wave=simt_ops_pw,
                    unit_kind="math_op",
                    dtype=simt_dt,
                    dependency_depth=max(1, _ceil_div(tk, 4)),
                )
            )

        pre_ids = [g.group_id for g in loop_insts if g.group_id != main_comp_id]
        if pre_ids:
            for pid_r in comp_wait_src_ids:
                loop_edges.append(
                    DependencyEdge(
                        src_id=pid_r,
                        dst_id=pre_ids[0],
                        iter_distance=0,
                        kind="memory_wait",
                    )
                )
            for p_i in range(len(pre_ids) - 1):
                loop_edges.append(
                    DependencyEdge(
                        src_id=pre_ids[p_i],
                        dst_id=pre_ids[p_i + 1],
                        iter_distance=0,
                        kind="data",
                    )
                )
            loop_edges.append(
                DependencyEdge(
                    src_id=pre_ids[-1],
                    dst_id=main_comp_id,
                    iter_distance=0,
                    kind="data",
                )
            )
        else:
            for pid_r in comp_wait_src_ids:
                loop_edges.append(
                    DependencyEdge(
                        src_id=pid_r,
                        dst_id=main_comp_id,
                        iter_distance=0,
                        kind="memory_wait",
                    )
                )

        eff_phase_st_mode = st_mode if phase_has_staged_operand else None
        eff_phase_st_depth = st_depth if phase_has_staged_operand else 1
        loop_phases.append(
            LoopPhase(
                phase_id=loop_pid,
                iterations=k_iters_sub,
                instructions=tuple(loop_insts),
                memory_accesses=tuple(loop_mems),
                edges=tuple(loop_edges),
                barriers_per_iter=(
                    2
                    if (eff_phase_st_mode is not None and eff_phase_st_depth == 1)
                    else (1 if eff_phase_st_mode is not None else 0)
                ),
                staging_mode=eff_phase_st_mode,
                staging_depth=eff_phase_st_depth,
            )
        )

    eff_live_est = (
        live_est
        if live_est.shared_dynamic_bytes == max(smem_dyn, actual_staged_smem_sum)
        else LiveValueEstimate(
            accumulator_words=live_est.accumulator_words,
            fragment_words=live_est.fragment_words,
            prefetch_words=live_est.prefetch_words,
            reduction_words=live_est.reduction_words,
            index_words=live_est.index_words,
            control_words=live_est.control_words,
            scalar_words=live_est.scalar_words,
            shared_static_bytes=live_est.shared_static_bytes,
            shared_dynamic_bytes=max(smem_dyn, actual_staged_smem_sum),
            working_dtype=live_est.working_dtype,
            unroll_factor=live_est.unroll_factor,
            pipeline_depth=live_est.pipeline_depth,
        )
    )

    epi_extra_reads = [
        rd for rd in reads if rd.allocation_id not in used_read_allocs
    ]
    ax_win_out = {a: t for a, t in zip(task_axes, task_tiles)}
    per_con_engines_param = tuple(
        (sub_mm.mode_id if (sub_ek == "matrix" and sub_mm is not None) else sub_ek)
        for _, sub_ek, sub_mm in ordered_con_entries
    )

    if split_k == 1:
        epi_insts = _synthesize_simt_instructions(
            epi_ops_outside_folds,
            phase_prefix=epi_pid,
            denom_waves=float(max(1, prod_ctas) * waves_cta),
            working_fp_dtype=working_acc_dtype.value,
            hw_caps=hw_caps,
        )
        epi_mems: List[MemoryAccess] = []
        for er_idx, er_desc in enumerate(epi_extra_reads):
            epi_mems.append(
                _instantiate_memory_access(
                    er_desc,
                    access_id=f"{epi_pid}_read_{er_idx}",
                    wave_width=hw_caps.wave_width,
                    threads_per_cta=threads,
                    productive_ctas=max(1, prod_ctas),
                    iterations=1,
                    axis_window_extents=ax_win_out,
                    loop_step_by_axis={},
                    preferred_vec_bytes=16,
                    issued_byte_scope="per_cta_per_phase",
                )
            )
        prod_tensors: List[str] = []
        out_events: List[Tuple[str, str, str]] = []
        for w_idx, w_desc in enumerate(writes):
            mw = _instantiate_memory_access(
                w_desc,
                access_id=f"{epi_pid}_write_{w_idx}",
                wave_width=hw_caps.wave_width,
                threads_per_cta=threads,
                productive_ctas=max(1, prod_ctas),
                iterations=1,
                axis_window_extents=ax_win_out,
                loop_step_by_axis={},
                preferred_vec_bytes=16,
                issued_byte_scope="per_cta_per_phase",
            )
            epi_mems.append(mw)
            if w_desc.allocation_id in live_output_names:
                if w_desc.allocation_id not in prod_tensors:
                    prod_tensors.append(w_desc.allocation_id)
                out_events.append((w_desc.allocation_id, k0_id, epi_pid))

        epi_phase = LoopPhase(
            phase_id=epi_pid,
            iterations=1,
            instructions=epi_insts,
            memory_accesses=tuple(epi_mems),
        )
        kp0 = KernelPlan(
            kernel_id=k0_id,
            role="single",
            grid=grid,
            live_values=eff_live_est,
            loop_phases=tuple(loop_phases),
            epilogue_phases=(epi_phase,),
            produced_tensors=tuple(prod_tensors),
        )
        obl_pids_1k = {
            key: tuple(vals + ([f"{k0_id}:{epi_pid}"] if epi_extra_reads else []))
            for key, vals in per_con_phase_map.items()
        }
        obls = _build_region_obligations(
            region_stmts,
            analyzed,
            (kp0,),
            tuple(loc_rws),
            per_contraction_phase_ids=(obl_pids_1k if len(ordered_con_entries) > 1 else None),
        )
        return _RegionScheduleOption(
            kernels=(kp0,),
            internal_temporaries=(),
            output_events=tuple(out_events),
            local_rewrites=tuple(loc_rws),
            obligations=obls,
            strategy_tag=f"bilinear_{eng_summary_kind}",
            params={
                "engine": eng_summary_tag,
                "per_contraction_engines": per_con_engines_param,
                "tile_m": tm,
                "tile_n": tn,
                "tile_k": tk,
                "threads": threads,
                "staging_mode": st_mode,
                "staging_depth": st_depth,
                "staging_scope": st_scope,
                "swizzle_order": sw_ord,
                "swizzle_group": sw_g,
                "split_k": 1,
                "split_order": "split_inner",
                "residency_limit": res_lim,
            },
        )

    out_shape = tuple(analyzed.axis_map[a].extent for a in out_axes_all) or (1,)
    scratch_shape = (split_k,) + out_shape
    active_out_elems = max(1, primary_sa.domain_stats.active_points)
    ax_win_sc = dict(ax_win_out)
    ax_win_sc["__split__"] = 1
    ix_sc = (AxisRef("__split__"),) + (
        tuple(AxisRef(a) for a in out_axes_all)
        if out_axes_all
        else (ConstInt(0),)
    )
    k1_id = f"r{region_idx}_k1_merge"

    if split_contract_mode == "tuple_partial_state" and len(ordered_con_entries) >= 2:
        # Allocate SEPARATE partial-result buffers P_s = (x_{0,s}, ..., x_{m-1,s})!
        pass1_sc_writes: List[MemoryAccess] = []
        partial_buf_specs: List[Tuple[str, Tuple[int, ...], int, int, DType, str]] = []
        tuple_temps: List[TemporaryAllocation] = []
        total_sc_write_bytes = 0

        for c_pos, (meta_c, _, _) in enumerate(ordered_con_entries):
            acc_dt_i = meta_c.c_info.acc_dtype
            sc_id_i = f"tmp_splitk_r{region_idx}_c{c_pos}_s{split_k}"
            sc_bytes_i = split_k * _ceil_div(active_out_elems * acc_dt_i.bits, 8)
            sc_cap_i = _ceil_div(math.prod(scratch_shape) * acc_dt_i.bits, 8)
            sc_aligned_i = _align_up(max(sc_bytes_i, sc_cap_i), 128)
            total_sc_write_bytes += sc_bytes_i

            sc_strides_i = _IntermediateBufferDesc(
                var_name=f"split_{c_pos}",
                slot_name=None,
                allocation_id=sc_id_i,
                shape=scratch_shape,
                axes=("__split__",) + out_axes_all,
                dtype=acc_dt_i,
                producer_stmt=0,
                consumer_stmts=(),
            ).strides_bits
            ar_sc_w_i, _ = _build_access_relation(
                allocation_id=sc_id_i,
                tensor_shape=scratch_shape,
                tensor_strides_bits=sc_strides_i,
                signed_strides_bits=sc_strides_i,
                element_bits=acc_dt_i.bits,
                origin_bits=0,
                index_tuples=(ix_sc,),
                axis_window_extents=ax_win_sc,
                loop_step_by_axis={},
                access_class="affine",
                allocation_version=1,
            )
            acc_eb_i = max(1, _ceil_div(acc_dt_i.bits, 8))
            per_cta_sc_i = max(acc_eb_i, _ceil_div(sc_bytes_i, max(1, prod_ctas)))
            vec_sc_i = 16 if (per_cta_sc_i >= 16 and acc_eb_i <= 4 and 16 % acc_eb_i == 0) else acc_eb_i
            pass1_sc_writes.append(
                MemoryAccess(
                    access_id=f"{epi_pid}_scratch_write_{c_pos}",
                    allocation_id=sc_id_i,
                    direction="write",
                    element_bytes=acc_eb_i,
                    vector_bytes_per_lane=vec_sc_i,
                    lane_address_pattern="contiguous",
                    active_lanes_per_wave=min(
                        hw_caps.wave_width, max(1, per_cta_sc_i // vec_sc_i)
                    ),
                    row_pitch_bytes=max(
                        vec_sc_i,
                        _ceil_div(math.prod(out_shape) * acc_dt_i.bits, 8),
                    ),
                    cta_contiguous_span_bytes=max(
                        vec_sc_i, min(per_cta_sc_i, threads * vec_sc_i)
                    ),
                    wave_stride_bytes=hw_caps.wave_width * vec_sc_i,
                    cta_stride_bytes=per_cta_sc_i,
                    unique_bytes=sc_bytes_i,
                    allocated_bytes=sc_aligned_i,
                    issued_bytes_per_cta=per_cta_sc_i,
                    issued_byte_scope="per_cta_per_phase",
                    access_role="scratch",
                    allocation_ownership="scratch",
                    access_relation=ar_sc_w_i,
                )
            )
            partial_buf_specs.append((sc_id_i, scratch_shape, sc_bytes_i, sc_aligned_i, acc_dt_i, "sum"))
            tuple_temps.append(
                TemporaryAllocation(
                    allocation_id=sc_id_i,
                    device_id=0,
                    aligned_bytes=sc_aligned_i,
                    storage_region=f"sreg_{sc_id_i}",
                    acquire_event=base_k_idx,
                    release_event=base_k_idx + 2,
                )
            )

        epi_pass1 = LoopPhase(
            phase_id=epi_pid,
            iterations=1,
            instructions=(
                InstructionGroup(
                    group_id=f"{epi_pid}_store_addr",
                    op_class="int32_add",
                    count_per_wave=1.0,
                    unit_kind="lane_step",
                    dtype="int32",
                ),
            ),
            memory_accesses=tuple(pass1_sc_writes),
        )
        kp_pass1 = KernelPlan(
            kernel_id=k0_id,
            role="reduction_pass1",
            grid=grid,
            live_values=eff_live_est,
            loop_phases=tuple(loop_phases),
            epilogue_phases=(epi_pass1,),
            scratch_write_bytes=total_sc_write_bytes,
            produced_tensors=(),
        )
        kp_pass2, merge_events = _make_tuple_split_merge_kernel(
            kernel_id=k1_id,
            partial_buffers=partial_buf_specs,
            split_factor=split_k,
            out_axes=out_axes_all,
            writes=writes,
            live_output_names=live_output_names,
            epilogue_op_counts=epi_ops_outside_folds,
            hw_caps=hw_caps,
            analyzed=analyzed,
        )
        internal_temps: Tuple[TemporaryAllocation, ...] = tuple(tuple_temps)
    else:
        scratch_bytes = split_k * _ceil_div(
            active_out_elems * working_acc_dtype.bits, 8
        )
        scratch_cap_bytes = _ceil_div(
            math.prod(scratch_shape) * working_acc_dtype.bits, 8
        )
        scratch_aligned = _align_up(max(scratch_bytes, scratch_cap_bytes), 128)
        scratch_id = f"tmp_splitk_r{region_idx}_s{split_k}"

        scratch_strides = _IntermediateBufferDesc(
            var_name="split",
            slot_name=None,
            allocation_id=scratch_id,
            shape=scratch_shape,
            axes=("__split__",) + out_axes_all,
            dtype=working_acc_dtype,
            producer_stmt=0,
            consumer_stmts=(),
        ).strides_bits

        ar_sc_write, _ = _build_access_relation(
            allocation_id=scratch_id,
            tensor_shape=scratch_shape,
            tensor_strides_bits=scratch_strides,
            signed_strides_bits=scratch_strides,
            element_bits=working_acc_dtype.bits,
            origin_bits=0,
            index_tuples=(ix_sc,),
            axis_window_extents=ax_win_sc,
            loop_step_by_axis={},
            access_class="affine",
            allocation_version=1,
        )
        acc_eb = max(1, _ceil_div(working_acc_dtype.bits, 8))
        per_cta_sc = max(acc_eb, _ceil_div(scratch_bytes, max(1, prod_ctas)))
        vec_sc = 16 if (per_cta_sc >= 16 and acc_eb <= 4 and 16 % acc_eb == 0) else acc_eb
        mem_sc_w = MemoryAccess(
            access_id=f"{epi_pid}_scratch_write",
            allocation_id=scratch_id,
            direction="write",
            element_bytes=acc_eb,
            vector_bytes_per_lane=vec_sc,
            lane_address_pattern="contiguous",
            active_lanes_per_wave=min(
                hw_caps.wave_width, max(1, per_cta_sc // vec_sc)
            ),
            row_pitch_bytes=max(
                vec_sc,
                _ceil_div(math.prod(out_shape) * working_acc_dtype.bits, 8),
            ),
            cta_contiguous_span_bytes=max(
                vec_sc, min(per_cta_sc, threads * vec_sc)
            ),
            wave_stride_bytes=hw_caps.wave_width * vec_sc,
            cta_stride_bytes=per_cta_sc,
            unique_bytes=scratch_bytes,
            allocated_bytes=scratch_aligned,
            issued_bytes_per_cta=per_cta_sc,
            issued_byte_scope="per_cta_per_phase",
            access_role="scratch",
            allocation_ownership="scratch",
            access_relation=ar_sc_write,
        )
        epi_pass1 = LoopPhase(
            phase_id=epi_pid,
            iterations=1,
            instructions=(
                InstructionGroup(
                    group_id=f"{epi_pid}_store_addr",
                    op_class="int32_add",
                    count_per_wave=1.0,
                    unit_kind="lane_step",
                    dtype="int32",
                ),
            ),
            memory_accesses=(mem_sc_w,),
        )
        kp_pass1 = KernelPlan(
            kernel_id=k0_id,
            role="reduction_pass1",
            grid=grid,
            live_values=eff_live_est,
            loop_phases=tuple(loop_phases),
            epilogue_phases=(epi_pass1,),
            scratch_write_bytes=scratch_bytes,
            produced_tensors=(),
        )

        kp_pass2, merge_events = _make_split_merge_kernel(
            kernel_id=k1_id,
            scratch_alloc_id=scratch_id,
            scratch_shape=scratch_shape,
            scratch_bytes=scratch_bytes,
            scratch_aligned_bytes=scratch_aligned,
            acc_dtype=working_acc_dtype,
            combine_op="sum",
            split_factor=split_k,
            out_axes=out_axes_all,
            writes=writes,
            live_output_names=live_output_names,
            epilogue_op_counts=epi_ops_outside_folds,
            hw_caps=hw_caps,
            analyzed=analyzed,
        )
        internal_temps = (
            TemporaryAllocation(
                allocation_id=scratch_id,
                device_id=0,
                aligned_bytes=scratch_aligned,
                storage_region=f"sreg_{scratch_id}",
                acquire_event=base_k_idx,
                release_event=base_k_idx + 2,
            ),
        )

    if epi_extra_reads:
        ph_m = kp_pass2.loop_phases[0]
        extra_mems = [
            _instantiate_memory_access(
                er_desc,
                access_id=f"{ph_m.phase_id}_ext_read_{ei}",
                wave_width=hw_caps.wave_width,
                threads_per_cta=kp_pass2.grid.threads_per_cta,
                productive_ctas=max(1, kp_pass2.grid.productive_ctas),
                iterations=1,
                axis_window_extents={
                    a: t
                    for a, t in zip(
                        kp_pass2.grid.task_mapping.task_axes,  # type: ignore[union-attr]
                        kp_pass2.grid.task_mapping.tile_extents,  # type: ignore[union-attr]
                    )
                },
                loop_step_by_axis={},
                preferred_vec_bytes=16,
                issued_byte_scope="per_cta_per_phase",
            )
            for ei, er_desc in enumerate(epi_extra_reads)
        ]
        ph_m_new = LoopPhase(
            phase_id=ph_m.phase_id,
            iterations=ph_m.iterations,
            instructions=ph_m.instructions,
            memory_accesses=tuple(extra_mems) + ph_m.memory_accesses,
            edges=ph_m.edges,
        )
        kp_pass2 = KernelPlan(
            kernel_id=kp_pass2.kernel_id,
            role=kp_pass2.role,
            grid=kp_pass2.grid,
            live_values=kp_pass2.live_values,
            loop_phases=(ph_m_new,),
            scratch_read_bytes=kp_pass2.scratch_read_bytes,
            produced_tensors=kp_pass2.produced_tensors,
        )

    merge_pid_qual = f"{kp_pass2.kernel_id}:{kp_pass2.loop_phases[0].phase_id}"
    obl_pids_2k = {
        key: tuple(vals + [merge_pid_qual])
        for key, vals in per_con_phase_map.items()
    }
    obls = _build_region_obligations(
        region_stmts,
        analyzed,
        (kp_pass1, kp_pass2),
        tuple(loc_rws),
        per_contraction_phase_ids=(obl_pids_2k if len(ordered_con_entries) > 1 else None),
    )
    return _RegionScheduleOption(
        kernels=(kp_pass1, kp_pass2),
        internal_temporaries=internal_temps,
        output_events=tuple(merge_events),
        local_rewrites=tuple(loc_rws),
        obligations=obls,
        strategy_tag=f"bilinear_{eng_summary_kind}_splitk",
        params={
            "engine": eng_summary_tag,
            "per_contraction_engines": per_con_engines_param,
            "tile_m": tm,
            "tile_n": tn,
            "tile_k": tk,
            "threads": threads,
            "staging_mode": st_mode,
            "staging_depth": st_depth,
            "staging_scope": st_scope,
            "swizzle_order": sw_ord,
            "swizzle_group": sw_g,
            "split_k": split_k,
            "split_order": split_ord,
            "split_partial_state": split_contract_mode,
            "residency_limit": res_lim,
        },
    )


def _wrap_eager_region_options(
    opts: Sequence[_RegionScheduleOption],
) -> List[_LazyRegionOption]:
    return [
        _LazyRegionOption(
            sort_key=_canonical_tuple_sort_key(_region_option_canonical_key(o)),
            eager=o,
            kernel_count=len(o.kernels),
        )
        for o in opts
    ]


def _lower_bilinear_region(
    region_idx: int,
    base_k_idx: int,
    region_stmts: Tuple[int, ...],
    contractions: Sequence[ContractionInfo],
    analyzed: AnalyzedWorkload,
    hw: HardwareProfile,
    hw_caps: ExtractedHardwareCapabilities,
    let_buffers: Mapping[Tuple[str, Optional[str]], _IntermediateBufferDesc],
    rewrites_by_site: Mapping[SiteIdentifier, Tuple[Rewrite, ...]],
    site_by_stmt_path: Mapping[Tuple[int, Tuple[str, ...]], SiteId],
) -> List[_LazyRegionOption]:
    """Hardware-parameterized lazy lowering for 1 or multiple bilinear contractions in a region."""
    reads, writes = _collect_region_io_descriptors(region_stmts, analyzed, let_buffers)
    live_output_names = {tv.name for tv in analyzed.spec.tensors if tv.role in ("output", "inout")}
    merged_ops = _merge_region_op_counts(region_stmts, analyzed)
    c_primary = contractions[0]

    has_spatial_stencil = (
        len(contractions) == 1
        and any(
            ai.has_stencil
            for s_idx in region_stmts
            for ai in analyzed.statements[s_idx].accesses
        )
    )
    if has_spatial_stencil and c_primary.n_extent == 1 and len(c_primary.m_axes) >= 2:
        return _wrap_eager_region_options(
            _lower_spatial_stencil_contraction(
                region_idx=region_idx,
                region_stmts=region_stmts,
                c_info=c_primary,
                reads=reads,
                writes=writes,
                merged_ops=merged_ops,
                live_output_names=live_output_names,
                analyzed=analyzed,
                hw=hw,
                hw_caps=hw_caps,
            )
        )

    simt_set = {k.lower() for k in hw_caps.supported_simt_keys}
    per_con_meta: List[_ContractionLoweringMeta] = []
    stmt_con_ordinals: Dict[int, int] = {}

    for c_sub in contractions:
        ord_in_stmt = stmt_con_ordinals.get(c_sub.stmt_index, 0)
        stmt_con_ordinals[c_sub.stmt_index] = ord_in_stmt + 1
        eff_k_axes, eff_k_ext, eff_macs, fold_node = _effective_contraction_reduction(
            c_sub, ord_in_stmt, analyzed
        )
        pre_op_terms = _extract_fold_pre_op_terms(fold_node, c_sub)
        exact_sid = site_by_stmt_path.get((c_sub.stmt_index, ("contraction", str(ord_in_stmt))))
        eff_sid: SiteIdentifier = (
            exact_sid if exact_sid is not None else f"stmt:{c_sub.stmt_index}:contraction:{ord_in_stmt}"
        )
        tiling_rw: Optional[Rewrite] = None
        reassoc_rw: Optional[Rewrite] = None
        if exact_sid is not None:
            for rw in rewrites_by_site.get(exact_sid, ()):
                if rw.rule_id == "bilinear_reduction_tiling":
                    tiling_rw = rw
                elif rw.rule_id == "reduction_reassociation":
                    reassoc_rw = rw

        sub_mm_modes = _match_supported_matrix_modes(
            c_sub.mul_dtype,
            c_sub.acc_dtype,
            analyzed.spec.numerics.allow_tf32,
            hw_caps,
        )
        dt_canon_sub = _canon_dtype_str(c_sub.mul_dtype.value)
        sub_simt_ok = (
            (dt_canon_sub == "fp32" and "fp32_fma" in simt_set)
            or (dt_canon_sub == "fp16" and ("fp16x2_fma" in simt_set or "cvt_f16_to_f32" in simt_set))
            or (dt_canon_sub == "bf16" and ("bf16_fma" in simt_set or "cvt_bf16_to_f32" in simt_set))
            or (
                dt_canon_sub in {"int32", "uint32", "int16", "uint16", "int8", "uint8"}
                and "int32_mul" in simt_set
            )
        )
        sub_eng_specs: List[Tuple[str, Optional[MatrixModeCapability]]] = [
            ("matrix", mm) for mm in sub_mm_modes
        ]
        if sub_simt_ok:
            sub_eng_specs.append(("simt", None))
        if not sub_eng_specs:
            sub_eng_specs.append(("matrix_unsupported", None))

        fold_allocs, lhs_allocs, rhs_allocs = _extract_fold_operand_allocs(
            fold_node, c_sub, let_buffers
        )
        red_res = ReductionResult(
            site_id=eff_sid,
            reduction_domain=eff_k_axes,
            mul_dtype=c_sub.mul_dtype,
            acc_dtype=c_sub.acc_dtype,
            combine="sum",
            identity=0.0,
            partial_result_ports=(f"partial_r{region_idx}_s{c_sub.stmt_index}_c{ord_in_stmt}",),
            downstream_consumers=(c_sub.target_name,),
        )
        per_con_meta.append(
            _ContractionLoweringMeta(
                ord_in_stmt=ord_in_stmt,
                c_info=c_sub,
                eff_k_axes=eff_k_axes,
                eff_k_ext=eff_k_ext,
                eff_macs=eff_macs,
                pre_op_terms=pre_op_terms,
                tiling_rw=tiling_rw,
                reassoc_rw=reassoc_rw,
                reduction_result=red_res,
                engine_specs=tuple(sub_eng_specs),
                fold_allocs=fold_allocs,
                lhs_allocs=lhs_allocs,
                rhs_allocs=rhs_allocs,
            )
        )

    # Independent per-contraction engine tuples (each contraction selects its own compatible mode!)
    engine_combos = itertools.product(*(m.engine_specs for m in per_con_meta))

    working_acc_dtype = sorted(
        (m.c_info.acc_dtype for m in per_con_meta),
        key=lambda dt: (-dt.bits, dt.value),
    )[0]
    m_ext = max(1, max(m.c_info.m_extent for m in per_con_meta))
    n_ext = max(1, max(m.c_info.n_extent for m in per_con_meta))
    min_k_ext = min(m.eff_k_ext for m in per_con_meta)

    thread_choices = tuple(
        w * hw_caps.wave_width
        for w in (2, 4, 8)
        if w * hw_caps.wave_width <= hw_caps.max_threads_per_block
    ) or (min(hw_caps.max_threads_per_block, hw_caps.wave_width),)

    # Include direct_register, full two-operand staging, AND single-operand staging (stage_lhs_only, stage_rhs_only)
    staging_variants: List[Tuple[Optional[str], int, str]] = [(None, 1, "direct_register")]
    for d in hw_caps.async_staged_depths:
        staging_variants.append(("async_global_to_shared", d, "stage_both"))
        if d in (1, 2):
            staging_variants.append(("async_global_to_shared", d, "stage_lhs_only"))
            staging_variants.append(("async_global_to_shared", d, "stage_rhs_only"))
    for d in hw_caps.sync_staged_depths:
        staging_variants.append(("sync_global_to_shared", d, "stage_both"))
        if not hw_caps.async_staged_depths and d == 1:
            staging_variants.append(("sync_global_to_shared", d, "stage_lhs_only"))
            staging_variants.append(("sync_global_to_shared", d, "stage_rhs_only"))

    out_axes_all = c_primary.batch_axes + c_primary.m_axes + c_primary.n_axes
    m_axes_set = set(c_primary.m_axes)
    n_axes_set = set(c_primary.n_axes)
    primary_sa = analyzed.statements[region_stmts[-1]]
    primary_stmt = analyzed.spec.body[region_stmts[-1]]
    epi_ops_outside_folds = _compute_non_fold_epilogue_ops(region_stmts, analyzed)

    # Prove (P, oplus, F) partial-state contract before allowing split_k > 1
    base_reassoc_ok = (
        len(writes) == 1
        and analyzed.spec.numerics.accumulation.allow_split_reduction
        and all(
            m.reassoc_rw is not None
            and _is_contraction_reassoc_permitted(m.c_info, analyzed.spec.numerics)
            for m in per_con_meta
        )
    )
    split_contract_mode = "unsplittable"
    if base_reassoc_ok:
        if len(per_con_meta) == 1:
            split_contract_mode = "single_linear_sum"
        elif len(region_stmts) == 1 and not isinstance(primary_stmt, Collective):
            disjoint_ok, _ = _expr_has_nested_folds_or_outer_reduction_dep(
                primary_stmt.expr, primary_sa.domain_stats.axes
            )
            if disjoint_ok:
                if _is_pure_linear_homogeneous_sum_expr(
                    primary_stmt.expr, [m.c_info for m in per_con_meta]
                ):
                    split_contract_mode = "single_linear_sum"
                else:
                    split_contract_mode = "tuple_partial_state"

    can_split_k = split_contract_mode != "unsplittable"
    split_specs: List[Tuple[int, str]] = [(1, "split_inner")]
    if can_split_k:
        for sk in (2, 4, 8, 16):
            split_specs.append((sk, "split_inner"))
            split_specs.append((sk, "split_outer"))

    res_cache: Dict[Tuple[int, LiveValueEstimate], int] = {}
    lazy_options: List[_LazyRegionOption] = []
    max_acc_bits = max(m.c_info.acc_dtype.bits for m in per_con_meta)
    max_mul_bits = max(m.c_info.mul_dtype.bits for m in per_con_meta)

    for eng_combo in engine_combos:
        raw_entries = [
            (per_con_meta[idx], eng_combo[idx][0], eng_combo[idx][1])
            for idx in range(len(per_con_meta))
        ]
        # Order independent contractions in a multi-contraction statement canonically so
        # `BF16 + FP32` and `FP32 + BF16` produce identical canonical schedules!
        if len(raw_entries) > 1 and len(region_stmts) == 1:
            ordered_entries_tup = tuple(
                sorted(
                    raw_entries,
                    key=lambda item: (
                        0 if item[1] == "matrix" else (1 if item[1] == "simt" else 2),
                        (item[2].mode_id if (item[1] == "matrix" and item[2] is not None) else item[1]),
                        item[0].c_info.mul_dtype.value,
                        item[0].c_info.acc_dtype.value,
                        item[0].eff_k_ext,
                        item[0].eff_macs,
                        item[0].ord_in_stmt,
                    ),
                )
            )
        else:
            ordered_entries_tup = tuple(raw_entries)

        c_primary = ordered_entries_tup[0][0].c_info
        out_axes_all = c_primary.batch_axes + c_primary.m_axes + c_primary.n_axes
        m_axes_set = set(c_primary.m_axes)
        n_axes_set = set(c_primary.n_axes)

        active_mms = [
            mm for _, ek, mm in ordered_entries_tup if ek == "matrix" and mm is not None
        ]
        has_unsu = any(ek == "matrix_unsupported" for _, ek, _ in ordered_entries_tup)
        if has_unsu:
            eng_summary_kind = "matrix_unsupported"
            eng_rank = 2
        elif active_mms:
            eng_summary_kind = "matrix"
            eng_rank = 0
        else:
            eng_summary_kind = "simt"
            eng_rank = 1

        if len(ordered_entries_tup) == 1:
            ek0, mm0 = ordered_entries_tup[0][1], ordered_entries_tup[0][2]
            eng_summary_tag = mm0.mode_id if (ek0 == "matrix" and mm0 is not None) else ek0
        else:
            eng_summary_tag = "+".join(
                (mm.mode_id if (ek == "matrix" and mm is not None) else ek)
                for _, ek, mm in ordered_entries_tup
            )

        if active_mms:
            atom_m = max(mm.tile_m for mm in active_mms)
            atom_n = max(mm.tile_n for mm in active_mms)
            atom_k = max(mm.tile_k for mm in active_mms)
            raw_mn_mults: Tuple[Tuple[int, int], ...] = (
                (1, 4),
                (4, 4),
                (8, 8),
                (8, 16),
                (16, 8),
                (16, 16),
            )
            raw_k_mults: Tuple[int, ...] = (1, 2, 4)
        elif eng_summary_kind == "simt":
            atom_m = max(4, int(round(math.sqrt(float(hw_caps.wave_width)))))
            atom_n = max(4, hw_caps.wave_width // atom_m)
            atom_k = 8
            raw_mn_mults = ((2, 4), (4, 8), (8, 8))
            raw_k_mults = (1, 2)
        else:
            atom_m, atom_n, atom_k = 16, 16, 16
            raw_mn_mults = ((4, 4),)
            raw_k_mults = (1,)

        tile_shapes: List[Tuple[int, int, int]] = []
        seen_tiles: Set[Tuple[int, int, int]] = set()
        for mult_m, mult_n in raw_mn_mults:
            tm_raw = mult_m * atom_m
            tn_raw = mult_n * atom_n
            if active_mms:
                tm = min(tm_raw, max(atom_m, _ceil_div(m_ext, atom_m) * atom_m))
                tn = min(tn_raw, max(atom_n, _ceil_div(n_ext, atom_n) * atom_n))
            else:
                tm = max(1, min(tm_raw, m_ext))
                tn = max(1, min(tn_raw, n_ext))
            for mult_k in raw_k_mults:
                tk_raw = mult_k * atom_k
                if active_mms:
                    tk = min(tk_raw, max(atom_k, _ceil_div(min_k_ext, atom_k) * atom_k))
                else:
                    tk = max(1, min(tk_raw, min_k_ext))
                key = (tm, tn, tk)
                if key not in seen_tiles:
                    seen_tiles.add(key)
                    tile_shapes.append(key)

        for tm, tn, tk in tile_shapes:
            m_axes, m_grid, m_tiles = _decompose_tile_over_axes(c_primary.m_axes, tm, analyzed)
            n_axes, n_grid, n_tiles = _decompose_tile_over_axes(c_primary.n_axes, tn, analyzed)
            b_axes = c_primary.batch_axes
            b_grid = tuple(analyzed.axis_map[a].extent for a in b_axes)
            b_tiles = tuple(1 for _ in b_axes)

            task_axes = b_axes + m_axes + n_axes
            task_grid = b_grid + m_grid + n_grid
            task_tiles = b_tiles + m_tiles + n_tiles
            if not task_axes:
                first_k = ordered_entries_tup[0][0].eff_k_axes[0]
                task_axes = (first_k,)
                task_grid = (1,)
                task_tiles = (1,)

            m_grid_tot = math.prod(m_grid) if m_grid else 1
            n_grid_tot = math.prod(n_grid) if n_grid else 1

            swizzle_choices: List[Tuple[str, int]] = [("lexicographic", 1)]
            if m_grid_tot >= 2 and n_grid_tot >= 2:
                for g_sz in (4, 8):
                    if g_sz <= max(m_grid_tot, n_grid_tot):
                        swizzle_choices.append(("swizzle_group", g_sz))

            min_total_k_iters = min(max(1, _ceil_div(ent[0].eff_k_ext, tk)) for ent in ordered_entries_tup)
            base_prod_ctas = _compute_productive_ctas_for_axes(
                task_axes,
                task_grid,
                task_tiles,
                1,
                analyzed,
                primary_sa.domain_stats.active_points,
            )

            for st_mode, st_depth, st_scope in staging_variants:
                # Exact staged SMEM accounting across ALL distinct live staged operand tiles * staging_depth!
                smem_dyn = 0
                has_any_staged_op = False
                if st_mode is not None:
                    for meta_c, _, _ in ordered_entries_tup:
                        con_reads_probe = (
                            list(reads)
                            if len(ordered_entries_tup) == 1
                            else [rd for rd in reads if rd.allocation_id in meta_c.fold_allocs]
                        )
                        tot_k_probe = max(1, _ceil_div(meta_c.eff_k_ext, tk))
                        ax_win_probe: Dict[str, int] = {a: t for a, t in zip(task_axes, task_tiles)}
                        k_ax_d, _, k_ti_d = _decompose_tile_over_axes(meta_c.eff_k_axes, tk, analyzed)
                        loop_steps_probe: Dict[str, int] = {}
                        for ka_p, kt_p in zip(k_ax_d, k_ti_d):
                            ax_win_probe[ka_p] = kt_p
                            loop_steps_probe[ka_p] = kt_p
                        for r_desc in con_reads_probe:
                            if _should_stage_bilinear_operand(
                                r_desc,
                                lhs_allocs=meta_c.lhs_allocs,
                                rhs_allocs=meta_c.rhs_allocs,
                                m_axes_set=m_axes_set,
                                n_axes_set=n_axes_set,
                                st_mode=st_mode,
                                st_scope=st_scope,
                            ):
                                has_any_staged_op = True
                                tile_b_probe = _estimate_staged_operand_tile_bytes(
                                    r_desc,
                                    ax_win_cta=ax_win_probe,
                                    loop_steps=loop_steps_probe,
                                    prod_ctas=max(1, base_prod_ctas),
                                    iterations=tot_k_probe,
                                )
                                smem_dyn += tile_b_probe * st_depth
                    if not has_any_staged_op:
                        continue

                if smem_dyn > hw_caps.max_shared_bytes_per_block:
                    continue

                for threads in thread_choices:
                    waves_cta = max(1, threads // hw_caps.wave_width)
                    wave_gm, wave_gn = _factor_wave_grid_2d(
                        waves_cta, tm, tn, max(1, atom_m), max(1, atom_n)
                    )
                    sub_m = _ceil_div(tm, wave_gm)
                    sub_n = _ceil_div(tn, wave_gn)

                    # All partial states persist. The busiest wave holds whole
                    # instruction atoms, even for predicated output lanes.
                    acc_words_per_lane = 0
                    frag_words = 0
                    for meta, engine, mode in ordered_entries_tup:
                        info = meta.c_info
                        if engine != "matrix" or mode is None:
                            acc_words_per_lane += _ceil_div(tm * tn * info.acc_dtype.bits, threads * 32)
                            continue
                        demand = matrix_lane_words(
                            tile=(tm, tn, tk), instruction=(mode.tile_m, mode.tile_n, mode.tile_k),
                            wave_grid=(wave_gm, wave_gn), wave_width=hw_caps.wave_width,
                            operand_bits=info.mul_dtype.bits,
                            accumulator_bits=max(info.acc_dtype.bits, DTYPE_BITS.get(mode.accum_dtype, 0)),
                        )
                        acc_words_per_lane += demand.accumulator
                        frag_words = max(frag_words, demand.fragment)
                    if active_mms:
                        frag_words = max(2, frag_words)
                    else:
                        lane_elems = max(1, _ceil_div(tm * tn, max(1, threads)))
                        lane_m = max(1, int(round(math.sqrt(float(lane_elems)))))
                        lane_n = _ceil_div(lane_elems, lane_m)
                        frag_words = max(2, _ceil_div((lane_m + lane_n) * max_mul_bits, 32))

                    # Keep synchronous transfer buffers separate. A barrier
                    # alone does not establish reuse of physical registers.
                    if st_mode is None or st_scope == "direct_register":
                        direct_buf_words = _ceil_div(
                            (sub_m + sub_n) * min(tk, max(atom_k, 16)) * max_mul_bits,
                            hw_caps.wave_width * 32,
                        )
                        prefetch_words = max(0, direct_buf_words - frag_words)
                    elif st_scope == "stage_both":
                        if st_mode == "async_global_to_shared":
                            prefetch_words = 0
                        else:
                            prefetch_words = _ceil_div((tm + tn) * tk * max_mul_bits, max(1, threads) * 32)
                    else:
                        unstaged_sub = sub_n if st_scope == "stage_lhs_only" else sub_m
                        staged_dim = tm if st_scope == "stage_lhs_only" else tn
                        unstaged_direct_words = _ceil_div(
                            unstaged_sub * min(tk, max(atom_k, 16)) * max_mul_bits,
                            hw_caps.wave_width * 32,
                        )
                        staged_sync_words = (
                            0
                            if st_mode == "async_global_to_shared"
                            else _ceil_div(staged_dim * tk * max_mul_bits, max(1, threads) * 32)
                        )
                        prefetch_words = staged_sync_words + max(0, unstaged_direct_words - frag_words // 2)

                    live_est = LiveValueEstimate(
                        accumulator_words=acc_words_per_lane,
                        fragment_words=frag_words,
                        prefetch_words=prefetch_words,
                        reduction_words=0,
                        index_words=8,
                        control_words=4,
                        shared_static_bytes=0,
                        shared_dynamic_bytes=smem_dyn,
                        working_dtype=working_acc_dtype.value,
                        unroll_factor=1,
                        pipeline_depth=st_depth,
                    )

                    res_key = (threads, live_est)
                    nat_cap = res_cache.get(res_key)
                    if nat_cap is None:
                        probe_grid = GridPlan(
                            grid_shape=(1, 1, 1),
                            threads_per_cta=threads,
                            logical_task_shape=(1,),
                            productive_ctas=1,
                        )
                        res_eval = evaluate_residency(probe_grid, live_est, hw)
                        nat_cap = 0 if res_eval.spill_risk else int(res_eval.capacity_blocks_per_cu)
                        res_cache[res_key] = nat_cap

                    if nat_cap < 1:
                        continue

                    clamps_list = _derive_occupancy_clamps(nat_cap, waves_cta, hw_caps)

                    for sw_ord, sw_g in swizzle_choices:
                        for split_k, split_ord in split_specs:
                            if split_k > 1 and min_total_k_iters < split_k:
                                continue

                            for res_lim in clamps_list:
                                structural_group = (
                                    0,
                                    eng_rank,
                                    eng_summary_tag,
                                    tm,
                                    tn,
                                    tk,
                                    "" if st_mode is None else st_mode,
                                    st_scope,
                                    st_depth,
                                )
                                sort_k = structural_group + (
                                    threads,
                                    0 if res_lim is None else res_lim,
                                    sw_ord,
                                    sw_g,
                                    split_k,
                                    split_ord,
                                )
                                builder_fn = functools.partial(
                                    _build_single_bilinear_option,
                                    region_idx=region_idx,
                                    base_k_idx=base_k_idx,
                                    region_stmts=region_stmts,
                                    analyzed=analyzed,
                                    hw_caps=hw_caps,
                                    c_primary=c_primary,
                                    primary_sa=primary_sa,
                                    ordered_con_entries=ordered_entries_tup,
                                    reads=reads,
                                    writes=writes,
                                    live_output_names=live_output_names,
                                    epi_ops_outside_folds=epi_ops_outside_folds,
                                    out_axes_all=out_axes_all,
                                    m_axes_set=m_axes_set,
                                    n_axes_set=n_axes_set,
                                    b_axes=b_axes,
                                    m_axes=m_axes,
                                    n_axes=n_axes,
                                    task_axes=task_axes,
                                    task_grid=task_grid,
                                    task_tiles=task_tiles,
                                    eng_summary_kind=eng_summary_kind,
                                    eng_summary_tag=eng_summary_tag,
                                    working_acc_dtype=working_acc_dtype,
                                    tm=tm,
                                    tn=tn,
                                    tk=tk,
                                    st_mode=st_mode,
                                    st_depth=st_depth,
                                    st_scope=st_scope,
                                    smem_dyn=smem_dyn,
                                    threads=threads,
                                    waves_cta=waves_cta,
                                    wave_gm=wave_gm,
                                    wave_gn=wave_gn,
                                    sub_m=sub_m,
                                    sub_n=sub_n,
                                    live_est=live_est,
                                    sw_ord=sw_ord,
                                    sw_g=sw_g,
                                    split_k=split_k,
                                    split_ord=split_ord,
                                    split_contract_mode=split_contract_mode,
                                    res_lim=res_lim,
                                )
                                lazy_options.append(
                                    _LazyRegionOption(
                                        sort_key=sort_k,
                                        builder=builder_fn,
                                        kernel_count=(2 if split_k > 1 else 1),
                                        structural_group=structural_group,
                                    )
                                )

    return lazy_options


def _lower_spatial_stencil_contraction(
    *,
    region_idx: int,
    region_stmts: Tuple[int, ...],
    c_info: ContractionInfo,
    reads: Tuple[_RegionAccessDescriptor, ...],
    writes: Tuple[_RegionAccessDescriptor, ...],
    merged_ops: Mapping[str, float],
    live_output_names: Set[str],
    analyzed: AnalyzedWorkload,
    hw: HardwareProfile,
    hw_caps: ExtractedHardwareCapabilities,
) -> List[_RegionScheduleOption]:
    """Spatial ND tiling for strided/dilated stencil contractions using exact projected coordinate footprints."""
    spatial_axes = c_info.batch_axes + c_info.m_axes
    filter_axes, filter_vol, _, _ = _effective_contraction_reduction(c_info, 0, analyzed)
    primary_sa = analyzed.statements[region_stmts[-1]]

    tile_2d_choices = ((8, 8), (8, 16), (16, 16), (16, 32))
    thread_choices = tuple(
        w * hw_caps.wave_width
        for w in (1, 2, 4)
        if w * hw_caps.wave_width <= hw_caps.max_threads_per_block
    ) or (min(hw_caps.max_threads_per_block, hw_caps.wave_width),)

    staging_choices: List[Optional[str]] = [None]
    if hw_caps.sync_staged_depths:
        staging_choices.append("sync_global_to_shared")
    if hw_caps.async_staged_depths:
        staging_choices.append("async_global_to_shared")

    options: List[_RegionScheduleOption] = []
    seen_spatial_tiles: Set[Tuple[int, ...]] = set()

    for th_y, th_x in tile_2d_choices:
        tile_list: List[int] = []
        grid_list: List[int] = []
        for idx, ax_n in enumerate(spatial_axes):
            ext = max(1, analyzed.axis_map[ax_n].extent)
            if idx == len(spatial_axes) - 2:
                t_v = min(ext, th_y)
            elif idx == len(spatial_axes) - 1:
                t_v = min(ext, th_x)
            else:
                t_v = 1
            tile_list.append(t_v)
            grid_list.append(_ceil_div(ext, t_v))

        t_tup = tuple(tile_list)
        if t_tup in seen_spatial_tiles:
            continue
        seen_spatial_tiles.add(t_tup)
        g_tup = tuple(grid_list)
        out_tile_pts = math.prod(t_tup)

        ax_win: Dict[str, int] = {a: t for a, t in zip(spatial_axes, t_tup)}
        for fa in filter_axes:
            ax_win[fa] = max(1, analyzed.axis_map[fa].extent)

        for threads in thread_choices:
            waves_cta = max(1, threads // hw_caps.wave_width)
            tm = _make_task_mapping(
                task_axes=spatial_axes,
                task_grid_shape=g_tup,
                tile_extents=t_tup,
                analyzed=analyzed,
                order="lexicographic",
            )
            prod_ctas = _compute_productive_ctas_for_axes(
                spatial_axes,
                g_tup,
                t_tup,
                1,
                analyzed,
                primary_sa.domain_stats.active_points,
            )

            for st_mode in staging_choices:
                k_id = f"r{region_idx}_k0"
                p_id = f"{k_id}_stencil_phase"

                mems: List[MemoryAccess] = []
                edges: List[DependencyEdge] = []
                halo_smem_bytes = 0

                for r_idx, r_desc in enumerate(reads):
                    is_spatial_payload = (
                        r_desc.access_role == "payload"
                        and bool(set(r_desc.referenced_axes) & set(spatial_axes))
                    )
                    use_stage = st_mode is not None and is_spatial_payload

                    # Pre-build exact AccessRelation to obtain exact projected distinct count (e.g. 10x10 = 100!)
                    ar_probe, _ = _build_access_relation(
                        allocation_id=r_desc.allocation_id,
                        tensor_shape=r_desc.shape,
                        tensor_strides_bits=r_desc.strides_bits,
                        signed_strides_bits=r_desc.signed_strides_bits,
                        element_bits=r_desc.element_bits,
                        origin_bits=r_desc.origin_bits,
                        index_tuples=r_desc.index_tuples,
                        axis_window_extents=ax_win,
                        loop_step_by_axis={},
                        access_class=r_desc.index_class,
                        allocation_version=r_desc.allocation_version,
                        precomputed_index_sites=r_desc.serialized_index_sites,
                    )
                    elem_b = max(1, _ceil_div(r_desc.element_bits, 8))
                    distinct_cta_elems = max(1, int(ar_probe.cta_distinct_elements or 1))
                    distinct_cta_bytes = _ceil_div(distinct_cta_elems * r_desc.element_bits, 8)
                    unshared_tap_bytes = _ceil_div(
                        out_tile_pts * max(1, filter_vol) * r_desc.element_bits, 8
                    )

                    if use_stage:
                        # Staged shared-memory halo: load ONLY the exact distinct referenced elements (e.g. 400 B, NEVER 1444 B!)
                        mr = _instantiate_memory_access(
                            r_desc,
                            access_id=f"{p_id}_read_{r_idx}",
                            wave_width=hw_caps.wave_width,
                            threads_per_cta=threads,
                            productive_ctas=max(1, prod_ctas),
                            iterations=1,
                            axis_window_extents=ax_win,
                            loop_step_by_axis={},
                            preferred_vec_bytes=16,
                            direction_override="staged_global_to_shared",
                            issued_byte_scope="per_cta_per_phase",
                            buffer_id=f"halo_buf_{r_idx}",
                            movement_contract="staged_shared",
                            explicit_issued_bytes_per_cta=distinct_cta_bytes,
                        )
                        mems.append(mr)
                        halo_smem_bytes += distinct_cta_bytes
                        smem_w, smem_r = _make_shared_stage_accesses(
                            phase_id=p_id,
                            operand_tag=f"halo{r_idx}",
                            buffer_id=f"halo_buf_{r_idx}",
                            element_bytes=elem_b,
                            tile_bytes=distinct_cta_bytes,
                            allocated_smem_bytes=distinct_cta_bytes,
                            wave_read_bytes=unshared_tap_bytes,
                            wave_width=hw_caps.wave_width,
                            threads_per_cta=threads,
                        )
                        smem_w = MemoryAccess.from_dict({**smem_w.to_dict(), "issued_byte_scope": "per_cta_per_phase"})
                        smem_r = MemoryAccess.from_dict({**smem_r.to_dict(), "issued_byte_scope": "per_cta_per_phase"})
                        mems.append(smem_w)
                        mems.append(smem_r)
                        edges.append(
                            DependencyEdge(mr.access_id, smem_w.access_id, iter_distance=0, kind="memory_wait")
                        )
                        edges.append(
                            DependencyEdge(smem_w.access_id, smem_r.access_id, iter_distance=0, kind="barrier")
                        )
                    else:
                        # Direct unstaged: each output point issues all filter taps unless broadcast filter weight
                        direct_issued = unshared_tap_bytes if is_spatial_payload else distinct_cta_bytes
                        mr = _instantiate_memory_access(
                            r_desc,
                            access_id=f"{p_id}_read_{r_idx}",
                            wave_width=hw_caps.wave_width,
                            threads_per_cta=threads,
                            productive_ctas=max(1, prod_ctas),
                            iterations=1,
                            axis_window_extents=ax_win,
                            loop_step_by_axis={},
                            preferred_vec_bytes=16,
                            issued_byte_scope="per_cta_per_phase",
                            movement_contract="direct_register",
                            explicit_issued_bytes_per_cta=direct_issued,
                        )
                        mems.append(mr)

                if st_mode is not None and halo_smem_bytes > hw_caps.max_shared_bytes_per_block:
                    continue

                prod_tensors: List[str] = []
                out_events: List[Tuple[str, str, str]] = []
                ax_win_out = {a: t for a, t in zip(spatial_axes, t_tup)}
                for w_idx, w_desc in enumerate(writes):
                    mw = _instantiate_memory_access(
                        w_desc,
                        access_id=f"{p_id}_write_{w_idx}",
                        wave_width=hw_caps.wave_width,
                        threads_per_cta=threads,
                        productive_ctas=max(1, prod_ctas),
                        iterations=1,
                        axis_window_extents=ax_win_out,
                        loop_step_by_axis={},
                        preferred_vec_bytes=16,
                        issued_byte_scope="per_cta_per_phase",
                    )
                    mems.append(mw)
                    if w_desc.allocation_id in live_output_names:
                        if w_desc.allocation_id not in prod_tensors:
                            prod_tensors.append(w_desc.allocation_id)
                        out_events.append((w_desc.allocation_id, k_id, p_id))

                insts = _synthesize_simt_instructions(
                    merged_ops,
                    phase_prefix=p_id,
                    denom_waves=float(max(1, prod_ctas) * waves_cta),
                    working_fp_dtype=c_info.mul_dtype.value,
                    hw_caps=hw_caps,
                    skip_contraction_flops=False,
                )

                phase = LoopPhase(
                    phase_id=p_id,
                    iterations=1,
                    instructions=insts,
                    memory_accesses=tuple(mems),
                    edges=tuple(edges),
                    barriers_per_iter=(1 if st_mode is not None else 0),
                    staging_mode=st_mode,
                    staging_depth=1,
                )
                acc_words = max(
                    2,
                    _ceil_div(out_tile_pts * c_info.acc_dtype.bits, max(1, threads) * 32),
                )
                live = LiveValueEstimate(
                    accumulator_words=acc_words,
                    fragment_words=4,
                    prefetch_words=2,
                    reduction_words=0,
                    index_words=6,
                    control_words=2,
                    shared_dynamic_bytes=halo_smem_bytes,
                    working_dtype=c_info.acc_dtype.value,
                )
                probe_grid = GridPlan(
                    grid_shape=_pack_3d_grid(g_tup, 1),
                    threads_per_cta=threads,
                    logical_task_shape=g_tup,
                    productive_ctas=prod_ctas,
                    cta_index_mapping="row_fastest",
                    task_mapping=tm,
                )
                res_eval = evaluate_residency(probe_grid, live, hw)
                nat_cap = 0 if res_eval.spill_risk else int(res_eval.capacity_blocks_per_cu)
                clamp_list: List[Optional[int]] = [None]
                for c_lim in (1, 2):
                    if c_lim < nat_cap:
                        clamp_list.append(c_lim)

                for res_lim in clamp_list:
                    grid = GridPlan(
                        grid_shape=_pack_3d_grid(g_tup, 1),
                        threads_per_cta=threads,
                        logical_task_shape=g_tup,
                        productive_ctas=prod_ctas,
                        cta_index_mapping="row_fastest",
                        residency_limit=res_lim,
                        task_mapping=tm,
                    )
                    kp = KernelPlan(
                        kernel_id=k_id,
                        role="single",
                        grid=grid,
                        live_values=live,
                        loop_phases=(phase,),
                        produced_tensors=tuple(prod_tensors),
                    )
                    obls = _build_region_obligations(region_stmts, analyzed, (kp,), ())
                    options.append(
                        _RegionScheduleOption(
                            kernels=(kp,),
                            internal_temporaries=(),
                            output_events=tuple(out_events),
                            local_rewrites=(),
                            obligations=obls,
                            strategy_tag="spatial_window_stencil",
                            params={
                                "spatial_tiles": t_tup,
                                "threads": threads,
                                "staging_mode": st_mode,
                                "residency_limit": res_lim,
                            },
                        )
                    )

    return options


# ---------------------------------------------------------------------------
# Case B: General Reduction & Post-Reduction Consumer Fusion Lowering
# ---------------------------------------------------------------------------


def _classify_fused_reduction_dag(
    region_stmts: Tuple[int, ...],
    r_info: ReductionInfo,
    analyzed: AnalyzedWorkload,
) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    """Partition `region_stmts` around `r_info.stmt_index` into:

        `(pre_and_red_stmts, post_scalar_stmts, post_sweep_stmts, retained_pre_stmts)`
    """
    if len(region_stmts) <= 1:
        return region_stmts, (), (), ()

    reg_set = set(region_stmts)
    reach: Dict[int, Set[int]] = {s: set() for s in region_stmts}
    for u, v in analyzed.dependencies.edges:
        if u in reg_set and v in reg_set:
            reach[u].add(v)
    for k_m in region_stmts:
        for i_s in region_stmts:
            if k_m in reach[i_s]:
                reach[i_s] |= reach[k_m]

    s_red = r_info.stmt_index
    red_axes_set = set(r_info.reduction_axes)
    downstream = reach.get(s_red, set())

    pre_and_red = tuple(s for s in region_stmts if s not in downstream)
    post_scalar = tuple(
        s
        for s in region_stmts
        if s in downstream and not (set(analyzed.statements[s].domain_stats.axes) & red_axes_set)
    )
    post_sweep = tuple(
        s
        for s in region_stmts
        if s in downstream and bool(set(analyzed.statements[s].domain_stats.axes) & red_axes_set)
    )
    if not post_sweep:
        return pre_and_red + post_scalar, (), (), ()

    sweep_read_vars: Set[str] = set()
    for s_sw in post_sweep:
        sweep_read_vars.update(analyzed.statements[s_sw].reads_vars)

    retained_pre = tuple(
        s
        for s in pre_and_red
        if s != s_red
        and isinstance(analyzed.spec.body[s], LetBinding)
        and analyzed.spec.body[s].name in sweep_read_vars  # type: ignore[union-attr]
    )
    return pre_and_red, post_scalar, post_sweep, retained_pre


def _sweep_sources(
    region: Tuple[int, ...],
    analyzed: AnalyzedWorkload,
    buffers: Mapping[Tuple[str, Optional[str]], _IntermediateBufferDesc],
    first: Tuple[int, ...],
    scalar: Tuple[int, ...],
    sweep: Tuple[int, ...],
    carried: Tuple[int, ...],
):
    """Project actual loads onto each pass and derive the payload crossing it.

    Replaying a derived value also replays its local producers. Keeping that
    value avoids those loads, but never an independent use by the consumer.
    """
    def reads(stmts: Tuple[int, ...]) -> Tuple[_RegionAccessDescriptor, ...]:
        if not stmts:
            return ()
        return _collect_region_io_descriptors(
            region, analyzed, buffers, phase_stmts=stmts,
        )[0]

    replay = set(carried)
    producers = {analyzed.statements[s].writes_var: s for s in first
                 if analyzed.statements[s].writes_var is not None}
    pending = list(carried)
    while pending:
        for name in analyzed.statements[pending.pop()].reads_vars:
            source = producers.get(name)
            if source is not None and source not in replay:
                replay.add(source)
                pending.append(source)
    replay_stmts = tuple(s for s in first if s in replay)
    early = reads(first)
    late = reads(sweep)
    recomputed = reads(replay_stmts + sweep) if replay_stmts else late
    widths: List[int] = []
    var_types = {name: desc.dtype for (name, slot), desc in buffers.items() if slot is None}
    for idx in carried:
        binding = analyzed.spec.body[idx]
        if isinstance(binding, LetBinding):
            dt = binding.value_dtype or _infer_expr_dtype(binding.expr, analyzed.tensor_map, var_types)
            widths.append(_ceil_div(dt.bits, 8))

    # The exact same index is sufficient for a lane-local reuse. A second,
    # different index of the same tensor must still be loaded in the sweep.
    available = {(r.allocation_id, r.allocation_version, index)
                 for r in early if r.access_role == "payload" and not r.has_indirect
                 for index in r.index_tuples}
    remaining: List[_RegionAccessDescriptor] = []
    for r in late:
        if (r.access_role != "payload" or r.has_indirect or not r.index_tuples
                or not all((r.allocation_id, r.allocation_version, index) in available
                           for index in r.index_tuples)):
            remaining.append(r)
        else:
            widths.extend([_ceil_div(analyzed.tensor_map[r.allocation_id].dtype.bits, 8)]
                          * len(set(r.index_tuples)))
    return early, reads(scalar), recomputed, tuple(remaining), tuple(widths), replay_stmts


def _cooperative_live_values(
    dtype: DType,
    states: int,
    first: Sequence[MemoryAccess],
    *,
    shared_static: int,
    shared_dynamic: int = 0,
    retained: int = 0,
    scalar: Sequence[MemoryAccess] = (),
    sweep: Sequence[MemoryAccess] = (),
) -> LiveValueEstimate:
    """Peak live words for a lane assigned to one row of a cooperative fold.

    Each lane owns one accumulator per state, even for a multi-row block.
    Packets issued together remain live until the wait. The tree can reuse dead
    input registers for a shuffle or a partial sum. Values kept across the
    barrier cannot be reused until the final traversal.
    """
    def packet_words(accesses: Sequence[MemoryAccess]) -> int:
        return sum(_ceil_div(a.vector_bytes_per_lane, 4) * a.independent_load_groups for a in accesses
                   if a.direction in ("read", "shared_read"))

    acc = _ceil_div(dtype.bits, 32)
    packets = max(packet_words(first), packet_words(scalar), packet_words(sweep))
    # A tree consumes one peer at a time. Only its excess over reusable
    # packet registers increases the peak. These loops have no lookahead.
    return LiveValueEstimate(
        accumulator_words=states * acc,
        fragment_words=retained + packets,
        retained_fragment_words=retained,
        prefetch_words=0,
        reduction_words=max(0, acc - packets),
        index_words=4,
        control_words=2,
        shared_static_bytes=shared_static,
        shared_dynamic_bytes=shared_dynamic,
        working_dtype=dtype.value,
    )


def _packet_schedules(
    reads: Sequence[MemoryAccess], threads: int, wave: int,
) -> Iterator[Tuple[MemoryAccess, ...]]:
    """Choose per-packet waits or issue the full contiguous step before consuming it.

    Multiple streams and irregular projections need a separate dependence proof.
    For them keep the original access geometry and no extra concurrency claim.
    """
    if len(reads) == 1:
        a = reads[0]
        packets, remainder = divmod(a.issued_bytes_per_cta, threads * a.vector_bytes_per_lane)
        if (packets > 1 and not remainder and a.active_lanes_per_wave == wave
                and a.direction == "read" and a.lane_address_pattern == "contiguous"
                and not a.is_indirect and a.address_dependency_kind == "independent"
                and a.access_relation is not None and len(a.access_relation.index_sites) == 1
                and a.access_relation.movement_contract == "direct_register"
                and a.access_relation.cta_distinct_elements is not None
                and a.issued_bytes_per_cta == a.access_relation.cta_distinct_elements * a.element_bytes):
            for q in (1, packets):
                yield (replace(a, load_packets_per_lane=packets, independent_load_groups=q),)
            return
    yield tuple(reads)


def _finish_wave_tree(
    groups: Sequence[InstructionGroup], waves: int, rows: int, wave_width: int,
) -> List[InstructionGroup]:
    """One partial store per producer wave, then a scalar merge in the writer wave."""
    out = list(groups)
    if waves <= rows:
        return out
    parts = _ceil_div(waves, rows)
    writers = _ceil_div(rows, wave_width)
    for tree in groups:
        out.append(InstructionGroup(
            tree.group_id + "_store", "shared_store", 1, dtype=tree.dtype, dependency_depth=1,
        ))
    for tree in groups:
        out.append(InstructionGroup(
            tree.group_id + "_read", "shared_load", parts, dtype=tree.dtype,
            dependency_depth=1, active_waves_per_cta=writers,
        ))
        out.append(replace(
            tree, group_id=tree.group_id + "_merge", count_per_wave=parts - 1,
            dependency_depth=parts - 1, active_waves_per_cta=writers,
        ))
    return out


def _lower_reduction_region(
    region_idx: int,
    base_k_idx: int,
    region_stmts: Tuple[int, ...],
    reductions: Sequence[ReductionInfo],
    analyzed: AnalyzedWorkload,
    hw: HardwareProfile,
    hw_caps: ExtractedHardwareCapabilities,
    let_buffers: Mapping[Tuple[str, Optional[str]], _IntermediateBufferDesc],
    rewrites_by_site: Mapping[SiteIdentifier, Tuple[Rewrite, ...]],
    site_by_stmt_path: Mapping[Tuple[int, Tuple[str, ...]], SiteId],
) -> List[_RegionScheduleOption]:
    """Case B: General Reduction (cooperative, multi-row, split-reduction, and 2-pass/retained post-reduction fusion)."""
    reads, writes = _collect_region_io_descriptors(region_stmts, analyzed, let_buffers)
    live_output_names = {tv.name for tv in analyzed.spec.tensors if tv.role in ("output", "inout")}
    acc_dt = analyzed.spec.numerics.accum_dtype
    r_info = reductions[0]

    # Exact structural SiteId lookup AND association contract check for EVERY non-contraction reduction
    stmt_red_ord: Dict[int, int] = {}
    reassoc_rws: List[Rewrite] = []
    all_split_reassoc_ok = True
    all_intra_cta_reassoc_permitted = True
    for r_sub in reductions:
        ord_r = stmt_red_ord.get(r_sub.stmt_index, 0)
        stmt_red_ord[r_sub.stmt_index] = ord_r + 1
        if not _is_reduction_reassoc_permitted(r_sub, analyzed.spec.numerics):
            all_intra_cta_reassoc_permitted = False
            all_split_reassoc_ok = False
            continue
        exact_sid = site_by_stmt_path.get((r_sub.stmt_index, ("reduction", str(ord_r))))
        found_rw: Optional[Rewrite] = None
        if exact_sid is not None:
            for rw in rewrites_by_site.get(exact_sid, ()):
                if rw.rule_id == "reduction_reassociation":
                    found_rw = rw
                    break
        if found_rw is not None and r_sub.order == "permutable" and r_sub.emit == "final":
            reassoc_rws.append(found_rw)
        else:
            all_split_reassoc_ok = False

    pre_and_red_stmts, post_scalar_stmts, post_sweep_stmts, retained_pre_stmts = _classify_fused_reduction_dag(
        region_stmts, r_info, analyzed
    )
    has_post_sweep = bool(post_sweep_stmts)
    if has_post_sweep:
        (pre_reads_desc, scalar_reads_desc, recomp_reads_desc, sweep_reads_desc,
         retained_widths, replay_stmts) = _sweep_sources(
            region_stmts, analyzed, let_buffers, pre_and_red_stmts, post_scalar_stmts,
            post_sweep_stmts, retained_pre_stmts,
        )
        retained_recomp_ops = _merge_region_op_counts(replay_stmts, analyzed)

    par_axes = r_info.parallel_axes
    red_axes = r_info.reduction_axes
    par_vol = max(1, r_info.parallel_volume)
    red_vol = max(1, r_info.reduction_volume)

    thread_choices = tuple(
        w * hw_caps.wave_width
        for w in (1, 2, 4, 8)
        if w * hw_caps.wave_width <= hw_caps.max_threads_per_block
    ) or (min(hw_caps.max_threads_per_block, hw_caps.wave_width),)

    elem_dt_bytes = max(1, _ceil_div(acc_dt.bits, 8))
    options: List[_RegionScheduleOption] = []

    # -----------------------------------------------------------------------
    # Strictly Sequential Per-Output-Element Ordered Reduction (ZERO shuffles,
    # ZERO cross-wave shared trees, ZERO split_factor > 1!)
    # -----------------------------------------------------------------------
    if not all_intra_cta_reassoc_permitted:
        seq_vec_choices = (4, 8, 16)
        unroll_row_choices = [1] + ([2] if par_axes and par_vol >= 2 else [])
        iters_seq = max(1, red_vol)

        for threads in thread_choices:
            waves_cta = max(1, threads // hw_caps.wave_width)
            for rows_per_lane in unroll_row_choices:
                if par_axes:
                    cta_rows = min(par_vol, max(1, threads * rows_per_lane))
                    t_axes, t_grid, t_tiles = _decompose_tile_over_axes(par_axes, cta_rows, analyzed)
                else:
                    cta_rows = 1
                    t_axes = (red_axes[0],)
                    t_grid = (1,)
                    t_tiles = (1,)

                active_lanes_total = min(threads, cta_rows)
                act_frac_seq = min(1.0, max(1e-4, float(active_lanes_total) / float(max(1, threads))))
                tm = _make_task_mapping(
                    task_axes=t_axes,
                    task_grid_shape=t_grid,
                    tile_extents=t_tiles,
                    analyzed=analyzed,
                    order="lexicographic",
                    split_axis=None,
                    split_factor=1,
                    split_order="split_inner",
                )
                prod_ctas = _compute_productive_ctas_for_axes(
                    t_axes,
                    t_grid,
                    t_tiles,
                    1,
                    analyzed,
                    max(1, r_info.active_points),
                )
                grid = GridPlan(
                    grid_shape=_pack_3d_grid(t_grid, 1),
                    threads_per_cta=threads,
                    logical_task_shape=t_grid,
                    productive_ctas=prod_ctas,
                    cta_index_mapping="row_fastest",
                    active_predicate_fraction=act_frac_seq,
                    task_mapping=tm,
                )

                k0_id = f"r{region_idx}_k0"
                loop_pid = f"{k0_id}_seq_red_loop"
                epi_pid = f"{k0_id}_seq_red_epilogue"

                ax_win_seq: Dict[str, int] = {a: t for a, t in zip(t_axes, t_tiles)}
                for ra in red_axes:
                    ax_win_seq[ra] = 1
                loop_steps_seq = {red_axes[-1]: 1} if red_axes else {}

                for vec_b in seq_vec_choices:
                    if has_post_sweep:
                        pre_ops = _merge_region_op_counts(pre_and_red_stmts, analyzed)
                        scalar_post_ops = _merge_region_op_counts(post_scalar_stmts, analyzed)
                        sweep_only_ops = _merge_region_op_counts(post_sweep_stmts, analyzed)
                        scalar_write_names = {
                            analyzed.spec.body[s].tensor
                            for s in post_scalar_stmts
                            if isinstance(analyzed.spec.body[s], StoreOutput)
                        }
                        sweep_write_names = {
                            analyzed.spec.body[s].tensor
                            for s in post_sweep_stmts
                            if isinstance(analyzed.spec.body[s], StoreOutput)
                        }
                        scalar_writes_desc = [
                            wd
                            for wd in writes
                            if wd.allocation_id in scalar_write_names
                            or (
                                wd.ownership == "scratch"
                                and wd.allocation_id not in sweep_write_names
                                and r_info.reduction_axes[0] not in wd.referenced_axes
                            )
                        ]
                        sweep_writes_desc = [wd for wd in writes if wd not in scalar_writes_desc]

                        p1_mems_s = [
                            _instantiate_memory_access(
                                r_desc,
                                access_id=f"{loop_pid}_read_{r_idx}",
                                wave_width=hw_caps.wave_width,
                                threads_per_cta=threads,
                                productive_ctas=max(1, prod_ctas),
                                iterations=iters_seq,
                                axis_window_extents=ax_win_seq,
                                loop_step_by_axis=loop_steps_seq,
                                preferred_vec_bytes=vec_b,
                                issued_byte_scope="per_cta_per_iteration",
                            )
                            for r_idx, r_desc in enumerate(pre_reads_desc)
                        ]
                        p1_insts_s = _synthesize_simt_instructions(
                            pre_ops,
                            phase_prefix=loop_pid,
                            denom_waves=float(max(1, prod_ctas) * iters_seq * waves_cta),
                            working_fp_dtype=acc_dt.value,
                            hw_caps=hw_caps,
                            dependency_depth=max(1, rows_per_lane),
                        )
                        p1_edges_s: List[DependencyEdge] = []
                        if iters_seq > 1:
                            p1_edges_s.append(
                                DependencyEdge(
                                    src_id=p1_insts_s[0].group_id,
                                    dst_id=p1_insts_s[0].group_id,
                                    iter_distance=1,
                                    kind="reduction",
                                )
                            )
                        phase1_seq = LoopPhase(
                            phase_id=loop_pid,
                            iterations=iters_seq,
                            instructions=p1_insts_s,
                            memory_accesses=tuple(p1_mems_s),
                            edges=tuple(p1_edges_s),
                        )

                        ax_win_scalar_s = {a: t for a, t in zip(t_axes, t_tiles)}
                        p2_mems_s: List[MemoryAccess] = [
                            _instantiate_memory_access(
                                rd, access_id=f"{epi_pid}_read_{i}",
                                wave_width=hw_caps.wave_width, threads_per_cta=threads,
                                productive_ctas=max(1, prod_ctas), iterations=1,
                                axis_window_extents=ax_win_scalar_s, loop_step_by_axis={},
                                preferred_vec_bytes=vec_b, issued_byte_scope="per_cta_per_phase",
                            )
                            for i, rd in enumerate(scalar_reads_desc)
                        ]
                        prod_tensors_f: List[str] = []
                        out_events_f: List[Tuple[str, str, str]] = []
                        for w_idx, w_desc in enumerate(scalar_writes_desc):
                            mw_s = _instantiate_memory_access(
                                w_desc,
                                access_id=f"{epi_pid}_write_{w_idx}",
                                wave_width=hw_caps.wave_width,
                                threads_per_cta=threads,
                                productive_ctas=max(1, prod_ctas),
                                iterations=1,
                                axis_window_extents=ax_win_scalar_s,
                                loop_step_by_axis={},
                                preferred_vec_bytes=vec_b,
                                issued_byte_scope="per_cta_per_phase",
                            )
                            p2_mems_s.append(mw_s)
                            if w_desc.allocation_id in live_output_names:
                                if w_desc.allocation_id not in prod_tensors_f:
                                    prod_tensors_f.append(w_desc.allocation_id)
                                out_events_f.append((w_desc.allocation_id, k0_id, epi_pid))

                        p2_insts_s = _synthesize_simt_instructions(
                            scalar_post_ops,
                            phase_prefix=epi_pid,
                            denom_waves=float(max(1, prod_ctas) * waves_cta),
                            working_fp_dtype=acc_dt.value,
                            hw_caps=hw_caps,
                        )
                        phase2_seq = LoopPhase(
                            phase_id=epi_pid,
                            iterations=1,
                            instructions=p2_insts_s,
                            memory_accesses=tuple(p2_mems_s),
                        )

                        sweep_pid = f"{k0_id}_post_red_sweep"
                        p3_mems_s = [
                            _instantiate_memory_access(
                                r_desc,
                                access_id=f"{sweep_pid}_reread_{r_idx}",
                                wave_width=hw_caps.wave_width,
                                threads_per_cta=threads,
                                productive_ctas=max(1, prod_ctas),
                                iterations=iters_seq,
                                axis_window_extents=ax_win_seq,
                                loop_step_by_axis=loop_steps_seq,
                                preferred_vec_bytes=vec_b,
                                issued_byte_scope="per_cta_per_iteration",
                            )
                            for r_idx, r_desc in enumerate(recomp_reads_desc)
                        ]
                        p3_ops_s: Dict[str, float] = dict(sweep_only_ops)
                        for rk, rv in retained_recomp_ops.items():
                            p3_ops_s[rk] = p3_ops_s.get(rk, 0.0) + float(rv)
                        for w_idx, w_desc in enumerate(sweep_writes_desc):
                            mw_p = _instantiate_memory_access(
                                w_desc,
                                access_id=f"{sweep_pid}_write_{w_idx}",
                                wave_width=hw_caps.wave_width,
                                threads_per_cta=threads,
                                productive_ctas=max(1, prod_ctas),
                                iterations=iters_seq,
                                axis_window_extents=ax_win_seq,
                                loop_step_by_axis=loop_steps_seq,
                                preferred_vec_bytes=vec_b,
                                issued_byte_scope="per_cta_per_iteration",
                            )
                            p3_mems_s.append(mw_p)
                            if w_desc.allocation_id in live_output_names:
                                if w_desc.allocation_id not in prod_tensors_f:
                                    prod_tensors_f.append(w_desc.allocation_id)
                                out_events_f.append((w_desc.allocation_id, k0_id, sweep_pid))

                        p3_insts_s = _synthesize_simt_instructions(
                            p3_ops_s,
                            phase_prefix=sweep_pid,
                            denom_waves=float(max(1, prod_ctas) * iters_seq * waves_cta),
                            working_fp_dtype=acc_dt.value,
                            hw_caps=hw_caps,
                        )
                        phase3_seq = LoopPhase(
                            phase_id=sweep_pid,
                            iterations=iters_seq,
                            instructions=p3_insts_s,
                            memory_accesses=tuple(p3_mems_s),
                        )
                        live_seq_f = LiveValueEstimate(
                            accumulator_words=max(2, rows_per_lane * 2),
                            fragment_words=max(2, vec_b // 4 + 1),
                            prefetch_words=2,
                            reduction_words=0,
                            index_words=4,
                            control_words=2,
                            shared_static_bytes=0,
                            shared_dynamic_bytes=0,
                            working_dtype=acc_dt.value,
                        )
                        res_sf = evaluate_residency(grid, live_seq_f, hw)
                        if res_sf.spill_risk or res_sf.capacity_blocks_per_cu < 1:
                            continue
                        kp_sf = KernelPlan(
                            kernel_id=k0_id,
                            role="single",
                            grid=grid,
                            live_values=live_seq_f,
                            loop_phases=(phase1_seq, phase2_seq),
                            epilogue_phases=(phase3_seq,),
                            produced_tensors=tuple(prod_tensors_f),
                        )
                        obls_sf = _build_region_obligations(region_stmts, analyzed, (kp_sf,), ())
                        options.append(
                            _RegionScheduleOption(
                                kernels=(kp_sf,),
                                internal_temporaries=(),
                                output_events=tuple(out_events_f),
                                local_rewrites=(),
                                obligations=obls_sf,
                                strategy_tag="fused_sequential_reduction_two_pass",
                                params={
                                    "rows_per_cta": cta_rows,
                                    "threads": threads,
                                    "vec_bytes": vec_b,
                                    "split_factor": 1,
                                    "ordered_sequential": True,
                                },
                            )
                        )
                        continue

                    merged_ops_seq = _merge_region_op_counts(region_stmts, analyzed)
                    req_comb_steps = sum(
                        max(0, r_s.active_points - r_s.parallel_volume)
                        for r_s in reductions
                        if r_s.reduction_volume > 1
                    )
                    cur_op_sum = sum(float(v) for v in merged_ops_seq.values())
                    if req_comb_steps > 0 and cur_op_sum < float(req_comb_steps):
                        merged_ops_seq["add"] = merged_ops_seq.get("add", 0.0) + float(
                            req_comb_steps - int(cur_op_sum)
                        )

                    loop_mems_seq: List[MemoryAccess] = []
                    loop_edges_seq: List[DependencyEdge] = []
                    meta_ids_seq: List[str] = []
                    for r_idx, r_desc in enumerate(reads):
                        mr = _instantiate_memory_access(
                            r_desc,
                            access_id=f"{loop_pid}_read_{r_idx}",
                            wave_width=hw_caps.wave_width,
                            threads_per_cta=threads,
                            productive_ctas=max(1, prod_ctas),
                            iterations=iters_seq,
                            axis_window_extents=ax_win_seq,
                            loop_step_by_axis=loop_steps_seq,
                            preferred_vec_bytes=vec_b,
                            issued_byte_scope="per_cta_per_iteration",
                        )
                        loop_mems_seq.append(mr)
                        if r_desc.access_role == "metadata":
                            meta_ids_seq.append(mr.access_id)
                        elif r_desc.has_indirect and meta_ids_seq:
                            loop_edges_seq.append(
                                DependencyEdge(
                                    src_id=meta_ids_seq[-1],
                                    dst_id=mr.access_id,
                                    iter_distance=0,
                                    kind="data",
                                )
                            )

                    insts_seq = _synthesize_simt_instructions(
                        merged_ops_seq,
                        phase_prefix=loop_pid,
                        denom_waves=float(max(1, prod_ctas) * iters_seq * waves_cta),
                        working_fp_dtype=acc_dt.value,
                        hw_caps=hw_caps,
                        dependency_depth=max(1, rows_per_lane),
                    )
                    if iters_seq > 1:
                        loop_edges_seq.append(
                            DependencyEdge(
                                src_id=insts_seq[0].group_id,
                                dst_id=insts_seq[0].group_id,
                                iter_distance=1,
                                kind="reduction",
                            )
                        )
                    for mr_s in loop_mems_seq:
                        if mr_s.access_role != "metadata":
                            loop_edges_seq.append(
                                DependencyEdge(
                                    src_id=mr_s.access_id,
                                    dst_id=insts_seq[0].group_id,
                                    iter_distance=0,
                                    kind="memory_wait",
                                )
                            )

                    loop_phase_seq = LoopPhase(
                        phase_id=loop_pid,
                        iterations=iters_seq,
                        instructions=insts_seq,
                        memory_accesses=tuple(loop_mems_seq),
                        edges=tuple(loop_edges_seq),
                    )

                    epi_mems_seq: List[MemoryAccess] = []
                    prod_tensors_seq: List[str] = []
                    out_events_seq: List[Tuple[str, str, str]] = []
                    ax_win_out_seq = {a: t for a, t in zip(t_axes, t_tiles)}
                    for ra in red_axes:
                        ax_win_out_seq.setdefault(ra, red_vol)
                    for w_idx, w_desc in enumerate(writes):
                        mw = _instantiate_memory_access(
                            w_desc,
                            access_id=f"{epi_pid}_write_{w_idx}",
                            wave_width=hw_caps.wave_width,
                            threads_per_cta=threads,
                            productive_ctas=max(1, prod_ctas),
                            iterations=1,
                            axis_window_extents=ax_win_out_seq,
                            loop_step_by_axis={},
                            preferred_vec_bytes=vec_b,
                            issued_byte_scope="per_cta_per_phase",
                        )
                        epi_mems_seq.append(mw)
                        if w_desc.allocation_id in live_output_names:
                            if w_desc.allocation_id not in prod_tensors_seq:
                                prod_tensors_seq.append(w_desc.allocation_id)
                            out_events_seq.append((w_desc.allocation_id, k0_id, epi_pid))

                    epi_phase_seq = LoopPhase(
                        phase_id=epi_pid,
                        iterations=1,
                        instructions=(
                            InstructionGroup(
                                group_id=f"{epi_pid}_store_addr",
                                op_class="int32_add",
                                count_per_wave=1.0,
                                unit_kind="lane_step",
                                dtype="int32",
                            ),
                        ),
                        memory_accesses=tuple(epi_mems_seq),
                    )
                    live_seq = LiveValueEstimate(
                        accumulator_words=max(2, rows_per_lane * len(reductions)),
                        fragment_words=max(2, vec_b // 4 + 1),
                        prefetch_words=2,
                        reduction_words=0,
                        index_words=4,
                        control_words=2,
                        shared_static_bytes=0,
                        shared_dynamic_bytes=0,
                        working_dtype=acc_dt.value,
                    )
                    res_s = evaluate_residency(grid, live_seq, hw)
                    if res_s.spill_risk or res_s.capacity_blocks_per_cu < 1:
                        continue
                    kp_seq = KernelPlan(
                        kernel_id=k0_id,
                        role="single",
                        grid=grid,
                        live_values=live_seq,
                        loop_phases=(loop_phase_seq,),
                        epilogue_phases=(epi_phase_seq,),
                        produced_tensors=tuple(prod_tensors_seq),
                    )
                    obls_seq = _build_region_obligations(region_stmts, analyzed, (kp_seq,), ())
                    options.append(
                        _RegionScheduleOption(
                            kernels=(kp_seq,),
                            internal_temporaries=(),
                            output_events=tuple(out_events_seq),
                            local_rewrites=(),
                            obligations=obls_seq,
                            strategy_tag="sequential_ordered_reduction",
                            params={
                                "rows_per_cta": cta_rows,
                                "rows_per_lane": rows_per_lane,
                                "threads": threads,
                                "vec_bytes": vec_b,
                                "split_factor": 1,
                                "split_order": "split_inner",
                                "ordered_sequential": True,
                            },
                        )
                    )
        return options

    vec_choices = (1, 2, 4, 8, 16) if not has_post_sweep else (4, 8, 16)
    rows_per_cta_choices = [1] + [r for r in (2, 4) if par_vol >= r and par_axes]
    can_split = (
        all_split_reassoc_ok
        and analyzed.spec.numerics.accumulation.allow_split_reduction
        and bool(reassoc_rws)
        and not has_post_sweep
        and len(writes) == 1
        and len(reductions) == 1
        and r_info.emit == "final"
    )
    split_specs: List[Tuple[int, str]] = [(1, "split_inner")]
    if can_split:
        for sf in (2, 4, 8, 16):
            if red_vol >= sf:
                split_specs.append((sf, "split_inner"))
                split_specs.append((sf, "split_outer"))

    shfl_depth = max(1, int(round(math.log2(max(2, hw_caps.wave_width)))))

    for rows_cta in rows_per_cta_choices:
        if par_axes:
            t_axes, t_grid, t_tiles = _decompose_tile_over_axes(par_axes, rows_cta, analyzed)
        else:
            t_axes = (red_axes[0],)
            t_grid = (1,)
            t_tiles = (red_vol,)

        for threads in thread_choices:
            waves_cta = max(1, threads // hw_caps.wave_width)
            if rows_cta > 1 and waves_cta < rows_cta:
                continue

            for vec_b in vec_choices:
                for split_f, split_ord in split_specs:
                    tm_order = split_ord if split_f > 1 else "lexicographic"
                    tm = _make_task_mapping(
                        task_axes=t_axes,
                        task_grid_shape=t_grid,
                        tile_extents=t_tiles,
                        analyzed=analyzed,
                        order=tm_order,
                        split_axis=(red_axes[0] if split_f > 1 else None),
                        split_factor=split_f,
                        split_order=split_ord,
                    )
                    prod_ctas = _compute_productive_ctas_for_axes(
                        t_axes,
                        t_grid,
                        t_tiles,
                        split_f,
                        analyzed,
                        max(1, r_info.active_points),
                    )
                    cta_map_kind = (
                        ("split_fastest" if split_ord == "split_inner" else "tile_fastest")
                        if split_f > 1
                        else "row_fastest"
                    )
                    grid = GridPlan(
                        grid_shape=_pack_3d_grid(t_grid, split_f),
                        threads_per_cta=threads,
                        logical_task_shape=t_grid + ((split_f,) if split_f > 1 else ()),
                        productive_ctas=prod_ctas,
                        cta_index_mapping=cta_map_kind,
                        task_mapping=tm,
                    )

                    red_per_cta = _ceil_div(red_vol, split_f)
                    lanes_per_row = max(1, threads // rows_cta)
                    elems_per_step = max(1, lanes_per_row * max(1, vec_b // elem_dt_bytes))
                    iters = max(1, _ceil_div(red_per_cta, elems_per_step))

                    k0_id = f"r{region_idx}_k0"
                    loop_pid = f"{k0_id}_red_loop"
                    epi_pid = f"{k0_id}_red_epilogue"

                    ax_win: Dict[str, int] = {a: t for a, t in zip(t_axes, t_tiles)}
                    r_axes_d, _, r_tiles_d = _decompose_tile_over_axes(
                        red_axes, min(red_per_cta, elems_per_step), analyzed
                    )
                    loop_steps: Dict[str, int] = {}
                    for ra, rt in zip(r_axes_d, r_tiles_d):
                        if par_axes or split_f > 1:
                            ax_win[ra] = rt
                            loop_steps[ra] = rt

                    needs_cross_wave_smem = waves_cta > rows_cta
                    smem_static = (
                        waves_cta * max(4, _ceil_div(acc_dt.bits, 8))
                        if needs_cross_wave_smem
                        else 0
                    )

                    # -------------------------------------------------------
                    # Branch B1: Fused Post-Reduction Sweep Consumer (e.g. multistmt_dag!)
                    # Emit BOTH (a) two-pass recomputation AND (b) retained tile storage!
                    # -------------------------------------------------------
                    if has_post_sweep:
                        pre_ops = _merge_region_op_counts(pre_and_red_stmts, analyzed)
                        scalar_post_ops = _merge_region_op_counts(post_scalar_stmts, analyzed)
                        sweep_only_ops = _merge_region_op_counts(post_sweep_stmts, analyzed)
                        scalar_write_names = {
                            analyzed.spec.body[s].tensor
                            for s in post_scalar_stmts
                            if isinstance(analyzed.spec.body[s], StoreOutput)
                        }
                        sweep_write_names = {
                            analyzed.spec.body[s].tensor
                            for s in post_sweep_stmts
                            if isinstance(analyzed.spec.body[s], StoreOutput)
                        }

                        scalar_writes_desc = [
                            wd
                            for wd in writes
                            if wd.allocation_id in scalar_write_names
                            or (wd.ownership == "scratch" and wd.allocation_id not in sweep_write_names and r_info.reduction_axes[0] not in wd.referenced_axes)
                        ]
                        sweep_writes_desc = [
                            wd for wd in writes if wd not in scalar_writes_desc
                        ]

                        retain_tile_bytes = rows_cta * red_vol * sum(retained_widths)
                        retain_bytes_per_iter = _ceil_div(retain_tile_bytes, max(1, iters))

                        fusion_modes: List[str] = ["two_pass_recompute"]
                        if retain_tile_bytes and smem_static + retain_tile_bytes <= hw_caps.max_shared_bytes_per_block:
                            fusion_modes.append("retained_shared")
                        # The busiest lane owns a full vector in a partial final
                        # iteration when enough elements remain. A CTA average
                        # undercounts live storage for that lane.
                        full_steps, residual = divmod(red_vol, elems_per_step)
                        lane_width = max(1, vec_b // elem_dt_bytes)
                        lane_items = full_steps * lane_width + min(lane_width, residual)
                        retain_reg_words = sum(_ceil_div(lane_items * width, 4) for width in retained_widths)
                        if retain_reg_words:
                            fusion_modes.append("retained_register")

                        for f_mode in fusion_modes:
                            p1_mems: List[MemoryAccess] = []
                            p1_edges: List[DependencyEdge] = []
                            for r_idx, r_desc in enumerate(pre_reads_desc):
                                p1_mems.append(
                                    _instantiate_memory_access(
                                        r_desc,
                                        access_id=f"{loop_pid}_read_{r_idx}",
                                        wave_width=hw_caps.wave_width,
                                        threads_per_cta=threads,
                                        productive_ctas=max(1, prod_ctas),
                                        iterations=iters,
                                        axis_window_extents=ax_win,
                                        loop_step_by_axis=loop_steps,
                                        preferred_vec_bytes=vec_b,
                                        issued_byte_scope="per_cta_per_iteration",
                                    )
                                )

                            if f_mode == "retained_shared":
                                unit = math.gcd(*retained_widths)
                                step_bytes = _ceil_div(retain_bytes_per_iter, unit) * unit
                                smem_w_ret, smem_r_ret = _make_shared_stage_accesses(
                                    phase_id=loop_pid,
                                    operand_tag="retained_act",
                                    buffer_id="smem_retained_tile",
                                    element_bytes=unit,
                                    tile_bytes=step_bytes,
                                    allocated_smem_bytes=retain_tile_bytes,
                                    wave_read_bytes=step_bytes,
                                    wave_width=hw_caps.wave_width,
                                    threads_per_cta=threads,
                                )
                                p1_mems.append(smem_w_ret)
                            else:
                                smem_r_ret = None

                            p1_insts = _synthesize_simt_instructions(
                                pre_ops,
                                phase_prefix=loop_pid,
                                denom_waves=float(max(1, prod_ctas) * iters * waves_cta),
                                working_fp_dtype=acc_dt.value,
                                hw_caps=hw_caps,
                                dependency_depth=(1 if r_info.order == "permutable" else 2),
                            )
                            phase1_red = LoopPhase(
                                phase_id=loop_pid,
                                iterations=iters,
                                instructions=p1_insts,
                                memory_accesses=tuple(p1_mems),
                                edges=tuple(p1_edges),
                            )

                            # Phase 2: Tree reduction + scalar post-reduction epilogue (e.g. RowStat = rsqrt(row_acc + eps))
                            ax_win_scalar = {a: t for a, t in zip(t_axes, t_tiles)}
                            p2_mems: List[MemoryAccess] = [
                                _instantiate_memory_access(
                                    rd, access_id=f"{epi_pid}_read_{i}",
                                    wave_width=hw_caps.wave_width, threads_per_cta=threads,
                                    productive_ctas=max(1, prod_ctas), iterations=1,
                                    axis_window_extents=ax_win_scalar, loop_step_by_axis={},
                                    preferred_vec_bytes=vec_b, issued_byte_scope="per_cta_per_phase",
                                )
                                for i, rd in enumerate(scalar_reads_desc)
                            ]
                            prod_tensors: List[str] = []
                            out_events: List[Tuple[str, str, str]] = []
                            for w_idx, w_desc in enumerate(scalar_writes_desc):
                                mw_s = _instantiate_memory_access(
                                    w_desc,
                                    access_id=f"{epi_pid}_write_{w_idx}",
                                    wave_width=hw_caps.wave_width,
                                    threads_per_cta=threads,
                                    productive_ctas=max(1, prod_ctas),
                                    iterations=1,
                                    axis_window_extents=ax_win_scalar,
                                    loop_step_by_axis={},
                                    preferred_vec_bytes=vec_b,
                                    issued_byte_scope="per_cta_per_phase",
                                )
                                p2_mems.append(mw_s)
                                if w_desc.allocation_id in live_output_names:
                                    if w_desc.allocation_id not in prod_tensors:
                                        prod_tensors.append(w_desc.allocation_id)
                                    out_events.append((w_desc.allocation_id, k0_id, epi_pid))

                            tree_inst = _make_combine_instruction_group(
                                group_id=f"{epi_pid}_tree_combine",
                                combine_op=r_info.combine,
                                count_per_wave=float(shfl_depth),
                                acc_dtype=acc_dt,
                                dependency_depth=shfl_depth,
                                hw_caps=hw_caps,
                            )
                            p2_insts = _finish_wave_tree([tree_inst], waves_cta, rows_cta, hw_caps.wave_width)
                            if scalar_post_ops:
                                sc_insts = _synthesize_simt_instructions(
                                    scalar_post_ops,
                                    phase_prefix=epi_pid,
                                    denom_waves=float(max(1, prod_ctas) * waves_cta),
                                    working_fp_dtype=acc_dt.value,
                                    hw_caps=hw_caps,
                                )
                                p2_insts.extend(
                                    g for g in sc_insts if not g.group_id.endswith("_addr_step")
                                )

                            phase2_scalar = LoopPhase(
                                phase_id=epi_pid,
                                iterations=1,
                                instructions=tuple(p2_insts),
                                memory_accesses=tuple(p2_mems),
                                barriers_per_iter=(
                                    1 if (needs_cross_wave_smem or f_mode == "retained_shared") else 0
                                ),
                                shuffle_instruction_count=shfl_depth,
                                shuffle_dependency_depth=shfl_depth,
                                shuffle_width=hw_caps.wave_width,
                            )

                            # Phase 3: Post-reduction sweep loop writing ScaledOut AFTER RowStat completes!
                            sweep_pid = f"{k0_id}_post_red_sweep"
                            late_reads = recomp_reads_desc if f_mode == "two_pass_recompute" else sweep_reads_desc
                            p3_mems = [
                                _instantiate_memory_access(
                                    rd, access_id=f"{sweep_pid}_read_{i}",
                                    wave_width=hw_caps.wave_width, threads_per_cta=threads,
                                    productive_ctas=max(1, prod_ctas), iterations=iters,
                                    axis_window_extents=ax_win, loop_step_by_axis=loop_steps,
                                    preferred_vec_bytes=vec_b, issued_byte_scope="per_cta_per_iteration",
                                )
                                for i, rd in enumerate(late_reads)
                            ]
                            if f_mode == "two_pass_recompute":
                                p3_ops: Dict[str, float] = dict(sweep_only_ops)
                                for rk, rv in retained_recomp_ops.items():
                                    p3_ops[rk] = p3_ops.get(rk, 0.0) + float(rv)
                            elif f_mode == "retained_shared":
                                assert smem_r_ret is not None
                                p3_mems.append(
                                    MemoryAccess.from_dict(
                                        {
                                            **smem_r_ret.to_dict(),
                                            "access_id": f"{sweep_pid}_retained_smem_read",
                                        }
                                    )
                                )
                                p3_ops = dict(sweep_only_ops)
                            else:
                                p3_ops = dict(sweep_only_ops)

                            for w_idx, w_desc in enumerate(sweep_writes_desc):
                                mw_p = _instantiate_memory_access(
                                    w_desc,
                                    access_id=f"{sweep_pid}_write_{w_idx}",
                                    wave_width=hw_caps.wave_width,
                                    threads_per_cta=threads,
                                    productive_ctas=max(1, prod_ctas),
                                    iterations=iters,
                                    axis_window_extents=ax_win,
                                    loop_step_by_axis=loop_steps,
                                    preferred_vec_bytes=vec_b,
                                    issued_byte_scope="per_cta_per_iteration",
                                )
                                p3_mems.append(mw_p)
                                if w_desc.allocation_id in live_output_names:
                                    if w_desc.allocation_id not in prod_tensors:
                                        prod_tensors.append(w_desc.allocation_id)
                                    out_events.append((w_desc.allocation_id, k0_id, sweep_pid))

                            p3_insts = _synthesize_simt_instructions(
                                p3_ops,
                                phase_prefix=sweep_pid,
                                denom_waves=float(max(1, prod_ctas) * iters * waves_cta),
                                working_fp_dtype=acc_dt.value,
                                hw_caps=hw_caps,
                            )
                            phase3_sweep = LoopPhase(
                                phase_id=sweep_pid,
                                iterations=iters,
                                instructions=p3_insts,
                                memory_accesses=tuple(p3_mems),
                            )

                            smem_dyn = retain_tile_bytes if f_mode == "retained_shared" else 0
                            live_fused = _cooperative_live_values(
                                acc_dt, len(reductions), p1_mems, scalar=p2_mems, sweep=p3_mems,
                                retained=retain_reg_words if f_mode == "retained_register" else 0,
                                shared_static=smem_static, shared_dynamic=smem_dyn,
                            )
                            res_f = evaluate_residency(grid, live_fused, hw)
                            if res_f.spill_risk or res_f.capacity_blocks_per_cu < 1:
                                continue

                            kp_fused = KernelPlan(
                                kernel_id=k0_id,
                                role="single",
                                grid=grid,
                                live_values=live_fused,
                                loop_phases=(phase1_red, phase2_scalar),
                                epilogue_phases=(phase3_sweep,),
                                produced_tensors=tuple(prod_tensors),
                            )
                            obls_f = _build_region_obligations(region_stmts, analyzed, (kp_fused,), ())
                            options.append(
                                _RegionScheduleOption(
                                    kernels=(kp_fused,),
                                    internal_temporaries=(),
                                    output_events=tuple(out_events),
                                    local_rewrites=(),
                                    obligations=obls_f,
                                    strategy_tag=f"fused_reduction_{f_mode}",
                                    params={
                                        "rows_per_cta": rows_cta,
                                        "threads": threads,
                                        "vec_bytes": vec_b,
                                        "split_factor": 1,
                                        "post_reduction_mode": f_mode,
                                    },
                                )
                            )
                        continue

                    # -------------------------------------------------------
                    # Branch B2: Pure / Multi-Term Reduction Region (split_f == 1 or split_f > 1)
                    # -------------------------------------------------------
                    merged_ops = _merge_region_op_counts(region_stmts, analyzed)
                    loop_mems: List[MemoryAccess] = []
                    loop_edges: List[DependencyEdge] = []
                    meta_ids: List[str] = []
                    for r_idx, r_desc in enumerate(reads):
                        mr = _instantiate_memory_access(
                            r_desc,
                            access_id=f"{loop_pid}_read_{r_idx}",
                            wave_width=hw_caps.wave_width,
                            threads_per_cta=threads,
                            productive_ctas=max(1, prod_ctas),
                            iterations=iters,
                            axis_window_extents=ax_win,
                            loop_step_by_axis=loop_steps,
                            preferred_vec_bytes=vec_b,
                            issued_byte_scope="per_cta_per_iteration",
                        )
                        loop_mems.append(mr)
                        if r_desc.access_role == "metadata":
                            meta_ids.append(mr.access_id)
                        elif r_desc.has_indirect and meta_ids:
                            loop_edges.append(
                                DependencyEdge(
                                    src_id=meta_ids[-1],
                                    dst_id=mr.access_id,
                                    iter_distance=0,
                                    kind="data",
                                )
                            )

                    insts = _synthesize_simt_instructions(
                        merged_ops,
                        phase_prefix=loop_pid,
                        denom_waves=float(max(1, prod_ctas) * iters * waves_cta),
                        working_fp_dtype=acc_dt.value,
                        hw_caps=hw_caps,
                        dependency_depth=(1 if all(r.order == "permutable" for r in reductions) else 2),
                    )
                    # A lane cannot consume the next partial until its inputs
                    # arrive. No inter-iteration lookahead is allocated here.
                    if insts:
                        loop_edges.extend(
                            DependencyEdge(a.access_id, insts[0].group_id, kind="memory_wait")
                            for a in loop_mems if a.direction == "read" and a.access_role != "metadata"
                        )
                        if iters > 1:
                            loop_edges.append(DependencyEdge(
                                insts[0].group_id, insts[0].group_id, iter_distance=1, kind="reduction",
                            ))
                    loop_phase = LoopPhase(
                        phase_id=loop_pid,
                        iterations=iters,
                        instructions=insts,
                        memory_accesses=tuple(loop_mems),
                        edges=tuple(loop_edges),
                    )

                    live = _cooperative_live_values(
                        acc_dt, len(reductions), loop_mems, shared_static=smem_static * len(reductions),
                    )

                    tree_insts = [
                        _make_combine_instruction_group(
                            group_id=f"{epi_pid}_tree_combine_{ri}",
                            combine_op=r_sub.combine,
                            count_per_wave=float(shfl_depth),
                            acc_dtype=acc_dt,
                            dependency_depth=shfl_depth,
                            hw_caps=hw_caps,
                        )
                        for ri, r_sub in enumerate(reductions)
                    ]

                    if split_f == 1:
                        epi_mems: List[MemoryAccess] = []
                        prod_tensors_s1: List[str] = []
                        out_events_s1: List[Tuple[str, str, str]] = []
                        ax_win_out = {a: t for a, t in zip(t_axes, t_tiles)}
                        for ra in red_axes:
                            ax_win_out.setdefault(ra, red_vol)
                        for w_idx, w_desc in enumerate(writes):
                            mw = _instantiate_memory_access(
                                w_desc,
                                access_id=f"{epi_pid}_write_{w_idx}",
                                wave_width=hw_caps.wave_width,
                                threads_per_cta=threads,
                                productive_ctas=max(1, prod_ctas),
                                iterations=1,
                                axis_window_extents=ax_win_out,
                                loop_step_by_axis={},
                                preferred_vec_bytes=vec_b,
                                issued_byte_scope="per_cta_per_phase",
                            )
                            epi_mems.append(mw)
                            if w_desc.allocation_id in live_output_names:
                                if w_desc.allocation_id not in prod_tensors_s1:
                                    prod_tensors_s1.append(w_desc.allocation_id)
                                out_events_s1.append((w_desc.allocation_id, k0_id, epi_pid))

                        epi_insts = _finish_wave_tree(tree_insts, waves_cta, rows_cta, hw_caps.wave_width)
                        epi_phase = LoopPhase(
                            phase_id=epi_pid,
                            iterations=1,
                            instructions=tuple(epi_insts),
                            memory_accesses=tuple(epi_mems),
                            barriers_per_iter=(1 if needs_cross_wave_smem else 0),
                            shuffle_instruction_count=shfl_depth * len(reductions),
                            shuffle_dependency_depth=shfl_depth,
                            shuffle_width=hw_caps.wave_width,
                        )
                        for scheduled in _packet_schedules(loop_mems, threads, hw_caps.wave_width):
                            packet_live = _cooperative_live_values(
                                acc_dt, len(reductions), scheduled, shared_static=smem_static * len(reductions),
                            )
                            kp0 = KernelPlan(
                                kernel_id=k0_id,
                                role="single",
                                grid=grid,
                                live_values=packet_live,
                                loop_phases=(replace(loop_phase, memory_accesses=scheduled),),
                                epilogue_phases=(epi_phase,),
                                produced_tensors=tuple(prod_tensors_s1),
                            )
                            obls = _build_region_obligations(region_stmts, analyzed, (kp0,), ())
                            options.append(
                                _RegionScheduleOption(
                                    kernels=(kp0,),
                                    internal_temporaries=(),
                                    output_events=tuple(out_events_s1),
                                    local_rewrites=(),
                                    obligations=obls,
                                    strategy_tag="cooperative_reduction",
                                    params={
                                        "rows_per_cta": rows_cta,
                                        "threads": threads,
                                        "vec_bytes": vec_b,
                                        "split_factor": 1,
                                        "split_order": "split_inner",
                                        **({"load_issue_width": scheduled[0].independent_load_groups}
                                           if scheduled and scheduled[0].load_packets_per_lane else {}),
                                    },
                                )
                            )
                    else:
                        out_shape = tuple(analyzed.axis_map[a].extent for a in par_axes) if par_axes else (1,)
                        scratch_shape = (split_f,) + out_shape
                        scratch_bytes = split_f * _ceil_div(par_vol * acc_dt.bits, 8)
                        scratch_aligned = _align_up(scratch_bytes, 128)
                        scratch_id = f"tmp_splitred_r{region_idx}_s{split_f}"

                        scratch_strides = _IntermediateBufferDesc(
                            var_name="splitred",
                            slot_name=None,
                            allocation_id=scratch_id,
                            shape=scratch_shape,
                            axes=("__split__",) + par_axes,
                            dtype=acc_dt,
                            producer_stmt=0,
                            consumer_stmts=(),
                        ).strides_bits
                        ax_win_sc = {a: t for a, t in zip(t_axes, t_tiles)}
                        ax_win_sc["__split__"] = 1
                        ix_sc = (AxisRef("__split__"),) + (
                            tuple(AxisRef(a) for a in par_axes) if par_axes else (ConstInt(0),)
                        )
                        ar_sc_w, _ = _build_access_relation(
                            allocation_id=scratch_id,
                            tensor_shape=scratch_shape,
                            tensor_strides_bits=scratch_strides,
                            signed_strides_bits=scratch_strides,
                            element_bits=acc_dt.bits,
                            origin_bits=0,
                            index_tuples=(ix_sc,),
                            axis_window_extents=ax_win_sc,
                            loop_step_by_axis={},
                            access_class="affine",
                            allocation_version=1,
                        )
                        acc_eb = max(1, _ceil_div(acc_dt.bits, 8))
                        per_cta_sc = max(acc_eb, _ceil_div(scratch_bytes, max(1, prod_ctas)))
                        mem_sc_w = MemoryAccess(
                            access_id=f"{epi_pid}_scratch_write",
                            allocation_id=scratch_id,
                            direction="write",
                            element_bytes=acc_eb,
                            vector_bytes_per_lane=acc_eb,
                            lane_address_pattern="contiguous",
                            active_lanes_per_wave=min(
                                hw_caps.wave_width, max(1, per_cta_sc // acc_eb)
                            ),
                            row_pitch_bytes=max(acc_eb, _ceil_div(par_vol * acc_dt.bits, 8)),
                            cta_contiguous_span_bytes=per_cta_sc,
                            wave_stride_bytes=hw_caps.wave_width * acc_eb,
                            cta_stride_bytes=per_cta_sc,
                            unique_bytes=scratch_bytes,
                            allocated_bytes=scratch_aligned,
                            issued_bytes_per_cta=per_cta_sc,
                            issued_byte_scope="per_cta_per_phase",
                            access_role="scratch",
                            allocation_ownership="scratch",
                            access_relation=ar_sc_w,
                        )
                        epi_pass1 = LoopPhase(
                            phase_id=epi_pid,
                            iterations=1,
                            instructions=tuple(_finish_wave_tree(tree_insts, waves_cta, rows_cta, hw_caps.wave_width)),
                            memory_accesses=(mem_sc_w,),
                            barriers_per_iter=(1 if needs_cross_wave_smem else 0),
                            shuffle_instruction_count=shfl_depth,
                            shuffle_dependency_depth=shfl_depth,
                            shuffle_width=hw_caps.wave_width,
                        )
                        kp_pass1 = KernelPlan(
                            kernel_id=k0_id,
                            role="reduction_pass1",
                            grid=grid,
                            live_values=live,
                            loop_phases=(loop_phase,),
                            epilogue_phases=(epi_pass1,),
                            scratch_write_bytes=scratch_bytes,
                            produced_tensors=(),
                        )

                        k1_id = f"r{region_idx}_k1_merge"
                        kp_pass2, merge_events = _make_split_merge_kernel(
                            kernel_id=k1_id,
                            scratch_alloc_id=scratch_id,
                            scratch_shape=scratch_shape,
                            scratch_bytes=scratch_bytes,
                            scratch_aligned_bytes=scratch_aligned,
                            acc_dtype=acc_dt,
                            combine_op=r_info.combine,
                            split_factor=split_f,
                            out_axes=par_axes,
                            writes=writes,
                            live_output_names=live_output_names,
                            epilogue_op_counts={},
                            hw_caps=hw_caps,
                            analyzed=analyzed,
                        )
                        ta_split = TemporaryAllocation(
                            allocation_id=scratch_id,
                            device_id=0,
                            aligned_bytes=scratch_aligned,
                            storage_region=f"sreg_{scratch_id}",
                            acquire_event=base_k_idx,
                            release_event=base_k_idx + 2,
                        )
                        obls = _build_region_obligations(
                            region_stmts,
                            analyzed,
                            (kp_pass1, kp_pass2),
                            tuple(reassoc_rws),
                        )
                        options.append(
                            _RegionScheduleOption(
                                kernels=(kp_pass1, kp_pass2),
                                internal_temporaries=(ta_split,),
                                output_events=tuple(merge_events),
                                local_rewrites=tuple(reassoc_rws),
                                obligations=obls,
                                strategy_tag="split_reduction",
                                params={
                                    "rows_per_cta": rows_cta,
                                    "threads": threads,
                                    "vec_bytes": vec_b,
                                    "split_factor": split_f,
                                    "split_order": split_ord,
                                },
                            )
                        )

    return options


# ---------------------------------------------------------------------------
# Case C: State Recurrence (`ScanInfo`) Lowering
# ---------------------------------------------------------------------------


def _lower_scan_region(
    region_idx: int,
    region_stmts: Tuple[int, ...],
    sc_info: ScanInfo,
    analyzed: AnalyzedWorkload,
    hw: HardwareProfile,
    hw_caps: ExtractedHardwareCapabilities,
    let_buffers: Mapping[Tuple[str, Optional[str]], _IntermediateBufferDesc],
) -> List[_RegionScheduleOption]:
    """Case C: State Recurrence (`ScanInfo`, single-slot and multi-slot tensor state transitions)."""
    reads, writes = _collect_region_io_descriptors(region_stmts, analyzed, let_buffers)
    live_output_names = {tv.name for tv in analyzed.spec.tensors if tv.role in ("output", "inout")}
    merged_ops = _merge_region_op_counts(region_stmts, analyzed)

    scan_stmt = analyzed.spec.body[sc_info.stmt_index]
    scan_slots: Tuple[StateSlot, ...] = ()
    if isinstance(scan_stmt, LetBinding) and isinstance(scan_stmt.expr, Scan):
        scan_slots = scan_stmt.expr.slots

    total_slot_words = 0
    total_slot_bytes = 0
    slot_axes_extent_map: Dict[str, int] = {}
    for sl in scan_slots:
        sl_elems = math.prod(a.extent for a in sl.axes) if sl.axes else 1
        for sa in sl.axes:
            slot_axes_extent_map[sa.name] = sa.extent
        sl_b = _ceil_div(sl_elems * sl.dtype.bits, 8)
        total_slot_bytes += sl_b
        total_slot_words += _ceil_div(sl_b, 4)

    scan_ext = max(1, analyzed.axis_map[sc_info.scan_axis].extent)
    outer_axes = sc_info.outer_axes
    outer_vol = math.prod(analyzed.axis_map[a].extent for a in outer_axes) if outer_axes else 1
    outer_active = max(1, analyzed.statements[sc_info.stmt_index].domain_stats.active_points)
    scan_decl = analyzed.axis_map[sc_info.scan_axis]
    if (
        isinstance(scan_decl, SegmentedAxis)
        and analyzed.binding is not None
        and sc_info.scan_axis in analyzed.binding.segment_lengths
    ):
        seg_ls = analyzed.binding.segment_lengths[sc_info.scan_axis]
        active_steps = max(seg_ls) if seg_ls else 0
    else:
        active_steps = max(
            1,
            min(scan_ext, int(round(sc_info.active_steps.estimate / float(outer_active)))),
        )
    dep_depth = max(1, max(analyzed.statements[s].intra_iter_dep_depth for s in region_stmts))
    work_dt = sc_info.slot_dtypes[0].value if sc_info.slot_dtypes else "fp32"

    thread_choices = tuple(
        w * hw_caps.wave_width
        for w in (1, 2, 4)
        if w * hw_caps.wave_width <= hw_caps.max_threads_per_block
    ) or (min(hw_caps.max_threads_per_block, hw_caps.wave_width),)

    # Allow shared-memory state whenever 1 copy fits (zero 4-copy heuristic exclusion!)
    state_placements: List[str] = ["registers"]
    if 0 < total_slot_bytes <= hw_caps.max_shared_bytes_per_block:
        state_placements.append("shared_memory")

    slices_per_cta_choices = [1] + ([2, 4] if outer_vol >= 4 and outer_axes else [])
    options: List[_RegionScheduleOption] = []

    for slices_cta in slices_per_cta_choices:
        if outer_axes:
            t_axes, t_grid, t_tiles = _decompose_tile_over_axes(outer_axes, slices_cta, analyzed)
        else:
            t_axes = (sc_info.scan_axis,)
            t_grid = (1,)
            t_tiles = (scan_ext,)

        for threads in thread_choices:
            waves_cta = max(1, threads // hw_caps.wave_width)
            for placement in state_placements:
                smem_state = (total_slot_bytes * slices_cta) if placement == "shared_memory" else 0
                if smem_state > hw_caps.max_shared_bytes_per_block:
                    continue

                tm = _make_task_mapping(
                    task_axes=t_axes,
                    task_grid_shape=t_grid,
                    tile_extents=t_tiles,
                    analyzed=analyzed,
                    order="lexicographic",
                )
                prod_ctas = _compute_productive_ctas_for_axes(
                    t_axes,
                    t_grid,
                    t_tiles,
                    1,
                    analyzed,
                    outer_active,
                )
                grid = GridPlan(
                    grid_shape=_pack_3d_grid(t_grid, 1),
                    threads_per_cta=threads,
                    logical_task_shape=t_grid,
                    productive_ctas=prod_ctas,
                    cta_index_mapping="row_fastest",
                    task_mapping=tm,
                )

                k_id = f"r{region_idx}_k0"
                loop_pid = f"{k_id}_scan_loop"
                epi_pid = f"{k_id}_scan_epilogue"

                ax_win_loop: Dict[str, int] = dict(slot_axes_extent_map)
                if outer_axes:
                    for a, t in zip(t_axes, t_tiles):
                        ax_win_loop[a] = t
                ax_win_loop[sc_info.scan_axis] = 1
                loop_steps = {sc_info.scan_axis: 1}

                loop_mems: List[MemoryAccess] = []
                for r_idx, r_desc in enumerate(reads):
                    mr = _instantiate_memory_access(
                        r_desc,
                        access_id=f"{loop_pid}_read_{r_idx}",
                        wave_width=hw_caps.wave_width,
                        threads_per_cta=threads,
                        productive_ctas=max(1, prod_ctas),
                        iterations=max(1, active_steps),
                        axis_window_extents=ax_win_loop,
                        loop_step_by_axis=loop_steps,
                        preferred_vec_bytes=16,
                        issued_byte_scope="per_cta_per_iteration",
                    )
                    loop_mems.append(mr)

                insts = list(
                    _synthesize_simt_instructions(
                        merged_ops,
                        phase_prefix=loop_pid,
                        denom_waves=float(max(1, prod_ctas) * max(1, active_steps) * waves_cta),
                        working_fp_dtype=work_dt,
                        hw_caps=hw_caps,
                        dependency_depth=dep_depth,
                        skip_contraction_flops=False,
                    )
                )

                state_node_id = insts[0].group_id
                loop_edges: List[DependencyEdge] = []
                if active_steps > 1:
                    loop_edges.append(
                        DependencyEdge(
                            src_id=state_node_id,
                            dst_id=state_node_id,
                            iter_distance=1,
                            kind="data",
                        )
                    )
                for mr in loop_mems:
                    loop_edges.append(
                        DependencyEdge(
                            src_id=mr.access_id,
                            dst_id=state_node_id,
                            iter_distance=0,
                            kind="memory_wait",
                        )
                    )

                if placement == "shared_memory" and smem_state > 0:
                    elem_b_st = max(1, _ceil_div(sc_info.slot_dtypes[0].bits if sc_info.slot_dtypes else 32, 8))
                    smem_w_st, smem_r_st = _make_shared_stage_accesses(
                        phase_id=loop_pid,
                        operand_tag="recurrent_state",
                        buffer_id="smem_recurrent_state",
                        element_bytes=elem_b_st,
                        tile_bytes=smem_state,
                        allocated_smem_bytes=smem_state,
                        wave_read_bytes=smem_state,
                        wave_width=hw_caps.wave_width,
                        threads_per_cta=threads,
                    )
                    loop_mems.append(smem_r_st)
                    loop_mems.append(smem_w_st)
                    loop_edges.append(
                        DependencyEdge(smem_r_st.access_id, state_node_id, iter_distance=0, kind="data")
                    )
                    loop_edges.append(
                        DependencyEdge(state_node_id, smem_w_st.access_id, iter_distance=0, kind="data")
                    )

                prod_tensors: List[str] = []
                out_events: List[Tuple[str, str, str]] = []
                epi_phases: Tuple[LoopPhase, ...] = ()

                if sc_info.emit == "prefix" and all(
                    sc_info.scan_axis in w.referenced_axes for w in writes if w.referenced_axes
                ):
                    for w_idx, w_desc in enumerate(writes):
                        mw = _instantiate_memory_access(
                            w_desc,
                            access_id=f"{loop_pid}_write_{w_idx}",
                            wave_width=hw_caps.wave_width,
                            threads_per_cta=threads,
                            productive_ctas=max(1, prod_ctas),
                            iterations=max(1, active_steps),
                            axis_window_extents=ax_win_loop,
                            loop_step_by_axis=loop_steps,
                            preferred_vec_bytes=16,
                            issued_byte_scope="per_cta_per_iteration",
                        )
                        loop_mems.append(mw)
                        loop_edges.append(
                            DependencyEdge(
                                src_id=state_node_id,
                                dst_id=mw.access_id,
                                iter_distance=0,
                                kind="data",
                            )
                        )
                        if w_desc.allocation_id in live_output_names:
                            if w_desc.allocation_id not in prod_tensors:
                                prod_tensors.append(w_desc.allocation_id)
                            out_events.append((w_desc.allocation_id, k_id, loop_pid))
                else:
                    ax_win_epi = dict(slot_axes_extent_map)
                    for a, t in zip(t_axes, t_tiles):
                        ax_win_epi[a] = t
                    ax_win_epi[sc_info.scan_axis] = scan_ext
                    epi_mems: List[MemoryAccess] = []
                    for w_idx, w_desc in enumerate(writes):
                        mw = _instantiate_memory_access(
                            w_desc,
                            access_id=f"{epi_pid}_write_{w_idx}",
                            wave_width=hw_caps.wave_width,
                            threads_per_cta=threads,
                            productive_ctas=max(1, prod_ctas),
                            iterations=1,
                            axis_window_extents=ax_win_epi,
                            loop_step_by_axis={},
                            preferred_vec_bytes=16,
                            issued_byte_scope="per_cta_per_phase",
                        )
                        epi_mems.append(mw)
                        if w_desc.allocation_id in live_output_names:
                            if w_desc.allocation_id not in prod_tensors:
                                prod_tensors.append(w_desc.allocation_id)
                            out_events.append((w_desc.allocation_id, k_id, epi_pid))

                    epi_phases = (
                        LoopPhase(
                            phase_id=epi_pid,
                            iterations=1,
                            instructions=(
                                InstructionGroup(
                                    group_id=f"{epi_pid}_out_step",
                                    op_class="int32_add",
                                    count_per_wave=1.0,
                                    unit_kind="lane_step",
                                    dtype="int32",
                                ),
                            ),
                            memory_accesses=tuple(epi_mems),
                        ),
                    )

                loop_phase = LoopPhase(
                    phase_id=loop_pid,
                    iterations=active_steps,
                    instructions=tuple(insts),
                    memory_accesses=tuple(loop_mems),
                    edges=tuple(loop_edges),
                    barriers_per_iter=(1 if placement == "shared_memory" and waves_cta > 1 else 0),
                )
                # Unclipped exact register demand for register-resident state (ZERO min(128,...) cap!)
                reg_acc_words = (
                    4
                    if placement == "shared_memory"
                    else max(2, _ceil_div(total_slot_words * slices_cta, max(1, threads)))
                )
                live = LiveValueEstimate(
                    accumulator_words=reg_acc_words,
                    fragment_words=4,
                    prefetch_words=2,
                    reduction_words=0,
                    index_words=6,
                    control_words=2,
                    shared_static_bytes=smem_state,
                    working_dtype=work_dt,
                )
                res_sc = evaluate_residency(grid, live, hw)
                if res_sc.spill_risk or res_sc.capacity_blocks_per_cu < 1:
                    continue

                kp = KernelPlan(
                    kernel_id=k_id,
                    role="single",
                    grid=grid,
                    live_values=live,
                    loop_phases=(loop_phase,),
                    epilogue_phases=epi_phases,
                    produced_tensors=tuple(prod_tensors),
                )
                obls = _build_region_obligations(region_stmts, analyzed, (kp,), ())
                options.append(
                    _RegionScheduleOption(
                        kernels=(kp,),
                        internal_temporaries=(),
                        output_events=tuple(out_events),
                        local_rewrites=(),
                        obligations=obls,
                        strategy_tag=f"state_recurrence_{placement}",
                        params={
                            "slices_per_cta": slices_cta,
                            "threads": threads,
                            "state_placement": placement,
                            "steps": active_steps,
                        },
                    )
                )

    return options


# ---------------------------------------------------------------------------
# Case D: Parallel Domain (Elementwise, Multi-Tap Stencil, Gather, Update)
# ---------------------------------------------------------------------------


def _lower_parallel_domain_region(
    region_idx: int,
    region_stmts: Tuple[int, ...],
    analyzed: AnalyzedWorkload,
    hw: HardwareProfile,
    hw_caps: ExtractedHardwareCapabilities,
    let_buffers: Mapping[Tuple[str, Optional[str]], _IntermediateBufferDesc],
) -> List[_RegionScheduleOption]:
    """Case D: General Elementwise, Multi-Tap Stencil, Indirect Gather, or Scatter/Atomic Update."""
    primary_sa = analyzed.statements[region_stmts[-1]]
    if primary_sa.is_collective:
        return []

    live_output_names = {tv.name for tv in analyzed.spec.tensors if tv.role in ("output", "inout")}
    reads, writes = _collect_region_io_descriptors(region_stmts, analyzed, let_buffers)
    merged_ops = _merge_region_op_counts(region_stmts, analyzed)
    dom_axes = primary_sa.domain_stats.axes
    has_stencil = any(
        ai.has_stencil for s_idx in region_stmts for ai in analyzed.statements[s_idx].accesses
    )

    if writes and writes[0].allocation_id in analyzed.tensor_map:
        work_dt = analyzed.tensor_map[writes[0].allocation_id].dtype.value
    else:
        work_dt = analyzed.spec.numerics.accum_dtype.value

    thread_choices = tuple(
        w * hw_caps.wave_width
        for w in (1, 2, 4)
        if w * hw_caps.wave_width <= hw_caps.max_threads_per_block
    ) or (min(hw_caps.max_threads_per_block, hw_caps.wave_width),)
    vec_choices = (4, 8, 16)
    unroll_choices = (1, 2, 4)

    options: List[_RegionScheduleOption] = []

    for threads in thread_choices:
        waves_cta = max(1, threads // hw_caps.wave_width)
        for unroll in unroll_choices:
            for vec_b in vec_choices:
                if has_stencil and len(dom_axes) >= 2:
                    t_list: List[int] = []
                    g_list: List[int] = []
                    ty = 8 if unroll == 1 else 16
                    tx = max(8, min(32, threads // ty))
                    for idx, ax_n in enumerate(dom_axes):
                        ext = max(1, analyzed.axis_map[ax_n].extent)
                        if idx == len(dom_axes) - 2:
                            tv_ext = min(ext, ty)
                        elif idx == len(dom_axes) - 1:
                            tv_ext = min(ext, tx)
                        else:
                            tv_ext = 1
                        t_list.append(tv_ext)
                        g_list.append(_ceil_div(ext, tv_ext))
                    t_axes, t_grid, t_tiles = dom_axes, tuple(g_list), tuple(t_list)
                elif dom_axes:
                    cta_span_elems = threads * unroll
                    t_axes, t_grid, t_tiles = _decompose_tile_over_axes(
                        dom_axes, cta_span_elems, analyzed
                    )
                else:
                    first_ax = analyzed.spec.all_axes()[0].name if analyzed.spec.all_axes() else "scalar_axis"
                    t_axes, t_grid, t_tiles = (first_ax,), (1,), (1,)

                tm = _make_task_mapping(
                    task_axes=t_axes,
                    task_grid_shape=t_grid,
                    tile_extents=t_tiles,
                    analyzed=analyzed,
                    order="lexicographic",
                )
                prod_ctas = _compute_productive_ctas_for_axes(
                    t_axes,
                    t_grid,
                    t_tiles,
                    1,
                    analyzed,
                    primary_sa.domain_stats.active_points,
                )
                grid = GridPlan(
                    grid_shape=_pack_3d_grid(t_grid, 1),
                    threads_per_cta=threads,
                    logical_task_shape=t_grid,
                    productive_ctas=prod_ctas,
                    cta_index_mapping="row_fastest",
                    active_predicate_fraction=min(1.0, max(1e-4, primary_sa.domain_stats.active_fraction)),
                    task_mapping=tm,
                )

                k_id = f"r{region_idx}_k0"
                p_id = f"{k_id}_parallel_phase"
                ax_win = {a: t for a, t in zip(t_axes, t_tiles)}

                mems: List[MemoryAccess] = []
                edges: List[DependencyEdge] = []
                meta_ids: List[str] = []

                for r_idx, r_desc in enumerate(reads):
                    mr = _instantiate_memory_access(
                        r_desc,
                        access_id=f"{p_id}_read_{r_idx}",
                        wave_width=hw_caps.wave_width,
                        threads_per_cta=threads,
                        productive_ctas=max(1, prod_ctas),
                        iterations=1,
                        axis_window_extents=ax_win,
                        loop_step_by_axis={},
                        preferred_vec_bytes=vec_b,
                        issued_byte_scope="per_cta_per_phase",
                    )
                    mems.append(mr)
                    if r_desc.access_role == "metadata":
                        meta_ids.append(mr.access_id)
                    elif r_desc.has_indirect and meta_ids:
                        edges.append(
                            DependencyEdge(
                                src_id=meta_ids[-1],
                                dst_id=mr.access_id,
                                iter_distance=0,
                                kind="data",
                            )
                        )

                prod_tensors: List[str] = []
                out_events: List[Tuple[str, str, str]] = []
                for w_idx, w_desc in enumerate(writes):
                    mw = _instantiate_memory_access(
                        w_desc,
                        access_id=f"{p_id}_write_{w_idx}",
                        wave_width=hw_caps.wave_width,
                        threads_per_cta=threads,
                        productive_ctas=max(1, prod_ctas),
                        iterations=1,
                        axis_window_extents=ax_win,
                        loop_step_by_axis={},
                        preferred_vec_bytes=vec_b,
                        issued_byte_scope="per_cta_per_phase",
                    )
                    mems.append(mw)
                    if w_desc.has_indirect and meta_ids:
                        edges.append(
                            DependencyEdge(
                                src_id=meta_ids[-1],
                                dst_id=mw.access_id,
                                iter_distance=0,
                                kind="data",
                            )
                        )
                    if w_desc.allocation_id in live_output_names:
                        if w_desc.allocation_id not in prod_tensors:
                            prod_tensors.append(w_desc.allocation_id)
                        out_events.append((w_desc.allocation_id, k_id, p_id))

                insts = _synthesize_simt_instructions(
                    merged_ops,
                    phase_prefix=p_id,
                    denom_waves=float(max(1, prod_ctas) * waves_cta),
                    working_fp_dtype=work_dt,
                    hw_caps=hw_caps,
                    dependency_depth=max(1, primary_sa.intra_iter_dep_depth),
                )
                phase = LoopPhase(
                    phase_id=p_id,
                    iterations=1,
                    instructions=insts,
                    memory_accesses=tuple(mems),
                    edges=tuple(edges),
                )
                live = LiveValueEstimate(
                    accumulator_words=max(2, unroll * 2),
                    fragment_words=max(2, unroll * max(1, vec_b // 4)),
                    prefetch_words=unroll,
                    reduction_words=0,
                    index_words=4,
                    control_words=2,
                    working_dtype=(
                        work_dt
                        if _canon_dtype_str(work_dt) in {"fp32", "fp16", "bf16", "int32"}
                        else "fp32"
                    ),
                    unroll_factor=unroll,
                )
                res_p = evaluate_residency(grid, live, hw)
                if res_p.spill_risk or res_p.capacity_blocks_per_cu < 1:
                    continue

                kp = KernelPlan(
                    kernel_id=k_id,
                    role="single",
                    grid=grid,
                    live_values=live,
                    loop_phases=(phase,),
                    produced_tensors=tuple(prod_tensors),
                )
                obls = _build_region_obligations(region_stmts, analyzed, (kp,), ())
                options.append(
                    _RegionScheduleOption(
                        kernels=(kp,),
                        internal_temporaries=(),
                        output_events=tuple(out_events),
                        local_rewrites=(),
                        obligations=obls,
                        strategy_tag="parallel_domain",
                        params={
                            "threads": threads,
                            "vec_bytes": vec_b,
                            "unroll_factor": unroll,
                            "tile_extents": t_tiles,
                        },
                    )
                )

    return options


def _synthesize_region_options(
    region_idx: int,
    base_k_idx: int,
    region_stmts: Tuple[int, ...],
    analyzed: AnalyzedWorkload,
    hw: HardwareProfile,
    hw_caps: ExtractedHardwareCapabilities,
    let_buffers: Mapping[Tuple[str, Optional[str]], _IntermediateBufferDesc],
    rewrites_by_site: Mapping[SiteIdentifier, Tuple[Rewrite, ...]],
    site_by_stmt_path: Mapping[Tuple[int, Tuple[str, ...]], SiteId],
) -> List[_LazyRegionOption]:
    """Synthesize lazy schedule options covering 100% of primitives in `region_stmts`."""
    if all(
        not analyzed.statements[s].is_collective
        and analyzed.statements[s].domain_stats.active_points == 0
        for s in region_stmts
    ):
        return _wrap_eager_region_options(
            _lower_empty_region(
                region_idx=region_idx,
                region_stmts=region_stmts,
                analyzed=analyzed,
                hw_caps=hw_caps,
                let_buffers=let_buffers,
            )
        )

    contractions: List[ContractionInfo] = []
    reductions: List[ReductionInfo] = []
    scans: List[ScanInfo] = []
    for s_idx in region_stmts:
        sa = analyzed.statements[s_idx]
        contractions.extend(sa.contractions)
        reductions.extend(r for r in sa.reductions if not r.is_contraction)
        scans.extend(sa.scans)

    if contractions:
        return _lower_bilinear_region(
            region_idx=region_idx,
            base_k_idx=base_k_idx,
            region_stmts=region_stmts,
            contractions=contractions,
            analyzed=analyzed,
            hw=hw,
            hw_caps=hw_caps,
            let_buffers=let_buffers,
            rewrites_by_site=rewrites_by_site,
            site_by_stmt_path=site_by_stmt_path,
        )
    if scans:
        return _wrap_eager_region_options(
            _lower_scan_region(
                region_idx=region_idx,
                region_stmts=region_stmts,
                sc_info=scans[0],
                analyzed=analyzed,
                hw=hw,
                hw_caps=hw_caps,
                let_buffers=let_buffers,
            )
        )
    if reductions:
        return _wrap_eager_region_options(
            _lower_reduction_region(
                region_idx=region_idx,
                base_k_idx=base_k_idx,
                region_stmts=region_stmts,
                reductions=reductions,
                analyzed=analyzed,
                hw=hw,
                hw_caps=hw_caps,
                let_buffers=let_buffers,
                rewrites_by_site=rewrites_by_site,
                site_by_stmt_path=site_by_stmt_path,
            )
        )
    return _wrap_eager_region_options(
        _lower_parallel_domain_region(
            region_idx=region_idx,
            region_stmts=region_stmts,
            analyzed=analyzed,
            hw=hw,
            hw_caps=hw_caps,
            let_buffers=let_buffers,
        )
    )


# ---------------------------------------------------------------------------
# Alpha-Renaming-Invariant Canonical Structural Signature
# ---------------------------------------------------------------------------


def _canon_index_expr_desc(
    desc: Mapping[str, Any],
    c_axis: Any,
    c_alloc: Any,
) -> Tuple[Any, ...]:
    kind = str(desc.get("kind", "general"))
    s_stride = int(desc.get("signed_stride_bits", 0))
    if kind == "affine":
        raw_terms = desc.get("terms", ())
        c_terms = tuple((c_axis(str(a)), int(c)) for a, c in raw_terms)
        return ("affine", c_terms, int(desc.get("offset", 0)), s_stride)
    if kind == "floordiv":
        return (
            "floordiv",
            _canon_index_expr_desc(desc["dividend"], c_axis, c_alloc),
            int(desc["divisor"]),
            s_stride,
        )
    if kind == "mod":
        return (
            "mod",
            _canon_index_expr_desc(desc["dividend"], c_axis, c_alloc),
            int(desc["modulus"]),
            s_stride,
        )
    if kind in {"add", "mul"}:
        return (
            kind,
            _canon_index_expr_desc(desc["left"], c_axis, c_alloc),
            _canon_index_expr_desc(desc["right"], c_axis, c_alloc),
            s_stride,
        )
    if kind == "indirect":
        return (
            "indirect",
            c_alloc(str(desc["table"])),
            tuple(_canon_index_expr_desc(a, c_axis, c_alloc) for a in desc.get("args", ())),
            s_stride,
        )
    return (
        kind,
        tuple(c_axis(str(a)) for a in desc.get("axes", ())),
        s_stride,
    )


def canonical_plan_signature(plan: ProgramPlan) -> Tuple[Any, ...]:
    """Compute deterministic structural plan key invariant to cosmetic IDs and alpha-renaming."""
    if not isinstance(plan, ProgramPlan):
        raise TypeError("plan must be a ProgramPlan")

    alloc_canon: Dict[str, str] = {}
    sreg_canon: Dict[str, str] = {}
    axis_canon: Dict[str, str] = {}
    kernel_canon: Dict[str, str] = {}
    phase_canon: Dict[Tuple[str, str], str] = {}

    def _c_alloc(name: str) -> str:
        if name not in alloc_canon:
            alloc_canon[name] = f"alloc#{len(alloc_canon)}"
        return alloc_canon[name]

    def _c_sreg(name: str) -> str:
        if name not in sreg_canon:
            sreg_canon[name] = f"sreg#{len(sreg_canon)}"
        return sreg_canon[name]

    def _c_axis(name: Optional[str]) -> Optional[str]:
        if name is None:
            return None
        if name not in axis_canon:
            axis_canon[name] = f"ax#{len(axis_canon)}"
        return axis_canon[name]

    def _canon_phase_list(
        k_id: str,
        phases: Sequence[LoopPhase],
        p_offset: int,
    ) -> Tuple[Any, ...]:
        out_phases: List[Any] = []
        for local_i, ph in enumerate(phases):
            p_tag = f"ph#{p_offset + local_i}"
            phase_canon[(k_id, ph.phase_id)] = p_tag
            node_canon: Dict[str, str] = {}
            buf_canon: Dict[str, str] = {}
            dgrp_canon: Dict[str, str] = {}

            c_insts: List[Any] = []
            for i_idx, grp in enumerate(ph.instructions):
                n_id = f"inst#{i_idx}"
                node_canon[grp.group_id] = n_id
                c_insts.append(
                    (
                        n_id,
                        grp.op_class,
                        round(float(grp.count_per_wave), 8),
                        grp.unit_kind,
                        grp.dtype,
                        grp.dependency_depth,
                        grp.active_waves_per_cta,
                        grp.resource_hint,
                    )
                )

            c_mems: List[Any] = []
            for m_idx, acc in enumerate(ph.memory_accesses):
                n_id = f"mem#{m_idx}"
                node_canon[acc.access_id] = n_id
                b_tag = ""
                if acc.buffer_id:
                    if acc.buffer_id not in buf_canon:
                        buf_canon[acc.buffer_id] = f"buf#{len(buf_canon)}"
                    b_tag = buf_canon[acc.buffer_id]
                dg_tag = ""
                if acc.dependency_group:
                    if acc.dependency_group not in dgrp_canon:
                        dgrp_canon[acc.dependency_group] = f"dg#{len(dgrp_canon)}"
                    dg_tag = dgrp_canon[acc.dependency_group]

                c_ar: Optional[Tuple[Any, ...]] = None
                if acc.access_relation is not None:
                    ar = acc.access_relation
                    c_sites = tuple(
                        (
                            int(s_map.get("tap_index", s_i)),
                            tuple(
                                _canon_index_expr_desc(d_map, _c_axis, _c_alloc)
                                for d_map in s_map.get("dims", ())
                            ),
                        )
                        for s_i, s_map in enumerate(ar.index_sites)
                    )
                    c_wlm = (
                        tuple(sorted((str(k), ar.wave_lane_mapping[k]) for k in ar.wave_lane_mapping))
                        if ar.wave_lane_mapping is not None
                        else None
                    )
                    c_ar = (
                        _c_alloc(ar.allocation_id),
                        _c_alloc(ar.storage_base or ar.allocation_id),
                        ar.tensor_shape,
                        ar.tensor_strides_bits,
                        ar.element_bits,
                        ar.origin_bits,
                        tuple(
                            tuple((_c_axis(ax_n), coeff) for ax_n, coeff in d_ent)
                            for d_ent in ar.dim_axis_strides
                        ),
                        tuple(
                            tuple((_c_axis(ax_n), div_v) for ax_n, div_v in d_ent)
                            for d_ent in ar.dim_axis_divisors
                        ),
                        ar.dim_window_extents,
                        ar.dim_loop_step,
                        ar.access_class,
                        ar.allocation_version,
                        c_sites,
                        c_wlm,
                        ar.movement_contract,
                        ar.cache_domain_id,
                        ar.dim_distinct_counts,
                        ar.cta_distinct_elements,
                        tuple((_c_axis(ax_n), lens) for ax_n, lens in ar.segment_lengths),
                    )

                c_mems.append(
                    (
                        n_id,
                        (b_tag if acc.direction in {"shared_read", "shared_write"} and b_tag else _c_alloc(acc.allocation_id)),
                        acc.direction,
                        acc.element_bytes,
                        acc.vector_bytes_per_lane,
                        acc.lane_address_pattern,
                        acc.active_lanes_per_wave,
                        acc.row_pitch_bytes,
                        acc.cta_contiguous_span_bytes,
                        acc.wave_stride_bytes,
                        acc.cta_stride_bytes,
                        acc.unique_bytes,
                        acc.allocated_bytes,
                        acc.issued_bytes_per_cta,
                        acc.issued_byte_scope,
                        b_tag,
                        acc.access_role,
                        acc.independent_load_groups,
                        *((acc.load_packets_per_lane,) if acc.load_packets_per_lane else ()),
                        dg_tag,
                        acc.cache_policy,
                        acc.is_indirect,
                        acc.gather_unique_lines_per_wave,
                        round(float(acc.broadcast_factor), 8),
                        acc.allocation_ownership,
                        acc.address_dependency_kind,
                        acc.lane_local_pattern,
                        c_ar,
                    )
                )

            c_edges = tuple(
                (
                    node_canon.get(e.src_id, e.src_id),
                    node_canon.get(e.dst_id, e.dst_id),
                    e.iter_distance,
                    e.kind,
                    (round(float(e.min_delay_ns), 8) if e.min_delay_ns is not None else None),
                )
                for e in ph.edges
            )

            out_phases.append(
                (
                    p_tag,
                    ph.iterations,
                    tuple(c_insts),
                    tuple(c_mems),
                    c_edges,
                    ph.barriers_per_iter,
                    ph.barrier_waves,
                    ph.shuffle_instruction_count,
                    ph.shuffle_dependency_depth,
                    ph.shuffle_width,
                    ph.staging_mode,
                    ph.staging_depth,
                    ph.recomputation_multiplier,
                )
            )
        return tuple(out_phases)

    c_kernels: List[Any] = []
    for k_idx, kp in enumerate(plan.kernels):
        k_tag = f"k#{k_idx}"
        kernel_canon[kp.kernel_id] = k_tag
        gp = kp.grid
        c_tm: Optional[Tuple[Any, ...]] = None
        if gp.task_mapping is not None:
            tm = gp.task_mapping
            c_tm = (
                tuple(_c_axis(a) for a in tm.task_axes),
                tm.task_grid_shape,
                tm.tile_extents,
                tm.order,
                tm.swizzle_group_size,
                tm.swizzle_major_axis,
                tm.swizzle_minor_axis,
                _c_axis(tm.split_axis),
                tm.split_factor,
                tm.split_order,
                tm.active_domain_bounds,
                _c_axis(tm.segment_binding_ref),
                tuple((_c_axis(ax_n), lens) for ax_n, lens in tm.segment_lengths),
            )
        c_grid = (
            gp.grid_shape,
            gp.threads_per_cta,
            gp.logical_task_shape,
            gp.productive_ctas,
            gp.cta_index_mapping,
            round(float(gp.active_predicate_fraction), 8),
            gp.residency_limit,
            gp.placement_assumption,
            c_tm,
        )
        lv = kp.live_values
        c_lv = (
            lv.accumulator_words,
            lv.fragment_words,
            lv.prefetch_words,
            lv.reduction_words,
            lv.index_words,
            lv.control_words,
            lv.scalar_words,
            lv.shared_static_bytes,
            lv.shared_dynamic_bytes,
            lv.working_dtype,
            lv.unroll_factor,
            lv.pipeline_depth,
        )
        # Two equal-sized register files can carry different data across a
        # phase boundary. Preserve legacy signatures for plans without a carry.
        if lv.retained_fragment_words:
            c_lv += (lv.retained_fragment_words,)
        c_pro = _canon_phase_list(kp.kernel_id, kp.prologue_phases, 0)
        c_loop = _canon_phase_list(kp.kernel_id, kp.loop_phases, len(kp.prologue_phases))
        c_epi = _canon_phase_list(
            kp.kernel_id,
            kp.epilogue_phases,
            len(kp.prologue_phases) + len(kp.loop_phases),
        )
        c_prod = tuple(_c_alloc(t) for t in kp.produced_tensors)
        c_kernels.append(
            (
                k_tag,
                kp.role,
                c_grid,
                c_lv,
                c_pro,
                c_loop,
                c_epi,
                kp.scratch_read_bytes,
                kp.scratch_write_bytes,
                kp.execution_provenance,
                c_prod,
            )
        )

    c_temps = tuple(
        (
            _c_alloc(ta.allocation_id),
            ta.device_id,
            ta.aligned_bytes,
            _c_sreg(ta.storage_region),
            ta.acquire_event,
            ta.release_event,
        )
        for ta in plan.temporary_allocations
    )
    c_ope = tuple(
        (
            _c_alloc(t_name),
            kernel_canon.get(k_id, k_id),
            phase_canon.get((k_id, p_id), p_id),
        )
        for t_name, k_id, p_id in plan.output_producer_events
    )

    def _canon_phase_ref(pref: str) -> str:
        if ":" in pref:
            pk, pp = pref.split(":", 1)
            return f"{kernel_canon.get(pk, pk)}:{phase_canon.get((pk, pp), pp)}"
        return pref

    c_obls = tuple(
        sorted(
            (
                (
                    obl.statement_index,
                    _c_alloc(obl.result_name),
                    obl.required_domain_points,
                    obl.required_reduction_points,
                    tuple(sorted(_c_alloc(inp) for inp in obl.input_tensor_names)),
                    tuple(kernel_canon.get(kid, kid) for kid in obl.physical_kernel_ids),
                    tuple(_canon_phase_ref(pid) for pid in obl.physical_phase_ids),
                    obl.expected_combine_op,
                    round(float(obl.expected_min_compute_ops), 8),
                    tuple(cid.split("@", 1)[0] for cid in obl.transformation_certificate_ids),
                    (
                        (
                            obl.reduction_association.intra_lane_ordered,
                            obl.reduction_association.inter_lane_shuffle_tree,
                            obl.reduction_association.cross_wave_tree,
                            obl.reduction_association.cross_cta_split,
                            obl.reduction_association.cross_kernel_merge,
                        )
                        if obl.reduction_association is not None
                        else None
                    ),
                )
                for obl in plan.realization_obligations
            ),
            key=_canonical_tuple_sort_key,
        )
    )

    return (
        plan.strategy_family,
        tuple(c_kernels),
        c_temps,
        c_ope,
        c_obls,
    )


def _region_option_canonical_key(opt: _RegionScheduleOption) -> Tuple[Any, ...]:
    """Order-independent canonical key for a single `_RegionScheduleOption`."""
    dummy_plan = ProgramPlan(
        plan_id="canon_reg",
        operator_id="canon_op",
        strategy_family=opt.strategy_tag,
        kernels=opt.kernels,
        temporary_allocations=tuple(
            TemporaryAllocation(
                allocation_id=ta.allocation_id,
                device_id=ta.device_id,
                aligned_bytes=ta.aligned_bytes,
                storage_region=ta.storage_region,
                acquire_event=0,
                release_event=len(opt.kernels),
            )
            for ta in opt.internal_temporaries
        ),
        output_producer_events=opt.output_events,
        realization_obligations=opt.obligations,
    )
    return canonical_plan_signature(dummy_plan)


def _canonical_tuple_sort_key(obj: Any) -> Tuple[int, Any]:
    if obj is None:
        return (0, 0)
    if isinstance(obj, bool):
        return (1, int(obj))
    if isinstance(obj, int):
        return (2, obj)
    if isinstance(obj, float):
        return (3, obj)
    if isinstance(obj, str):
        return (4, obj)
    if isinstance(obj, (tuple, list)):
        return (5, tuple(_canonical_tuple_sort_key(x) for x in obj))
    return (6, repr(obj))


# ---------------------------------------------------------------------------
# EnumerationCertificate, LoweringResult & Lazy Certified Lowering Entrypoint
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EnumerationCertificate:
    """Auditable completeness and provenance certificate for finite grammar enumeration."""

    grammar_version: str
    generator_complete: bool
    truncation_reasons: Tuple[str, ...]
    exact_legal_count: Optional[int]
    legal_count_lower_bound: int
    legality_proof_digest: str
    canonical_equivalence_digest: str

    def __post_init__(self) -> None:
        if not self.grammar_version or not isinstance(self.grammar_version, str):
            raise ValueError("EnumerationCertificate.grammar_version must be a non-empty string")
        if not isinstance(self.generator_complete, bool):
            raise TypeError("EnumerationCertificate.generator_complete must be bool")
        norm_reasons = tuple(str(r) for r in self.truncation_reasons if str(r))
        object.__setattr__(self, "truncation_reasons", norm_reasons)
        if self.exact_legal_count is not None:
            if (
                isinstance(self.exact_legal_count, bool)
                or not isinstance(self.exact_legal_count, int)
                or self.exact_legal_count < 0
            ):
                raise ValueError("EnumerationCertificate.exact_legal_count must be None or non-negative int")
        if (
            isinstance(self.legal_count_lower_bound, bool)
            or not isinstance(self.legal_count_lower_bound, int)
            or self.legal_count_lower_bound < 0
        ):
            raise ValueError("EnumerationCertificate.legal_count_lower_bound must be a non-negative int")
        if self.generator_complete:
            if self.exact_legal_count is None:
                raise ValueError("Complete EnumerationCertificate must carry non-None exact_legal_count")
            if norm_reasons:
                raise ValueError("Complete EnumerationCertificate cannot have truncation_reasons")
        else:
            if self.exact_legal_count is not None:
                raise ValueError("Incomplete EnumerationCertificate must set exact_legal_count=None")
            if not norm_reasons:
                raise ValueError("Incomplete EnumerationCertificate must provide non-empty truncation_reasons")
        if not self.legality_proof_digest or not isinstance(self.legality_proof_digest, str):
            raise ValueError("EnumerationCertificate.legality_proof_digest must be a non-empty string")
        if not self.canonical_equivalence_digest or not isinstance(self.canonical_equivalence_digest, str):
            raise ValueError("EnumerationCertificate.canonical_equivalence_digest must be a non-empty string")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "grammar_version": self.grammar_version,
            "generator_complete": self.generator_complete,
            "truncation_reasons": list(self.truncation_reasons),
            "exact_legal_count": self.exact_legal_count,
            "legal_count_lower_bound": self.legal_count_lower_bound,
            "legality_proof_digest": self.legality_proof_digest,
            "canonical_equivalence_digest": self.canonical_equivalence_digest,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EnumerationCertificate":
        elc = data.get("exact_legal_count")
        return cls(
            grammar_version=str(data["grammar_version"]),
            generator_complete=bool(data["generator_complete"]),
            truncation_reasons=tuple(str(r) for r in data.get("truncation_reasons", ())),
            exact_legal_count=int(elc) if elc is not None else None,
            legal_count_lower_bound=int(data["legal_count_lower_bound"]),
            legality_proof_digest=str(data["legality_proof_digest"]),
            canonical_equivalence_digest=str(data["canonical_equivalence_digest"]),
        )


@dataclass(frozen=True)
class LoweredCandidate:
    """Verified unique lowered ProgramPlan paired with its canonical signature and proofs."""

    plan: ProgramPlan
    canonical_signature: Tuple[Any, ...]
    applied_rewrites: Tuple[Rewrite, ...]
    legality: LegalityCertificate
    strategy_params: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.plan, ProgramPlan):
            raise TypeError("LoweredCandidate.plan must be a ProgramPlan")
        if not isinstance(self.legality, LegalityCertificate):
            raise TypeError("LoweredCandidate.legality must be a LegalityCertificate")
        object.__setattr__(self, "applied_rewrites", tuple(self.applied_rewrites))
        object.__setattr__(
            self,
            "strategy_params",
            MappingProxyType(dict(self.strategy_params)),
        )


@dataclass(frozen=True)
class LoweringResult:
    """Complete audit record of generic algebraic lowering, deduplication, legality, and completeness."""

    grammar_version: str
    operator_spec: OperatorSpec
    candidates: Tuple[LoweredCandidate, ...]
    local_rewrites_by_site: Mapping[SiteIdentifier, Tuple[Rewrite, ...]]
    total_generated_before_dedup: int
    total_unique_legal: int
    total_rejected_illegal: int
    rejected_reasons_sample: Tuple[str, ...]
    rewrite_sites_by_id: Mapping[SiteIdentifier, RewriteSite] = field(default_factory=dict)
    enumeration_certificate: Optional[EnumerationCertificate] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidates", tuple(self.candidates))
        object.__setattr__(
            self,
            "local_rewrites_by_site",
            MappingProxyType({k: tuple(v) for k, v in self.local_rewrites_by_site.items()}),
        )
        object.__setattr__(
            self,
            "rejected_reasons_sample",
            tuple(str(r) for r in self.rejected_reasons_sample),
        )
        object.__setattr__(
            self,
            "rewrite_sites_by_id",
            MappingProxyType(dict(self.rewrite_sites_by_id)),
        )
        if self.enumeration_certificate is not None and not isinstance(
            self.enumeration_certificate, EnumerationCertificate
        ):
            raise TypeError("LoweringResult.enumeration_certificate must be EnumerationCertificate or None")


def _materialize_combo_plan(
    partition: _RegionPartition,
    part_idx: int,
    combo_idx: int,
    combo: Sequence[_RegionScheduleOption],
    region_of_stmt: Mapping[int, int],
    analyzed: AnalyzedWorkload,
    let_buffers: Mapping[Tuple[str, Optional[str]], _IntermediateBufferDesc],
    is_fused_dag: bool,
) -> Tuple[ProgramPlan, Tuple[Rewrite, ...], Dict[str, Any]]:
    """Materialize one ProgramPlan from a per-region `_RegionScheduleOption` tuple."""
    num_regions = len(partition.regions)
    all_kernels: List[KernelPlan] = []
    region_first_k: Dict[int, int] = {}
    region_last_k: Dict[int, int] = {}
    all_temps: List[TemporaryAllocation] = []
    all_out_events: List[Tuple[str, str, str]] = []
    all_obls: List[RealizationObligation] = []
    all_rewrites: List[Rewrite] = list(partition.applied_rewrites)
    tags: List[str] = []
    region_params: Dict[str, Any] = {
        "partition_regions": partition.regions,
        "is_fused_partition": is_fused_dag,
    }

    for r_idx, r_opt in enumerate(combo):
        k_start = len(all_kernels)
        region_first_k[r_idx] = k_start
        all_kernels.extend(r_opt.kernels)
        k_end = len(all_kernels) - 1
        region_last_k[r_idx] = k_end

        for ta in r_opt.internal_temporaries:
            all_temps.append(
                TemporaryAllocation(
                    allocation_id=ta.allocation_id,
                    device_id=ta.device_id,
                    aligned_bytes=ta.aligned_bytes,
                    storage_region=ta.storage_region,
                    acquire_event=k_start,
                    release_event=k_end + 1,
                )
            )

        all_out_events.extend(r_opt.output_events)
        all_obls.extend(r_opt.obligations)
        for lrw in r_opt.local_rewrites:
            if lrw not in all_rewrites:
                all_rewrites.append(lrw)
        tags.append(r_opt.strategy_tag)
        region_params[f"region_{r_idx}"] = dict(r_opt.params)

    seen_inter_allocs: Set[str] = set()
    for b_desc in let_buffers.values():
        if b_desc.allocation_id in seen_inter_allocs:
            continue
        prod_r = region_of_stmt.get(b_desc.producer_stmt)
        if prod_r is None:
            continue
        ext_cons_regions = [
            region_of_stmt[c_stmt]
            for c_stmt in b_desc.consumer_stmts
            if c_stmt in region_of_stmt and region_of_stmt[c_stmt] != prod_r
        ]
        if not ext_cons_regions:
            continue
        seen_inter_allocs.add(b_desc.allocation_id)
        k_prod = region_last_k[prod_r]
        k_last_cons = max(region_last_k[cr] for cr in ext_cons_regions)
        all_temps.append(
            TemporaryAllocation(
                allocation_id=b_desc.allocation_id,
                device_id=0,
                aligned_bytes=b_desc.aligned_bytes,
                storage_region=f"sreg_{b_desc.allocation_id}",
                acquire_event=k_prod,
                release_event=k_last_cons + 1,
            )
        )

    fam_prefix = "fused_" if is_fused_dag else ("multi_stage_" if num_regions > 1 else "")
    strat_family = f"{fam_prefix}{tags[0]}" if len(set(tags)) == 1 else f"{fam_prefix}dag_pipeline"
    plan = ProgramPlan(
        plan_id=f"plan_p{part_idx}_c{combo_idx}",
        operator_id=analyzed.spec.name,
        strategy_family=strat_family,
        kernels=tuple(all_kernels),
        description=f"{GRAMMAR_VERSION} lowered schedule ({strat_family})",
        metadata={"grammar_version": GRAMMAR_VERSION},
        temporary_allocations=tuple(all_temps),
        output_producer_events=tuple(all_out_events),
        realization_obligations=tuple(all_obls),
    )
    return plan, tuple(all_rewrites), region_params


def _iter_coprime_cartesian_indices(
    radices: Sequence[int],
    total_prod: int,
) -> Iterator[Tuple[int, ...]]:
    """Yield mixed-radix indices in a deterministic coprime permutation covering all axes evenly."""
    if total_prod <= 0:
        return
    # Choose deterministic step coprime to total_prod (golden-ratio integer step)
    phi_step = max(1, int(round(float(total_prod) * 0.6180339887498949)))
    while math.gcd(phi_step, total_prod) != 1:
        phi_step += 1

    cur = 0
    for _ in range(total_prod):
        rem = cur
        coords = [0] * len(radices)
        for idx in range(len(radices) - 1, -1, -1):
            r = radices[idx]
            coords[idx] = rem % r
            rem //= r
        yield tuple(coords)
        cur = (cur + phi_step) % total_prod


def _iter_structurally_balanced_indices(
    options: Sequence[_LazyRegionOption],
) -> Iterator[Tuple[int, ...]]:
    """Visit each structural group before revisiting any in the same topology.

    A flat permutation samples a group in proportion to its number of legal
    thread, occupancy and traversal variants. A group with few such variants
    may never reach numeric search. Interleave groups and rotate their first
    variant independently. This is a permutation, with no timing proxy.
    """
    by_group: Dict[Tuple[Any, ...], List[int]] = {}
    for i, option in enumerate(options):
        by_group.setdefault(option.structural_group, []).append(i)
    groups = list(by_group.values())

    def _stream(indices: Sequence[int], offset: int) -> Iterator[Tuple[int, ...]]:
        n = len(indices)
        for (pos,) in _iter_coprime_cartesian_indices([n], n):
            yield (indices[(pos + offset) % n],)

    streams = [
        _stream(groups[j], j)
        for (j,) in _iter_coprime_cartesian_indices([len(groups)], len(groups))
    ]
    while streams:
        pending = []
        for stream in streams:
            entry = next(stream, None)
            if entry is not None:
                yield entry
                pending.append(stream)
        streams = pending


def _compute_enumeration_digests(
    candidates: Sequence[LoweredCandidate],
) -> Tuple[str, str]:
    leg_h = hashlib.sha256()
    sig_h = hashlib.sha256()
    leg_h.update(f"legality_proof|{GRAMMAR_VERSION}|{LEGALITY_VERIFIER_VERSION}|".encode("utf-8"))
    sig_h.update(f"canonical_equiv|{GRAMMAR_VERSION}|".encode("utf-8"))
    ordered_cands = sorted(candidates, key=lambda c: _canonical_tuple_sort_key(c.canonical_signature))
    for cand in ordered_cands:
        sig_h.update(repr(cand.canonical_signature).encode("utf-8"))
        cert_tok = (
            f"{cand.legality.certificate_digest}:{cand.legality.bound_plan_digest}:"
            f"{int(cand.legality.is_legal)}|"
        )
        leg_h.update(cert_tok.encode("utf-8"))
    return leg_h.hexdigest()[:24], sig_h.hexdigest()[:24]


def lower_workload_to_plans(
    analyzed: AnalyzedWorkload,
    hw: HardwareProfile,
    ctx: ExecutionContext,
    *,
    max_candidates: Optional[int] = None,
    exhaustive_limit: int = 512,
    explore_all: bool = False,
) -> LoweringResult:
    """Lower pure-math `AnalyzedWorkload` to verified, deduplicated `ProgramPlan` candidates."""
    if not isinstance(analyzed, AnalyzedWorkload):
        raise TypeError("analyzed must be an AnalyzedWorkload")
    if not isinstance(hw, HardwareProfile):
        raise TypeError("hw must be a HardwareProfile")
    if not isinstance(ctx, ExecutionContext):
        raise TypeError("ctx must be an ExecutionContext")
    if max_candidates is not None and (
        isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates < 1
    ):
        raise ValueError("max_candidates must be None or a positive integer")
    if isinstance(exhaustive_limit, bool) or not isinstance(exhaustive_limit, int) or exhaustive_limit < 1:
        raise ValueError("exhaustive_limit must be a positive integer")

    op_spec = workload_to_operator_spec(analyzed)

    # P0-8: Fail closed immediately on any distributed collective or multi-rank mesh!
    if (
        bool(analyzed.collectives)
        or any(sa.is_collective for sa in analyzed.statements)
        or analyzed.spec.mesh.world_size > 1
    ):
        leg_dig, sig_dig = _compute_enumeration_digests(())
        empty_cert = EnumerationCertificate(
            grammar_version=GRAMMAR_VERSION,
            generator_complete=True,
            truncation_reasons=(),
            exact_legal_count=0,
            legal_count_lower_bound=0,
            legality_proof_digest=leg_dig,
            canonical_equivalence_digest=sig_dig,
        )
        return LoweringResult(
            grammar_version=GRAMMAR_VERSION,
            operator_spec=op_spec,
            candidates=(),
            local_rewrites_by_site={},
            total_generated_before_dedup=0,
            total_unique_legal=0,
            total_rejected_illegal=max(1, len(analyzed.collectives)),
            rejected_reasons_sample=(DISTRIBUTED_UNSUPPORTED_MSG,),
            rewrite_sites_by_id={},
            enumeration_certificate=empty_cert,
        )

    hw_caps = extract_hardware_capabilities(hw)
    let_buffers = _infer_let_buffers(analyzed)

    sites, edge_site_map, inter_site_map = extract_rewrite_sites(analyzed)
    sites_by_id: Dict[SiteIdentifier, RewriteSite] = {s.site_id: s for s in sites}
    site_by_stmt_path: Dict[Tuple[int, Tuple[str, ...]], SiteId] = {
        (s.site_id.statement_index, s.site_id.expression_path): s.site_id
        for s in sites
        if isinstance(s.site_id, SiteId)
    }
    rewrites_by_site: Dict[SiteIdentifier, Tuple[Rewrite, ...]] = {
        s.site_id: discover_local_rewrites(s) for s in sites
    }

    partitions, partitions_complete = _build_region_partitions(
        analyzed=analyzed,
        rewrites_by_site=rewrites_by_site,
        edge_site_map=edge_site_map,
        inter_site_map=inter_site_map,
        sites_by_id=sites_by_id,
    )

    # Synthesize and canonically order lazy per-region options for every partition (100% order-independent!)
    prepared_partitions: List[Tuple[int, _RegionPartition, List[List[_LazyRegionOption]], int]] = []
    total_raw_combinations = 0

    for p_idx, part in enumerate(partitions):
        per_reg_opts: List[List[_LazyRegionOption]] = []
        possible = True
        for r_idx, reg in enumerate(part.regions):
            opts = _synthesize_region_options(
                region_idx=r_idx,
                base_k_idx=r_idx,
                region_stmts=reg,
                analyzed=analyzed,
                hw=hw,
                hw_caps=hw_caps,
                let_buffers=let_buffers,
                rewrites_by_site=rewrites_by_site,
                site_by_stmt_path=site_by_stmt_path,
            )
            if not opts:
                possible = False
                break
            opts_sorted = sorted(opts, key=lambda o: o.sort_key)
            per_reg_opts.append(opts_sorted)
        if possible and per_reg_opts:
            p_prod = math.prod(len(ro) for ro in per_reg_opts)
            prepared_partitions.append((p_idx, part, per_reg_opts, p_prod))
            total_raw_combinations += p_prod

    # Order partitions from smallest product (most fused) to largest product so fused plans are always visited!
    prepared_partitions.sort(key=lambda item: (item[3], len(item[1].regions), item[0]))

    # Every option in region r occurs product / len(r) times in the partition.
    # Count the materialization cost without evaluating any lazy builders.
    raw_kernel_count = sum(
        (p_prod // len(options)) * sum(o.kernel_count for o in options)
        for _, _, per_reg_opts, p_prod in prepared_partitions
        for options in per_reg_opts
    )
    materialized_pool_cap = max(exhaustive_limit * 2, 1024)
    truncate_large_cartesian = (
        not explore_all
        and max_candidates is None
        and raw_kernel_count > _AUTO_MATERIALIZATION_KERNEL_BUDGET
        and total_raw_combinations > materialized_pool_cap
    )

    seen_signatures: Set[Tuple[Any, ...]] = set()
    legal_candidates: List[LoweredCandidate] = []
    total_generated = 0
    rejected_count = 0
    rejected_samples: List[str] = []
    truncation_reasons: List[str] = []
    if not partitions_complete:
        truncation_reasons.append("fusible_edge_powerset_cap_exceeded")

    stopped_by_max_candidates = False
    stopped_by_cartesian_pool_cap = False

    # Prepare per-partition lazy streams and draw round-robin so every DAG fusion partition gets fair coverage!
    partition_streams: List[
        Tuple[
            int,
            _RegionPartition,
            List[List[_LazyRegionOption]],
            Dict[int, int],
            bool,
            Iterator[Tuple[int, Tuple[int, ...]]],
        ]
    ] = []
    for p_idx, part, per_reg_opts, p_prod in prepared_partitions:
        region_of_stmt: Dict[int, int] = {
            s_idx: r_idx
            for r_idx, reg in enumerate(part.regions)
            for s_idx in reg
        }
        is_fused_dag = any(len(reg) > 1 for reg in part.regions)
        radices = [len(ro) for ro in per_reg_opts]
        use_coprime = (truncate_large_cartesian or max_candidates is not None) and p_prod > exhaustive_limit
        if len(per_reg_opts) == 1 and use_coprime:
            by_tgrp: Dict[int, List[_LazyRegionOption]] = {}
            for opt_item in per_reg_opts[0]:
                by_tgrp.setdefault(opt_item.kernel_count, []).append(opt_item)
            if len(by_tgrp) > 1 or truncate_large_cartesian:
                for tgrp in sorted(by_tgrp.keys()):
                    sub_opts = [by_tgrp[tgrp]]
                    sub_prod = len(sub_opts[0])
                    sub_iter = (
                        _iter_structurally_balanced_indices(sub_opts[0])
                        if truncate_large_cartesian
                        else _iter_coprime_cartesian_indices([sub_prod], sub_prod)
                    )
                    partition_streams.append(
                        (p_idx, part, sub_opts, region_of_stmt, is_fused_dag, enumerate(sub_iter))
                    )
                continue
        if use_coprime:
            idx_iter: Iterator[Tuple[int, ...]] = _iter_coprime_cartesian_indices(radices, p_prod)
        else:
            idx_iter = itertools.product(*(range(r) for r in radices))
        partition_streams.append(
            (p_idx, part, per_reg_opts, region_of_stmt, is_fused_dag, enumerate(idx_iter))
        )

    active_streams = list(partition_streams)
    while active_streams and not (stopped_by_max_candidates or stopped_by_cartesian_pool_cap):
        next_active: List[
            Tuple[
                int,
                _RegionPartition,
                List[List[_LazyRegionOption]],
                Dict[int, int],
                bool,
                Iterator[Tuple[int, Tuple[int, ...]]],
            ]
        ] = []
        for stream_entry in active_streams:
            if stopped_by_max_candidates or stopped_by_cartesian_pool_cap:
                next_active.append(stream_entry)
                continue
            p_idx, part, per_reg_opts, region_of_stmt, is_fused_dag, enum_iter = stream_entry
            step = next(enum_iter, None)
            if step is None:
                continue
            next_active.append(stream_entry)
            combo_idx, coord_tup = step

            combo = [per_reg_opts[r_i][c_i].get() for r_i, c_i in enumerate(coord_tup)]
            plan, app_rws, sparams = _materialize_combo_plan(
                partition=part,
                part_idx=p_idx,
                combo_idx=combo_idx,
                combo=combo,
                region_of_stmt=region_of_stmt,
                analyzed=analyzed,
                let_buffers=let_buffers,
                is_fused_dag=is_fused_dag,
            )
            total_generated += 1

            sig = canonical_plan_signature(plan)
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)

            cert = verify_plan_legality(
                analyzed=analyzed,
                plan=plan,
                hw=hw,
                ctx=ctx,
                applied_rewrites=app_rws,
                rewrite_sites=sites_by_id,
            )
            if cert.is_legal:
                legal_candidates.append(
                    LoweredCandidate(
                        plan=plan,
                        canonical_signature=sig,
                        applied_rewrites=app_rws,
                        legality=cert,
                        strategy_params=sparams,
                    )
                )
                if max_candidates is not None and len(legal_candidates) >= max_candidates:
                    if total_generated < total_raw_combinations:
                        stopped_by_max_candidates = True
                elif truncate_large_cartesian and len(legal_candidates) >= materialized_pool_cap:
                    if total_generated < total_raw_combinations:
                        stopped_by_cartesian_pool_cap = True
            else:
                rejected_count += 1
                for viol in cert.violations:
                    if len(rejected_samples) < 16 and viol not in rejected_samples:
                        rejected_samples.append(viol)
        active_streams = next_active

    if stopped_by_max_candidates:
        truncation_reasons.append(f"caller_max_candidates_limit:{max_candidates}")
    if stopped_by_cartesian_pool_cap:
        truncation_reasons.append(
            f"declared_cartesian_space_exceeds_materialization_cap:"
            f"{raw_kernel_count}>{_AUTO_MATERIALIZATION_KERNEL_BUDGET} kernels, "
            f"{total_generated}/{total_raw_combinations} combinations visited"
        )

    # Sort final candidates canonically so output ordering is 100% alpha-renaming & traversal invariant
    legal_candidates.sort(key=lambda c: _canonical_tuple_sort_key(c.canonical_signature))
    reindexed_candidates: List[LoweredCandidate] = []
    for c_i, cand in enumerate(legal_candidates):
        p_orig = cand.plan
        p_clean = ProgramPlan(
            plan_id=f"plan_{c_i:04d}",
            operator_id=p_orig.operator_id,
            strategy_family=p_orig.strategy_family,
            kernels=p_orig.kernels,
            description=p_orig.description,
            metadata=p_orig.metadata,
            temporary_allocations=p_orig.temporary_allocations,
            output_producer_events=p_orig.output_producer_events,
            realization_obligations=p_orig.realization_obligations,
        )
        reindexed_candidates.append(
            LoweredCandidate(
                plan=p_clean,
                canonical_signature=cand.canonical_signature,
                applied_rewrites=cand.applied_rewrites,
                legality=cand.legality,
                strategy_params=cand.strategy_params,
            )
        )

    generator_complete = len(truncation_reasons) == 0
    leg_dig, sig_dig = _compute_enumeration_digests(reindexed_candidates)
    enum_cert = EnumerationCertificate(
        grammar_version=GRAMMAR_VERSION,
        generator_complete=generator_complete,
        truncation_reasons=tuple(truncation_reasons),
        exact_legal_count=(len(reindexed_candidates) if generator_complete else None),
        legal_count_lower_bound=len(reindexed_candidates),
        legality_proof_digest=leg_dig,
        canonical_equivalence_digest=sig_dig,
    )

    return LoweringResult(
        grammar_version=GRAMMAR_VERSION,
        operator_spec=op_spec,
        candidates=tuple(reindexed_candidates),
        local_rewrites_by_site=rewrites_by_site,
        total_generated_before_dedup=total_generated,
        total_unique_legal=len(reindexed_candidates),
        total_rejected_illegal=rejected_count,
        rejected_reasons_sample=tuple(rejected_samples),
        rewrite_sites_by_id=sites_by_id,
        enumeration_certificate=enum_cert,
    )


__all__ = [
    "GRAMMAR_VERSION",
    "MatrixModeCapability",
    "ExtractedHardwareCapabilities",
    "ReductionResult",
    "EnumerationCertificate",
    "LoweredCandidate",
    "LoweringResult",
    "extract_hardware_capabilities",
    "workload_to_operator_spec",
    "extract_rewrite_sites",
    "canonical_plan_signature",
    "lower_workload_to_plans",
]
