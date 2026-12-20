"""Strict physical lower-bound certificates and separated empirical references."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from gpu_perf_sim.op_sim.memory import (
    build_initial_warm_l2_budget,
    validate_warm_cache_protocol,
)
from gpu_perf_sim.op_sim.profile import (
    CompiledProfile,
    CurvePayload,
    EvidenceValue,
    HardwareProfile,
    ensure_compiled_profile,
)
from gpu_perf_sim.op_sim.specs import (
    BoundCertificate,
    BoundTerm,
    ExecutionContext,
    L2ResidentRegion,
    OperatorSpec,
)


@dataclass(frozen=True)
class LowerBoundCertificate:
    """Legacy compact lower-bound summary retained for compatibility."""

    lower_bound_us: float
    dominant_resource: str
    component_bounds_us: Mapping[str, float]


_COLD_CACHE_PROTOCOLS: Tuple[str, ...] = (
    "rotate_all",
    "cold",
    "cold_uncached",
    "cold_ring",
)

_STRICT_CERTIFIABLE_FLOPS_BASES: Tuple[str, ...] = (
    "declared_operator_spec",
    "analyzed_exact_contractions",
    "dense_contraction_2mnk",
)

_VECTOR_FP_OP_KEYS: frozenset[str] = frozenset(
    {"add", "sub", "mul", "fma", "div", "max_min", "neg_abs"}
)
_SFU_OP_KEYS: frozenset[str] = frozenset(
    {"exp", "log", "sqrt", "rsqrt", "tanh", "sin", "cos", "trig", "rcp"}
)
_INT_UNPACK_OP_KEYS: frozenset[str] = frozenset({"bit_extract", "sign_extend"})
_INT_ARITH_OP_KEYS: frozenset[str] = frozenset(
    {"int_alu", "int_add", "value_to_index", "index_to_value", "cmp"}
)
_INT_MUL_OP_KEYS: frozenset[str] = frozenset({"int_mul"})
_CONVERSION_OP_KEYS: frozenset[str] = frozenset({"cast"})
# Schedule-dependent `index_alu` belongs in physical lowering, and `cast` belongs in `conversion_ops`.
_INT_ALU_OP_KEYS: frozenset[str] = (
    _INT_UNPACK_OP_KEYS | _INT_ARITH_OP_KEYS | _INT_MUL_OP_KEYS
)

_CANONICAL_DTYPE_ALIASES: Dict[str, str] = {
    "fp16": "fp16",
    "f16": "fp16",
    "fp16x2": "fp16",
    "f16x2": "fp16",
    "half": "fp16",
    "bf16": "bf16",
    "bf16x2": "bf16",
    "bfloat16": "bf16",
    "fp32": "fp32",
    "f32": "fp32",
    "float32": "fp32",
    "tf32": "tf32",
    "fp64": "fp64",
    "f64": "fp64",
    "float64": "fp64",
    "int8": "int8",
    "i8": "int8",
    "s8": "int8",
    "uint8": "uint8",
    "u8": "uint8",
    "int4": "int4",
    "i4": "int4",
    "uint4": "uint4",
    "u4": "uint4",
    "nf4": "nf4",
    "int16": "int16",
    "i16": "int16",
    "uint16": "uint16",
    "u16": "uint16",
    "int32": "int32",
    "i32": "int32",
    "uint32": "uint32",
    "u32": "uint32",
    "int64": "int64",
    "i64": "int64",
    "uint64": "uint64",
    "u64": "uint64",
    "fp8": "fp8",
    "f8": "fp8",
    "fp8_e4m3": "fp8",
    "fp8_e5m2": "fp8",
}


def canonicalize_dtype(raw: str) -> Optional[str]:
    """Normalize a dtype token to its canonical family without substring collisions."""
    s = raw.strip().lower()
    if not s:
        return None
    return _CANONICAL_DTYPE_ALIASES.get(s)


def extract_canonical_dtypes_from_label(raw: str) -> Set[str]:
    """Extract canonical dtypes from an explicit dtype field or underscore-delimited mode key."""
    s = raw.strip().lower()
    if not s:
        return set()
    whole = _CANONICAL_DTYPE_ALIASES.get(s)
    if whole is not None:
        return {whole}
    out: Set[str] = set()
    for tok in s.split("_"):
        canon = _CANONICAL_DTYPE_ALIASES.get(tok)
        if canon is not None:
            out.add(canon)
    return out


def _dedup_eids(items: Sequence[str]) -> Tuple[str, ...]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return tuple(out)


def _is_pos_finite(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
        and float(val) > 0.0
    )


def _extract_curve_rows(val: Any) -> Tuple[Mapping[str, Any], ...]:
    if isinstance(val, CurvePayload):
        return tuple(r for r in val.rows if isinstance(r, Mapping))
    if isinstance(val, Mapping):
        if "rows" in val and isinstance(val["rows"], (list, tuple)):
            return tuple(r for r in val["rows"] if isinstance(r, Mapping))
        sub = val.get("curve")
        if isinstance(sub, CurvePayload):
            return tuple(r for r in sub.rows if isinstance(r, Mapping))
        if isinstance(sub, Mapping) and "rows" in sub:
            return tuple(r for r in sub["rows"] if isinstance(r, Mapping))
    return ()


def _is_matrix_eligible(
    op: OperatorSpec,
    analyzed: Optional[Any] = None,
) -> bool:
    """Return True iff the workload contains bilinear contractions eligible for matrix pipes."""
    if analyzed is not None:
        return bool(getattr(analyzed, "contractions", ()))
    p = op.params
    return bool(
        op.family in ("contraction", "recurrent")
        or p.get("has_bilinear_contraction")
        or p.get("matrix_eligible")
        or all(k in p for k in ("M", "N", "K"))
    )


def _verify_structural_warm_l2_proof(
    warm_by_phys: Mapping[str, int],
    alias_to_phys: Mapping[str, str],
    op: OperatorSpec,
    l2_capacity_bytes: Optional[int],
    warm_resident_regions: Optional[Sequence[L2ResidentRegion]],
) -> bool:
    """Verify structural address-level `L2ResidentRegion` coverage for incoming warm L2 inputs.

    Never reads caller-controlled `op.params` booleans. Anonymous byte counts in
    `ExecutionContext.input_l2_warm_bytes` always fail strict cold-read certification unless
    accompanied by verified `L2ResidentRegion` byte-interval proofs within `[0, logical_bytes]`.
    """
    if not warm_by_phys:
        return True
    if not warm_resident_regions:
        return False
    if not all(isinstance(r, L2ResidentRegion) for r in warm_resident_regions):
        return False

    cap_by_phys: Dict[str, int] = {}
    for t_in in op.inputs:
        pid = alias_to_phys.get(t_in.name, t_in.name)
        cap_by_phys[pid] = max(cap_by_phys.get(pid, 0), int(t_in.logical_bytes))

    intervals_by_phys: Dict[str, List[Tuple[int, int]]] = {}
    total_resident = 0
    for reg in warm_resident_regions:
        if reg.survival_status != "certified_surviving":
            continue
        desc = reg.region_desc
        if not isinstance(desc, Mapping):
            return False
        s_raw = desc.get("start_byte")
        e_raw = desc.get("end_byte")
        if (
            not isinstance(s_raw, int)
            or isinstance(s_raw, bool)
            or not isinstance(e_raw, int)
            or isinstance(e_raw, bool)
        ):
            return False
        if s_raw < 0 or e_raw <= s_raw:
            return False
        if (e_raw - s_raw) != int(reg.resident_bytes):
            return False
        pid = alias_to_phys.get(reg.allocation_id, reg.allocation_id)
        max_logical = cap_by_phys.get(pid)
        if max_logical is None or e_raw > max_logical:
            return False
        intervals_by_phys.setdefault(pid, []).append((s_raw, e_raw))
        total_resident += int(reg.resident_bytes)

    if l2_capacity_bytes is not None and l2_capacity_bytes > 0 and total_resident > int(l2_capacity_bytes):
        return False

    for pid_w, req_warm in warm_by_phys.items():
        if req_warm <= 0:
            continue
        ivs = sorted(intervals_by_phys.get(pid_w, []))
        if not ivs:
            return False
        merged: List[Tuple[int, int]] = [ivs[0]]
        for lo, hi in ivs[1:]:
            p_lo, p_hi = merged[-1]
            if lo <= p_hi:
                merged[-1] = (p_lo, max(p_hi, hi))
            else:
                merged.append((lo, hi))
        covered = sum(hi - lo for lo, hi in merged)
        if covered < int(req_warm):
            return False

    return True


def _has_unconstrained_index_lookup(op: OperatorSpec) -> bool:
    """Detect unconstrained indirect index lookup structurally from tensor dtypes and algebraic parameters."""
    p = op.params
    if (
        bool(p.get("has_unconstrained_index_lookup"))
        or "bag_length" in p
        or "nominal_gather_read_bytes" in p
    ):
        return bool(op.inputs)
    if len(op.inputs) >= 2:
        index_dtypes = {"int16", "uint16", "int32", "uint32", "int64", "uint64"}
        has_idx = any(canonicalize_dtype(t.dtype) in index_dtypes for t in op.inputs)
        has_table = any(canonicalize_dtype(t.dtype) not in index_dtypes for t in op.inputs)
        return has_idx and has_table
    return False


def derive_compulsory_work(
    op: OperatorSpec,
    ctx: Optional[ExecutionContext] = None,
    *,
    analyzed: Optional[Any] = None,
    l2_capacity_bytes: Optional[int] = None,
    warm_resident_regions: Optional[Sequence[L2ResidentRegion]] = None,
) -> Dict[str, Any]:
    """Derive compulsory work decomposed by physical resource class, cold input bytes, and output bytes.

    Excludes optional intermediate materialization, tile padding, speculative spill traffic,
    guessed cache-miss multipliers, and empirical gather amplification. When `ctx` carries
    `input_l2_warm_bytes`, reduces compulsory cold HBM read bytes by the maximum possible
    warm overlap `min(w, d)` and invalidates strict cold-read certification unless verified
    structural `L2ResidentRegion` address-level proof is supplied.
    """
    if not isinstance(op, OperatorSpec):
        raise TypeError("op must be an OperatorSpec")
    if ctx is not None:
        if not isinstance(ctx, ExecutionContext):
            raise TypeError("ctx must be an ExecutionContext or None")
        validate_warm_cache_protocol(ctx)

    assumptions: List[str] = []

    # 1. Compulsory work separated strictly by physical resource class
    used_analyzed_flops = False
    comp_flops = 0
    flops_basis = "minimal_output_element_floor"
    matrix_flops_ref = 0
    matrix_flops_lb = 0
    vector_fp_flops = 0
    sfu_ops = 0
    int_unpack_ops = 0
    int_arith_ops = 0
    int_mul_ops = 0
    int_alu_ops = 0
    conversion_ops = 0
    conversion_ops_by_pair: Dict[Tuple[str, str], int] = {}
    vector_fp_flops_by_dtype: Dict[str, int] = {}
    sfu_ops_by_kind: Dict[str, int] = {}

    if analyzed is not None:
        contractions = tuple(getattr(analyzed, "contractions", ()) or ())
        total_ops = getattr(analyzed, "total_logical_op_counts", None)
        if contractions or (isinstance(total_ops, Mapping) and total_ops):
            used_analyzed_flops = True
            ops_map: Mapping[str, Any] = total_ops if isinstance(total_ops, Mapping) else {}

            if contractions:
                matrix_flops_lb = sum(
                    2 * int(c.active_macs.lower_bound)
                    for c in contractions
                    if getattr(c, "active_macs", None) is not None
                )
                matrix_flops_ref = sum(
                    int(round(2.0 * float(c.active_macs.estimate)))
                    for c in contractions
                    if getattr(c, "active_macs", None) is not None
                )

            # Replace per-MAC unhoisted contraction operand op counts with minimum projected domain
            # `|pi_{freeAxes(e)}(D_active)|` hoisted counts (`ContractionInfo.hoisted_decode_op_counts`).
            has_hoist_metadata = any(
                bool(getattr(c, "unhoisted_operand_op_counts", None))
                or bool(getattr(c, "hoisted_decode_op_counts", None))
                for c in contractions
            )

            def _compulsory_op_count(op_key: str) -> float:
                raw_v = float(ops_map.get(op_key, 0.0))
                if not contractions:
                    return max(0.0, raw_v)
                if has_hoist_metadata:
                    unhoisted_v = sum(
                        float((getattr(c, "unhoisted_operand_op_counts", None) or {}).get(op_key, 0.0))
                        for c in contractions
                    )
                    hoisted_v = sum(
                        float((getattr(c, "hoisted_decode_op_counts", None) or {}).get(op_key, 0))
                        for c in contractions
                    )
                    return max(0.0, raw_v - unhoisted_v) + max(0.0, hoisted_v)
                if op_key == "cast":
                    widen = 0.0
                    for c in contractions:
                        mul_dt = getattr(c, "mul_dtype", None)
                        acc_dt = getattr(c, "acc_dtype", None)
                        c_macs = getattr(c, "active_macs", None)
                        if (
                            mul_dt is not None
                            and acc_dt is not None
                            and c_macs is not None
                            and mul_dt != acc_dt
                            and getattr(mul_dt, "is_floating", False)
                            and getattr(acc_dt, "is_floating", False)
                        ):
                            widen += 2.0 * float(c_macs.estimate)
                    return max(0.0, raw_v - widen)
                return max(0.0, raw_v)

            vector_fp_flops = max(
                0,
                int(round(sum(_compulsory_op_count(k) for k in _VECTOR_FP_OP_KEYS))),
            )
            for k_sfu in _SFU_OP_KEYS:
                v_sfu = max(0, int(round(_compulsory_op_count(k_sfu))))
                if v_sfu > 0:
                    sfu_ops_by_kind[k_sfu] = v_sfu
            sfu_ops = sum(sfu_ops_by_kind.values())

            int_unpack_ops = max(
                0,
                int(round(sum(_compulsory_op_count(k) for k in _INT_UNPACK_OP_KEYS))),
            )
            int_arith_ops = max(
                0,
                int(round(sum(_compulsory_op_count(k) for k in _INT_ARITH_OP_KEYS))),
            )
            int_mul_ops = max(
                0,
                int(round(sum(_compulsory_op_count(k) for k in _INT_MUL_OP_KEYS))),
            )
            int_alu_ops = int_unpack_ops + int_arith_ops + int_mul_ops

            conversion_ops = max(
                0,
                int(round(sum(_compulsory_op_count(k) for k in _CONVERSION_OP_KEYS))),
            )
            raw_cvt_map = getattr(analyzed, "compulsory_conversion_op_counts", None)
            if isinstance(raw_cvt_map, Mapping) and raw_cvt_map:
                for pair_k, cnt_v in raw_cvt_map.items():
                    if isinstance(pair_k, tuple) and len(pair_k) == 2 and int(cnt_v) > 0:
                        s_c = canonicalize_dtype(str(pair_k[0])) or str(pair_k[0]).strip().lower()
                        d_c = canonicalize_dtype(str(pair_k[1])) or str(pair_k[1]).strip().lower()
                        if s_c != d_c:
                            conversion_ops_by_pair[(s_c, d_c)] = (
                                conversion_ops_by_pair.get((s_c, d_c), 0) + int(cnt_v)
                            )
                if conversion_ops_by_pair:
                    conversion_ops = sum(conversion_ops_by_pair.values())
            elif conversion_ops > 0:
                conversion_ops_by_pair[("unknown", "unknown")] = conversion_ops

            raw_vfp_map = getattr(analyzed, "compulsory_vector_fp_flops_by_dtype", None)
            if isinstance(raw_vfp_map, Mapping) and raw_vfp_map:
                for dt_k, cnt_v in raw_vfp_map.items():
                    if int(cnt_v) > 0:
                        dt_c = canonicalize_dtype(str(dt_k)) or str(dt_k).strip().lower()
                        vector_fp_flops_by_dtype[dt_c] = (
                            vector_fp_flops_by_dtype.get(dt_c, 0) + int(cnt_v)
                        )

            if contractions:
                all_c_exact = all(
                    getattr(c, "active_macs", None) is not None and c.active_macs.proof == "exact"
                    for c in contractions
                )
                comp_flops = matrix_flops_lb
                flops_basis = (
                    "analyzed_exact_contractions"
                    if (all_c_exact and matrix_flops_lb > 0)
                    else "minimal_output_element_floor"
                )
            else:
                comp_flops = vector_fp_flops + sfu_ops
                # Never mark AST-level non-contraction op sums as strict-certifiable lower bounds
                flops_basis = "analyzed_non_contraction_fp_ops"

            assumptions.append(
                f"compute_work: decomposed AnalyzedWorkload into matrix_flops={matrix_flops_ref}, "
                f"vector_fp_flops={vector_fp_flops}, sfu_ops={sfu_ops}, int_alu_ops={int_alu_ops} "
                f"(unpack={int_unpack_ops}, arith={int_arith_ops}, mul={int_mul_ops}), "
                f"conversion_ops={conversion_ops} (compulsory_flops={comp_flops}, basis={flops_basis})"
            )

    if not used_analyzed_flops:
        if op.compulsory_flops is not None:
            comp_flops = int(op.compulsory_flops)
            flops_basis = "declared_operator_spec"
            assumptions.append(
                f"compute_work: using declared compulsory_flops={comp_flops} for family={op.family!r} "
                "(conventional algebraic algorithm class; excludes fast-matrix algebraic transforms)"
            )
        else:
            p = op.params
            if (
                op.family == "contraction" or bool(p.get("has_bilinear_contraction"))
            ) and all(k in p for k in ("M", "N", "K")):
                comp_flops = 2 * int(p["M"]) * int(p["N"]) * int(p["K"])
                flops_basis = "dense_contraction_2mnk"
                assumptions.append("compute_work: conventional 2*M*N*K dense bilinear contraction class")
            else:
                out_elems = sum(t.num_elements for t in op.outputs)
                comp_flops = max(0, out_elems)
                flops_basis = "minimal_output_element_floor"
                assumptions.append("compute_work: conservative 1-op per mandatory output element floor")

        if _is_matrix_eligible(op, analyzed=None):
            matrix_flops_ref = comp_flops
            matrix_flops_lb = comp_flops
        else:
            vector_fp_flops = comp_flops

    work_by_resource_class: Dict[str, int] = {
        "matrix_flops": matrix_flops_ref,
        "vector_fp_flops": vector_fp_flops,
        "sfu_ops": sfu_ops,
        "int_alu_ops": int_alu_ops,
        "int_unpack_ops": int_unpack_ops,
        "int_arith_ops": int_arith_ops,
        "int_mul_ops": int_mul_ops,
        "conversion_ops": conversion_ops,
    }

    # 2. Compulsory distinct input bytes before incoming warm-L2 adjustment
    has_nonempty_outputs = bool(op.outputs) and all(t.num_elements > 0 for t in op.outputs)
    if analyzed is not None and getattr(analyzed, "compulsory_read_bytes", None) is not None:
        comp_read_bytes = max(0, int(math.ceil(float(analyzed.compulsory_read_bytes))))
        read_basis = "analyzed_workload_accesses"
        stmts_a = tuple(getattr(analyzed, "statements", ()) or ())
        read_accs = [
            acc
            for sa in stmts_a
            if not getattr(sa, "is_collective", False)
            for acc in (getattr(sa, "accesses", ()) or ())
            if getattr(acc, "role", "") in ("read", "indirect_table", "update")
        ]
        comp_read_exact = bool(getattr(analyzed, "compulsory_read_exact", True))
        read_strict_certified = (
            comp_read_exact
            and bool(read_accs)
            and all(
                bool(getattr(acc, "is_compulsory", True))
                and getattr(getattr(acc, "cardinality", None), "proof", "") == "exact"
                for acc in read_accs
            )
        )
        if not comp_read_exact:
            assumptions.append(
                "memory_read: multiple/conditional accesses lack an exact union or disjointness proof; "
                "compulsory_read_bytes uses a conservative lower bound and read_strict_certified is False."
            )
    elif op.compulsory_read_bytes is not None:
        comp_read_bytes = int(op.compulsory_read_bytes)
        read_basis = "declared_operator_spec"
        read_strict_certified = True
    elif _has_unconstrained_index_lookup(op) and op.inputs:
        # Without index-distribution constraints, all indices could reference 1 distinct table row
        largest_in = max(op.inputs, key=lambda t: t.logical_bytes)
        other_bytes = sum(t.logical_bytes for t in op.inputs if t.name != largest_in.name)
        one_row_bytes = (
            int(round(largest_in.shape[-1] * largest_in.element_bytes))
            if len(largest_in.shape) >= 2
            else min(largest_in.logical_bytes, int(math.ceil(largest_in.element_bytes)))
        )
        comp_read_bytes = other_bytes + one_row_bytes
        read_basis = "unconstrained_index_single_row_floor"
        read_strict_certified = has_nonempty_outputs
        assumptions.append("memory_read: unconstrained gather indices require >= 1 distinct table row")
    else:
        comp_read_bytes = sum(t.logical_bytes for t in op.inputs)
        read_basis = "distinct_logical_inputs"
        explicit_active_proof = bool(op.params.get("all_inputs_strictly_active") is True)
        if explicit_active_proof:
            read_strict_certified = True
        elif op.family == "contraction" and has_nonempty_outputs:
            read_strict_certified = True
        else:
            # Inactive segmented/conditional slices or unverified generic input usage
            # cannot certify sum(all input tensor bytes) without explicit compulsory_read_bytes.
            read_strict_certified = False

    # 2b. Couple `ExecutionContext.input_l2_warm_bytes` conservative cold-read reduction
    unadjusted_comp_read_bytes = comp_read_bytes
    warm_overlap_bytes = 0
    warm_certification_status = "not_applicable"
    if (
        ctx is not None
        and isinstance(ctx.input_l2_warm_bytes, Mapping)
        and sum(int(v) for v in ctx.input_l2_warm_bytes.values()) > 0
    ):
        warm_by_phys, alias_to_phys, alloc_caps = build_initial_warm_l2_budget(
            ctx,
            op=op,
            l2_capacity_bytes=l2_capacity_bytes,
        )
        distinct_cap_by_phys: Dict[str, int] = {}
        for t_in in op.inputs:
            pid = alias_to_phys.get(t_in.name, t_in.name)
            distinct_cap_by_phys[pid] = max(distinct_cap_by_phys.get(pid, 0), t_in.logical_bytes)
        for pid_w in warm_by_phys:
            if pid_w not in distinct_cap_by_phys:
                distinct_cap_by_phys[pid_w] = int(alloc_caps.get(pid_w, unadjusted_comp_read_bytes))

        sum_max_overlap = 0
        for pid_w, w_bytes in warm_by_phys.items():
            d_bytes = min(unadjusted_comp_read_bytes, max(0, int(distinct_cap_by_phys.get(pid_w, unadjusted_comp_read_bytes))))
            sum_max_overlap += min(int(w_bytes), d_bytes)
        if l2_capacity_bytes is not None and l2_capacity_bytes > 0:
            sum_max_overlap = min(sum_max_overlap, int(l2_capacity_bytes))
        warm_overlap_bytes = min(unadjusted_comp_read_bytes, max(0, sum_max_overlap))
        comp_read_bytes = max(0, unadjusted_comp_read_bytes - warm_overlap_bytes)

        eff_warm_regions = warm_resident_regions
        if eff_warm_regions is None and ctx is not None:
            cand_regs = getattr(ctx, "input_l2_resident_regions", None)
            if isinstance(cand_regs, (tuple, list)):
                eff_warm_regions = cand_regs

        has_exact_warm_proof = _verify_structural_warm_l2_proof(
            warm_by_phys=warm_by_phys,
            alias_to_phys=alias_to_phys,
            op=op,
            l2_capacity_bytes=l2_capacity_bytes,
            warm_resident_regions=eff_warm_regions,
        )
        if not has_exact_warm_proof:
            read_strict_certified = False
            warm_certification_status = "adjusted_invalidated_without_exact_address_proof"
            assumptions.append(
                f"memory_read: compulsory cold HBM read bytes reduced by maximum warm overlap "
                f"{warm_overlap_bytes}B (from {unadjusted_comp_read_bytes}B to {comp_read_bytes}B); "
                "strict cold-read certification adjusted/invalidated because input_l2_warm_bytes "
                "lacks verified structural L2ResidentRegion address proof."
            )
        else:
            warm_certification_status = "adjusted_with_exact_address_proof"
            assumptions.append(
                f"memory_read: compulsory cold HBM read bytes reduced by structurally certified warm overlap "
                f"{warm_overlap_bytes}B (from {unadjusted_comp_read_bytes}B to {comp_read_bytes}B)."
            )

    # 3. Mandatory observable output bytes
    if analyzed is not None and getattr(analyzed, "compulsory_write_bytes", None) is not None:
        comp_write_bytes = max(0, int(math.ceil(float(analyzed.compulsory_write_bytes))))
        write_basis = "analyzed_workload_outputs"
    elif op.compulsory_write_bytes is not None:
        comp_write_bytes = int(op.compulsory_write_bytes)
        write_basis = "declared_operator_spec"
    else:
        comp_write_bytes = sum(t.logical_bytes for t in op.outputs)
        write_basis = "mandatory_logical_outputs"

    total_logical_footprint = sum(t.logical_bytes for t in op.tensors)
    return {
        "compulsory_flops": comp_flops,
        "matrix_flops": matrix_flops_ref,
        "matrix_flops_lower_bound": matrix_flops_lb,
        "vector_fp_flops": vector_fp_flops,
        "vector_fp_flops_by_dtype": vector_fp_flops_by_dtype,
        "sfu_ops": sfu_ops,
        "sfu_ops_by_kind": sfu_ops_by_kind,
        "int_alu_ops": int_alu_ops,
        "int_unpack_ops": int_unpack_ops,
        "int_arith_ops": int_arith_ops,
        "int_mul_ops": int_mul_ops,
        "conversion_ops": conversion_ops,
        "conversion_ops_by_pair": conversion_ops_by_pair,
        "work_by_resource_class": work_by_resource_class,
        "flops_basis": flops_basis,
        "flops_strict_certified": bool(flops_basis in _STRICT_CERTIFIABLE_FLOPS_BASES),
        "compulsory_read_bytes": comp_read_bytes,
        "unadjusted_compulsory_read_bytes": unadjusted_comp_read_bytes,
        "warm_read_overlap_bytes": warm_overlap_bytes,
        "warm_certification_status": warm_certification_status,
        "read_basis": read_basis,
        "read_strict_certified": bool(read_strict_certified),
        "compulsory_write_bytes": comp_write_bytes,
        "write_basis": write_basis,
        "total_logical_footprint_bytes": total_logical_footprint,
        "assumptions": tuple(assumptions),
    }


def _extract_nominal_or_calibrated_ghz(hw: HardwareProfile, require_documented: bool) -> Optional[float]:
    ev_tb = hw.core.get("timebase")
    if ev_tb is None or ev_tb.support != "supported":
        return None
    if require_documented and ev_tb.status != "documented":
        return None
    val = ev_tb.value
    if require_documented:
        if isinstance(val, Mapping):
            for k, s in (
                ("certified_max_clock_ghz", 1.0),
                ("documented_max_clock_ghz", 1.0),
            ):
                if _is_pos_finite(val.get(k)):
                    return float(val[k]) * s
        return None
    unit_low = ev_tb.unit.strip().lower()
    scale = {"ghz": 1.0, "mhz": 1e-3, "khz": 1e-6, "hz": 1e-9}.get(unit_low, 1e-6)
    if _is_pos_finite(val):
        return float(val) * scale
    if isinstance(val, Mapping):
        for k, s in (
            ("measured_clock64_event_ghz", 1.0),
            ("measured_clock64_event_khz", 1e-6),
            ("measured_clock64_wall_khz", 1e-6),
            ("reported_shader_clock_khz", 1e-6),
        ):
            if _is_pos_finite(val.get(k)):
                return float(val[k]) * s
    return None


def _entry_tflops(entry: Mapping[str, Any], cu_count: int, clock_ghz: Optional[float], *, strict_doc: bool) -> Optional[float]:
    if str(entry.get("support", "supported")) != "supported":
        return None
    if strict_doc and str(entry.get("status", "")) != "documented":
        return None
    if strict_doc:
        for cert_k in ("certified_max_tflops", "documented_max_tflops"):
            if _is_pos_finite(entry.get(cert_k)):
                return float(entry[cert_k])
        for rate_k in ("certified_ops_per_cycle_per_cu", "documented_ops_per_cycle_per_cu"):
            if _is_pos_finite(entry.get(rate_k)) and clock_ghz is not None and clock_ghz > 0.0:
                return (float(entry[rate_k]) * float(cu_count) * clock_ghz) / 1000.0
        return None
    if _is_pos_finite(entry.get("sustained_tflops_or_tops")):
        return float(entry["sustained_tflops_or_tops"])
    for rate_k in ("math_ops_per_cycle_per_cu", "ops_per_cycle_per_cu"):
        if _is_pos_finite(entry.get(rate_k)) and clock_ghz is not None and clock_ghz > 0.0:
            return (float(entry[rate_k]) * float(cu_count) * clock_ghz) / 1000.0
    return None


def _extract_strict_compute_ceiling_tflops(
    op: OperatorSpec,
    hw: HardwareProfile,
) -> Tuple[Optional[float], Tuple[str, ...], str]:
    """Return `(certified_upper_tflops, evidence_ids, explanation)`.

    Requires `status == 'documented'` across every admissible execution pipeline so no
    legal single-pipe or co-issued implementation can exceed the certified denominator.
    """
    cu_count = hw.compute_unit_count or 0
    if cu_count <= 0:
        return None, (), "Omitted from strict certificate: invalid compute_unit_count."

    ev_ir = hw.core.get("instruction_rate")
    ev_mm = hw.core.get("matrix_modes")
    eids: List[str] = []
    if ev_ir is not None:
        eids.extend(ev_ir.evidence_ids)
    if ev_mm is not None:
        eids.extend(ev_mm.evidence_ids)

    if ev_ir is None or ev_ir.support != "supported" or not isinstance(ev_ir.value, Mapping):
        return None, _dedup_eids(eids), "Omitted from strict certificate: instruction_rate unavailable."
    if ev_ir.status != "documented":
        return (
            None,
            _dedup_eids(eids),
            f"Omitted from strict certificate: instruction_rate has status={ev_ir.status!r} "
            "(measured empirical sustained throughput cannot certify an architectural upper bound).",
        )

    has_complete_route_coverage = (
        ev_ir.value.get("certified_complete_admissible_route_coverage") is True
        or ev_ir.value.get("certified_complete_route_coverage") is True
    )
    if not has_complete_route_coverage:
        return (
            None,
            _dedup_eids(eids),
            "Omitted from strict certificate: instruction_rate lacks explicit "
            "certified_complete_admissible_route_coverage=True attestation across all legal pipelines.",
        )

    # Check whether any supported matrix mode exists; if so, matrix_modes must ALSO be documented
    mm_has_supported = False
    if ev_mm is not None and ev_mm.support == "supported" and isinstance(ev_mm.value, Mapping):
        for mv in ev_mm.value.values():
            if isinstance(mv, Mapping) and str(mv.get("support", "supported")) == "supported":
                mm_has_supported = True
                break

    if mm_has_supported and (ev_mm is None or ev_mm.status != "documented"):
        mm_st = ev_mm.status if ev_mm is not None else "unknown"
        return (
            None,
            _dedup_eids(eids),
            f"Omitted from strict certificate: matrix_modes has status={mm_st!r} "
            "(all admissible execution routes must have documented upper bounds).",
        )

    doc_clock = _extract_nominal_or_calibrated_ghz(hw, require_documented=True)
    comp_dt = op.numerical_contract.compute_dtype
    acc_dt = op.numerical_contract.accum_dtype
    comp_canon = canonicalize_dtype(comp_dt) or comp_dt
    acc_canon = canonicalize_dtype(acc_dt) or acc_dt
    allowed_dtypes: Set[str] = {comp_canon, acc_canon}
    if op.numerical_contract.allow_tf32 and comp_canon == "fp32":
        allowed_dtypes.add("tf32")

    # Conservative upper bound across concurrent execution categories:
    # max(vector/SIMT admissible) + max(SFU admissible) + max(matrix admissible)
    max_by_cat: Dict[str, float] = {}
    for k_name, rec in ev_ir.value.items():
        if not isinstance(rec, Mapping) or str(rec.get("support", "supported")) != "supported":
            continue
        rec_dt_raw = str(rec.get("dtype", "")).strip()
        rec_dtypes = (
            extract_canonical_dtypes_from_label(rec_dt_raw)
            if rec_dt_raw
            else extract_canonical_dtypes_from_label(str(k_name))
        )
        cat = str(rec.get("category", "vector_fp")).lower()
        matches_dt = bool(rec_dtypes) and rec_dtypes.issubset(allowed_dtypes)
        if matches_dt or cat == "sfu":
            tflops = _entry_tflops(rec, cu_count, doc_clock, strict_doc=True)
            if tflops is None:
                return (
                    None,
                    _dedup_eids(eids),
                    f"Omitted from strict certificate: supported instruction mode {k_name!r} lacks documented upper bound.",
                )
            max_by_cat[cat] = max(max_by_cat.get(cat, 0.0), tflops)
            eids.extend(rec.get("evidence_ids") or ())

    if mm_has_supported and ev_mm is not None and isinstance(ev_mm.value, Mapping):
        max_mma = 0.0
        for m_name, m_rec in ev_mm.value.items():
            if not isinstance(m_rec, Mapping) or str(m_rec.get("support", "supported")) != "supported":
                continue
            in_dt_raw = str(m_rec.get("input_dtype", "")).strip()
            if in_dt_raw:
                in_canon = canonicalize_dtype(in_dt_raw)
                m_dtypes = {in_canon} if in_canon is not None else set()
            else:
                m_dtypes = extract_canonical_dtypes_from_label(str(m_name))
            if bool(m_dtypes) and m_dtypes.issubset(allowed_dtypes):
                m_tflops = _entry_tflops(m_rec, cu_count, doc_clock, strict_doc=True)
                if m_tflops is None:
                    return (
                        None,
                        _dedup_eids(eids),
                        f"Omitted from strict certificate: matrix mode {m_name!r} lacks documented upper bound.",
                    )
                max_mma = max(max_mma, m_tflops)
                eids.extend(m_rec.get("evidence_ids") or ())
        if max_mma > 0.0:
            max_by_cat["matrix"] = max_mma

    total_upper_tflops = sum(max_by_cat.values())
    if total_upper_tflops <= 0.0:
        return (
            None,
            _dedup_eids(eids),
            "Omitted from strict certificate: no documented compute capacity matched operator numerical contract.",
        )

    return (
        total_upper_tflops,
        _dedup_eids(eids),
        "Certified from documented architectural compute upper-bound envelope across all admissible pipelines.",
    )


def _extract_strict_hbm_ceiling_gbps(
    hw: HardwareProfile,
    ctx: ExecutionContext,
    compulsory_read_bytes: int,
    compulsory_write_bytes: int,
) -> Tuple[Optional[float], int, Tuple[str, ...], str]:
    """Return `(certified_max_gbps, certified_hbm_bytes, evidence_ids, explanation)`."""
    ev_sb = hw.core.get("stream_bandwidth")
    eids: List[str] = list(ev_sb.evidence_ids) if ev_sb is not None else []
    if ev_sb is None or ev_sb.support != "supported" or ev_sb.value is None:
        return None, 0, _dedup_eids(eids), "Omitted from strict certificate: stream_bandwidth unavailable."

    if ev_sb.status != "documented":
        return (
            None,
            0,
            _dedup_eids(eids),
            f"Omitted from strict certificate: stream_bandwidth has status={ev_sb.status!r} "
            "(empirical sustained stream bandwidth is not an independently proven physical interface ceiling).",
        )

    sval = ev_sb.value
    if not isinstance(sval, Mapping):
        return (
            None,
            0,
            _dedup_eids(eids),
            "Omitted from strict certificate: stream_bandwidth value is not a mapping.",
        )

    cand_rates: List[float] = []
    for rk in ("certified_max_gbps", "documented_max_gbps"):
        if _is_pos_finite(sval.get(rk)):
            cand_rates.append(float(sval[rk]))

    if not cand_rates:
        return (
            None,
            0,
            _dedup_eids(eids),
            "Omitted from strict certificate: stream_bandwidth lacks explicit certified_max_gbps or documented_max_gbps.",
        )

    proto_low = ctx.cache_protocol.strip().lower()
    is_cold = proto_low in _COLD_CACHE_PROTOCOLS
    explicit_dram_write = any(
        tok in proto_low for tok in ("write_through", "dram_observable", "dram_persistent")
    )

    certified_cache_cap: Optional[int] = None
    ev_cache = hw.core.get("cache_transition_curve")
    if (
        ev_cache is not None
        and ev_cache.support == "supported"
        and ev_cache.status == "documented"
        and isinstance(ev_cache.value, Mapping)
    ):
        raw_cap = ev_cache.value.get("certified_max_onchip_cache_bytes")
        if isinstance(raw_cap, int) and not isinstance(raw_cap, bool) and raw_cap >= 0:
            certified_cache_cap = raw_cap
            eids.extend(ev_cache.evidence_ids)

    forced_candidates: List[int] = []
    if is_cold and (sval.get("certified_cold_hbm_protocol_proof") is True):
        forced_candidates.append(compulsory_read_bytes + compulsory_write_bytes)

    if certified_cache_cap is not None and compulsory_read_bytes > certified_cache_cap:
        overflow_bytes = compulsory_read_bytes - certified_cache_cap
        if explicit_dram_write or (is_cold and sval.get("certified_cold_rotating_hbm_proof") is True):
            overflow_bytes += compulsory_write_bytes
        forced_candidates.append(overflow_bytes)

    if not forced_candidates or max(forced_candidates) <= 0:
        return (
            None,
            0,
            _dedup_eids(eids),
            f"Omitted from strict certificate: cache_protocol={ctx.cache_protocol!r} lacks documented "
            "cache-capacity overflow proof (certified_max_onchip_cache_bytes) or cold DRAM-persistence proof "
            "(certified_cold_hbm_protocol_proof).",
        )

    return (
        max(cand_rates),
        max(forced_candidates),
        _dedup_eids(eids),
        f"Certified from documented HBM interface upper bound under cache_protocol={ctx.cache_protocol!r}.",
    )


def compute_strict_bounds(
    op: OperatorSpec,
    hw: Union[HardwareProfile, CompiledProfile],
    ctx: ExecutionContext,
    *,
    analyzed: Optional[Any] = None,
    warm_resident_regions: Optional[Sequence[L2ResidentRegion]] = None,
) -> BoundCertificate:
    """Compute a mathematically strict physical lower-bound certificate `BoundCertificate`.

    Strict Certification Rule:
      - Accepts ONLY capacities backed by independent architectural upper-bound proof
        (`EvidenceValue.status == "documented"`).
      - Rejects measured empirical sustained throughputs, empirical stream bandwidths,
        and observed minimum launch/memory latencies from strict certification.
      - When no positive term has a documented architectural proof, cleanly returns
        `strict_bound_us = None` and `certificate_status = "unavailable"` with audit `BoundTerm`s.
    """
    if not isinstance(op, OperatorSpec):
        raise TypeError("op must be an OperatorSpec")
    comp = ensure_compiled_profile(hw)
    raw_hw = comp.hw
    if not isinstance(ctx, ExecutionContext):
        raise TypeError("ctx must be an ExecutionContext")

    validate_warm_cache_protocol(ctx)
    work = derive_compulsory_work(
        op,
        ctx,
        analyzed=analyzed,
        l2_capacity_bytes=comp.l2_capacity_bytes,
        warm_resident_regions=warm_resident_regions,
    )
    comp_flops = int(work["compulsory_flops"])
    flops_strict_ok = bool(work["flops_strict_certified"])
    comp_read = int(work["compulsory_read_bytes"])
    read_strict_ok = bool(work["read_strict_certified"])
    comp_write = int(work["compulsory_write_bytes"])
    assumptions: List[str] = list(work["assumptions"])
    assumptions.append(f"timing_mode={ctx.timing_mode}")
    assumptions.append(f"cache_protocol={ctx.cache_protocol}")

    terms: List[BoundTerm] = []
    all_eids: List[str] = []
    certified_cuts = 0
    expected_cuts = 2  # compute + memory

    # 1. Compute Cut
    if not flops_strict_ok:
        p_max_tflops = None
        comp_eids: Tuple[str, ...] = ()
        comp_note = (
            f"Omitted from strict certificate: flops_basis={work['flops_basis']!r} is a generic "
            "output-element floor heuristic rather than a proven compulsory algebraic FLOPs bound."
        )
    else:
        p_max_tflops, comp_eids, comp_note = _extract_strict_compute_ceiling_tflops(op, raw_hw)
    all_eids.extend(comp_eids)
    if flops_strict_ok and p_max_tflops is not None and comp_flops > 0:
        comp_us = float(comp_flops) / (p_max_tflops * 1.0e6)
        certified_cuts += 1
        terms.append(
            BoundTerm(
                term_id="strict_compute",
                resource="compute",
                value_us=comp_us,
                is_strict_certified=True,
                numerator_work=float(comp_flops),
                numerator_unit="flops",
                capacity_rate=p_max_tflops,
                capacity_unit="TFLOPS",
                evidence_ids=comp_eids,
                notes=comp_note,
            )
        )
    else:
        terms.append(
            BoundTerm(
                term_id="strict_compute_omitted",
                resource="compute",
                value_us=0.0,
                is_strict_certified=False,
                numerator_work=float(comp_flops),
                numerator_unit="flops",
                capacity_rate=None,
                capacity_unit="TFLOPS",
                evidence_ids=comp_eids,
                notes=comp_note,
            )
        )

    # 2. Memory Cut
    if not read_strict_ok:
        bw_max_gbps = None
        forced_hbm_bytes = 0
        mem_eids: Tuple[str, ...] = ()
        if work.get("warm_certification_status") == "adjusted_invalidated_without_exact_address_proof":
            mem_note = (
                "Omitted from strict certificate: incoming input_l2_warm_bytes supplied without "
                "exact address proof; compulsory cold HBM read bytes adjusted downward by "
                f"{work['warm_read_overlap_bytes']}B and cold-read certification invalidated."
            )
        else:
            mem_note = (
                f"Omitted from strict certificate: read_basis={work['read_basis']!r} for family={op.family!r} "
                "is not proven strictly active across all input tensors (e.g. inactive segmented slices or "
                "conditional inputs) without explicit compulsory_read_bytes."
            )
    else:
        bw_max_gbps, forced_hbm_bytes, mem_eids, mem_note = _extract_strict_hbm_ceiling_gbps(
            raw_hw, ctx, comp_read, comp_write
        )
    all_eids.extend(mem_eids)
    if bw_max_gbps is not None and forced_hbm_bytes > 0:
        mem_us = float(forced_hbm_bytes) / (bw_max_gbps * 1.0e3)
        certified_cuts += 1
        terms.append(
            BoundTerm(
                term_id="strict_hbm_memory",
                resource="hbm_memory",
                value_us=mem_us,
                is_strict_certified=True,
                numerator_work=float(forced_hbm_bytes),
                numerator_unit="bytes",
                capacity_rate=bw_max_gbps,
                capacity_unit="GB/s",
                evidence_ids=mem_eids,
                notes=mem_note,
            )
        )
    else:
        terms.append(
            BoundTerm(
                term_id="strict_hbm_memory_omitted",
                resource="hbm_memory",
                value_us=0.0,
                is_strict_certified=False,
                numerator_work=float(comp_read + comp_write),
                numerator_unit="bytes",
                capacity_rate=None,
                capacity_unit="GB/s",
                evidence_ids=mem_eids,
                notes=mem_note,
            )
        )

    # 3. Timing / Launch Boundary Cut (strictly rejected unless status == "documented" with explicit certified_min_*_us)
    ev_lf = raw_hw.core.get("launch_floor")
    lf_eids = _dedup_eids(ev_lf.evidence_ids) if ev_lf is not None else ()
    all_eids.extend(lf_eids)
    if (
        ev_lf is not None
        and ev_lf.support == "supported"
        and ev_lf.status == "documented"
        and isinstance(ev_lf.value, Mapping)
    ):
        lf_key = (
            "certified_min_isolated_us"
            if ctx.timing_mode == "standalone_event"
            else "certified_min_stream_us"
        )
        raw_lf = ev_lf.value.get(lf_key)
        if not _is_pos_finite(raw_lf):
            raw_lf = ev_lf.value.get("certified_min_launch_us")
        if _is_pos_finite(raw_lf):
            scale = 1.0 if ev_lf.unit.strip().lower() in {"us", "usec", "microseconds"} else 1e-3
            lf_us = float(raw_lf) * scale
            terms.append(
                BoundTerm(
                    term_id="strict_launch_boundary",
                    resource="launch_dispatch",
                    value_us=lf_us,
                    is_strict_certified=True,
                    numerator_work=1.0,
                    numerator_unit="launches",
                    capacity_rate=None,
                    capacity_unit="",
                    evidence_ids=lf_eids,
                    notes="Certified from documented architectural minimum launch floor.",
                )
            )
        else:
            terms.append(
                BoundTerm(
                    term_id="strict_launch_boundary_omitted",
                    resource="launch_dispatch",
                    value_us=0.0,
                    is_strict_certified=False,
                    numerator_work=1.0,
                    numerator_unit="launches",
                    capacity_rate=None,
                    capacity_unit="",
                    evidence_ids=lf_eids,
                    notes=(
                        "Omitted from strict certificate: launch_floor lacks explicit "
                        "certified_min_isolated_us / certified_min_stream_us / certified_min_launch_us."
                    ),
                )
            )
    else:
        lf_status = ev_lf.status if ev_lf is not None else "missing"
        terms.append(
            BoundTerm(
                term_id="strict_launch_boundary_omitted",
                resource="launch_dispatch",
                value_us=0.0,
                is_strict_certified=False,
                numerator_work=1.0,
                numerator_unit="launches",
                capacity_rate=None,
                capacity_unit="",
                evidence_ids=lf_eids,
                notes=(
                    f"Omitted from strict certificate: launch_floor has status={lf_status!r} "
                    "(observed empty-kernel latency does not prove an immutable physical lower bound)."
                ),
            )
        )

    strict_positive = [t for t in terms if t.is_strict_certified and t.value_us > 0.0]
    if strict_positive:
        dom = max(strict_positive, key=lambda t: t.value_us)
        strict_us: Optional[float] = dom.value_us
        dom_id: Optional[str] = dom.term_id
        cert_status = "certified" if certified_cuts >= expected_cuts else "partial"
    else:
        strict_us = None
        dom_id = None
        cert_status = "unavailable"

    return BoundCertificate(
        strict_bound_us=strict_us,
        empirical_ref_us=None,
        dominant_strict_term_id=dom_id,
        dominant_empirical_term_id=None,
        terms=tuple(terms),
        certificate_status=cert_status,
        assumptions=tuple(assumptions),
        evidence_ids=_dedup_eids(all_eids),
    )


def _parse_conversion_entry_pairs(r_key: str, r_dt_raw: str) -> Set[Tuple[str, str]]:
    """Extract operation-compatible `(src_dtype, dst_dtype)` conversion pairs from a P20 entry."""
    pairs: Set[Tuple[str, str]] = set()
    for raw_s in (r_dt_raw.strip().lower(), r_key.strip().lower()):
        if not raw_s:
            continue
        if "_to_" in raw_s:
            left_s, right_s = raw_s.split("_to_", 1)
            left_dts = extract_canonical_dtypes_from_label(left_s)
            right_dts = extract_canonical_dtypes_from_label(right_s)
            if len(left_dts) == 1 and len(right_dts) == 1:
                s_dt = next(iter(left_dts))
                d_dt = next(iter(right_dts))
                if s_dt != d_dt:
                    pairs.add((s_dt, d_dt))
                    return pairs
    dts = (
        extract_canonical_dtypes_from_label(r_dt_raw)
        if r_dt_raw.strip()
        else extract_canonical_dtypes_from_label(r_key)
    )
    if len(dts) == 2:
        d_list = sorted(dts)
        pairs.add((d_list[0], d_list[1]))
        pairs.add((d_list[1], d_list[0]))
    return pairs


def _extract_compatible_pipe_rates(
    op: OperatorSpec,
    hw: HardwareProfile,
    *,
    analyzed: Optional[Any] = None,
) -> Dict[str, Any]:
    """Extract operation-compatible sustained rates across matrix, vector FP, SFU, integer sub-pipes, and conversions."""
    cu_count = hw.compute_unit_count or 1
    clock_ghz = _extract_nominal_or_calibrated_ghz(hw, require_documented=False)

    comp_dt = op.numerical_contract.compute_dtype
    acc_dt = op.numerical_contract.accum_dtype
    comp_canon = canonicalize_dtype(comp_dt) or comp_dt
    acc_canon = canonicalize_dtype(acc_dt) or acc_dt
    dt_allowed: Set[str] = {comp_canon}
    if op.numerical_contract.allow_tf32 and comp_canon == "fp32":
        dt_allowed.add("tf32")

    if analyzed is not None:
        for c in (getattr(analyzed, "contractions", ()) or ()):
            mul_dt = getattr(c, "mul_dtype", None)
            if mul_dt is not None:
                mc = canonicalize_dtype(str(getattr(mul_dt, "value", mul_dt)))
                if mc is not None:
                    dt_allowed.add(mc)
                    if op.numerical_contract.allow_tf32 and mc == "fp32":
                        dt_allowed.add("tf32")

    allowed_vec_dtypes: Set[str] = set(dt_allowed) | {acc_canon}
    if analyzed is not None:
        wspec = getattr(analyzed, "spec", None)
        if wspec is not None:
            for tv in (getattr(wspec, "tensors", ()) or ()):
                tv_dt = getattr(tv, "dtype", None)
                if tv_dt is not None and getattr(tv_dt, "is_floating", False):
                    tc = canonicalize_dtype(str(getattr(tv_dt, "value", tv_dt)))
                    if tc is not None:
                        allowed_vec_dtypes.add(tc)

    # 1. Matrix pipe (`matrix_modes`)
    mm_rate: Optional[float] = None
    mm_mode = "none"
    mm_eids: List[str] = []
    if _is_matrix_eligible(op, analyzed=analyzed):
        ev_mm = hw.core.get("matrix_modes")
        if ev_mm is not None and ev_mm.support == "supported" and isinstance(ev_mm.value, Mapping):
            for m_key, m_rec in ev_mm.value.items():
                if not isinstance(m_rec, Mapping) or str(m_rec.get("support", "supported")) != "supported":
                    continue
                in_dt_raw = str(m_rec.get("input_dtype", "")).strip()
                if in_dt_raw:
                    in_canon = canonicalize_dtype(in_dt_raw)
                    m_dtypes = {in_canon} if in_canon is not None else set()
                else:
                    m_dtypes = extract_canonical_dtypes_from_label(str(m_key))
                if bool(m_dtypes) and m_dtypes.issubset(dt_allowed):
                    tf = _entry_tflops(m_rec, cu_count, clock_ghz, strict_doc=False)
                    if tf is not None and (mm_rate is None or tf > mm_rate):
                        mm_rate = tf
                        mm_mode = f"matrix:{m_key}"
                        mm_eids = list(m_rec.get("evidence_ids") or ev_mm.evidence_ids)

    # 2. Vector FP (overall + per-dtype), SFU (overall + per-family), integer sub-pipes, and conversions
    vec_rate: Optional[float] = None
    vec_mode = "none"
    vec_eids: List[str] = []
    vec_by_dtype: Dict[str, Tuple[float, str, Tuple[str, ...]]] = {}

    sfu_rate: Optional[float] = None
    sfu_mode = "none"
    sfu_eids: List[str] = []
    sfu_by_family: Dict[str, Tuple[float, str, Tuple[str, ...]]] = {}

    int_unpack_rate: Optional[float] = None
    int_unpack_mode = "none"
    int_unpack_eids: List[str] = []

    int_arith_rate: Optional[float] = None
    int_arith_mode = "none"
    int_arith_eids: List[str] = []

    int_mul_rate: Optional[float] = None
    int_mul_mode = "none"
    int_mul_eids: List[str] = []

    cvt_by_pair: Dict[Tuple[str, str], Tuple[float, str, Tuple[str, ...]]] = {}

    simt_fallback_rate: Optional[float] = None
    simt_fallback_mode = "none"
    simt_fallback_eids: List[str] = []

    ev_ir = hw.core.get("instruction_rate")
    if ev_ir is not None and ev_ir.support == "supported" and isinstance(ev_ir.value, Mapping):
        for r_key, r_rec in ev_ir.value.items():
            if not isinstance(r_rec, Mapping) or str(r_rec.get("support", "supported")) != "supported":
                continue
            cat = str(r_rec.get("category", "")).lower()
            k_low = str(r_key).strip().lower()
            r_dt_raw = str(r_rec.get("dtype", "")).strip()
            r_dtypes = (
                extract_canonical_dtypes_from_label(r_dt_raw)
                if r_dt_raw
                else extract_canonical_dtypes_from_label(str(r_key))
            )
            tf = _entry_tflops(r_rec, cu_count, clock_ghz, strict_doc=False)
            if tf is None:
                continue
            rec_eids = _dedup_eids(list(r_rec.get("evidence_ids") or ev_ir.evidence_ids))

            if cat == "vector_fp":
                if len(r_dtypes) == 1:
                    sole_dt = next(iter(r_dtypes))
                    prev_v = vec_by_dtype.get(sole_dt)
                    if prev_v is None or tf > prev_v[0]:
                        vec_by_dtype[sole_dt] = (tf, f"simt:{r_key}", rec_eids)
                if bool(r_dtypes) and r_dtypes.issubset(allowed_vec_dtypes):
                    if vec_rate is None or tf > vec_rate:
                        vec_rate = tf
                        vec_mode = f"simt:{r_key}"
                        vec_eids = list(rec_eids)
                if bool(r_dtypes) and r_dtypes.issubset(dt_allowed):
                    if simt_fallback_rate is None or tf > simt_fallback_rate:
                        simt_fallback_rate = tf
                        simt_fallback_mode = f"simt:{r_key}"
                        simt_fallback_eids = list(rec_eids)
            elif cat == "sfu":
                if sfu_rate is None or tf > sfu_rate:
                    sfu_rate = tf
                    sfu_mode = f"sfu:{r_key}"
                    sfu_eids = list(rec_eids)
                for fam_k, fam_toks in (
                    ("tanh", ("tanh",)),
                    ("exp_log", ("exp", "log")),
                    ("rsqrt_rcp", ("rsqrt", "rcp", "sqrt")),
                    ("trig", ("sin", "cos", "trig")),
                ):
                    if any(tok in k_low for tok in fam_toks):
                        prev_s = sfu_by_family.get(fam_k)
                        if prev_s is None or tf > prev_s[0]:
                            sfu_by_family[fam_k] = (tf, f"sfu:{r_key}", rec_eids)
            elif cat == "integer_unpack" or (
                cat in ("integer", "int_alu") and ("unpack" in k_low or "bit_extract" in k_low)
            ):
                if int_unpack_rate is None or tf > int_unpack_rate:
                    int_unpack_rate = tf
                    int_unpack_mode = f"int_alu:{r_key}"
                    int_unpack_eids = list(rec_eids)
            elif cat in ("integer", "int_alu"):
                if "mul" in k_low and "add" not in k_low:
                    if int_mul_rate is None or tf > int_mul_rate:
                        int_mul_rate = tf
                        int_mul_mode = f"int_alu:{r_key}"
                        int_mul_eids = list(rec_eids)
                else:
                    if int_arith_rate is None or tf > int_arith_rate:
                        int_arith_rate = tf
                        int_arith_mode = f"int_alu:{r_key}"
                        int_arith_eids = list(rec_eids)
                if bool(r_dtypes) and r_dtypes.issubset(dt_allowed):
                    if simt_fallback_rate is None or tf > simt_fallback_rate:
                        simt_fallback_rate = tf
                        simt_fallback_mode = f"simt:{r_key}"
                        simt_fallback_eids = list(rec_eids)
            elif cat == "conversion":
                for pair_k in _parse_conversion_entry_pairs(str(r_key), r_dt_raw):
                    prev_c = cvt_by_pair.get(pair_k)
                    if prev_c is None or tf > prev_c[0]:
                        cvt_by_pair[pair_k] = (tf, f"conversion:{r_key}", rec_eids)

    eff_mm_rate = mm_rate if mm_rate is not None else simt_fallback_rate
    eff_mm_mode = mm_mode if mm_rate is not None else simt_fallback_mode
    eff_mm_eids = mm_eids if mm_rate is not None else simt_fallback_eids

    # Representative integer ALU rate for legacy callers (prefers unpack if only unpack exists, else arith)
    rep_int_rate = int_arith_rate or int_unpack_rate or int_mul_rate
    rep_int_mode = (
        int_arith_mode
        if int_arith_rate is not None
        else (int_unpack_mode if int_unpack_rate is not None else int_mul_mode)
    )
    rep_int_eids = (
        int_arith_eids
        if int_arith_rate is not None
        else (int_unpack_eids if int_unpack_rate is not None else int_mul_eids)
    )

    return {
        "matrix_flops": (eff_mm_rate, eff_mm_mode, _dedup_eids(eff_mm_eids)),
        "vector_fp_flops": (vec_rate, vec_mode, _dedup_eids(vec_eids)),
        "vector_fp_by_dtype": vec_by_dtype,
        "sfu_ops": (sfu_rate, sfu_mode, _dedup_eids(sfu_eids)),
        "sfu_by_family": sfu_by_family,
        "int_alu_ops": (rep_int_rate, rep_int_mode, _dedup_eids(rep_int_eids)),
        "int_unpack_ops": (int_unpack_rate, int_unpack_mode, _dedup_eids(int_unpack_eids)),
        "int_arith_ops": (int_arith_rate, int_arith_mode, _dedup_eids(int_arith_eids)),
        "int_mul_ops": (int_mul_rate, int_mul_mode, _dedup_eids(int_mul_eids)),
        "conversion_by_pair": cvt_by_pair,
        "legacy_simt": (simt_fallback_rate, simt_fallback_mode, _dedup_eids(simt_fallback_eids)),
    }


def _extract_sustained_rates_by_resource_class(
    op: OperatorSpec,
    hw: HardwareProfile,
    *,
    analyzed: Optional[Any] = None,
) -> Dict[str, Tuple[Optional[float], str, Tuple[str, ...]]]:
    """Extract measured sustained throughput `(rate_tflops_or_tops, mode_label, evidence_ids)` per physical pipe class."""
    pipes = _extract_compatible_pipe_rates(op, hw, analyzed=analyzed)
    return {
        "matrix_flops": pipes["matrix_flops"],
        "vector_fp_flops": pipes["vector_fp_flops"],
        "sfu_ops": pipes["sfu_ops"],
        "int_alu_ops": pipes["int_alu_ops"],
        "int_unpack_ops": pipes["int_unpack_ops"],
        "int_arith_ops": pipes["int_arith_ops"],
        "int_mul_ops": pipes["int_mul_ops"],
        "legacy_simt": pipes["legacy_simt"],
    }


def _extract_sustained_compute_peak_tflops(
    op: OperatorSpec,
    hw: HardwareProfile,
    *,
    analyzed: Optional[Any] = None,
) -> Tuple[Optional[float], str, Tuple[str, ...]]:
    """Select sustained peak compute TFLOPS from `instruction_rate` / `matrix_modes` for `op`."""
    rates_by_cls = _extract_sustained_rates_by_resource_class(op, hw, analyzed=analyzed)
    if _is_matrix_eligible(op, analyzed=analyzed):
        return rates_by_cls["matrix_flops"]
    return rates_by_cls["legacy_simt"]


def _extract_sustained_hbm_rates_gbps(
    hw: HardwareProfile,
) -> Tuple[Optional[Dict[str, float]], Tuple[str, ...]]:
    """Extract sustained peak HBM read, write, copy, triad bandwidths (`GB/s`) from `stream_bandwidth`."""
    ev_sb = hw.core.get("stream_bandwidth")
    if ev_sb is None or ev_sb.support != "supported" or ev_sb.value is None:
        return None, ()

    eids = list(ev_sb.evidence_ids)
    sval = ev_sb.value
    rates: Dict[str, float] = {}

    if isinstance(sval, Mapping):
        agg = sval.get("sustained_256mib_aggregate_rw_gbps")
        src_map = agg if isinstance(agg, Mapping) else sval
        for m_name in ("read", "write", "copy", "triad"):
            if _is_pos_finite(src_map.get(m_name)):
                rates[m_name] = float(src_map[m_name])
            elif _is_pos_finite(sval.get(m_name)):
                rates[m_name] = float(sval[m_name])

    for row in _extract_curve_rows(sval):
        m_name = str(row.get("mode", ""))
        bw = row.get("aggregate_rw_bandwidth")
        if m_name in ("read", "write", "copy", "triad") and _is_pos_finite(bw):
            rates[m_name] = max(rates.get(m_name, 0.0), float(bw))

    if not rates:
        return None, _dedup_eids(eids)
    return rates, _dedup_eids(eids)


def compute_empirical_reference(
    op: OperatorSpec,
    hw: Union[HardwareProfile, CompiledProfile],
    ctx: ExecutionContext,
    *,
    analyzed: Optional[Any] = None,
) -> Dict[str, Any]:
    """Compute diagnostic `L_ref_empirical_us` from measured sustained peak compute & HBM bandwidth.

    Explicitly labeled `evidence_class="empirical_reference"` (`is_strict_certified=False`).
    A real implementation (especially with cache reuse or fused dataflow) may legitimately beat it.
    """
    if not isinstance(op, OperatorSpec):
        raise TypeError("op must be an OperatorSpec")
    comp = ensure_compiled_profile(hw)
    raw_hw = comp.hw
    if not isinstance(ctx, ExecutionContext):
        raise TypeError("ctx must be an ExecutionContext")

    validate_warm_cache_protocol(ctx)
    work = derive_compulsory_work(
        op,
        ctx,
        analyzed=analyzed,
        l2_capacity_bytes=comp.l2_capacity_bytes,
    )
    ref_flops = int(work["compulsory_flops"])
    # For empirical HBM reference, cap nominal indirect gather read bytes by unique table size on cold HBM
    if "nominal_gather_read_bytes" in op.params:
        total_in_logical = sum(t.logical_bytes for t in op.inputs)
        nominal_raw = min(
            total_in_logical,
            max(int(work["unadjusted_compulsory_read_bytes"]), int(op.params["nominal_gather_read_bytes"])),
        )
        ref_read_bytes = max(0, nominal_raw - int(work["warm_read_overlap_bytes"]))
    else:
        ref_read_bytes = int(work["compulsory_read_bytes"])
    ref_write_bytes = int(work["compulsory_write_bytes"])

    emp_terms: List[BoundTerm] = []
    covered_emp_terms: List[BoundTerm] = []
    all_eids: List[str] = []
    work_by_cls: Mapping[str, int] = work["work_by_resource_class"]
    compute_ref_by_class_us: Dict[str, float] = {}
    missing_compatible_rate_classes: List[str] = []

    def _record_missing_class(cls_name: str) -> None:
        if cls_name not in missing_compatible_rate_classes:
            missing_compatible_rate_classes.append(cls_name)

    def _register_covered_compute_term(cls_key: str, term: BoundTerm) -> None:
        nonlocal compute_ref_us
        compute_ref_by_class_us[cls_key] = term.value_us
        if compute_ref_us is None or term.value_us > compute_ref_us:
            compute_ref_us = term.value_us
        emp_terms.append(term)
        covered_emp_terms.append(term)

    # 1. Empirical sustained compute terms separated strictly by operation-compatible pipe class (P20 / P21)
    compute_ref_us: Optional[float] = None
    if analyzed is not None:
        pipes = _extract_compatible_pipe_rates(op, raw_hw, analyzed=analyzed)

        # 1a. Matrix pipe
        mat_flops = int(work_by_cls.get("matrix_flops", 0))
        if mat_flops > 0:
            m_rate, m_mode, m_eids = pipes["matrix_flops"]
            all_eids.extend(m_eids)
            if m_rate is not None and m_rate > 0.0:
                m_us = float(mat_flops) / (m_rate * 1.0e6)
                _register_covered_compute_term(
                    "matrix_flops",
                    BoundTerm(
                        term_id="empirical_sustained_matrix_compute",
                        resource="compute",
                        value_us=m_us,
                        is_strict_certified=False,
                        numerator_work=float(mat_flops),
                        numerator_unit="flops",
                        capacity_rate=m_rate,
                        capacity_unit="TFLOPS",
                        evidence_ids=m_eids,
                        notes=(
                            f"Empirical sustained matrix_flops reference using {m_mode} "
                            f"({m_rate:.3f} TFLOPS)."
                        ),
                    ),
                )
            else:
                _record_missing_class("matrix_flops")
                emp_terms.append(
                    BoundTerm(
                        term_id="empirical_sustained_matrix_compute_omitted",
                        resource="compute",
                        value_us=0.0,
                        is_strict_certified=False,
                        numerator_work=float(mat_flops),
                        numerator_unit="flops",
                        capacity_rate=None,
                        capacity_unit="TFLOPS",
                        evidence_ids=m_eids,
                        notes="Incomplete empirical matrix reference: no compatible measured matrix or SIMT mode.",
                    )
                )

        # 1b. Vector FP pipe (operation-compatible by operand dtype)
        vec_flops = int(work_by_cls.get("vector_fp_flops", 0))
        if vec_flops > 0:
            vfp_by_dt: Mapping[str, int] = work.get("vector_fp_flops_by_dtype") or {}
            vec_rates_dt: Mapping[str, Tuple[float, str, Tuple[str, ...]]] = pipes["vector_fp_by_dtype"]
            if vfp_by_dt:
                matched_v_us = 0.0
                matched_v_flops = 0
                unmatched_v_flops = 0
                v_modes: List[str] = []
                v_eids_acc: List[str] = []
                unmatched_v_dts: List[str] = []
                for dt_k, dt_cnt in sorted(vfp_by_dt.items()):
                    if dt_cnt <= 0:
                        continue
                    rec_v = vec_rates_dt.get(dt_k)
                    if rec_v is not None and rec_v[0] > 0.0:
                        matched_v_us += float(dt_cnt) / (rec_v[0] * 1.0e6)
                        matched_v_flops += int(dt_cnt)
                        if rec_v[1] not in v_modes:
                            v_modes.append(rec_v[1])
                        v_eids_acc.extend(rec_v[2])
                    else:
                        unmatched_v_flops += int(dt_cnt)
                        unmatched_v_dts.append(dt_k)
                all_eids.extend(v_eids_acc)
                if matched_v_flops > 0 and matched_v_us > 0.0:
                    eff_v_rate = float(matched_v_flops) / (matched_v_us * 1.0e6)
                    _register_covered_compute_term(
                        "vector_fp_flops",
                        BoundTerm(
                            term_id="empirical_sustained_vector_fp_compute",
                            resource="compute",
                            value_us=matched_v_us,
                            is_strict_certified=False,
                            numerator_work=float(matched_v_flops),
                            numerator_unit="flops",
                            capacity_rate=eff_v_rate,
                            capacity_unit="TFLOPS",
                            evidence_ids=_dedup_eids(v_eids_acc),
                            notes=(
                                f"Empirical sustained vector_fp_flops reference using "
                                f"{'+'.join(v_modes)} ({eff_v_rate:.3f} TFLOPS)."
                            ),
                        ),
                    )
                if unmatched_v_flops > 0:
                    _record_missing_class("vector_fp_flops")
                    emp_terms.append(
                        BoundTerm(
                            term_id="empirical_sustained_vector_fp_compute_omitted",
                            resource="compute",
                            value_us=0.0,
                            is_strict_certified=False,
                            numerator_work=float(unmatched_v_flops),
                            numerator_unit="flops",
                            capacity_rate=None,
                            capacity_unit="TFLOPS",
                            evidence_ids=(),
                            notes=(
                                "Incomplete empirical vector_fp reference: no measured vector_fp rate for "
                                f"dtypes {tuple(unmatched_v_dts)}."
                            ),
                        )
                    )
            else:
                v_rate, v_mode, v_eids = pipes["vector_fp_flops"]
                all_eids.extend(v_eids)
                if v_rate is not None and v_rate > 0.0:
                    v_us = float(vec_flops) / (v_rate * 1.0e6)
                    _register_covered_compute_term(
                        "vector_fp_flops",
                        BoundTerm(
                            term_id="empirical_sustained_vector_fp_compute",
                            resource="compute",
                            value_us=v_us,
                            is_strict_certified=False,
                            numerator_work=float(vec_flops),
                            numerator_unit="flops",
                            capacity_rate=v_rate,
                            capacity_unit="TFLOPS",
                            evidence_ids=v_eids,
                            notes=(
                                f"Empirical sustained vector_fp_flops reference using {v_mode} "
                                f"({v_rate:.3f} TFLOPS)."
                            ),
                        ),
                    )
                else:
                    _record_missing_class("vector_fp_flops")
                    emp_terms.append(
                        BoundTerm(
                            term_id="empirical_sustained_vector_fp_compute_omitted",
                            resource="compute",
                            value_us=0.0,
                            is_strict_certified=False,
                            numerator_work=float(vec_flops),
                            numerator_unit="flops",
                            capacity_rate=None,
                            capacity_unit="TFLOPS",
                            evidence_ids=v_eids,
                            notes="Incomplete empirical vector_fp reference: no compatible measured vector_fp rate.",
                        )
                    )

        # 1c. SFU pipe (operation-compatible by SFU family)
        sfu_total = int(work_by_cls.get("sfu_ops", 0))
        if sfu_total > 0:
            sfu_kinds: Mapping[str, int] = work.get("sfu_ops_by_kind") or {}
            sfu_fams: Mapping[str, Tuple[float, str, Tuple[str, ...]]] = pipes["sfu_by_family"]
            s_fallback = pipes["sfu_ops"]
            matched_s_us = 0.0
            matched_s_ops = 0
            unmatched_s_ops = 0
            s_modes: List[str] = []
            s_eids_acc: List[str] = []
            for sk, scnt in sorted(sfu_kinds.items()):
                if scnt <= 0:
                    continue
                fam_key = (
                    "tanh"
                    if sk == "tanh"
                    else (
                        "exp_log"
                        if sk in ("exp", "log")
                        else ("rsqrt_rcp" if sk in ("rsqrt", "rcp", "sqrt") else "trig")
                    )
                )
                rec_s = sfu_fams.get(fam_key)
                if rec_s is None and fam_key == "trig" and s_fallback[0] is not None:
                    rec_s = (s_fallback[0], s_fallback[1], s_fallback[2])
                if rec_s is not None and rec_s[0] > 0.0:
                    matched_s_us += float(scnt) / (rec_s[0] * 1.0e6)
                    matched_s_ops += int(scnt)
                    if rec_s[1] not in s_modes:
                        s_modes.append(rec_s[1])
                    s_eids_acc.extend(rec_s[2])
                else:
                    unmatched_s_ops += int(scnt)
            all_eids.extend(s_eids_acc)
            if matched_s_ops > 0 and matched_s_us > 0.0:
                eff_s_rate = float(matched_s_ops) / (matched_s_us * 1.0e6)
                _register_covered_compute_term(
                    "sfu_ops",
                    BoundTerm(
                        term_id="empirical_sustained_sfu_compute",
                        resource="compute",
                        value_us=matched_s_us,
                        is_strict_certified=False,
                        numerator_work=float(matched_s_ops),
                        numerator_unit="ops",
                        capacity_rate=eff_s_rate,
                        capacity_unit="TOPS",
                        evidence_ids=_dedup_eids(s_eids_acc),
                        notes=(
                            f"Empirical sustained sfu_ops reference using {'+'.join(s_modes)} "
                            f"({eff_s_rate:.3f} TOPS)."
                        ),
                    ),
                )
            if unmatched_s_ops > 0:
                _record_missing_class("sfu_ops")
                emp_terms.append(
                    BoundTerm(
                        term_id="empirical_sustained_sfu_compute_omitted",
                        resource="compute",
                        value_us=0.0,
                        is_strict_certified=False,
                        numerator_work=float(unmatched_s_ops),
                        numerator_unit="ops",
                        capacity_rate=None,
                        capacity_unit="TOPS",
                        evidence_ids=(),
                        notes="Incomplete empirical sfu reference: no compatible measured SFU rate.",
                    )
                )

        # 1d. Integer ALU pipe (strictly operation-compatible: unpack vs int_arith vs int_mul; excludes index_alu & cast)
        int_total = int(work_by_cls.get("int_alu_ops", 0))
        if int_total > 0:
            matched_i_us = 0.0
            matched_i_ops = 0
            unmatched_i_ops = 0
            i_modes: List[str] = []
            i_eids_acc: List[str] = []
            unmatched_i_subs: List[str] = []
            for sub_key in ("int_unpack_ops", "int_arith_ops", "int_mul_ops"):
                sub_cnt = int(work_by_cls.get(sub_key, 0))
                if sub_cnt <= 0:
                    continue
                sub_rate, sub_mode, sub_eids = pipes[sub_key]
                if sub_rate is not None and sub_rate > 0.0:
                    matched_i_us += float(sub_cnt) / (sub_rate * 1.0e6)
                    matched_i_ops += sub_cnt
                    if sub_mode not in i_modes:
                        i_modes.append(sub_mode)
                    i_eids_acc.extend(sub_eids)
                else:
                    unmatched_i_ops += sub_cnt
                    unmatched_i_subs.append(sub_key)
            all_eids.extend(i_eids_acc)
            if matched_i_ops > 0 and matched_i_us > 0.0:
                eff_i_rate = float(matched_i_ops) / (matched_i_us * 1.0e6)
                _register_covered_compute_term(
                    "int_alu_ops",
                    BoundTerm(
                        term_id="empirical_sustained_int_alu_compute",
                        resource="compute",
                        value_us=matched_i_us,
                        is_strict_certified=False,
                        numerator_work=float(matched_i_ops),
                        numerator_unit="ops",
                        capacity_rate=eff_i_rate,
                        capacity_unit="TOPS",
                        evidence_ids=_dedup_eids(i_eids_acc),
                        notes=(
                            f"Empirical sustained int_alu_ops reference using {'+'.join(i_modes)} "
                            f"({eff_i_rate:.3f} TOPS)."
                        ),
                    ),
                )
            if unmatched_i_ops > 0:
                _record_missing_class("int_alu_ops")
                emp_terms.append(
                    BoundTerm(
                        term_id="empirical_sustained_int_alu_compute_omitted",
                        resource="compute",
                        value_us=0.0,
                        is_strict_certified=False,
                        numerator_work=float(unmatched_i_ops),
                        numerator_unit="ops",
                        capacity_rate=None,
                        capacity_unit="TOPS",
                        evidence_ids=(),
                        notes=(
                            "Incomplete empirical int_alu reference: no operation-compatible "
                            f"measured rate for {tuple(unmatched_i_subs)}."
                        ),
                    )
                )

        # 1e. Conversion pipe (`cast`, separated from `int_alu_ops` and matched by `(src_dtype, dst_dtype)`)
        cvt_total = int(work_by_cls.get("conversion_ops", 0))
        if cvt_total > 0:
            cvt_pairs_work: Mapping[Tuple[str, str], int] = work.get("conversion_ops_by_pair") or {}
            cvt_rates_map: Mapping[Tuple[str, str], Tuple[float, str, Tuple[str, ...]]] = pipes[
                "conversion_by_pair"
            ]
            matched_c_us = 0.0
            matched_c_ops = 0
            unmatched_c_ops = 0
            c_modes: List[str] = []
            c_eids_acc: List[str] = []
            unmatched_c_pairs: List[str] = []
            for (src_c, dst_c), p_cnt in sorted(cvt_pairs_work.items()):
                if p_cnt <= 0:
                    continue
                rec_c = cvt_rates_map.get((src_c, dst_c))
                if rec_c is not None and rec_c[0] > 0.0:
                    matched_c_us += float(p_cnt) / (rec_c[0] * 1.0e6)
                    matched_c_ops += int(p_cnt)
                    if rec_c[1] not in c_modes:
                        c_modes.append(rec_c[1])
                    c_eids_acc.extend(rec_c[2])
                else:
                    unmatched_c_ops += int(p_cnt)
                    unmatched_c_pairs.append(f"{src_c}->{dst_c}")
            all_eids.extend(c_eids_acc)
            if matched_c_ops > 0 and matched_c_us > 0.0:
                eff_c_rate = float(matched_c_ops) / (matched_c_us * 1.0e6)
                _register_covered_compute_term(
                    "conversion_ops",
                    BoundTerm(
                        term_id="empirical_sustained_conversion_compute",
                        resource="compute",
                        value_us=matched_c_us,
                        is_strict_certified=False,
                        numerator_work=float(matched_c_ops),
                        numerator_unit="ops",
                        capacity_rate=eff_c_rate,
                        capacity_unit="TOPS",
                        evidence_ids=_dedup_eids(c_eids_acc),
                        notes=(
                            f"Empirical sustained conversion_ops reference using {'+'.join(c_modes)} "
                            f"({eff_c_rate:.3f} TOPS)."
                        ),
                    ),
                )
            if unmatched_c_ops > 0:
                _record_missing_class("conversion_ops")
                emp_terms.append(
                    BoundTerm(
                        term_id="empirical_sustained_conversion_compute_omitted",
                        resource="compute",
                        value_us=0.0,
                        is_strict_certified=False,
                        numerator_work=float(unmatched_c_ops),
                        numerator_unit="ops",
                        capacity_rate=None,
                        capacity_unit="TOPS",
                        evidence_ids=(),
                        notes=(
                            "Incomplete empirical conversion reference: no operation-compatible "
                            f"measured conversion rate for {tuple(unmatched_c_pairs)}."
                        ),
                    )
                )
    else:
        peak_tflops, peak_mode, comp_eids = _extract_sustained_compute_peak_tflops(op, raw_hw, analyzed=None)
        all_eids.extend(comp_eids)
        cls_k = "matrix_flops" if _is_matrix_eligible(op, analyzed=None) else "vector_fp_flops"
        if peak_tflops is not None and peak_tflops > 0.0:
            compute_ref_us = float(ref_flops) / (peak_tflops * 1.0e6)
            compute_ref_by_class_us[cls_k] = compute_ref_us
            t_comp = BoundTerm(
                term_id="empirical_sustained_compute",
                resource="compute",
                value_us=compute_ref_us,
                is_strict_certified=False,
                numerator_work=float(ref_flops),
                numerator_unit="flops",
                capacity_rate=peak_tflops,
                capacity_unit="TFLOPS",
                evidence_ids=comp_eids,
                notes=f"Empirical sustained compute reference using {peak_mode} ({peak_tflops:.3f} TFLOPS).",
            )
            emp_terms.append(t_comp)
            covered_emp_terms.append(t_comp)
        elif ref_flops > 0:
            _record_missing_class(cls_k)

    # 2. Empirical sustained HBM bandwidth term (P30 read / write / copy)
    hbm_rates, mem_eids = _extract_sustained_hbm_rates_gbps(raw_hw)
    all_eids.extend(mem_eids)
    memory_ref_us: Optional[float] = None
    hbm_cold_ref_us: Optional[float] = None
    effective_mem_bw_gbps: Optional[float] = None

    if hbm_rates is not None:
        bw_r = hbm_rates.get("read") or max(hbm_rates.values())
        bw_w = hbm_rates.get("write") or bw_r
        bw_copy = hbm_rates.get("copy") or min(bw_r, bw_w)

        if ref_read_bytes > 0 and ref_write_bytes == 0:
            hbm_cold_ref_us = float(ref_read_bytes) / (bw_r * 1.0e3)
        elif ref_write_bytes > 0 and ref_read_bytes == 0:
            hbm_cold_ref_us = float(ref_write_bytes) / (bw_w * 1.0e3)
        elif ref_read_bytes > 0 and ref_write_bytes > 0:
            paired = float(min(ref_read_bytes, ref_write_bytes))
            excess_r = float(max(0, ref_read_bytes - ref_write_bytes))
            excess_w = float(max(0, ref_write_bytes - ref_read_bytes))
            t_stoich_us = (
                (2.0 * paired) / (bw_copy * 1.0e3)
                + excess_r / (bw_r * 1.0e3)
                + excess_w / (bw_w * 1.0e3)
            )
            t_sep_floor_us = max(
                float(ref_read_bytes) / (bw_r * 1.0e3),
                float(ref_write_bytes) / (bw_w * 1.0e3),
            )
            hbm_cold_ref_us = max(t_stoich_us, t_sep_floor_us)
        else:
            hbm_cold_ref_us = 0.0

        memory_ref_us = hbm_cold_ref_us
        mem_note = (
            f"Empirical sustained HBM bandwidth reference (read={bw_r:.1f} GB/s, "
            f"write={bw_w:.1f} GB/s, copy_agg={bw_copy:.1f} GB/s)."
        )

        # If context explicitly uses warm-cache protocol and total footprint fits inside L2 midpoint,
        # evaluate against measured on-chip cache streaming bandwidth rather than cold HBM.
        proto_low = ctx.cache_protocol.strip().lower()
        total_rw = ref_read_bytes + ref_write_bytes
        if proto_low not in _COLD_CACHE_PROTOCOLS and total_rw > 0:
            ev_cache = raw_hw.core.get("cache_transition_curve")
            if ev_cache is not None and ev_cache.support == "supported" and isinstance(ev_cache.value, Mapping):
                trans = ev_cache.value.get("transitions")
                l2_mid = (
                    float(trans["inferred_l2_bandwidth_midpoint_bytes"])
                    if (isinstance(trans, Mapping) and _is_pos_finite(trans.get("inferred_l2_bandwidth_midpoint_bytes")))
                    else 0.0
                )
                c_rows = _extract_curve_rows(ev_cache.value)
                c_bws = [float(r["streaming_read_bandwidth"]) for r in c_rows if _is_pos_finite(r.get("streaming_read_bandwidth"))]
                if l2_mid > 0.0 and float(work["total_logical_footprint_bytes"]) <= l2_mid and c_bws:
                    peak_cache_bw = max(c_bws)
                    all_eids.extend(ev_cache.evidence_ids)
                    memory_ref_us = float(total_rw) / (peak_cache_bw * 1.0e3)
                    mem_note = (
                        f"Empirical warm-cache bandwidth reference ({peak_cache_bw:.1f} GB/s) "
                        f"under cache_protocol={ctx.cache_protocol!r}; cold_hbm_ref_us={hbm_cold_ref_us:.4f}."
                    )

        if memory_ref_us is not None and memory_ref_us > 0.0:
            effective_mem_bw_gbps = float(total_rw) / (memory_ref_us * 1.0e3)
        t_mem = BoundTerm(
            term_id="empirical_sustained_memory",
            resource="hbm_memory",
            value_us=memory_ref_us if memory_ref_us is not None else 0.0,
            is_strict_certified=False,
            numerator_work=float(total_rw),
            numerator_unit="bytes",
            capacity_rate=effective_mem_bw_gbps,
            capacity_unit="GB/s" if effective_mem_bw_gbps is not None else "",
            evidence_ids=_dedup_eids(all_eids),
            notes=mem_note,
        )
        emp_terms.append(t_mem)
        covered_emp_terms.append(t_mem)
    elif (ref_read_bytes + ref_write_bytes) > 0:
        _record_missing_class("hbm_memory")

    # Diagnostic launch floor reference (reported separately; not folded into rate-based L_ref unless dominant)
    launch_floor_ref_us: Optional[float] = None
    ev_lf = raw_hw.core.get("launch_floor")
    if ev_lf is not None and ev_lf.support == "supported" and isinstance(ev_lf.value, Mapping):
        lf_k = (
            "empty_isolated_device_us"
            if ctx.timing_mode == "standalone_event"
            else "empty_batched64_device_us"
        )
        if _is_pos_finite(ev_lf.value.get(lf_k)):
            scale = 1.0 if ev_lf.unit.strip().lower() in {"us", "usec", "microseconds"} else 1e-3
            launch_floor_ref_us = float(ev_lf.value[lf_k]) * scale

    if covered_emp_terms:
        dom = max(covered_emp_terms, key=lambda t: t.value_us)
        l_ref_us: Optional[float] = dom.value_us
        dom_id: Optional[str] = dom.term_id
        dom_res: Optional[str] = dom.resource
    else:
        l_ref_us = None
        dom_id = None
        dom_res = None

    is_complete = len(missing_compatible_rate_classes) == 0
    ref_status = "complete" if is_complete else "incomplete"
    base_note = (
        "Diagnostic empirical reference derived from measured sustained probe rates "
        "(not a strict mathematical lower bound or optimality certificate)."
    )
    if not is_complete:
        base_note += (
            f" Incomplete empirical reference: missing operation-compatible measured rates for "
            f"{tuple(missing_compatible_rate_classes)}."
        )

    return {
        "evidence_class": "empirical_reference",
        "is_strict_certified": False,
        "is_optimality_bound": False,
        "is_complete": is_complete,
        "reference_status": ref_status,
        "missing_compatible_rate_classes": tuple(missing_compatible_rate_classes),
        "timing_mode": ctx.timing_mode,
        "cache_protocol": ctx.cache_protocol,
        "L_ref_empirical_us": l_ref_us,
        "compute_ref_us": compute_ref_us,
        "compute_ref_by_class_us": compute_ref_by_class_us,
        "work_by_resource_class": dict(work_by_cls),
        "memory_ref_us": memory_ref_us,
        "hbm_cold_ref_us": hbm_cold_ref_us,
        "launch_floor_ref_us": launch_floor_ref_us,
        "dominant_term_id": dom_id,
        "dominant_resource": dom_res,
        "reference_flops": ref_flops,
        "reference_read_bytes": ref_read_bytes,
        "reference_write_bytes": ref_write_bytes,
        "terms": tuple(emp_terms),
        "evidence_ids": _dedup_eids(all_eids),
        "notes": base_note,
    }
