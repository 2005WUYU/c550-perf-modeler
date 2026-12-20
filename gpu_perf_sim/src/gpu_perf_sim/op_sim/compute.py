"""Hardware-agnostic compute pipeline service, latency, co-issue, and synchronization physics."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from gpu_perf_sim.op_sim.plans import GridPlan, InstructionGroup, LoopPhase, ServiceEstimate
from gpu_perf_sim.op_sim.profile import CurvePayload, EvidenceValue, HardwareProfile
from gpu_perf_sim.op_sim.specs import dtype_bitwidth


@dataclass(frozen=True)
class ComputeServiceEstimate:
    """Compact summary of dominant compute pipeline service time."""

    dominant_pipe: str
    service_time_us: float


_FREQ_UNIT_TO_GHZ: Dict[str, float] = {
    "ghz": 1.0,
    "mhz": 1.0e-3,
    "khz": 1.0e-6,
    "hz": 1.0e-9,
}

_CANONICAL_DTYPE_MAP: Dict[str, str] = {
    "fp16": "fp16",
    "f16": "fp16",
    "fp16x2": "fp16",
    "bf16": "bf16",
    "fp32": "fp32",
    "f32": "fp32",
    "tf32": "tf32",
    "fp64": "fp64",
    "f64": "fp64",
    "int8": "int8",
    "i8": "int8",
    "uint8": "uint8",
    "u8": "uint8",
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
    "fp8_e4m3": "fp8_e4m3",
    "fp8_e5m2": "fp8_e5m2",
    "int4": "int4",
    "uint4": "uint4",
    "nf4": "nf4",
    "bool": "bool",
    "b128": "b128",
}

_MATRIX_DTYPE_EQUIVALENTS: Dict[str, Tuple[str, ...]] = {
    "fp16": ("fp16", "f16"),
    "bf16": ("bf16",),
    "fp32": ("fp32", "f32"),
    "tf32": ("tf32",),
    "fp64": ("fp64", "f64"),
    "int8": ("int8", "i8"),
    "uint8": ("uint8", "u8"),
    "fp8": ("fp8", "f8", "fp8_e4m3", "fp8_e5m2"),
    "fp8_e4m3": ("fp8_e4m3", "fp8", "f8"),
    "fp8_e5m2": ("fp8_e5m2", "fp8", "f8"),
}

_CANONICAL_COISSUE_FAMILY_MAP: Dict[str, str] = {
    # Matrix families (strictly distinct per input dtype: f16 NEVER matches bf16!)
    "mma_bf16": "MMA_bf16",
    "mma_16x16x16_bf16": "MMA_bf16",
    "16x16x16_bf16": "MMA_bf16",
    "mma_fp16": "MMA_fp16",
    "mma_f16": "MMA_fp16",
    "mma_16x16x16_f16": "MMA_fp16",
    "16x16x16_f16": "MMA_fp16",
    "mma_int8": "MMA_int8",
    "mma_i8": "MMA_int8",
    "mma_16x16x16_i8": "MMA_int8",
    "16x16x16_i8": "MMA_int8",
    "mma_tf32": "MMA_tf32",
    "mma_16x16x8_tf32": "MMA_tf32",
    "16x16x8_tf32": "MMA_tf32",
    "mma_fp32": "MMA_fp32",
    "mma_f32": "MMA_fp32",
    "mma_16x16x4_f32": "MMA_fp32",
    "16x16x4_f32": "MMA_fp32",
    "mma_fp64": "MMA_fp64",
    "mma_f64": "MMA_fp64",
    "mma_16x16x4_f64": "MMA_fp64",
    "16x16x4_f64": "MMA_fp64",
    "mma_fp8": "MMA_fp8",
    "mma_fp8_mma": "MMA_fp8",
    "fp8_mma": "MMA_fp8",
    # SIMT vector FP families
    "fp32_fma": "VFMA_fp32",
    "vfma_fp32_fma": "VFMA_fp32",
    "vfma_fp32": "VFMA_fp32",
    "fp16x2_fma": "VFMA_fp16x2",
    "vfma_fp16x2_fma": "VFMA_fp16x2",
    "vfma_fp16": "VFMA_fp16x2",
    "vfma_fp16x2": "VFMA_fp16x2",
    "bf16_fma": "VFMA_bf16",
    "vfma_bf16_fma": "VFMA_bf16",
    "vfma_bf16": "VFMA_bf16",
    # Conversion families (f16 NEVER matches bf16!)
    "cvt_bf16_to_f32": "CVT_bf16_f32",
    "cvt_cvt_bf16_to_f32": "CVT_bf16_f32",
    "bf16_cvt_fp32": "CVT_bf16_f32",
    "cvt_bf16_cvt_fp32": "CVT_bf16_f32",
    "cvt_bf16_f32": "CVT_bf16_f32",
    "cvt_f16_to_f32": "CVT_fp16_f32",
    "cvt_cvt_f16_to_f32": "CVT_fp16_f32",
    "cvt_fp16_f32": "CVT_fp16_f32",
    "cvt_f16_f32": "CVT_fp16_f32",
    # Integer / bit-unpack families
    "int32_bit_unpack": "INT32_unpack",
    "int32_unpack": "INT32_unpack",
    "int32_add": "INT32_alu",
    "int32_mul": "INT32_alu",
    "int32_alu": "INT32_alu",
    "integer": "INT32_alu",
    # SFU families (distinct per transcendental unit op!)
    "sfu_exp2": "SFU_exp2",
    "sfu_sfu_exp2": "SFU_exp2",
    "sfu_rsqrt": "SFU_rsqrt",
    "sfu_sfu_rsqrt": "SFU_rsqrt",
    "sfu_tanh": "SFU_tanh",
    "sfu_sfu_tanh": "SFU_tanh",
    "sfu_rcp": "SFU_rcp",
    "sfu_sfu_rcp": "SFU_rcp",
    # Shared memory & synchronization
    "smem_load": "SMEM_load",
    "shared_load": "SMEM_load",
    "shared_access": "SMEM_load",
    "lds": "SMEM_load",
    "smem_store": "SMEM_store",
    "shared_store": "SMEM_store",
    "sts": "SMEM_store",
    "sync_shuffle": "SYNC_shuffle",
    "subgroup_shuffle": "SYNC_shuffle",
    "barrier": "SYNC_barrier",
    "cta_barrier": "SYNC_barrier",
}

# Exact (normalized_op_class, canonical_dtype) -> canonical HardwareProfile instruction_rate key.
# Zero cross-width integer substitutions, zero FP32 arithmetic fallbacks, zero unknown-SFU guessing!
_CANONICAL_SIMT_OP_TABLE: Dict[Tuple[str, str], str] = {
    ("fma", "fp32"): "fp32_fma",
    ("vfma", "fp32"): "fp32_fma",
    ("vector_fp", "fp32"): "fp32_fma",
    ("mad", "fp32"): "fp32_fma",
    ("add", "fp32"): "fp32_fma",
    ("mul", "fp32"): "fp32_fma",
    ("sub", "fp32"): "fp32_fma",
    ("fma", "fp16"): "fp16x2_fma",
    ("vfma", "fp16"): "fp16x2_fma",
    ("vector_fp", "fp16"): "fp16x2_fma",
    ("fma", "bf16"): "bf16_fma",
    ("vfma", "bf16"): "bf16_fma",
    ("vector_fp", "bf16"): "bf16_fma",
    ("alu", "int32"): "int32_add",
    ("alu", "uint32"): "int32_add",
    ("int_alu", "int32"): "int32_add",
    ("int_alu", "uint32"): "int32_add",
    ("int32_alu", "int32"): "int32_add",
    ("int32_alu", "uint32"): "int32_add",
    ("scalar_alu", "int32"): "int32_add",
    ("scalar_alu", "uint32"): "int32_add",
    ("addr", "int32"): "int32_add",
    ("addr", "uint32"): "int32_add",
    ("add", "int32"): "int32_add",
    ("add", "uint32"): "int32_add",
    ("sub", "int32"): "int32_add",
    ("sub", "uint32"): "int32_add",
    ("mul", "int32"): "int32_mul",
    ("mul", "uint32"): "int32_mul",
    ("bit_unpack", "int32"): "int32_bit_unpack",
    ("bit_unpack", "uint32"): "int32_bit_unpack",
    ("unpack", "int32"): "int32_bit_unpack",
    ("unpack", "uint32"): "int32_bit_unpack",
    ("int_unpack", "int32"): "int32_bit_unpack",
    ("int_unpack", "uint32"): "int32_bit_unpack",
    ("cvt", "bf16"): "cvt_bf16_to_f32",
    ("convert", "bf16"): "cvt_bf16_to_f32",
    ("cast", "bf16"): "cvt_bf16_to_f32",
    ("cvt", "fp16"): "cvt_f16_to_f32",
    ("convert", "fp16"): "cvt_f16_to_f32",
    ("cast", "fp16"): "cvt_f16_to_f32",
    ("sfu_exp", "fp32"): "sfu_exp2",
    ("exp", "fp32"): "sfu_exp2",
    ("exp2", "fp32"): "sfu_exp2",
    ("rsqrt", "fp32"): "sfu_rsqrt",
    ("sfu_rsq", "fp32"): "sfu_rsqrt",
    ("tanh", "fp32"): "sfu_tanh",
    ("gelu_tanh", "fp32"): "sfu_tanh",
}

UNMEASURED_COISSUE_ASSUMPTION = "unmeasured_coissue_conservative_serial"


def _dedupe_evidence_ids(eids: Sequence[str]) -> List[str]:
    seen: set[str] = set()
    ordered: List[str] = []
    for item in eids:
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            ordered.append(s)
    return ordered


def _is_finite_pos(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) > 0.0


def _is_finite_nonneg(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) >= 0.0


def _extract_curve_rows_as_dicts(curve: Any) -> List[Dict[str, Any]]:
    """Normalize CurvePayload or curve-like mapping rows into a list of plain dicts."""
    if isinstance(curve, CurvePayload):
        axis_names = [str(a["name"]) for a in curve.axes]
        output_names = [str(o["name"]) for o in curve.outputs]
        raw_rows = curve.rows
    elif isinstance(curve, Mapping) and "rows" in curve:
        axis_names = [str(a["name"]) for a in curve.get("axes", ())]
        output_names = [str(o["name"]) for o in curve.get("outputs", ())]
        raw_rows = curve.get("rows", ())
    else:
        return []

    col_names = axis_names + output_names
    out: List[Dict[str, Any]] = []
    for row in raw_rows:
        if isinstance(row, Mapping):
            out.append({str(k): v for k, v in row.items()})
        elif isinstance(row, (tuple, list)) and len(row) == len(col_names):
            out.append({col_names[idx]: row[idx] for idx in range(len(col_names))})
    return out


def _piecewise_linear_1d(points: Sequence[Tuple[float, float]], x: float) -> float:
    """Deterministic 1D piecewise-linear interpolation clamped to empirical endpoints."""
    if not points:
        raise ValueError("Cannot interpolate empty 1D point sequence")
    sorted_pts = sorted((float(px), float(py)) for px, py in points)
    # Collapse duplicate x coordinates by arithmetic mean
    merged: List[Tuple[float, float]] = []
    idx = 0
    while idx < len(sorted_pts):
        x0 = sorted_pts[idx][0]
        ys = [sorted_pts[idx][1]]
        idx += 1
        while idx < len(sorted_pts) and math.isclose(sorted_pts[idx][0], x0, rel_tol=1e-12, abs_tol=1e-12):
            ys.append(sorted_pts[idx][1])
            idx += 1
        merged.append((x0, sum(ys) / float(len(ys))))

    if x <= merged[0][0] or len(merged) == 1:
        return merged[0][1]
    if x >= merged[-1][0]:
        return merged[-1][1]

    for i in range(len(merged) - 1):
        xa, ya = merged[i]
        xb, yb = merged[i + 1]
        if xa <= x <= xb:
            span = xb - xa
            if span <= 0.0:
                return ya
            alpha = (x - xa) / span
            return ya + alpha * (yb - ya)
    return merged[-1][1]


def timer_frequency_ghz(hw: HardwareProfile) -> float:
    """Return canonical calibrated timer frequency in GHz from `hw.core["timebase"]`.

    Prefers directly calibrated timer frequencies (`clock64` vs device event / wall clock)
    over nominal reported shader clocks.
    """
    tb_ev: Optional[EvidenceValue] = hw.core.get("timebase")  # type: ignore[assignment]
    if tb_ev is not None:
        val = tb_ev.value
        unit_scale = _FREQ_UNIT_TO_GHZ.get(str(tb_ev.unit).strip().lower(), 1.0e-6)
        if _is_finite_pos(val):
            return float(val) * unit_scale
        if isinstance(val, Mapping):
            candidate_keys: Tuple[Tuple[str, float], ...] = (
                ("measured_timer_ghz", 1.0),
                ("calibrated_clock64_ghz", 1.0),
                ("measured_clock64_event_ghz", 1.0),
                ("measured_clock64_event_mhz", 1.0e-3),
                ("measured_clock64_event_khz", 1.0e-6),
                ("measured_timer_khz", 1.0e-6),
                ("measured_clock64_wall_ghz", 1.0),
                ("measured_clock64_wall_mhz", 1.0e-3),
                ("measured_clock64_wall_khz", 1.0e-6),
                ("effective_core_clock_ghz", 1.0),
                ("reported_shader_clock_ghz", 1.0),
                ("reported_shader_clock_mhz", 1.0e-3),
                ("reported_shader_clock_khz", 1.0e-6),
                ("reported_clock_khz", 1.0e-6),
            )
            for key, scale in candidate_keys:
                raw = val.get(key)
                if _is_finite_pos(raw):
                    return float(raw) * scale

    for fallback_key in ("instruction_latency", "instruction_rate", "matrix_modes"):
        ev = hw.core.get(fallback_key)
        if ev is not None and isinstance(ev.coverage, Mapping):
            for cov_k in ("calibrated_clock64_ghz", "effective_core_clock_ghz"):
                raw = ev.coverage.get(cov_k)
                if _is_finite_pos(raw):
                    return float(raw)

    raise ValueError("HardwareProfile.core['timebase'] does not contain a valid positive frequency")


def cycles_to_ns(cycles: float, hw: HardwareProfile, *, freq_ghz: Optional[float] = None) -> float:
    """Convert cycle-domain measurements to canonical nanoseconds (`ns = cycles / f_GHz`)."""
    if cycles < 0.0 or not math.isfinite(cycles):
        raise ValueError(f"cycles must be finite and >= 0, got {cycles!r}")
    ghz = float(freq_ghz) if freq_ghz is not None else timer_frequency_ghz(hw)
    if ghz <= 0.0 or not math.isfinite(ghz):
        raise ValueError(f"Timer frequency GHz must be finite and > 0, got {ghz!r}")
    return float(cycles) / ghz


def _probe_clock_ghz(ev: Optional[EvidenceValue], hw: HardwareProfile) -> float:
    if ev is not None and isinstance(ev.coverage, Mapping):
        for key in ("effective_core_clock_ghz", "calibrated_clock64_ghz"):
            raw = ev.coverage.get(key)
            if _is_finite_pos(raw):
                return float(raw)
    return timer_frequency_ghz(hw)


def _known_coissue_families(hw: HardwareProfile) -> Tuple[str, ...]:
    ev = hw.core.get("coissue_envelope")
    if ev is None or not isinstance(ev.value, Mapping):
        return ()
    pairs = ev.value.get("pairs")
    if not isinstance(pairs, Mapping):
        return ()
    seen: List[str] = []
    for p_entry in pairs.values():
        if isinstance(p_entry, Mapping):
            for fk in ("family_a", "family_b"):
                fam = p_entry.get(fk)
                if isinstance(fam, str) and fam and fam not in seen:
                    seen.append(fam)
    return tuple(seen)


def _canonicalize_coissue_family(raw_family: str, known_families: Sequence[str]) -> str:
    """Map an instruction family label onto an exact canonical co-issue family (zero prefix/substring guessing)."""
    clean = raw_family.strip()
    if not clean:
        return "unknown"
    for kf in known_families:
        if clean == kf:
            return kf
    low = clean.lower()
    for kf in known_families:
        if low == kf.lower():
            return kf

    mapped = _CANONICAL_COISSUE_FAMILY_MAP.get(low)
    if mapped is not None:
        mapped_low = mapped.lower()
        for kf in known_families:
            if kf.lower() == mapped_low:
                return kf
        return mapped

    return clean


def _infer_coissue_family_for_entry(
    resolved_key: str,
    category: str,
    is_matrix: bool,
    hw: HardwareProfile,
) -> str:
    known = _known_coissue_families(hw)
    key_clean = resolved_key.strip()
    direct = _canonicalize_coissue_family(key_clean, known)
    if direct != key_clean or direct in known:
        return direct
    if is_matrix:
        return _canonicalize_coissue_family(f"mma_{key_clean}", known)
    cat_low = category.strip().lower()
    if cat_low == "vector_fp":
        return _canonicalize_coissue_family(f"vfma_{key_clean}", known)
    if cat_low == "sfu":
        return _canonicalize_coissue_family(f"sfu_{key_clean}", known)
    if cat_low == "integer_unpack":
        return _canonicalize_coissue_family("int32_unpack", known)
    if cat_low == "conversion":
        return _canonicalize_coissue_family(f"cvt_{key_clean}", known)
    if cat_low == "integer":
        return _canonicalize_coissue_family("int32_alu", known)
    return direct


_TILE_SUFFIX_DTYPE_RE = re.compile(r"^\d+x\d+x\d+([a-z0-9]+)$")


def _tokenize_mode_key(mode_key: str) -> Tuple[str, ...]:
    return tuple(tok for tok in re.split(r"[^a-z0-9]+", mode_key.strip().lower()) if tok)


def _extract_canonical_dtypes_from_text(raw_text: str) -> Set[str]:
    out: Set[str] = set()
    for tok in _tokenize_mode_key(raw_text):
        if tok in _CANONICAL_DTYPE_MAP:
            out.add(_CANONICAL_DTYPE_MAP[tok])
        elif tok == "e4m3":
            out.add("fp8_e4m3")
        elif tok == "e5m2":
            out.add("fp8_e5m2")
        else:
            m = _TILE_SUFFIX_DTYPE_RE.match(tok)
            if m and m.group(1) in _CANONICAL_DTYPE_MAP:
                out.add(_CANONICAL_DTYPE_MAP[m.group(1)])
    return out


def _is_dtype_compatible_with_declared_set(
    dt_canon: str,
    declared: Set[str],
    *,
    allow_same_width_int_sign: bool = False,
) -> bool:
    if not declared:
        return True
    allowed = set(declared)
    if "fp8" in allowed:
        allowed.update({"fp8", "fp8_e4m3", "fp8_e5m2"})
    if dt_canon == "fp8" and ("fp8_e4m3" in allowed or "fp8_e5m2" in allowed):
        return True
    if allow_same_width_int_sign:
        for s_dt, u_dt in (("int32", "uint32"), ("int64", "uint64"), ("int16", "uint16")):
            if s_dt in allowed or u_dt in allowed:
                allowed.update({s_dt, u_dt})
    return dt_canon in allowed


def _is_matrix_entry_dtype_compatible(
    dt_canon: str,
    mode_key: str,
    mode_entry: Mapping[str, Any],
) -> bool:
    raw_in_dt = str(mode_entry.get("input_dtype") or "").strip().lower()
    if raw_in_dt:
        declared = _extract_canonical_dtypes_from_text(raw_in_dt)
    else:
        declared = _extract_canonical_dtypes_from_text(mode_key) | _extract_canonical_dtypes_from_text(
            str(mode_entry.get("isa_mnemonic") or "")
        )
    return _is_dtype_compatible_with_declared_set(
        dt_canon,
        declared,
        allow_same_width_int_sign=False,
    )


def _is_simt_entry_dtype_compatible(
    dt_canon: str,
    entry_key: str,
    entry: Mapping[str, Any],
) -> bool:
    raw_dt = str(entry.get("dtype") or entry.get("input_dtype") or "").strip().lower()
    declared = (
        _extract_canonical_dtypes_from_text(raw_dt)
        if raw_dt
        else _extract_canonical_dtypes_from_text(entry_key)
    )
    cat_low = str(entry.get("category") or "").strip().lower()
    allow_int_sign = cat_low in {"integer", "integer_unpack"} or (
        not cat_low and bool(declared) and declared <= {"int32", "uint32", "int64", "uint64", "int16", "uint16"}
    )
    return _is_dtype_compatible_with_declared_set(
        dt_canon,
        declared,
        allow_same_width_int_sign=allow_int_sign,
    )


def _match_matrix_mode(
    op_class: str,
    dtype: str,
    modes_map: Mapping[str, Any],
) -> Tuple[Optional[str], Optional[Mapping[str, Any]]]:
    op_low = op_class.strip().lower()
    dt_raw = dtype.strip().lower()
    dt_canon = _CANONICAL_DTYPE_MAP.get(dt_raw, dt_raw)

    # Reject self-contradictory (op_class, dtype) pairs up front (e.g. "mma_bf16" with dtype="fp8")
    op_declared_dtypes = _extract_canonical_dtypes_from_text(op_low)
    if op_declared_dtypes and not _is_dtype_compatible_with_declared_set(
        dt_canon,
        op_declared_dtypes,
        allow_same_width_int_sign=False,
    ):
        return None, None

    # 1. Exact key or ISA mnemonic match (strictly verified against declared matrix entry dtype!)
    for k, v in modes_map.items():
        if not isinstance(v, Mapping):
            continue
        mnem = str(v.get("isa_mnemonic", "")).strip().lower()
        if k.lower() == op_low or (mnem and mnem == op_low):
            if not _is_matrix_entry_dtype_compatible(dt_canon, str(k), v):
                return None, None
            return str(k), v

    # 2. Explicit fp8 request in op_class or dtype
    op_tokens = _tokenize_mode_key(op_low)
    if any(t in {"fp8", "f8", "e4m3", "e5m2"} for t in op_tokens) or dt_canon.startswith("fp8"):
        for k, v in modes_map.items():
            if not isinstance(v, Mapping):
                continue
            in_dt = _CANONICAL_DTYPE_MAP.get(str(v.get("input_dtype", "")).strip().lower(), "")
            k_toks = _tokenize_mode_key(str(k))
            if (
                in_dt in {"fp8", "fp8_e4m3", "fp8_e5m2"} or any(t in {"fp8", "f8"} for t in k_toks)
            ) and _is_matrix_entry_dtype_compatible(dt_canon, str(k), v):
                return str(k), v
        return None, None

    # 3. Generic matrix op ("mma", "matrix", etc.) matched strictly by exact canonical input_dtype
    if op_low not in {"mma", "matrix", "tensor", "wgmma", "mfma"}:
        return None, None

    dt_equiv = set(_MATRIX_DTYPE_EQUIVALENTS.get(dt_canon, (dt_canon,)))
    best_key: Optional[str] = None
    best_entry: Optional[Mapping[str, Any]] = None
    best_rate = -1.0
    for k, v in modes_map.items():
        if not isinstance(v, Mapping):
            continue
        raw_in_dt = str(v.get("input_dtype", "")).strip().lower()
        in_dt = _CANONICAL_DTYPE_MAP.get(raw_in_dt, raw_in_dt) if raw_in_dt else ""
        k_toks = set(_tokenize_mode_key(str(k)))
        matched = (bool(in_dt) and in_dt == dt_canon) or (not in_dt and bool(k_toks & dt_equiv))
        if matched and _is_matrix_entry_dtype_compatible(dt_canon, str(k), v):
            rate = float(v.get("ops_per_cycle_per_cu") or 0.0)
            if best_entry is None or rate > best_rate:
                best_key = str(k)
                best_entry = v
                best_rate = rate

    return best_key, best_entry


def _match_instruction_rate_entry(
    op_class: str,
    dtype: str,
    rate_map: Mapping[str, Any],
    lat_map: Mapping[str, Any],
) -> Tuple[Optional[str], Optional[Mapping[str, Any]], Optional[Mapping[str, Any]], bool]:
    """Resolve SIMT instruction rate & latency records strictly via exact key or canonical table.

    Zero cross-width integer substitutions, zero FP32 arithmetic fallbacks, and zero
    unknown-SFU substitutions. Even exact key matches must pass canonical dtype validation.
    Returns `(resolved_key, rate_entry, lat_entry, is_inferred_alias)`.
    """
    op_low = op_class.strip().lower()
    dt_raw = dtype.strip().lower()
    dt_canon = _CANONICAL_DTYPE_MAP.get(dt_raw, dt_raw)

    # 1. Exact key match in HardwareProfile.core["instruction_rate"] (strictly dtype-checked!)
    for k, v in rate_map.items():
        if k.lower() == op_low and isinstance(v, Mapping):
            if not _is_simt_entry_dtype_compatible(dt_canon, str(k), v):
                return None, None, None, False
            lat_e = lat_map.get(k) if isinstance(lat_map.get(k), Mapping) else None
            return str(k), v, lat_e, False

    # 2. Exact canonical (op_class, canonical_dtype) table lookup
    cand = _CANONICAL_SIMT_OP_TABLE.get((op_low, dt_canon))
    if cand is not None:
        for k, v in rate_map.items():
            if k.lower() == cand.lower() and isinstance(v, Mapping):
                if not _is_simt_entry_dtype_compatible(dt_canon, str(k), v):
                    return None, None, None, False
                lat_e = lat_map.get(k) if isinstance(lat_map.get(k), Mapping) else None
                return str(k), v, lat_e, (cand.lower() != op_low)

    return None, None, None, False


def lookup_instruction_service(group: InstructionGroup, hw: HardwareProfile) -> Dict[str, Any]:
    """Resolve calibrated throughput and dependent latency for one `InstructionGroup`.

    Strictly matches count/rate unit semantics across `instruction_rate`,
    `instruction_latency`, `matrix_modes`, `shuffle_cost`, and `shared_access_profile`:
      - `lane_step` / `bundle_call` -> P20 `ops_per_cycle_per_cu` / `ns_per_lane_op`
      - `math_op` -> P20 `math_ops_per_cycle_per_cu`
      - `matrix_math_op` -> P21 `ops_per_cycle_per_cu` / `sustained_tflops_or_tops`
      - `matrix_wave_inst` -> P21 `wave_insts_per_cycle_per_cu`
      - `wave_op` -> P11 wave-level shuffle/barrier service rates
    """
    cu_count = hw.compute_unit_count or 1
    wave_width = float(hw.wave_width or 64)
    op_low = group.op_class.strip().lower()
    uk = group.unit_kind

    rate_ev = hw.core.get("instruction_rate")
    lat_ev = hw.core.get("instruction_latency")
    mma_ev = hw.core.get("matrix_modes")
    rate_map = rate_ev.value if (rate_ev is not None and isinstance(rate_ev.value, Mapping)) else {}
    lat_map = lat_ev.value if (lat_ev is not None and isinstance(lat_ev.value, Mapping)) else {}
    mma_map = mma_ev.value if (mma_ev is not None and isinstance(mma_ev.value, Mapping)) else {}

    # 1. Wave-level synchronization ops (shuffle / barrier)
    if uk == "wave_op" or op_low in {"shuffle", "shfl", "subgroup_shuffle"}:
        if "barrier" in op_low or "sync" in op_low:
            b_waves = int(group.active_waves_per_cta or 1)
            b_ns, b_eids = lookup_barrier_ns(max(1, b_waves), hw)
            freq_ghz = timer_frequency_ghz(hw)
            rate_per_ns = (1.0 / b_ns) if b_ns > 0.0 else None
            return {
                "supported": True,
                "support": "supported",
                "status": "measured",
                "resolved_op": "cta_barrier",
                "coissue_family": "barrier",
                "unit_kind": uk,
                "is_atomic_bundle": False,
                "rate_per_cycle_per_cu": (rate_per_ns / freq_ghz) if rate_per_ns is not None else None,
                "rate_per_ns_per_cu": rate_per_ns,
                "ns_per_unit_per_cu": b_ns,
                "ns_per_lane_op": None,
                "wave_units_multiplier": 1.0,
                "wave_service_ns_per_cu": group.count_per_wave * b_ns,
                "latency_ns": b_ns,
                "serial_chain_ns": float(group.dependency_depth) * b_ns,
                "math_ops_per_step": 0.0,
                "evidence_ids": b_eids,
                "reason": None,
            }

        shfl_ev = hw.core.get("shuffle_cost")
        rows = _extract_curve_rows_as_dicts(shfl_ev.value if shfl_ev is not None else None)
        if not rows:
            return {
                "supported": False,
                "support": "unsupported",
                "status": "unknown",
                "coverage_status": "unsupported",
                "resolved_op": group.op_class,
                "coissue_family": "sync_shuffle",
                "unit_kind": uk,
                "is_atomic_bundle": False,
                "rate_per_cycle_per_cu": None,
                "rate_per_ns_per_cu": None,
                "ns_per_unit_per_cu": None,
                "ns_per_lane_op": None,
                "wave_units_multiplier": 1.0,
                "wave_service_ns_per_cu": None,
                "latency_ns": None,
                "serial_chain_ns": None,
                "math_ops_per_step": 0.0,
                "evidence_ids": [],
                "reason": "Missing shuffle_cost rows in HardwareProfile",
            }
        freq_ghz = timer_frequency_ghz(hw)
        target_w = float(hw.wave_width or 64)
        rate_cyc = _piecewise_linear_1d(
            [(float(r["subgroup_width"]), float(r["cu_shuffles_per_cycle_clock64"])) for r in rows],
            target_w,
        )
        if all("dependent_latency_ns" in r and _is_finite_pos(r["dependent_latency_ns"]) for r in rows):
            lat_ns = _piecewise_linear_1d(
                [(float(r["subgroup_width"]), float(r["dependent_latency_ns"])) for r in rows],
                target_w,
            )
        else:
            lat_cyc = _piecewise_linear_1d(
                [(float(r["subgroup_width"]), float(r["dependent_latency_clock64_cycles"])) for r in rows],
                target_w,
            )
            lat_ns = cycles_to_ns(lat_cyc, hw, freq_ghz=freq_ghz)
        rate_ns = rate_cyc * freq_ghz
        ns_per_wave_op = 1.0 / rate_ns
        eids = _dedupe_evidence_ids(shfl_ev.evidence_ids if shfl_ev is not None else ())
        return {
            "supported": True,
            "support": "supported",
            "status": shfl_ev.status if shfl_ev is not None else "measured",
            "resolved_op": "subgroup_shuffle",
            "coissue_family": "sync_shuffle",
            "unit_kind": uk,
            "is_atomic_bundle": False,
            "rate_per_cycle_per_cu": rate_cyc,
            "rate_per_ns_per_cu": rate_ns,
            "ns_per_unit_per_cu": ns_per_wave_op,
            "ns_per_lane_op": None,
            "wave_units_multiplier": 1.0,
            "wave_service_ns_per_cu": group.count_per_wave * ns_per_wave_op,
            "latency_ns": lat_ns,
            "serial_chain_ns": float(group.dependency_depth) * lat_ns,
            "math_ops_per_step": 1.0,
            "evidence_ids": eids,
            "reason": None,
        }

    # 2. Shared-memory explicit instruction groups
    if op_low in {"shared_load", "shared_store", "smem_load", "smem_store", "lds", "sts"}:
        smem_ev = hw.core.get("shared_access_profile")
        if smem_ev is None or not isinstance(smem_ev.value, Mapping):
            return {
                "supported": False,
                "support": "unsupported",
                "status": "unknown",
                "coverage_status": "unsupported",
                "resolved_op": group.op_class,
                "coissue_family": "shared_mem",
                "unit_kind": uk,
                "is_atomic_bundle": False,
                "rate_per_cycle_per_cu": None,
                "rate_per_ns_per_cu": None,
                "ns_per_unit_per_cu": None,
                "ns_per_lane_op": None,
                "wave_units_multiplier": wave_width,
                "wave_service_ns_per_cu": None,
                "latency_ns": None,
                "serial_chain_ns": None,
                "math_ops_per_step": 0.0,
                "evidence_ids": [],
                "reason": "Missing shared_access_profile in HardwareProfile",
            }
        sval = smem_ev.value
        elem_bytes = max(1.0, dtype_bitwidth(group.dtype) / 8.0)
        freq_ghz = timer_frequency_ghz(hw)
        if elem_bytes >= 16.0 and _is_finite_pos(sval.get("streaming_lds_b128_device_gbps")):
            bytes_per_ns_cu = float(sval["streaming_lds_b128_device_gbps"]) / float(cu_count)
            bytes_per_cyc_cu = float(sval.get("streaming_lds_b128_bytes_per_cycle_per_cu") or (bytes_per_ns_cu / freq_ghz))
            slot_bytes = elem_bytes
        elif _is_finite_pos(sval.get("streaming_lds_b32_device_gbps")):
            bytes_per_ns_cu = float(sval["streaming_lds_b32_device_gbps"]) / float(cu_count)
            bytes_per_cyc_cu = float(sval.get("streaming_lds_b32_bytes_per_cycle_per_cu") or (bytes_per_ns_cu / freq_ghz))
            # Sub-32-bit scalar shared reads/writes still occupy one 4-byte bank word port per lane
            slot_bytes = max(4.0, elem_bytes)
        else:
            bytes_per_cyc_cu = float(sval.get("streaming_lds_b32_bytes_per_cycle_per_cu") or 32.0)
            bytes_per_ns_cu = bytes_per_cyc_cu * freq_ghz
            slot_bytes = max(4.0, elem_bytes)

        lane_ops_per_ns_cu = bytes_per_ns_cu / slot_bytes
        lane_ops_per_cyc_cu = bytes_per_cyc_cu / slot_bytes
        ns_per_lane = 1.0 / lane_ops_per_ns_cu
        if _is_finite_pos(sval.get("pointer_chase_latency_ns")):
            lat_ns = float(sval["pointer_chase_latency_ns"])
        else:
            lat_ns = cycles_to_ns(float(sval.get("pointer_chase_latency_clock64_cycles") or 40.0), hw, freq_ghz=freq_ghz)

        single_wave_load_ns = 0.0
        bcurve = sval.get("bank_stride_curve")
        if isinstance(bcurve, Mapping) and isinstance(bcurve.get("rows"), Sequence):
            sw_cycs = [
                float(r["single_wave_cycles_per_load"])
                for r in bcurve["rows"]
                if isinstance(r, Mapping) and _is_finite_pos(r.get("single_wave_cycles_per_load"))
            ]
            if sw_cycs:
                single_wave_load_ns = cycles_to_ns(min(sw_cycs), hw, freq_ghz=freq_ghz)

        co_fam = _canonicalize_coissue_family("SMEM_load", _known_coissue_families(hw))
        mult = wave_width if uk in {"lane_step", "bundle_call"} else 1.0
        serial_ns = max(
            float(group.dependency_depth) * lat_ns,
            float(group.count_per_wave) * single_wave_load_ns,
        )
        return {
            "supported": True,
            "support": "supported",
            "status": smem_ev.status,
            "resolved_op": "shared_access",
            "coissue_family": co_fam,
            "unit_kind": uk,
            "is_atomic_bundle": False,
            "rate_per_cycle_per_cu": lane_ops_per_cyc_cu,
            "rate_per_ns_per_cu": lane_ops_per_ns_cu,
            "ns_per_unit_per_cu": ns_per_lane,
            "ns_per_lane_op": ns_per_lane,
            "wave_units_multiplier": mult,
            "wave_service_ns_per_cu": (group.count_per_wave * mult) * ns_per_lane,
            "latency_ns": lat_ns,
            "serial_chain_ns": serial_ns,
            "math_ops_per_step": 1.0,
            "evidence_ids": _dedupe_evidence_ids(smem_ev.evidence_ids),
            "reason": None,
        }

    # 3. Matrix modes (`matrix_wave_inst`, `matrix_math_op`, or op_class matching matrix_modes)
    is_matrix_query = (
        uk in {"matrix_wave_inst", "matrix_math_op"}
        or op_low in {k.lower() for k in mma_map}
        or op_low.startswith(("mma", "matrix", "wgmma", "mfma", "tensor"))
        or "mma" in op_low
    )
    if is_matrix_query:
        m_key, m_entry = _match_matrix_mode(group.op_class, group.dtype, mma_map)
        if m_key is None or m_entry is None:
            eids = _dedupe_evidence_ids(mma_ev.evidence_ids if mma_ev is not None else ())
            return {
                "supported": False,
                "support": "unsupported",
                "status": "unknown",
                "coverage_status": "unsupported",
                "resolved_op": group.op_class,
                "coissue_family": _infer_coissue_family_for_entry(group.op_class, "matrix", True, hw),
                "unit_kind": uk,
                "is_atomic_bundle": False,
                "rate_per_cycle_per_cu": None,
                "rate_per_ns_per_cu": None,
                "ns_per_unit_per_cu": None,
                "ns_per_lane_op": None,
                "wave_units_multiplier": 1.0,
                "wave_service_ns_per_cu": None,
                "latency_ns": None,
                "serial_chain_ns": None,
                "math_ops_per_step": None,
                "evidence_ids": eids,
                "reason": f"No matrix mode in HardwareProfile matches op_class={group.op_class!r}, dtype={group.dtype!r}",
            }

        support_str = str(m_entry.get("support", "supported"))
        entry_eids = _dedupe_evidence_ids(
            tuple(m_entry.get("evidence_ids") or ()) or (mma_ev.evidence_ids if mma_ev is not None else ())
        )
        co_fam = _infer_coissue_family_for_entry(m_key, "matrix", True, hw)
        if support_str != "supported":
            return {
                "supported": False,
                "support": support_str,
                "status": str(m_entry.get("status", "measured")),
                "coverage_status": "unsupported",
                "resolved_op": m_key,
                "coissue_family": co_fam,
                "unit_kind": uk,
                "is_atomic_bundle": False,
                "rate_per_cycle_per_cu": None,
                "rate_per_ns_per_cu": None,
                "ns_per_unit_per_cu": None,
                "ns_per_lane_op": None,
                "wave_units_multiplier": 1.0,
                "wave_service_ns_per_cu": None,
                "latency_ns": None,
                "serial_chain_ns": None,
                "math_ops_per_step": None,
                "evidence_ids": entry_eids,
                "reason": m_entry.get("reason") or f"Matrix mode {m_key!r} is marked {support_str!r}",
            }

        freq_ghz = _probe_clock_ghz(mma_ev, hw)
        math_ops_per_inst = float(m_entry.get("math_ops_per_wave_inst") or 1.0)
        ops_per_cyc_cu = float(m_entry["ops_per_cycle_per_cu"])
        wave_insts_per_cyc_cu = float(
            m_entry.get("wave_insts_per_cycle_per_cu") or (ops_per_cyc_cu / math_ops_per_inst)
        )

        # Prefer direct ops/s (`sustained_tflops_or_tops`) without redundant clock conversion
        if _is_finite_pos(m_entry.get("sustained_tflops_or_tops")):
            math_ops_per_ns_cu = (float(m_entry["sustained_tflops_or_tops"]) * 1000.0) / float(cu_count)
            wave_insts_per_ns_cu = math_ops_per_ns_cu / math_ops_per_inst
        else:
            math_ops_per_ns_cu = ops_per_cyc_cu * freq_ghz
            wave_insts_per_ns_cu = wave_insts_per_cyc_cu * freq_ghz

        if _is_finite_pos(m_entry.get("dependent_latency_ns")):
            lat_ns = float(m_entry["dependent_latency_ns"])
        else:
            lat_ns = cycles_to_ns(float(m_entry["dependent_latency_cycles"]), hw, freq_ghz=freq_ghz)

        if uk in {"matrix_math_op", "math_op"}:
            rate_cyc = ops_per_cyc_cu
            rate_ns = math_ops_per_ns_cu
        else:
            # matrix_wave_inst (or default wave-level matrix instruction count)
            rate_cyc = wave_insts_per_cyc_cu
            rate_ns = wave_insts_per_ns_cu

        ns_per_unit = 1.0 / rate_ns
        return {
            "supported": True,
            "support": "supported",
            "status": str(m_entry.get("status", "measured")),
            "resolved_op": m_key,
            "coissue_family": co_fam,
            "unit_kind": uk,
            "is_atomic_bundle": False,
            "rate_per_cycle_per_cu": rate_cyc,
            "rate_per_ns_per_cu": rate_ns,
            "ns_per_unit_per_cu": ns_per_unit,
            "ns_per_lane_op": None,
            "wave_units_multiplier": 1.0,
            "wave_service_ns_per_cu": group.count_per_wave * ns_per_unit,
            "latency_ns": lat_ns,
            "serial_chain_ns": float(group.dependency_depth) * lat_ns,
            "math_ops_per_step": math_ops_per_inst,
            "evidence_ids": entry_eids,
            "reason": None,
        }

    # 4. SIMT vector / scalar / SFU / conversion instructions (P20 `instruction_rate` + `instruction_latency`)
    r_key, r_entry, l_entry, is_alias = _match_instruction_rate_entry(
        group.op_class,
        group.dtype,
        rate_map,
        lat_map,
    )
    if r_key is None or r_entry is None:
        return {
            "supported": False,
            "support": "unsupported",
            "status": "unknown",
            "coverage_status": "unsupported",
            "resolved_op": group.op_class,
            "coissue_family": _canonicalize_coissue_family(group.op_class, _known_coissue_families(hw)),
            "unit_kind": uk,
            "is_atomic_bundle": uk == "bundle_call",
            "rate_per_cycle_per_cu": None,
            "rate_per_ns_per_cu": None,
            "ns_per_unit_per_cu": None,
            "ns_per_lane_op": None,
            "wave_units_multiplier": wave_width if uk in {"lane_step", "bundle_call"} else 1.0,
            "wave_service_ns_per_cu": None,
            "latency_ns": None,
            "serial_chain_ns": None,
            "math_ops_per_step": None,
            "evidence_ids": [],
            "reason": f"Unsupported or unknown instruction op_class={group.op_class!r} (dtype={group.dtype!r})",
        }

    support_str = str(r_entry.get("support", "supported"))
    eids_raw: List[str] = list(r_entry.get("evidence_ids") or ())
    if l_entry is not None:
        eids_raw.extend(l_entry.get("evidence_ids") or ())
    if not eids_raw and rate_ev is not None:
        eids_raw.extend(rate_ev.evidence_ids)
    entry_eids = _dedupe_evidence_ids(eids_raw)

    category = str(r_entry.get("category") or (l_entry.get("category") if l_entry is not None else "vector_fp"))
    co_fam = _infer_coissue_family_for_entry(r_key, category, False, hw)
    is_bundle = bool(uk == "bundle_call" or "tanh" in r_key.lower() or r_entry.get("is_bundle", False))

    if support_str != "supported":
        return {
            "supported": False,
            "support": support_str,
            "status": str(r_entry.get("status", "measured")),
            "coverage_status": "unsupported",
            "resolved_op": r_key,
            "coissue_family": co_fam,
            "unit_kind": uk,
            "is_atomic_bundle": is_bundle,
            "rate_per_cycle_per_cu": None,
            "rate_per_ns_per_cu": None,
            "ns_per_unit_per_cu": None,
            "ns_per_lane_op": None,
            "wave_units_multiplier": wave_width if uk in {"lane_step", "bundle_call"} else 1.0,
            "wave_service_ns_per_cu": None,
            "latency_ns": None,
            "serial_chain_ns": None,
            "math_ops_per_step": None,
            "evidence_ids": entry_eids,
            "reason": r_entry.get("reason") or f"Instruction mode {r_key!r} is marked {support_str!r}",
        }

    freq_ghz = _probe_clock_ghz(rate_ev, hw)
    lane_steps_per_cyc_cu = float(r_entry["ops_per_cycle_per_cu"])
    math_ops_per_step = float(r_entry.get("math_ops_per_step") or 1.0)
    math_ops_per_cyc_cu = float(
        r_entry.get("math_ops_per_cycle_per_cu") or (lane_steps_per_cyc_cu * math_ops_per_step)
    )

    # Prefer direct time-domain probe rates (`sustained_gops_per_s`, `sustained_tflops_or_tops`)
    if _is_finite_pos(r_entry.get("sustained_gops_per_s")):
        lane_steps_per_ns_cu = float(r_entry["sustained_gops_per_s"]) / float(cu_count)
    else:
        lane_steps_per_ns_cu = lane_steps_per_cyc_cu * freq_ghz

    if _is_finite_pos(r_entry.get("sustained_tflops_or_tops")):
        math_ops_per_ns_cu = (float(r_entry["sustained_tflops_or_tops"]) * 1000.0) / float(cu_count)
    else:
        math_ops_per_ns_cu = math_ops_per_cyc_cu * freq_ghz

    # If a non-FMA single math op alias (add/mul/sub) was mapped to an FMA pipe entry, 1 math_op == 1 lane_step
    is_non_fma_single_op = op_low in {"add", "mul", "sub"} and math_ops_per_step > 1.0
    if is_non_fma_single_op:
        eff_math_ops_per_cyc_cu = lane_steps_per_cyc_cu
        eff_math_ops_per_ns_cu = lane_steps_per_ns_cu
        eff_math_ops_per_step = 1.0
    else:
        eff_math_ops_per_cyc_cu = math_ops_per_cyc_cu
        eff_math_ops_per_ns_cu = math_ops_per_ns_cu
        eff_math_ops_per_step = math_ops_per_step

    ns_per_lane_op = 1.0 / lane_steps_per_ns_cu

    lat_ns: float
    if l_entry is not None and _is_finite_pos(l_entry.get("latency_ns")):
        lat_ns = float(l_entry["latency_ns"])
    elif l_entry is not None and _is_finite_pos(l_entry.get("latency_cycles")):
        lat_freq = _probe_clock_ghz(lat_ev, hw)
        lat_ns = cycles_to_ns(float(l_entry["latency_cycles"]), hw, freq_ghz=lat_freq)
    else:
        # Minimal 1-wave issue lower bound when latency table omits entry
        lat_ns = wave_width * ns_per_lane_op

    if uk == "math_op":
        rate_cyc = eff_math_ops_per_cyc_cu
        rate_ns = eff_math_ops_per_ns_cu
        ns_per_unit = 1.0 / rate_ns
        wave_mult = 1.0
    else:
        # `lane_step` or `bundle_call`: `count_per_wave` counts SIMT wave steps (each executing `wave_width` lane ops)
        rate_cyc = lane_steps_per_cyc_cu
        rate_ns = lane_steps_per_ns_cu
        ns_per_unit = ns_per_lane_op
        wave_mult = wave_width

    status_str = "inferred" if is_alias else str(r_entry.get("status", "measured"))
    return {
        "supported": True,
        "support": "supported",
        "status": status_str,
        "resolved_op": r_key,
        "coissue_family": co_fam,
        "unit_kind": uk,
        "is_atomic_bundle": is_bundle,
        "rate_per_cycle_per_cu": rate_cyc,
        "rate_per_ns_per_cu": rate_ns,
        "ns_per_unit_per_cu": ns_per_unit,
        "ns_per_lane_op": ns_per_lane_op,
        "wave_units_multiplier": wave_mult,
        "wave_service_ns_per_cu": (group.count_per_wave * wave_mult) * ns_per_unit,
        "latency_ns": lat_ns,
        "serial_chain_ns": float(group.dependency_depth) * lat_ns,
        "math_ops_per_step": eff_math_ops_per_step,
        "evidence_ids": entry_eids,
        "reason": None,
    }


def _lookup_pair_chi(
    fam_u: str,
    t_u_ns: float,
    fam_v: str,
    t_v_ns: float,
    pairs_map: Mapping[str, Any],
) -> Optional[Tuple[float, List[str]]]:
    """Interpolate `chi_AB(r)` against measured solo-time ratios `r = T_A / T_B`.

    Preserves `chi > 1.0` (super-additive co-issue interference) without upper clamping,
    and clamps only tiny negative noise below 0.0 so `T_AB >= max(T_A, T_B)`.
    """
    if t_u_ns <= 0.0 or t_v_ns <= 0.0:
        return 0.0, []

    matched_entry: Optional[Mapping[str, Any]] = None
    oriented_ta = t_u_ns
    oriented_tb = t_v_ns

    for p_entry in pairs_map.values():
        if not isinstance(p_entry, Mapping):
            continue
        if str(p_entry.get("support", "supported")) != "supported":
            continue
        fa = str(p_entry.get("family_a", ""))
        fb = str(p_entry.get("family_b", ""))
        if fa == fam_u and fb == fam_v:
            matched_entry = p_entry
            oriented_ta = t_u_ns
            oriented_tb = t_v_ns
            break
        if fa == fam_v and fb == fam_u:
            matched_entry = p_entry
            oriented_ta = t_v_ns
            oriented_tb = t_u_ns
            break

    if matched_entry is None:
        return None

    eids = _dedupe_evidence_ids(matched_entry.get("evidence_ids") or ())
    ratios_map = matched_entry.get("ratios")
    log_pts: List[Tuple[float, float]] = []
    if isinstance(ratios_map, Mapping):
        for r_label, r_rec in ratios_map.items():
            if not isinstance(r_rec, Mapping):
                continue
            chi_val = r_rec.get("chi_AB")
            if chi_val is None or not isinstance(chi_val, (int, float)) or isinstance(chi_val, bool):
                continue
            ta_meas = r_rec.get("T_A_us")
            tb_meas = r_rec.get("T_B_us")
            if _is_finite_pos(ta_meas) and _is_finite_pos(tb_meas):
                r_coord = float(ta_meas) / float(tb_meas)
            elif _is_finite_pos(r_rec.get("ra")) and _is_finite_pos(r_rec.get("rb")):
                r_coord = float(r_rec["ra"]) / float(r_rec["rb"])
            else:
                parts = str(r_label).split(":")
                if len(parts) == 2 and _is_finite_pos(float(parts[0])) and _is_finite_pos(float(parts[1])):
                    r_coord = float(parts[0]) / float(parts[1])
                else:
                    r_coord = 1.0
            log_pts.append((math.log(r_coord), float(chi_val)))

    if log_pts:
        query_log_r = math.log(oriented_ta / oriented_tb)
        chi_raw = _piecewise_linear_1d(log_pts, query_log_r)
    elif isinstance(matched_entry.get("chi_AB_at_1_to_1"), (int, float)):
        chi_raw = float(matched_entry["chi_AB_at_1_to_1"])
    else:
        return None

    # Never clamp above 1.0 (explicitly preserves chi > 1.0 interference); prevent negative noise < 0
    return max(0.0, chi_raw), eids


def combine_coissue_ns(
    family_times_ns: Mapping[str, float],
    hw: HardwareProfile,
) -> Tuple[float, List[str]]:
    """Combine concurrent instruction-family service demands using `hw.core["coissue_envelope"]`.

    - For 2 families: `T_AB = max(T_A, T_B) + chi_AB(r) * min(T_A, T_B)` with `r = T_A / T_B`
      interpolated against measured solo-time ratios, preserving `chi > 1.0`.
    - For pairs NOT present in `hw.core["coissue_envelope"]`: uses conservative explicit `chi = 1.0`
      (serialized unless measured overlap exists) and records `unmeasured_coissue_conservative_serial`.
    - For >= 3 families: iterative strongest-coupled cluster combination (k - 1 resource merges,
      never summing all k*(k-1)/2 pairwise penalties repeatedly).
    """
    known_families = _known_coissue_families(hw)
    co_ev = hw.core.get("coissue_envelope")
    pairs_map: Mapping[str, Any] = {}
    if co_ev is not None and isinstance(co_ev.value, Mapping):
        raw_pairs = co_ev.value.get("pairs")
        if isinstance(raw_pairs, Mapping):
            pairs_map = raw_pairs

    # Aggregate non-zero times by canonical co-issue family (same family shares pipe -> sums with chi=1)
    aggregated: Dict[str, float] = {}
    for raw_fam, raw_t in family_times_ns.items():
        if not _is_finite_nonneg(raw_t):
            raise ValueError(f"family_times_ns[{raw_fam!r}] must be finite and >= 0, got {raw_t!r}")
        t_val = float(raw_t)
        if t_val <= 0.0:
            continue
        canon_fam = _canonicalize_coissue_family(str(raw_fam), known_families)
        aggregated[canon_fam] = aggregated.get(canon_fam, 0.0) + t_val

    if not aggregated:
        return 0.0, []
    if len(aggregated) == 1:
        only_time = next(iter(aggregated.values()))
        return only_time, []

    # Deterministic cluster list: (member_families_tuple, cluster_time_ns)
    clusters: List[Tuple[Tuple[str, ...], float]] = [
        ((fam,), aggregated[fam]) for fam in sorted(aggregated.keys())
    ]
    collected_eids: List[str] = []

    def _cluster_coupling(
        u_members: Tuple[str, ...],
        u_time: float,
        v_members: Tuple[str, ...],
        v_time: float,
    ) -> Tuple[float, List[str], bool]:
        sum_u = sum(aggregated[fa] for fa in u_members)
        sum_v = sum(aggregated[fb] for fb in v_members)
        denom = sum_u * sum_v
        weighted_chi = 0.0
        pair_eids: List[str] = []
        has_unmeasured = False
        for fa in u_members:
            ta = aggregated[fa]
            for fb in v_members:
                tb = aggregated[fb]
                w_ab = (ta * tb / denom) if denom > 0.0 else (1.0 / float(max(1, len(u_members) * len(v_members))))
                if fa == fb:
                    c_val = 1.0
                else:
                    res = _lookup_pair_chi(fa, ta, fb, tb, pairs_map)
                    if res is not None:
                        c_val, c_eids = res
                        pair_eids.extend(c_eids)
                    else:
                        has_unmeasured = True
                        c_val = 1.0
                weighted_chi += w_ab * c_val
        if has_unmeasured:
            pair_eids.append(UNMEASURED_COISSUE_ASSUMPTION)
            return weighted_chi, _dedupe_evidence_ids(pair_eids), False
        return weighted_chi, _dedupe_evidence_ids(pair_eids), True

    while len(clusters) >= 2:
        if len(clusters) == 2:
            (m0, t0), (m1, t1) = clusters[0], clusters[1]
            chi, eids, _ = _cluster_coupling(m0, t0, m1, t1)
            collected_eids.extend(eids)
            combined = max(t0, t1) + chi * min(t0, t1)
            return combined, _dedupe_evidence_ids(collected_eids)

        # Merge fully-measured co-issuing clusters first (strongest measured coupling first),
        # then conservatively serialize unmeasured clusters (chi >= 1.0).
        best_pair_idx = (0, 1)
        best_key: Tuple[int, float, float] = (-1, -1.0, -1.0)
        best_chi_chosen = 1.0
        best_eids_chosen: List[str] = []

        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                mi, ti = clusters[i]
                mj, tj = clusters[j]
                chi_ij, eids_ij, is_fully_measured = _cluster_coupling(mi, ti, mj, tj)
                penalty_ns = chi_ij * min(ti, tj)
                rank_key = (1 if is_fully_measured else 0, chi_ij, penalty_ns)
                if rank_key > best_key:
                    best_key = rank_key
                    best_pair_idx = (i, j)
                    best_chi_chosen = chi_ij
                    best_eids_chosen = eids_ij

        i_sel, j_sel = best_pair_idx
        (mi, ti), (mj, tj) = clusters[i_sel], clusters[j_sel]
        merged_time = max(ti, tj) + best_chi_chosen * min(ti, tj)
        merged_members = tuple(sorted(set(mi + mj)))
        collected_eids.extend(best_eids_chosen)

        next_clusters: List[Tuple[Tuple[str, ...], float]] = [
            clusters[k] for k in range(len(clusters)) if k not in (i_sel, j_sel)
        ]
        next_clusters.append((merged_members, merged_time))
        next_clusters.sort(key=lambda item: item[0])
        clusters = next_clusters

    return clusters[0][1], _dedupe_evidence_ids(collected_eids)


def lookup_barrier_ns(participating_waves: int, hw: HardwareProfile) -> Tuple[float, List[str]]:
    """Interpolate balanced CTA barrier service latency (`ns`) from `hw.core["barrier_cost"]`."""
    if isinstance(participating_waves, bool) or not isinstance(participating_waves, int):
        raise TypeError(f"participating_waves must be int, got {type(participating_waves).__name__}")
    if participating_waves <= 0:
        return 0.0, []

    b_ev = hw.core.get("barrier_cost")
    if b_ev is None:
        raise ValueError("HardwareProfile.core missing 'barrier_cost'")

    rows = _extract_curve_rows_as_dicts(b_ev.value)
    if not rows:
        raise ValueError("HardwareProfile.core['barrier_cost'] contains no curve rows")

    balanced_rows = [r for r in rows if str(r.get("arrival_mode", "balanced")).lower() == "balanced"]
    use_rows = balanced_rows if balanced_rows else rows

    freq_ghz: Optional[float] = None
    pts: List[Tuple[float, float]] = []
    for r in use_rows:
        w = float(r["participating_waves"])
        if "net_barrier_ns" in r and _is_finite_nonneg(r["net_barrier_ns"]):
            ns_val = float(r["net_barrier_ns"])
        else:
            if freq_ghz is None:
                freq_ghz = timer_frequency_ghz(hw)
            ns_val = cycles_to_ns(float(r["net_barrier_clock64_cycles"]), hw, freq_ghz=freq_ghz)
        pts.append((w, ns_val))

    latency_ns = _piecewise_linear_1d(pts, float(participating_waves))
    return max(0.0, latency_ns), _dedupe_evidence_ids(b_ev.evidence_ids)


def lookup_shuffle_ns(
    width: int,
    count: int,
    dependent: bool,
    active_waves_per_cu: int,
    hw: HardwareProfile,
    *,
    dependency_depth: Optional[int] = None,
) -> Tuple[float, List[str]]:
    """Compute subgroup shuffle latency/service (`ns`) from `hw.core["shuffle_cost"]`.

    - Dependent shuffle chains enforce `D_shfl * L_shfl_ns` (NEVER divided by resident waves
      and NEVER conflated with total `count` when `dependency_depth` is distinct from `count`!).
    - CU shuffle throughput (`cu_shuffles_per_cycle_clock64`) uses total `count` shared across
      `active_waves_per_cu`.
    """
    for name, val in (("width", width), ("count", count), ("active_waves_per_cu", active_waves_per_cu)):
        if isinstance(val, bool) or not isinstance(val, int):
            raise TypeError(f"{name} must be int, got {type(val).__name__}")
    if dependency_depth is not None:
        if isinstance(dependency_depth, bool) or not isinstance(dependency_depth, int):
            raise TypeError(f"dependency_depth must be int or None, got {type(dependency_depth).__name__}")
        if dependency_depth < 0:
            raise ValueError(f"dependency_depth must be >= 0, got {dependency_depth}")
    if not isinstance(dependent, bool):
        raise TypeError("dependent must be bool")
    if width < 1:
        raise ValueError(f"width must be >= 1, got {width}")
    if count <= 0 and (dependency_depth is None or dependency_depth <= 0):
        return 0.0, []

    s_ev = hw.core.get("shuffle_cost")
    if s_ev is None:
        raise ValueError("HardwareProfile.core missing 'shuffle_cost'")

    rows = _extract_curve_rows_as_dicts(s_ev.value)
    if not rows:
        raise ValueError("HardwareProfile.core['shuffle_cost'] contains no curve rows")

    freq_ghz = timer_frequency_ghz(hw)
    q_width = float(width)

    dep_pts: List[Tuple[float, float]] = []
    single_wave_pts: List[Tuple[float, float]] = []
    cu_rate_pts: List[Tuple[float, float]] = []

    for r in rows:
        sw = float(r["subgroup_width"])
        if "dependent_latency_ns" in r and _is_finite_pos(r["dependent_latency_ns"]):
            dep_ns = float(r["dependent_latency_ns"])
        else:
            dep_ns = cycles_to_ns(float(r["dependent_latency_clock64_cycles"]), hw, freq_ghz=freq_ghz)
        dep_pts.append((sw, dep_ns))

        if "single_wave_cycles_per_shuffle" in r and _is_finite_pos(r["single_wave_cycles_per_shuffle"]):
            sw_ns = cycles_to_ns(float(r["single_wave_cycles_per_shuffle"]), hw, freq_ghz=freq_ghz)
        elif "single_wave_shuffles_per_cycle" in r and _is_finite_pos(r["single_wave_shuffles_per_cycle"]):
            sw_ns = 1.0 / (float(r["single_wave_shuffles_per_cycle"]) * freq_ghz)
        else:
            sw_ns = dep_ns
        single_wave_pts.append((sw, sw_ns))

        cu_rate_cyc = float(r["cu_shuffles_per_cycle_clock64"])
        cu_rate_pts.append((sw, cu_rate_cyc * freq_ghz))

    l_shfl_ns = _piecewise_linear_1d(dep_pts, q_width)
    t_single_wave_ns = _piecewise_linear_1d(single_wave_pts, q_width)
    r_cu_per_ns = _piecewise_linear_1d(cu_rate_pts, q_width)

    eff_waves = max(1, active_waves_per_cu)
    eff_count = max(0, count)
    cu_shared_throughput_ns = (float(eff_count) * float(eff_waves)) / r_cu_per_ns

    if dependent:
        eff_depth = count if dependency_depth is None else dependency_depth
        serial_chain_ns = float(max(0, eff_depth)) * l_shfl_ns
        total_ns = max(serial_chain_ns, cu_shared_throughput_ns)
    else:
        single_wave_issue_ns = float(eff_count) * t_single_wave_ns
        total_ns = max(single_wave_issue_ns, cu_shared_throughput_ns)

    return total_ns, _dedupe_evidence_ids(s_ev.evidence_ids)


def _is_mode_async_capable(mode_id: str, mode_desc: Mapping[str, Any]) -> bool:
    if isinstance(mode_desc.get("async_capable"), bool):
        return bool(mode_desc["async_capable"])
    if isinstance(mode_desc.get("bypasses_vector_registers"), bool):
        return bool(mode_desc["bypasses_vector_registers"])
    comp_scope = str(mode_desc.get("completion_scope", "")).lower()
    if "async" in comp_scope or "gvmcnt" in comp_scope or "wait_group" in comp_scope:
        return True
    return "async" in mode_id.lower()


def lookup_staged_transfer_mode(
    source: str,
    destination: str,
    depth: int,
    hw: HardwareProfile,
    prefer_async: bool = True,
    *,
    async_capable: Optional[bool] = None,
    required_alignment_bytes: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Capability-driven staged transfer lookup from `hw.core["staged_transfer_modes"]`.

    Matches strictly by capability contract (`source`, `destination`, `async_capable`,
    `alignment_bytes`) with zero cherry-picking by observed bandwidth and zero silent
    clamping of out-of-range pipeline depths (out-of-range depths mark `coverage_status="extrapolated"`).
    """
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
        raise ValueError(f"depth must be an int >= 1, got {depth!r}")
    if required_alignment_bytes is not None:
        if isinstance(required_alignment_bytes, bool) or not isinstance(required_alignment_bytes, int) or required_alignment_bytes < 1:
            raise ValueError(
                f"required_alignment_bytes must be an int >= 1 or None, got {required_alignment_bytes!r}"
            )

    st_ev = hw.core.get("staged_transfer_modes")
    if st_ev is None or not isinstance(st_ev.value, Mapping):
        return None
    modes_map = st_ev.value.get("modes")
    if not isinstance(modes_map, Mapping) or not modes_map:
        return None

    src_norm = source.strip().lower()
    dst_norm = destination.strip().lower()
    target_async = bool(prefer_async) if async_capable is None else bool(async_capable)

    candidates: List[Tuple[Tuple[int, str], str, Mapping[str, Any], bool]] = []
    for mode_id, mode_desc in modes_map.items():
        if not isinstance(mode_desc, Mapping):
            continue
        if str(mode_desc.get("support", "supported")) != "supported":
            continue
        if str(mode_desc.get("source", "")).strip().lower() != src_norm:
            continue
        if str(mode_desc.get("destination", "")).strip().lower() != dst_norm:
            continue
        is_async = _is_mode_async_capable(str(mode_id), mode_desc)
        if is_async != target_async:
            continue
        mode_align = int(mode_desc.get("alignment_bytes", 1))
        if required_alignment_bytes is not None and required_alignment_bytes < mode_align:
            continue
        # Deterministic capability selection: least restrictive alignment requirement first, then lexical ID
        candidates.append(((mode_align, str(mode_id)), str(mode_id), mode_desc, is_async))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0])
    _, chosen_id, chosen_desc, chosen_async = candidates[0]

    depths_raw = chosen_desc.get("depths")
    if not isinstance(depths_raw, Mapping) or not depths_raw:
        return None

    parsed_depths: List[Tuple[int, Mapping[str, Any]]] = []
    for dk, dv in depths_raw.items():
        if isinstance(dv, Mapping):
            try:
                parsed_depths.append((int(dk), dv))
            except (TypeError, ValueError):
                continue
    if not parsed_depths:
        return None
    parsed_depths.sort(key=lambda item: item[0])

    depth_map = dict(parsed_depths)
    depth_keys = [d for d, _ in parsed_depths]

    interpolated = False
    extrapolated = False
    clamped = False
    reason: Optional[str] = None
    if depth in depth_map:
        coverage_status = "covered"
        rec = dict(depth_map[depth])
        resolved_depth: float = float(depth)
        eids = _dedupe_evidence_ids(rec.get("evidence_ids") or chosen_desc.get("evidence_ids") or st_ev.evidence_ids)
    elif depth < depth_keys[0]:
        coverage_status = "extrapolated"
        extrapolated = True
        clamped = True
        rec = dict(depth_map[depth_keys[0]])
        resolved_depth = float(depth_keys[0])
        reason = f"Requested pipeline depth {depth} is below measured range [{depth_keys[0]}, {depth_keys[-1]}]"
        eids = _dedupe_evidence_ids(rec.get("evidence_ids") or chosen_desc.get("evidence_ids") or st_ev.evidence_ids)
    elif depth > depth_keys[-1]:
        coverage_status = "extrapolated"
        extrapolated = True
        clamped = True
        rec = dict(depth_map[depth_keys[-1]])
        resolved_depth = float(depth_keys[-1])
        reason = f"Requested pipeline depth {depth} exceeds measured range [{depth_keys[0]}, {depth_keys[-1]}]"
        eids = _dedupe_evidence_ids(rec.get("evidence_ids") or chosen_desc.get("evidence_ids") or st_ev.evidence_ids)
    else:
        coverage_status = "interpolated"
        interpolated = True
        resolved_depth = float(depth)
        lo_d = depth_keys[0]
        hi_d = depth_keys[-1]
        for idx in range(len(depth_keys) - 1):
            if depth_keys[idx] <= depth <= depth_keys[idx + 1]:
                lo_d = depth_keys[idx]
                hi_d = depth_keys[idx + 1]
                break
        lo_rec = depth_map[lo_d]
        hi_rec = depth_map[hi_d]
        alpha = (float(depth) - float(lo_d)) / float(hi_d - lo_d)
        rec = {}
        for k_field in lo_rec:
            lv = lo_rec.get(k_field)
            hv = hi_rec.get(k_field)
            if isinstance(lv, (int, float)) and not isinstance(lv, bool) and isinstance(hv, (int, float)) and not isinstance(hv, bool):
                rec[k_field] = float(lv) + alpha * (float(hv) - float(lv))
            else:
                rec[k_field] = lv
        eids = _dedupe_evidence_ids(
            list(lo_rec.get("evidence_ids") or ())
            + list(hi_rec.get("evidence_ids") or ())
            + list(chosen_desc.get("evidence_ids") or ())
        )

    chi_stage = max(0.0, float(rec.get("chi_stage", 1.0 - float(rec.get("overlap_efficiency", 0.0)))))
    overlap_eff = float(rec.get("overlap_efficiency", max(0.0, 1.0 - chi_stage)))
    fill_drain_ns = float(rec.get("fill_drain_overhead_us") or 0.0) * 1000.0
    steady_ii_ns = (
        float(rec["steady_ii_combined_us"]) * 1000.0
        if _is_finite_pos(rec.get("steady_ii_combined_us"))
        else None
    )

    return {
        "mode_id": chosen_id,
        "source": src_norm,
        "destination": dst_norm,
        "requested_depth": depth,
        "resolved_depth": resolved_depth,
        "depth_interpolated": interpolated,
        "depth_extrapolated": extrapolated,
        "depth_clamped": clamped,
        "coverage_status": coverage_status,
        "reason": reason,
        "is_async": chosen_async,
        "matched_async_preference": chosen_async == target_async,
        "bypasses_vector_registers": bool(chosen_desc.get("bypasses_vector_registers", chosen_async)),
        "alignment_bytes": int(chosen_desc.get("alignment_bytes", 16)),
        "issuer_scope": chosen_desc.get("issuer_scope"),
        "completion_scope": chosen_desc.get("completion_scope"),
        "chi_stage": chi_stage,
        "overlap_efficiency": overlap_eff,
        "copy_only_bw_gbps_per_cu": (
            float(rec["copy_only_bw_gbps_per_cu"]) if _is_finite_pos(rec.get("copy_only_bw_gbps_per_cu")) else None
        ),
        "combined_effective_bw_gbps_per_cu": (
            float(rec["combined_effective_bw_gbps_per_cu"])
            if _is_finite_pos(rec.get("combined_effective_bw_gbps_per_cu"))
            else None
        ),
        "fill_drain_overhead_ns": fill_drain_ns,
        "steady_ii_combined_ns": steady_ii_ns,
        "depth_metrics": rec,
        "evidence_ids": eids,
    }


def estimate_phase_compute_service(
    phase: LoopPhase,
    grid: GridPlan,
    active_blocks_per_cu: int,
    hw: HardwareProfile,
) -> ServiceEstimate:
    """Estimate per-iteration and whole-phase compute+sync service & intra-iteration serial span (`ns`).

    Separates:
      1. `cta_iter_resource_ns` / `ii_resource_ns`: CU pipeline throughput demand per iteration,
         incorporating `active_waves_per_cta`, co-issue interference (`coissue_envelope`),
         CU shuffle resource demand, and `recomputation_multiplier`.
      2. `intra_iter_serial_ns`: Single-context intra-iteration (`d=0`) serial execution span
         (dependent instructions + dependent shuffles + CTA barriers). Loop-carried recurrence
         (`ii_recurrence_ns`) belongs strictly to `distance >= 1` cycles in `scheduler.py`.
    """
    if isinstance(active_blocks_per_cu, bool) or not isinstance(active_blocks_per_cu, int) or active_blocks_per_cu < 1:
        raise ValueError(f"active_blocks_per_cu must be an int >= 1, got {active_blocks_per_cu!r}")

    cu_count = hw.compute_unit_count or 1
    wave_width = hw.wave_width or 64
    b_per_cu = min(active_blocks_per_cu, grid.residency_limit) if grid.residency_limit is not None else active_blocks_per_cu
    b_per_cu = max(1, b_per_cu)

    cta_waves = max(1, math.ceil(grid.threads_per_cta / float(wave_width)))
    predicated_waves_default = max(1, math.ceil(cta_waves * grid.active_predicate_fraction))
    recomp = float(phase.recomputation_multiplier)

    eids: List[str] = []
    family_cta_times_ns: Dict[str, float] = {}
    node_cta_res_ns: Dict[str, float] = {}
    node_serial_ns: Dict[str, float] = {}
    observed_active_waves: List[int] = []
    has_inferred = False

    for grp in phase.instructions:
        svc = lookup_instruction_service(grp, hw)
        eids.extend(svc.get("evidence_ids") or ())
        if not svc["supported"]:
            fallback_eids = tuple(_dedupe_evidence_ids(eids)) or ("unsupported.instruction_mode",)
            return ServiceEstimate(
                time_ns=0.0,
                byte_basis="none",
                timing_scope="net_service",
                includes_launch=False,
                includes_transaction_loss=False,
                includes_concurrency_loss=False,
                includes_compute_overlap=False,
                resource_demands={"unsupported_instruction": 1.0},
                evidence_ids=fallback_eids,
                coverage_status="unsupported",
            )

        if svc.get("status") == "inferred":
            has_inferred = True

        eff_waves = grp.active_waves_per_cta if grp.active_waves_per_cta is not None else predicated_waves_default
        observed_active_waves.append(eff_waves)

        wave_svc_ns = float(svc["wave_service_ns_per_cu"] or 0.0)
        grp_cta_ns = float(eff_waves) * wave_svc_ns * recomp
        fam = str(svc["coissue_family"])
        family_cta_times_ns[fam] = family_cta_times_ns.get(fam, 0.0) + grp_cta_ns
        node_cta_res_ns[grp.group_id] = grp_cta_ns

        # Single-wave serial execution latency for this group in one iteration
        dep_chain_ns = float(svc["serial_chain_ns"] or 0.0)
        single_wave_floor_ns = wave_svc_ns if (eff_waves > 0 and grp.count_per_wave > 0.0 and grp.dependency_depth > 0) else 0.0
        node_serial_ns[grp.group_id] = max(dep_chain_ns, single_wave_floor_ns) * recomp

    rep_active_waves_cta = max(observed_active_waves) if observed_active_waves else predicated_waves_default

    coissued_cta_iter_ns, co_eids = combine_coissue_ns(family_cta_times_ns, hw)
    eids.extend(co_eids)
    used_unmeasured_coissue = UNMEASURED_COISSUE_ASSUMPTION in co_eids
    if used_unmeasured_coissue:
        has_inferred = True

    # CTA barriers per iteration
    barrier_serial_iter_ns = 0.0
    if phase.barriers_per_iter > 0:
        b_waves = phase.barrier_waves if phase.barrier_waves is not None else cta_waves
        one_barrier_ns, b_eids = lookup_barrier_ns(b_waves, hw)
        barrier_serial_iter_ns = float(phase.barriers_per_iter) * one_barrier_ns
        eids.extend(b_eids)

    # Subgroup shuffles per iteration: strictly separate shuffle_instruction_count (throughput)
    # from shuffle_dependency_depth (D_shfl * L_shfl serial dependency chain latency!)
    shuffle_serial_iter_ns = 0.0
    shuffle_resource_cta_iter_ns = 0.0
    shfl_inst_cnt = (
        phase.shuffle_instruction_count
        if phase.shuffle_instruction_count > 0
        else phase.shuffles_per_iter
    )
    shfl_dep_depth = phase.shuffle_dependency_depth
    if shfl_inst_cnt > 0 or shfl_dep_depth > 0:
        s_width = phase.shuffle_width if phase.shuffle_width is not None else wave_width
        shfl_waves_cta = cta_waves if phase.barriers_per_iter > 0 else rep_active_waves_cta
        shfl_ev = hw.core.get("shuffle_cost")
        shfl_rows = _extract_curve_rows_as_dicts(shfl_ev.value if shfl_ev is not None else None)
        if not shfl_rows:
            raise ValueError("HardwareProfile.core['shuffle_cost'] contains no curve rows")
        eids.extend(_dedupe_evidence_ids(shfl_ev.evidence_ids if shfl_ev is not None else ()))
        freq_ghz = timer_frequency_ghz(hw)
        dep_pts: List[Tuple[float, float]] = []
        cu_rate_pts: List[Tuple[float, float]] = []
        for r in shfl_rows:
            sw = float(r["subgroup_width"])
            if "dependent_latency_ns" in r and _is_finite_pos(r["dependent_latency_ns"]):
                l_ns = float(r["dependent_latency_ns"])
            else:
                l_ns = cycles_to_ns(float(r["dependent_latency_clock64_cycles"]), hw, freq_ghz=freq_ghz)
            dep_pts.append((sw, l_ns))
            cu_rate_pts.append((sw, float(r["cu_shuffles_per_cycle_clock64"]) * freq_ghz))

        l_shfl_ns = _piecewise_linear_1d(dep_pts, float(s_width))
        r_cu_ns = _piecewise_linear_1d(cu_rate_pts, float(s_width))

        # Serial dependency chain latency: strictly D_shfl * L_shfl (never conflated with N_shfl!)
        shuffle_serial_iter_ns = float(shfl_dep_depth) * l_shfl_ns * recomp
        # CU shuffle-unit throughput demand for 1 CTA's participating waves: strictly uses N_shfl!
        shuffle_resource_cta_iter_ns = (float(shfl_waves_cta) * float(shfl_inst_cnt) * recomp) / r_cu_ns

    cta_iter_resource_ns = max(coissued_cta_iter_ns, shuffle_resource_cta_iter_ns)

    # Compute-only intra-iteration serial chain (respecting explicit compute->compute d=0 DAG edges
    # while preserving single-wave program-counter sequentiality across disconnected instruction groups)
    inst_ids = [g.group_id for g in phase.instructions]
    inst_id_set = set(inst_ids)
    comp_d0_edges = [
        e for e in phase.edges if e.iter_distance == 0 and e.src_id in inst_id_set and e.dst_id in inst_id_set
    ]
    if not comp_d0_edges:
        compute_serial_only_ns = sum(node_serial_ns.get(gid, 0.0) for gid in inst_ids)
    else:
        # Connected components on compute-only d=0 subgraph sum sequentially on 1 wave PC;
        # within a connected DAG component take longest path
        finish_map: Dict[str, float] = {}
        for gid in inst_ids:
            preds = [
                finish_map[e.src_id] + float(e.min_delay_ns or 0.0)
                for e in comp_d0_edges
                if e.dst_id == gid and e.src_id in finish_map
            ]
            start_t = max(preds) if preds else 0.0
            finish_map[gid] = start_t + node_serial_ns.get(gid, 0.0)
        dag_span = max(finish_map.values()) if finish_map else 0.0
        # Single wave PC cannot execute sum of serial instruction groups faster than sum of wave issue floors
        wave_pc_sum = sum(node_serial_ns.get(gid, 0.0) for gid in inst_ids)
        compute_serial_only_ns = max(dag_span, wave_pc_sum)

    sync_serial_iter_ns = barrier_serial_iter_ns + shuffle_serial_iter_ns
    intra_iter_serial_ns = compute_serial_only_ns + sync_serial_iter_ns

    if grid.productive_ctas == 0 or phase.iterations == 0:
        eff_blocks_cu = 0
        whole_phase_compute_res_ns = 0.0
        whole_phase_compute_sched_ns = 0.0
    else:
        max_ctas_on_any_cu = math.ceil(grid.productive_ctas / float(cu_count))
        eff_blocks_cu = min(b_per_cu, max_ctas_on_any_cu)
        whole_phase_compute_res_ns = float(max_ctas_on_any_cu) * float(phase.iterations) * cta_iter_resource_ns

        # Cohort-exact compute+sync scheduled time (without fabricating d>=1 recurrence on independent iterations)
        cohort_cap = cu_count * b_per_cu
        n_cohorts = math.ceil(grid.productive_ctas / float(cohort_cap))
        rem = grid.productive_ctas
        sched_acc = 0.0
        for _ in range(n_cohorts):
            c_ctas = min(rem, cohort_cap)
            rem -= c_ctas
            if grid.placement_assumption == "contiguous_cu":
                b_c = min(b_per_cu, c_ctas)
            else:
                b_c = math.ceil(c_ctas / float(cu_count))
            t_first_c = max(float(b_c) * cta_iter_resource_ns, intra_iter_serial_ns)
            ii_steady_c = max(float(b_c) * cta_iter_resource_ns, sync_serial_iter_ns)
            sched_acc += t_first_c + float(phase.iterations - 1) * ii_steady_c
        whole_phase_compute_sched_ns = sched_acc

    ii_resource_cu_ns = float(eff_blocks_cu) * cta_iter_resource_ns

    demands: Dict[str, float] = {
        "cta_iter_resource_ns": cta_iter_resource_ns,
        "ii_resource_ns": ii_resource_cu_ns,
        "intra_iter_serial_ns": intra_iter_serial_ns,
        "intra_iter_compute_serial_ns": compute_serial_only_ns,
        "sync_serial_ns": sync_serial_iter_ns,
        "first_iter_compute_ns": intra_iter_serial_ns,
        "coissued_inst_cta_iter_ns": coissued_cta_iter_ns,
        "barrier_serial_iter_ns": barrier_serial_iter_ns,
        "shuffle_serial_iter_ns": shuffle_serial_iter_ns,
        "shuffle_resource_cta_iter_ns": shuffle_resource_cta_iter_ns,
        "shuffle_instruction_count": float(shfl_inst_cnt),
        "shuffle_dependency_depth": float(shfl_dep_depth),
        "active_waves_per_cta": float(rep_active_waves_cta),
        "cta_waves": float(cta_waves),
        "recomputation_multiplier": recomp,
        "phase_compute_resource_ns": whole_phase_compute_res_ns,
        "phase_compute_scheduled_ns": whole_phase_compute_sched_ns,
    }
    if used_unmeasured_coissue:
        demands[UNMEASURED_COISSUE_ASSUMPTION] = 1.0
    for fam_k, fam_v in sorted(family_cta_times_ns.items()):
        demands[f"family_cta_iter_ns.{fam_k}"] = fam_v
    for nid, nres in sorted(node_cta_res_ns.items()):
        demands[f"node_cta_res_ns.{nid}"] = nres
    for nid, nser in sorted(node_serial_ns.items()):
        demands[f"node_serial_ns.{nid}"] = nser

    final_eids = tuple(_dedupe_evidence_ids(eids))
    if not final_eids:
        tb_ev = hw.core.get("timebase")
        final_eids = tuple(tb_ev.evidence_ids) if (tb_ev is not None and tb_ev.evidence_ids) else ("profile.timebase",)

    alts: Tuple[Any, ...] = (
        ({"assumption": UNMEASURED_COISSUE_ASSUMPTION},) if used_unmeasured_coissue else ()
    )
    cov_status = "interpolated" if has_inferred else "covered"
    return ServiceEstimate(
        time_ns=whole_phase_compute_res_ns,
        byte_basis="none",
        timing_scope="net_service",
        includes_launch=False,
        includes_transaction_loss=False,
        includes_concurrency_loss=False,
        includes_compute_overlap=False,
        resource_demands=demands,
        evidence_ids=final_eids,
        coverage_status=cov_status,
        alternatives=alts,
    )
