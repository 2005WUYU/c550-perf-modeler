"""Full-physics exhaustive and multi-start execution strategy search and pure-math simulation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from gpu_perf_sim.analysis import AnalyzedWorkload, analyze_workload
from gpu_perf_sim.op_sim.bounds import (
    compute_empirical_reference,
    compute_strict_bounds,
)
from gpu_perf_sim.op_sim.memory import validate_warm_cache_protocol
from gpu_perf_sim.op_sim.plans import ProgramPlan
from gpu_perf_sim.op_sim.predict import (
    NumericPlanScore,
    evaluate_numeric,
    evaluate_program_plan,
    materialize_report,
)
from gpu_perf_sim.op_sim.profile import (
    CompiledProfile,
    HardwareProfile,
    ensure_compiled_profile,
)
from gpu_perf_sim.op_sim.specs import (
    SUPPORTED_TIMING_MODES,
    BoundCertificate,
    CompositionRecord,
    EvaluatedProgramPlan,
    ExecutionContext,
    OperatorResult,
    OperatorSpec,
    PlanSummary,
    ResourceSummary,
    TensorGuarantee,
    TensorRequirement,
)
from gpu_perf_sim.spec import WorkloadBinding, WorkloadSpec
from gpu_perf_sim.strategy import (
    GRAMMAR_VERSION,
    EnumerationCertificate,
    LoweredCandidate,
    LoweringResult,
    canonical_plan_signature,
    lower_workload_to_plans,
    verify_plan_legality,
)
from gpu_perf_sim.strategy.legality import (
    LEGALITY_VERIFIER_VERSION,
    compute_legality_certificate_digest,
    compute_structural_plan_digest,
)

VALID_SEARCH_MODES_INPUT: Tuple[str, ...] = (
    "auto",
    "exhaustive",
    "exhaustive_declared_space",
    "exhaustive_audit",
    "multistart",
    "multistart_full_physics",
)

VALID_SEARCH_MODES_REPORTED: Tuple[str, ...] = (
    "exhaustive_declared_space",
    "multistart_full_physics",
    "exhaustive_audit",
    "empty",
)

VALID_SEARCH_COMPLETENESS: Tuple[str, ...] = (
    "exhaustive_declared_space",
    "incomplete",
    "empty",
)

MAX_MATERIALIZED_PARETO_POINTS: int = 16


def _dedup_strings(items: Sequence[str]) -> Tuple[str, ...]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return tuple(out)


def _canonical_order_key(obj: Any) -> Tuple[int, Any]:
    """Type-safe total ordering key over arbitrary nested canonical signature tuples."""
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
        return (5, tuple(_canonical_order_key(x) for x in obj))
    if isinstance(obj, Mapping):
        items = sorted(obj.items(), key=lambda kv: _canonical_order_key(kv[0]))
        return (6, tuple((_canonical_order_key(k), _canonical_order_key(v)) for k, v in items))
    return (7, repr(obj))


def _canonical_signatures_digest(
    grammar_version: str,
    ordered_candidates: Sequence[LoweredCandidate],
) -> str:
    h = hashlib.sha256()
    h.update(f"canonical_equiv|{grammar_version}|".encode("utf-8"))
    for cand in ordered_candidates:
        h.update(repr(cand.canonical_signature).encode("utf-8"))
    return h.hexdigest()[:24]


def _legality_proofs_digest(
    grammar_version: str,
    ordered_candidates: Sequence[LoweredCandidate],
) -> str:
    h = hashlib.sha256()
    h.update(f"legality_proof|{grammar_version}|{LEGALITY_VERIFIER_VERSION}|".encode("utf-8"))
    for cand in ordered_candidates:
        cert_tok = (
            f"{cand.legality.certificate_digest}:{cand.legality.bound_plan_digest}:"
            f"{int(cand.legality.is_legal)}|"
        )
        h.update(cert_tok.encode("utf-8"))
    return h.hexdigest()[:24]


@dataclass(frozen=True)
class SearchCoverage:
    """Auditable search coverage, enumeration provenance, declared-space optimality, and 4-stage timing."""

    grammar_version: str
    search_mode: str
    legal_unique_count: Optional[int]
    legal_unique_count_lower_bound: int
    evaluated_unique_count: int
    unresolved_count: int
    coverage_fraction: Optional[float]
    search_completeness: str
    declared_space_optimum_proven: bool
    wall_time_ms: float
    avg_eval_ms_per_plan: float
    analysis_ms: float = 0.0
    generation_and_legality_ms: float = 0.0
    physical_evaluation_ms: float = 0.0
    ranking_and_materialization_ms: float = 0.0
    pareto_truncated: bool = False
    enumeration_certificate: Optional[EnumerationCertificate] = None

    def __post_init__(self) -> None:
        if not self.grammar_version or not isinstance(self.grammar_version, str):
            raise ValueError("SearchCoverage.grammar_version must be a non-empty string")
        if self.search_mode not in VALID_SEARCH_MODES_REPORTED:
            raise ValueError(
                f"SearchCoverage.search_mode must be in {VALID_SEARCH_MODES_REPORTED}, got {self.search_mode!r}"
            )
        if self.legal_unique_count is not None:
            if isinstance(self.legal_unique_count, bool) or not isinstance(self.legal_unique_count, int):
                raise TypeError("SearchCoverage.legal_unique_count must be int or None")
            if self.legal_unique_count < 0:
                raise ValueError("SearchCoverage.legal_unique_count must be >= 0")
        for iname in ("legal_unique_count_lower_bound", "evaluated_unique_count", "unresolved_count"):
            val = getattr(self, iname)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"SearchCoverage.{iname} must be a nonnegative int, got {val!r}")
        if self.coverage_fraction is not None:
            if isinstance(self.coverage_fraction, bool) or not isinstance(self.coverage_fraction, (int, float)):
                raise TypeError("SearchCoverage.coverage_fraction must be float or None")
            cf = float(self.coverage_fraction)
            if not math.isfinite(cf) or cf < 0.0 or cf > 1.0 + 1e-9:
                raise ValueError(
                    f"SearchCoverage.coverage_fraction must be in [0.0, 1.0], got {self.coverage_fraction!r}"
                )
            object.__setattr__(self, "coverage_fraction", min(1.0, cf))
        if self.search_completeness not in VALID_SEARCH_COMPLETENESS:
            raise ValueError(
                f"SearchCoverage.search_completeness must be in {VALID_SEARCH_COMPLETENESS}, "
                f"got {self.search_completeness!r}"
            )
        if not isinstance(self.declared_space_optimum_proven, bool):
            raise TypeError("SearchCoverage.declared_space_optimum_proven must be bool")
        if not isinstance(self.pareto_truncated, bool):
            raise TypeError("SearchCoverage.pareto_truncated must be bool")
        if self.enumeration_certificate is not None and not isinstance(
            self.enumeration_certificate, EnumerationCertificate
        ):
            raise TypeError("SearchCoverage.enumeration_certificate must be EnumerationCertificate or None")

        cert_allows_opt = (
            self.enumeration_certificate is not None
            and self.enumeration_certificate.generator_complete
            and self.enumeration_certificate.exact_legal_count is not None
            and self.enumeration_certificate.exact_legal_count > 0
            and self.evaluated_unique_count == self.enumeration_certificate.exact_legal_count
        )
        expected_opt = (
            self.search_completeness == "exhaustive_declared_space"
            and self.unresolved_count == 0
            and cert_allows_opt
        )
        if self.declared_space_optimum_proven and not expected_opt:
            raise ValueError(
                "SearchCoverage.declared_space_optimum_proven can only be True when "
                "enumeration_certificate.generator_complete is True, all exact_legal_count plans "
                "were evaluated, search_completeness == 'exhaustive_declared_space', and unresolved_count == 0"
            )

        for fname in (
            "wall_time_ms",
            "avg_eval_ms_per_plan",
            "analysis_ms",
            "generation_and_legality_ms",
            "physical_evaluation_ms",
            "ranking_and_materialization_ms",
        ):
            fval = getattr(self, fname)
            if isinstance(fval, bool) or not isinstance(fval, (int, float)):
                raise TypeError(f"SearchCoverage.{fname} must be numeric")
            ff = float(fval)
            if not math.isfinite(ff) or ff < 0.0:
                raise ValueError(f"SearchCoverage.{fname} must be finite and >= 0, got {fval!r}")
            object.__setattr__(self, fname, ff)

    @property
    def global_optimality_proven(self) -> bool:
        """Deprecated property: physical global optimality beyond the declared finite grammar is never proven."""
        return False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "grammar_version": self.grammar_version,
            "search_mode": self.search_mode,
            "legal_unique_count": self.legal_unique_count,
            "legal_unique_count_lower_bound": self.legal_unique_count_lower_bound,
            "evaluated_unique_count": self.evaluated_unique_count,
            "unresolved_count": self.unresolved_count,
            "coverage_fraction": self.coverage_fraction,
            "search_completeness": self.search_completeness,
            "declared_space_optimum_proven": self.declared_space_optimum_proven,
            "global_optimality_proven": self.global_optimality_proven,
            "wall_time_ms": self.wall_time_ms,
            "avg_eval_ms_per_plan": self.avg_eval_ms_per_plan,
            "analysis_ms": self.analysis_ms,
            "generation_and_legality_ms": self.generation_and_legality_ms,
            "physical_evaluation_ms": self.physical_evaluation_ms,
            "ranking_and_materialization_ms": self.ranking_and_materialization_ms,
            "pareto_truncated": self.pareto_truncated,
            "enumeration_certificate": (
                self.enumeration_certificate.to_dict()
                if self.enumeration_certificate is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SearchCoverage":
        luc = data.get("legal_unique_count")
        cf = data.get("coverage_fraction")
        raw_ec = data.get("enumeration_certificate")
        ec = EnumerationCertificate.from_dict(raw_ec) if isinstance(raw_ec, Mapping) else None
        ds_opt = bool(data.get("declared_space_optimum_proven", False))
        return cls(
            grammar_version=str(data["grammar_version"]),
            search_mode=str(data["search_mode"]),
            legal_unique_count=int(luc) if luc is not None else None,
            legal_unique_count_lower_bound=int(data["legal_unique_count_lower_bound"]),
            evaluated_unique_count=int(data["evaluated_unique_count"]),
            unresolved_count=int(data["unresolved_count"]),
            coverage_fraction=float(cf) if cf is not None else None,
            search_completeness=str(data["search_completeness"]),
            declared_space_optimum_proven=ds_opt,
            wall_time_ms=float(data["wall_time_ms"]),
            avg_eval_ms_per_plan=float(data["avg_eval_ms_per_plan"]),
            analysis_ms=float(data.get("analysis_ms", 0.0)),
            generation_and_legality_ms=float(data.get("generation_and_legality_ms", 0.0)),
            physical_evaluation_ms=float(data.get("physical_evaluation_ms", 0.0)),
            ranking_and_materialization_ms=float(data.get("ranking_and_materialization_ms", 0.0)),
            pareto_truncated=bool(data.get("pareto_truncated", False)),
            enumeration_certificate=ec,
        )


@dataclass(frozen=True)
class SearchResult:
    """End-to-end search result pairing OperatorResult, Stage-2 EvaluatedProgramPlan, Pareto frontier, and coverage."""

    operator_result: OperatorResult
    selected_evaluated_plan: Optional[EvaluatedProgramPlan]
    pareto_frontier: Tuple[EvaluatedProgramPlan, ...]
    selection_objective: str
    selected_objective_us: Optional[float]
    search_coverage: SearchCoverage
    analyzed_workload: Optional[AnalyzedWorkload] = None
    lowering_result: Optional[LoweringResult] = None

    def __post_init__(self) -> None:
        if not isinstance(self.operator_result, OperatorResult):
            raise TypeError("SearchResult.operator_result must be an OperatorResult")
        if self.selected_evaluated_plan is not None and not isinstance(
            self.selected_evaluated_plan, EvaluatedProgramPlan
        ):
            raise TypeError("SearchResult.selected_evaluated_plan must be EvaluatedProgramPlan or None")
        norm_pareto = tuple(self.pareto_frontier)
        if not all(isinstance(p, EvaluatedProgramPlan) for p in norm_pareto):
            raise TypeError("SearchResult.pareto_frontier must contain EvaluatedProgramPlan instances")
        object.__setattr__(self, "pareto_frontier", norm_pareto)

        if self.selection_objective not in SUPPORTED_TIMING_MODES:
            raise ValueError(
                f"SearchResult.selection_objective must be in {SUPPORTED_TIMING_MODES}, "
                f"got {self.selection_objective!r}"
            )
        if self.selected_objective_us is not None:
            if isinstance(self.selected_objective_us, bool) or not isinstance(
                self.selected_objective_us, (int, float)
            ):
                raise TypeError("SearchResult.selected_objective_us must be numeric or None")
            obj_f = float(self.selected_objective_us)
            if not math.isfinite(obj_f) or obj_f < 0.0:
                raise ValueError(f"SearchResult.selected_objective_us must be finite and >= 0, got {obj_f!r}")
            object.__setattr__(self, "selected_objective_us", obj_f)

        if not isinstance(self.search_coverage, SearchCoverage):
            raise TypeError("SearchResult.search_coverage must be a SearchCoverage")

        if self.selected_evaluated_plan is not None:
            if self.operator_result.composition != self.selected_evaluated_plan.composition:
                raise ValueError(
                    "SearchResult.selected_evaluated_plan.composition must match operator_result.composition"
                )

    def to_dict(self) -> Dict[str, Any]:
        analyzed_summary: Optional[Dict[str, Any]] = None
        if self.analyzed_workload is not None:
            analyzed_summary = {
                "workload_name": self.analyzed_workload.spec.name,
                "statement_total": len(self.analyzed_workload.statements),
                "compulsory_read_bits": self.analyzed_workload.compulsory_read_bits,
                "compulsory_write_bits": self.analyzed_workload.compulsory_write_bits,
            }
        lowering_summary: Optional[Dict[str, Any]] = None
        if self.lowering_result is not None:
            lowering_summary = {
                "grammar_version": self.lowering_result.grammar_version,
                "total_generated_before_dedup": self.lowering_result.total_generated_before_dedup,
                "total_unique_legal": self.lowering_result.total_unique_legal,
                "total_rejected_illegal": self.lowering_result.total_rejected_illegal,
                "rejected_reasons_sample": list(self.lowering_result.rejected_reasons_sample),
                "enumeration_certificate": (
                    self.lowering_result.enumeration_certificate.to_dict()
                    if self.lowering_result.enumeration_certificate is not None
                    else None
                ),
            }
        return {
            "operator_result": self.operator_result.to_dict(),
            "selected_evaluated_plan": (
                self.selected_evaluated_plan.to_dict()
                if self.selected_evaluated_plan is not None
                else None
            ),
            "pareto_frontier": [p.to_dict() for p in self.pareto_frontier],
            "selection_objective": self.selection_objective,
            "selected_objective_us": self.selected_objective_us,
            "search_coverage": self.search_coverage.to_dict(),
            "analyzed_workload": analyzed_summary,
            "lowering_result": lowering_summary,
        }


# ---------------------------------------------------------------------------
# Canonical Structural Feature Extraction for Multi-Start Full-Physics Search
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CandidateCoords:
    """Alpha-renaming-invariant structural coordinates extracted from a LoweredCandidate."""

    partition_key: Tuple[Tuple[int, ...], ...]
    is_fused: bool
    has_materialized_temps: bool
    num_kernels: int
    engine: str
    split_k: int
    split_order: str
    residency_limit: int
    tile_m: int
    tile_n: int
    tile_k: int
    tile_volume: int
    staging_mode: str
    staging_depth: int
    swizzle_order: str
    swizzle_group_size: int
    threads_per_cta: int
    vector_bytes: int
    unroll_factor: int
    extra_regions_key: Tuple[Any, ...]

    @property
    def logical_axes(self) -> Tuple[Any, ...]:
        """11 logical strategy axes used for 1-coordinate and coupled moves."""
        return (
            (self.partition_key, self.is_fused),
            self.engine,
            self.tile_m,
            self.tile_n,
            self.tile_k,
            (self.threads_per_cta, self.residency_limit),
            (self.staging_mode, self.staging_depth),
            (self.swizzle_order, self.swizzle_group_size),
            (self.split_k, self.split_order),
            (self.vector_bytes, self.unroll_factor),
            self.extra_regions_key,
        )


def _int_or_default(val: Any, default: int) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val)
    return default


def _extract_candidate_coords(cand: LoweredCandidate) -> _CandidateCoords:
    """Extract purely structural/numerical coordinates (zero tensor/axis/plan_id strings)."""
    sp = cand.strategy_params
    plan = cand.plan

    raw_part = sp.get("partition_regions")
    if isinstance(raw_part, (tuple, list)) and all(isinstance(r, (tuple, list)) for r in raw_part):
        part_key = tuple(tuple(int(x) for x in r) for r in raw_part)
    else:
        part_key = tuple((idx,) for idx in range(plan.num_kernels))

    is_fused = bool(sp.get("is_fused_partition", False)) or ("fused" in plan.strategy_family)
    has_temps = len(plan.temporary_allocations) > 0
    num_k = plan.num_kernels

    reg_dicts: List[Mapping[str, Any]] = []
    reg_idx = 0
    while f"region_{reg_idx}" in sp:
        r_val = sp[f"region_{reg_idx}"]
        if isinstance(r_val, Mapping):
            reg_dicts.append(r_val)
        reg_idx += 1

    r0: Mapping[str, Any] = reg_dicts[0] if reg_dicts else sp
    kp0 = plan.kernels[0] if plan.kernels else None
    tm0 = kp0.grid.task_mapping if kp0 is not None else None
    ph0 = kp0.all_phases[0] if (kp0 is not None and kp0.all_phases) else None

    engine = str(r0.get("engine") or r0.get("post_reduction_mode") or plan.strategy_family)
    split_k = _int_or_default(
        r0.get("split_k", r0.get("split_factor")),
        tm0.split_factor if tm0 is not None else 1,
    )
    split_order = str(
        r0.get("split_order") or (tm0.split_order if tm0 is not None else "split_inner")
    )
    for rd in reg_dicts[1:]:
        sk_other = _int_or_default(rd.get("split_k", rd.get("split_factor")), 1)
        if sk_other > split_k:
            split_k = sk_other
            split_order = str(rd.get("split_order", split_order))

    raw_rl = r0.get("residency_limit", kp0.grid.residency_limit if kp0 is not None else None)
    residency_lim = _int_or_default(raw_rl, 0)

    spatial_tiles = r0.get("spatial_tiles") or r0.get("tile_extents")
    if "tile_m" in r0 or "tile_n" in r0 or "tile_k" in r0:
        tile_m = max(1, _int_or_default(r0.get("tile_m"), 1))
        tile_n = max(1, _int_or_default(r0.get("tile_n"), 1))
        tile_k = max(1, _int_or_default(r0.get("tile_k"), 1))
        tile_vol = tile_m * tile_n * tile_k
    elif isinstance(spatial_tiles, (tuple, list)) and spatial_tiles:
        ints_t = [max(1, _int_or_default(x, 1)) for x in spatial_tiles]
        tile_m = ints_t[-2] if len(ints_t) >= 2 else ints_t[0]
        tile_n = ints_t[-1] if len(ints_t) >= 2 else 1
        tile_k = 1
        tile_vol = math.prod(ints_t)
    elif "rows_per_cta" in r0 or "slices_per_cta" in r0:
        tile_m = max(1, _int_or_default(r0.get("rows_per_cta", r0.get("slices_per_cta")), 1))
        tile_n = 1
        tile_k = max(1, _int_or_default(r0.get("steps"), 1))
        tile_vol = tile_m * tile_k
    elif tm0 is not None and tm0.tile_extents:
        te = [max(1, int(x)) for x in tm0.tile_extents]
        tile_m = te[0]
        tile_n = te[1] if len(te) >= 2 else 1
        tile_k = te[2] if len(te) >= 3 else 1
        tile_vol = math.prod(te)
    else:
        tile_m, tile_n, tile_k, tile_vol = 1, 1, 1, 1

    raw_st_mode = r0.get("staging_mode", r0.get("state_placement", r0.get("post_reduction_mode")))
    if raw_st_mode is None and ph0 is not None:
        raw_st_mode = ph0.staging_mode
    staging_mode = str(raw_st_mode) if raw_st_mode is not None else "direct_register"
    if staging_mode in {"direct_register", "registers", "none"}:
        staging_depth = 0
    else:
        st_scope = str(r0.get("staging_scope") or "")
        if st_scope and st_scope not in {"stage_both", "direct_register"}:
            staging_mode = f"{staging_mode}:{st_scope}"
        staging_depth = max(
            1,
            _int_or_default(
                r0.get("staging_depth"),
                ph0.staging_depth if ph0 is not None else 1,
            ),
        )

    swizzle_order = str(
        r0.get("swizzle_order")
        or (tm0.order if tm0 is not None else "lexicographic")
    )
    swizzle_group = max(
        1,
        _int_or_default(
            r0.get("swizzle_group"),
            tm0.swizzle_group_size if tm0 is not None else 1,
        ),
    )

    threads = max(
        1,
        _int_or_default(
            r0.get("threads"),
            kp0.grid.threads_per_cta if kp0 is not None else 64,
        ),
    )

    default_vec = 4
    if ph0 is not None and ph0.memory_accesses:
        default_vec = max(acc.vector_bytes_per_lane for acc in ph0.memory_accesses)
    vec_bytes = max(1, _int_or_default(r0.get("vec_bytes"), default_vec))

    unroll = max(
        1,
        _int_or_default(
            r0.get("unroll_factor"),
            kp0.live_values.unroll_factor if kp0 is not None else 1,
        ),
    )

    extra_regs: List[Tuple[Tuple[str, Any], ...]] = []
    for rd in reg_dicts[1:]:
        items: List[Tuple[str, Any]] = []
        for k in sorted(rd.keys()):
            v = rd[k]
            if isinstance(v, list):
                v = tuple(v)
            items.append((str(k), v))
        extra_regs.append(tuple(items))

    return _CandidateCoords(
        partition_key=part_key,
        is_fused=is_fused,
        has_materialized_temps=has_temps,
        num_kernels=num_k,
        engine=engine,
        split_k=split_k,
        split_order=split_order,
        residency_limit=residency_lim,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        tile_volume=tile_vol,
        staging_mode=staging_mode,
        staging_depth=staging_depth,
        swizzle_order=swizzle_order,
        swizzle_group_size=swizzle_group,
        threads_per_cta=threads,
        vector_bytes=vec_bytes,
        unroll_factor=unroll,
        extra_regions_key=tuple(extra_regs),
    )


def _numeric_axis_distance(a: _CandidateCoords, b: _CandidateCoords, axis_idx: int) -> float:
    """Proximity metric along a single logical axis so Stage 2 explores nearby values first."""
    if axis_idx == 2:
        return abs(math.log2(max(1, a.tile_m)) - math.log2(max(1, b.tile_m)))
    if axis_idx == 3:
        return abs(math.log2(max(1, a.tile_n)) - math.log2(max(1, b.tile_n)))
    if axis_idx == 4:
        return abs(math.log2(max(1, a.tile_k)) - math.log2(max(1, b.tile_k)))
    if axis_idx == 5:
        rl_pen = (
            0.0
            if a.residency_limit == b.residency_limit
            else 0.15 * abs(float(a.residency_limit - b.residency_limit))
        )
        return rl_pen + abs(math.log2(max(1, a.threads_per_cta)) - math.log2(max(1, b.threads_per_cta)))
    if axis_idx == 6:
        if a.staging_mode == b.staging_mode:
            mode_pen = 0.0
        elif a.staging_mode.split(":", 1)[0] == b.staging_mode.split(":", 1)[0]:
            mode_pen = 0.5
        else:
            mode_pen = 1.5
        return mode_pen + abs(float(a.staging_depth - b.staging_depth))
    if axis_idx == 7:
        ord_pen = 0.0 if a.swizzle_order == b.swizzle_order else 1.0
        return ord_pen + abs(math.log2(max(1, a.swizzle_group_size)) - math.log2(max(1, b.swizzle_group_size)))
    if axis_idx == 8:
        so_pen = 0.0 if a.split_order == b.split_order else 0.5
        return so_pen + abs(math.log2(max(1, a.split_k)) - math.log2(max(1, b.split_k)))
    if axis_idx == 9:
        return abs(math.log2(max(1, a.vector_bytes)) - math.log2(max(1, b.vector_bytes))) + abs(
            math.log2(max(1, a.unroll_factor)) - math.log2(max(1, b.unroll_factor))
        )
    return 0.0 if a.logical_axes[axis_idx] == b.logical_axes[axis_idx] else 1.0


def _build_stage1_coverage_buckets(
    coords_list: Sequence[_CandidateCoords],
) -> Tuple[List[Set[Any]], List[Set[Any]]]:
    """Build mandatory 1D structural buckets and 2D pairwise buckets for Stage 1 diversity."""
    vols_sorted = sorted({c.tile_volume for c in coords_list})
    min_vol = vols_sorted[0]
    max_vol = vols_sorted[-1]
    med_vol = vols_sorted[len(vols_sorted) // 2]

    def _tile_geom_bucket(c: _CandidateCoords) -> str:
        if c.tile_volume <= min_vol:
            return "smallest"
        if c.tile_volume >= max_vol:
            return "largest"
        if c.tile_volume == med_vol:
            return "median_exact"
        return "medium"

    buckets_1d: List[Set[Any]] = []
    buckets_2d: List[Set[Any]] = []

    for c in coords_list:
        t_b = _tile_geom_bucket(c)
        fus_b = (
            "fused" if c.is_fused else "unfused",
            "materialized" if c.has_materialized_temps else "in_place",
        )
        sk_b = "split_1" if c.split_k == 1 else f"split_gt1_{c.split_order}"
        st_b = (
            "direct_register"
            if c.staging_depth == 0
            else f"staged_{c.staging_mode}_d{c.staging_depth}"
        )
        sw_b = (
            "swizzle_1"
            if c.swizzle_group_size == 1
            else f"swizzle_gt1_{c.swizzle_order}_{c.swizzle_group_size}"
        )
        th_b = (c.threads_per_cta, c.residency_limit)

        b1: Set[Any] = {
            ("fusion", fus_b),
            ("partition", c.partition_key),
            ("split_regime", sk_b),
            ("split_exact", (c.split_k, c.split_order)),
            ("tile_geom", t_b),
            ("tile_aspect", "tall" if c.tile_m > c.tile_n else ("wide" if c.tile_n > c.tile_m else "square")),
            ("staging", st_b),
            ("swizzle_regime", "sw1" if c.swizzle_group_size == 1 else "sw_gt1"),
            ("swizzle_exact", sw_b),
            ("threads", th_b),
            ("engine", c.engine),
        }
        buckets_1d.append(b1)

        core_tags = (
            ("fus", c.is_fused),
            ("sk", sk_b),
            ("tile", (t_b, c.tile_m >= c.tile_n)),
            ("stg", st_b),
            ("swz", "sw1" if c.swizzle_group_size == 1 else f"sw{c.swizzle_group_size}"),
            ("thr", th_b),
            ("vec_unr", (c.vector_bytes, c.unroll_factor)),
        )
        b2: Set[Any] = set()
        for idx_a in range(len(core_tags)):
            for idx_b in range(idx_a + 1, len(core_tags)):
                b2.add((core_tags[idx_a], core_tags[idx_b]))
        buckets_2d.append(b2)

    return buckets_1d, buckets_2d


# ---------------------------------------------------------------------------
# Objective Extraction, Canonical Rank Key, and Multi-Start Search
# ---------------------------------------------------------------------------


def _extract_target_objective_us(
    score: NumericPlanScore,
    timing_mode: str,
) -> Optional[float]:
    """Return target latency (`us`) for `timing_mode`, or `None` when unsupported/unmeasured."""
    if score.support_status != "supported" or score.T_kernel_pure_us is None:
        return None
    if timing_mode == "pure_kernel":
        return float(score.T_kernel_pure_us)
    if timing_mode == "stream_amortized":
        return float(score.T_body_us)
    if timing_mode == "standalone_event":
        return float(score.T_full_us)
    if timing_mode == "graph_replay":
        return float(score.T_graph_replay_us) if score.T_graph_replay_us is not None else None
    raise ValueError(f"Unsupported timing_mode {timing_mode!r}")


def _score_rank_key(
    score: NumericPlanScore,
    canon_order_key: Tuple[int, Any],
    timing_mode: str,
) -> Tuple[int, float, float, float, Tuple[int, Any]]:
    """Canonical rank key independent of cosmetic `plan_id` strings."""
    obj_us = _extract_target_objective_us(score, timing_mode)
    is_unsupported = 0 if obj_us is not None else 1
    target_val = (
        obj_us
        if obj_us is not None
        else (float(score.T_body_us) if score.T_kernel_pure_us is not None else float("inf"))
    )
    pure_device_us = (
        float(score.T_kernel_pure_us)
        if score.T_kernel_pure_us is not None
        else float("inf")
    )
    return (
        is_unsupported,
        target_val,
        pure_device_us,
        float(score.device_body_us),
        canon_order_key,
    )


def _run_multistart_full_physics_search(
    unique_candidates: Sequence[LoweredCandidate],
    canon_keys: Sequence[Tuple[int, Any]],
    op_spec: OperatorSpec,
    compiled: CompiledProfile,
    ctx: ExecutionContext,
    evaluation_budget: int,
) -> Tuple[Dict[int, NumericPlanScore], float]:
    """Deterministic 3-stage multi-start full-physics search with zero proxy elimination."""
    n_total = len(unique_candidates)
    target_evals = min(evaluation_budget, n_total)
    coords = [_extract_candidate_coords(c) for c in unique_candidates]
    axes_list = [c.logical_axes for c in coords]
    min_ham_to_eval: List[int] = [99] * n_total
    evaluated: Dict[int, NumericPlanScore] = {}
    solver_eval_ms = 0.0

    def _pair_ham(idx_a: int, idx_b: int) -> int:
        la = axes_list[idx_a]
        lb = axes_list[idx_b]
        return sum(1 for x, y in zip(la, lb) if x != y)

    def _eval_idx(idx: int) -> NumericPlanScore:
        nonlocal solver_eval_ms
        if idx not in evaluated:
            t0 = time.perf_counter()
            evaluated[idx] = evaluate_numeric(
                unique_candidates[idx].plan,
                op_spec,
                compiled,
                ctx,
            )
            solver_eval_ms += (time.perf_counter() - t0) * 1000.0
            min_ham_to_eval[idx] = 0
            la_i = axes_list[idx]
            for j in range(n_total):
                cur_d = min_ham_to_eval[j]
                if cur_d > 0:
                    la_j = axes_list[j]
                    d = sum(1 for x, y in zip(la_i, la_j) if x != y)
                    if d < cur_d:
                        min_ham_to_eval[j] = d
        return evaluated[idx]

    def _rank_idx(idx: int) -> Tuple[int, float, float, float, Tuple[int, Any]]:
        return _score_rank_key(evaluated[idx], canon_keys[idx], ctx.timing_mode)

    def _pick_maximin_unexplored() -> Optional[int]:
        if len(evaluated) >= n_total:
            return None
        if not evaluated:
            return 0
        best_idx: Optional[int] = None
        best_dist = -1
        for j in range(n_total):
            if j in evaluated:
                continue
            min_d = min_ham_to_eval[j]
            if min_d > best_dist:
                best_dist = min_d
                best_idx = j
        return best_idx

    # Stage 1: Deterministic structural diversity & pairwise coverage
    stage1_budget = min(target_evals, min(32, max(1, evaluation_budget // 16)))
    buckets_1d, buckets_2d = _build_stage1_coverage_buckets(coords)
    covered_1d: Set[Any] = set()
    covered_2d: Set[Any] = set()

    for _ in range(stage1_budget):
        if len(evaluated) >= target_evals:
            break
        best_j: Optional[int] = None
        best_gain_key: Optional[Tuple[int, int, int, int]] = None

        for j in range(n_total):
            if j in evaluated:
                continue
            gain_1d = len(buckets_1d[j] - covered_1d)
            gain_2d = len(buckets_2d[j] - covered_2d)
            g_key = (gain_1d, gain_2d, min_ham_to_eval[j], -j)
            if best_gain_key is None or g_key > best_gain_key:
                best_gain_key = g_key
                best_j = j

        if best_j is None:
            break
        _eval_idx(best_j)
        covered_1d |= buckets_1d[best_j]
        covered_2d |= buckets_2d[best_j]

    if len(evaluated) >= target_evals:
        return evaluated, solver_eval_ms

    num_axes = 11
    one_coord_lines: List[Dict[Tuple[Any, ...], List[int]]] = [{} for _ in range(num_axes)]
    for idx, la in enumerate(axes_list):
        for a_idx in range(num_axes):
            ctx_sig = la[:a_idx] + la[a_idx + 1 :]
            one_coord_lines[a_idx].setdefault(ctx_sig, []).append(idx)

    def _unexplored_1coord_neighbors(center_idx: int) -> List[List[int]]:
        c_center = coords[center_idx]
        la = axes_list[center_idx]
        per_axis: List[List[int]] = []
        for a_idx in range(num_axes):
            ctx_sig = la[:a_idx] + la[a_idx + 1 :]
            peers = [
                j
                for j in one_coord_lines[a_idx].get(ctx_sig, ())
                if j != center_idx and j not in evaluated
            ]
            if peers:
                peers.sort(key=lambda j: (_numeric_axis_distance(c_center, coords[j], a_idx), j))
                per_axis.append(peers)
        return per_axis

    # Stage 2: Round-robin independent coordinate exploration with restarts
    stage1_used = len(evaluated)
    coord_budget = min(
        320,
        max(0, ((target_evals - stage1_used) * 2) // 3),
    )
    stage2_limit = min(target_evals, stage1_used + coord_budget)

    ranked_stage1 = sorted(evaluated.keys(), key=_rank_idx)
    num_starts = min(6, len(ranked_stage1))
    active_centers: List[int] = []
    visited_centers: Set[int] = set()

    for cand_idx in ranked_stage1:
        if len(active_centers) >= num_starts:
            break
        if not active_centers or all(
            _pair_ham(cand_idx, prev) >= 2 for prev in active_centers
        ):
            active_centers.append(cand_idx)
            visited_centers.add(cand_idx)
    for cand_idx in ranked_stage1:
        if len(active_centers) >= num_starts:
            break
        if cand_idx not in visited_centers:
            active_centers.append(cand_idx)
            visited_centers.add(cand_idx)

    def _select_restart_center() -> Optional[int]:
        ranked_now = sorted(evaluated.keys(), key=_rank_idx)
        for idx_r in ranked_now:
            if idx_r not in visited_centers and _unexplored_1coord_neighbors(idx_r):
                if all(
                    _pair_ham(idx_r, vc) >= 2
                    for vc in active_centers
                    if vc != idx_r
                ):
                    visited_centers.add(idx_r)
                    return idx_r
        for idx_r in ranked_now:
            if idx_r not in visited_centers and _unexplored_1coord_neighbors(idx_r):
                visited_centers.add(idx_r)
                return idx_r
        if len(evaluated) < stage2_limit:
            far_idx = _pick_maximin_unexplored()
            if far_idx is not None:
                _eval_idx(far_idx)
                visited_centers.add(far_idx)
                return far_idx
        return None

    slot = 0
    stalled_slots = 0
    while len(evaluated) < stage2_limit and active_centers and stalled_slots < len(active_centers):
        center = active_centers[slot]
        center_rk = _rank_idx(center)
        per_axis_neighbors = _unexplored_1coord_neighbors(center)

        if not per_axis_neighbors:
            new_center = _select_restart_center()
            if new_center is None:
                stalled_slots += 1
                slot = (slot + 1) % len(active_centers)
                continue
            active_centers[slot] = new_center
            stalled_slots = 0
            slot = (slot + 1) % len(active_centers)
            continue

        stalled_slots = 0
        improved = False
        for axis_peers in per_axis_neighbors:
            if len(evaluated) >= stage2_limit:
                break
            probe_j = axis_peers[0]
            _eval_idx(probe_j)
            if _rank_idx(probe_j) < center_rk:
                active_centers[slot] = probe_j
                visited_centers.add(probe_j)
                improved = True
                break

        if not improved and not _unexplored_1coord_neighbors(center) and len(evaluated) < stage2_limit:
            new_center = _select_restart_center()
            if new_center is not None:
                active_centers[slot] = new_center

        slot = (slot + 1) % len(active_centers)

    if len(evaluated) >= target_evals:
        return evaluated, solver_eval_ms

    # Stage 3: Mandatory coupled multi-parameter moves & maximin fill
    coupled_groups: Tuple[Tuple[int, ...], ...] = (
        (5, 7, 8),
        (2, 3, 4, 6, 7),
        (5, 9),
        (0, 2, 6),
    )

    expanded_coupled_centers: Set[Tuple[int, int]] = set()
    made_progress = True
    while len(evaluated) < target_evals and made_progress:
        made_progress = False
        champions = sorted(evaluated.keys(), key=_rank_idx)[:8]

        for g_idx, grp_axes in enumerate(coupled_groups):
            if len(evaluated) >= target_evals:
                break
            grp_set = set(grp_axes)
            outside_axes = tuple(a for a in range(num_axes) if a not in grp_set)

            for champ_idx in champions:
                if len(evaluated) >= target_evals:
                    break
                if (champ_idx, g_idx) in expanded_coupled_centers:
                    continue
                expanded_coupled_centers.add((champ_idx, g_idx))

                c_champ = coords[champ_idx]
                la_champ = axes_list[champ_idx]
                champ_rk = _rank_idx(champ_idx)

                coupled_cands: List[Tuple[int, float, int]] = []
                for j in range(n_total):
                    if j in evaluated:
                        continue
                    c_j = coords[j]
                    la_j = axes_list[j]
                    diff_in_grp = sum(1 for a in grp_axes if la_j[a] != la_champ[a])
                    if g_idx == 3 and c_j.has_materialized_temps != c_champ.has_materialized_temps:
                        diff_in_grp += 1
                    if diff_in_grp < 2:
                        continue
                    outside_ham = sum(1 for a in outside_axes if la_j[a] != la_champ[a])
                    inside_dist = sum(_numeric_axis_distance(c_champ, c_j, a) for a in grp_axes)
                    coupled_cands.append((outside_ham, inside_dist, j))

                if not coupled_cands:
                    continue
                coupled_cands.sort()

                batch_cap = min(6, target_evals - len(evaluated), len(coupled_cands))
                found_new_best = False
                for _, _, cand_j in coupled_cands[:batch_cap]:
                    if cand_j in evaluated:
                        continue
                    _eval_idx(cand_j)
                    made_progress = True
                    if _rank_idx(cand_j) < champ_rk:
                        found_new_best = True
                        break
                if found_new_best:
                    break

    while len(evaluated) < target_evals:
        far_j = _pick_maximin_unexplored()
        if far_j is None:
            break
        _eval_idx(far_j)

    return evaluated, solver_eval_ms


# ---------------------------------------------------------------------------
# Continuation-Aware Pareto Frontier & Public Search Entrypoints
# ---------------------------------------------------------------------------


def _plan_output_l2_warm_class(plan: ProgramPlan, compiled: CompiledProfile) -> Tuple[str, Tuple[str, ...]]:
    """Derive outgoing L2 continuation retention class of a plan's final kernel."""
    l2_cap = 0
    mh_ev = compiled.hw.core.get("memory_hierarchy")
    if mh_ev is not None and isinstance(mh_ev.value, Mapping):
        raw_l2 = mh_ev.value.get("l2_total_bytes", mh_ev.value.get("l2_capacity_bytes", 0))
        if isinstance(raw_l2, int) and not isinstance(raw_l2, bool) and raw_l2 > 0:
            l2_cap = raw_l2
    if l2_cap <= 0:
        l2_cap = 8 * 1024 * 1024

    last_kp = plan.kernels[-1]
    read_uniq: Dict[str, int] = {}
    write_uniq: Dict[str, int] = {}
    write_policies: List[str] = []

    for ph in last_kp.all_phases:
        for acc in ph.memory_accesses:
            if acc.direction in {"shared_read", "shared_write"}:
                continue
            if acc.direction in {"write", "rmw"}:
                write_uniq[acc.allocation_id] = max(write_uniq.get(acc.allocation_id, 0), acc.unique_bytes)
                if acc.cache_policy not in write_policies:
                    write_policies.append(acc.cache_policy)
            else:
                read_uniq[acc.allocation_id] = max(read_uniq.get(acc.allocation_id, 0), acc.unique_bytes)

    out_b = sum(write_uniq.values())
    tot_b = out_b + sum(v for k, v in read_uniq.items() if k not in write_uniq)

    if tot_b <= l2_cap:
        bucket = "l2_full_final_resident"
    elif out_b <= l2_cap:
        bucket = "l2_output_only_resident"
    else:
        bucket = "l2_streaming_evicted"

    return (bucket, tuple(sorted(write_policies)))


def _build_pareto_frontier(
    ranked_items: Sequence[Tuple[int, LoweredCandidate, NumericPlanScore, Tuple[int, Any]]],
    win_idx: int,
    win_eval_plan: Optional[EvaluatedProgramPlan],
    op_spec: OperatorSpec,
    compiled: CompiledProfile,
    ctx: ExecutionContext,
) -> Tuple[Tuple[EvaluatedProgramPlan, ...], bool]:
    """Compute continuation-aware non-dominated Pareto frontier and `(frontier, pareto_truncated)`.

    Plans in different `(output_l2_warm_class, kernel_launches)` continuation classes never collapse
    each other because downstream Stage-2 operators experience distinct incoming L2 warm states.
    """
    resolved: List[
        Tuple[
            float,
            int,
            int,
            Tuple[str, Tuple[str, ...]],
            Tuple[int, Any],
            int,
            LoweredCandidate,
            NumericPlanScore,
        ]
    ] = []
    for idx, cand, score, c_key in ranked_items:
        obj_us = _extract_target_objective_us(score, ctx.timing_mode)
        if obj_us is None:
            continue
        warm_cls = _plan_output_l2_warm_class(cand.plan, compiled)
        resolved.append(
            (
                obj_us,
                int(score.peak_workspace_bytes),
                int(score.kernel_launches),
                warm_cls,
                c_key,
                idx,
                cand,
                score,
            )
        )

    if not resolved:
        return (), False

    resolved.sort(key=lambda item: (item[0], item[1], item[2], item[4]))

    # Keep canonical best representative per distinct (obj_us, ws_b, k_cnt, warm_cls) point
    distinct_points: List[
        Tuple[
            float,
            int,
            int,
            Tuple[str, Tuple[str, ...]],
            int,
            LoweredCandidate,
            NumericPlanScore,
        ]
    ] = []
    seen_quads: Set[Tuple[float, int, int, Tuple[str, Tuple[str, ...]]]] = set()
    for obj_us, ws_b, k_cnt, warm_cls, _c_key, idx, cand, score in resolved:
        quad = (obj_us, ws_b, k_cnt, warm_cls)
        if quad not in seen_quads:
            seen_quads.add(quad)
            distinct_points.append((obj_us, ws_b, k_cnt, warm_cls, idx, cand, score))

    # Within each continuation class (warm_cls, k_cnt), apply strict (obj_us, ws_b) Pareto dominance;
    # across identical warm_cls, also eliminate strictly worse (obj_us, ws_b, k_cnt) points ONLY when warm_cls matches!
    non_dominated: List[Tuple[int, LoweredCandidate, NumericPlanScore]] = []
    accepted_by_warm: Dict[Tuple[str, Tuple[str, ...]], List[Tuple[float, int, int]]] = {}

    for obj_us, ws_b, k_cnt, warm_cls, idx, cand, score in distinct_points:
        same_warm_accepted = accepted_by_warm.get(warm_cls, [])
        # Preserve distinct kernel_launches continuation points unless dominated within the SAME (warm_cls, k_cnt)!
        is_dominated = any(
            prev_k == k_cnt
            and prev_obj <= obj_us
            and prev_ws <= ws_b
            and (prev_obj < obj_us or prev_ws < ws_b)
            for prev_obj, prev_ws, prev_k in same_warm_accepted
        )
        if not is_dominated:
            accepted_by_warm.setdefault(warm_cls, []).append((obj_us, ws_b, k_cnt))
            non_dominated.append((idx, cand, score))

    pareto_truncated = len(non_dominated) > MAX_MATERIALIZED_PARETO_POINTS
    materialized_slice = non_dominated[:MAX_MATERIALIZED_PARETO_POINTS]

    pareto_plans: List[EvaluatedProgramPlan] = []
    for idx, cand, score in materialized_slice:
        if idx == win_idx and win_eval_plan is not None:
            pareto_plans.append(win_eval_plan)
        else:
            rep = materialize_report(cand.plan, score, op_spec, compiled, ctx)
            pareto_plans.append(
                EvaluatedProgramPlan(
                    plan=cand.plan,
                    profile_digest=compiled.profile_digest,
                    context_digest=score.context_digest,
                    composition=rep["composition"],
                )
            )
    return tuple(pareto_plans), pareto_truncated


def _resolve_effective_enumeration_certificate(
    grammar_ver: str,
    unique_candidates: Sequence[LoweredCandidate],
    lowering_result: Optional[LoweringResult],
    *,
    had_rejected_candidates: bool = False,
) -> EnumerationCertificate:
    """Validate enumeration provenance and distinct legality/equivalence digests against verified candidates."""
    n_legal = len(unique_candidates)
    actual_sig_dig = _canonical_signatures_digest(grammar_ver, unique_candidates)
    actual_leg_dig = _legality_proofs_digest(grammar_ver, unique_candidates)

    if lowering_result is None or lowering_result.enumeration_certificate is None:
        is_complete_empty = (
            n_legal == 0 and lowering_result is not None and not had_rejected_candidates
        )
        return EnumerationCertificate(
            grammar_version=grammar_ver,
            generator_complete=is_complete_empty,
            truncation_reasons=(
                ()
                if is_complete_empty
                else (
                    ("rejected_stale_or_illegal_candidate_in_search",)
                    if had_rejected_candidates
                    else ("unverified_external_candidate_sequence",)
                )
            ),
            exact_legal_count=(0 if is_complete_empty else None),
            legal_count_lower_bound=n_legal,
            legality_proof_digest=actual_leg_dig,
            canonical_equivalence_digest=actual_sig_dig,
        )

    raw_cert = lowering_result.enumeration_certificate
    if had_rejected_candidates:
        reasons = tuple(
            dict.fromkeys(
                list(raw_cert.truncation_reasons)
                + ["rejected_stale_or_illegal_candidate_after_lowering"]
            )
        )
        return EnumerationCertificate(
            grammar_version=raw_cert.grammar_version,
            generator_complete=False,
            truncation_reasons=reasons,
            exact_legal_count=None,
            legal_count_lower_bound=n_legal,
            legality_proof_digest=actual_leg_dig,
            canonical_equivalence_digest=actual_sig_dig,
        )

    if not raw_cert.generator_complete:
        return EnumerationCertificate(
            grammar_version=raw_cert.grammar_version,
            generator_complete=False,
            truncation_reasons=raw_cert.truncation_reasons,
            exact_legal_count=None,
            legal_count_lower_bound=max(n_legal, raw_cert.legal_count_lower_bound),
            legality_proof_digest=actual_leg_dig,
            canonical_equivalence_digest=actual_sig_dig,
        )

    if (
        raw_cert.exact_legal_count != n_legal
        or raw_cert.canonical_equivalence_digest != actual_sig_dig
        or raw_cert.legality_proof_digest != actual_leg_dig
    ):
        return EnumerationCertificate(
            grammar_version=raw_cert.grammar_version,
            generator_complete=False,
            truncation_reasons=("candidate_sequence_modified_after_lowering",),
            exact_legal_count=None,
            legal_count_lower_bound=n_legal,
            legality_proof_digest=actual_leg_dig,
            canonical_equivalence_digest=actual_sig_dig,
        )

    return raw_cert


def search_candidates(
    candidates: Sequence[LoweredCandidate],
    op_spec: OperatorSpec,
    hw: Union[HardwareProfile, CompiledProfile],
    ctx: ExecutionContext,
    *,
    analyzed: Optional[AnalyzedWorkload] = None,
    lowering_result: Optional[LoweringResult] = None,
    search_mode: str = "auto",
    evaluation_budget: int = 512,
    prior_analysis_ms: float = 0.0,
    prior_generation_and_legality_ms: float = 0.0,
) -> SearchResult:
    """Search verified `LoweredCandidate`s using the real full-physics solver with zero heuristic pruning."""
    t_search_start = time.perf_counter()

    if not isinstance(op_spec, OperatorSpec):
        raise TypeError("op_spec must be an OperatorSpec")
    compiled = ensure_compiled_profile(hw)
    if not isinstance(ctx, ExecutionContext):
        raise TypeError("ctx must be an ExecutionContext")
    if search_mode not in VALID_SEARCH_MODES_INPUT:
        raise ValueError(
            f"search_mode must be in {VALID_SEARCH_MODES_INPUT}, got {search_mode!r}"
        )
    if isinstance(evaluation_budget, bool) or not isinstance(evaluation_budget, int) or evaluation_budget < 1:
        raise ValueError(f"evaluation_budget must be a positive int, got {evaluation_budget!r}")

    validate_warm_cache_protocol(ctx)

    candidates_seq = tuple(candidates)
    for cand in candidates_seq:
        if not isinstance(cand, LoweredCandidate):
            raise TypeError(f"candidates must contain LoweredCandidate instances, got {type(cand).__name__}")

    # 1. Mandatory structural & cryptographic certificate verification BEFORE deduplication or evaluation!
    #    Recomputes canonical_plan_signature(cand.plan) and verifies LegalityCertificate digest binding
    #    so mutated plans carrying stale signatures or stale certificates can NEVER be selected or certified.
    rewrite_sites_map = (
        lowering_result.rewrite_sites_by_id if lowering_result is not None else None
    )
    had_rejected_in_search = False
    search_rejected_reasons: List[str] = []

    def _record_search_rejection(reason: str) -> None:
        nonlocal had_rejected_in_search
        had_rejected_in_search = True
        if len(search_rejected_reasons) < 16 and reason not in search_rejected_reasons:
            search_rejected_reasons.append(reason)

    dedup_by_sig: Dict[Tuple[Any, ...], Tuple[Tuple[int, Any], LoweredCandidate]] = {}
    for cand in candidates_seq:
        if not cand.legality.is_legal or bool(cand.legality.violations):
            _record_search_rejection(
                f"Candidate {cand.plan.plan_id!r} carries an illegal LegalityCertificate"
            )
            continue

        actual_sig = canonical_plan_signature(cand.plan)
        if actual_sig != cand.canonical_signature:
            _record_search_rejection(
                f"Candidate {cand.plan.plan_id!r} failed canonical_plan_signature integrity check "
                "(plan mutated after lowering while retaining stale canonical_signature)"
            )
            continue

        actual_plan_dig = compute_structural_plan_digest(cand.plan)
        if (
            bool(cand.legality.bound_plan_digest)
            and cand.legality.bound_plan_digest != actual_plan_dig
        ):
            if analyzed is not None:
                fresh_cert = verify_plan_legality(
                    analyzed=analyzed,
                    plan=cand.plan,
                    hw=compiled.hw,
                    ctx=ctx,
                    applied_rewrites=cand.applied_rewrites,
                    rewrite_sites=rewrite_sites_map,
                )
                if not fresh_cert.is_legal:
                    for viol in fresh_cert.violations:
                        _record_search_rejection(viol)
                    continue
                cand = LoweredCandidate(
                    plan=cand.plan,
                    canonical_signature=actual_sig,
                    applied_rewrites=cand.applied_rewrites,
                    legality=fresh_cert,
                    strategy_params=cand.strategy_params,
                )
            else:
                _record_search_rejection(
                    f"Candidate {cand.plan.plan_id!r} failed bound_plan_digest check "
                    "(plan mutated after LegalityCertificate was issued)"
                )
                continue
        elif analyzed is not None:
            exp_cert_dig, exp_plan_dig = compute_legality_certificate_digest(
                analyzed,
                cand.plan,
                compiled.hw,
                ctx,
                is_legal=True,
                violations=(),
                verifier_version=LEGALITY_VERIFIER_VERSION,
            )
            if (
                cand.legality.verifier_version != LEGALITY_VERIFIER_VERSION
                or not cand.legality.certificate_digest
                or cand.legality.certificate_digest != exp_cert_dig
                or cand.legality.bound_plan_digest != exp_plan_dig
            ):
                fresh_cert = verify_plan_legality(
                    analyzed=analyzed,
                    plan=cand.plan,
                    hw=compiled.hw,
                    ctx=ctx,
                    applied_rewrites=cand.applied_rewrites,
                    rewrite_sites=rewrite_sites_map,
                )
                if not fresh_cert.is_legal:
                    for viol in fresh_cert.violations:
                        _record_search_rejection(viol)
                    continue
                cand = LoweredCandidate(
                    plan=cand.plan,
                    canonical_signature=actual_sig,
                    applied_rewrites=cand.applied_rewrites,
                    legality=fresh_cert,
                    strategy_params=cand.strategy_params,
                )
        elif not cand.legality.bound_plan_digest:
            # Unbound external OperatorSpec-only candidate: enforce basic non-empty physical realization
            if any(len(kp.all_phases) == 0 for kp in cand.plan.kernels):
                _record_search_rejection(
                    f"Unbound candidate {cand.plan.plan_id!r} contains an empty kernel with 0 phases"
                )
                continue
            if op_spec.compulsory_flops > 0 and not any(
                len(ph.instructions) > 0 for kp in cand.plan.kernels for ph in kp.all_phases
            ):
                _record_search_rejection(
                    f"Unbound candidate {cand.plan.plan_id!r} executes 0 compute instructions for compulsory_flops > 0"
                )
                continue
            if op_spec.compulsory_read_bytes > 0 and not any(
                acc.direction in {"read", "rmw", "staged_global_to_shared"}
                for kp in cand.plan.kernels
                for ph in kp.all_phases
                for acc in ph.memory_accesses
            ):
                _record_search_rejection(
                    f"Unbound candidate {cand.plan.plan_id!r} performs 0 input reads for compulsory_read_bytes > 0"
                )
                continue
        else:
            cand = LoweredCandidate(
                plan=cand.plan,
                canonical_signature=actual_sig,
                applied_rewrites=cand.applied_rewrites,
                legality=cand.legality,
                strategy_params=cand.strategy_params,
            )

        c_key = _canonical_order_key(actual_sig)
        existing = dedup_by_sig.get(actual_sig)
        if existing is None or cand.plan.plan_id < existing[1].plan.plan_id:
            dedup_by_sig[actual_sig] = (c_key, cand)

    ordered_unique = sorted(dedup_by_sig.values(), key=lambda pair: pair[0])
    canon_keys: Tuple[Tuple[int, Any], ...] = tuple(pair[0] for pair in ordered_unique)
    unique_candidates: Tuple[LoweredCandidate, ...] = tuple(pair[1] for pair in ordered_unique)
    n_legal = len(unique_candidates)

    grammar_ver = (
        lowering_result.grammar_version
        if lowering_result is not None
        else str(op_spec.params.get("grammar_version", GRAMMAR_VERSION))
    )
    eff_enum_cert = _resolve_effective_enumeration_certificate(
        grammar_ver,
        unique_candidates,
        lowering_result,
        had_rejected_candidates=had_rejected_in_search,
    )

    if lowering_result is not None and not had_rejected_in_search and eff_enum_cert == lowering_result.enumeration_certificate:
        eff_lowering = lowering_result
    elif lowering_result is not None:
        merged_rej_samples = tuple(
            dict.fromkeys(list(lowering_result.rejected_reasons_sample) + search_rejected_reasons)
        )[:16]
        eff_lowering = LoweringResult(
            grammar_version=grammar_ver,
            operator_spec=op_spec,
            candidates=unique_candidates,
            local_rewrites_by_site=lowering_result.local_rewrites_by_site,
            total_generated_before_dedup=lowering_result.total_generated_before_dedup,
            total_unique_legal=n_legal,
            total_rejected_illegal=lowering_result.total_rejected_illegal + (1 if had_rejected_in_search else 0),
            rejected_reasons_sample=merged_rej_samples,
            rewrite_sites_by_id=lowering_result.rewrite_sites_by_id,
            enumeration_certificate=eff_enum_cert,
        )
    else:
        eff_lowering = LoweringResult(
            grammar_version=grammar_ver,
            operator_spec=op_spec,
            candidates=unique_candidates,
            local_rewrites_by_site={},
            total_generated_before_dedup=len(candidates_seq),
            total_unique_legal=n_legal,
            total_rejected_illegal=len(search_rejected_reasons),
            rejected_reasons_sample=tuple(search_rejected_reasons),
            rewrite_sites_by_id={},
            enumeration_certificate=eff_enum_cert,
        )

    # 2. Strict lower-bound certificate & empirical reference
    strict_cert = compute_strict_bounds(op_spec, compiled.hw, ctx, analyzed=analyzed)
    emp_ref = compute_empirical_reference(op_spec, compiled.hw, ctx, analyzed=analyzed)
    combined_terms = tuple(strict_cert.terms) + tuple(emp_ref["terms"])
    combined_eids = _dedup_strings(list(strict_cert.evidence_ids) + list(emp_ref["evidence_ids"]))
    combined_cert = BoundCertificate(
        strict_bound_us=strict_cert.strict_bound_us,
        empirical_ref_us=emp_ref["L_ref_empirical_us"],
        dominant_strict_term_id=strict_cert.dominant_strict_term_id,
        dominant_empirical_term_id=emp_ref["dominant_term_id"],
        terms=combined_terms,
        certificate_status=strict_cert.certificate_status,
        assumptions=strict_cert.assumptions,
        evidence_ids=combined_eids,
    )

    has_warm_inputs = bool(ctx.input_l2_warm_bytes) and any(
        int(v) > 0 for v in ctx.input_l2_warm_bytes.values()
    )
    proto_warm = any(
        tok in ctx.cache_protocol.lower() for tok in ("warm", "l2_resident", "stage2_carried")
    )
    in_reqs: List[TensorRequirement] = []
    for t in op_spec.inputs:
        t_sharding: Optional[Tuple[Optional[str], ...]] = None
        if analyzed is not None and t.name in analyzed.tensor_map:
            raw_sh = analyzed.tensor_map[t.name].ownership.sharding
            if raw_sh:
                t_sharding = raw_sh
        in_reqs.append(
            TensorRequirement(
                tensor_name=t.name,
                required_layout=t.layout,
                min_alignment_bytes=min(16, t.alignment_bytes),
                expected_cache_state=(
                    "warm"
                    if (
                        int(ctx.input_l2_warm_bytes.get(t.name, 0)) > 0
                        or (proto_warm and not has_warm_inputs)
                    )
                    else "cold"
                ),
                sharding=t_sharding,
            )
        )
    in_reqs_tuple = tuple(in_reqs)

    t_prep_done = time.perf_counter()
    prep_ms = max(0.0, (t_prep_done - t_search_start) * 1000.0)

    # 3. Empty candidate space handling (e.g., unsupported hardware matrix precision or distributed collective)
    if n_legal == 0:
        out_guars_empty: List[TensorGuarantee] = []
        for t in op_spec.outputs:
            out_sh: Optional[Tuple[Optional[str], ...]] = None
            if analyzed is not None and t.name in analyzed.tensor_map:
                raw_sh = analyzed.tensor_map[t.name].ownership.sharding
                if raw_sh:
                    out_sh = raw_sh
            out_guars_empty.append(
                TensorGuarantee(
                    tensor_name=t.name,
                    produced_layout=t.layout,
                    alignment_bytes=min(16, t.alignment_bytes),
                    ready_phase_id=None,
                    sharding=out_sh,
                )
            )

        empty_lims: List[str] = []
        if strict_cert.strict_bound_us is None:
            empty_lims.append(
                "L_bound_strict_us is None because HardwareProfile provides empirical measured envelopes "
                "rather than documented architectural upper bounds."
            )
        for rej in eff_lowering.rejected_reasons_sample[:4]:
            empty_lims.append(f"Rejected during legality verification: {rej}")
        empty_lims.append(
            "Zero legal execution plans satisfied workload and HardwareProfile constraints."
        )

        op_res_empty = OperatorResult(
            operator_id=op_spec.operator_id,
            hardware_profile_id=compiled.profile_id,
            context_id=ctx.context_id,
            timing_mode=ctx.timing_mode,
            L_bound_strict_us=strict_cert.strict_bound_us,
            L_ref_empirical_us=emp_ref["L_ref_empirical_us"],
            T_hw_attainable_us=None,
            prediction_interval_us=None,
            occupancy_sensitivity_interval_us=None,
            device_body_us=None,
            boundary_overhead_us=None,
            selected_plan=None,
            phases=(),
            alternatives=(),
            input_requirements=in_reqs_tuple,
            output_guarantees=tuple(out_guars_empty),
            workspace_bytes=0,
            resource_usage=ResourceSummary(),
            composition=None,
            bound_certificate=combined_cert,
            support_status="unsupported",
            coverage_status="unsupported",
            evidence_status="unsupported",
            witness_status="not_applicable",
            T_vendor_optional_us=None,
            evidence_ids=combined_eids,
            assumptions=tuple(strict_cert.assumptions),
            limitations=tuple(empty_lims),
        )
        rank_empty_ms = max(0.0, (time.perf_counter() - t_prep_done) * 1000.0) + prep_ms
        wall_ms_empty = prior_analysis_ms + prior_generation_and_legality_ms + rank_empty_ms
        cov_empty = SearchCoverage(
            grammar_version=grammar_ver,
            search_mode="empty",
            legal_unique_count=(0 if eff_enum_cert.generator_complete else None),
            legal_unique_count_lower_bound=0,
            evaluated_unique_count=0,
            unresolved_count=0,
            coverage_fraction=None,
            search_completeness="empty",
            declared_space_optimum_proven=False,
            wall_time_ms=wall_ms_empty,
            avg_eval_ms_per_plan=0.0,
            analysis_ms=prior_analysis_ms,
            generation_and_legality_ms=prior_generation_and_legality_ms,
            physical_evaluation_ms=0.0,
            ranking_and_materialization_ms=rank_empty_ms,
            pareto_truncated=False,
            enumeration_certificate=eff_enum_cert,
        )
        return SearchResult(
            operator_result=op_res_empty,
            selected_evaluated_plan=None,
            pareto_frontier=(),
            selection_objective=ctx.timing_mode,
            selected_objective_us=None,
            search_coverage=cov_empty,
            analyzed_workload=analyzed,
            lowering_result=eff_lowering,
        )

    # 4. Mode E (Exhaustive over certified complete grammar) vs Mode M (3-Stage Multi-Start Full-Physics)
    eval_all_submitted = (
        search_mode == "exhaustive_audit"
        or search_mode in {"exhaustive", "exhaustive_declared_space"}
        or (search_mode == "auto" and n_legal <= evaluation_budget)
    )

    if eval_all_submitted:
        t_eval_start = time.perf_counter()
        evaluated_by_idx: Dict[int, NumericPlanScore] = {
            idx: evaluate_numeric(cand.plan, op_spec, compiled, ctx)
            for idx, cand in enumerate(unique_candidates)
        }
        eval_elapsed_ms = max(0.0, (time.perf_counter() - t_eval_start) * 1000.0)
        if search_mode == "exhaustive_audit":
            search_mode_used = "exhaustive_audit"
        elif eff_enum_cert.generator_complete:
            search_mode_used = "exhaustive_declared_space"
        else:
            search_mode_used = "multistart_full_physics"
    else:
        evaluated_by_idx, eval_elapsed_ms = _run_multistart_full_physics_search(
            unique_candidates=unique_candidates,
            canon_keys=canon_keys,
            op_spec=op_spec,
            compiled=compiled,
            ctx=ctx,
            evaluation_budget=evaluation_budget,
        )
        search_mode_used = "multistart_full_physics"

    t_rank_start = time.perf_counter()
    n_evaluated = len(evaluated_by_idx)
    unresolved_count = sum(
        1
        for sc in evaluated_by_idx.values()
        if _extract_target_objective_us(sc, ctx.timing_mode) is None
    )

    if (
        eff_enum_cert.generator_complete
        and eff_enum_cert.exact_legal_count is not None
        and n_evaluated == eff_enum_cert.exact_legal_count
    ):
        search_completeness = "exhaustive_declared_space"
        legal_unique_count: Optional[int] = eff_enum_cert.exact_legal_count
        coverage_fraction: Optional[float] = 1.0
        declared_opt_proven = (unresolved_count == 0)
    elif eff_enum_cert.generator_complete and eff_enum_cert.exact_legal_count is not None:
        search_completeness = "incomplete"
        legal_unique_count = eff_enum_cert.exact_legal_count
        coverage_fraction = float(n_evaluated) / float(max(1, eff_enum_cert.exact_legal_count))
        declared_opt_proven = False
    else:
        search_completeness = "incomplete"
        legal_unique_count = None
        coverage_fraction = None
        declared_opt_proven = False

    legal_lower_bound = max(n_legal, eff_enum_cert.legal_count_lower_bound)

    # 5. Canonical structural ranking & authoritative Stage-2 CompositionRecord materialization
    ranked_items: List[Tuple[int, LoweredCandidate, NumericPlanScore, Tuple[int, Any]]] = sorted(
        (
            (idx, unique_candidates[idx], sc, canon_keys[idx])
            for idx, sc in evaluated_by_idx.items()
        ),
        key=lambda item: _score_rank_key(item[2], item[3], ctx.timing_mode),
    )

    win_idx, win_cand, win_score, _ = ranked_items[0]
    win_obj_us = _extract_target_objective_us(win_score, ctx.timing_mode)
    is_win_supported = win_obj_us is not None

    win_eval_plan_raw = evaluate_program_plan(win_cand.plan, op_spec, compiled, ctx)
    win_pred = materialize_report(win_cand.plan, win_score, op_spec, compiled, ctx)
    authoritative_comp: CompositionRecord = win_eval_plan_raw.composition
    win_eval_plan = EvaluatedProgramPlan(
        plan=win_cand.plan,
        profile_digest=win_eval_plan_raw.profile_digest,
        context_digest=win_eval_plan_raw.context_digest,
        composition=authoritative_comp,
    )

    # Freeze OperatorResult.T_hw_attainable_us strictly as pure device kernel execution time!
    pure_hw_attainable_us: Optional[float] = (
        float(authoritative_comp.timing.T_kernel_pure_us)
        if (is_win_supported and authoritative_comp.timing.T_kernel_pure_us is not None)
        else None
    )

    plan_summaries: List[PlanSummary] = []
    for _idx, cand_i, sc_i, _ck in ranked_items:
        obj_i = _extract_target_objective_us(sc_i, ctx.timing_mode)
        note_str = f"provenance={cand_i.plan.execution_provenance}"
        if obj_i is None:
            note_str = f"{note_str}; unresolved_objective ({ctx.timing_mode}=None)"
        plan_summaries.append(
            PlanSummary(
                plan_id=cand_i.plan.plan_id,
                strategy_family=cand_i.plan.strategy_family,
                predicted_total_us=obj_i if obj_i is not None else 0.0,
                device_body_us=float(sc_i.device_body_us),
                boundary_overhead_us=(
                    float(sc_i.boundary_overhead_us)
                    if sc_i.boundary_overhead_us is not None
                    else None
                ),
                kernel_launches=int(sc_i.kernel_launches),
                workspace_bytes=int(sc_i.peak_workspace_bytes),
                dominant_bottleneck=str(sc_i.dominant_bottleneck),
                evidence_status=str(sc_i.evidence_status),
                notes=note_str,
            )
        )

    output_ready_map: Mapping[str, Optional[str]] = win_pred["output_ready_phase_ids"]
    out_guars: List[TensorGuarantee] = []
    for t in op_spec.outputs:
        out_sh_t: Optional[Tuple[Optional[str], ...]] = None
        if analyzed is not None and t.name in analyzed.tensor_map:
            raw_sh = analyzed.tensor_map[t.name].ownership.sharding
            if raw_sh:
                out_sh_t = raw_sh
        out_guars.append(
            TensorGuarantee(
                tensor_name=t.name,
                produced_layout=t.layout,
                alignment_bytes=min(16, t.alignment_bytes),
                ready_phase_id=output_ready_map.get(t.name),
                sharding=out_sh_t,
            )
        )

    all_eids = _dedup_strings(list(combined_eids) + list(win_pred["evidence_ids"]))
    limitations: List[str] = list(win_score.timing_limitations)
    if strict_cert.strict_bound_us is None:
        limitations.append(
            "L_bound_strict_us is None because HardwareProfile provides empirical measured envelopes "
            "rather than documented architectural upper bounds."
        )
    if not declared_opt_proven:
        denom_str = str(legal_unique_count) if legal_unique_count is not None else f">={legal_lower_bound}"
        limitations.append(
            f"Search evaluated {n_evaluated}/{denom_str} declared legal plans under budget={evaluation_budget}; "
            f"declared-space optimality is not proven (truncation={list(eff_enum_cert.truncation_reasons)})."
        )

    op_result = OperatorResult(
        operator_id=op_spec.operator_id,
        hardware_profile_id=compiled.profile_id,
        context_id=ctx.context_id,
        timing_mode=ctx.timing_mode,
        L_bound_strict_us=strict_cert.strict_bound_us,
        L_ref_empirical_us=emp_ref["L_ref_empirical_us"],
        T_hw_attainable_us=pure_hw_attainable_us,
        prediction_interval_us=None,
        occupancy_sensitivity_interval_us=(
            win_pred["occupancy_sensitivity_interval_us"] if is_win_supported else None
        ),
        device_body_us=float(win_pred["device_body_us"]) if is_win_supported else None,
        boundary_overhead_us=(
            float(win_pred["boundary_overhead_us"])
            if (is_win_supported and win_pred["boundary_overhead_us"] is not None)
            else None
        ),
        selected_plan=win_cand.plan if is_win_supported else None,
        phases=tuple(win_pred["phase_breakdowns"]),
        alternatives=tuple(plan_summaries),
        input_requirements=in_reqs_tuple,
        output_guarantees=tuple(out_guars),
        workspace_bytes=int(authoritative_comp.peak_workspace_bytes),
        resource_usage=win_pred["resource_summary"],
        composition=authoritative_comp,
        bound_certificate=combined_cert,
        support_status=str(win_pred["support_status"]) if is_win_supported else "unsupported",
        coverage_status=str(win_pred["coverage_status"]) if is_win_supported else "unsupported",
        evidence_status=str(win_pred["evidence_status"]) if is_win_supported else "unsupported",
        witness_status="unwitnessed" if is_win_supported else "not_applicable",
        T_vendor_optional_us=None,
        evidence_ids=all_eids,
        assumptions=tuple(strict_cert.assumptions),
        limitations=tuple(limitations),
    )

    pareto_frontier, pareto_truncated = _build_pareto_frontier(
        ranked_items=ranked_items,
        win_idx=win_idx,
        win_eval_plan=win_eval_plan if is_win_supported else None,
        op_spec=op_spec,
        compiled=compiled,
        ctx=ctx,
    )

    ranking_and_mat_ms = max(0.0, (time.perf_counter() - t_rank_start) * 1000.0) + prep_ms
    search_call_ms = max(0.0, (time.perf_counter() - t_search_start) * 1000.0)
    total_wall_ms = prior_analysis_ms + prior_generation_and_legality_ms + search_call_ms
    avg_eval_ms = eval_elapsed_ms / float(max(1, n_evaluated))

    coverage = SearchCoverage(
        grammar_version=grammar_ver,
        search_mode=search_mode_used,
        legal_unique_count=legal_unique_count,
        legal_unique_count_lower_bound=legal_lower_bound,
        evaluated_unique_count=n_evaluated,
        unresolved_count=unresolved_count,
        coverage_fraction=coverage_fraction,
        search_completeness=search_completeness,
        declared_space_optimum_proven=declared_opt_proven,
        wall_time_ms=total_wall_ms,
        avg_eval_ms_per_plan=avg_eval_ms,
        analysis_ms=prior_analysis_ms,
        generation_and_legality_ms=prior_generation_and_legality_ms,
        physical_evaluation_ms=eval_elapsed_ms,
        ranking_and_materialization_ms=ranking_and_mat_ms,
        pareto_truncated=pareto_truncated,
        enumeration_certificate=eff_enum_cert,
    )

    return SearchResult(
        operator_result=op_result,
        selected_evaluated_plan=win_eval_plan,
        pareto_frontier=pareto_frontier,
        selection_objective=ctx.timing_mode,
        selected_objective_us=win_obj_us,
        search_coverage=coverage,
        analyzed_workload=analyzed,
        lowering_result=eff_lowering,
    )


def simulate_workload(
    spec: WorkloadSpec,
    hw: Union[HardwareProfile, CompiledProfile],
    ctx: ExecutionContext,
    *,
    binding: Optional[WorkloadBinding] = None,
    search_mode: str = "auto",
    evaluation_budget: int = 512,
) -> SearchResult:
    """End-to-end pure-math entrypoint: validate -> analyze -> lower -> full-physics search."""
    if not isinstance(spec, WorkloadSpec):
        raise TypeError("spec must be a WorkloadSpec")
    compiled = ensure_compiled_profile(hw)
    if not isinstance(ctx, ExecutionContext):
        raise TypeError("ctx must be an ExecutionContext")

    validate_warm_cache_protocol(ctx)

    t_an_start = time.perf_counter()
    spec.validate()
    analyzed = analyze_workload(spec, binding=binding)
    analysis_ms = max(0.0, (time.perf_counter() - t_an_start) * 1000.0)

    t_low_start = time.perf_counter()
    explore_all = search_mode in {"exhaustive", "exhaustive_declared_space", "exhaustive_audit"}
    lowering = lower_workload_to_plans(
        analyzed,
        compiled.hw,
        ctx,
        exhaustive_limit=evaluation_budget,
        explore_all=explore_all,
    )
    gen_and_leg_ms = max(0.0, (time.perf_counter() - t_low_start) * 1000.0)

    return search_candidates(
        lowering.candidates,
        lowering.operator_spec,
        compiled,
        ctx,
        analyzed=analyzed,
        lowering_result=lowering,
        search_mode=search_mode,
        evaluation_budget=evaluation_budget,
        prior_analysis_ms=analysis_ms,
        prior_generation_and_legality_ms=gen_and_leg_ms,
    )


__all__ = [
    "VALID_SEARCH_MODES_INPUT",
    "VALID_SEARCH_MODES_REPORTED",
    "VALID_SEARCH_COMPLETENESS",
    "MAX_MATERIALIZED_PARETO_POINTS",
    "EnumerationCertificate",
    "SearchCoverage",
    "SearchResult",
    "search_candidates",
    "simulate_workload",
]
