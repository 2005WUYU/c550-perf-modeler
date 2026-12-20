"""Sealed Prospective Single-GPU Witness Catalog (W01-W10) per Astra Gate #2.5 §§6.3 & 8.

Defines 120 fresh prospective single-GPU conditions (12 per witness across W01-W10) with:
  - ZERO shapes copied from Partition W (enforced via `assert_zero_partition_w_shape_overlap`),
  - Modest per-case tensor footprints (<= 512 MiB, well within 2 GiB so rotating pools fit easily in 64 GiB VRAM),
  - Concrete implementation schedule metadata (`witness_kind`) and explicit `fixed_program_plan` schedules
    for controlled fixed-schedule intervention arms (W01, W02, W04),
  - 36 explicit `InterventionPair`s testing >10% causal directional effects and strict FP8 capability gating.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from gpu_perf_sim.op_sim.plans import (  # noqa: E402
    DependencyEdge,
    GridPlan,
    InstructionGroup,
    KernelPlan,
    LiveValueEstimate,
    LoopPhase,
    MemoryAccess,
    ProgramPlan,
)
from gpu_perf_sim.op_sim.specs import (  # noqa: E402
    ExecutionContext,
    NumericalContract,
    OperatorSpec,
    TensorSpec,
)

CATALOG_SCHEMA_VERSION = "1.0"
WITNESS_IDS: Tuple[str, ...] = (
    "W01",
    "W02",
    "W03",
    "W04",
    "W05",
    "W06",
    "W07",
    "W08",
    "W09",
    "W10",
)

# Exact shape signatures of all 22 frozen Partition W cases (dtype-agnostic!) to guarantee ZERO shape overlap.
PARTITION_W_FORBIDDEN_CONTRACTION_MNK: Set[Tuple[int, int, int]] = {
    (1, 6144, 4096),
    (6, 4096, 6144),
    (12, 3072, 4096),
    (16, 6144, 2048),
    (4, 4096, 2048),
}
PARTITION_W_FORBIDDEN_ROWS_COLS: Set[Tuple[int, int]] = {
    (96, 12288),
    (24, 49152),
    (128, 8192),
    (9600, 128),
    (256, 4096),
    (512, 3072),
}
PARTITION_W_FORBIDDEN_WAYS_TRIPLETS: Set[Tuple[int, int, int]] = {
    (256, 5, 1536),
    (512, 10, 1024),
    (320, 14, 768),
    (384, 6, 640),
    (320, 6, 1280),
    (448, 5, 1024),
}
PARTITION_W_FORBIDDEN_GQA_SHAPES: Set[Tuple[int, int, int, int, int, int]] = {
    (2, 12, 4, 64, 2560, 128),
    (2, 32, 4, 64, 3072, 128),
}
PARTITION_W_FORBIDDEN_GATHER_SHAPES: Set[Tuple[int, int, int, int]] = {
    (512, 16, 4096, 256),
}


@dataclass(frozen=True)
class WitnessCase:
    """Prospective single-GPU witness condition record."""

    witness_id: str
    case_id: str
    operator_spec: OperatorSpec
    execution_context: ExecutionContext
    witness_kind: Dict[str, Any]
    fixed_program_plan: Optional[ProgramPlan] = None
    description: str = ""

    def __post_init__(self) -> None:
        if self.witness_id not in WITNESS_IDS:
            raise ValueError(f"witness_id must be in {WITNESS_IDS}, got {self.witness_id!r}")
        if not self.case_id or not isinstance(self.case_id, str):
            raise ValueError("case_id must be a non-empty string")
        if not isinstance(self.operator_spec, OperatorSpec):
            raise TypeError("operator_spec must be an OperatorSpec")
        if not isinstance(self.execution_context, ExecutionContext):
            raise TypeError("execution_context must be an ExecutionContext")
        if self.execution_context.timing_mode != "stream_amortized":
            raise ValueError("Prospective catalog primary ExecutionContext must use timing_mode='stream_amortized'")
        if self.execution_context.cache_protocol != "rotate_all":
            raise ValueError("Prospective catalog ExecutionContext must use cache_protocol='rotate_all'")
        if not isinstance(self.witness_kind, Mapping):
            raise TypeError("witness_kind must be a mapping")
        object.__setattr__(self, "witness_kind", dict(self.witness_kind))
        if self.fixed_program_plan is not None and not isinstance(self.fixed_program_plan, ProgramPlan):
            raise TypeError("fixed_program_plan must be a ProgramPlan or None")

    @property
    def total_tensor_bytes(self) -> int:
        seen: Dict[str, int] = {}
        for t in self.operator_spec.tensors:
            seen[t.name] = max(seen.get(t.name, 0), t.logical_bytes)
        return sum(seen.values())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "witness_id": self.witness_id,
            "case_id": self.case_id,
            "description": self.description,
            "total_tensor_bytes": self.total_tensor_bytes,
            "operator_spec": self.operator_spec.to_dict(),
            "execution_context": self.execution_context.to_dict(),
            "witness_kind": dict(self.witness_kind),
            "fixed_program_plan": (
                self.fixed_program_plan.to_dict() if self.fixed_program_plan is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "WitnessCase":
        fp = data.get("fixed_program_plan")
        return cls(
            witness_id=str(data["witness_id"]),
            case_id=str(data["case_id"]),
            operator_spec=OperatorSpec.from_dict(data["operator_spec"]),
            execution_context=ExecutionContext.from_dict(data["execution_context"]),
            witness_kind=dict(data["witness_kind"]),
            fixed_program_plan=ProgramPlan.from_dict(fp) if fp is not None else None,
            description=str(data.get("description", "")),
        )


@dataclass(frozen=True)
class InterventionPair:
    """Explicit causal directional intervention pair across two prospective WitnessCases."""

    pair_id: str
    witness_id: str
    mechanism: str
    baseline_case_id: str
    intervention_case_id: str
    comparison_kind: str
    metric: str
    expected_direction: str
    min_effect_pct: float = 10.0
    baseline_plan_selector: Optional[str] = None
    intervention_plan_selector: Optional[str] = None
    notes: str = ""

    def __post_init__(self) -> None:
        if self.witness_id not in WITNESS_IDS:
            raise ValueError(f"witness_id must be in {WITNESS_IDS}, got {self.witness_id!r}")
        if not self.pair_id:
            raise ValueError("pair_id must be non-empty")
        if not self.baseline_case_id or not self.intervention_case_id:
            raise ValueError("baseline_case_id and intervention_case_id must be non-empty")
        if self.baseline_case_id == self.intervention_case_id:
            raise ValueError(
                f"InterventionPair {self.pair_id} must pair two distinct case_ids, got {self.baseline_case_id!r}"
            )
        if self.comparison_kind not in ("latency_directional", "strategy_crossover", "capability_gating"):
            raise ValueError(f"Unsupported comparison_kind {self.comparison_kind!r}")
        if self.metric not in (
            "T_hw_attainable_body_us",
            "fixed_schedule_T_body_us",
            "selected_plan_alternative_T_body_us",
            "support_status",
        ):
            raise ValueError(f"Unsupported metric {self.metric!r}")
        if self.expected_direction not in ("decrease", "increase", "unsupported_to_supported"):
            raise ValueError(f"Unsupported expected_direction {self.expected_direction!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "witness_id": self.witness_id,
            "mechanism": self.mechanism,
            "baseline_case_id": self.baseline_case_id,
            "intervention_case_id": self.intervention_case_id,
            "comparison_kind": self.comparison_kind,
            "metric": self.metric,
            "expected_direction": self.expected_direction,
            "min_effect_pct": self.min_effect_pct,
            "baseline_plan_selector": self.baseline_plan_selector,
            "intervention_plan_selector": self.intervention_plan_selector,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InterventionPair":
        return cls(
            pair_id=str(data["pair_id"]),
            witness_id=str(data["witness_id"]),
            mechanism=str(data["mechanism"]),
            baseline_case_id=str(data["baseline_case_id"]),
            intervention_case_id=str(data["intervention_case_id"]),
            comparison_kind=str(data["comparison_kind"]),
            metric=str(data["metric"]),
            expected_direction=str(data["expected_direction"]),
            min_effect_pct=float(data.get("min_effect_pct", 10.0)),
            baseline_plan_selector=data.get("baseline_plan_selector"),
            intervention_plan_selector=data.get("intervention_plan_selector"),
            notes=str(data.get("notes", "")),
        )


def _make_ctx(case_id: str) -> ExecutionContext:
    return ExecutionContext(
        context_id=f"{case_id}_stream_rot_ctx",
        timing_mode="stream_amortized",
        cache_protocol="rotate_all",
    )


def _build_fixed_splitk_merge_kernel(
    plan_id: str,
    out_name: str,
    scratch_name: str,
    m: int,
    n: int,
    split_k: int,
    eb_out: int = 2,
) -> KernelPlan:
    wave_w = 64
    merge_waves = 4
    bt1 = merge_waves * wave_w
    vec_elems_out = max(1, min(4, 16 // eb_out))
    vec_tasks = max(1, math.ceil((m * n) / float(vec_elems_out)))
    prod1 = max(1, math.ceil(vec_tasks / float(bt1)))
    trips1 = max(1, math.ceil(vec_tasks / float(prod1 * bt1)))
    scratch_b = m * n * split_k * 4
    out_b = m * n * eb_out

    read_scratch = MemoryAccess(
        access_id="read_scratch_partials",
        allocation_id=scratch_name,
        direction="read",
        element_bytes=4,
        vector_bytes_per_lane=min(16, 4 * vec_elems_out),
        lane_address_pattern="contiguous",
        active_lanes_per_wave=min(wave_w, max(1, math.ceil(vec_tasks / float(prod1)))),
        row_pitch_bytes=max(16, m * n * 4),
        cta_contiguous_span_bytes=max(16, min(scratch_b, bt1 * min(16, 4 * vec_elems_out))),
        unique_bytes=scratch_b,
        allocated_bytes=scratch_b,
        issued_bytes_per_cta=max(4, math.ceil(scratch_b / float(prod1))),
        issued_byte_scope="per_cta_per_phase",
        access_role="scratch",
        independent_load_groups=min(4, split_k),
        allocation_ownership="scratch",
        address_dependency_kind="independent",
    )
    write_c = MemoryAccess(
        access_id="write_C",
        allocation_id=out_name,
        direction="write",
        element_bytes=eb_out,
        vector_bytes_per_lane=min(16, eb_out * vec_elems_out),
        lane_address_pattern="contiguous",
        active_lanes_per_wave=min(wave_w, max(1, math.ceil(vec_tasks / float(prod1)))),
        row_pitch_bytes=max(eb_out * vec_elems_out, n * eb_out),
        cta_contiguous_span_bytes=max(
            eb_out * vec_elems_out,
            min(out_b, bt1 * min(16, eb_out * vec_elems_out)),
        ),
        unique_bytes=out_b,
        allocated_bytes=out_b,
        issued_bytes_per_cta=max(eb_out, math.ceil(out_b / float(prod1))),
        issued_byte_scope="per_cta_per_phase",
        access_role="payload",
        allocation_ownership="output",
        address_dependency_kind="independent",
    )
    return KernelPlan(
        kernel_id=f"{plan_id}_merge",
        role="merge",
        grid=GridPlan(
            grid_shape=(prod1, 1, 1),
            threads_per_cta=bt1,
            logical_task_shape=(vec_tasks,),
            productive_ctas=prod1,
            cta_index_mapping="linear",
            active_predicate_fraction=max(0.01, min(1.0, vec_tasks / float(prod1 * bt1))),
        ),
        live_values=LiveValueEstimate(
            accumulator_words=vec_elems_out,
            fragment_words=2 * vec_elems_out,
            prefetch_words=vec_elems_out,
            reduction_words=0,
            index_words=8,
            control_words=4,
            scalar_words=16,
        ),
        loop_phases=(
            LoopPhase(
                phase_id="merge_split_k",
                iterations=trips1,
                instructions=(
                    InstructionGroup(
                        group_id="merge_fma",
                        op_class="fma",
                        count_per_wave=float(split_k * vec_elems_out),
                        unit_kind="lane_step",
                        dtype="fp32",
                        dependency_depth=split_k,
                        active_waves_per_cta=merge_waves,
                    ),
                ),
                memory_accesses=(read_scratch, write_c),
                edges=(
                    DependencyEdge("read_scratch_partials", "merge_fma", iter_distance=0, kind="memory_wait"),
                    DependencyEdge("merge_fma", "write_C", iter_distance=0, kind="data"),
                ),
            ),
        ),
        scratch_read_bytes=scratch_b,
        scratch_write_bytes=0,
    )


def _make_w01_fixed_skinny_plan(
    op: OperatorSpec,
    plan_id: str,
    *,
    split_k: int,
    tile_n: int,
    cta_index_mapping: str,
    residency_limit: Optional[int],
    load_groups_q: int,
) -> ProgramPlan:
    """Build explicit fixed-schedule 2-kernel skinny GEMV ProgramPlan for W01 controlled arms."""
    m = int(op.params["M"])
    n = int(op.params["N"])
    k = int(op.params["K"])
    n_tiles = n // tile_n
    prod0 = n_tiles * split_k
    k_per_split = k // split_k
    span_b = 128  # 8 K-lanes x 16B (8 fp16) per row within a 64-lane wave
    iters = max(1, k_per_split // 64)

    mem_a = MemoryAccess(
        access_id="read_A",
        allocation_id="A",
        direction="read",
        element_bytes=2,
        vector_bytes_per_lane=16,
        lane_address_pattern="broadcast",
        active_lanes_per_wave=16,
        row_pitch_bytes=k * 2,
        cta_contiguous_span_bytes=span_b,
        unique_bytes=m * k * 2,
        allocated_bytes=m * k * 2,
        issued_bytes_per_cta=m * k_per_split * 2,
        issued_byte_scope="per_cta_per_phase",
        access_role="payload",
        independent_load_groups=1,
        broadcast_factor=float(n_tiles),
        allocation_ownership="input",
        address_dependency_kind="independent",
    )
    mem_b = MemoryAccess(
        access_id="read_B",
        allocation_id="B",
        direction="read",
        element_bytes=2,
        vector_bytes_per_lane=16,
        lane_address_pattern="strided",
        active_lanes_per_wave=64,
        row_pitch_bytes=k * 2,
        cta_contiguous_span_bytes=span_b,
        unique_bytes=n * k * 2,
        allocated_bytes=n * k * 2,
        issued_bytes_per_cta=tile_n * k_per_split * 2,
        issued_byte_scope="per_cta_per_phase",
        access_role="payload",
        independent_load_groups=load_groups_q,
        broadcast_factor=1.0,
        allocation_ownership="input",
        address_dependency_kind="independent",
    )
    loop0 = LoopPhase(
        phase_id="simt_k_loop",
        iterations=iters,
        instructions=(
            InstructionGroup("cvt_in", "cvt", 16.0, "lane_step", "fp16", 2, 2),
            InstructionGroup("fma_k", "fma", 32.0, "lane_step", "fp32", 4, 2),
        ),
        memory_accesses=(mem_a, mem_b),
        edges=(
            DependencyEdge("read_A", "cvt_in", iter_distance=0, kind="memory_wait"),
            DependencyEdge("read_B", "cvt_in", iter_distance=0, kind="memory_wait"),
            DependencyEdge("cvt_in", "fma_k", iter_distance=0, kind="data"),
        ),
    )
    scratch_b = m * n * split_k * 4
    ep0 = LoopPhase(
        phase_id="simt_epilogue",
        iterations=1,
        instructions=(InstructionGroup("ep_fma", "fma", 8.0, "lane_step", "fp32", 2, 2),),
        memory_accesses=(
            MemoryAccess(
                access_id="write_partial",
                allocation_id="scratch_partial",
                direction="write",
                element_bytes=4,
                vector_bytes_per_lane=4,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=min(64, tile_n),
                row_pitch_bytes=n * 4,
                cta_contiguous_span_bytes=tile_n * 4,
                unique_bytes=scratch_b,
                allocated_bytes=scratch_b,
                issued_bytes_per_cta=m * tile_n * 4,
                issued_byte_scope="per_cta_per_phase",
                access_role="scratch",
                allocation_ownership="scratch",
                address_dependency_kind="independent",
            ),
        ),
        edges=(DependencyEdge("ep_fma", "write_partial", iter_distance=0, kind="data"),),
        shuffles_per_iter=3,
        shuffle_instruction_count=6,
        shuffle_dependency_depth=3,
        shuffle_width=8,
    )
    kp0 = KernelPlan(
        kernel_id=f"{plan_id}_main",
        role="main",
        grid=GridPlan(
            grid_shape=(prod0, 1, 1),
            threads_per_cta=128,
            logical_task_shape=(n_tiles, split_k),
            productive_ctas=prod0,
            cta_index_mapping=cta_index_mapping,
            residency_limit=residency_limit,
        ),
        live_values=LiveValueEstimate(
            accumulator_words=8,
            fragment_words=8,
            prefetch_words=4 * min(load_groups_q, 2),
            reduction_words=2,
            index_words=8,
            control_words=4,
            scalar_words=24,
            shared_static_bytes=0,
        ),
        loop_phases=(loop0,),
        epilogue_phases=(ep0,),
        scratch_write_bytes=scratch_b,
    )
    kp1 = _build_fixed_splitk_merge_kernel(plan_id, "C", "scratch_partial", m, n, split_k, eb_out=2)
    return ProgramPlan(
        plan_id=plan_id,
        operator_id=op.operator_id,
        strategy_family="contraction_simt_fixed",
        kernels=(kp0, kp1),
        description=(
            f"Fixed skinny GEMV schedule: split_k={split_k}, tile_n={tile_n}, "
            f"mapping={cta_index_mapping}, residency_limit={residency_limit}, Q={load_groups_q}"
        ),
    )


def _make_w02_fixed_mma_plan(
    op: OperatorSpec,
    plan_id: str,
    *,
    staged_smem: bool,
) -> ProgramPlan:
    """Build explicit fixed-schedule 128x128x32 MMA GEMM ProgramPlan comparing staged SMEM vs direct un-staged."""
    m = int(op.params["M"])
    n = int(op.params["N"])
    k = int(op.params["K"])
    tile_m, tile_n, step_k = 128, 128, 32
    m_tiles = m // tile_m
    n_tiles = n // tile_n
    prod = m_tiles * n_tiles
    iters = k // step_k
    waves = 4
    bt = 256
    mma_per_iter = 32  # (128/16) * ((128/4)/16) * (32/16) = 8 * 2 * 2 = 32

    if staged_smem:
        smem_b = 2 * (tile_m + tile_n) * step_k * 2
        loop_ph = LoopPhase(
            phase_id="mma_staged_smem_k_loop",
            iterations=iters,
            instructions=(
                InstructionGroup("smem_frag_lds", "shared_load", 4.0, "lane_step", "b128", 2, waves),
                InstructionGroup("main_mma", "mma", float(mma_per_iter), "matrix_wave_inst", "fp16", mma_per_iter, waves),
            ),
            memory_accesses=(
                MemoryAccess(
                    access_id="stage_A",
                    allocation_id="A",
                    direction="staged_global_to_shared",
                    element_bytes=2,
                    vector_bytes_per_lane=16,
                    lane_address_pattern="swizzled",
                    active_lanes_per_wave=64,
                    row_pitch_bytes=k * 2,
                    cta_contiguous_span_bytes=step_k * 2,
                    unique_bytes=m * k * 2,
                    allocated_bytes=m * k * 2,
                    issued_bytes_per_cta=tile_m * k * 2,
                    issued_byte_scope="per_cta_per_phase",
                    buffer_id="smem_stage_a",
                    access_role="payload",
                    broadcast_factor=float(n_tiles),
                    allocation_ownership="input",
                    address_dependency_kind="independent",
                ),
                MemoryAccess(
                    access_id="stage_B",
                    allocation_id="B",
                    direction="staged_global_to_shared",
                    element_bytes=2,
                    vector_bytes_per_lane=16,
                    lane_address_pattern="swizzled",
                    active_lanes_per_wave=64,
                    row_pitch_bytes=k * 2,
                    cta_contiguous_span_bytes=step_k * 2,
                    unique_bytes=n * k * 2,
                    allocated_bytes=n * k * 2,
                    issued_bytes_per_cta=tile_n * k * 2,
                    issued_byte_scope="per_cta_per_phase",
                    buffer_id="smem_stage_b",
                    access_role="payload",
                    broadcast_factor=float(m_tiles),
                    allocation_ownership="input",
                    address_dependency_kind="independent",
                ),
            ),
            edges=(
                DependencyEdge("stage_A", "smem_frag_lds", iter_distance=0, kind="barrier"),
                DependencyEdge("stage_B", "smem_frag_lds", iter_distance=0, kind="barrier"),
                DependencyEdge("smem_frag_lds", "main_mma", iter_distance=0, kind="data"),
                DependencyEdge("smem_frag_lds", "stage_A", iter_distance=2, kind="buffer_reuse"),
                DependencyEdge("smem_frag_lds", "stage_B", iter_distance=2, kind="buffer_reuse"),
            ),
            barriers_per_iter=1,
            barrier_waves=waves,
            staging_mode="async_global_to_shared",
            staging_depth=2,
        )
        lv = LiveValueEstimate(64, 16, 0, 0, 12, 8, shared_static_bytes=smem_b, pipeline_depth=2)
        fam = "contraction_matrix_staged_fixed"
    else:
        # Un-staged 2x2 wave CTA: without shared memory, each wave row/col pair redundantly loads A and B twice
        # using 4B strided fragment loads instead of 16B cooperative coalesced staging.
        loop_ph = LoopPhase(
            phase_id="mma_direct_unstaged_k_loop",
            iterations=iters,
            instructions=(
                InstructionGroup("main_mma", "mma", float(mma_per_iter), "matrix_wave_inst", "fp16", mma_per_iter, waves),
            ),
            memory_accesses=(
                MemoryAccess(
                    access_id="read_A_direct",
                    allocation_id="A",
                    direction="read",
                    element_bytes=2,
                    vector_bytes_per_lane=4,
                    lane_address_pattern="strided",
                    active_lanes_per_wave=64,
                    row_pitch_bytes=k * 2,
                    cta_contiguous_span_bytes=32,
                    unique_bytes=m * k * 2,
                    allocated_bytes=m * k * 2,
                    issued_bytes_per_cta=2 * tile_m * k * 2,
                    issued_byte_scope="per_cta_per_phase",
                    access_role="payload",
                    independent_load_groups=2,
                    broadcast_factor=float(2 * n_tiles),
                    allocation_ownership="input",
                    address_dependency_kind="independent",
                ),
                MemoryAccess(
                    access_id="read_B_direct",
                    allocation_id="B",
                    direction="read",
                    element_bytes=2,
                    vector_bytes_per_lane=4,
                    lane_address_pattern="strided",
                    active_lanes_per_wave=64,
                    row_pitch_bytes=k * 2,
                    cta_contiguous_span_bytes=32,
                    unique_bytes=n * k * 2,
                    allocated_bytes=n * k * 2,
                    issued_bytes_per_cta=2 * tile_n * k * 2,
                    issued_byte_scope="per_cta_per_phase",
                    access_role="payload",
                    independent_load_groups=2,
                    broadcast_factor=float(2 * m_tiles),
                    allocation_ownership="input",
                    address_dependency_kind="independent",
                ),
            ),
            edges=(
                DependencyEdge("read_A_direct", "main_mma", iter_distance=0, kind="memory_wait"),
                DependencyEdge("read_B_direct", "main_mma", iter_distance=0, kind="memory_wait"),
            ),
        )
        lv = LiveValueEstimate(64, 16, 8, 0, 12, 8, shared_static_bytes=0, pipeline_depth=1)
        fam = "contraction_matrix_direct_fixed"

    ep_ph = LoopPhase(
        phase_id="mma_epilogue_store",
        iterations=1,
        instructions=(),
        memory_accesses=(
            MemoryAccess(
                access_id="write_C",
                allocation_id="C",
                direction="write",
                element_bytes=2,
                vector_bytes_per_lane=16,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=64,
                row_pitch_bytes=n * 2,
                cta_contiguous_span_bytes=tile_n * 2,
                unique_bytes=m * n * 2,
                allocated_bytes=m * n * 2,
                issued_bytes_per_cta=tile_m * tile_n * 2,
                issued_byte_scope="per_cta_per_phase",
                access_role="payload",
                allocation_ownership="output",
                address_dependency_kind="independent",
            ),
        ),
    )
    kp = KernelPlan(
        kernel_id=f"{plan_id}_k0",
        role="single",
        grid=GridPlan((prod, 1, 1), bt, (m_tiles, n_tiles), prod, cta_index_mapping="tile_fastest"),
        live_values=lv,
        loop_phases=(loop_ph,),
        epilogue_phases=(ep_ph,),
    )
    return ProgramPlan(plan_id=plan_id, operator_id=op.operator_id, strategy_family=fam, kernels=(kp,))


def _make_w04_fixed_gather_or_chase_plan(
    op: OperatorSpec,
    plan_id: str,
    *,
    ctas: int,
    hops: int,
    vocab_rows: int,
    cols: int,
    is_pointer_chase: bool,
) -> ProgramPlan:
    """Build matched-byte fixed-schedule independent gather (`indexed_lookup`) vs serial `pointer_chase` plan."""
    row_bytes = cols * 2
    tbl_bytes = vocab_rows * row_bytes
    dep_kind = "pointer_chase" if is_pointer_chase else "indexed_lookup"

    acc_hop = MemoryAccess(
        access_id="table_hop_read",
        allocation_id="Table",
        direction="read",
        element_bytes=2,
        vector_bytes_per_lane=2,
        lane_address_pattern="indirect_gather",
        active_lanes_per_wave=min(64, cols),
        row_pitch_bytes=row_bytes,
        cta_contiguous_span_bytes=row_bytes,
        unique_bytes=tbl_bytes,
        allocated_bytes=tbl_bytes,
        issued_bytes_per_cta=row_bytes,
        issued_byte_scope="per_cta_per_iteration",
        access_role="payload",
        independent_load_groups=1 if is_pointer_chase else 4,
        dependency_group="serial_chase" if is_pointer_chase else "",
        is_indirect=True,
        gather_unique_lines_per_wave=max(1, math.ceil(row_bytes / 128.0)),
        allocation_ownership="input",
        address_dependency_kind=dep_kind,
        lane_local_pattern="contiguous",
    )

    mems: List[MemoryAccess] = []
    edges: List[DependencyEdge] = []
    if not is_pointer_chase:
        idx_bytes = ctas * hops * 4
        mems.append(
            MemoryAccess(
                access_id="read_hop_idx",
                allocation_id="Idx",
                direction="read",
                element_bytes=4,
                vector_bytes_per_lane=4,
                lane_address_pattern="broadcast",
                active_lanes_per_wave=min(64, cols),
                row_pitch_bytes=hops * 4,
                cta_contiguous_span_bytes=4,
                unique_bytes=idx_bytes,
                allocated_bytes=idx_bytes,
                issued_bytes_per_cta=4,
                issued_byte_scope="per_cta_per_iteration",
                access_role="metadata",
                independent_load_groups=4,
                allocation_ownership="input",
                address_dependency_kind="independent",
            )
        )
        edges.append(DependencyEdge("read_hop_idx", "table_hop_read", iter_distance=0, kind="data"))

    mems.append(acc_hop)
    edges.append(DependencyEdge("table_hop_read", "hop_accum_fma", iter_distance=0, kind="memory_wait"))
    if is_pointer_chase:
        edges.append(DependencyEdge("hop_accum_fma", "table_hop_read", iter_distance=1, kind="data"))

    loop_ph = LoopPhase(
        phase_id="serial_pointer_chase_loop" if is_pointer_chase else "independent_gather_loop",
        iterations=hops,
        instructions=(
            InstructionGroup("hop_in_cvt", "cvt", 1.0, "lane_step", "bf16", 1, 1),
            InstructionGroup("hop_accum_fma", "fma", 2.0, "lane_step", "fp32", 2, 1),
        ),
        memory_accesses=tuple(mems),
        edges=tuple(edges) + (DependencyEdge("hop_in_cvt", "hop_accum_fma", iter_distance=0, kind="data"),),
    )

    out_bytes = ctas * row_bytes
    gamma_bytes = cols * 4
    ep_ph = LoopPhase(
        phase_id="norm_and_store_out",
        iterations=1,
        instructions=(
            InstructionGroup("inv_std_rsqrt", "sfu_rsqrt", 1.0, "lane_step", "fp32", 1, 1),
            InstructionGroup("norm_scale_fma", "fma", 3.0, "lane_step", "fp32", 2, 1),
        ),
        memory_accesses=(
            MemoryAccess(
                access_id="read_gamma_bcast",
                allocation_id="Gamma",
                direction="read",
                element_bytes=4,
                vector_bytes_per_lane=4,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=min(64, cols),
                row_pitch_bytes=gamma_bytes,
                cta_contiguous_span_bytes=gamma_bytes,
                unique_bytes=gamma_bytes,
                allocated_bytes=gamma_bytes,
                issued_bytes_per_cta=gamma_bytes,
                issued_byte_scope="per_cta_per_phase",
                access_role="payload",
                broadcast_factor=float(ctas),
                allocation_ownership="input",
                address_dependency_kind="independent",
            ),
            MemoryAccess(
                access_id="write_out",
                allocation_id="Out",
                direction="write",
                element_bytes=2,
                vector_bytes_per_lane=2,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=min(64, cols),
                row_pitch_bytes=row_bytes,
                cta_contiguous_span_bytes=row_bytes,
                unique_bytes=out_bytes,
                allocated_bytes=out_bytes,
                issued_bytes_per_cta=row_bytes,
                issued_byte_scope="per_cta_per_phase",
                access_role="payload",
                allocation_ownership="output",
                address_dependency_kind="independent",
            ),
        ),
        edges=(
            DependencyEdge("read_gamma_bcast", "norm_scale_fma", iter_distance=0, kind="memory_wait"),
            DependencyEdge("inv_std_rsqrt", "norm_scale_fma", iter_distance=0, kind="data"),
            DependencyEdge("norm_scale_fma", "write_out", iter_distance=0, kind="data"),
        ),
        shuffles_per_iter=6,
        shuffle_instruction_count=12,
        shuffle_dependency_depth=6,
        shuffle_width=64,
    )

    kp = KernelPlan(
        kernel_id=f"{plan_id}_k0",
        role="single",
        grid=GridPlan(
            grid_shape=(ctas, 1, 1),
            threads_per_cta=64,
            logical_task_shape=(ctas,),
            productive_ctas=ctas,
            cta_index_mapping="row_fastest",
            residency_limit=1,
        ),
        live_values=LiveValueEstimate(4, 8, 2, 2, 6, 4, scalar_words=16),
        loop_phases=(loop_ph,),
        epilogue_phases=(ep_ph,),
    )
    return ProgramPlan(
        plan_id=plan_id,
        operator_id=op.operator_id,
        strategy_family="gather_pointer_chase_fixed" if is_pointer_chase else "gather_independent_mlp_fixed",
        kernels=(kp,),
    )


def _build_w01_cases() -> List[WitnessCase]:
    cases: List[WitnessCase] = []

    # 6 free-strategy prospective skinny contractions (all fresh shapes)
    free_shapes = [
        ("w01_skinny_fp16_m1_n7168_k4096", 1, 7168, 4096, "fp16", "Single-token decode GEMV M=1, N=7168, K=4096 (FP16)"),
        ("w01_skinny_fp16_m4_n7168_k4096", 4, 7168, 4096, "fp16", "Small-batch skinny GEMM M=4, N=7168, K=4096 (FP16)"),
        ("w01_skinny_fp16_m16_n7168_k4096", 16, 7168, 4096, "fp16", "Tile-boundary skinny GEMM M=16, N=7168, K=4096 (FP16)"),
        ("w01_skinny_bf16_m1_n5120_k8192", 1, 5120, 8192, "bf16", "Tall-K decode GEMV M=1, N=5120, K=8192 (BF16)"),
        ("w01_skinny_bf16_m8_n5120_k4096", 8, 5120, 4096, "bf16", "Mid-skinny GEMM M=8, N=5120, K=4096 (BF16)"),
        ("w01_skinny_bf16_m32_n5120_k4096", 32, 5120, 4096, "bf16", "SIMT-to-MMA transition GEMM M=32, N=5120, K=4096 (BF16)"),
    ]
    for cid, m, n, k, dt, desc in free_shapes:
        eb = 2
        op = OperatorSpec(
            operator_id=cid,
            family="contraction",
            tensors=(
                TensorSpec("A", (m, k), dt, is_input=True),
                TensorSpec("B", (n, k), dt, is_input=True),
                TensorSpec("C", (m, n), dt, is_input=False, is_output=True),
            ),
            params={"M": m, "N": n, "K": k, "trans_a": False, "trans_b": True},
            numerical_contract=NumericalContract(dt, "fp32", dt),
            compulsory_flops=2 * m * n * k,
            compulsory_read_bytes=(m * k + n * k) * eb,
            compulsory_write_bytes=m * n * eb,
        )
        cases.append(
            WitnessCase(
                witness_id="W01",
                case_id=cid,
                operator_spec=op,
                execution_context=_make_ctx(cid),
                witness_kind={
                    "kernel_backend": "maca_cpp",
                    "schedule_family": "skinny_gemv_auto",
                    "execution_mode": "free_strategy_selection",
                    "target_strategy_family": None,
                    "schedule_params": {"M": m, "N": n, "K": k, "dtype": dt},
                },
                description=desc,
            )
        )

    # 6 controlled fixed-schedule arms on fresh (M=2, N=7680, K=6144, fp16, split_k=12, tile_n=32)
    fixed_arms = [
        ("w01_fixed_fp16_m2_n7680_k6144_sf_occ16_q1", "split_fastest", None, 1, "Unclamped 16 blk/CU, split_fastest, Q=1"),
        ("w01_fixed_fp16_m2_n7680_k6144_sf_occ10_q1", "split_fastest", 10, 1, "Clamped 10 blk/CU, split_fastest, Q=1"),
        ("w01_fixed_fp16_m2_n7680_k6144_sf_occ5_q1", "split_fastest", 5, 1, "Clamped 5 blk/CU, split_fastest, Q=1 (nonmonotonic speedup)"),
        ("w01_fixed_fp16_m2_n7680_k6144_tf_occ16_q1", "tile_fastest", None, 1, "Unclamped 16 blk/CU, tile_fastest, Q=1"),
        ("w01_fixed_fp16_m2_n7680_k6144_tf_occ10_q1", "tile_fastest", 10, 1, "Clamped 10 blk/CU, tile_fastest, Q=1"),
        ("w01_fixed_fp16_m2_n7680_k6144_sf_occ16_q4", "split_fastest", None, 4, "Unclamped 16 blk/CU, split_fastest, Q=4 independent load groups"),
    ]
    m_f, n_f, k_f = 2, 7680, 6144
    for cid, mapping, rl, q_grp, desc in fixed_arms:
        op = OperatorSpec(
            operator_id=cid,
            family="contraction",
            tensors=(
                TensorSpec("A", (m_f, k_f), "fp16", is_input=True),
                TensorSpec("B", (n_f, k_f), "fp16", is_input=True),
                TensorSpec("C", (m_f, n_f), "fp16", is_input=False, is_output=True),
            ),
            params={"M": m_f, "N": n_f, "K": k_f, "trans_a": False, "trans_b": True},
            numerical_contract=NumericalContract("fp16", "fp32", "fp16"),
            compulsory_flops=2 * m_f * n_f * k_f,
            compulsory_read_bytes=(m_f * k_f + n_f * k_f) * 2,
            compulsory_write_bytes=m_f * n_f * 2,
        )
        fplan = _make_w01_fixed_skinny_plan(
            op,
            f"{cid}_fixed_plan",
            split_k=12,
            tile_n=32,
            cta_index_mapping=mapping,
            residency_limit=rl,
            load_groups_q=q_grp,
        )
        cases.append(
            WitnessCase(
                witness_id="W01",
                case_id=cid,
                operator_spec=op,
                execution_context=_make_ctx(cid),
                witness_kind={
                    "kernel_backend": "maca_cpp",
                    "schedule_family": "skinny_gemv_splitk_simt_fixed",
                    "execution_mode": "fixed_schedule_arm",
                    "target_strategy_family": "contraction_simt_fixed",
                    "schedule_params": {
                        "M": m_f,
                        "N": n_f,
                        "K": k_f,
                        "dtype": "fp16",
                        "split_k": 12,
                        "tile_n": 32,
                        "threads_per_cta": 128,
                        "cta_index_mapping": mapping,
                        "residency_limit": rl,
                        "load_groups_q": q_grp,
                    },
                },
                fixed_program_plan=fplan,
                description=desc,
            )
        )
    return cases


def _build_w02_cases() -> List[WitnessCase]:
    cases: List[WitnessCase] = []

    # 2 explicit fixed-schedule arms comparing cooperative staged SMEM vs un-staged direct fragment MMA
    for cid, is_staged, desc in [
        ("w02_fixed_fp16_m256_n4096_k4096_staged_smem", True, "Cooperative 2-stage shared-memory 128x128x32 MMA GEMM"),
        ("w02_fixed_fp16_m256_n4096_k4096_direct_reg", False, "Un-staged direct global-to-register 128x128x32 MMA GEMM"),
    ]:
        m, n, k = 256, 4096, 4096
        op = OperatorSpec(
            operator_id=cid,
            family="contraction",
            tensors=(
                TensorSpec("A", (m, k), "fp16", is_input=True),
                TensorSpec("B", (n, k), "fp16", is_input=True),
                TensorSpec("C", (m, n), "fp16", is_input=False, is_output=True),
            ),
            params={"M": m, "N": n, "K": k, "trans_a": False, "trans_b": True},
            numerical_contract=NumericalContract("fp16", "fp32", "fp16"),
            compulsory_flops=2 * m * n * k,
            compulsory_read_bytes=(m * k + n * k) * 2,
            compulsory_write_bytes=m * n * 2,
        )
        fplan = _make_w02_fixed_mma_plan(op, f"{cid}_plan", staged_smem=is_staged)
        cases.append(
            WitnessCase(
                witness_id="W02",
                case_id=cid,
                operator_spec=op,
                execution_context=_make_ctx(cid),
                witness_kind={
                    "kernel_backend": "triton",
                    "schedule_family": "tiled_mma_staged_vs_direct",
                    "execution_mode": "fixed_schedule_arm",
                    "target_strategy_family": fplan.strategy_family,
                    "schedule_params": {
                        "M": m,
                        "N": n,
                        "K": k,
                        "dtype": "fp16",
                        "tile_m": 128,
                        "tile_n": 128,
                        "step_k": 32,
                        "staged_shared_memory": is_staged,
                    },
                },
                fixed_program_plan=fplan,
                description=desc,
            )
        )

    # 10 prospective dense contraction shapes covering Split-K crossover, M/K scaling, FP16/BF16, and IEEE FP32 vs TF32
    specs_w02 = [
        ("w02_gemm_bf16_m64_n1024_k16384_sk1_pin", 64, 1024, 16384, "bf16", False, "_mma_staged_narrow_sk1_", "Small-grid tall-K GEMM pinned to split_k=1 (under-occupied CUs)"),
        ("w02_gemm_bf16_m64_n1024_k16384_auto", 64, 1024, 16384, "bf16", False, None, "Small-grid tall-K GEMM auto (selects split_k=4, ~1.9x faster than split_k=1)"),
        ("w02_gemm_bf16_m128_n5120_k4096", 128, 5120, 4096, "bf16", False, None, "Medium-batch BF16 GEMM M=128, N=5120, K=4096"),
        ("w02_gemm_bf16_m256_n5120_k4096", 256, 5120, 4096, "bf16", False, None, "Medium-batch BF16 GEMM M=256, N=5120, K=4096"),
        ("w02_gemm_bf16_m512_n5120_k4096", 512, 5120, 4096, "bf16", False, None, "Compute-bound BF16 GEMM M=512, N=5120, K=4096"),
        ("w02_gemm_bf16_m1024_n5120_k4096_auto", 1024, 5120, 4096, "bf16", False, None, "Large-grid BF16 GEMM M=1024, N=5120, K=4096 (split_k=1 optimal)"),
        ("w02_gemm_bf16_m1024_n5120_k4096_sk4_pin", 1024, 5120, 4096, "bf16", False, "_mma_staged_wide_sk4_", "Large-grid BF16 GEMM pinned to split_k=4 (merge scratch penalty reversal)"),
        ("w02_gemm_fp16_m1024_n7168_k4096", 1024, 7168, 4096, "fp16", False, None, "Large FP16 GEMM M=1024, N=7168, K=4096"),
        ("w02_gemm_fp32_m64_n4096_k4096_ieee", 64, 4096, 4096, "fp32", False, None, "Strict IEEE FP32 GEMM M=64, N=4096, K=4096 (allow_tf32=False -> SIMT VFMA)"),
        ("w02_gemm_fp32_m64_n4096_k4096_tf32", 64, 4096, 4096, "fp32", True, None, "TF32-enabled FP32 GEMM M=64, N=4096, K=4096 (allow_tf32=True -> TF32 MMA)"),
    ]
    for cid, m, n, k, dt, allow_tf32, pin_sub, desc in specs_w02:
        eb = 4 if dt == "fp32" else 2
        op = OperatorSpec(
            operator_id=cid,
            family="contraction",
            tensors=(
                TensorSpec("A", (m, k), dt, is_input=True),
                TensorSpec("B", (n, k), dt, is_input=True),
                TensorSpec("C", (m, n), dt, is_input=False, is_output=True),
            ),
            params={"M": m, "N": n, "K": k, "trans_a": False, "trans_b": True},
            numerical_contract=NumericalContract(dt, "fp32", dt, allow_tf32=allow_tf32),
            compulsory_flops=2 * m * n * k,
            compulsory_read_bytes=(m * k + n * k) * eb,
            compulsory_write_bytes=m * n * eb,
        )
        cases.append(
            WitnessCase(
                witness_id="W02",
                case_id=cid,
                operator_spec=op,
                execution_context=_make_ctx(cid),
                witness_kind={
                    "kernel_backend": "triton",
                    "schedule_family": "tiled_mma_gemm",
                    "execution_mode": "pinned_alternative_arm" if pin_sub else "free_strategy_selection",
                    "target_plan_substring": pin_sub,
                    "schedule_params": {
                        "M": m,
                        "N": n,
                        "K": k,
                        "dtype": dt,
                        "allow_tf32": allow_tf32,
                        "pinned_plan_substring": pin_sub,
                    },
                },
                description=desc,
            )
        )
    return cases


def _build_w03_cases() -> List[WitnessCase]:
    cases: List[WitnessCase] = []
    uni_8k = [1024] * 8
    het_8k = [64, 64, 128, 128, 256, 512, 1024, 6016]  # Exact same sum = 8192 tokens!

    paged_specs = [
        ("w03_paged_b8_uni1024_p16_skv1_pin", uni_8k, 16, 1024, 512, "_paged_static_skv1", "Uniform 8x1024 paged decode pinned to split_kv=1"),
        ("w03_paged_b8_uni1024_p16_auto", uni_8k, 16, 1024, 512, None, "Uniform 8x1024 paged decode auto (selects split_kv=4)"),
        ("w03_paged_b8_het8192_p16_skv1_pin", het_8k, 16, 1024, 512, "_paged_static_skv1", "Heterogeneous [64..6016] (sum=8192) pinned to static split_kv=1 (5.17x straggler tail)"),
        ("w03_paged_b8_het8192_p16_skv4_pin", het_8k, 16, 1024, 512, "_paged_static_skv4", "Heterogeneous [64..6016] pinned to static split_kv=4"),
        ("w03_paged_b8_het8192_p16_skv8_pin", het_8k, 16, 1024, 512, "_paged_static_skv8", "Heterogeneous [64..6016] pinned to static split_kv=8"),
        ("w03_paged_b8_het8192_p16_dyn_auto", het_8k, 16, 1024, 512, None, "Heterogeneous [64..6016] auto (selects dynamic page-chunk work-stealing)"),
        ("w03_paged_b8_uni256_p16_auto", [256] * 8, 16, 512, 128, None, "Short uniform 8x256 paged decode"),
        ("w03_paged_b8_uni2048_p16_auto", [2048] * 8, 16, 1280, 512, None, "Long uniform 8x2048 paged decode (sum=16384)"),
        ("w03_paged_b8_het8192_p32_auto", het_8k, 32, 512, 256, None, "Heterogeneous [64..6016] paged decode with page_size=32"),
    ]
    for cid, lens, page_sz, num_phys, max_blk, pin_sub, desc in paged_specs:
        b, hq, hkv, d = 8, 32, 4, 128
        op = OperatorSpec(
            operator_id=cid,
            family="attention",
            tensors=(
                TensorSpec("Q", (b, hq, 1, d), "bf16", is_input=True),
                TensorSpec("K_pool", (num_phys, page_sz, hkv, d), "bf16", is_input=True),
                TensorSpec("V_pool", (num_phys, page_sz, hkv, d), "bf16", is_input=True),
                TensorSpec("BlockTable", (b, max_blk), "int32", is_input=True),
                TensorSpec("O", (b, hq, 1, d), "bf16", is_input=False, is_output=True),
            ),
            params={
                "attention_kind": "paged",
                "batch_size": b,
                "num_q_heads": hq,
                "num_kv_heads": hkv,
                "seq_len_q": 1,
                "page_size": page_sz,
                "seq_lens_kv": list(lens),
                "max_num_blocks_per_seq": max_blk,
                "num_physical_blocks": num_phys,
                "head_dim": d,
            },
            numerical_contract=NumericalContract("bf16", "fp32", "bf16"),
        )
        cases.append(
            WitnessCase(
                witness_id="W03",
                case_id=cid,
                operator_spec=op,
                execution_context=_make_ctx(cid),
                witness_kind={
                    "kernel_backend": "triton",
                    "schedule_family": "paged_gqa_decode",
                    "execution_mode": "pinned_alternative_arm" if pin_sub else "free_strategy_selection",
                    "target_plan_substring": pin_sub,
                    "schedule_params": {
                        "batch_size": b,
                        "num_q_heads": hq,
                        "num_kv_heads": hkv,
                        "page_size": page_sz,
                        "seq_lens_kv": list(lens),
                        "head_dim": d,
                        "pinned_plan_substring": pin_sub,
                    },
                },
                description=desc,
            )
        )

    # 3 fresh GQA FlashAttention chunked-prefill / MTP conditions (zero overlap with Partition W)
    gqa_specs = [
        ("w03_gqa_b2_hq32_hkv4_sq16_skv4096", 2, 32, 4, 16, 4096, False, "Chunked GQA 8:1 Sq=16, Skv=4096"),
        ("w03_gqa_b2_hq32_hkv4_sq256_skv4096", 2, 32, 4, 256, 4096, False, "Prefill GQA 8:1 Sq=256, Skv=4096"),
        ("w03_gqa_b2_hq16_hkv4_sq256_skv4096_causal", 2, 16, 4, 256, 4096, True, "Causal GQA 4:1 Sq=256, Skv=4096"),
    ]
    for cid, b, hq, hkv, sq, skv, causal, desc in gqa_specs:
        d = 128
        op = OperatorSpec(
            operator_id=cid,
            family="attention",
            tensors=(
                TensorSpec("Q", (b, hq, sq, d), "bf16", is_input=True),
                TensorSpec("K", (b, hkv, skv, d), "bf16", is_input=True),
                TensorSpec("V", (b, hkv, skv, d), "bf16", is_input=True),
                TensorSpec("O", (b, hq, sq, d), "bf16", is_input=False, is_output=True),
            ),
            params={
                "attention_kind": "gqa",
                "batch_size": b,
                "num_q_heads": hq,
                "num_kv_heads": hkv,
                "seq_len_q": sq,
                "seq_len_kv": skv,
                "head_dim": d,
                "is_causal": causal,
            },
            numerical_contract=NumericalContract("bf16", "fp32", "bf16"),
        )
        cases.append(
            WitnessCase(
                witness_id="W03",
                case_id=cid,
                operator_spec=op,
                execution_context=_make_ctx(cid),
                witness_kind={
                    "kernel_backend": "triton",
                    "schedule_family": "gqa_flash_attention",
                    "execution_mode": "free_strategy_selection",
                    "target_plan_substring": None,
                    "schedule_params": {
                        "batch_size": b,
                        "num_q_heads": hq,
                        "num_kv_heads": hkv,
                        "seq_len_q": sq,
                        "seq_len_kv": skv,
                        "head_dim": d,
                        "is_causal": causal,
                    },
                },
                description=desc,
            )
        )
    return cases


def _build_w04_cases() -> List[WitnessCase]:
    cases: List[WitnessCase] = []

    # 6 controlled fixed-schedule pairs: matched-byte Independent Gather vs Serial Pointer Chase across L1/L2/HBM
    fixed_w04 = [
        ("w04_fixed_l1_32kib_ind_gather_104cta", 104, 256, 256, 64, False, "Matched-byte independent gather over 32 KiB L1 table (104 CTAs x 256 hops)"),
        ("w04_fixed_l1_32kib_ptr_chase_104cta", 104, 256, 256, 64, True, "Matched-byte serial pointer chase over 32 KiB L1 table (104 CTAs x 256 hops)"),
        ("w04_fixed_l2_2mib_ind_gather_104cta", 104, 256, 16384, 64, False, "Matched-byte independent gather over 2 MiB L2 table (104 CTAs x 256 hops)"),
        ("w04_fixed_l2_2mib_ptr_chase_104cta", 104, 256, 16384, 64, True, "Matched-byte serial pointer chase over 2 MiB L2 table (104 CTAs x 256 hops)"),
        ("w04_fixed_l2_2mib_ptr_chase_1cta", 1, 512, 16384, 64, True, "Unloaded 1-CTA serial pointer chase over 2 MiB L2 table (512 hops)"),
        ("w04_fixed_hbm_64mib_ptr_chase_1cta", 1, 512, 524288, 64, True, "Unloaded 1-CTA serial pointer chase over 64 MiB HBM table (512 hops)"),
    ]
    for cid, ctas, hops, v_rows, cols, is_chase, desc in fixed_w04:
        op = OperatorSpec(
            operator_id=cid,
            family="gather_norm",
            tensors=(
                TensorSpec("Table", (v_rows, cols), "bf16", is_input=True),
                TensorSpec("Idx", (ctas, hops), "int32", is_input=True),
                TensorSpec("Gamma", (cols,), "fp32", is_input=True),
                TensorSpec("Out", (ctas, cols), "bf16", is_input=False, is_output=True),
            ),
            params={
                "rows": ctas,
                "cols": cols,
                "bag_length": hops,
                "vocab_rows": v_rows,
                "access_mode": "pointer_chase" if is_chase else "independent_gather",
            },
            numerical_contract=NumericalContract("fp32", "fp32", "bf16"),
        )
        fplan = _make_w04_fixed_gather_or_chase_plan(
            op,
            f"{cid}_plan",
            ctas=ctas,
            hops=hops,
            vocab_rows=v_rows,
            cols=cols,
            is_pointer_chase=is_chase,
        )
        cases.append(
            WitnessCase(
                witness_id="W04",
                case_id=cid,
                operator_spec=op,
                execution_context=_make_ctx(cid),
                witness_kind={
                    "kernel_backend": "maca_cpp",
                    "schedule_family": "matched_byte_gather_vs_pointer_chase",
                    "execution_mode": "fixed_schedule_arm",
                    "target_strategy_family": fplan.strategy_family,
                    "schedule_params": {
                        "ctas": ctas,
                        "threads_per_cta": 64,
                        "hops": hops,
                        "vocab_rows": v_rows,
                        "cols": cols,
                        "table_bytes": v_rows * cols * 2,
                        "is_pointer_chase": is_chase,
                    },
                },
                fixed_program_plan=fplan,
                description=desc,
            )
        )

    # 4 free-strategy Gather-LayerNorm cases (bag scaling & narrow register_retain vs wide two_pass_reread)
    gn_specs = [
        ("w04_gather_norm_r1024_bag4_v32768_c256", 1024, 4, 32768, 256, "Fused gather-layernorm bag_length=4, cols=256"),
        ("w04_gather_norm_r1024_bag16_v32768_c256", 1024, 16, 32768, 256, "Fused gather-layernorm bag_length=16, cols=256 (4x bag gather traffic)"),
        ("w04_gather_norm_r1024_bag32_v32768_c256", 1024, 32, 32768, 256, "Fused gather-layernorm bag_length=32, cols=256"),
        ("w04_gather_norm_r512_bag8_v16384_c2048", 512, 8, 16384, 2048, "Wide-row gather-layernorm cols=2048"),
    ]
    for cid, rows, bag, v_rows, cols, desc in gn_specs:
        op = OperatorSpec(
            operator_id=cid,
            family="gather_norm",
            tensors=(
                TensorSpec("Table", (v_rows, cols), "bf16", is_input=True),
                TensorSpec("Idx", (rows, bag), "int32", is_input=True),
                TensorSpec("Wgt", (rows, bag), "fp32", is_input=True),
                TensorSpec("Gamma", (cols,), "fp32", is_input=True),
                TensorSpec("Out", (rows, cols), "bf16", is_input=False, is_output=True),
            ),
            params={"rows": rows, "cols": cols, "bag_length": bag, "vocab_rows": v_rows},
            numerical_contract=NumericalContract("fp32", "fp32", "bf16"),
        )
        cases.append(
            WitnessCase(
                witness_id="W04",
                case_id=cid,
                operator_spec=op,
                execution_context=_make_ctx(cid),
                witness_kind={
                    "kernel_backend": "triton",
                    "schedule_family": "fused_gather_layernorm",
                    "execution_mode": "free_strategy_selection",
                    "target_strategy_family": None,
                    "schedule_params": {"rows": rows, "cols": cols, "bag_length": bag, "vocab_rows": v_rows},
                },
                description=desc,
            )
        )

    # 2 Fused RMSNorm broadcast-weight reuse conditions (rows=256 vs rows=2048 over cols=8192)
    for cid, rows, cols, desc in [
        ("w04_rmsnorm_bcast_r256_c8192_bf16", 256, 8192, "Fused RMSNorm rows=256, cols=8192 with 16 KiB Gamma broadcast"),
        ("w04_rmsnorm_bcast_r2048_c8192_bf16", 2048, 8192, "Fused RMSNorm rows=2048, cols=8192 (8x rows & 8x Gamma L2 broadcast reuse)"),
    ]:
        op = OperatorSpec(
            operator_id=cid,
            family="norm_fused",
            tensors=(
                TensorSpec("X", (rows, cols), "bf16", is_input=True),
                TensorSpec("Gamma", (cols,), "bf16", is_input=True),
                TensorSpec("Y", (rows, cols), "bf16", is_input=False, is_output=True),
            ),
            params={"rows": rows, "cols": cols, "norm_kind": "rmsnorm", "eps": 1e-6},
            numerical_contract=NumericalContract("fp32", "fp32", "bf16"),
        )
        cases.append(
            WitnessCase(
                witness_id="W04",
                case_id=cid,
                operator_spec=op,
                execution_context=_make_ctx(cid),
                witness_kind={
                    "kernel_backend": "triton",
                    "schedule_family": "fused_rmsnorm_broadcast",
                    "execution_mode": "free_strategy_selection",
                    "target_strategy_family": None,
                    "schedule_params": {"rows": rows, "cols": cols, "norm_kind": "rmsnorm"},
                },
                description=desc,
            )
        )
    return cases


def _build_w05_cases() -> List[WitnessCase]:
    cases: List[WitnessCase] = []

    grouped_specs = [
        ("w05_grouped_e8_t512_hot1_empty7", 8, [512, 0, 0, 0, 0, 0, 0, 0], 2560, 5120, "1-expert hotspot + 7 empty experts (512 tokens, 1x weight read, 0 empty CTAs)"),
        ("w05_grouped_e8_t512_hot2_empty6", 8, [256, 256, 0, 0, 0, 0, 0, 0], 2560, 5120, "2-expert hotspot + 6 empty experts (512 tokens)"),
        ("w05_grouped_e8_t512_hot4_empty4", 8, [128, 128, 128, 128, 0, 0, 0, 0], 2560, 5120, "4-expert active + 4 empty experts (512 tokens)"),
        ("w05_grouped_e8_t512_balanced8", 8, [64] * 8, 2560, 5120, "Balanced 8x64 tokens across all 8 experts (8x weight read)"),
        ("w05_grouped_e8_t512_zipf_skew8", 8, [320, 64, 32, 24, 20, 20, 16, 16], 2560, 5120, "Zipf-skewed 8 active experts (512 tokens + ragged M-tile padding)"),
        ("w05_grouped_e8_t512_extreme_tail8", 8, [449, 9, 9, 9, 9, 9, 9, 9], 2560, 5120, "Extreme hotspot + 7 tiny-tail active experts (512 tokens)"),
        ("w05_grouped_e16_t32_hot1_empty15", 16, [32] + [0] * 15, 2048, 2816, "Decode 16-expert hotspot: 1 active expert + 15 empty experts (32 tokens)"),
        ("w05_grouped_e16_t32_hot4_empty12", 16, [8] * 4 + [0] * 12, 2048, 2816, "Decode 16-expert: 4 active experts + 12 empty experts (32 tokens)"),
        ("w05_grouped_e16_t32_balanced16", 16, [2] * 16, 2048, 2816, "Decode 16-expert uniform 16x2 tokens (16x expert weight read amplification)"),
        ("w05_grouped_e8_t1024_balanced8", 8, [128] * 8, 2560, 5120, "Large-batch balanced 8x128 Grouped MoE GEMM (1024 tokens)"),
    ]
    for cid, num_e, tpe, k_dim, n_dim, desc in grouped_specs:
        tot_m = sum(tpe)
        op = OperatorSpec(
            operator_id=cid,
            family="grouped_gemm",
            tensors=(
                TensorSpec("Tokens", (tot_m, k_dim), "bf16", is_input=True),
                TensorSpec("ExpertWeights", (num_e, n_dim, k_dim), "bf16", is_input=True),
                TensorSpec("Offsets", (num_e + 1,), "int32", is_input=True),
                TensorSpec("Out", (tot_m, n_dim), "bf16", is_input=False, is_output=True),
            ),
            params={
                "num_experts": num_e,
                "tokens_per_expert": list(tpe),
                "K": k_dim,
                "N": n_dim,
            },
            numerical_contract=NumericalContract("bf16", "fp32", "bf16"),
        )
        cases.append(
            WitnessCase(
                witness_id="W05",
                case_id=cid,
                operator_spec=op,
                execution_context=_make_ctx(cid),
                witness_kind={
                    "kernel_backend": "triton",
                    "schedule_family": "grouped_moe_gemm",
                    "execution_mode": "free_strategy_selection",
                    "target_strategy_family": None,
                    "schedule_params": {
                        "num_experts": num_e,
                        "tokens_per_expert": list(tpe),
                        "total_tokens": tot_m,
                        "active_experts": sum(1 for x in tpe if x > 0),
                        "K": k_dim,
                        "N": n_dim,
                    },
                },
                description=desc,
            )
        )

    # 2 fresh MoE Top-K SwiGLU combine cases (top_k=2 vs top_k=8)
    for cid, top_k, desc in [
        ("w05_moe_combine_t512_topk2_c2048", 2, "Fused MoE SwiGLU top-2 combine (512 tokens, cols=2048)"),
        ("w05_moe_combine_t512_topk8_c2048", 8, "Fused MoE SwiGLU top-8 combine (512 tokens, cols=2048, 4x combine ways)"),
    ]:
        toks, cols = 512, 2048
        op = OperatorSpec(
            operator_id=cid,
            family="moe_combine",
            tensors=(
                TensorSpec("ExpertU", (toks, top_k, cols), "bf16", is_input=True),
                TensorSpec("ExpertV", (toks, top_k, cols), "bf16", is_input=True),
                TensorSpec("RouteIdx", (toks, top_k), "int32", is_input=True),
                TensorSpec("RouteWgt", (toks, top_k), "fp32", is_input=True),
                TensorSpec("Y", (toks, cols), "bf16", is_input=False, is_output=True),
            ),
            params={
                "tokens": toks,
                "top_k": top_k,
                "cols": cols,
                "gated_activation": "swiglu",
                "num_experts": 16,
            },
            numerical_contract=NumericalContract("fp32", "fp32", "bf16"),
        )
        cases.append(
            WitnessCase(
                witness_id="W05",
                case_id=cid,
                operator_spec=op,
                execution_context=_make_ctx(cid),
                witness_kind={
                    "kernel_backend": "triton",
                    "schedule_family": "moe_topk_swiglu_combine",
                    "execution_mode": "free_strategy_selection",
                    "target_strategy_family": None,
                    "schedule_params": {"tokens": toks, "top_k": top_k, "cols": cols, "num_experts": 16},
                },
                description=desc,
            )
        )
    return cases


def _build_w06_cases() -> List[WitnessCase]:
    cases: List[WitnessCase] = []
    gdn_prefill_specs = [
        ("w06_gdn_prefill_b2_h16_s256_c64_fp32st", 2, 16, 256, 64, "fp32", None, "GDN WY prefill seq=256, chunk=64"),
        ("w06_gdn_prefill_b2_h16_s512_c64_fp32st", 2, 16, 512, 64, "fp32", None, "GDN WY prefill seq=512, chunk=64"),
        ("w06_gdn_prefill_b2_h16_s1024_c16_pin", 2, 16, 1024, 16, "fp32", "_onchip_c16", "GDN WY prefill seq=1024 pinned to chunk_size=16 (64 serial chunks)"),
        ("w06_gdn_prefill_b2_h16_s1024_c32_fp32st", 2, 16, 1024, 32, "fp32", "_onchip_c32", "GDN WY prefill seq=1024, chunk_size=32 (32 serial chunks)"),
        ("w06_gdn_prefill_b2_h16_s1024_c64_fp32st", 2, 16, 1024, 64, "fp32", None, "GDN WY prefill seq=1024, chunk_size=64 on-chip state (16 serial chunks)"),
        ("w06_gdn_prefill_b2_h16_s1024_c64_hbm_pin", 2, 16, 1024, 64, "fp32", "_hbm_state_c64", "GDN WY prefill seq=1024, chunk_size=64 pinned to HBM state materialization"),
        ("w06_gdn_prefill_b2_h16_s1024_c128_pin", 2, 16, 1024, 128, "fp32", "_onchip_c128", "GDN WY prefill seq=1024 pinned to chunk_size=128 (8 chunks, heavy tril solve)"),
        ("w06_gdn_prefill_b2_h16_s2048_c64_fp32st", 2, 16, 2048, 64, "fp32", None, "GDN WY prefill seq=2048, chunk=64"),
        ("w06_gdn_prefill_b2_h16_s4096_c64_fp32st", 2, 16, 4096, 64, "fp32", None, "GDN WY prefill seq=4096, chunk=64"),
        ("w06_gdn_prefill_b4_h16_s1024_c64_fp32st", 4, 16, 1024, 64, "fp32", None, "GDN WY prefill B=4, H=16, seq=1024, chunk=64"),
        ("w06_gdn_prefill_b2_h32_s1024_c64_bf16st", 2, 32, 1024, 64, "bf16", None, "GDN WY prefill B=2, H=32, seq=1024, chunk=64, BF16 recurrent state"),
        ("w06_gdn_prefill_b2_h32_s1024_c64_fp32st", 2, 32, 1024, 64, "fp32", None, "GDN WY prefill B=2, H=32, seq=1024, chunk=64, FP32 recurrent state"),
    ]
    for cid, b, h, seq, chunk, st_dt, pin_sub, desc in gdn_prefill_specs:
        dk, dv = 128, 128
        op = OperatorSpec(
            operator_id=cid,
            family="recurrent",
            tensors=(
                TensorSpec("QKV", (b, h, seq, 2 * dk + dv), "bf16", is_input=True),
                TensorSpec("S_state", (b, h, dk, dv), st_dt, is_input=True, is_output=True, is_persistent_state=True),
                TensorSpec("O", (b, h, seq, dv), "bf16", is_input=False, is_output=True),
            ),
            params={
                "recurrent_kind": "gdn_prefill",
                "batch_size": b,
                "num_heads": h,
                "seq_len": seq,
                "head_dim_k": dk,
                "head_dim_v": dv,
                "chunk_size": chunk,
                "state_dtype": st_dt,
            },
            numerical_contract=NumericalContract("bf16", "fp32", "bf16"),
        )
        cases.append(
            WitnessCase(
                witness_id="W06",
                case_id=cid,
                operator_spec=op,
                execution_context=_make_ctx(cid),
                witness_kind={
                    "kernel_backend": "triton",
                    "schedule_family": "gdn_chunk_wy_prefill",
                    "execution_mode": "pinned_alternative_arm" if pin_sub else "free_strategy_selection",
                    "target_plan_substring": pin_sub,
                    "schedule_params": {
                        "batch_size": b,
                        "num_heads": h,
                        "seq_len": seq,
                        "head_dim_k": dk,
                        "head_dim_v": dv,
                        "chunk_size": chunk,
                        "state_dtype": st_dt,
                        "pinned_plan_substring": pin_sub,
                    },
                },
                description=desc,
            )
        )
    return cases


def _build_w07_cases() -> List[WitnessCase]:
    cases: List[WitnessCase] = []
    dk, dv, conv_k = 128, 128, 4

    # 4 single-token recurrent decode conditions (q=1)
    for cid, b, st_dt, desc in [
        ("w07_gdn_decode_b1_h16_q1_fp32st", 1, "fp32", "GDN single-token recurrent decode B=1, H=16 (q=1)"),
        ("w07_gdn_decode_b8_h16_q1_fp32st", 8, "fp32", "GDN single-token recurrent decode B=8, H=16 (q=1)"),
        ("w07_gdn_decode_b16_h16_q1_fp32st", 16, "fp32", "GDN single-token recurrent decode B=16, H=16 (q=1)"),
        ("w07_gdn_decode_b32_h16_q1_fp32st", 32, "fp32", "GDN single-token recurrent decode B=32, H=16 (q=1)"),
    ]:
        h = 16
        d_conv = h * (2 * dk + dv)
        op = OperatorSpec(
            operator_id=cid,
            family="recurrent",
            tensors=(
                TensorSpec("QKV", (b, d_conv), "bf16", is_input=True),
                TensorSpec("ConvState", (b, d_conv, conv_k - 1), "bf16", is_input=True, is_output=True, is_persistent_state=True),
                TensorSpec("S_state", (b, h, dk, dv), st_dt, is_input=True, is_output=True, is_persistent_state=True),
                TensorSpec("O", (b, h, dv), "bf16", is_input=False, is_output=True),
            ),
            params={
                "recurrent_kind": "gdn_decode",
                "batch_size": b,
                "num_heads": h,
                "head_dim_k": dk,
                "head_dim_v": dv,
                "conv_kernel_size": conv_k,
                "state_dtype": st_dt,
            },
            numerical_contract=NumericalContract("bf16", "fp32", "bf16"),
        )
        cases.append(
            WitnessCase(
                witness_id="W07",
                case_id=cid,
                operator_spec=op,
                execution_context=_make_ctx(cid),
                witness_kind={
                    "kernel_backend": "triton",
                    "schedule_family": "gdn_recurrent_decode",
                    "execution_mode": "free_strategy_selection",
                    "target_plan_substring": None,
                    "schedule_params": {
                        "batch_size": b,
                        "num_heads": h,
                        "num_spec_tokens": 1,
                        "head_dim_k": dk,
                        "head_dim_v": dv,
                        "state_dtype": st_dt,
                    },
                },
                description=desc,
            )
        )

    # 8 speculative MTP recurrent verification conditions (q in {2, 5, 8} & snapshot vs recompute crossover)
    mtp_specs = [
        ("w07_gdn_mtp_b8_h16_q2_wc_fp32st", 8, 2, "worst_case", "fp32", None, "GDN MTP speculative verify B=8, q=2, worst_case"),
        ("w07_gdn_mtp_b8_h16_q5_wc_fp32st", 8, 5, "worst_case", "fp32", None, "GDN MTP4 speculative verify B=8, q=5, worst_case"),
        ("w07_gdn_mtp_b8_h16_q8_wc_fp32st", 8, 8, "worst_case", "fp32", None, "GDN MTP speculative verify B=8, q=8, worst_case"),
        ("w07_gdn_mtp_b16_h16_q5_acc0_recomp_auto", 16, 5, 0, "fp32", None, "GDN MTP4 B=16, q=5, accepted=0 (recompute_commit wins with 0 snapshot workspace)"),
        ("w07_gdn_mtp_b16_h16_q5_acc0_snap_pin", 16, 5, 0, "fp32", "gdn_mtp4_snapshot_tdv32", "GDN MTP4 B=16, q=5, accepted=0 pinned to snapshot_commit (5x state write penalty)"),
        ("w07_gdn_mtp_b32_h16_q5_wc_snap_auto", 32, 5, "worst_case", "fp32", None, "GDN MTP4 B=32, q=5, worst_case (snapshot_commit wins over 4-step replay)"),
        ("w07_gdn_mtp_b32_h16_q5_wc_recomp_pin", 32, 5, "worst_case", "fp32", "gdn_mtp4_recompute_tdv32", "GDN MTP4 B=32, q=5, worst_case pinned to recompute_commit (4-step replay penalty)"),
        ("w07_gdn_mtp_b16_h16_q5_wc_bf16st", 16, 5, "worst_case", "bf16", None, "GDN MTP4 B=16, q=5, worst_case with BF16 state"),
    ]
    for cid, b, q_tok, acc_p, st_dt, pin_sub, desc in mtp_specs:
        h = 16
        d_conv = h * (2 * dk + dv)
        op = OperatorSpec(
            operator_id=cid,
            family="recurrent",
            tensors=(
                TensorSpec("QKV", (b, q_tok, d_conv), "bf16", is_input=True),
                TensorSpec("ConvState", (b, d_conv, conv_k - 1), "bf16", is_input=True, is_output=True, is_persistent_state=True),
                TensorSpec("S_state", (b, h, dk, dv), st_dt, is_input=True, is_output=True, is_persistent_state=True),
                TensorSpec("O", (b, q_tok, h, dv), "bf16", is_input=False, is_output=True),
            ),
            params={
                "recurrent_kind": "gdn_mtp4",
                "batch_size": b,
                "num_heads": h,
                "head_dim_k": dk,
                "head_dim_v": dv,
                "num_spec_tokens": q_tok,
                "accepted_prefix_len": acc_p,
                "conv_kernel_size": conv_k,
                "state_dtype": st_dt,
            },
            numerical_contract=NumericalContract("bf16", "fp32", "bf16"),
        )
        cases.append(
            WitnessCase(
                witness_id="W07",
                case_id=cid,
                operator_spec=op,
                execution_context=_make_ctx(cid),
                witness_kind={
                    "kernel_backend": "triton",
                    "schedule_family": "gdn_mtp_speculative_verify",
                    "execution_mode": "pinned_alternative_arm" if pin_sub else "free_strategy_selection",
                    "target_plan_substring": pin_sub,
                    "schedule_params": {
                        "batch_size": b,
                        "num_heads": h,
                        "num_spec_tokens": q_tok,
                        "accepted_prefix_len": acc_p,
                        "head_dim_k": dk,
                        "head_dim_v": dv,
                        "state_dtype": st_dt,
                        "pinned_plan_substring": pin_sub,
                    },
                },
                description=desc,
            )
        )
    return cases


def _build_w08_cases() -> List[WitnessCase]:
    cases: List[WitnessCase] = []
    dc, dr, dnope, dv = 512, 64, 128, 128

    mla_specs = [
        ("w08_mla_b1_hq32_sq1_skv1024", 1, 32, 1, 1024, False, None, "MLA decode B=1, Sq=1, Skv=1024 (absorbed latent wins)"),
        ("w08_mla_b2_hq32_sq1_skv2048_abs_auto", 2, 32, 1, 2048, False, None, "MLA decode B=2, Sq=1, Skv=2048 auto (absorbed latent wins)"),
        ("w08_mla_b2_hq32_sq1_skv2048_mat_pin", 2, 32, 1, 2048, False, "_mla_materialized_skv1", "MLA decode B=2, Sq=1, Skv=2048 pinned to materialized KV (2.81x slower)"),
        ("w08_mla_b2_hq32_sq1_skv4096", 2, 32, 1, 4096, False, None, "MLA decode B=2, Sq=1, Skv=4096"),
        ("w08_mla_b2_hq32_sq1_skv8192", 2, 32, 1, 8192, False, None, "MLA long-context decode B=2, Sq=1, Skv=8192 (6.65x absorbed advantage)"),
        ("w08_mla_b2_hq32_sq4_skv2048", 2, 32, 4, 2048, False, None, "MLA MTP speculative decode B=2, Sq=4, Skv=2048"),
        ("w08_mla_b2_hq32_sq16_skv2048", 2, 32, 16, 2048, False, None, "MLA short-chunk B=2, Sq=16, Skv=2048"),
        ("w08_mla_b2_hq32_sq64_skv2048", 2, 32, 64, 2048, False, None, "MLA transition regime B=2, Sq=64, Skv=2048"),
        ("w08_mla_b2_hq32_sq256_skv1024_causal", 2, 32, 256, 1024, True, None, "MLA causal prefill B=2, Sq=256, Skv=1024 (materialized KV crossover)"),
        ("w08_mla_b2_hq32_sq512_skv1024_causal", 2, 32, 512, 1024, True, None, "MLA causal prefill B=2, Sq=512, Skv=1024 (materialized KV wins)"),
        ("w08_mla_b2_hq32_sq1024_skv1024_mat_auto", 2, 32, 1024, 1024, False, None, "MLA long prefill B=2, Sq=1024, Skv=1024 auto (materialized KV wins 10.08x)"),
        ("w08_mla_b2_hq32_sq1024_skv1024_abs_pin", 2, 32, 1024, 1024, False, "_mla_absorbed_skv1", "MLA long prefill B=2, Sq=1024, Skv=1024 pinned to absorbed latent (10.08x slower)"),
    ]
    for cid, b, hq, sq, skv, causal, pin_sub, desc in mla_specs:
        op = OperatorSpec(
            operator_id=cid,
            family="attention",
            tensors=(
                TensorSpec("Q", (b, sq, hq, dnope + dr), "bf16", is_input=True),
                TensorSpec("C_KV", (b, skv, dc), "bf16", is_input=True),
                TensorSpec("K_pe", (b, skv, dr), "bf16", is_input=True),
                TensorSpec("W_UK", (hq, dnope, dc), "bf16", is_input=True),
                TensorSpec("W_UV", (hq, dc, dv), "bf16", is_input=True),
                TensorSpec("O", (b, sq, hq, dv), "bf16", is_input=False, is_output=True),
            ),
            params={
                "attention_kind": "mla",
                "batch_size": b,
                "num_q_heads": hq,
                "kv_lora_rank": dc,
                "qk_rope_head_dim": dr,
                "qk_nope_head_dim": dnope,
                "v_head_dim": dv,
                "seq_len_q": sq,
                "seq_len_kv": skv,
                "is_causal": causal,
            },
            numerical_contract=NumericalContract("bf16", "fp32", "bf16"),
        )
        cases.append(
            WitnessCase(
                witness_id="W08",
                case_id=cid,
                operator_spec=op,
                execution_context=_make_ctx(cid),
                witness_kind={
                    "kernel_backend": "triton",
                    "schedule_family": "mla_absorbed_vs_materialized",
                    "execution_mode": "pinned_alternative_arm" if pin_sub else "free_strategy_selection",
                    "target_plan_substring": pin_sub,
                    "schedule_params": {
                        "batch_size": b,
                        "num_q_heads": hq,
                        "kv_lora_rank": dc,
                        "qk_rope_head_dim": dr,
                        "qk_nope_head_dim": dnope,
                        "v_head_dim": dv,
                        "seq_len_q": sq,
                        "seq_len_kv": skv,
                        "is_causal": causal,
                        "pinned_plan_substring": pin_sub,
                    },
                },
                description=desc,
            )
        )
    return cases


def _build_w09_cases() -> List[WitnessCase]:
    cases: List[WitnessCase] = []

    fp8_specs = [
        # 4 strict native-FP8 capability-gated conditions (allow_dequant_fallback=False -> strictly unsupported on C550!)
        ("w09_fp8_e4m3_m16_n5120_k4096_strict_nofb", 16, 5120, 4096, "fp8_e4m3", "block_128x128", False, None, "Strict native FP8 M=16 (allow_dequant_fallback=False -> unsupported)"),
        ("w09_fp8_e4m3_m64_n5120_k4096_strict_nofb", 64, 5120, 4096, "fp8_e4m3", "block_128x128", False, None, "Strict native FP8 M=64 (allow_dequant_fallback=False -> unsupported)"),
        ("w09_fp8_e4m3_m512_n5120_k4096_strict_nofb", 512, 5120, 4096, "fp8_e4m3", "block_128x128", False, None, "Strict native FP8 M=512 (allow_dequant_fallback=False -> unsupported)"),
        ("w09_fp8_e5m2_m256_n4096_k4096_strict_nofb", 256, 4096, 4096, "fp8_e5m2", "per_channel", False, None, "Strict native FP8 E5M2 M=256 (allow_dequant_fallback=False -> unsupported)"),
        # 8 explicit dequant-fallback supported conditions (capturing M=64 fused-wins vs M=512 materialized-wins crossover!)
        ("w09_fp8_e4m3_m16_n5120_k4096_fb_auto", 16, 5120, 4096, "fp8_e4m3", "block_128x128", True, None, "FP8 dequant fallback M=16 (fused register dequant wins)"),
        ("w09_fp8_e4m3_m64_n5120_k4096_fb_fused_auto", 64, 5120, 4096, "fp8_e4m3", "block_128x128", True, None, "FP8 dequant fallback M=64 auto (fused register dequant wins 1.72x over materialized)"),
        ("w09_fp8_e4m3_m64_n5120_k4096_fb_mat_pin", 64, 5120, 4096, "fp8_e4m3", "block_128x128", True, "_fp8_dequant_fallback_materialized_", "FP8 M=64 pinned to 2-kernel materialized BF16 workspace dequant"),
        ("w09_fp8_e5m2_m256_n4096_k4096_fb_perchan", 256, 4096, 4096, "fp8_e5m2", "per_channel", True, None, "FP8 E5M2 per-channel dequant fallback M=256"),
        ("w09_fp8_e4m3_m512_n5120_k4096_fb_mat_auto", 512, 5120, 4096, "fp8_e4m3", "block_128x128", True, None, "FP8 dequant fallback M=512 auto (2-kernel materialized dequant wins 1.78x over fused)"),
        ("w09_fp8_e4m3_m512_n5120_k4096_fb_fused_pin", 512, 5120, 4096, "fp8_e4m3", "block_128x128", True, "_fp8_dequant_fallback_wide_sk1_", "FP8 M=512 pinned to 1-kernel fused register dequant (repeated bit-unpack penalty)"),
        ("w09_fp8_e4m3_m1024_n5120_k4096_fb_block128", 1024, 5120, 4096, "fp8_e4m3", "block_128x128", True, None, "FP8 dequant fallback M=1024, N=5120, K=4096"),
        ("w09_fp8_e4m3_m64_n5120_k8192_fb_pertensor", 64, 5120, 8192, "fp8_e4m3", "per_tensor", True, None, "FP8 per-tensor dequant fallback M=64, N=5120, K=8192 (2x K scaling)"),
    ]
    for cid, m, n, k, fmt, gran, allow_fb, pin_sub, desc in fp8_specs:
        if gran == "block_128x128":
            sc_shape = (max(1, n // 128), max(1, k // 128))
        elif gran == "per_channel":
            sc_shape = (n,)
        else:
            sc_shape = (2,)
        op = OperatorSpec(
            operator_id=cid,
            family="quantized_gemm",
            tensors=(
                TensorSpec("A_fp8", (m, k), fmt, is_input=True),
                TensorSpec("B_fp8", (n, k), fmt, is_input=True),
                TensorSpec("Scales", sc_shape, "fp32", is_input=True),
                TensorSpec("C", (m, n), "bf16", is_input=False, is_output=True),
            ),
            params={
                "quant_kind": "fp8",
                "M": m,
                "N": n,
                "K": k,
                "fp8_format": fmt,
                "scaling_granularity": gran,
                "dequant_target_dtype": "bf16",
                "allow_dequant_fallback": allow_fb,
            },
            numerical_contract=NumericalContract(fmt, "fp32", "bf16"),
        )
        mode = (
            "capability_gate_check"
            if not allow_fb
            else ("pinned_alternative_arm" if pin_sub else "free_strategy_selection")
        )
        cases.append(
            WitnessCase(
                witness_id="W09",
                case_id=cid,
                operator_spec=op,
                execution_context=_make_ctx(cid),
                witness_kind={
                    "kernel_backend": "triton",
                    "schedule_family": "fp8_capability_and_dequant_gemm",
                    "execution_mode": mode,
                    "target_plan_substring": pin_sub,
                    "schedule_params": {
                        "M": m,
                        "N": n,
                        "K": k,
                        "fp8_format": fmt,
                        "scaling_granularity": gran,
                        "dequant_target_dtype": "bf16",
                        "allow_dequant_fallback": allow_fb,
                        "pinned_plan_substring": pin_sub,
                    },
                },
                description=desc,
            )
        )
    return cases


def _build_w10_cases() -> List[WitnessCase]:
    cases: List[WitnessCase] = []

    # Matched dense FP16 baselines + W4A16 group-quantized contractions (all fresh shapes)
    dense_baselines = [
        ("w10_fp16_dense_m1_n8192_k8192", 1, 8192, 8192, "fp16", "Dense FP16 decode baseline M=1, N=8192, K=8192"),
        ("w10_fp16_dense_m2_n6144_k8192", 2, 6144, 8192, "fp16", "Dense FP16 decode baseline M=2, N=6144, K=8192"),
        ("w10_fp16_dense_m128_n6144_k8192", 128, 6144, 8192, "fp16", "Dense FP16 prefill baseline M=128, N=6144, K=8192"),
    ]
    for cid, m, n, k, dt, desc in dense_baselines:
        op = OperatorSpec(
            operator_id=cid,
            family="contraction",
            tensors=(
                TensorSpec("A", (m, k), dt, is_input=True),
                TensorSpec("B", (n, k), dt, is_input=True),
                TensorSpec("C", (m, n), dt, is_input=False, is_output=True),
            ),
            params={"M": m, "N": n, "K": k, "trans_a": False, "trans_b": True},
            numerical_contract=NumericalContract(dt, "fp32", dt),
            compulsory_flops=2 * m * n * k,
            compulsory_read_bytes=(m * k + n * k) * 2,
            compulsory_write_bytes=m * n * 2,
        )
        cases.append(
            WitnessCase(
                witness_id="W10",
                case_id=cid,
                operator_spec=op,
                execution_context=_make_ctx(cid),
                witness_kind={
                    "kernel_backend": "triton",
                    "schedule_family": "w4a16_dense_fp16_baseline",
                    "execution_mode": "free_strategy_selection",
                    "target_plan_substring": None,
                    "schedule_params": {"M": m, "N": n, "K": k, "dtype": dt, "is_dense_baseline": True},
                },
                description=desc,
            )
        )

    w4_specs = [
        ("w10_w4a16_fp16_m1_n8192_k8192_g128_sym", 1, 8192, 8192, "fp16", 128, False, None, "W4A16 decode M=1, N=8192, K=8192, group=128 symmetric (>2.4x faster than FP16)"),
        ("w10_w4a16_fp16_m1_n8192_k8192_g32_sym", 1, 8192, 8192, "fp16", 32, False, None, "W4A16 decode M=1, N=8192, K=8192, group=32 symmetric (4x scale metadata)"),
        ("w10_w4a16_fp16_m1_n8192_k8192_g16_sym", 1, 8192, 8192, "fp16", 16, False, None, "W4A16 decode M=1, N=8192, K=8192, group=16 symmetric (8x scale metadata)"),
        ("w10_w4a16_fp16_m1_n8192_k8192_g32_zp", 1, 8192, 8192, "fp16", 32, True, None, "W4A16 decode M=1, N=8192, K=8192, group=32 asymmetric zero-point"),
        ("w10_w4a16_fp16_m2_n6144_k8192_g128_sym", 2, 6144, 8192, "fp16", 128, False, None, "W4A16 decode M=2, N=6144, K=8192, group=128 symmetric"),
        ("w10_w4a16_bf16_m16_n6144_k8192_g128_sym", 16, 6144, 8192, "bf16", 128, False, None, "W4A16 small-batch M=16, N=6144, K=8192, BF16, group=128 (SIMT VFMA wins)"),
        ("w10_w4a16_bf16_m16_n6144_k8192_g128_mma_pin", 16, 6144, 8192, "bf16", 128, False, "_w4a16_mma_narrow_sk1_", "W4A16 M=16 pinned to staged MMA schedule"),
        ("w10_w4a16_fp16_m128_n6144_k8192_g128_sym", 128, 6144, 8192, "fp16", 128, False, None, "W4A16 prefill M=128, N=6144, K=8192 (int32_bit_unpack co-issue crossover vs dense FP16)"),
        ("w10_w4a16_fp16_m512_n6144_k4096_g128_sym", 512, 6144, 4096, "fp16", 128, False, None, "W4A16 large-batch M=512, N=6144, K=4096, group=128"),
    ]
    for cid, m, n, k, act_dt, gs, zp, pin_sub, desc in w4_specs:
        num_g = k // gs
        tensors: List[TensorSpec] = [
            TensorSpec("A", (m, k), act_dt, is_input=True),
            TensorSpec("W_packed", (n, k), "int4", is_input=True),
            TensorSpec("Scales", (n, num_g), act_dt, is_input=True),
        ]
        if zp:
            tensors.append(TensorSpec("Zeros", (n, num_g), "int4", is_input=True))
        tensors.append(TensorSpec("C", (m, n), act_dt, is_input=False, is_output=True))
        op = OperatorSpec(
            operator_id=cid,
            family="quantized_gemm",
            tensors=tuple(tensors),
            params={
                "quant_kind": "w4a16",
                "M": m,
                "N": n,
                "K": k,
                "weight_dtype": "int4",
                "activation_dtype": act_dt,
                "group_size": gs,
                "has_zero_point": zp,
                "packed_bits": 32,
            },
            numerical_contract=NumericalContract(act_dt, "fp32", act_dt),
        )
        cases.append(
            WitnessCase(
                witness_id="W10",
                case_id=cid,
                operator_spec=op,
                execution_context=_make_ctx(cid),
                witness_kind={
                    "kernel_backend": "triton",
                    "schedule_family": "w4a16_group_dequant_gemm",
                    "execution_mode": "pinned_alternative_arm" if pin_sub else "free_strategy_selection",
                    "target_plan_substring": pin_sub,
                    "schedule_params": {
                        "M": m,
                        "N": n,
                        "K": k,
                        "activation_dtype": act_dt,
                        "group_size": gs,
                        "has_zero_point": zp,
                        "packed_bits": 32,
                        "pinned_plan_substring": pin_sub,
                    },
                },
                description=desc,
            )
        )
    return cases


def assert_zero_partition_w_shape_overlap(cases: Sequence[WitnessCase]) -> None:
    """Raise ValueError if ANY prospective witness case copies a shape from Partition W."""
    for c in cases:
        op = c.operator_spec
        p = op.params
        fam = op.family
        if fam in ("contraction", "quantized_gemm"):
            mnk = (int(p["M"]), int(p["N"]), int(p["K"]))
            if mnk in PARTITION_W_FORBIDDEN_CONTRACTION_MNK:
                raise ValueError(f"Case {c.case_id} overlaps Partition W contraction shape {mnk}")
        elif fam in ("reduction", "norm_fused"):
            if "rows" in p and "cols" in p:
                rc = (int(p["rows"]), int(p["cols"]))
                if rc in PARTITION_W_FORBIDDEN_ROWS_COLS:
                    raise ValueError(f"Case {c.case_id} overlaps Partition W (rows, cols) shape {rc}")
        elif fam == "moe_combine":
            ways = int(p.get("top_k", p.get("reduction_ways", 0)))
            trip = (int(p["tokens"]), ways, int(p["cols"]))
            if trip in PARTITION_W_FORBIDDEN_WAYS_TRIPLETS:
                raise ValueError(f"Case {c.case_id} overlaps Partition W moe_combine shape {trip}")
        elif fam == "attention" and p.get("attention_kind") == "gqa":
            gqa_sig = (
                int(p["batch_size"]),
                int(p["num_q_heads"]),
                int(p["num_kv_heads"]),
                int(p["seq_len_q"]),
                int(p["seq_len_kv"]),
                int(p["head_dim"]),
            )
            if gqa_sig in PARTITION_W_FORBIDDEN_GQA_SHAPES:
                raise ValueError(f"Case {c.case_id} overlaps Partition W GQA shape {gqa_sig}")
        elif fam == "gather_norm":
            gsig = (int(p["rows"]), int(p["bag_length"]), int(p["vocab_rows"]), int(p["cols"]))
            if gsig in PARTITION_W_FORBIDDEN_GATHER_SHAPES:
                raise ValueError(f"Case {c.case_id} overlaps Partition W gather_norm shape {gsig}")


def build_single_gpu_witness_catalog() -> Tuple[WitnessCase, ...]:
    """Return the complete sealed prospective single-GPU witness catalog (120 cases across W01-W10)."""
    all_cases: List[WitnessCase] = []
    all_cases.extend(_build_w01_cases())
    all_cases.extend(_build_w02_cases())
    all_cases.extend(_build_w03_cases())
    all_cases.extend(_build_w04_cases())
    all_cases.extend(_build_w05_cases())
    all_cases.extend(_build_w06_cases())
    all_cases.extend(_build_w07_cases())
    all_cases.extend(_build_w08_cases())
    all_cases.extend(_build_w09_cases())
    all_cases.extend(_build_w10_cases())

    seen_ids: Set[str] = set()
    for c in all_cases:
        if c.case_id in seen_ids:
            raise ValueError(f"Duplicate WitnessCase.case_id: {c.case_id}")
        seen_ids.add(c.case_id)
        if c.total_tensor_bytes > 2 * 1024 * 1024 * 1024:
            raise ValueError(
                f"Case {c.case_id} exceeds 2 GiB single-case tensor footprint limit ({c.total_tensor_bytes} B)"
            )

    assert_zero_partition_w_shape_overlap(all_cases)
    return tuple(all_cases)


def build_intervention_pairs() -> Tuple[InterventionPair, ...]:
    """Return 36 explicit causal directional & capability-gating intervention pairs across W01-W10."""
    return (
        # W01: Skinny GEMV nonmonotonic occupancy reversal, task mapping, load groups, K scaling
        InterventionPair(
            pair_id="IP_W01_01_occupancy_clamp_reversal_16_to_5",
            witness_id="W01",
            mechanism="Clamping residency from 16 to 5 blocks/CU under narrow strided Path A reduces memory thrashing (>10% faster)",
            baseline_case_id="w01_fixed_fp16_m2_n7680_k6144_sf_occ16_q1",
            intervention_case_id="w01_fixed_fp16_m2_n7680_k6144_sf_occ5_q1",
            comparison_kind="latency_directional",
            metric="fixed_schedule_T_body_us",
            expected_direction="decrease",
        ),
        InterventionPair(
            pair_id="IP_W01_02_task_mapping_split_vs_tile_occ16",
            witness_id="W01",
            mechanism="tile_fastest CTA task mapping improves L2/DRAM row locality over split_fastest at 16 blocks/CU",
            baseline_case_id="w01_fixed_fp16_m2_n7680_k6144_sf_occ16_q1",
            intervention_case_id="w01_fixed_fp16_m2_n7680_k6144_tf_occ16_q1",
            comparison_kind="latency_directional",
            metric="fixed_schedule_T_body_us",
            expected_direction="decrease",
        ),
        InterventionPair(
            pair_id="IP_W01_03_task_mapping_split_vs_tile_occ10",
            witness_id="W01",
            mechanism="tile_fastest CTA task mapping beats split_fastest at matched 10 blocks/CU occupancy",
            baseline_case_id="w01_fixed_fp16_m2_n7680_k6144_sf_occ10_q1",
            intervention_case_id="w01_fixed_fp16_m2_n7680_k6144_tf_occ10_q1",
            comparison_kind="latency_directional",
            metric="fixed_schedule_T_body_us",
            expected_direction="decrease",
        ),
        InterventionPair(
            pair_id="IP_W01_04_load_groups_q1_to_q4",
            witness_id="W01",
            mechanism="Unrolling Q=1 -> Q=4 independent B-load groups per wave increases per-wave MLP (>10% faster)",
            baseline_case_id="w01_fixed_fp16_m2_n7680_k6144_sf_occ16_q1",
            intervention_case_id="w01_fixed_fp16_m2_n7680_k6144_sf_occ16_q4",
            comparison_kind="latency_directional",
            metric="fixed_schedule_T_body_us",
            expected_direction="decrease",
        ),
        # W02: Dense contraction staged vs direct, Split-K small-grid win vs large-grid reversal, TF32 vs IEEE FP32
        InterventionPair(
            pair_id="IP_W02_01_direct_unstaged_to_staged_smem",
            witness_id="W02",
            mechanism="Cooperative 128x128 shared-memory staging eliminates redundant wave global reads vs un-staged direct fragment loads",
            baseline_case_id="w02_fixed_fp16_m256_n4096_k4096_direct_reg",
            intervention_case_id="w02_fixed_fp16_m256_n4096_k4096_staged_smem",
            comparison_kind="latency_directional",
            metric="fixed_schedule_T_body_us",
            expected_direction="decrease",
        ),
        InterventionPair(
            pair_id="IP_W02_02_small_grid_splitk1_to_splitk4_speedup",
            witness_id="W02",
            mechanism="On small output grid (M=64, N=1024, K=16384), Split-K=4 saturates CUs vs under-occupied Split-K=1",
            baseline_case_id="w02_gemm_bf16_m64_n1024_k16384_sk1_pin",
            intervention_case_id="w02_gemm_bf16_m64_n1024_k16384_auto",
            comparison_kind="latency_directional",
            metric="selected_plan_alternative_T_body_us",
            expected_direction="decrease",
            baseline_plan_selector="_mma_staged_narrow_sk1_",
        ),
        InterventionPair(
            pair_id="IP_W02_03_large_grid_splitk1_to_splitk4_reversal",
            witness_id="W02",
            mechanism="On saturated large grid (M=1024, N=5120, K=4096), Split-K=4 adds FP32 partial-sum scratch + merge overhead",
            baseline_case_id="w02_gemm_bf16_m1024_n5120_k4096_auto",
            intervention_case_id="w02_gemm_bf16_m1024_n5120_k4096_sk4_pin",
            comparison_kind="latency_directional",
            metric="selected_plan_alternative_T_body_us",
            expected_direction="increase",
            intervention_plan_selector="_mma_staged_wide_sk4_",
        ),
        InterventionPair(
            pair_id="IP_W02_04_ieee_fp32_to_tf32_mma",
            witness_id="W02",
            mechanism="Enabling allow_tf32=True unlocks TF32 matrix core units over IEEE FP32 SIMT VFMA",
            baseline_case_id="w02_gemm_fp32_m64_n4096_k4096_ieee",
            intervention_case_id="w02_gemm_fp32_m64_n4096_k4096_tf32",
            comparison_kind="latency_directional",
            metric="T_hw_attainable_body_us",
            expected_direction="decrease",
        ),
        # W03: Paged & GQA Attention uniform vs straggler heterogeneous lengths & split_kv=1,4,8 -> dynamic chunk
        InterventionPair(
            pair_id="IP_W03_01_uniform_skv1_to_skv4",
            witness_id="W03",
            mechanism="Splitting KV across split_kv=4 CTAs increases CU occupancy on uniform B=8x1024 paged decode",
            baseline_case_id="w03_paged_b8_uni1024_p16_skv1_pin",
            intervention_case_id="w03_paged_b8_uni1024_p16_auto",
            comparison_kind="latency_directional",
            metric="selected_plan_alternative_T_body_us",
            expected_direction="decrease",
            baseline_plan_selector="_paged_static_skv1",
        ),
        InterventionPair(
            pair_id="IP_W03_02_matched_tokens_uniform_vs_hetero_straggler_skv1",
            witness_id="W03",
            mechanism="At matched 8192 total KV tokens and split_kv=1, a 6016-token straggler request causes >5x tail latency vs uniform 8x1024",
            baseline_case_id="w03_paged_b8_uni1024_p16_skv1_pin",
            intervention_case_id="w03_paged_b8_het8192_p16_skv1_pin",
            comparison_kind="latency_directional",
            metric="selected_plan_alternative_T_body_us",
            expected_direction="increase",
            baseline_plan_selector="_paged_static_skv1",
            intervention_plan_selector="_paged_static_skv1",
        ),
        InterventionPair(
            pair_id="IP_W03_03_hetero_skv1_to_skv4",
            witness_id="W03",
            mechanism="Increasing static split_kv from 1 to 4 cuts heterogeneous 6016-token straggler tail by >3x",
            baseline_case_id="w03_paged_b8_het8192_p16_skv1_pin",
            intervention_case_id="w03_paged_b8_het8192_p16_skv4_pin",
            comparison_kind="latency_directional",
            metric="selected_plan_alternative_T_body_us",
            expected_direction="decrease",
            baseline_plan_selector="_paged_static_skv1",
            intervention_plan_selector="_paged_static_skv4",
        ),
        InterventionPair(
            pair_id="IP_W03_04_hetero_skv4_to_skv8",
            witness_id="W03",
            mechanism="Increasing static split_kv from 4 to 8 further reduces straggler page loop depth (>20% faster)",
            baseline_case_id="w03_paged_b8_het8192_p16_skv4_pin",
            intervention_case_id="w03_paged_b8_het8192_p16_skv8_pin",
            comparison_kind="latency_directional",
            metric="selected_plan_alternative_T_body_us",
            expected_direction="decrease",
            baseline_plan_selector="_paged_static_skv4",
            intervention_plan_selector="_paged_static_skv8",
        ),
        InterventionPair(
            pair_id="IP_W03_05_hetero_static_skv8_to_dynamic_page_split",
            witness_id="W03",
            mechanism="Dynamic page-chunk work-stealing eliminates uneven per-request split tails vs static split_kv=8",
            baseline_case_id="w03_paged_b8_het8192_p16_skv8_pin",
            intervention_case_id="w03_paged_b8_het8192_p16_dyn_auto",
            comparison_kind="latency_directional",
            metric="selected_plan_alternative_T_body_us",
            expected_direction="decrease",
            baseline_plan_selector="_paged_static_skv8",
        ),
        # W04: Independent gather vs serial pointer chase, cache-hierarchy chase latency, bag & broadcast scaling
        InterventionPair(
            pair_id="IP_W04_01_l1_ind_gather_vs_serial_pointer_chase",
            witness_id="W04",
            mechanism="Serial pointer-chase data dependency (p_{k+1}=M[p_k]) serializes P32 latency vs independent MLP gather at 32 KiB",
            baseline_case_id="w04_fixed_l1_32kib_ind_gather_104cta",
            intervention_case_id="w04_fixed_l1_32kib_ptr_chase_104cta",
            comparison_kind="latency_directional",
            metric="fixed_schedule_T_body_us",
            expected_direction="increase",
        ),
        InterventionPair(
            pair_id="IP_W04_02_l2_ind_gather_vs_serial_pointer_chase",
            witness_id="W04",
            mechanism="Serial pointer chase over 2 MiB L2 incurs >10x dependent load stall penalty vs matched-byte independent gather",
            baseline_case_id="w04_fixed_l2_2mib_ind_gather_104cta",
            intervention_case_id="w04_fixed_l2_2mib_ptr_chase_104cta",
            comparison_kind="latency_directional",
            metric="fixed_schedule_T_body_us",
            expected_direction="increase",
        ),
        InterventionPair(
            pair_id="IP_W04_03_unloaded_l2_vs_hbm_pointer_chase",
            witness_id="W04",
            mechanism="Expanding 1-CTA pointer-chase working set from 2 MiB (L2) to 64 MiB (HBM) increases per-hop latency >2x",
            baseline_case_id="w04_fixed_l2_2mib_ptr_chase_1cta",
            intervention_case_id="w04_fixed_hbm_64mib_ptr_chase_1cta",
            comparison_kind="latency_directional",
            metric="fixed_schedule_T_body_us",
            expected_direction="increase",
        ),
        InterventionPair(
            pair_id="IP_W04_04_gather_norm_bag4_to_bag16",
            witness_id="W04",
            mechanism="Increasing gather bag_length from 4 to 16 increases indirect table gather volume & latency",
            baseline_case_id="w04_gather_norm_r1024_bag4_v32768_c256",
            intervention_case_id="w04_gather_norm_r1024_bag16_v32768_c256",
            comparison_kind="latency_directional",
            metric="T_hw_attainable_body_us",
            expected_direction="increase",
        ),
        InterventionPair(
            pair_id="IP_W04_05_rmsnorm_bcast_rows256_to_rows2048",
            witness_id="W04",
            mechanism="Scaling RMSNorm rows 256 -> 2048 increases X/Y streaming bytes while reusing 16 KiB Gamma in L2",
            baseline_case_id="w04_rmsnorm_bcast_r256_c8192_bf16",
            intervention_case_id="w04_rmsnorm_bcast_r2048_c8192_bf16",
            comparison_kind="latency_directional",
            metric="T_hw_attainable_body_us",
            expected_direction="increase",
        ),
        # W05: Grouped MoE hotspot vs balanced vs skewed & empty experts + Top-K combine
        InterventionPair(
            pair_id="IP_W05_01_hotspot1_empty7_vs_balanced8",
            witness_id="W05",
            mechanism="At matched 512 tokens, 8 active experts read 8x expert weights from HBM vs 1-expert hotspot skipping 7 empty experts",
            baseline_case_id="w05_grouped_e8_t512_hot1_empty7",
            intervention_case_id="w05_grouped_e8_t512_balanced8",
            comparison_kind="latency_directional",
            metric="T_hw_attainable_body_us",
            expected_direction="increase",
        ),
        InterventionPair(
            pair_id="IP_W05_02_balanced8_vs_zipf_skew8",
            witness_id="W05",
            mechanism="At matched 512 tokens and 8 active experts, Zipf token skew inflates ragged M-tile padding and cohort tail vs balanced",
            baseline_case_id="w05_grouped_e8_t512_balanced8",
            intervention_case_id="w05_grouped_e8_t512_zipf_skew8",
            comparison_kind="latency_directional",
            metric="T_hw_attainable_body_us",
            expected_direction="increase",
        ),
        InterventionPair(
            pair_id="IP_W05_03_decode_e16_hot1_vs_balanced16",
            witness_id="W05",
            mechanism="At small-batch decode (32 tokens, 16 experts), activating all 16 experts reads 16x expert weights vs 1-expert hotspot",
            baseline_case_id="w05_grouped_e16_t32_hot1_empty15",
            intervention_case_id="w05_grouped_e16_t32_balanced16",
            comparison_kind="latency_directional",
            metric="T_hw_attainable_body_us",
            expected_direction="increase",
        ),
        InterventionPair(
            pair_id="IP_W05_04_moe_combine_topk2_to_topk8",
            witness_id="W05",
            mechanism="Increasing MoE SwiGLU combine top_k from 2 to 8 scales expert payload gather traffic ~4x",
            baseline_case_id="w05_moe_combine_t512_topk2_c2048",
            intervention_case_id="w05_moe_combine_t512_topk8_c2048",
            comparison_kind="latency_directional",
            metric="T_hw_attainable_body_us",
            expected_direction="increase",
        ),
        # W06: GDN Chunkwise WY Prefill chunk size, seq len, and on-chip vs HBM state materialization
        InterventionPair(
            pair_id="IP_W06_01_chunk16_to_chunk64_at_seq1024",
            witness_id="W06",
            mechanism="Increasing GDN WY chunk_size from 16 to 64 cuts serial inter-chunk recurrence depth 4x (64 -> 16 steps)",
            baseline_case_id="w06_gdn_prefill_b2_h16_s1024_c16_pin",
            intervention_case_id="w06_gdn_prefill_b2_h16_s1024_c64_fp32st",
            comparison_kind="latency_directional",
            metric="selected_plan_alternative_T_body_us",
            expected_direction="decrease",
            baseline_plan_selector="_onchip_c16",
        ),
        InterventionPair(
            pair_id="IP_W06_02_onchip_state_vs_hbm_materialized_state",
            witness_id="W06",
            mechanism="Materializing per-chunk recurrent states to HBM adds substantial HBM read/write overhead vs on-chip state propagation",
            baseline_case_id="w06_gdn_prefill_b2_h16_s1024_c64_fp32st",
            intervention_case_id="w06_gdn_prefill_b2_h16_s1024_c64_hbm_pin",
            comparison_kind="latency_directional",
            metric="selected_plan_alternative_T_body_us",
            expected_direction="increase",
            intervention_plan_selector="_hbm_state_c64",
        ),
        InterventionPair(
            pair_id="IP_W06_03_seq512_to_seq2048_scaling",
            witness_id="W06",
            mechanism="Scaling GDN prefill sequence length 4x (512 -> 2048) scales WY transform + serial chunk recurrence >3x",
            baseline_case_id="w06_gdn_prefill_b2_h16_s512_c64_fp32st",
            intervention_case_id="w06_gdn_prefill_b2_h16_s2048_c64_fp32st",
            comparison_kind="latency_directional",
            metric="T_hw_attainable_body_us",
            expected_direction="increase",
        ),
        # W07: GDN q=1 decode vs q=5 MTP4 & snapshot_commit vs recompute_commit bidirectional crossover
        InterventionPair(
            pair_id="IP_W07_01_decode_q1_to_mtp4_q5",
            witness_id="W07",
            mechanism="5-token sequential loop-carried MTP4 verification (iter_distance=1, q=5) exceeds single-token decode (q=1) by >3x",
            baseline_case_id="w07_gdn_decode_b8_h16_q1_fp32st",
            intervention_case_id="w07_gdn_mtp_b8_h16_q5_wc_fp32st",
            comparison_kind="latency_directional",
            metric="T_hw_attainable_body_us",
            expected_direction="increase",
        ),
        InterventionPair(
            pair_id="IP_W07_02_rejected_draft_recompute_beats_snapshot",
            witness_id="W07",
            mechanism="When accepted_prefix_len=0 (1 replay step), recompute_commit avoids 5x state snapshot HBM writes (>15% faster than snapshot)",
            baseline_case_id="w07_gdn_mtp_b16_h16_q5_acc0_snap_pin",
            intervention_case_id="w07_gdn_mtp_b16_h16_q5_acc0_recomp_auto",
            comparison_kind="latency_directional",
            metric="selected_plan_alternative_T_body_us",
            expected_direction="decrease",
            baseline_plan_selector="gdn_mtp4_snapshot_tdv32",
        ),
        InterventionPair(
            pair_id="IP_W07_03_worstcase_b32_snapshot_beats_recompute",
            witness_id="W07",
            mechanism="At B=32 under worst-case 4-step replay, snapshot_commit beats recompute_commit (>15% faster by avoiding state reread+replay)",
            baseline_case_id="w07_gdn_mtp_b32_h16_q5_wc_recomp_pin",
            intervention_case_id="w07_gdn_mtp_b32_h16_q5_wc_snap_auto",
            comparison_kind="latency_directional",
            metric="selected_plan_alternative_T_body_us",
            expected_direction="decrease",
            baseline_plan_selector="gdn_mtp4_recompute_tdv32",
        ),
        # W08: MLA sq=1 absorbed-latent vs sq=1024 materialized-KV crossover
        InterventionPair(
            pair_id="IP_W08_01_decode_sq1_absorbed_beats_materialized",
            witness_id="W08",
            mechanism="At decode (Sq=1, Skv=2048), mla_absorbed_latent avoids decompressing C_KV into 32-head HBM workspace (>2.5x faster)",
            baseline_case_id="w08_mla_b2_hq32_sq1_skv2048_mat_pin",
            intervention_case_id="w08_mla_b2_hq32_sq1_skv2048_abs_auto",
            comparison_kind="strategy_crossover",
            metric="selected_plan_alternative_T_body_us",
            expected_direction="decrease",
            baseline_plan_selector="_mla_materialized_skv1",
        ),
        InterventionPair(
            pair_id="IP_W08_02_prefill_sq1024_materialized_beats_absorbed",
            witness_id="W08",
            mechanism="At long prefill (Sq=1024, Skv=1024), mla_materialized_kv runs FlashAttention over d_qk=192/d_v=128 vs 576/512 (>9x faster)",
            baseline_case_id="w08_mla_b2_hq32_sq1024_skv1024_abs_pin",
            intervention_case_id="w08_mla_b2_hq32_sq1024_skv1024_mat_auto",
            comparison_kind="strategy_crossover",
            metric="selected_plan_alternative_T_body_us",
            expected_direction="decrease",
            baseline_plan_selector="_mla_absorbed_skv1",
        ),
        # W09: FP8 strict capability gating (allow_dequant_fallback=False -> unsupported) & fused vs materialized crossover
        InterventionPair(
            pair_id="IP_W09_01_fp8_strict_capability_gate_to_dequant_fallback",
            witness_id="W09",
            mechanism="Without native FP8 MMA in HardwareProfile, allow_dequant_fallback=False is strictly unsupported vs explicit fallback=True",
            baseline_case_id="w09_fp8_e4m3_m64_n5120_k4096_strict_nofb",
            intervention_case_id="w09_fp8_e4m3_m64_n5120_k4096_fb_fused_auto",
            comparison_kind="capability_gating",
            metric="support_status",
            expected_direction="unsupported_to_supported",
            min_effect_pct=0.0,
        ),
        InterventionPair(
            pair_id="IP_W09_02_m64_fused_dequant_beats_materialized",
            witness_id="W09",
            mechanism="At moderate M=64, single-kernel fused register dequant avoids 2x BF16 workspace write+reread (>40% faster)",
            baseline_case_id="w09_fp8_e4m3_m64_n5120_k4096_fb_mat_pin",
            intervention_case_id="w09_fp8_e4m3_m64_n5120_k4096_fb_fused_auto",
            comparison_kind="strategy_crossover",
            metric="selected_plan_alternative_T_body_us",
            expected_direction="decrease",
            baseline_plan_selector="_fp8_dequant_fallback_materialized_",
        ),
        InterventionPair(
            pair_id="IP_W09_03_m512_materialized_dequant_beats_fused",
            witness_id="W09",
            mechanism="At large M=512, 2-kernel materialized BF16 dequant unpacks B_fp8 once instead of repeating bit-unpack across M-tiles (>40% faster)",
            baseline_case_id="w09_fp8_e4m3_m512_n5120_k4096_fb_fused_pin",
            intervention_case_id="w09_fp8_e4m3_m512_n5120_k4096_fb_mat_auto",
            comparison_kind="strategy_crossover",
            metric="selected_plan_alternative_T_body_us",
            expected_direction="decrease",
            baseline_plan_selector="_fp8_dequant_fallback_wide_sk1_",
        ),
        # W10: W4A16 vs FP16 decode speedup, large-batch unpack crossover, & group_size / zero-point scaling
        InterventionPair(
            pair_id="IP_W10_01_decode_m1_fp16_to_w4a16_speedup",
            witness_id="W10",
            mechanism="At M=1 decode (8192x8192), 4-bit packed weights cut HBM weight traffic 4x, yielding >2x speedup over dense FP16",
            baseline_case_id="w10_fp16_dense_m1_n8192_k8192",
            intervention_case_id="w10_w4a16_fp16_m1_n8192_k8192_g128_sym",
            comparison_kind="latency_directional",
            metric="T_hw_attainable_body_us",
            expected_direction="decrease",
        ),
        InterventionPair(
            pair_id="IP_W10_02_prefill_m128_fp16_vs_w4a16_unpack_crossover",
            witness_id="W10",
            mechanism="At compute-heavy M=128, int32_bit_unpack + scale FMA + cvt co-issue in K-loop makes W4A16 slower than native FP16 MMA",
            baseline_case_id="w10_fp16_dense_m128_n6144_k8192",
            intervention_case_id="w10_w4a16_fp16_m128_n6144_k8192_g128_sym",
            comparison_kind="strategy_crossover",
            metric="T_hw_attainable_body_us",
            expected_direction="increase",
        ),
        InterventionPair(
            pair_id="IP_W10_03_group128_to_group16_scale_overhead",
            witness_id="W10",
            mechanism="Shrinking W4A16 group_size from 128 to 16 increases scale metadata reads 8x and per-group scale FMA (>10% slower)",
            baseline_case_id="w10_w4a16_fp16_m1_n8192_k8192_g128_sym",
            intervention_case_id="w10_w4a16_fp16_m1_n8192_k8192_g16_sym",
            comparison_kind="latency_directional",
            metric="T_hw_attainable_body_us",
            expected_direction="increase",
        ),
        InterventionPair(
            pair_id="IP_W10_04_group128_sym_to_group32_zeropoint",
            witness_id="W10",
            mechanism="Moving from group_size=128 symmetric to group_size=32 asymmetric zero-point adds 4x scales + packed ZP unpack (>50% slower)",
            baseline_case_id="w10_w4a16_fp16_m1_n8192_k8192_g128_sym",
            intervention_case_id="w10_w4a16_fp16_m1_n8192_k8192_g32_zp",
            comparison_kind="latency_directional",
            metric="T_hw_attainable_body_us",
            expected_direction="increase",
        ),
    )
