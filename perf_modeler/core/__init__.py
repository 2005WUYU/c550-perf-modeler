"""核心寻优求解器模块导出。"""

from .atomic_spill_model import (
    evaluate_atomic_duration_us,
    evaluate_register_spill_duration,
)
from .attribution import build_bottleneck_attribution
from .comm_overlap_model import (
    estimate_comm_device_kernel_us,
    estimate_comm_ideal_lb_us,
    estimate_comm_stage_us,
    lookup_comp_comm_stretch,
    synthesize_overlapped_comm,
)
from .compute_model import (
    ComputeDurationResult,
    evaluate_compute_waves_duration,
    resolve_compute_unit_name,
)
from .constraint_pruner import (
    check_constraints_and_occupancy,
    compute_grid_blocks,
    estimate_live_registers_per_thread,
    estimate_shared_mem_bytes,
)
from .cost_estimator import evaluate_strategy_cost
from .engine import PerfModelingPlatform
from .host_device_timeline import (
    HostDeviceKernelEvent,
    HostDeviceTimelineConfig,
    TimelineStepResult,
    simulate_grouped_step_timeline,
    simulate_ordered_stream_timeline,
)
from .memory_model import (
    MemoryDurationResult,
    StageTrafficStats,
    compute_stage_traffic,
    count_swizzled_unique_2d,
    evaluate_memory_subsystem_duration,
)
from .physical_layout import (
    OperandPhysicalView,
    PhysicalTraversalPlan,
    resolve_stage_physical_traversal,
)
from .stage_graph import (
    is_stage_standalone_kernel,
    resolve_atomic_contiguous_width,
    resolve_stage_axes,
)
from .strategy_generator import generate_candidate_strategies
from .tensor_iterator import (
    INT32_MAX_BYTE_OFFSET,
    TensorIteratorOperand,
    TensorIteratorSlice,
    can_use_32bit_indexing,
    coalesce_tensor_iterator_dims,
    split_tensor_iterator_32bit,
)
from .unfused_reference_model import (
    evaluate_unfused_reference,
    select_unfused_reference_dag,
)

__all__ = [
    "ComputeDurationResult",
    "HostDeviceKernelEvent",
    "HostDeviceTimelineConfig",
    "INT32_MAX_BYTE_OFFSET",
    "MemoryDurationResult",
    "OperandPhysicalView",
    "PerfModelingPlatform",
    "PhysicalTraversalPlan",
    "StageTrafficStats",
    "TensorIteratorOperand",
    "TensorIteratorSlice",
    "TimelineStepResult",
    "build_bottleneck_attribution",
    "can_use_32bit_indexing",
    "check_constraints_and_occupancy",
    "coalesce_tensor_iterator_dims",
    "compute_grid_blocks",
    "compute_stage_traffic",
    "count_swizzled_unique_2d",
    "estimate_comm_device_kernel_us",
    "estimate_comm_ideal_lb_us",
    "estimate_comm_stage_us",
    "estimate_live_registers_per_thread",
    "estimate_shared_mem_bytes",
    "evaluate_atomic_duration_us",
    "evaluate_compute_waves_duration",
    "evaluate_memory_subsystem_duration",
    "evaluate_register_spill_duration",
    "evaluate_strategy_cost",
    "evaluate_unfused_reference",
    "generate_candidate_strategies",
    "is_stage_standalone_kernel",
    "lookup_comp_comm_stretch",
    "resolve_atomic_contiguous_width",
    "resolve_compute_unit_name",
    "resolve_stage_axes",
    "resolve_stage_physical_traversal",
    "select_unfused_reference_dag",
    "simulate_grouped_step_timeline",
    "simulate_ordered_stream_timeline",
    "split_tensor_iterator_32bit",
    "synthesize_overlapped_comm",
]
