"""Score the catalog against the same execution mode as the reference sample."""
import dataclasses
from ..schemas.types import ExecutionMode


def prediction(platform, spec, mode):
    execution = ExecutionMode.STANDALONE_GRAPH if mode == "graph" else ExecutionMode.STANDALONE_EVENT
    report = platform.evaluate_kernel(dataclasses.replace(spec, execution_mode=execution))
    best = report.optimal_strategy
    return {"predicted_optimal_us": report.optimal_latency_us,
            "predicted_unfused_ref_us": report.unfused_reference_latency_us or report.optimal_latency_us,
            "naive_lower_bound_us": best.naive_lower_bound_us,
            "primary_bottleneck": best.attribution.primary_bottleneck.value,
            "secondary_bottleneck": best.attribution.secondary_bottleneck.value if best.attribution.secondary_bottleneck else None,
            "optimal_strategy": best.strategy.short_summary(),
            "cu_occupancy_pct": best.attribution.cu_occupancy_pct,
            "live_regs": best.occupancy.live_registers_per_thread,
            "spill_bytes": best.occupancy.spill_bytes_per_thread, "smem_bytes": best.occupancy.shared_mem_bytes_per_block,
            "limiting_resource": best.occupancy.limiting_resource, "best_per_dag_us": report.best_per_dag_comparison}

