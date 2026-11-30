"""由算子语义与硬件微探针预测一次调用的设备 kernel 时间线。"""

from dataclasses import asdict, replace
from pathlib import Path
from typing import Sequence, Union

from ..core.constraint_pruner import check_constraints_and_occupancy, derive_stage_occupancy
from ..core.cost_estimator import evaluate_strategy_cost
from ..core.strategy_generator import generate_candidate_strategies
from ..extractor import InputSpec, extract_kernel_spec, parse_dtype
from ..schemas.kernel_schema import AlgorithmicDAG, KernelSpec
from ..schemas.profile_schema import HardwareProfile
from ..schemas.types import ExecutionMode


def _multiply_add(x, scale, bias):
    return x * scale + bias


_OPERATIONS = {
    "add": lambda x, y: x + y,
    "mul": lambda x, y: x * y,
    "sum": lambda x: x.sum(dim=-1),
    "softmax": lambda x: x.softmax(dim=-1),
    "mm": lambda x, weight: x.mm(weight),
    "mul_add": _multiply_add,
    "fused_mul_add": _multiply_add,
}


def predict_operator(
    op: str,
    shapes: Sequence[Sequence[int]],
    dtype: str,
    profile: Union[HardwareProfile, str, Path],
) -> dict:
    """预测指定执行路径。输入仅含连续张量的形状与 dtype，不使用实测派发或耗时。

    predicted_us 为可和 profiler 比较的设备 kernel 时长之和。时间轴以第一
    个 kernel 为零点，同流 kernel 之间放入硬件档案中的流式派发间隔。
    """
    if not isinstance(profile, HardwareProfile):
        profile = HardwareProfile.load_json(str(profile))
    inputs = [InputSpec(tuple(shape), parse_dtype(dtype)) for shape in shapes]
    spec = extract_kernel_spec(
        _OPERATIONS[op], inputs, op_id=op, execution_mode=ExecutionMode.STREAM_AMORTIZED
    )
    dag_id = "fused_kernel" if op == "fused_mul_add" else "unfused_eager"
    dag = next(d for d in spec.candidate_dags if d.dag_id == dag_id)
    output = next(t for t in spec.tensors if t.role == "output")
    return {
        "op": op,
        "input_shapes": [list(t.shape) for t in inputs],
        "input_footprint_bytes": [int(t.logical_bytes) for t in spec.tensors if t.role == "input"],
        "output_shape": list(output.shape),
        "output_footprint_bytes": int(output.logical_bytes),
        "dtype": output.dtype.value,
        "profile_id": profile.profile_id,
        **predict_dispatch(spec, dag, profile),
    }


def predict_dispatch(spec: KernelSpec, dag: AlgorithmicDAG, profile: HardwareProfile) -> dict:
    """Evaluate one physical launch per stage of a computation DAG on a single stream."""
    spec = replace(spec, candidate_dags=[dag])

    # Each stage of the selected graph is one physical launch. Using the
    # standalone-primitive cost here includes the core's device-body latency.
    best = None
    for strategy in generate_candidate_strategies(spec):
        valid, _, _, occupancy = check_constraints_and_occupancy(spec, dag, strategy, profile)
        if not valid:
            continue
        total_us, _, stages = evaluate_strategy_cost(
            spec, dag, strategy, occupancy, profile, force_unfused_stages=True
        )
        if best is None or total_us < best[0]:
            best = (total_us, strategy, occupancy, stages)
    if best is None:
        raise ValueError(f"No modeled implementation for {spec.config_id}")
    _, strategy, occupancy, stages = best

    events = []
    start_us = 0.0
    body_sum = 0.0
    for node, stage in zip(dag.stages, stages):
        # split_k=1 on these extracted graphs, with one launch per stage.
        body_us = round(stage.stage_total_us - stage.launch_sync_us, 3)
        if events:
            start_us += stage.launch_sync_us
        stage_occ = derive_stage_occupancy(dag, node, strategy, occupancy, profile,
                                           force_unfused_stages=True, spec=spec)
        resource_service = {
            "memory": stage.mem_net_us,
            "compute": stage.comp_net_us,
            "pipe_fill_drain": stage.pipe_fill_drain_us,
            "register_spill": stage.spill_penalty_us,
        }
        events.append({
            "name": node.name,
            "start_us": round(start_us, 3),
            "duration_us": body_us,
            "details": {
                "estimated_hbm_bytes": stage.hbm_bytes,
                "estimated_l2_only_bytes": stage.l2_bytes,
                "estimated_smem_bytes": stage.smem_bytes,
                "estimated_logical_flops": stage.logical_flops,
                "estimated_work_by_unit": stage.work_by_unit,
                **({"pointwise_issue": stage.pointwise_issue} if stage.pointwise_issue else {}),
                "estimated_flops_per_hbm_byte": stage.arithmetic_intensity_flop_per_byte,
                "resource_service_us": resource_service,
                "dominant_compute_unit": stage.dominant_compute_unit,
                "largest_service_term": max(resource_service, key=resource_service.get),
                "grid_blocks": stage_occ.grid_blocks,
                "block_threads": strategy.block_threads,
                "active_cu_count": stage_occ.active_cu_count,
            },
        })
        body_sum += body_us
        start_us += body_us

    return {
        "policy": "lowest predicted cost among the selected dispatch graph's candidates",
        "strategy": asdict(strategy),
        "predicted_us": round(body_sum, 3),
        "timeline_span_us": round(start_us, 3),
        "events": events,
    }
