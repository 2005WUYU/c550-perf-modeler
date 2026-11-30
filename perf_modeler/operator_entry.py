"""Evaluate a symbolic PyTorch operator from a function, tensor signatures, and precision."""

from dataclasses import asdict, replace
from math import prod
from pathlib import Path

from .core.engine import PerfModelingPlatform
from .core.cost_estimator import evaluate_strategy_cost
from .core.materialized_launches import local_resources
from .core.stage_graph import is_stage_standalone_kernel
from .extractor import InputSpec, extract_kernel_spec, parse_dtype
from .extractor.source_reader import read_tensor_function
from .schemas.profile_schema import HardwareProfile
from .schemas.types import DType, ExecutionMode, StageKind


def _peak_compute_reference(stages, profile):
    """Work / burst throughput for each unit, allowing complete overlap across units."""
    work = {}
    for stage in stages:
        for name, count in stage.work_by_unit.items():
            work[name] = work.get(name, 0.0) + count
    per_unit = {
        name: {"work": count, "peak_tops": unit.peak_rate_tops_burst,
               "time_us": count / (unit.peak_rate_tops_burst * 1e6)}
        for name, count in work.items()
        if (unit := profile.compute.units.get(name)) and unit.peak_rate_tops_burst > 0 and count > 0
    }
    return {"time_us": max((row["time_us"] for row in per_unit.values()), default=None),
            "by_unit": per_unit,
            "scope": "当前指令映射的计算资源参考。按设备档案的突发峰值，各单元完全重叠；未计入访存、依赖与派发。"}

def _check_outputs(expected, inferred):
    if expected is None:
        return
    if isinstance(expected, dict) and "shape" not in expected and expected.get("kind") != "python_scalar":
        names = [t["name"] for t in inferred]
        if set(expected) != set(names):
            raise ValueError(f"声明的输出 {list(expected)} 与返回的输出 {names} 不同")
        expected = [expected[name] for name in names]
    if isinstance(expected, (dict, InputSpec, bool, int, float)) or hasattr(expected, "shape"):
        expected = [expected]
    if len(expected) != len(inferred):
        raise ValueError(f"声明了 {len(expected)} 个输出，函数返回 {len(inferred)} 个")
    for i, (contract, output) in enumerate(zip(expected, inferred)):
        if output.get("kind") == "python_scalar":
            py_type = contract.get("type") if isinstance(contract, dict) and contract.get("kind") == "python_scalar" else type(contract).__name__
            if py_type != output["type"]:
                raise ValueError(f"输出 {i} 是 Python {output['type']} 标量")
            continue
        if isinstance(contract, dict):
            shape, dtype = contract["shape"], contract["dtype"]
        else:
            shape, dtype = contract.shape, contract.dtype
        if list(shape) != output["shape"] or parse_dtype(dtype).value != output["dtype"]:
            raise ValueError(f"输出 {i} 声明为 {list(shape)} {dtype}，推导结果为 {output['shape']} {output['dtype']}")


def _apply_precision(contract, precision):
    tolerances = {}
    for name, value in (precision or {}).items():
        if name in {"min_mul_dtype", "min_acc_dtype"}:
            declared, inferred = parse_dtype(value), getattr(contract, name)
            if declared.is_floating != inferred.is_floating:
                raise ValueError(f"{name}={value} 与算子推导的 {inferred.value} 运算类别不同")
            if {declared, inferred} == {DType.BF16, DType.FP16}:
                effective = DType.FP32
            else:
                effective = max((inferred, declared), key=lambda dt: dt.precision_rank)
            setattr(contract, name, effective)
        elif name in {"require_exact_trig", "require_bitwise_determinism"} and isinstance(value, bool):
            setattr(contract, name, value)
        elif name == "dot_roundoff" and isinstance(value, dict):
            continue
        elif name in {"rtol", "atol"} and isinstance(value, (int, float)) and value >= 0:
            tolerances[name] = value
        else:
            raise ValueError(f"未识别的精度条件 {name}={value!r}")
    return tolerances


def _declared_gather_world(spec, outputs):
    """Resolve get_world_size() when a direct gather's declared output fixes its extent."""
    groups = spec.tags["communication_groups"]
    if (outputs is None or not spec.tags["queried_default_group"] or len(groups) != 1
            or spec.tags["traced_ops"] != 1 or groups[0]["primitive"] != "allgather"
            or groups[0]["world_size_source"].startswith("dist.new_group")):
        return None
    if isinstance(outputs, dict) and "shape" not in outputs:
        outputs = list(outputs.values())
    if isinstance(outputs, (tuple, list)):
        if len(outputs) != 1:
            return None
        outputs = outputs[0]
    expected_shape = outputs["shape"] if isinstance(outputs, dict) else outputs.shape
    inferred = spec.tags["output_contracts"][0]
    single_rank_elements = groups[0]["per_rank_bytes"] / parse_dtype(inferred["dtype"]).bytes_exact
    if not single_rank_elements or prod(inferred["shape"]) != single_rank_elements * groups[0]["world_size"]:
        return None
    world, remainder = divmod(prod(expected_shape), int(single_rank_elements))
    return world if world > 0 and remainder == 0 else None


def _kernel_body(dag, best, profile):
    # Only independent compute launches have an unambiguous body/dispatch split.
    one_dispatch = round(profile.quota.launch_overhead_device_us, 3)
    stages = best.stage_breakdowns
    if stages and all("routed_device_body_us" in (stage.implementation_math_service or {}) for stage in stages):
        return sum(stage.implementation_math_service["routed_device_body_us"] for stage in stages), "按专家打包或分组投影所选实现的设备核体之和"
    single_split = all(best.strategy.for_stage(s.stage_id).split_k == 1 for s in stages)
    if all(node.comm_primitive in ("allreduce", "allgather") for node in dag.stages):
        return round(sum(stage.comm_net_us for stage in stages), 3), "集合通信设备核服务时间之和，跨 rank 到达偏差取决于上游执行"
    if stages and all(stage.comm_protocol == "graph_replay" for stage in stages):
        return round(sum(stage.comm_net_us for stage in stages),3), "图重放中 DMA 设备活动的累计时长"
    if all(node.comm_primitive == "d2d" for node in dag.stages):
        return round(sum(stage.comm_net_us for stage in stages), 3), "同一流直接提交的连续 D2D 设备活动累计"
    if (single_split and len(stages) == len(dag.stages)
            and all(node.repeat_count == 1 and is_stage_standalone_kernel(dag, node, best.strategy)
                    for node in dag.stages)
            and all(stage.launch_sync_us == one_dispatch for stage in stages)):
        body = sum(stage.stage_total_us - stage.launch_sync_us for stage in stages)
        return round(body, 3), "独立计算内核的模型时长之和，已逐核扣除流式设备派发"
    if (not single_split and len(stages) == 1 and len(dag.stages) == 1
            and dag.stages[0].repeat_count == 1 and not dag.stages[0].comm_primitive
            and stages[0].device_kernel_launches == 2
            and abs(stages[0].launch_sync_us - 2.0 * one_dispatch) <= 0.002):
        return round(best.predicted_latency_us - 2.0 * one_dispatch, 3), "二阶段确定性切分归约（两核设备体之和，已扣除两次流式设备派发）"
    # A fused compute kernel has one external dispatch. Its internal barriers
    # remain in the device body, even when stage accounting calls them sync.
    if (single_split and len(stages) > 1 and stages[0].device_kernel_launches == 1
            and all(stage.device_kernel_launches == 0 for stage in stages[1:])
            and all(node.repeat_count == 1 and not node.comm_primitive for node in dag.stages)
            and abs(sum(stage.stage_total_us for stage in stages) - best.predicted_latency_us) <= 0.001 * len(stages)):
        return round(best.predicted_latency_us - one_dispatch, 3), "单个融合核体，保留阶段间同步，扣除一次流式设备派发"
    # Serial graphs may mix compute launches, on-chip epilogues and D2D engines.
    # A communication stage prices its own dispatch separately from the device work.
    nodes = {node.stage_id: node for node in dag.stages}
    if (single_split and all(node.repeat_count == 1 for node in dag.stages)
            and abs(sum(stage.stage_total_us for stage in stages) - best.predicted_latency_us) <= .001 * len(stages)):
        external = 0.0
        for stage in stages:
            node = nodes[stage.stage_id]
            if node.comm_primitive in ("d2d", "h2d", "d2h", "h2d_pageable", "d2h_pageable", "allreduce", "allgather"):
                if abs(stage.stage_total_us - (stage.comm_net_us + stage.launch_sync_us)) > .002:
                    break
                external += stage.launch_sync_us
            elif (node.comm_primitive or stage.device_kernel_launches is None
                    or stage.launch_sync_us + .001 < stage.device_kernel_launches * one_dispatch):
                break
            else:
                external += stage.device_kernel_launches * one_dispatch
        else:
            return round(best.predicted_latency_us - external, 3), "串行设备活动累计，保留核内同步与传输服务，仅扣除各阶段的外部派发"
    return None, "候选包含多次派发、核内阶段或重叠资源，当前分解无法单列核体时长"


def _eager_reference(evaluation, profile):
    """Expose the framework reference independently of the optimizer's selected plan."""
    stages = evaluation.stage_breakdowns
    dispatch = round(profile.quota.launch_overhead_device_us, 3)
    independent = bool(stages) and all(
        stage.launch_sync_us == dispatch and not stage.comm_net_us for stage in stages
    )
    serial_sum = sum(stage.stage_total_us for stage in stages)
    independent &= abs(serial_sum - evaluation.predicted_latency_us) <= 0.001 * len(stages) + 1e-9
    body_us = sum(stage.stage_total_us - stage.launch_sync_us for stage in stages) if independent else None
    dimension_costs = [s.framework_dispatch for s in stages if s.framework_dispatch and
                       "stage_dimension_read_us" in s.framework_dispatch]
    dimension_scenarios = {}
    if dimension_costs:
        charge = sum(item["stage_dimension_read_us"] for item in dimension_costs)
        dimension_scenarios = {"launch_dimension_scenarios": {
            "calibration_device_uuid": dimension_costs[0]["calibration_device_uuid"],
            "calibration_sha256": dimension_costs[0]["dimension_probe_sha256"],
            "device_body_without_dimension_increment_us": round(body_us-charge,3) if independent else None,
            "device_body_with_calibrated_dimension_increment_us": round(body_us,3) if independent else None,
            "total_dimension_increment_us": round(charge,3),
            "scope": "默认 eager 时间采用注明设备的发射维度读取微探针。另一场景显示相同派发几何下完全掩盖这项增量的时间。"
        }}
    return {
        **dimension_scenarios,
        "path": "unfused_framework_reference",
        "predicted_us": evaluation.predicted_latency_us,
        "device_body_us": round(body_us, 3) if body_us is not None else None,
        "stages": [asdict(stage) for stage in stages],
    }


def evaluate_function(fn, inputs, *, outputs=None, precision=None, deployment=None, profile=None,
                      include_kernel_spec=False):
    """Evaluate a Python callable on live tensors or shape/dtype declarations."""
    if isinstance(inputs, InputSpec) or hasattr(inputs, "shape") or (isinstance(inputs, dict) and "shape" in inputs
                                                                    and not isinstance(inputs["shape"], dict)):
        inputs = [inputs]
    if profile is None:
        default_path = Path(__file__).resolve().parents[1] / "profiles/c550_operator_profile.json"
        profile = HardwareProfile.load_json(str(default_path))
    spec = extract_kernel_spec(
        fn, inputs, execution_mode=ExecutionMode.STREAM_AMORTIZED,
        deployment=deployment, default_world_size=profile.interconnect.ranks_per_node,declared_outputs=outputs,
        wave_size=profile.quota.wave_size,
    )
    # Input buffer extents determine AllGather. A default group query inside a
    # destination allocation can instead be resolved from the caller's output contract.
    if not (deployment or {}).get("world_size"):
        world = _declared_gather_world(spec, outputs)
        if world is not None:
            spec = extract_kernel_spec(fn, inputs, execution_mode=ExecutionMode.STREAM_AMORTIZED,
                                       default_world_size=world, wave_size=profile.quota.wave_size,
                                       default_group_source="declared AllGather output/input extent")
    result_outputs = spec.tags["output_contracts"]
    _check_outputs(outputs, result_outputs)
    tolerances = _apply_precision(spec.numerical_contract, precision)
    from .core.roundoff import admission, bind_precision
    bind_precision(spec, precision, tolerances, profile)
    if spec.tags.get("routed_experts") and spec.tags.get("dot_roundoff"):
        from .core.routed_fma import bind_routed_precision
        bind_routed_precision(spec)
    result = {
        "function": fn.__name__,
        "measurement": "static_prediction",
        "profile_id": profile.profile_id,
        "timing_scope": "同流摊销时间，含模型的设备派发开销，单位 µs",
        "inputs": spec.tags["input_contracts"],
        "outputs": result_outputs,
        "precision": asdict(spec.numerical_contract),
        "validation_tolerances": tolerances,
        "numerical_validation": "pending_device_comparison",
        "primitive_contracts": spec.tags["primitive_contracts"],
        "communication_groups": spec.tags.get("communication_groups", []),
        "rounding_scope": "候选实现按源函数的每个 PyTorch 原语输出 dtype 舍入。独立乘法与加法各自舍入。",
        "rewritten_subgraphs": {},
    }
    if "dot_roundoff" in spec.tags:
        result["roundoff_contract"] = spec.tags["dot_roundoff"]
    if include_kernel_spec:
        result["kernel_spec"] = spec.to_dict()
    if "routed_experts" in spec.tags:
        from .core.routed_expert_service import routed_report
        return routed_report(profile, spec, result)
    if spec.candidate_dags and any(p["op"] == "cumsum" for p in result["primitive_contracts"]):
        from .core.prefix_scan import public_scan_report
        scan = public_scan_report(profile, spec, result)
        if scan is not None:
            return scan
    if "paged_kv" in spec.tags:
        result["paged_kv"] = spec.tags["paged_kv"]
    if spec.tags.get("host_scalar_reads"):
        from .core.host_scalar import scalar_report
        scalar = scalar_report(profile, spec, result)
        reads = scalar["host_scalar_reads"]
        if len(result["primitive_contracts"]) == len(reads) == 1 or any(r["device_activity_us"] is None for r in reads):
            return scalar
        result.update(host_scalar_reads=reads,
                      timing_scope="同流设备阶段含计算与标量 DMA。主机同步返回取决于流的前置工作和主机调度。")
    if ragged := spec.tags.get("ragged_grouped_mm"):
        from .extractor.grouped_mm import independently_priced_groups
        from .core.grouped_matrix import grouped_matrix_work
        for group in ragged:
            if group["mode"] == "jagged_m" and group["group_lengths"] is not None:
                _, n, k = group["group_mnk"]
                group["resource_ledger"] = grouped_matrix_work(
                    group["group_lengths"], n, k, DType(group["input_dtype"]), profile)
        diagnostics = [x for m in ragged if (x := independently_priced_groups(m, evaluate_source, precision, profile)) is not None]
        return {**result, "prediction_status":"conditional_grouped_work", "grouped_work":ragged,
                "independent_group_diagnostics":diagnostics,
                "optimal_us":None, "predicted_us":None, "device_body_us":None, "reference_us":None,
                "body_scope":"逐组元数据与逻辑工作量；设备总耗时需要按组调度和尾块模型",
                "candidate_graphs":{}, "selected":None}
    if spec.tags["view_only"] or spec.tags.get("empty_selection"):
        empty = spec.tags.get("empty_selection")
        path = "empty_selection" if empty else "allocation" if spec.tags.get("allocation_only") else "view"
        scope={"view":"纯张量视图","allocation":"分配未初始化的输出，设备核体为零，分配器延时另计",
               "empty_selection":"空选择结果无需设备核"}[path]
        return {
            **result, "optimal_us": 0.0, "predicted_us": 0.0, "device_body_us": 0.0,
            "search": {"objective": "minimum_same_stream_latency", "evaluated_candidates": 0,
                       "selected_ideal_resource_us": 0.0},
            "body_scope":scope, "reference_us": 0.0, "candidate_graphs": {},
            "eager_reference": {"path": path, "predicted_us": 0.0, "device_body_us": 0.0, "stages": []},
            "selected": {"dag": path, "strategy": {}, "occupancy": {}, "stages": []},
        }

    platform = PerfModelingPlatform(profile, price_independent_launches=True)
    from .core.roundoff import NoCertifiedStrategy
    try:
        report = platform.evaluate_kernel(spec)
    except NoCertifiedStrategy as exc:
        return {**result, "prediction_status":"no_certified_strategy", "numerical_validation":"no_certified_candidate", "device_body_us":None,
                "optimal_us":None, "predicted_us":None, "selected":None, "candidate_graphs":{},
                "numerical_admission":{"status":"no_certified_strategy","reasons":exc.reasons,"candidates":exc.candidates}}
    for candidate in spec.candidate_dags:
        if candidate.rewrite_note and candidate.dag_id in report.best_per_dag_comparison:
            result["rewritten_subgraphs"][candidate.dag_id] = {
                "predicted_us": report.best_per_dag_comparison[candidate.dag_id],
                "comparison_needed": candidate.rewrite_note,
            }
    if report.optimal_strategy.strategy.dag_id in result["rewritten_subgraphs"]:
        complete_graphs = [candidate for candidate in spec.candidate_dags if not candidate.rewrite_note]
        report = platform.evaluate_kernel(replace(spec, candidate_dags=complete_graphs))
    best = report.optimal_strategy
    dag = next(d for d in spec.candidate_dags if d.dag_id == best.strategy.dag_id)
    if tolerances:
        result["numerical_admission"] = admission(spec, dag, best.strategy, profile)
        if report.numerical_candidates:
            result["numerical_admission"]["candidates"] = report.numerical_candidates
    if report.best_matrix_arithmetic:
        graphs = {candidate.dag_id:candidate for candidate in spec.candidate_dags}
        result["matrix_arithmetic_candidates"] = {
            mode: {"device_body_us": _kernel_body(graphs[entry.strategy.dag_id],entry,profile)[0],
                   "strategy": asdict(entry.strategy),
                   "arithmetic_service": next((s.matrix_loop.get("arithmetic_schedule") for s in entry.stage_breakdowns
                                              if s.matrix_loop),None)}
            for mode,entry in report.best_matrix_arithmetic.items()
        }
    body_us, body_scope = _kernel_body(dag, best, profile)
    if "paged_kv" in result:
        from .core.attention_work import attention_work, simt_decode_service
        from .core.compute_model import resolve_compute_unit_name
        from .core.constraint_pruner import check_constraints_and_occupancy
        routes = {}
        for candidate in spec.candidate_dags:
            name = candidate.dag_id
            if name not in ("packed_paged_online", "paged_online_attention", "paged_online_simt") or name not in report.best_per_dag_points:
                continue
            point = report.best_per_dag_points[name]
            unit = profile.compute.units.get(resolve_compute_unit_name("mma_auto", point))
            atom = unit.mma_tile_mnk if unit is not None and candidate.stages[0].kind == StageKind.MMA_LOOP else None
            ledger = attention_work(result["paged_kv"], candidate.stages[0].active_axes, point.tile_dict(), atom)
            if name == "paged_online_simt" and result["paged_kv"].get("candidate") == "packed_paged_online":
                _, _, _, occupancy = check_constraints_and_occupancy(spec,candidate,point,profile)
                service = simt_decode_service(profile,result["paged_kv"],ledger,point.tile_dict(),candidate.stages[0],
                                              point,occupancy,spec.tensor_map())
                if service:
                    ledger["direct_simt_service"] = service
            if name == "packed_paged_online":
                _, _, _, occupancy = check_constraints_and_occupancy(spec,candidate,point,profile)
                _, _, stages = evaluate_strategy_cost(spec,candidate,point,occupancy,profile,
                                                      independent_hardware_launches=True)
                direct = (stages[0].matrix_loop or {}).get("attention_issue", {}).get("direct_operand_issue")
                if direct:
                    ledger["direct_operand_issue"] = direct
            routes[name] = {"stream_us":report.best_per_dag_comparison[name], "strategy":asdict(point), "issued":ledger}
        result["paged_kv"]["routes"] = routes
        if dag.dag_id in routes:
            result["paged_kv"]["selected_issue"] = routes[dag.dag_id]["issued"]
    if any(node.kind == StageKind.MMA_LOOP for node in dag.stages):
        reuse_cases = {}
        independent = all(is_stage_standalone_kernel(dag, st, best.strategy) for st in dag.stages)
        for reuse in ("retained", "refetched"):
            condition = replace(spec, tags={**spec.tags, "matrix_panel_reuse": reuse})
            total, _, stages = evaluate_strategy_cost(condition, dag, best.strategy, best.occupancy, profile,
                                                     independent_hardware_launches=independent)
            reuse_cases[reuse] = {"same_stream_us": total, "hbm_bytes": sum(s.hbm_bytes for s in stages)}
        result["matrix_candidate"] = {
            "implementation": "analytical_tile_candidate",
            "framework_default_dispatch": None,
            "panel_phase_assumption": "independent progress through K for CTAs reading the same weight panel",
            "weight_panel_reuse_scenarios": reuse_cases,
        }
    strategy, occupancy = asdict(best.strategy), asdict(best.occupancy)
    launch_allocations = []
    if best.strategy.launch_strategies:
        _, _, _, resources = local_resources(spec, dag, best.strategy, profile)
        for members, local in best.strategy.launch_strategies:
            launch_allocations.append({"stages": members, "strategy": asdict(local),
                                       "occupancy": asdict(resources[members[0]])})
    stage_primitives = {node.stage_id: list(node.primitive_ids) for node in dag.stages}
    collective_only = all(node.comm_primitive in ("allreduce", "allgather") for node in dag.stages)
    if collective_only:
        strategy = {key: strategy[key] for key in ("comm_order_policy", "comm_pipeline_chunks")}
        occupancy = {}
    return {
        **result,
        "optimal_us": report.optimal_latency_us,
        "predicted_us": report.optimal_latency_us,
        "search": {"objective": "minimum_same_stream_latency",
                   "evaluated_candidates": report.valid_candidates_evaluated,
                   "best_latency_by_parameter_scope_us": report.launch_search_us,
                   "peak_compute_reference": _peak_compute_reference(best.stage_breakdowns, profile),
                   "selected_ideal_resource_us": best.naive_lower_bound_us},
        "device_body_us": body_us,
        "body_scope": body_scope,
        "reference_us": report.unfused_reference_latency_us,
        "eager_reference": _eager_reference(report.unfused_reference_eval, profile),
        "selected": {
            "dag": dag.dag_id, "dag_name": dag.name,
            "strategy": strategy, "occupancy": occupancy, "launches": launch_allocations,
            "occupancy_scope": ("launch with greatest shared allocation, then register count"
                                if launch_allocations else "selected plan"),
            "stages": [{**asdict(stage), "primitive_ids": stage_primitives.get(stage.stage_id, [])}
                       for stage in best.stage_breakdowns],
            "input_dependencies": _input_dependencies(dag, result["primitive_contracts"]),
            "bottleneck": best.attribution.primary_bottleneck.value,
        },
        "candidate_graphs": {name: duration for name, duration in report.best_per_dag_comparison.items()
                             if name not in result["rewritten_subgraphs"]},
    }


def _input_dependencies(dag, primitives):
    """Retain the true primitive and argument at both ends of a merged-stage dependency."""
    owners = {primitive: stage.stage_id for stage in dag.stages for primitive in stage.primitive_ids}
    return [{"from_primitive": src, "to_primitive": consumer["id"], "input_slot": slot,
             "from_stage": owners[src], "to_stage": owners[consumer["id"]]}
            for consumer in primitives if consumer["id"] in owners
            for slot, src in enumerate(consumer["input_producers"]) if src in owners]


def evaluate_source(code, inputs, *, fn_name=None, outputs=None, precision=None, deployment=None, profile=None,
                    include_kernel_spec=False):
    """Interpret source as tensor expressions and evaluate the graph through evaluate_function."""
    return evaluate_function(
        read_tensor_function(code, fn_name), inputs, outputs=outputs, precision=precision,
        deployment=deployment, profile=profile, include_kernel_spec=include_kernel_spec,
    )
