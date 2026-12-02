"""条件 2：多硬件子系统非线性并发耦合耗时合成协调器 (Stage & DAG Cost Orchestrator)。

模块化子系统架构：
- memory_model.py       : 多级存储流量分解、8 MiB L2 二维复用距离与 Little's Law 有效带宽计算；
- compute_model.py      : 指令展开、硬件分块填充、驻留波次量化、异构共发射与块级屏障临界路径合成；
- atomic_spill_model.py : 全局/片上原子冲突排队模型与局部内存栈溢出惩罚模型；
- comm_overlap_model.py : 机内 MetaXLink / 跨机 RoCE 通信耗时与多流并发相互拉伸合成；
- cost_estimator.py     : 平滑 l_p 范数合成、流水首尾排空、同步偏斜、核启动口径与未融合参考基线评估。
"""

import math
from bisect import bisect_left
from dataclasses import asdict, replace
from typing import Dict, List, Tuple

from ..calibration.math_library import implementation_math_service
from .matrix_inputs import bind_materialized_matrix_inputs
from .pull_pointwise_service import pull_pointwise_service
from .shared_dot import panel_service as shared_dot_panel_service
from .materialized_launches import local_resources, price_serial_launches, serial_compute_groups
from ..schemas.kernel_schema import (
    AlgorithmicDAG,
    KernelSpec,
    OccupancyMetrics,
    StageBreakdown,
    StageNode,
    StrategyPoint,
)
from ..schemas.profile_schema import HardwareProfile
from ..schemas.types import (
    AxisRole,
    CommOrderPolicy,
    DType,
    ExecutionMode,
    MovementEngine,
    PowerStateMode,
    ReductionPolicy,
    ResidencePolicy,
    StageKind,
    WaitPolicy,
)
from .atomic_spill_model import (
    evaluate_atomic_duration_us,
    evaluate_register_spill_duration,
)
from .comm_overlap_model import (
    calibrated_mccl_protocol,
    estimate_comm_ideal_lb_us,
    estimate_comm_stage_us,
    synthesize_overlapped_comm,
)
from .compute_model import (
    evaluate_compute_waves_duration,
    resolve_compute_unit_name,
)
from .constraint_pruner import derive_stage_occupancy
from .memory_model import (
    compute_stage_traffic,
    evaluate_memory_subsystem_duration,
)
from .prefix_scan import scan_schedules, scan_stage_cost
from .specialized_stage_services import (
    apply_attention_stage_service,
    apply_specialized_dag_service,
)
from .mapped_row_service import (cooperative_row_service, fused_row_program, register_stream_program,
                                 row_epilogue_service, settle_register_stream)
from .row_gather import row_operands, row_lookup_service
from .linear_pointwise import pointwise_memory_issue
from .indexed_store_issue import indexed_store_issue
from .stage_graph import (
    is_stage_standalone_kernel,
    resolve_atomic_contiguous_width,
    resolve_stage_axes,
)

# 保持对 attribution.py 及外部调用方的向后兼容导出
_resolve_compute_unit_name = resolve_compute_unit_name


def _compute_effective_lp_and_pipe_fill(
    *,
    profile: HardwareProfile,
    strategy: StrategyPoint,
    dominant_unit: str,
    num_k_tiles: int,
    is_single_buf_smem_loop: bool,
    co_resident_blocks: int,
    t_mem_net_us: float,
    t_comp_net_us: float,
    t_unhidden_barrier_us: float,
) -> Tuple[float, float]:
    """根据软件流水级数、记分牌等待策略与共驻块掩盖度计算等效范数指数 p_eff 与流水排空开销。"""
    comp_p = profile.compute
    base_p = comp_p.roofline_lp_exponent
    t_pipe_fill_us = 0.0

    if strategy.pipeline_stages >= 2 and num_k_tiles > 1:
        if strategy.wait_policy == WaitPolicy.DEFERRED:
            if dominant_unit.startswith("mma") and strategy.movement_engine == MovementEngine.BSM_DIRECT:
                eta_mma_ld = max(0.5, min(0.96, comp_p.co_issue_eta_same_wave.get("mma__global_load", 0.911)))
                p_eff = math.log(2.0) / math.log(2.0 - eta_mma_ld)
            else:
                p_eff = base_p * 1.15
            t_pipe_fill_us = (min(t_mem_net_us, t_comp_net_us) / num_k_tiles) * 0.85
        else:
            p_eff = base_p * 0.62
    elif is_single_buf_smem_loop:
        overlap_progress = min(1.0, (co_resident_blocks - 1.0) / 3.0)
        p_eff = 2.4 + (base_p - 2.4) * overlap_progress
        t_pipe_fill_us = t_unhidden_barrier_us
    else:
        p_eff = base_p

    return max(1.6, p_eff), t_pipe_fill_us


def _compute_kernel_launch_overhead_us(
    *,
    spec: KernelSpec,
    profile: HardwareProfile,
    occ: OccupancyMetrics,
    is_new_kernel: bool,
    kernel_launches_count: int,
    token_chunk_mult: int,
    extra_stage_launches: int = 0,
    force_unfused_stages: bool = False,
) -> float:
    """根据核函数启动模式口径（独立 Event / 独立冷 Graph / 流式异步 / 大图摊销）计算启动与跨阶段同步开销。"""
    q = profile.quota
    if spec.execution_mode in {ExecutionMode.GRAPH_REPLAY, ExecutionMode.STANDALONE_GRAPH}:
        sub_kernel_gap = q.launch_overhead_graph_us
    elif spec.execution_mode == ExecutionMode.STANDALONE_EVENT and force_unfused_stages:
        sub_kernel_gap = q.launch_overhead_host_us + q.launch_overhead_device_us
    else:
        sub_kernel_gap = q.launch_overhead_device_us

    if is_new_kernel:
        if kernel_launches_count == 1:
            if spec.execution_mode == ExecutionMode.STANDALONE_EVENT:
                launch_us = q.standalone_event_envelope_us
            elif spec.execution_mode == ExecutionMode.STANDALONE_GRAPH:
                launch_us = q.standalone_event_envelope_us + 2.0 * q.launch_overhead_host_us + q.launch_overhead_graph_us
            elif spec.execution_mode == ExecutionMode.GRAPH_REPLAY:
                launch_us = q.launch_overhead_graph_us
            else:
                launch_us = q.launch_overhead_device_us
        else:
            launch_us = sub_kernel_gap
        if token_chunk_mult > 1:
            launch_us += (token_chunk_mult - 1) * q.launch_overhead_device_us
        if extra_stage_launches > 0:
            launch_us += extra_stage_launches * sub_kernel_gap
        return launch_us

    return 0.15 * occ.residency_waves_on_busiest_cu


def _empty_grid_floor(profile, block, grid):
    table = (profile.supplement or {}).get("empty_grid_service", {})
    points = table.get("by_block_threads", {}).get(str(block), ())
    i = bisect_left(points, [grid])
    if i < len(points) and points[i][0] == grid:
        return points[i][1], [points[i]]
    if points and i == len(points):
        # The full grid contains at least the measured endpoint's CTA population.
        # Retain its empirical service floor without extrapolating a time slope.
        return points[-1][1], [points[-1]]
    if not 0 < i < len(points):
        return 0.0, []
    (lo, left), (hi, right) = points[i - 1 : i + 1]
    value = left + (right - left) * (grid - lo) / (hi - lo)
    return value, points[i - 1 : i + 1]


def apply_native_activity_envelopes(stages, times, strategy, profile, inclusive, launch_occupancy, occupancy,
                                    *, add_entry_exit=True, framework_grids=None):
    """Account for entry/exit once and overlap complete empty-grid service with the compute body."""
    groups = []
    current = None
    for stage in stages:
        # DMA/collectives carry no compute launch count. A multi-launch schedule
        # needs each grid's geometry before a per-launch observation can apply.
        if stage.device_kernel_launches != 0:
            current = None
            if stage.device_kernel_launches == 1 and not stage.comm_protocol and not stage.prefix_scan:
                current = [stage]
                groups.append(current)
        elif current is not None:
            current.append(stage)

    for group in groups:
        # Register and shared-memory stages belong to their owner. A row
        # reduction can report the inclusive whole-kernel cost on its last stage.
        owner = group[0]
        block = strategy.for_stage(owner.stage_id).block_threads
        if framework_grids and owner.stage_id in framework_grids:
            block, grid = framework_grids[owner.stage_id]
        elif owner.stage_id in launch_occupancy:
            grid = launch_occupancy[owner.stage_id].grid_blocks
        elif len(group) == 1:
            grid = owner.grid_blocks
        elif len(group) == len(stages):
            grid = occupancy.grid_blocks
        else:
            grids = {stage.grid_blocks for stage in group}
            if len(grids) != 1:
                continue  # This mixed schedule has no common physical grid yet.
            grid = owner.grid_blocks
        if not grid:
            continue
        includes_entry_exit = any(s.stage_id in inclusive or any(
            details and ("empty_activity_observation" in details or "empty_kernel_body_us" in details
                         or "primitive_activity_us" in details)
            for details in (s.wave_reduction, s.pointwise_memory_issue, s.row_lookup)
        ) for s in group)
        charge = 0.0
        if add_entry_exit and not includes_entry_exit:
            observation = profile.native_activity_envelope(block, grid)
            charge = observation["estimate_us"]
            if charge:
                owner.native_activity_envelope = observation

        floor, observations = _empty_grid_floor(profile, block, grid)
        if floor:
            # Only the owner's external launch is outside the device interval.
            # A fused child's barriers and existing entry/exit service are inside it.
            body = sum(times[s.stage_id] for s in group) - owner.launch_sync_us + charge
            if floor > body:
                increment = floor - body
                owner.native_activity_envelope = {
                    **(owner.native_activity_envelope or {}),
                    "empty_grid_service_floor_us": floor, "additional_grid_service_us": increment,
                    "block_threads": block, "grid_ctas": grid, "grid_observations": observations,
                    "grid_probe_scope": ("larger_than_measured_endpoint" if grid > observations[-1][0]
                                         else "measured_geometry" if len(observations)==1 else "interpolated_geometry"),
                }
                charge += increment
        if charge:
            owner.stage_total_us = round(owner.stage_total_us + charge, 3)
            times[owner.stage_id] += charge


def evaluate_strategy_cost(
    spec: KernelSpec,
    dag: AlgorithmicDAG,
    strategy: StrategyPoint,
    occ: OccupancyMetrics,
    profile: HardwareProfile,
    *,
    force_unfused_stages: bool = False,
    independent_hardware_launches: bool = False,
) -> Tuple[float, float, List[StageBreakdown]]:
    """计算合法策略点 sigma 的紧致耦合耗时预测值 T_hat(sigma) 与对照松散下界 T_lb(sigma)。

    当 force_unfused_stages=True 时，按框架逐阶段独立下发内核、跨阶段中间结果落盘全局地址空间
    （<=6.8MiB 命中 L2、>6.8MiB 穿透 HBM）及串行通信评估未融合参考基线耗时。
    """
    groups = serial_compute_groups(dag, strategy) if not force_unfused_stages else ()
    if len(groups) > 1:
        return price_serial_launches(spec, dag, strategy, groups, profile,
                                     independent_hardware_launches)
    return _evaluate_launch_cost(spec, dag, strategy, occ, profile, force_unfused_stages=force_unfused_stages,
                                 independent_hardware_launches=independent_hardware_launches)


def _evaluate_launch_cost(spec, dag, strategy, occ, profile, *, force_unfused_stages=False,
                          independent_hardware_launches=False, serial_launch_index=None):
    # Both schedules materialize intermediates across independent launches. Only
    # the framework reference uses the calibrated framework body envelope.
    framework_body = force_unfused_stages
    standalone_stages = framework_body or independent_hardware_launches
    launch_occupancy = {}
    first_stages = set()
    if strategy.launch_strategies:
        _, _, _, launch_occupancy = local_resources(spec,dag,strategy,profile)
        stage_lookup = {st.stage_id:st for st in dag.stages}
        ordered = [stage_lookup[name] for owners, _ in strategy.launch_strategies for name in owners]
        dag = replace(dag,stages=ordered)
        first_stages = {owners[0] for owners,_ in strategy.launch_strategies}
    spec, dag = bind_materialized_matrix_inputs(spec, dag, strategy, unfused=standalone_stages)
    q = profile.quota
    is_sustained = spec.power_mode == PowerStateMode.THERMAL_SUSTAINED
    clk_ghz = (q.active_clock_mhz_sustained if is_sustained else q.active_clock_mhz_burst) * 1e-3

    res_map = strategy.residence_dict()
    axis_map = dag.axis_map()
    tmap = spec.tensor_map()

    stage_breakdowns: List[StageBreakdown] = []
    stage_times_map: Dict[str, float] = {}
    stage_lbs_map: Dict[str, float] = {}
    overlapped_comm_pairs: List[Tuple[StageNode, str, float, float]] = []
    overlapped_comm_lbs: Dict[str, float] = {}

    serial_comm_lb_us = 0.0
    kernel_launches = 0
    inclusive_stage_bodies = set()
    split_merge_settled = False
    retain_spill_settled = False

    materialized_dst_stages = {
        e.dst_stage_id
        for e in dag.edges
        if res_map.get(e.edge_id) == ResidencePolicy.MATERIALIZE_GLOBAL
    }
    intra_kernel_only_dst_stages = {
        e.dst_stage_id
        for e in dag.edges
        if e.src_stage_id != e.dst_stage_id
        and ResidencePolicy.MATERIALIZE_GLOBAL not in e.allowed_residences
    }

    compute_stage_indices = [
        i for i, s in enumerate(dag.stages)
        if s.kind not in {StageKind.COLLECTIVE_COMM, StageKind.P2P_RDMA, StageKind.DMA_COPY}
    ]
    compute_pos_map = {st_idx: pos for pos, st_idx in enumerate(compute_stage_indices)}

    default_strategy = strategy
    epilogues = {e.dst_stage_id: e for e in dag.edges if e.accumulator_epilogue}
    register_epilogues = {sid: e for sid, e in epilogues.items()
                          if res_map.get(e.edge_id) == ResidencePolicy.REGISTER_RETAIN}
    accumulator_producers = {e.src_stage_id for e in epilogues.values()
                             if res_map.get(e.edge_id) in (ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.SMEM_TILE)}
    eager_dispatches = spec.tags.get("eager_broadcast_dispatches", {})
    framework_grids = {}
    issued_row_gather_consumers = set()
    stage_by_id = {s.stage_id: s for s in dag.stages}
    for idx, st in enumerate(dag.stages):
        strategy = default_strategy.for_stage(st.stage_id)
        if st.kind == StageKind.PREFIX_SCAN:
            schedules = scan_schedules(st.prefix_scan, profile, spec.numerical_contract.min_acc_dtype)
            kernel_launches += int(not schedules["empty"])
            launch = _compute_kernel_launch_overhead_us(spec=spec, profile=profile, occ=occ, is_new_kernel=True,
                         kernel_launches_count=kernel_launches + (serial_launch_index or 0), token_chunk_mult=1, extra_stage_launches=0)
            cost = scan_stage_cost(st, schedules, launch, profile)
            stage_breakdowns.append(cost)
            stage_times_map[st.stage_id] = cost.stage_total_us
            stage_lbs_map[st.stage_id] = cost.hbm_bytes/(1000*profile.memory.hbm_peak_bw_1r1w_vec4_gbs)
            continue
        # 分支 A：集合通信、单边 P2P/RDMA 或独立 DMA 阶段
        if st.kind in {StageKind.COLLECTIVE_COMM, StageKind.P2P_RDMA, StageKind.DMA_COPY}:
            comm_bytes = st.comm_Payload_bytes
            if not standalone_stages:
                for edge in dag.edges:
                    if edge.dst_stage_id == st.stage_id and edge.compressed_dtype is not None:
                        if res_map.get(edge.edge_id) in {
                            ResidencePolicy.SMEM_COMPRESSED,
                            ResidencePolicy.MATERIALIZE_GLOBAL,
                        }:
                            comm_bytes *= (edge.compressed_dtype.bytes_exact / edge.elem_dtype.bytes_exact) * 1.03

            chunks = 1 if standalone_stages else max(1, strategy.comm_pipeline_chunks)
            active_copy = st.comm_primitive in ("d2d", "h2d", "d2h", "h2d_pageable", "d2h_pageable") and spec.execution_mode == ExecutionMode.STREAM_AMORTIZED
            active_collective = (st.comm_primitive in ("allreduce", "allgather")
                                 and spec.execution_mode == ExecutionMode.STREAM_AMORTIZED)
            protocol = "auto"
            if active_collective:
                gather = st.comm_primitive == "allgather"
                per_rank_bytes = comm_bytes / chunks / (st.comm_world_size if gather else 1)
                nodes = {rank // profile.interconnect.ranks_per_node for rank in st.comm_ranks}
                protocol = calibrated_mccl_protocol(profile, "all_gather" if gather else "all_reduce",
                                                    st.comm_world_size, per_rank_bytes, st.comm_dtype or "",
                                                    physical_topology="multi_node" if len(nodes) > 1 else "fully_connected",
                                                    reduction=st.comm_reduction)
            per_chunk_us = estimate_comm_stage_us(
                st,
                comm_bytes / chunks,
                profile,
                active_gpu_context=bool(compute_stage_indices),
                execution_scope="device_kernel" if active_copy or active_collective else "standalone_event",
                protocol=protocol,
            )
            graph_copy = active_copy and spec.tags.get("dma_submission") == "graph_replay"
            if graph_copy:
                from .host_dma import graph_copy_activity_us
                replay_us = graph_copy_activity_us(profile, st.comm_primitive, comm_bytes / chunks)
                if replay_us is None:
                    raise NotImplementedError("Graph DMA activity is unmeasured for this memory domain or size")
                per_chunk_us = replay_us
            total_comm_us = per_chunk_us * chunks
            dispatch_us = chunks * q.launch_overhead_device_us if active_collective and total_comm_us else 0.0
            total_comm_us += dispatch_us
            comm_lb_us = estimate_comm_ideal_lb_us(st, comm_bytes, profile)

            allow_overlap = (
                not standalone_stages
                and bool(st.overlapped_with_stage_id)
                and strategy.comm_order_policy != CommOrderPolicy.SERIAL
            )
            if allow_overlap and st.overlapped_with_stage_id:
                overlapped_comm_pairs.append((st, st.overlapped_with_stage_id, total_comm_us, comm_bytes))
                overlapped_comm_lbs[st.overlapped_with_stage_id] = (
                    overlapped_comm_lbs.get(st.overlapped_with_stage_id, 0.0) + comm_lb_us
                )
                rec_us = 0.0
            else:
                serial_comm_lb_us += comm_lb_us
                rec_us = total_comm_us

            device_bytes = comm_bytes * (2 if st.comm_primitive == "d2d" else 1) if active_copy else 0.0
            stage_breakdowns.append(
                StageBreakdown(
                    stage_id=st.stage_id,
                    stage_name=st.name,
                    hbm_bytes=device_bytes,
                    l2_bytes=0.0,
                    smem_bytes=0.0,
                    spill_bytes=0.0,
                    effective_hbm_bw_gbs=round(device_bytes / (total_comm_us * 1000), 3)
                    if active_copy and total_comm_us else 0.0,
                    l2_hit_ratio=0.0,
                    mem_net_us=0.0,
                    comp_net_us=0.0,
                    atomic_net_us=0.0,
                    comm_net_us=round(total_comm_us - dispatch_us, 3),
                    comm_protocol="graph_replay" if graph_copy else protocol if active_collective else None,
                    spill_penalty_us=0.0,
                    pipe_fill_drain_us=0.0,
                    launch_sync_us=round(dispatch_us, 3),
                    stage_total_us=round(rec_us, 3),
                    arithmetic_intensity_flop_per_byte=0.0,
                    dominant_compute_unit=st.comm_primitive or "comm",
                    logical_flops=0.0,
                )
            )
            stage_times_map[st.stage_id] = rec_us
            continue

        # 分支 B：计算与访存子阶段（MMA / SIMT / REDUCTION / GATHER_SCATTER）
        dispatch = eager_dispatches.get(st.primitive_ids[0]) if len(st.primitive_ids) == 1 else None
        if dispatch:
            framework_grids[st.stage_id] = dispatch["block"][0], math.prod(dispatch["grid"])
            # ATen supplies the launch geometry and vector width for this specific
            # stage. Hardware candidate search never sees the framework dispatch map.
            primitive_operands = spec.tags["binary_iterators"][str(st.primitive_ids[0])]
            elem_bytes = primitive_operands[0]["elem_bytes"]
            strategy = replace(strategy, block_threads=dispatch["block"][0],
                               vector_width_bytes=dispatch["vector_elements"] * elem_bytes)
        st_occ = derive_stage_occupancy(dag, st, strategy, launch_occupancy.get(st.stage_id,occ), profile, standalone_stages,
                                        spec=spec, launch_grid_blocks=math.prod(dispatch["grid"]) if dispatch else None)
        standalone_stage = is_stage_standalone_kernel(dag, st, strategy, standalone_stages)
        is_new_kernel = (
            (standalone_stages and st.stage_id not in intra_kernel_only_dst_stages)
            or (kernel_launches == 0)
            or (st.stage_id in materialized_dst_stages)
            or standalone_stage
        )
        if first_stages and not standalone_stages:
            is_new_kernel = st.stage_id in first_stages
        if is_new_kernel:
            kernel_launches += 1
            if default_strategy.launch_strategies:
                # A different launch owns its split-K merge and its register spill.
                split_merge_settled = False
                retain_spill_settled = False

        par_axes, red_axes = resolve_stage_axes(dag, st, strategy, standalone_stages)
        par_vol = math.prod((ax.extent for ax in par_axes), start=1)
        red_vol = math.prod((ax.extent for ax in red_axes), start=1)

        token_chunk_mult = (
            strategy.comm_pipeline_chunks
            if (
                not standalone_stages
                and strategy.comm_order_policy == CommOrderPolicy.TOKEN_CHUNK_PIPELINE
                and strategy.comm_pipeline_chunks > 1
            )
            else 1
        )

        comp_pos = compute_pos_map.get(idx, 0)
        traffic, split_merge_settled = compute_stage_traffic(
            spec=spec,
            dag=dag,
            stage=st,
            strategy=strategy,
            occ=st_occ,
            profile=profile,
            par_axes=par_axes,
            red_axes=red_axes,
            par_vol=par_vol,
            red_vol=red_vol,
            token_chunk_mult=token_chunk_mult,
            split_merge_already_settled=split_merge_settled,
            force_unfused_stages=standalone_stages,
            is_framework_body=framework_body,
            has_prev_compute_stage=(comp_pos > 0),
            has_next_compute_stage=(comp_pos + 1 < len(compute_stage_indices)),
        )

        mem_res = evaluate_memory_subsystem_duration(
            spec=spec,
            dag=dag,
            stage=st,
            strategy=strategy,
            occ=st_occ,
            profile=profile,
            traffic=traffic,
            clk_ghz=clk_ghz,
            force_unfused_stages=standalone_stages,
        )

        work_stage = st
        epilogue = epilogues.get(st.stage_id)
        if (epilogue and epilogue.elem_dtype in (DType.FP16, DType.BF16)
                and strategy.acc_dtype.precision_rank > epilogue.elem_dtype.precision_rank):
            # Both paths round the accumulator to the PyTorch intermediate dtype,
            # then widen it for the consumer's arithmetic.
            work = dict(st.op_counts.per_iter_ops)
            work["cvt"] = work.get("cvt", 0.0) + 2.0
            work_stage = replace(st, op_counts=replace(st.op_counts, per_iter_ops=work))
        comp_res = evaluate_compute_waves_duration(
            dag=dag,
            stage=work_stage,
            strategy=strategy,
            occ=st_occ,
            profile=profile,
            traffic=traffic,
            mem_res=mem_res,
            par_axes=par_axes,
            red_axes=red_axes,
            par_vol=par_vol,
            red_vol=red_vol,
            token_chunk_mult=token_chunk_mult,
            is_sustained=is_sustained,
            clk_ghz=clk_ghz,
            spec=spec,
            force_unfused_stages=standalone_stages,
        )
        pull_svc = pull_pointwise_service(spec, dag, strategy, st_occ, profile)
        pointwise_requests = pull_svc or pointwise_memory_issue(spec, dag, strategy, st_occ, profile, traffic)
        if pull_svc:
            mem_res.t_mem_net_us = max(pull_svc["memory_service_us"], pull_svc["load_issue_service_us"])
            mem_res.eff_hbm_bw_reported_gbs = pull_svc["effective_bw_gbs"]
            comp_res.t_comp_net_us = pull_svc["compute_service_us"]
            traffic.hbm_read_bytes = pull_svc["read_bytes"]
            traffic.hbm_write_bytes = pull_svc["write_bytes"]
            traffic.l2_only_bytes = 0.0
            traffic.smem_rw_bytes = 0.0
        elif pointwise_requests:
            mem_res.t_mem_net_us = max(mem_res.t_mem_net_us, pointwise_requests["load_issue_service_us"],
                                       pointwise_requests["width_weighted_transfer_us"])
        if comp_res.matrix_loop:
            # Bandwidth and a finite number of destination buffers bound the same
            # loads, so the slower service determines memory time.
            stores = comp_res.matrix_loop.get("global_output_store_issue", {})
            store_issue_us = stores.get("selected_store_issue_us", stores.get("empirical_store_envelope_us", 0.0))
            mem_res.t_mem_net_us = max(mem_res.t_mem_net_us, comp_res.matrix_loop["panel_window_service_us"],
                                       comp_res.matrix_loop["global_load_issue_service_us"],
                                       store_issue_us)
        stage_lbs_map[st.stage_id] = max(mem_res.ideal_mem_us, comp_res.ideal_comp_us)

        w_contig = resolve_atomic_contiguous_width(spec, st)
        t_atomic_us = evaluate_atomic_duration_us(
            spec=spec,
            strategy=strategy,
            occ=st_occ,
            profile=profile,
            total_updates=traffic.atomic_updates,
            dtype=traffic.atomic_dtype,
            is_cas=traffic.atomic_is_cas,
            contiguous_width=w_contig,
        )

        t_spill_us, spill_traffic_b, retain_spill_settled = evaluate_register_spill_duration(
            dag=dag,
            strategy=strategy,
            occ=st_occ,
            profile=profile,
            red_vol=red_vol,
            active_waves_chip=mem_res.active_waves_chip,
            waves_per_blk=comp_res.waves_per_blk,
            retain_spill_already_settled=retain_spill_settled,
        )

        p_eff, t_pipe_fill_us = _compute_effective_lp_and_pipe_fill(
            profile=profile,
            strategy=strategy,
            dominant_unit=comp_res.dominant_unit,
            num_k_tiles=comp_res.num_k_tiles,
            is_single_buf_smem_loop=comp_res.is_single_buf_smem_loop,
            co_resident_blocks=mem_res.co_resident_blocks,
            t_mem_net_us=mem_res.t_mem_net_us,
            t_comp_net_us=comp_res.t_comp_net_us,
            t_unhidden_barrier_us=comp_res.t_unhidden_barrier_us,
        )

        if mem_res.t_mem_net_us > 0 and comp_res.t_comp_net_us > 0:
            core_body_us = (
                (mem_res.t_mem_net_us ** p_eff) + (comp_res.t_comp_net_us ** p_eff)
            ) ** (1.0 / p_eff)
        else:
            core_body_us = mem_res.t_mem_net_us + comp_res.t_comp_net_us

        raw_skew = max(1.0, spec.dynamic_stats.sync_skew_ratio)
        if red_vol <= 1 and st.op_counts.serial_dep_unit is None:
            skew_mult = 1.0
        else:
            # Graham 工作守恒列表调度边界：多驻留波次下仅末尾排空波次暴露长尾块不均衡
            skew_mult = 1.0 + (raw_skew - 1.0) / float(max(1, st_occ.residency_waves_on_busiest_cu))
        core_body_us = (
            (core_body_us + t_pipe_fill_us) * skew_mult
            + t_atomic_us
            + t_spill_us
            + traffic.split_merge_us
        )
        # A priced hardware contraction uses the native activity observation.
        # Generic primitives and the framework reference retain their inclusive
        # body estimate when they run as independent launches.
        generic_primitive_body = standalone_stages and (framework_body or not (comp_res.matrix_loop or comp_res.attention_issue))
        t_body_floor_us = 0.0
        wave_reduction = None
        row_lookup = indexed_store_issue(spec, dag, st, strategy, st_occ, profile)
        if row_lookup:
            service = row_lookup["load_issue_service_us"]
            mem_res.t_mem_net_us = max(mem_res.t_mem_net_us, service)
            core_body_us = max(core_body_us, service)
        core_body_us = apply_attention_stage_service(
            spec=spec,
            dag=dag,
            st=st,
            strategy=strategy,
            st_occ=st_occ,
            profile=profile,
            mem_res=mem_res,
            comp_res=comp_res,
            tmap=tmap,
            clk_ghz=clk_ghz,
            t_spill_us=t_spill_us,
            is_new_kernel=is_new_kernel,
            core_body_us=core_body_us,
        )
        handled_spec_dag, wave_reduction, pointwise_requests, core_body_us, t_pipe_fill_us = apply_specialized_dag_service(
            spec=spec,
            dag=dag,
            st=st,
            strategy=strategy,
            st_occ=st_occ,
            profile=profile,
            traffic=traffic,
            mem_res=mem_res,
            comp_res=comp_res,
            tmap=tmap,
            par_vol=par_vol,
            red_vol=red_vol,
            t_spill_us=t_spill_us,
            t_pipe_fill_us=t_pipe_fill_us,
            framework_body=framework_body,
            pointwise_requests=pointwise_requests,
            pull_svc=pull_svc,
            row_lookup=row_lookup,
            core_body_us=core_body_us,
            inclusive_stage_bodies=inclusive_stage_bodies,
            empty_grid_floor_fn=_empty_grid_floor,
        )
        if handled_spec_dag:
            pass
        elif (generic_primitive_body and not strategy.gather_rows_per_cta) or st.stage_id in accumulator_producers:
            if (
                st.kind == StageKind.REDUCTION_LOOP
                and strategy.block_threads > q.wave_size
                and strategy.split_k == 1
                and par_vol > 0
                and "sfu_exp2" not in st.op_counts.per_iter_ops
            ):
                hbm_cold_share = traffic.total_hbm_bytes / max(
                    1.0, traffic.total_hbm_bytes + traffic.l2_only_bytes
                )
                rows_per_blk = float(par_vol) / float(max(1, st_occ.grid_blocks))
                par_reduce_density = min(1.0, 4.0 / max(1.0, rows_per_blk))
                unhidden_cold_wave = (hbm_cold_share * par_reduce_density) / float(
                    max(1, st_occ.residency_waves_on_busiest_cu)
                )
                if unhidden_cold_wave > 0.0:
                    core_body_us += unhidden_cold_wave * (
                        22.0 * profile.memory.l2_hit_latency_ns * 1e-3
                        + 6.0 * profile.memory.hbm_zero_load_latency_ns * 1e-3
                    )

            t_body_floor_us = q.launch_overhead_graph_us * 0.95
            if traffic.total_hbm_bytes > 8.0 and (traffic.hbm_read_bytes + traffic.l2_only_bytes) > 8.0:
                t_body_floor_us += 3.0 * profile.memory.hbm_zero_load_latency_ns * 1e-3
            if st.kind == StageKind.REDUCTION_LOOP:
                if traffic.total_hbm_bytes <= 8.0 and traffic.l2_only_bytes > 0.0:
                    primary_tensor_b = max(
                        (float(tmap[a.tensor_name].logical_bytes) for a in st.accesses if a.tensor_name in tmap),
                        default=1.0,
                    )
                    l2_passes = traffic.l2_only_bytes / max(1.0, primary_tensor_b)
                    red_l2_mult = min(25.0, 3.0 + max(0.0, l2_passes - 1.2) * 5.6)
                else:
                    red_l2_mult = 14.0
                t_body_floor_us += red_l2_mult * profile.memory.l2_hit_latency_ns * 1e-3
            elif st.kind == StageKind.GATHER_SCATTER:
                has_ind_read = any(a.is_indirect_gather and "read" in a.access_mode for a in st.accesses)
                eff_gs_vec = traffic.stage_vec_bytes or strategy.vector_width_bytes
                if st.independent_ptr_codegen and eff_gs_vec >= 16:
                    gs_l2_mult = 3.0
                elif not has_ind_read and traffic.hbm_read_bytes <= 8.0:
                    gs_l2_mult = 6.0
                else:
                    gs_l2_mult = 12.0
                t_body_floor_us += gs_l2_mult * profile.memory.l2_hit_latency_ns * 1e-3
            else:
                if traffic.total_hbm_bytes <= 8.0 and traffic.l2_only_bytes > 0.0:
                    t_body_floor_us += (
                        min(7.5, traffic.l2_only_bytes / 8192.0)
                        * profile.memory.l2_hit_latency_ns
                        * 1e-3
                    )
                non_scalar_reads = sum(
                    1
                    for a in st.accesses
                    if "read" in a.access_mode and a.tensor_name in tmap and tmap[a.tensor_name].num_elements > 1
                )
                if "cvt" in st.op_counts.per_iter_ops and red_vol <= 1:
                    max_cvt_eb = max(
                        (
                            max(1, int(round(tmap[a.tensor_name].dtype.bytes_exact)))
                            for a in st.accesses
                            if a.tensor_name in tmap
                        ),
                        default=4,
                    )
                    t_body_floor_us += (
                        (8.0 if max_cvt_eb >= 8 else 3.0) * profile.memory.l2_hit_latency_ns * 1e-3
                    )
                elif (
                    traffic.layout_plan is not None
                    and traffic.layout_plan.extra_index_int_ops > 0.0
                    and non_scalar_reads >= 2
                    # This lowering computes each address directly from the
                    # row-vector index. No lookup or dependent address load.
                    and not (strategy.linear_vector_elements or strategy.row_vector_elements or strategy.axis_vector_elements)
                ) or (
                    (traffic.stage_vec_bytes or strategy.vector_width_bytes) <= 4
                    and st.op_counts.per_iter_ops.get("ialu_u32", 0.0) >= 4.0
                ):
                    t_body_floor_us += 8.0 * profile.memory.l2_hit_latency_ns * 1e-3
            core_body_us = ((core_body_us ** 4) + (t_body_floor_us ** 4)) ** 0.25

            if st.kind == StageKind.SIMT_LOOP and "cvt" in st.op_counts.per_iter_ops and red_vol <= 1:
                ws_b = traffic.total_hbm_bytes + traffic.l2_only_bytes
                ws_climb = min(
                    1.0,
                    max(0.0, math.log2(max(1.0, ws_b / float(max(1, q.l1_cache_per_cu_bytes)))) / 5.0),
                )
                cvt_drain_us = ws_climb * (14.0 * profile.memory.hbm_zero_load_latency_ns * 1e-3)
                if (traffic.stage_vec_bytes or strategy.vector_width_bytes) <= 4:
                    cvt_drain_us += ws_climb * (2.5 * profile.memory.l2_hit_latency_ns * 1e-3)
                if (
                    st_occ.grid_blocks == 1
                    and par_vol >= 256
                    and st.op_counts.per_iter_ops.get("ialu_u32", 0.0) >= 16.0
                ):
                    cvt_drain_us += 10.0 * profile.memory.hbm_zero_load_latency_ns * 1e-3
                core_body_us += cvt_drain_us

            if (
                st.kind == StageKind.MMA_LOOP
                and strategy.block_threads <= q.wave_size
                and any(a.is_indirect_gather and "read" in a.access_mode for a in st.accesses)
            ):
                # 单 Wave 页表间接寻址主循环：首末页串行指针解引用排空 + 活跃/早退分片波次退休底噪
                lat_hbm_u = profile.memory.hbm_zero_load_latency_ns * 1e-3
                lat_l2_u = profile.memory.l2_hit_latency_ns * 1e-3
                act_ctas = st_occ.grid_blocks
                alloc_ctas = act_ctas
                for a_w in st.accesses:
                    if "write" in a_w.access_mode and a_w.tensor_name in tmap:
                        t_w = tmap[a_w.tensor_name]
                        if len(a_w.indexed_axes) == len(t_w.shape):
                            batch_alloc_mult = math.prod(
                                (
                                    int(t_dim) / float(max(1, axis_map[ax_nm].extent))
                                    for ax_nm, t_dim in zip(a_w.indexed_axes, t_w.shape)
                                    if ax_nm in axis_map
                                    and axis_map[ax_nm].role == AxisRole.BATCH
                                    and int(t_dim) > axis_map[ax_nm].extent
                                ),
                                start=1.0,
                            )
                            alloc_ctas = max(alloc_ctas, int(round(act_ctas * batch_alloc_mult)))
                alloc_waves = math.ceil(alloc_ctas / float(max(1, q.cu_count)))
                hbm_chase = min(9.5, 5.5 + 1.4 * max(0, comp_res.num_k_tiles - 1))
                core_body_us += (
                    hbm_chase * lat_hbm_u
                    + 4.0 * lat_l2_u
                    + alloc_waves * (2.4 * lat_l2_u)
                )

            if st.kind == StageKind.GATHER_SCATTER and traffic.total_hbm_bytes > 8.0:
                has_ind_r = any(a.is_indirect_gather and "read" in a.access_mode for a in st.accesses)
                has_ind_w = any(a.is_indirect_gather and "write" in a.access_mode for a in st.accesses)
                if has_ind_w and not has_ind_r:
                    min_w_row_b = min(
                        (
                            float(tmap[a.tensor_name].shape[-1]) * tmap[a.tensor_name].dtype.bytes_exact
                            for a in st.accesses
                            if a.is_indirect_gather
                            and "write" in a.access_mode
                            and a.tensor_name in tmap
                            and len(tmap[a.tensor_name].shape) >= 2
                        ),
                        default=0.0,
                    )
                    r_2d_st_rows = [
                        (
                            float(tmap[a.tensor_name].physical_strides[0]) * tmap[a.tensor_name].dtype.bytes_exact,
                            float(tmap[a.tensor_name].shape[-1]) * tmap[a.tensor_name].dtype.bytes_exact,
                        )
                        for a in st.accesses
                        if "read" in a.access_mode
                        and a.tensor_name in tmap
                        and len(tmap[a.tensor_name].shape) >= 2
                        and tmap[a.tensor_name].physical_strides
                    ]
                    max_r_st_b = max((sr[0] for sr in r_2d_st_rows), default=0.0)
                    min_r_row_b = min((sr[1] for sr in r_2d_st_rows), default=min_w_row_b)
                    if min_w_row_b >= 256.0 and max_r_st_b >= max(4096.0, 2.0 * min_r_row_b):
                        ws_climb_gs = min(
                            1.0,
                            max(
                                0.0,
                                math.log2(max(1.0, traffic.total_hbm_bytes / float(max(1, q.l1_cache_per_cu_bytes))))
                                / 4.0,
                            ),
                        )
                        cold_gs_us = ws_climb_gs * (
                            21.5 * profile.memory.hbm_zero_load_latency_ns * 1e-3
                        )
                        core_body_us = math.hypot(core_body_us, cold_gs_us)

        rep_cnt = max(1, st.repeat_count)
        operands = row_operands(spec, st) if strategy.gather_rows_per_cta or not standalone_stages else None
        if operands:
            consumers = {e.dst_stage_id for e in dag.edges if e.src_stage_id == st.stage_id
                         and res_map.get(e.edge_id) == ResidencePolicy.REGISTER_RETAIN}
            shared_chain = bool(strategy.gather_rows_per_cta and consumers & issued_row_gather_consumers)
            row_lookup = row_lookup_service(profile, strategy, st_occ, st, *operands, independent_chain=shared_chain)
            if strategy.gather_rows_per_cta:
                issued_row_gather_consumers.update(consumers)
            extra = max(0.0, row_lookup["service_us"] - mem_res.t_mem_net_us)
            mem_res.t_mem_net_us += extra
            core_body_us += extra
            if is_new_kernel:
                activity = profile.native_activity_envelope(strategy.block_threads, st_occ.grid_blocks)
                row_lookup["empty_activity_observation"] = activity
                core_body_us += activity["estimate_us"]
        if (
            not handled_spec_dag
            and not generic_primitive_body
            and not row_lookup
            and st.kind == StageKind.GATHER_SCATTER
            and any(a.is_indirect_gather and "read" in a.access_mode for a in st.accesses)
        ):
            # Non-baseline fused indirect gather without a specialized row-lookup model
            # must pay resident wave LDG issue service and the serialized index->value round-trip.
            rates = (profile.compute.matrix_load_issue or {}).get("requests_per_us", {}).get("ldg", {})
            if rates:
                from collections import Counter
                from .matrix_issue import _load_rate

                cu_frac = st_occ.active_cu_count / float(max(1, q.cu_count))
                total_waves = st_occ.grid_blocks * max(1, strategy.block_threads // q.wave_size)
                loads = Counter()
                for acc in st.accesses:
                    if "read" not in acc.access_mode or acc.tensor_name not in tmap:
                        continue
                    eb = max(1, int(round(tmap[acc.tensor_name].dtype.bytes_exact)))
                    w_b = eb if acc.is_indirect_gather else min(16, max(eb, strategy.vector_width_bytes))
                    for cand_w in (1, 2, 4, 8, 16):
                        if w_b <= cand_w and str(cand_w) in rates:
                            w_b = cand_w
                            break
                    else:
                        w_b = 16
                    loads[w_b] += total_waves
                if len(loads) == 1:
                    loads[8 if "8" in rates else 4] += total_waves
                if loads:
                    waves_per_cu = max(
                        1.0,
                        min(st_occ.active_waves_per_cu, sum(loads.values()) / max(1, st_occ.active_cu_count)),
                    )
                    t_gather_issue = sum(
                        count / (_load_rate(rates[str(w_b)], waves_per_cu)[0] * cu_frac)
                        for w_b, count in loads.items()
                        if str(w_b) in rates and count > 0
                    )
                    extra_issue = max(0.0, t_gather_issue - mem_res.t_mem_net_us)
                    mem_res.t_mem_net_us += extra_issue
                    core_body_us += extra_issue

            loaded_scale = 1.0 + 0.30 * min(1.0, st_occ.grid_blocks / 16.0)
            dep_chain_us = (
                2.0 * profile.memory.hbm_zero_load_latency_ns * loaded_scale
                + profile.memory.l2_hit_latency_ns
            ) * 1e-3
            core_body_us += dep_chain_us
        if rep_cnt > 1:
            step_ws_b = traffic.total_hbm_bytes + traffic.l2_only_bytes
            fits_l2_across_steps = step_ws_b <= (profile.quota.l2_cache_total_bytes * 0.85)
            mem_warm_us = mem_res.t_l2_xbar_us if fits_l2_across_steps else mem_res.t_mem_net_us
            if mem_warm_us > 0 and comp_res.t_comp_net_us > 0:
                warm_lp_us = ((mem_warm_us ** p_eff) + (comp_res.t_comp_net_us ** p_eff)) ** (1.0 / p_eff)
            else:
                warm_lp_us = mem_warm_us + comp_res.t_comp_net_us
            warm_step_us = (
                (warm_lp_us + t_pipe_fill_us) * skew_mult
                + t_atomic_us
                + t_spill_us
                + traffic.split_merge_us
            )
            if t_body_floor_us > 0.0:
                warm_step_us = ((warm_step_us ** 4) + (t_body_floor_us ** 4)) ** 0.25
            core_body_us = core_body_us + (rep_cnt - 1) * warm_step_us
            stage_lbs_map[st.stage_id] = max(
                mem_res.ideal_mem_us * (1.0 if fits_l2_across_steps else float(rep_cnt)),
                comp_res.ideal_comp_us * float(rep_cnt),
            )
            rep_mem_net_us = mem_res.t_mem_net_us + (rep_cnt - 1) * mem_warm_us
            rep_comp_net_us = comp_res.t_comp_net_us * float(rep_cnt)
            rep_atomic_us = t_atomic_us * float(rep_cnt)
            rep_spill_us = t_spill_us * float(rep_cnt)
            rep_pipe_us = t_pipe_fill_us * float(rep_cnt)
            rep_split_us = traffic.split_merge_us * float(rep_cnt)
            total_hbm_b = traffic.total_hbm_bytes if fits_l2_across_steps else (traffic.total_hbm_bytes * float(rep_cnt))
            l2_only_b = (
                traffic.l2_only_bytes + float(rep_cnt - 1) * step_ws_b
                if fits_l2_across_steps
                else traffic.l2_only_bytes * float(rep_cnt)
            )
            rep_smem_b = traffic.smem_rw_bytes * float(rep_cnt)
            rep_spill_b = spill_traffic_b * float(rep_cnt)
            rep_flops = comp_res.total_logical_flops * float(rep_cnt)
            extra_launches_eff = traffic.extra_kernel_launches * rep_cnt + (rep_cnt - 1)
        else:
            rep_mem_net_us = mem_res.t_mem_net_us
            rep_comp_net_us = comp_res.t_comp_net_us
            rep_atomic_us = t_atomic_us
            rep_spill_us = t_spill_us
            rep_pipe_us = t_pipe_fill_us
            rep_split_us = traffic.split_merge_us
            total_hbm_b = traffic.total_hbm_bytes
            l2_only_b = traffic.l2_only_bytes
            rep_smem_b = traffic.smem_rw_bytes
            rep_spill_b = spill_traffic_b
            rep_flops = comp_res.total_logical_flops
            extra_launches_eff = traffic.extra_kernel_launches

        launch_us = _compute_kernel_launch_overhead_us(
            spec=spec,
            profile=profile,
            occ=st_occ,
            is_new_kernel=is_new_kernel,
            kernel_launches_count=kernel_launches + (serial_launch_index or 0),
            token_chunk_mult=token_chunk_mult,
            extra_stage_launches=extra_launches_eff,
            force_unfused_stages=standalone_stages,
        )
        incoming_intra = [e for e in dag.edges if e.dst_stage_id == st.stage_id and e.src_stage_id != st.stage_id]
        lane_local_fused_stage = (
            not is_new_kernel
            and st.kind in {StageKind.SIMT_LOOP, StageKind.GATHER_SCATTER}
            and not st.reduction_axes
            and bool(incoming_intra)
            and all(
                res_map.get(e.edge_id) in {ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.REREAD_SOURCE}
                and e.src_stage_id in stage_by_id
                and stage_by_id[e.src_stage_id].kind in {StageKind.SIMT_LOOP, StageKind.GATHER_SCATTER}
                and not stage_by_id[e.src_stage_id].reduction_axes
                and stage_by_id[e.src_stage_id].active_axes == st.active_axes
                for e in incoming_intra
            )
        )
        if (st.stage_id in register_epilogues and not is_new_kernel) or lane_local_fused_stage:
            launch_us = 0.0  # Same lane, no intermediate CTA barrier or device launch.
        if extra_launches_eff > 0:
            kernel_launches += extra_launches_eff

        # The calibrated difference is an exposed device-body cost of obtaining the
        # dimensions, measured with the same geometry and equivalent scalar stores.
        if dispatch and "dimension_read_us" in dispatch:
            stage_charge = dispatch["dimension_read_us"] * rep_cnt
            core_body_us += stage_charge
            dispatch = {**dispatch, "stage_dimension_read_us": stage_charge}
        if t_body_floor_us or rep_cnt != 1:
            # An inclusive framework floor or multiple kernel bodies do not
            # expose one independent, service-only empty-activity component.
            inclusive_stage_bodies.add(st.stage_id)
        stage_total_us = core_body_us + launch_us
        l2_hit_ratio = (l2_only_b / max(1.0, total_hbm_b + l2_only_b)) if (total_hbm_b + l2_only_b) > 0 else 0.0
        ai_val = rep_flops / max(1.0, total_hbm_b)

        is_two_launch_split = (
            not framework_body
            and st.kind == StageKind.REDUCTION_LOOP
            and strategy.reduction_policy == ReductionPolicy.SPLIT_K_DETERMINISTIC
            and strategy.split_k > 1
            and extra_launches_eff >= 1
        )

        stage_breakdowns.append(
            StageBreakdown(
                stage_id=st.stage_id,
                stage_name=st.name,
                hbm_bytes=round(total_hbm_b, 1),
                l2_bytes=round(l2_only_b, 1),
                smem_bytes=round(rep_smem_b, 1),
                spill_bytes=round(rep_spill_b, 1),
                effective_hbm_bw_gbs=round(mem_res.eff_hbm_bw_reported_gbs, 2),
                l2_hit_ratio=round(l2_hit_ratio, 4),
                mem_net_us=round(rep_mem_net_us, 3),
                comp_net_us=round(rep_comp_net_us, 3),
                atomic_net_us=round(rep_atomic_us, 3),
                comm_net_us=0.0,
                spill_penalty_us=round(rep_spill_us, 3),
                pipe_fill_drain_us=round(rep_pipe_us, 3),
                launch_sync_us=round(launch_us, 3) if is_two_launch_split else round(launch_us + rep_split_us, 3),
                stage_total_us=round(stage_total_us, 3),
                arithmetic_intensity_flop_per_byte=round(ai_val, 3),
                dominant_compute_unit=comp_res.dominant_unit,
                logical_flops=round(rep_flops, 1),
                work_by_unit={unit: work * rep_cnt for unit, work in comp_res.work_by_unit.items()},
                wave_reduction=wave_reduction, row_lookup=row_lookup,
                implementation_math_service=implementation_math_service(
                    {k:v * rep_cnt for k,v in comp_res.work_by_unit.items()},
                    profile.compute.math_library_service) if "sfu_tanh" in comp_res.work_by_unit else None,
                grid_blocks=st_occ.grid_blocks,
                active_compute_units=st_occ.active_cu_count,
                reduction_occupancy=({
                    "shared_bytes_per_cta": st_occ.shared_mem_bytes_per_block,
                    "live_registers_per_thread": st_occ.live_registers_per_thread,
                    "allocated_registers_per_thread": st_occ.allocated_registers_per_thread,
                    "resident_ctas_per_cu": st_occ.blocks_per_cu_residency,
                } if standalone_stage and st.kind == StageKind.REDUCTION_LOOP else None),
                pointwise_issue=asdict(comp_res.pointwise_issue) if comp_res.pointwise_issue else None,
                pointwise_memory_issue=pointwise_requests,
                native_activity_envelope=(pull_svc["empty_activity_observation"] if pull_svc else None),
                framework_dispatch=dispatch,
                device_kernel_launches=(token_chunk_mult + extra_launches_eff) if is_new_kernel else 0,
                matrix_loop=comp_res.matrix_loop or ({
                    "grid_blocks": st_occ.grid_blocks,
                    "k_iterations_per_cta": comp_res.num_k_tiles,
                    "total_cta_iterations": st_occ.grid_blocks * comp_res.num_k_tiles,
                    **({"attention_issue": comp_res.attention_issue} if comp_res.attention_issue else {}),
                } if st.kind == StageKind.MMA_LOOP or comp_res.attention_issue else None),
            )
        )
        stage_times_map[st.stage_id] = stage_total_us

    program = fused_row_program(spec, dag, default_strategy, standalone_stages)
    epilogue = spec.tags.get("row_resident_epilogue")
    reducer = next((s for s in dag.stages if s.kind == StageKind.REDUCTION_LOOP
                    and s.reduction_axes and len(s.reduction_axes) == 1), None) if epilogue else None
    if (epilogue and reducer and dag.dag_id == "fused_kernel" and kernel_launches == 1
            and {i for s in dag.stages for i in s.primitive_ids} == {n["id"] for n in epilogue["instructions"]}
            and all(s.grid_blocks == epilogue["rows"] for s in stage_breakdowns)
            and all(not s.pointwise_memory_issue and not s.wave_reduction for s in stage_breakdowns)
            and all(default_strategy.for_stage(s.stage_id).block_threads == default_strategy.block_threads
                    for s in dag.stages)
            and {"valu_f32","shfl"} <= profile.compute.units.keys()):
        # A multi-stage description of the same single row-owned CTA has one
        # entry/exit envelope. The retained and reread variants have different
        # traffic in their existing stage costs and share the row dependency tree.
        panel = default_strategy.for_stage(reducer.stage_id).tile_dict().get(reducer.reduction_axes[0])
        row = row_epilogue_service(epilogue, default_strategy, st_occ, profile, panel)
        estimated = sum(stage_times_map.values()) - stage_breakdowns[0].launch_sync_us
        service = max(estimated, row["dependent_path_us"], row["shared_handoff_service_us"])
        extra = service - estimated + row["empty_kernel_body_us"]
        last = stage_breakdowns[-1]
        last.stage_total_us = round(last.stage_total_us + extra, 3)
        last.wave_reduction = {**row,"body_us":service+row["empty_kernel_body_us"],"in_kernel_service_us":service}
        stage_times_map[last.stage_id] += extra
    if program and kernel_launches == 1 and {"shfl", "valu_f32"} <= profile.compute.units.keys():
        # The map and its reduction run in one launch. Its inclusive transfer
        # and instruction service overlap the stage estimates already in the
        # ledger. Charge only the uncovered service and one activity envelope.
        physical = cooperative_row_service(program, dag.stages[-1], default_strategy, st_occ, profile)
        dispatch = stage_breakdowns[0].launch_sync_us
        previous_body = sum(stage_times_map.values()) - dispatch
        physical["previous_stage_service_us"] = previous_body
        if register_stream_program(spec, dag, default_strategy, q.wave_size) and not st_occ.spill_bytes_per_thread:
            stage_breakdowns = settle_register_stream(stage_breakdowns, physical, dispatch, st_occ)
            stage_times_map.update({s.stage_id:s.stage_total_us for s in stage_breakdowns})
        else:
            envelope = physical["empty_kernel_body_us"]
            resource = max(previous_body, physical["in_kernel_service_us"])
            extra = envelope + resource - previous_body
            physical.update(body_us=envelope+resource, previous_stage_service_us=previous_body)
            last = stage_breakdowns[-1]
            last.wave_reduction = physical
            last.stage_total_us = round(last.stage_total_us + extra, 3)
            stage_times_map[last.stage_id] += extra

    if not framework_body or (profile.supplement or {}).get("empty_grid_service"):
        apply_native_activity_envelopes(
            stage_breakdowns, stage_times_map, default_strategy, profile, inclusive_stage_bodies,
            launch_occupancy, occ, add_entry_exit=not framework_body, framework_grids=framework_grids,
        )

    panel = shared_dot_panel_service(profile, dag, default_strategy)
    if panel is not None:
        # The complete primitive includes the first panel, result store and device
        # activity envelope. Dispatch outside the device kernel remains separate.
        stage, = stage_breakdowns
        stage.matrix_loop = {"shared_fma_panel": panel}
        stage.native_activity_envelope = None
        stage.comp_net_us = round(panel["resource_us"]["packed_load_transpose_barriers_and_fma"], 3)
        stage.mem_net_us = round(max(panel["resource_us"][k] for k in
                                     ("cold_input_read", "all_cta_input_read", "final_store")), 3)
        stage.stage_total_us = round(stage.launch_sync_us + panel["body_us"], 3)
        stage_times_map[stage.stage_id] = stage.stage_total_us

    # 分支 C：合成多流重叠通信暴露增量
    total_pred_us = sum(stage_times_map.values())
    total_pred_us += synthesize_overlapped_comm(
        overlapped_comm_pairs=overlapped_comm_pairs,
        stage_times_map=stage_times_map,
        stage_breakdowns=stage_breakdowns,
        strategy=default_strategy,
        profile=profile,
    )

    naive_lb_total_us = serial_comm_lb_us
    for st_id, st_lb in stage_lbs_map.items():
        naive_lb_total_us += max(st_lb, overlapped_comm_lbs.get(st_id, 0.0))

    return (
        round(total_pred_us, 3),
        round(naive_lb_total_us if serial_launch_index is not None else max(q.launch_overhead_graph_us, naive_lb_total_us), 3),
        stage_breakdowns,
    )
