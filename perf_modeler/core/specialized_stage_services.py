"""特化单核服务分发与在线注意力面板耗时合成辅助模块（自 cost_estimator 拆分）。"""

from math import prod
from typing import Any, Dict, Optional, Set, Tuple

from . import tiled_transpose
from .attention_work import (
    direct_mma_panel_issue,
    online_attention_detail,
    serial_paged_panel_service,
    shared_panel_attention_service,
    simt_decode_service,
)
from .compute_model import resolve_compute_unit_name
from .mapped_row_service import row_epilogue_service
from .row_reduction import cta_row_reduction_service, row_primitive, wave_row_service
from .row_topk_service import row_topk_service
from .simt_contraction_service import simt_contraction_service
from .topk_service import wave_selection
from ..schemas.kernel_schema import (
    AlgorithmicDAG,
    KernelSpec,
    OccupancyMetrics,
    StageNode,
    StrategyPoint,
    TensorContract,
)
from ..schemas.profile_schema import HardwareProfile
from ..schemas.types import DType, MovementEngine, PowerStateMode, ReductionPolicy, StageKind, WaitPolicy


def apply_attention_stage_service(
    *,
    spec: KernelSpec,
    dag: AlgorithmicDAG,
    st: StageNode,
    strategy: StrategyPoint,
    st_occ: OccupancyMetrics,
    profile: HardwareProfile,
    mem_res: Any,
    comp_res: Any,
    tmap: Dict[str, TensorContract],
    clk_ghz: float,
    t_spill_us: float,
    is_new_kernel: bool,
    core_body_us: float,
) -> float:
    """Apply online/paged attention SIMT and direct-MMA panel issue services."""
    paged = spec.tags.get("paged_kv", {})
    attn_detail = online_attention_detail(spec, st, dag.axis_map()) if comp_res.attention_issue else None
    if not (comp_res.attention_issue and attn_detail and len(st.active_axes) >= 3):
        return core_body_us

    is_paged_stage = (
        paged.get("candidate") == "packed_paged_online"
        and st.stage_id in ("paged_online", "paged_online_simt")
    )
    stage_tiles = dict(strategy.tile_sizes)
    if not (st.active_axes[-1] in stage_tiles and st.active_axes[-2] in stage_tiles):
        return core_body_us

    if ("head_group_size" in attn_detail and comp_res.attention_issue["mode"] == "mma"
            and strategy.movement_engine in {MovementEngine.BSM_DIRECT, MovementEngine.LDG_STS, MovementEngine.TMA_BULK}):
        shared = shared_panel_attention_service(
            profile, attn_detail, comp_res.attention_issue, st, strategy, st_occ, tmap,
            resolve_compute_unit_name("mma_auto", strategy), clk_ghz,
            sustained=spec.power_mode == PowerStateMode.THERMAL_SUSTAINED,
        )
        comp_res.attention_issue["shared_panel_attention_service"] = shared
        return max(core_body_us, shared["service_us"] + t_spill_us)
    if attn_detail["query_length"] != 1:
        return core_body_us

    key_tile = stage_tiles[st.active_axes[-1]]
    panel = serial_paged_panel_service(
        profile,
        attn_detail,
        comp_res.attention_issue,
        key_tile,
        clk_ghz,
        resolve_compute_unit_name("mma_auto", strategy),
        indirect=is_paged_stage,
    )
    core_body_us = max(core_body_us, panel["body_floor_us"])
    if (
        is_paged_stage
        and st.stage_id == "paged_online_simt"
        and strategy.pipeline_stages == 1
        and strategy.wait_policy == WaitPolicy.IMMEDIATE
    ):
        # The single-buffer schedule consumes a resident panel before issuing its
        # successor. Once scores are available, max, subtract, exp and FMA update the
        # preceding row state while competing row CTAs overlap waits with loads.
        per_cta_memory = mem_res.t_mem_net_us / max(1, st_occ.max_blocks_on_busiest_cu)
        carry_path = per_cta_memory + panel["interpanel_carry_us"]
        panel["single_buffer_memory_and_carry_us"] = carry_path
        core_body_us = max(core_body_us, carry_path)

    comp_res.attention_issue["serial_panel"] = panel
    if is_paged_stage and st.stage_id == "paged_online_simt":
        issue = simt_decode_service(
            profile, paged, comp_res.attention_issue, stage_tiles, st, strategy, st_occ, tmap
        )
        if issue:
            comp_res.attention_issue["direct_simt_service"] = issue
            mem_res.t_mem_net_us = max(mem_res.t_mem_net_us, issue["wave_read_issue_us"])
            comp_res.t_comp_net_us = max(comp_res.t_comp_net_us, issue["conversion_and_exp_service_us"])
            observation = profile.native_activity_envelope(strategy.block_threads, st_occ.grid_blocks)
            issue["empty_activity_observation"] = observation
            chain_us = (
                issue["finite_operand_chain"]["paged_train_us"]
                if issue["finite_operand_chain"]
                else 0.0
            )
            fold_us = (
                issue["orthogonal_fold"]["panel_exchange_and_exp_us"]
                if issue.get("orthogonal_fold")
                else 0.0
            )
            if issue["finite_operand_chain"] or issue.get("orthogonal_fold"):
                simt_body_us = (
                    observation["estimate_us"]
                    + max(chain_us, mem_res.t_mem_net_us, issue["streamed_bf16_fma_us"])
                    + fold_us
                    + t_spill_us
                )
                issue["composed_body_us"] = simt_body_us
                core_body_us = max(core_body_us, simt_body_us)
            else:
                core_body_us = max(
                    core_body_us,
                    mem_res.t_mem_net_us,
                    comp_res.t_comp_net_us,
                    issue["streamed_bf16_fma_us"],
                )

    # A cooperative shared panel fetches contiguous KV vectors and supplies
    # MMA operands from shared memory. Direct PV scalar LDGs belong only to
    # the register-operand schedule.
    if not is_paged_stage and strategy.movement_engine != MovementEngine.LSU_SCALAR_VEC:
        return core_body_us
    direct = direct_mma_panel_issue(
        profile, attn_detail, comp_res.attention_issue, stage_tiles, st.active_axes, strategy, st_occ, clk_ghz
    )
    if direct:
        mem_res.t_mem_net_us = max(mem_res.t_mem_net_us, direct["direct_operand_issue_us"])
        comp_res.t_comp_net_us = max(comp_res.t_comp_net_us, direct["one_cta_qk_pv_service_us"])
        observation = (
            profile.native_activity_envelope(strategy.block_threads, st_occ.grid_blocks)
            if is_new_kernel and is_paged_stage
            else None
        )
        if observation is not None:
            direct["empty_activity_observation"] = observation
        mma_body = (
            max(mem_res.t_mem_net_us, comp_res.t_comp_net_us)
            + (observation["estimate_us"] if observation is not None else 0.0)
            + t_spill_us
        )
        core_body_us = max(core_body_us, mma_body)
        comp_res.attention_issue["direct_operand_issue"] = direct
        if "head_group_size" in attn_detail:
            register = shared_panel_attention_service(
                profile, attn_detail, comp_res.attention_issue, st, strategy, st_occ, tmap,
                resolve_compute_unit_name("mma_auto", strategy), clk_ghz,
                sustained=spec.power_mode == PowerStateMode.THERMAL_SUSTAINED, direct_issue=direct,
            )
            comp_res.attention_issue["direct_score_panel_service"] = register
            core_body_us = max(core_body_us, register["service_us"] + t_spill_us)
    return core_body_us


def apply_specialized_dag_service(
    *,
    spec: KernelSpec,
    dag: AlgorithmicDAG,
    st: StageNode,
    strategy: StrategyPoint,
    st_occ: OccupancyMetrics,
    profile: HardwareProfile,
    traffic: Any,
    mem_res: Any,
    comp_res: Any,
    tmap: Dict[str, TensorContract],
    par_vol: int,
    red_vol: int,
    t_spill_us: float,
    t_pipe_fill_us: float,
    framework_body: bool,
    pointwise_requests: Optional[Dict[str, Any]],
    pull_svc: Optional[Dict[str, Any]],
    row_lookup: Optional[Dict[str, Any]],
    core_body_us: float,
    inclusive_stage_bodies: Set[str],
    empty_grid_floor_fn: Any,
    fused_row_primitive: Optional[dict],
    row_owners: dict,
    output_column_tile=None,
) -> Tuple[bool, Optional[Dict[str, Any]], Optional[Dict[str, Any]], float, float]:
    """Dispatch specialized single-kernel service models before the generic primitive path.

    Returns ``(handled, wave_reduction, pointwise_requests, core_body_us, t_pipe_fill_us)``.
    """
    wave_reduction = None
    if (not framework_body and st.kind == StageKind.REDUCTION_LOOP and len(st.primitive_ids) == 1
            and dag.dag_id != "row_resident_topk"):
        wave_reduction = wave_selection(profile, st, spec, strategy, st_occ, dag=dag)
        if wave_reduction:
            comp_res.work_by_unit = wave_reduction["issued_lane_slots_by_unit"]
            rates = wave_reduction["compute_service_by_unit_us"]
            comp_res.dominant_unit = max(rates, key=rates.get)
            if len(dag.stages) > 1:
                # The launch owner receives its empty activity envelope once.
                # Selection only owns its in-kernel service within this group.
                mem_res.t_mem_net_us = max(mem_res.t_mem_net_us, wave_reduction["issue_service_us"])
                comp_res.t_comp_net_us = max(comp_res.t_comp_net_us, wave_reduction["compute_service_us"])
                service = max(mem_res.t_mem_net_us, comp_res.t_comp_net_us, wave_reduction["dependent_path_us"])
                core_body_us = service + t_spill_us
                wave_reduction.update(in_kernel_service_us=service, body_us=core_body_us)
                return True, wave_reduction, pointwise_requests, core_body_us, t_pipe_fill_us

    if dag.dag_id == "row_resident_epilogue" and {"valu_f32", "shfl"} <= profile.compute.units.keys():
        wave_reduction = row_epilogue_service(spec.tags["row_resident_epilogue"], strategy, st_occ, profile)
        service = max(core_body_us, wave_reduction["dependent_path_us"], wave_reduction["shared_handoff_service_us"])
        core_body_us = wave_reduction["empty_kernel_body_us"] + service
        floor_us, _ = empty_grid_floor_fn(profile, strategy.block_threads, st_occ.grid_blocks)
        if floor_us > 0.0:
            floor_body_us = floor_us + wave_reduction["dependent_path_us"]
            if floor_body_us > core_body_us:
                core_body_us = floor_body_us
                wave_reduction["empty_grid_floor_us"] = floor_us
        wave_reduction.update(body_us=core_body_us, in_kernel_service_us=service)
        return True, wave_reduction, pointwise_requests, core_body_us, t_pipe_fill_us

    if dag.dag_id == "row_resident_topk" and {"valu_f32", "ialu_u32", "shfl"} <= profile.compute.units.keys():
        wave_reduction = row_topk_service(spec.tags["row_resident_topk"], strategy, st_occ, profile)
        comp_res.work_by_unit = wave_reduction["issued_work_by_unit"]
        comp_res.t_comp_net_us = wave_reduction["compute_service_us"]
        mem_res.t_mem_net_us = wave_reduction["memory_service_us"]
        core_body_us = wave_reduction["body_us"] + t_spill_us
        return True, wave_reduction, pointwise_requests, core_body_us, t_pipe_fill_us

    if dag.dag_id == "register_simt_contraction" and {"valu_f32", "vfma_f32", "ialu_u32", "shfl"} <= profile.compute.units.keys():
        wave_reduction = simt_contraction_service(spec.tags["simt_contraction"], strategy, st_occ, profile)
        if wave_reduction is not None:
            mem_res.t_mem_net_us = wave_reduction["memory_service_us"]
            mem_res.eff_hbm_bw_reported_gbs = wave_reduction["effective_bw_gbs"]
            comp_res.t_comp_net_us = wave_reduction["compute_service_us"]
            traffic.hbm_read_bytes = wave_reduction["read_bytes"]
            traffic.hbm_write_bytes = wave_reduction["write_bytes"]
            traffic.smem_rw_bytes = traffic.l2_only_bytes = t_pipe_fill_us = 0.0
            core_body_us = wave_reduction["body_us"] + t_spill_us
        return True, wave_reduction, pointwise_requests, core_body_us, t_pipe_fill_us

    if wave_reduction is not None:
        observation = profile.native_activity_envelope(strategy.block_threads, st_occ.grid_blocks)
        mem_res.t_mem_net_us = max(mem_res.t_mem_net_us, wave_reduction["issue_service_us"])
        comp_res.t_comp_net_us = max(comp_res.t_comp_net_us, wave_reduction["compute_service_us"])
        core_body_us = observation["estimate_us"] + max(
            mem_res.t_mem_net_us, comp_res.t_comp_net_us, wave_reduction["dependent_path_us"]
        ) + t_spill_us
        wave_reduction.update(body_us=core_body_us, empty_activity_observation=observation)
        return True, wave_reduction, pointwise_requests, core_body_us, t_pipe_fill_us

    row_input = (fused_row_primitive or {}).get("row_input")
    if (row_input and row_input["unit_stride"] and DType(row_input["dtype"]).is_floating and par_vol and red_vol
            and strategy.reduction_policy == ReductionPolicy.WAVE_SHUFFLE and strategy.split_k == 1):
        # The producer's physical load determines which values a lane carries through
        # the collective. The intermediate can be FP32 even for packed BF16 loads.
        shape = tuple(dag.axis_map()[a].extent for a in st.active_axes)
        input_stages = {e.src_stage_id for e in dag.edges if e.dst_stage_id == st.stage_id}
        source_widths = [tmap[a.tensor_name].dtype.bytes_exact for s in dag.stages
                         if row_owners.get(s.stage_id) is st and s.stage_id in input_stages
                         for a in s.accesses if a.access_mode == "read" and tmap[a.tensor_name].shape == shape]
        tiles = strategy.tile_dict()
        rows_per_cta = prod(min(tiles.get(a, 1), dag.axis_map()[a].extent) for a in st.active_axes[:-1])
        row = cta_row_reduction_service(
            profile, strategy, st_occ, primitive=fused_row_primitive["op"], rows=par_vol, columns=red_vol,
            input_element_bytes=max(source_widths, default=DType(row_input["dtype"]).bytes_exact),
            rows_per_cta=rows_per_cta, affine_weight=row_input["affine_weight"], affine_bias=row_input["affine_bias"],
            sustained=spec.power_mode == PowerStateMode.THERMAL_SUSTAINED, output_column_tile=output_column_tile)
        if row is not None:
            comp_res.work_by_unit = row["issued_work_by_unit"]
            comp_res.dominant_unit = max(row["issue_service_by_unit_us"], key=row["issue_service_by_unit_us"].get,
                                         default=comp_res.dominant_unit)
            comp_res.t_comp_net_us = max(row["compute_service_us"], row["dependent_path_us"])
            traffic.smem_rw_bytes += row["shared_write_bytes"] + row["shared_lane_read_bytes"]
            # A first operand loaded by this stage must arrive before the tree.
            # A separate producer stage already carries its own memory service.
            fetch_us = 0.0
            if fused_row_primitive["input_producers"][0] is None:
                if traffic.hbm_read_bytes:
                    fetch_us = profile.memory.hbm_zero_load_latency_ns / 1000
                elif traffic.l2_only_bytes:
                    fetch_us = profile.memory.l2_hit_latency_ns / 1000
            row["first_operand_latency_us"] = fetch_us
            core_body_us = max(core_body_us, row["service_us"] + t_spill_us,
                               fetch_us + row["dependent_path_us"] + t_spill_us)
            return True, row, pointwise_requests, core_body_us, t_pipe_fill_us

    if strategy.reduction_policy == ReductionPolicy.WAVE_PER_ROW:
        tensor = next(tmap[a.tensor_name] for a in st.accesses if a.access_mode == "read")
        layout = list(zip(tensor.shape[:-1], tensor.physical_strides[:-1]))
        destination = next(tmap[a.tensor_name] for a in st.accesses if a.access_mode == "write")
        base_alignments = tensor.alignment_bytes, destination.alignment_bytes
        wave_reduction = wave_row_service(
            profile,
            strategy,
            st_occ,
            par_vol,
            red_vol,
            row_primitive(spec, dag),
            layout,
            base_alignments,
            spec.tags.get("row_map_reduction") if dag.dag_id == "wave_map_reduction" else None,
        )
        # The concrete path has no shared reduction, external dispatch descriptor, or K pipeline.
        mem_res.t_mem_net_us = max(wave_reduction["memory_service_us"], wave_reduction["issue_service_us"])
        mem_res.eff_hbm_bw_reported_gbs = wave_reduction["effective_bw_gbs"]
        comp_res.t_comp_net_us = wave_reduction["compute_service_us"]
        traffic.hbm_read_bytes, traffic.hbm_write_bytes = wave_reduction["read_bytes"], wave_reduction["write_bytes"]
        traffic.smem_rw_bytes = traffic.l2_only_bytes = t_pipe_fill_us = 0.0
        core_body_us = wave_reduction["body_us"] + t_spill_us
        return True, wave_reduction, pointwise_requests, core_body_us, t_pipe_fill_us

    if dag.dag_id == tiled_transpose.DAG_ID:
        pointwise_requests = tiled_transpose.shared_service(spec, dag, strategy, st_occ, profile)
        observation = profile.native_activity_envelope(strategy.block_threads, st_occ.grid_blocks)
        pointwise_requests["empty_activity_observation"] = observation
        mem_res.t_mem_net_us = pointwise_requests["service_us"]
        mem_res.eff_hbm_bw_reported_gbs = pointwise_requests["effective_read_write_bw_gbs"]
        traffic.smem_rw_bytes = pointwise_requests["global_read_bytes"] * 2
        core_body_us = max(mem_res.t_mem_net_us, comp_res.t_comp_net_us) + observation["estimate_us"] + t_spill_us
        return True, wave_reduction, pointwise_requests, core_body_us, t_pipe_fill_us

    if pull_svc:
        t_pipe_fill_us = 0.0
        core_body_us = pull_svc["body_us"] + t_spill_us
        return True, wave_reduction, pointwise_requests, core_body_us, t_pipe_fill_us

    if pointwise_requests:
        # The checked native mappings have their own empty activity observation;
        # the framework eager floor below describes another executable.
        observation = profile.native_activity_envelope(strategy.block_threads, st_occ.grid_blocks)
        pointwise_requests["empty_activity_observation"] = observation
        core_body_us += observation["estimate_us"]
        return True, wave_reduction, pointwise_requests, core_body_us, t_pipe_fill_us

    if row_lookup and "primitive_activity_us" in row_lookup and not framework_body:
        core_body_us = max(core_body_us, row_lookup["primitive_activity_us"])
        return True, wave_reduction, pointwise_requests, core_body_us, t_pipe_fill_us

    if (
        not framework_body
        and st.kind == StageKind.REDUCTION_LOOP
        and strategy.reduction_policy == ReductionPolicy.SPLIT_K_DETERMINISTIC
        and strategy.split_k > 1
    ):
        stage1_work = max(0.0, core_body_us - traffic.split_merge_us)
        stage1_env = float(profile.native_activity_envelope(strategy.block_threads, st_occ.grid_blocks)["estimate_us"])
        stage1_floor, _ = empty_grid_floor_fn(profile, strategy.block_threads, st_occ.grid_blocks)
        stage1_cold_us = (profile.memory.hbm_zero_load_latency_ns + 2.0 * profile.memory.l2_hit_latency_ns) * 1e-3
        stage1_body_us = max(
            (stage1_floor + stage1_cold_us) if stage1_floor > 0.0 else 0.0,
            stage1_env + stage1_work + stage1_cold_us,
        )
        core_body_us = stage1_body_us + traffic.split_merge_us
        inclusive_stage_bodies.add(st.stage_id)
        return True, wave_reduction, pointwise_requests, core_body_us, t_pipe_fill_us

    return False, wave_reduction, pointwise_requests, core_body_us, t_pipe_fill_us
