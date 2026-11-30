"""Executable BF16 matrix accumulation schedules and their instruction/resource ledgers."""
from dataclasses import replace
from math import ceil

from ..schemas.types import DType, MemoryLayout, MovementEngine, StageKind, SwizzleMode, WaitPolicy, WaveRoleMode
from .stage_graph import resolve_stage_axes


def programs_for(profile):
    return (profile.compute.matrix_load_issue or {}).get("arithmetic_programs", {})


def _operand_layout(spec, dag):
    if len(dag.stages) != 1 or dag.stages[0].kind != StageKind.MMA_LOOP:
        return None
    stage = dag.stages[0]
    if stage.stage_id in spec.tags.get("compiled_matrix_loops", {}):
        # This input describes a particular compiled loop and its issue counts.
        return None
    parallel, reduction = resolve_stage_axes(dag, stage)
    if len(parallel) != 2 or len(reduction) != 1 or len(stage.accesses) != 3:
        return None
    work = stage.op_counts.per_iter_ops
    if work not in ({"mma_auto": 2}, {"mma_bf16": 2}):
        return None
    m, n = parallel
    k, = reduction
    expected_layouts = [
        ("read", {m.name: k.extent, k.name: 1}),
        ("read", {n.name: k.extent, k.name: 1}),
        ("write", {m.name: n.extent, n.name: 1}),
    ]
    tensors = spec.tensor_map()
    for access in stage.accesses:
        tensor = tensors.get(access.tensor_name)
        if (tensor is None or tensor.dtype != DType.BF16 or len(tensor.shape) != 2
                or len(access.indexed_axes) != 2 or access.is_indirect_gather):
            return None
        strides = tensor.physical_strides
        if strides is None:
            inner = tensor.stride_elements
            if tensor.layout == MemoryLayout.ROW_MAJOR:
                strides = (tensor.shape[1] * inner, inner)
            elif tensor.layout == MemoryLayout.COL_MAJOR:
                strides = (inner, tensor.shape[0] * inner)
            else:
                return None
        layout = dict(zip(access.indexed_axes, strides))
        match = next((pair for pair in expected_layouts
                      if pair[0] in access.access_mode and pair[1] == layout), None)
        if match is None:
            return None
        expected_layouts.remove(match)
    return (m, n, k) if not expected_layouts else None


def arithmetic_candidates(spec, dag, points, programs):
    if not programs or not (axes := _operand_layout(spec, dag)):
        return []
    k = axes[-1]
    # The explicit panel lowerer emits 16-byte transfers, full K16 MMA
    # fragments and one of these two physical (un-padded) shared layouts.
    supported = [p for p in points if p.mul_dtype == DType.BF16 and p.acc_dtype == DType.FP32
                 and p.split_k == 1 and p.wave_role_mode == WaveRoleMode.SAME_WAVE
                 and p.vector_width_bytes == 16 and p.tile_dict()[k.name] % 16 == 0
                 and p.swizzle_mode in (SwizzleMode.NONE, SwizzleMode.GLOBAL_SRC_XOR)
                 and (p.pipeline_stages == 1 or p.wait_policy == WaitPolicy.DEFERRED)
                 and p.movement_engine in (MovementEngine.BSM_DIRECT, MovementEngine.LDG_STS)]
    extra = [replace(point, matrix_accumulation=mode)
             for point in supported for mode in programs["fragment_modes"]]
    if split := programs.get("cta_split_k"):
        # These are microkernel tile constants in the executable's ABI. Grid
        # counts and tail predicates depend only on the supplied tensor extents.
        # The compiled split-kernel pads its K tail. It can run even when the
        # abstract output-owner tiler did not suggest a complete K16 fragment.
        base = next((p for p in points if p.movement_engine == MovementEngine.BSM_DIRECT
                     and p.mul_dtype == DType.BF16 and p.acc_dtype == DType.FP32 and p.split_k == 1), None)
        if base is not None:
            tile = tuple((axis.name, extent) for axis, extent in zip(axes, split["tile_mnk"]))
            for span in split["segment_panels"]:
                extra.append(replace(base, tile_sizes=tile, block_threads=split["threads"], group_m=1,
                                     pipeline_stages=1, panel_group_size=1, wait_policy=WaitPolicy.IMMEDIATE,
                                     wave_role_mode=WaveRoleMode.SAME_WAVE,
                                     vector_width_bytes=16, swizzle_mode=SwizzleMode.GLOBAL_SRC_XOR,
                                     matrix_accumulation="cta_split_k", cta_k_groups=split["k_groups"],
                                     cta_k_segment_panels=span))
    return list(dict.fromkeys(extra))


def arithmetic_ledger(ledger, point, profile, occ, unit, k_extent, sustained):
    mode = point.matrix_accumulation
    if mode == "mma_carry":
        return
    valu = profile.compute.units["valu_f32"]
    clock = profile.quota.active_clock_mhz_sustained if sustained else profile.quota.active_clock_mhz_burst
    rate = valu.peak_rate_tops_sustained if sustained else valu.peak_rate_tops_burst
    active = occ.active_cu_count / profile.quota.cu_count
    stage = dict(schedule=mode, cta_k_groups=point.cta_k_groups, segment_panels=point.cta_k_segment_panels)
    if mode == "cta_split_k":
        from .prefix_scan import barrier_pair_us

        program = programs_for(profile)["cta_split_k"]
        tm, tn, tk = program["tile_mnk"]
        waves = program["k_groups"]
        grid = ledger["grid_blocks"]
        panels = ceil(k_extent / tk)
        segments = ceil(panels / point.cta_k_segment_panels)
        frag_m, frag_n, frag_k = unit.mma_tile_mnk
        atoms = (tm // frag_m) * (tn // frag_n)
        steps = tk // frag_k
        # The materialized implementation consumes complete zero-padded panels
        # and publishes the two equal column halves through one scratch region.
        mma_per_cta = atoms * steps * panels
        reads_per_cta = (tm // frag_m + tn // frag_n) * (tk // 32) * panels
        vector_exchanges = grid * segments * tm * tn * waves // (ledger["wave_size"] * 4)
        exchanged_bytes = vector_exchanges * ledger["wave_size"] * 16
        extra_adds = grid * segments * tm * tn * waves
        barrier_pair = barrier_pair_us(profile, point.block_threads, grid)
        barrier_us = (barrier_pair or 0.0) * 2 * segments
        mma_depth = panels * steps // waves
        # Three ordered additions combine four waves and a fourth adds this
        # segment to the previous result. Only this chain is mandated.
        chain_us = (mma_depth * unit.true_latency_ticks + segments * waves * valu.true_latency_ticks) / clock
        shared_rate = 1000 * profile.memory.shared_bank_free_bw_gbs * active
        shared_us = 2 * exchanged_bytes / shared_rate
        ledger.update(mma_wave_instructions=grid * mma_per_cta, max_mma_wave_instructions_per_cta=mma_per_cta,
                      longest_accumulator_chain=mma_depth, independent_accumulator_fragments_per_cta=atoms * waves)
        old_feed = ledger.get("shared_operand_issue", {})
        packed = old_feed.get("feed_candidates", {}).get("lds128", {})
        previous_reads = packed.get("wave_reads")
        total_reads = grid * reads_per_cta
        new_service = total_reads * ledger["wave_size"] * 16 / shared_rate
        if previous_reads and "service_us" in packed:
            # Apply the calibrated instruction service to this program's real
            # operand count. Bytes/transactions of the final exchange stay separate.
            new_service = max(new_service, packed["service_us"] * total_reads / previous_reads)
        ledger["shared_operand_issue"] = dict(source=old_feed.get("source"), selected_feed="lds128",
            feed_candidates={"lds128": dict(wave_reads=total_reads, service_us=new_service)},
            service_us=new_service, scope="Real K32-paired loads. The shared-bank-free rate supplies a lower "
                                          "bound when the packed issue increment has no calibrated service.")
        ledger["cta_k_partition"] = dict(selected_mapping="within_cta_k", k_groups=waves,
                                        selected_cross_wave_exchanges=segments * 2,
                                        timing_status="explicit_program_resource_bound")
        # All of this panel's BSM requests are issued before one arrive. Its
        # ready time already comes from the explicit producer ledger. It cannot
        # incur one more HBM latency for each abstract transfer round. The
        # mandatory operand consumption of a single CTA cannot overlap the
        # next overwrite of its only slot.
        producer = ledger.get("hot_producer_windows", {})
        serial_ns = producer.get("one_cta_ns_per_full_panel", {}).get("serial")
        full_panels = k_extent // tk
        issue_per_cta = new_service * active * profile.quota.cu_count / grid
        producer_per_cta = full_panels * (serial_ns or 0.0) / 1000
        panel_chain = producer_per_cta + max(issue_per_cta, mma_depth * unit.true_latency_ticks / clock)
        ledger["panel_window_service_us"] = max(ledger["panel_window_service_us"], panel_chain)
        ledger["explicit_single_bank_ready"] = bool(serial_ns)
        stage.update(issued_panel_requests_before_wait=ledger["full_panel_bsm_wave_requests"],
                     one_cta_full_producer_us=producer_per_cta, one_cta_operand_issue_us=issue_per_cta,
                     single_bank_dependency_us=panel_chain, segment_count=segments,
                     padded_mma_wave_instructions=grid * mma_per_cta,
                     packed_operand_reads=total_reads, exchange_lds128=vector_exchanges,
                     exchange_sts128=vector_exchanges, exchange_bytes_each_direction=exchanged_bytes,
                     extra_cta_barriers=4 * segments, barrier_pair_us=barrier_pair,
                     cross_wave_shared_service_us=shared_us, barrier_service_us=barrier_us,
                     registers_per_thread=occ.live_registers_per_thread,
                     allocated_scratch_and_panel_bytes=program["shared_bytes"],
                     kernel_source=program["source"], physical_library=program["library"],
                     scope="K32 interleaved across waves; half-column exchanges. Scratch bandwidth and barrier time "
                           "are resource bounds; interleaved independent MMA and the shared exchange may overlap.")
    else:
        steps_per_sum = ledger["longest_accumulator_chain"]
        operations = {"k16_fp32_add": 1, "k16_kahan": 4}[mode]
        frag_m, frag_n, _ = unit.mma_tile_mnk
        extra_adds = ledger["mma_wave_instructions"] * frag_m * frag_n * operations
        chain_us = (unit.true_latency_ticks + steps_per_sum * operations * valu.true_latency_ticks) / clock
        ledger["longest_accumulator_chain"] = 1
        barrier_us = shared_us = 0.
        stage.update(zero_accumulator_mma=True, valu_instructions_per_output_per_fragment=operations,
                     extra_cta_barriers=0, scope="The K16 MMA starts from zero; FP32 VALU carries the sum. "
                     "The estimate separates VALU throughput and the ordered per-output dependency.")
    issue_us = extra_adds / (rate * 1e6 * active)
    stage.update(extra_fp32_add_or_sub=extra_adds, extra_valu_issue_us=issue_us,
                 accumulator_dependency_us=chain_us,
                 service_floor_us=max(issue_us, chain_us, shared_us, barrier_us))
    ledger["arithmetic_schedule"] = stage
