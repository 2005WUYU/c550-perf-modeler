"""Inclusive scan with a wave-owned row or a CTA-owned row and shared wave totals."""
from dataclasses import asdict
from math import ceil, prod
from statistics import median

from ..schemas.kernel_schema import StageBreakdown
from ..schemas.types import DType
from .memory_model import lookup_stride_retention


def shuffle_levels(length):
    return (max(1, length) - 1).bit_length()


def barrier_pair_us(profile, threads, blocks):
    """Use only the scaffold/CTA-barrier difference at the same block width."""
    calibrated = profile.transient_observations("cta_barrier_pairs", block_threads=threads)
    if calibrated:
        by_grid = {r["conditions"]["grid_ctas"]:[r["activity_median_us"]["barrier_pair"]] for r in calibrated}
        return interpolate_barrier_grid(by_grid,blocks,profile.quota.cu_count)
    samples = profile.transient_observations("panel_handoff", block_threads=threads)
    by_grid = {}
    for row in samples:
        c = row["conditions"]
        # Divide a measured sequence by its number of ready/reuse barrier pairs.
        delta = row["paired_delta_us"].get("barrier - scaffold")
        if delta is not None:
            by_grid.setdefault(c["grid_ctas"], []).append(delta / c["panels"])
    return interpolate_barrier_grid(by_grid,blocks,profile.quota.cu_count)


def interpolate_barrier_grid(by_grid,blocks,cu_count):
    if not by_grid:
        return None
    points = sorted((grid, max(0, median(v))) for grid,v in by_grid.items())
    grid = min(blocks, cu_count)
    for (a,u),(b,v) in zip(points, points[1:]):
        if a <= grid <= b:
            return u + (v-u)*(grid-a)/(b-a)
    return min(points, key=lambda pair:abs(pair[0]-grid))[1]


def scan_schedules(contract, profile, minimum_acc=None):
    shape = contract["shape"] or [1]
    axis = contract["dim"]
    length, rows = shape[axis], prod(shape[:axis] + shape[axis+1:])
    inputs, outputs = DType(contract["input_dtype"]), DType(contract["output_dtype"])
    # PyTorch casts the input to the requested result dtype before the scan.
    # Narrow float outputs still admit FP32 accumulation and one final conversion.
    acc = (DType.FP32 if outputs in (DType.FP16,DType.BF16) else outputs)
    if minimum_acc is not None and acc.is_floating == minimum_acc.is_floating:
        acc = max((acc,minimum_acc), key=lambda dtype:dtype.precision_rank)
    unit = ("valu_f64" if acc == DType.FP64 else "valu_f32") if acc.is_floating else "ialu_u32"
    q, mem, units = profile.quota, profile.memory, profile.compute.units
    w = q.wave_size
    if length == 0 or rows == 0:
        return {"selected":None, "empty":True, "candidates":[], "conditional":[]}
    needed = {"shfl", unit} if length > 1 else set()
    if inputs != outputs or acc != outputs:
        needed.add("cvt")
    if missing := sorted(needed - units.keys()):
        return {"selected":None, "empty":False, "candidates":[], "conditional":[{"missing_units":missing}]}
    words = ceil(acc.bits/32)
    rd, wr = rows*length*inputs.bytes_exact, rows*length*outputs.bytes_exact
    rs = (contract["input_strides"] or [1])[axis]
    ws = (contract["output_strides"] or [1])[axis]
    rret = lookup_stride_retention(mem.read_stride_retention_lut, 1, rs if length > 1 else 1)
    wret = lookup_stride_retention(mem.write_stride_retention_lut, 1, ws if length > 1 else 1)
    bandwidth = mem.hbm_peak_bw_1r1w_scalar_gbs
    global_cycles = max(1, ceil(rows / (q.cu_count*q.max_blocks_per_cu)))
    candidates, conditional = [], []
    waves = 1
    # A single wave can scan the complete wave-total vector of this CTA.
    while waves <= min(w,q.max_threads_per_block//w):
        threads = waves*w
        chunks = ceil(length/threads)
        first_levels = shuffle_levels(min(length,w))
        merge_levels = shuffle_levels(waves)
        # Issued lane slots, including masked lanes. One word-wide shuffle per
        # accumulator word; carried 64-bit integer adds need low+carry/high.
        leaf_rounds = chunks*waves*first_levels
        root_rounds = chunks*merge_levels
        carry_shuffles = chunks-1 if waves == 1 else 0
        shuffles = (leaf_rounds + root_rounds + carry_shuffles)*words
        shared_offset_adds = chunks*(waves-1) if waves > 1 else 0
        carry_adds = (chunks-1)*waves
        add_word_ops = words if not acc.is_floating else 1
        work = {"shfl": rows*w*shuffles, unit:rows*w*(leaf_rounds+root_rounds+shared_offset_adds+carry_adds)*add_word_ops}
        casts = int(inputs != outputs) + 2*int(outputs != acc)
        if casts:
            work["cvt"] = rows*w*ceil(length/w)*casts
        # Distinct w-wide reductions and row CTAs can issue concurrently.
        fraction = min(rows,q.cu_count)/q.cu_count * min(waves,q.subcores_per_cu)/q.subcores_per_cu
        compute = max((count/(units[k].peak_rate_tops_burst*fraction*1e6)
                       for k,count in work.items() if count), default=0.0)
        inflight = min(rows, q.cu_count*q.max_blocks_per_cu)*min(threads,length)*inputs.bytes_exact
        # The strided-stream probe already measures achieved throughput. A
        # sparse wave can have both poor coalescing and little in flight; one
        # bottleneck limits the transfer, so avoid multiplying the two penalties.
        stride_service = (rd/rret+wr/wret)/(1000*bandwidth)
        inflight_service = (rd+wr)/(1000*bandwidth) * (1+mem.littles_law_half_sat_bytes/inflight)
        transfer = max(stride_service, inflight_service)
        shuffle_ticks = units["shfl"].true_latency_ticks if shuffles else 0
        add_ticks = units[unit].true_latency_ticks*add_word_ops if length > 1 else 0
        ticks = (first_levels+merge_levels)*chunks*(shuffle_ticks+add_ticks)
        ticks += (chunks-1)*((shuffle_ticks if waves == 1 else 0)+add_ticks)
        ticks += chunks*add_ticks if waves > 1 else 0
        # The first load must return. Independent row CTAs can cover later loads.
        dependent = global_cycles*(mem.hbm_zero_load_latency_ns/1000 + ticks/q.active_clock_mhz_burst)
        # Each chunk hands wave totals to a leader wave and sends offsets back.
        # The entry barrier of the next chunk protects shared-buffer reuse.
        barriers = 0 if waves == 1 else 2*chunks + chunks-1
        pair = barrier_pair_us(profile,threads,rows) if barriers else 0
        shared = 0 if waves == 1 else rows*chunks*waves*acc.bytes_exact*4
        sync = global_cycles*barriers*(pair or 0)/2
        dependent += sync
        envelope = profile.native_activity_envelope(threads,rows)
        service = max(transfer,compute,dependent,shared/(1000*mem.shared_bank_free_bw_gbs))
        plan = {"method":"wave_register" if waves==1 else "cta_shared", "waves_per_row":waves,
                "block_threads":threads,"grid_blocks":rows,"axis_length":length,"axis":axis,
                "scan_input_stride":rs,"scan_output_stride":ws,"chunks_per_row":chunks,
                "leaf_shuffle_levels":first_levels,"wave_total_shuffle_levels":merge_levels,
                "shuffle_word_count":words,"barriers_per_row":barriers,
                "barrier_pair_estimate_us":pair,"acc_dtype":acc.value,"issued_lane_slots":work,
                "read_bytes":rd,"write_bytes":wr,"shared_bytes":shared,"wave_load_requests":rows*ceil(length/w),
                "global_intermediate_bytes":0,"compute_service_us":compute,"memory_service_us":transfer,
                "dependent_path_us":dependent,"empty_activity":envelope,"body_us":envelope["estimate_us"]+service}
        if pair is None:
            plan["reason"]="CTA barrier-pair observation missing for this thread count"
            plan["resource_estimate_without_barriers_us"]=plan.pop("body_us")
            conditional.append(plan)
        else:
            candidates.append(plan)
        if threads >= length:
            break
        waves *= 2
    # A hierarchical scan gives long rows work on multiple CTAs. The total array
    # is scanned recursively; a separate uniform-add launch follows each level.
    if length > q.max_threads_per_block:
        levels, n = [], length
        while n > q.max_threads_per_block:
            n = ceil(n/q.max_threads_per_block)
            levels.append(n)
        conditional.append({"method":"global_block_totals","totals_per_row_by_level":levels,
                            "global_totals_bytes":rows*sum(levels)*acc.bytes_exact,"launches":2*len(levels)+1,
                            "reason":"block-total scan and offset-application service not yet priced"})
    return {"selected":min(candidates,key=lambda x:x["body_us"]) if candidates else None,
            "empty":False,"candidates":candidates,"conditional":conditional}


def scan_stage_cost(st, schedules, launch, profile):
    best = schedules["selected"]
    if schedules["empty"]:
        best = {"method":"empty","grid_blocks":0,"read_bytes":0,"write_bytes":0,"shared_bytes":0,
                "memory_service_us":0,"compute_service_us":0,"body_us":0,"issued_lane_slots":{}}
        launch = 0
    if best is None:
        raise NotImplementedError(f"Unpriced prefix-scan units: {schedules['conditional']}")
    size = best["read_bytes"] + best["write_bytes"]
    service = best["memory_service_us"]
    return StageBreakdown(stage_id=st.stage_id,stage_name=st.name,hbm_bytes=size,l2_bytes=0,
            smem_bytes=best["shared_bytes"],spill_bytes=0,effective_hbm_bw_gbs=size/(service*1000) if service else 0,
            l2_hit_ratio=0,mem_net_us=service,comp_net_us=best["compute_service_us"],atomic_net_us=0,
            comm_net_us=0,spill_penalty_us=0,pipe_fill_drain_us=0,launch_sync_us=launch,
            stage_total_us=round(launch+best["body_us"],3),arithmetic_intensity_flop_per_byte=0,
            dominant_compute_unit="inclusive_scan",grid_blocks=best["grid_blocks"],
            active_compute_units=min(profile.quota.cu_count,best["grid_blocks"]),work_by_unit=best["issued_lane_slots"],
            device_kernel_launches=int(not schedules["empty"]),prefix_scan=schedules)

def public_scan_report(profile, spec, result):
    """Advertise the row ownership selected by the scan solver at the public source entry."""
    nodes = [st for st in spec.candidate_dags[0].stages if st.prefix_scan is not None]
    surveys = [scan_schedules(st.prefix_scan,profile,spec.numerical_contract.min_acc_dtype) for st in nodes]
    if any(not data["empty"] and data["selected"] is None for data in surveys):
        return {**result,"prediction_status":"conditional_prefix_scan","prefix_scans":surveys,
                "optimal_us":None,"predicted_us":None,"device_body_us":None,"reference_us":None,
                "candidate_graphs":{},"selected":None,"body_scope":"缺少相应精度的扫描指令测量。"}
    if len(spec.tags["primitive_contracts"]) != 1:
        return None
    survey, = surveys
    dispatch = 0.0 if survey["empty"] else profile.quota.launch_overhead_device_us
    stage = scan_stage_cost(nodes[0],survey,dispatch,profile)
    best = survey["selected"] or {"method":"empty","block_threads":0,"grid_blocks":0}
    body = round(stage.stage_total_us-dispatch,3)
    def name(plan):
        return f"{plan['method']}_{plan['block_threads']}"
    return {**result,"prediction_status":"priced_prefix_scan","optimal_us":stage.stage_total_us,
            "predicted_us":stage.stage_total_us,"device_body_us":body,"reference_us":None,
            "prefix_scans":surveys,
            "eager_reference":{"path":"unpriced_framework_dispatch","device_body_us":None,"predicted_us":None,"stages":[]},
            "body_scope":"已定价的单行 wave 与 CTA 策略中最低的设备活动估计。其他合法分解及缺少的微探针见 conditional。",
            "search":{"objective":"minimum_same_stream_latency","evaluated_candidates":len(survey["candidates"])},
            "selected":{"dag":name(best),"strategy":{"block_threads":best["block_threads"],
                        "waves_per_row":best.get("waves_per_row",0),"scan":best["method"]},
                        "occupancy":{"grid_blocks":best["grid_blocks"]},"stages":[{**asdict(stage),
                        "primitive_ids":[nodes[0].primitive_ids[0]]}],"input_dependencies":[]},
            "candidate_graphs":{name(p):p["body_us"]+dispatch for p in survey["candidates"]}}
