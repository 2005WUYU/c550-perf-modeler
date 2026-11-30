"""Exact-lattice FP32 wave reductions for routed BF16 projection with an optional route weight."""

from fractions import Fraction
from math import ceil

from .roundoff import scalar_fma_bound
from .matrix_issue import _load_rate


def exact_lattice(d, request):
    # Every tree partial sums a subset of the dot. Unlike a general sequential FMA error bound,
    # this proof needs every subset and the optional weight product to be exactly representable.
    maxima = request.get("operand_abs_max")
    exponent = request.get("operand_quantum_log2")
    if maxima is None or exponent is None or scalar_fma_bound(d["k"], request) != 0:
        return None
    subtotal = d["k"] * Fraction(str(maxima[0])) * Fraction(str(maxima[1]))
    step = sum(exponent)
    if subtotal / Fraction(2) ** step > 2**24:
        return None
    if d["weighted"]:
        if (
            "route_weight_abs_max" not in request
            or "route_weight_quantum_log2" not in request
        ):
            return None
        scale = Fraction(str(request["route_weight_abs_max"]))
        scale_step = request["route_weight_quantum_log2"]
        if scale < 0 or type(scale_step) is not int or scale_step < -126:
            return None
        subtotal *= scale
        step += scale_step
    if (
        step < -126
        or subtotal / Fraction(2) ** step > 2**24
        or subtotal >= (2 - Fraction(1, 128)) * 2**127
    ):
        return None
    return dict(
        upper_abs_error=0,
        reference=request["reference"],
        exact_partial_sum_grid_log2=step,
        largest_scaled_integer=int(subtotal / Fraction(2) ** step),
        implementation="per-lane FP32 FMA, wave shuffle/add, exact optional FP32 scaling and RN-even BF16 store",
    )


def candidates(d, profile, row_block, group_lengths, proof, grid_body):
    q, mem, units = profile.quota, profile.memory, profile.compute.units
    width = q.wave_size
    a, k, n = d["assignments"], d["k"], d["n"]
    padded = sum(ceil(m / row_block) * row_block for m in group_lengths)
    active = sum(m > 0 for m in group_lengths)
    read = 2 * (active * n * k + d["m"] * k) + (4 * a if d["weighted"] else 0)
    write = 2 * a * n
    trips = ceil(k / width)
    stages = (width - 1).bit_length()
    rates = (
        (profile.compute.matrix_load_issue or {})
        .get("requests_per_us", {})
        .get("ldg", {})
    )
    options = []
    for warps in (1, 2, 4):
        cols = ceil(n / warps)
        grid = d["capacity"] * cols
        work_waves = a * n
        row_guards = grid * warps
        # Source issues a pad load per wave, then a route load per live packed wave;
        # valid outputs additionally load their expert, A and W. Reused values may hit in cache.
        packed_reads = row_guards + padded * cols * warps + work_waves
        bf16_reads = 2 * trips * work_waves
        weight_reads = work_waves if d["weighted"] else 0
        global_reads = packed_reads + bf16_reads + weight_reads
        threads = warps * width
        # Enough grids can fill the machine; VTG occupancy uses the hardware block/wave capacity.
        resident_blocks = min(
            ceil(grid / q.cu_count), q.max_blocks_per_cu, q.max_waves_per_cu // warps
        )
        resident_waves = resident_blocks * warps
        issue = 0
        for byt, count in ((2, bf16_reads), (4, packed_reads + weight_reads)):
            if str(byt) in rates:
                rate, _ = _load_rate(rates[str(byt)], resident_waves)
                issue += count / rate
        waves_on_cu = ceil(grid / (q.cu_count * resident_blocks))
        ticks = trips * units["vfma_f32"].true_latency_ticks + stages * (
            units["shfl"].true_latency_ticks + units["valu_f32"].true_latency_ticks
        )
        dependence = (
            ticks
            / q.active_clock_mhz_burst
            * max(1, ceil(a * cols / (q.cu_count * resident_blocks)))
        )
        # Each wave reads one contiguous K segment of each operand per trip.
        panel = 4 * a * n * k
        resources = {
            "cold_compulsory_read": read / (1000 * mem.hbm_peak_bw_read_only_vec4_gbs),
            "result_store": write / (1000 * mem.hbm_peak_bw_write_only_gbs),
            "l2_panel_supply": panel / (1000 * mem.l2_hot_read_bw_gbs),
            "global_instruction_issue": issue,
            "fma_work": 2 * a * n * k / (1e6 * units["vfma_f32"].peak_rate_tops_burst),
            "register_dependency": dependence,
        }
        body = grid_body(profile, threads, grid, max(resources.values()))
        options.append(
            dict(
                name=f"fma_wave_columns_{warps}",
                arithmetic="exact_wave_fma32",
                block_m=row_block,
                block_n=warps,
                block_k=width,
                warps=warps,
                stages=1,
                launch_grid_ctas=grid,
                active_grid_ctas=a * cols,
                block_threads=threads,
                packed_rows=padded,
                row_block=row_block,
                wave_load_requests=global_reads,
                cta_panel_read_bytes=panel,
                packed_metadata_bytes=4 * packed_reads,
                mma_us=0,
                work_flops=2 * a * n * k,
                budget_us=resources,
                residency_waves=waves_on_cu,
                cold_compulsory_read_bytes=read,
                proof=proof,
                predicted_us=body,
            )
        )
    return options


def bind_routed_precision(spec):
    """Describe a wave tree separately from the packed expert MMA graph in the public spec."""
    from dataclasses import replace
    from ..schemas.kernel_schema import StageOpCounts
    from ..schemas.types import StageKind

    request = spec.tags.get("dot_roundoff")
    d = spec.tags.get("routed_experts", {})
    if not request or d.get("kind") != "projection" or not exact_lattice(d, request):
        return
    ident = "routed_fma32_wave_tree"
    if any(dag.dag_id == ident for dag in spec.candidate_dags):
        return
    source = spec.candidate_dags[0]
    stages = [
        replace(
            stage,
            kind=StageKind.REDUCTION_LOOP,
            reduction_axes=("contract",),
            op_counts=StageOpCounts(
                per_iter_ops={"vfma_f32": 2},
                serial_dep_unit="vfma_f32",
                serial_dep_steps_per_iter=1,
                logical_flops_per_iter=2,
            ),
        )
        if stage.stage_id == "gathered_expert_dot"
        else stage
        for stage in source.stages
    ]
    spec.candidate_dags.append(
        replace(
            source,
            dag_id=ident,
            name="按路由直接读取的逐项 FP32 FMA 与 wave 归约",
            stages=stages,
        )
    )
