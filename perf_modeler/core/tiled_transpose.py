"""A shared tile exchanges the contiguous input and output axes of a matrix copy."""

from dataclasses import replace

from ..schemas.types import MovementEngine, StageKind, SwizzleMode, WaitPolicy, WaveRoleMode
from .prefix_scan import barrier_pair_us

DAG_ID = "shared_tile_transpose"
# Each active lane copies one word. The shared row padding is one word too.
WORD_BYTES = 4


def operand_pair(dag, tensors):
    if dag.edges or len(dag.stages) != 1:
        return None
    (stage,) = dag.stages
    if (
        stage.kind != StageKind.SIMT_LOOP
        or len(stage.active_axes) != 2
        or stage.reduction_axes
        or stage.op_counts.per_iter_ops
        or len(stage.accesses) != 2
    ):
        return None
    operands = {}
    for access in stage.accesses:
        if (
            access.indexed_axes != stage.active_axes
            or access.is_indirect_gather
            or access.halo_pad_per_tile
            or access.elements_per_point != 1
            or access.access_mode not in ("read", "write")
            or access.tensor_name not in tensors
        ):
            return None
        operands[access.access_mode] = tensors[access.tensor_name]
    if operands.keys() != {"read", "write"}:
        return None
    src, dst = operands["read"], operands["write"]
    if (
        src.shape != dst.shape
        or len(src.shape) != 2
        or src.dtype != dst.dtype
        or not src.physical_strides
        or not dst.physical_strides
        or src.dtype.bytes_exact != WORD_BYTES
    ):
        return None
    rows, columns = src.shape
    if (
        min(rows, columns) <= 1
        or src.physical_strides[0] != 1
        or src.physical_strides[1] < rows
        or dst.physical_strides[1] != 1
        or dst.physical_strides[0] < columns
    ):
        return None
    return src, dst


def candidate(dag, tensors):
    pair = operand_pair(dag, tensors)
    if not pair:
        return None
    (stage,) = dag.stages
    reads = [replace(a, can_stage_in_smem=a.access_mode == "read") for a in stage.accesses]
    return replace(
        dag,
        dag_id=DAG_ID,
        name="Shared-memory tiled transpose",
        description=("Each active lane copies one 32-bit storage word without arithmetic. "
                     "Read in source order and transpose through shared rows padded by one 4-byte word. "
                     "C550 round 98959 measured FP32."),
        stages=[replace(stage, accesses=reads)],
        is_framework_baseline=False,
        movement_candidates=(MovementEngine.LDG_STS,),
        swizzle_candidates=(SwizzleMode.PADDING,),
        wave_role_candidates=(WaveRoleMode.SAME_WAVE,),
        vector_width_bytes_candidates=(WORD_BYTES,),
        wait_policy_candidates=(WaitPolicy.IMMEDIATE,),
        pipeline_stages_candidates=(1,),
    )


def strategies(spec, dag, wave_size, max_candidates):
    from ..schemas.kernel_schema import StrategyPoint

    row, column = dag.stages[0].active_axes
    nr, nc = operand_pair(dag, spec.tensor_map())[0].shape
    # Powers-of-two tiles give contiguous 1/4-, 1/2-, and full-wave strips.
    widths = tuple(dict.fromkeys(max(1, wave_size // divisor) for divisor in (2, 4, 1)))
    result = []
    for side in widths:
        for threads in dag.block_threads_candidates:
            for other in widths:
                tr, tc = min(nr, side), min(nc, other)
                result.append(
                    StrategyPoint(
                        dag.dag_id,
                        ((row, tr), (column, tc)),
                        threads,
                        movement_engine=MovementEngine.LDG_STS,
                        swizzle_mode=SwizzleMode.PADDING,
                        vector_width_bytes=WORD_BYTES,
                        mul_dtype=spec.numerical_contract.min_mul_dtype,
                        acc_dtype=spec.numerical_contract.min_acc_dtype,
                    )
                )
    return list(dict.fromkeys(result))[:max_candidates]


def register_controls(dag, shared_points):
    """Direct loads can use exactly the same Cartesian output tile as the shared exchange."""
    return [
        replace(
            point,
            dag_id=dag.dag_id,
            movement_engine=MovementEngine.LSU_SCALAR_VEC,
            swizzle_mode=SwizzleMode.NONE,
        )
        for point in shared_points
    ]


def storage_bytes(dag, strategy, elem_bytes):
    row, column = (strategy.tile_dict()[name] for name in dag.stages[0].active_axes)
    return column * (row + 1) * elem_bytes


def shared_service(spec, dag, strategy, occ, hw):
    src, dst = operand_pair(dag, spec.tensor_map())
    rows, columns = src.shape
    count = rows * columns
    width = int(src.dtype.bytes_exact)
    quota = hw.quota
    fraction = occ.active_cu_count / quota.cu_count
    logical_bytes = count * width
    # These independent measurements use useful bytes, rather than PMU transaction counts.
    # The load→shared, read/write, and shared-memory resources can overlap across resident CTAs.
    producer = logical_bytes / (1000 * hw.movement.ldg_sts_bw_gbs * fraction)
    transfer = 2 * logical_bytes / (1000 * hw.memory.hbm_peak_bw_1r1w_scalar_gbs * fraction)
    shared = 2 * logical_bytes / (1000 * hw.memory.shared_bank_free_bw_gbs * fraction)
    pair = barrier_pair_us(hw, strategy.block_threads, occ.grid_blocks)
    # The ready/reuse microprobe measures two CTA barriers; this tile requires one.
    barrier = None if pair is None else 0.5 * pair * occ.residency_waves_on_busiest_cu
    return dict(
        mapping="padded_shared_transpose",
        bytes_per_lane=WORD_BYTES,
        shared_row_padding_bytes=WORD_BYTES,
        storage_dtype=src.dtype.value,
        grid_ctas=occ.grid_blocks,
        threads=strategy.block_threads,
        input_strides=src.physical_strides,
        output_strides=dst.physical_strides,
        shared_bytes_per_cta=storage_bytes(dag, strategy, width),
        global_read_bytes=logical_bytes,
        global_write_bytes=logical_bytes,
        shared_service_us=shared,
        staged_input_service_us=producer,
        read_write_service_us=transfer,
        effective_read_write_bw_gbs=hw.memory.hbm_peak_bw_1r1w_scalar_gbs * fraction,
        cta_barriers_per_block=1,
        estimated_barrier_us=barrier,
        service_us=max(producer, transfer, shared) + (barrier or 0.0),
        scope="Scalar contiguous strips in each phase. The one-barrier estimate assumes symmetric ready/reuse cost. Shared bank-free throughput is optimistic; no PMU-to-cache-line conversion.",
    )
