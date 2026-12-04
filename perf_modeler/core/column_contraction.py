"""CTA ownership for a packed pointwise map reduced across strided rows."""
from __future__ import annotations

from dataclasses import dataclass
import math

from ..schemas.types import ResidencePolicy, StageKind
from .stage_graph import PointwiseIssue, column_epilogue_owner


@dataclass
class ColumnContraction:
    source_id: str
    reducer_id: str
    output_id: str | None
    source_edge: str
    output_edge: str | None
    staged_products: bool
    column_tile: int
    rows_per_cta: int
    grid_blocks: int
    row_stripes: int
    vector_elements: int
    input_packet_bytes: int
    output_packet_bytes: int
    source_issue: PointwiseIssue
    output_issue: PointwiseIssue
    reduction_slots: int
    # Scalar unit work and vector memory instructions have different tail masks.
    source_scalar_slots: int
    output_scalar_slots: int
    shared_scratch_bytes: int
    ledger: dict


def _tile_issue(columns, rows, row_ctas, depth, tile, vector, threads, wave, staged, acc_bytes):
    """Each (outer row, column stripe) is one pass through the same CTA code."""
    full, tail = divmod(columns, tile)
    source_groups = source_slots = output_groups = output_slots = 0
    source_scalars = output_scalars = reduction_slots = merge_slots = 0
    partial_bytes = shared_scratch = barriers = shuffle_slots = 0
    map_lanes = longest_chain = 0

    def slots(groups):
        return math.ceil(groups / wave) * wave

    for length, stripes in ((tile, full), (tail, int(bool(tail)))):
        if not stripes:
            continue
        count = rows * stripes
        packs = math.ceil(length / vector)
        workers = min(depth, max(1, threads // packs))
        map_lanes = max(map_lanes, min(threads, packs * (depth if staged else workers)))
        rounds, remainder = divmod(depth, workers)

        def pack_issue(groups, active_workers):
            # Each worker's last pack may lack the current scalar element.
            # Count occupied wave IDs analytically for complete worker rows.
            if not groups or not active_workers:
                return 0
            return slots((active_workers - 1) * packs + groups)

        source_groups += count * depth * packs
        output_groups += count * packs
        output_slots += count * slots(packs)
        source_slots += count * (slots(depth * packs) if staged else
                                 rounds * slots(workers * packs) + slots(remainder * packs))
        partials = depth if staged else workers
        local_steps = 0 if staged else math.ceil(depth / workers) - 1
        longest_chain = max(longest_chain, local_steps + partials - 1)
        merge_slots += count * slots(packs) * (partials - 1)
        for element in range(min(vector, length)):
            live = (length - 1 - element) // vector + 1
            if staged:
                # Staged product threads flatten K and column packs together.
                map_slots = pack_issue(live, depth)
                local_adds = 0
            else:
                worker_slots = pack_issue(live, workers)
                map_slots = rounds * worker_slots + pack_issue(live, remainder)
                local_adds = map_slots - worker_slots
            owner_slots = slots(live)
            source_scalars += count * map_slots
            output_scalars += count * owner_slots
            reduction_slots += count * (local_adds + (partials - 1) * owner_slots)

        # Columns crossing wave boundaries need a CTA rendezvous. Within a
        # wave the owner can gather the other workers' accumulators by shuffle.
        cross_wave = workers > 1 and workers * packs > wave
        if not staged and cross_wave:
            buffer_bytes = (workers - 1) * length * acc_bytes
            partial_bytes += 2 * count * buffer_bytes
            shared_scratch = max(shared_scratch, buffer_bytes)
        if not staged and workers > 1 and not cross_wave:
            shuffle_slots += count * (workers - 1) * sum(
                slots((length - 1 - i) // vector + 1) for i in range(min(vector, length)))
        if cross_wave or (staged and depth > 1 and min(threads, depth * packs) > wave):
            # Publish this row, then protect buffer reuse before the next row.
            barriers += count + (rows - row_ctas) * stripes

    packs = math.ceil(min(columns, tile) / vector)
    workers = min(depth, max(1, threads // packs))
    source = PointwiseIssue(source_groups, source_slots, map_lanes)
    output = PointwiseIssue(output_groups, output_slots, min(threads, packs))
    first_wave_rows = math.ceil(min(wave, threads, packs * (depth if staged else workers)) / packs)
    ledger = dict(vector_elements=vector, first_wave_k_rows=first_wave_rows,
                  longest_accumulator_chain=longest_chain,
                  column_packs_per_row_tile=packs, k_workers=1 if staged else workers,
                  staged_products=staged, shared_partial_bytes=partial_bytes,
                  merge_lane_slots=merge_slots, cta_barriers=barriers,
                  shuffle_lane_slots=shuffle_slots)
    return dict(source_issue=source, output_issue=output, reduction_slots=reduction_slots,
                source_scalar_slots=source_scalars, output_scalar_slots=output_scalars,
                shared_scratch_bytes=int(shared_scratch), ledger=ledger)


def column_contractions(spec, dag, strategy, wave_size):
    """Identify identity-layout map → reduction edges with a contiguous surviving axis."""
    if strategy.split_k != 1 or strategy.row_vector_elements or strategy.linear_vector_elements:
        return
    stages = {s.stage_id: s for s in dag.stages}
    axes = dag.axis_map()
    tensors = spec.tensor_map()
    policies = strategy.residence_dict()
    for reducer in dag.stages:
        if reducer.kind != StageKind.REDUCTION_LOOP or len(reducer.reduction_axes or ()) != 1:
            continue
        # One associative scalar combine per point. Multi-state reductions
        # need their own carry layout and synchronization schedule.
        if tuple(reducer.op_counts.per_iter_ops.values()) != (1.0,) or reducer.op_counts.serial_dep_unit:
            continue
        red, = reducer.reduction_axes
        output_axes = tuple(a for a in reducer.active_axes if a != red)
        if not output_axes or red == reducer.active_axes[-1]:
            continue
        incoming = [e for e in dag.edges if e.dst_stage_id == reducer.stage_id]
        if len(incoming) != 1:
            continue
        edge, = incoming
        source = stages.get(edge.src_stage_id)
        policy = policies.get(edge.edge_id)
        if (source is None or source.kind != StageKind.SIMT_LOOP or source.reduction_axes
                or policy not in (ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.REREAD_SOURCE, ResidencePolicy.SMEM_TILE)
                or sum(link.src_stage_id == source.stage_id for link in dag.edges) != 1
                or edge.indexed_axes != reducer.active_axes
                or not edge.producer_layout or edge.producer_layout != edge.consumer_layout):
            continue
        shape, strides, _ = edge.producer_layout
        if (not all(shape) or strides[-1] != 1 or tuple(axes[a].extent for a in source.active_axes) != tuple(shape)
                or tuple(axes[a].extent for a in reducer.active_axes) != tuple(shape)):
            continue
        # The lane mapping comes from the external vector load. A projected
        # scalar broadcast neither sets the width nor consumes a column slot.
        operands = [tensors[a.tensor_name] for a in source.accesses
                    if a.access_mode == "read" and a.indexed_axes == source.active_axes
                    and not a.is_indirect_gather and a.tensor_name in tensors]
        if not operands or any(not t.physical_strides or t.physical_strides[-1] != 1 for t in operands):
            continue
        point = strategy.for_stage(reducer.stage_id)
        tiles = point.tile_dict()
        width = point.vector_width_bytes
        column = output_axes[-1]
        columns = axes[column].extent
        tile = min(columns, tiles.get(column, columns))
        outer = [axes[a] for a in output_axes[:-1]]
        rows = math.prod(a.extent for a in outer)
        row_tile = math.prod(min(a.extent, tiles.get(a.name, a.extent)) for a in outer)
        row_ctas = math.prod(math.ceil(a.extent / tiles.get(a.name, a.extent)) for a in outer)
        stripes = math.ceil(columns / tile)
        grid = row_ctas * stripes

        output_edge = next((link for link in dag.edges
                            if link.src_stage_id == reducer.stage_id and link.dst_stage_id in stages
                            and column_epilogue_owner(dag, stages[link.dst_stage_id], strategy) is reducer), None)
        sink = stages[output_edge.dst_stage_id] if output_edge else None
        writes = [tensors[a.tensor_name] for a in (sink.accesses if sink else ())
                  if a.access_mode == "write" and a.indexed_axes == sink.active_axes and a.tensor_name in tensors]
        packed = [*operands, *writes]
        if any(not t.physical_strides or t.physical_strides[-1] != 1 for t in writes):
            continue
        vector = min(max(1, int(min(width, t.alignment_bytes) / t.dtype.bytes_exact)) for t in packed)
        for t in packed:
            for extent, step in zip(t.shape[:-1], t.physical_strides[:-1]):
                if extent > 1:
                    vector = math.gcd(vector, abs(step))
        if tile < columns:
            vector = math.gcd(vector, tile)
        if point.axis_vector_elements:
            vector = math.gcd(vector, point.axis_vector_elements)
        input_bytes = int(vector * max(t.dtype.bytes_exact for t in operands))
        output_bytes = int(vector * max((t.dtype.bytes_exact for t in writes), default=edge.elem_dtype.bytes_exact))
        staged = policy == ResidencePolicy.SMEM_TILE
        issue = _tile_issue(columns, rows, row_ctas, axes[red].extent, tile, vector, point.block_threads,
                            wave_size, staged, point.acc_dtype.bytes_exact)
        yield ColumnContraction(
            source_id=source.stage_id, reducer_id=reducer.stage_id, output_id=sink.stage_id if sink else None,
            source_edge=edge.edge_id, output_edge=output_edge.edge_id if output_edge else None,
            staged_products=staged, column_tile=tile, rows_per_cta=row_tile, grid_blocks=grid,
            row_stripes=rows * stripes, vector_elements=vector, input_packet_bytes=input_bytes,
            output_packet_bytes=output_bytes, **issue,
        )
