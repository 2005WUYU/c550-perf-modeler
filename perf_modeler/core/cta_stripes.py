"""Wave supply within a block-strided loop over contiguous lane packets."""

from dataclasses import dataclass
import math

from ..schemas.types import MovementEngine, ReductionPolicy, StageKind
from .memory_traffic import _contiguous_last_dimension, tensor_row_stride_align_bytes
from .stage_graph import resolve_stage_axes


@dataclass(frozen=True)
class StripePhase:
    work_fraction: float
    lanes: int
    trips: int
    packet_elements: int


def cta_stripe_phases(spec, dag, stage, strategy, traffic, wave_size, serial_packet=None):
    """Return productive lanes and logical work per phase, leaving CTA residency unchanged."""
    threads = strategy.block_threads
    if (threads <= wave_size or traffic.smem_stage_load_bytes or not stage.active_axes
            or stage.kind not in (StageKind.SIMT_LOOP, StageKind.REDUCTION_LOOP)
            or strategy.movement_engine != MovementEngine.LSU_SCALAR_VEC
            or strategy.reduction_policy == ReductionPolicy.WAVE_PER_ROW
            or strategy.linear_vector_elements or strategy.row_vector_elements or strategy.axis_vector_elements):
        return ()
    tiles = strategy.tile_dict()
    parallel, reduced = resolve_stage_axes(dag, stage, strategy)
    # This phase ledger describes trips of one CTA. A clipped grid-edge CTA
    # runs alongside its full neighbours and has a different admission/retirement time.
    if any(a.extent % min(a.extent, tiles.get(a.name, a.extent)) for a in parallel):
        return ()
    if serial_packet:
        # Output packets, not the serial folds into the same accumulator, occupy lanes.
        packets = serial_packet.packets_per_cta
        elements_per_packet = serial_packet.packet_elements
        work = packets * elements_per_packet
    else:
        axes = dag.axis_map()
        inner = stage.active_axes[-1]
        # A CTA with several rows can partition its waves among rows. The generic
        # stage contract only fixes block-strided ownership for a single row.
        if any(min(axes[a].extent, tiles.get(a, axes[a].extent)) > 1 for a in stage.active_axes[:-1]):
            return ()
        extent = axes[inner].extent
        if strategy.split_k > 1 and any(a.name == inner for a in reduced):
            if len(reduced) != 1 or extent % strategy.split_k:
                return ()  # A single uniform contiguous per-CTA partition is required.
            extent //= strategy.split_k
        n = min(extent, tiles.get(inner, extent))
        if extent % n:
            return ()  # The last panel has a different sequence of passes.
        operands = spec.tensor_map()
        packet_elements = []
        # The traffic model can widen a contiguous transfer; the logical lane
        # still owns at most the packet width chosen by the launch strategy.
        packet_bytes = min(strategy.vector_width_bytes, traffic.stage_vec_bytes or strategy.vector_width_bytes)
        for access in stage.accesses:
            if inner not in access.indexed_axes:
                continue
            tensor = operands.get(access.tensor_name)
            if (not tensor or not tensor.shape or access.indexed_axes[-1] != inner
                    or not _contiguous_last_dimension(tensor) or access.grouped_axes
                    or access.is_indirect_gather or access.halo_pad_per_tile
                    or access.elements_per_point != 1 or access.bytes_per_point not in (None, tensor.dtype.bytes_exact)):
                return ()
            elem = tensor.dtype.bytes_exact
            align = tensor_row_stride_align_bytes(tensor, elem)
            if n < axes[inner].extent:
                align = math.gcd(align, math.ceil(n * elem))
            width = math.gcd(packet_bytes, align)
            packet_elements.append(max(1, int(width / elem)))
        if not packet_elements:
            return ()
        elements_per_packet = min(packet_elements)
        work = n
        packets = math.ceil(work / elements_per_packet)
    full, tail = divmod(packets, threads)
    if not tail:
        return ()
    full_fraction = full * threads * elements_per_packet / work
    phases = (StripePhase(1.0 - full_fraction, tail, 1, elements_per_packet),)
    if full:
        phases = (StripePhase(full_fraction, threads, full, elements_per_packet),) + phases
    return phases
