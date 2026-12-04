"""Output-lane packets for SIMT stages that fold a private reduction in registers."""

from dataclasses import dataclass
import math
from typing import Tuple

from ..schemas.kernel_schema import TensorContract
from ..schemas.types import MovementEngine, ReductionPolicy, ResidencePolicy, StageKind
from .matrix_producer_cadence import residency_cohorts
from .memory_traffic import _contiguous_last_dimension, tensor_row_stride_align_bytes
from .stage_graph import resolve_stage_axes


@dataclass(frozen=True)
class SerialLanePacket:
    working_lanes: int
    packets_per_cta: int
    passes: int
    reduction_steps: int
    packet_elements: int
    full_reads: Tuple[TensorContract, ...]
    broadcast_words: int

    def has_dependent_sfu(self, stage):
        return len(self.full_reads) >= 2 and any(
            unit.startswith("sfu_") and count >= 1 for unit, count in stage.op_counts.per_iter_ops.items()
        )

    def scoreboard_wait_us(self, stage, traffic, profile, occ, wave_window):
        """Exposed load-to-use latency when a lane has no independent output pass."""
        if self.passes != 1 or not self.has_dependent_sfu(stage):
            return 0.0
        q, mem = profile.quota, profile.memory
        lanes = min(self.working_lanes, q.wave_size)
        # The SFU waits for the last operand packet. Independent LDGs may
        # arrive together. Estimate the exposed fraction beyond the calibrated
        # streaming window of one wave, without adding their latencies.
        wave_bytes = lanes * self.packet_elements * max(t.dtype.bytes_exact for t in self.full_reads)
        exposed = max(0.0, 1.0 - mem.inflight_bytes_per_wave_base / wave_bytes)
        if not exposed:
            return 0.0
        sources = [traffic.operand_read_bytes[t.name] for t in self.full_reads if t.name in traffic.operand_read_bytes]
        cold = sum(hbm for hbm, _ in sources)
        hot = sum(l2 for _, l2 in sources)
        if cold + hot == 0:
            return 0.0
        waves = math.ceil(self.working_lanes / q.wave_size)
        wait_ns = 0.0
        for blocks, repeats in residency_cohorts(occ.grid_blocks, q.cu_count, occ.blocks_per_cu_residency):
            inflight = blocks * waves * wave_window
            load = inflight / (inflight + mem.littles_law_half_sat_bytes)
            hbm_ns = mem.hbm_zero_load_latency_ns * (1 + load * (mem.loaded_latency_max_multiplier - 1))
            wait_ns += repeats * (cold * hbm_ns + hot * mem.l2_hit_latency_ns) / (cold + hot)
        return self.reduction_steps * exposed * wait_ns / 1000


def serial_lane_packet(spec, dag, stage, strategy):
    """One lane owns a contiguous output packet through every reduction step."""
    if (stage.kind != StageKind.SIMT_LOOP or strategy.split_k != 1
            or strategy.movement_engine != MovementEngine.LSU_SCALAR_VEC
            or strategy.reduction_policy == ReductionPolicy.WAVE_PER_ROW
            or strategy.axis_vector_elements or strategy.linear_vector_elements or strategy.row_vector_elements):
        return None
    parallel, reduced = resolve_stage_axes(dag, stage, strategy)
    steps = math.prod(a.extent for a in reduced)
    if not parallel or steps <= 1:
        return None

    parallel_names = {a.name for a in parallel}
    residences = strategy.residence_dict()
    outputs = [a.indexed_axes for a in stage.accesses if "write" in a.access_mode]
    packet = None
    for edge in dag.edges:
        residence = residences.get(edge.edge_id, edge.allowed_residences[0] if edge.allowed_residences else None)
        if stage.stage_id in (edge.src_stage_id, edge.dst_stage_id) and residence in (
                ResidencePolicy.SMEM_TILE, ResidencePolicy.SMEM_COMPRESSED):
            return None
        if edge.src_stage_id == stage.stage_id and edge.dst_stage_id != stage.stage_id:
            outputs.append(edge.indexed_axes)
            if residence == ResidencePolicy.MATERIALIZE_GLOBAL:
                width = strategy.vector_width_bytes
                if edge.producer_layout:
                    _, strides, alignment = edge.producer_layout
                    if strides[-1:] != (1,):
                        return None
                    width = math.gcd(width, alignment)
                elements = max(1, int(width / edge.elem_dtype.bytes_exact))
                packet = elements if packet is None else min(packet, elements)
    if not outputs or any(set(projection) != parallel_names for projection in outputs):
        return None
    inner = outputs[0][-1]
    active = set(stage.active_axes)
    volume = steps * math.prod(a.extent for a in parallel)
    tensors = spec.tensor_map()
    tiles = strategy.tile_dict()
    shape = {a.name: min(a.extent, tiles.get(a.name, a.extent)) for a in parallel}
    full_reads = {}
    broadcast_words = {}
    for access in stage.accesses:
        tensor = tensors.get(access.tensor_name)
        if inner not in access.indexed_axes:
            if tensor and "read" in access.access_mode:
                broadcast_words[tensor.name] = math.ceil(tensor.dtype.bytes_exact / 4)
            continue  # Broadcast parameters do not set the output lane width.
        if (tensor is None or not tensor.shape or access.indexed_axes[-1:] != (inner,)
                or access.is_indirect_gather or access.grouped_axes or access.halo_pad_per_tile
                or access.elements_per_point != 1 or access.bytes_per_point not in (None, tensor.dtype.bytes_exact)):
            return None
        if not _contiguous_last_dimension(tensor):
            return None
        elem = tensor.dtype.bytes_exact
        align = tensor_row_stride_align_bytes(tensor, elem)
        if shape[inner] < tensor.shape[-1]:
            align = math.gcd(align, math.ceil(shape[inner] * elem))
        elements = max(1, int(math.gcd(strategy.vector_width_bytes, align) / elem))
        packet = elements if packet is None else min(packet, elements)
        if ("read" in access.access_mode and set(access.indexed_axes) == active
                and tensor.num_elements == volume
                and not any(d > 1 and s == 0 for d, s in zip(tensor.shape, tensor.physical_strides or ()))):
            full_reads[tensor.name] = tensor

    # Each row has its own final (possibly masked) packet.
    if packet is None:
        return None
    packets = math.prod(n for a, n in shape.items() if a != inner) * math.ceil(shape[inner] / packet)
    lanes = min(strategy.block_threads, packets)
    return SerialLanePacket(lanes, packets, math.ceil(packets / lanes), steps, packet,
                            tuple(full_reads.values()), sum(broadcast_words.values()))
