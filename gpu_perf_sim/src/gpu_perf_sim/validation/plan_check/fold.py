"""Validation-only MACA witness for a fused scalar map and cooperative row fold.

The mathematical fixture is fixed here. ProgramPlan describes resource demand
and schedules, not executable scalar expressions. Use only plans lowered from
build_fold. Neither the model nor its search calls this witness.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from gpu_perf_sim.op_sim.plans import ProgramPlan
from gpu_perf_sim.search import SearchResult
from gpu_perf_sim.spec import (
    Axis, DType, Domain, Load, NumericalContract, Reduce, StoreOutput,
    TensorView, Unary, WorkloadSpec, ax,
)


def build_fold(rows: int, width: int) -> WorkloadSpec:
    x = Load("X", (ax("i"), ax("j")))
    return WorkloadSpec(
        name="absolute_row_sum",
        axes=(Axis("i", rows), Axis("j", width)),
        tensors=(
            TensorView("X", (rows, width), DType.FP32, "input"),
            TensorView("Y", (rows,), DType.FP32, "output"),
        ),
        body=(StoreOutput("Y", (ax("i"),), Reduce("j", "sum", Unary("abs", x)), Domain(("i",))),),
        numerics=NumericalContract.standard(DType.FP32, DType.FP32, allow_split_reduction=False),
    )


def fold_inputs(rows: int, width: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independent reference. Dyadic inputs make every partial sum exact through width 8192."""
    rng = np.random.default_rng(seed)
    x = rng.integers(-2048, 2049, (rows, width), dtype=np.int16).astype(np.float32) / np.float32(1024)
    ref = np.abs(x).sum(axis=1, dtype=np.float64).astype(np.float32)
    return x, np.zeros(1, dtype=np.float32), ref


@dataclass(frozen=True)
class _Geometry:
    threads: int
    tile_rows: int
    wave: int
    vector: int
    iterations: int
    packets: int

    @property
    def waves_per_row(self) -> int:
        return self.threads // (self.tile_rows * self.wave)


def _geometry(plan: ProgramPlan, rows: int, width: int) -> _Geometry:
    """Require one contiguous FP32 reduction pass with disjoint whole waves per row."""
    if type(rows) is not int or type(width) is not int or not (0 < rows < 2**31 and 0 < width < 2**30):
        raise ValueError("Expected positive row and reduction sizes in the kernel index range")
    if plan.num_kernels != 1 or plan.temporary_allocations:
        raise ValueError("Only a single pass without workspace is supported")
    kernel = plan.kernels[0]
    grid = kernel.grid
    tm = grid.task_mapping
    if (tm is None or len(tm.tile_extents) != 1 or tm.order != "lexicographic"
            or tm.split_factor != 1 or tm.split_axis is not None or tm.segment_lengths or tm.segment_binding_ref
            or grid.residency_limit is not None or grid.active_predicate_fraction != 1):
        raise ValueError("Expected a dense unsplit lexicographic row grid without a residency cap")
    tile = tm.tile_extents[0]
    blocks = (rows + tile - 1) // tile
    if (grid.grid_shape != (blocks, 1, 1) or grid.productive_ctas != blocks
            or tm.task_grid_shape != (blocks,) or grid.logical_task_shape != (blocks,)
            or tm.active_domain_bounds != ((0, rows),)):
        raise ValueError("Grid does not cover the declared rows")
    if kernel.prologue_phases or len(kernel.loop_phases) != 1 or len(kernel.epilogue_phases) != 1:
        raise ValueError("Expected a reduction loop followed by a wave tree")
    loop, ep = kernel.loop_phases[0], kernel.epilogue_phases[0]
    if any(p.staging_mode or p.recomputation_multiplier != 1 for p in (loop, ep)):
        raise ValueError("Staging and recomputation are unsupported")
    if len(loop.memory_accesses) != 1 or len(ep.memory_accesses) != 1:
        raise ValueError("Expected one input and one output")
    read, write = loop.memory_accesses[0], ep.memory_accesses[0]
    if (read.direction != "read" or write.direction != "write" or read.element_bytes != 4
            or write.element_bytes != 4 or read.vector_bytes_per_lane not in (4, 8, 16)
            or read.issued_byte_scope != "per_cta_per_iteration" or write.issued_byte_scope != "per_cta_per_phase"):
        raise ValueError("Unsupported FP32 access granularity")
    wave = ep.shuffle_width
    if wave != 64 or grid.threads_per_cta > 1024 or grid.threads_per_cta % (tile * wave):
        raise ValueError("Each row must own an integer number of MACA wave64 subgroups")
    # Row alignment can turn one logical step into several narrower
    # contiguous packets. Require both independent descriptions of the step.
    lanes = grid.threads_per_cta // tile
    vec = read.vector_bytes_per_lane // 4
    packets, remainder = divmod(read.issued_bytes_per_cta, grid.threads_per_cta * vec * 4)
    if remainder or not 1 <= packets <= 4:
        raise ValueError("Invalid per-iteration packet count")
    if packets > 1 and (read.lane_address_pattern != "contiguous"
                        or read.active_lanes_per_wave != wave
                        or read.wave_stride_bytes != wave * read.vector_bytes_per_lane
                        or read.cta_contiguous_span_bytes != lanes * read.vector_bytes_per_lane * packets):
        raise ValueError("Insufficient evidence of contiguous packet geometry")
    geo = _Geometry(grid.threads_per_cta, tile, wave, vec, loop.iterations, packets)
    if read.load_packets_per_lane is not None:
        if (read.load_packets_per_lane != packets or read.independent_load_groups not in (1, packets)
                or width % vec or kernel.live_values.fragment_words < read.independent_load_groups * vec
                or not any(e.kind == "memory_wait" and e.src_id == read.access_id
                           and e.dst_id in {i.group_id for i in loop.instructions}
                           and not e.iter_distance for e in loop.edges)):
            raise ValueError("Unrealizable input packet issue schedule")
    step = lanes * vec * packets
    if geo.iterations != (width + step - 1) // step or ep.iterations != 1:
        raise ValueError("Loop iteration count does not match per-lane input width")
    lane_steps = blocks * geo.threads * geo.iterations
    if (not all(inst.op_class == "vector_fp" and inst.unit_kind == "lane_step" and inst.dtype == "fp32"
                for inst in loop.instructions)
            or not math.isclose(sum(inst.count_per_wave for inst in loop.instructions) * lane_steps,
                                2 * rows * width, rel_tol=1e-12)):
        raise ValueError("Incompatible pointwise and reduction work per lane")
    src, dst = read.access_relation, write.access_relation
    if (src is None or dst is None or src.tensor_shape != (rows, width) or dst.tensor_shape != (rows,)
            or src.tensor_strides_bits != (width * 32, 32) or dst.tensor_strides_bits != (32,)
            or src.origin_bits or dst.origin_bits or src.element_bits != 32 or dst.element_bits != 32
            or src.dim_window_extents != (tile, min(step, width)) or dst.dim_window_extents != (tile,)
            or src.dim_loop_step != (0, min(step, width)) or dst.dim_loop_step != (0,)
            or len(src.dim_axis_strides) != 2 or src.dim_axis_strides[:1] != dst.dim_axis_strides
            or dst.dim_axis_strides != (((tm.task_axes[0], 1),),)
            or len(src.dim_axis_strides[1]) != 1 or src.dim_axis_strides[1][0][1] != 1
            or src.dim_axis_strides[1][0][0] in tm.task_axes
            or src.movement_contract != "direct_register"
            or any(ar.access_class != "affine" or any(ar.dim_axis_divisors) or ar.segment_lengths
                   for ar in (src, dst))):
        raise ValueError("Expected contiguous row-major access relations for this fixture")
    for ar in (src, dst):
        if len(ar.index_sites) != 1:
            raise ValueError("Expected one index site per array")
        dims = ar.index_sites[0].get("dims", ())
        if len(dims) != len(ar.tensor_shape) or any(
            d.get("kind") != "affine" or d.get("offset") != 0 or tuple(map(tuple, d.get("terms", ()))) != terms
            for d, terms in zip(dims, ar.dim_axis_strides)
        ):
            raise ValueError("Shifted or inconsistent index site")
    cross = geo.waves_per_row > 1
    depth = wave.bit_length() - 1
    if (ep.shuffle_instruction_count != depth or ep.shuffle_dependency_depth != depth
            or ep.barriers_per_iter != int(cross) or loop.barriers_per_iter or loop.shuffle_instruction_count
            or not any(g.resource_hint == "combine:sum" and g.op_class == "add" and g.dtype == "fp32"
                       and g.count_per_wave == depth for g in ep.instructions)
            or any(g.op_class not in {"add", "shared_load", "shared_store"} for g in ep.instructions)
            or any(g.op_class == "shared_load" for g in ep.instructions) != cross):
        raise ValueError("Unsupported shuffle tree, barrier or combine operation")
    if any(g.op_class == "shared_store" for g in ep.instructions) or (cross and loop.edges):
        # Old archived plans lack both the dependency edges and the explicit
        # merge. Keep them replayable, but flag the omitted work below.
        if not cross or [(i.op_class, i.count_per_wave, i.active_waves_per_cta) for i in ep.instructions] != [
            ("add", depth, None), ("shared_store", 1, None), ("shared_load", geo.waves_per_row, 1),
            ("add", geo.waves_per_row - 1, 1),
        ]:
            raise ValueError("Incomplete shared partial merge")
    if (kernel.live_values.shared_dynamic_bytes
            or kernel.live_values.shared_static_bytes != (4 * geo.threads // wave if cross else 0)):
        raise ValueError("Shared partial storage does not match the wave geometry")
    return geo


def fold_controls(result: SearchResult) -> list[ProgramPlan]:
    """Select two distinct legal schedules by wave layout, without observing hardware timings."""
    winner = result.operator_result.selected_plan
    if winner is None or result.lowering_result is None or result.analyzed_workload is None:
        raise ValueError("Expected a successful search with retained lowering and analysis")
    rows, width = result.analyzed_workload.spec.tensors[0].shape
    candidates = []
    for cand in result.lowering_result.candidates:
        if cand.plan == winner or not cand.legality.is_legal:
            continue
        try:
            geom = _geometry(cand.plan, rows, width)
        except ValueError:
            continue
        if geom.tile_rows == 1 and geom.packets == 1 and width % geom.vector == 0:
            candidates.append((geom, cand.plan))
    controls = []
    for cross in (False, True):
        choices = [(g, p) for g, p in candidates if (g.waves_per_row > 1) == cross]
        if not choices:
            raise ValueError("Missing an aligned single-row control for one of the wave layouts")
        controls.append(max(choices, key=lambda item: (item[0].vector, item[0].threads))[1])
    return controls


def emit_fold(plan: ProgramPlan, *, rows: int, width: int) -> tuple[str, dict]:
    """Render the chosen grid, lane ownership, vector width, tree and optional shared merge."""
    g = _geometry(plan, rows, width)
    kernel = plan.kernels[0]
    out = kernel.epilogue_phases[0].memory_accesses[0]
    cross = g.waves_per_row > 1
    differences: list[str] = []
    read = kernel.loop_phases[0].memory_accesses[0]
    if cross and not any(i.op_class == "shared_store" for i in kernel.epilogue_phases[0].instructions):
        differences.append("The shared merge needs one partial store per wave and final scalar adds. "
                           "The plan only explicitly counts shared loads and a barrier.")
    if out.vector_bytes_per_lane != 4:
        differences.append("One scalar store per result replaces a packed multi-row store.")
    if not cross and g.tile_rows > 1:
        differences.append("One lane per wave writes its own row. The plan groups output lanes in a single wave.")
    if width % g.vector:
        differences.append("Misaligned rows and partial input vectors use bounded scalar reads.")

    # Preserve the original one-packet sources byte for byte. In a
    # multi-packet step, consecutive lanes still read consecutive vectors.
    packet_body = """            int col = (k * ThreadsPerRow + tid % ThreadsPerRow) * Vec;
            size_t off = size_t(row) * Width + col;
            if (col + Vec <= Width && off % Vec == 0) {
                using Pack = float __attribute__((ext_vector_type(Vec)));
                Pack p = *reinterpret_cast<const Pack*>(x + off);
                #pragma unroll
                for (int v = 0; v < Vec; ++v) acc += fabsf(p[v]);
            } else {
                #pragma unroll
                for (int v = 0; v < Vec; ++v)
                    if (col + v < Width) acc += fabsf(x[off + v]);
            }
"""
    if g.packets > 1:
        packet_body = packet_body.replace("k * ThreadsPerRow", f"(k * {g.packets} + packet) * ThreadsPerRow")
        packet_body = (
            "            #pragma unroll\n"
            f"            for (int packet = 0; packet < {g.packets}; ++packet) {{\n"
            + "".join("    " + line for line in packet_body.splitlines(keepends=True))
            + "            }\n"
        )
    main_steps = g.iterations
    tail = ""
    if read.load_packets_per_lane is not None and read.independent_load_groups > 1:
        # Keep predicates outside the full steps. A branch between consecutive
        # loads can force an early wait even if the source reuses no registers.
        if width % (g.threads // g.tile_rows * g.packets * g.vector):
            main_steps -= 1
            tail = f"        {{\n            constexpr int k = {main_steps};\n" + packet_body + "        }\n"
        packet_body = f"""            using Pack = float __attribute__((ext_vector_type(Vec)));
            Pack values[{g.packets}];
            #pragma unroll
            for (int packet = 0; packet < {g.packets}; ++packet) {{
                int col = ((k * {g.packets} + packet) * ThreadsPerRow + tid % ThreadsPerRow) * Vec;
                values[packet] = *reinterpret_cast<const Pack*>(x + size_t(row) * Width + col);
            }}
            __builtin_mxc_arrive(64);
            #pragma unroll
            for (int packet = 0; packet < {g.packets}; ++packet) {{
                #pragma unroll
                for (int v = 0; v < Vec; ++v) acc += fabsf(values[packet][v]);
            }}
"""
    source = f"""
#include <mc_runtime.h>
#include <math.h>
extern "C" __global__ __launch_bounds__({g.threads})
void plan_kernel(const void* A, const void* B, void* Out) {{
    (void)B;
    constexpr int Rows = {rows}, Width = {width}, Tile = {g.tile_rows};
    constexpr int Wave = {g.wave}, WavesPerRow = {g.waves_per_row}, Vec = {g.vector};
    constexpr int ThreadsPerRow = Wave * WavesPerRow;
    const float* x = static_cast<const float*>(A);
    float* y = static_cast<float*>(Out);
    const int tid = threadIdx.x;
    const int base = blockIdx.x * Tile;
    const int row = base + tid / ThreadsPerRow;
    const int lane = tid % Wave;
    float acc = 0.0f;
    if (row < Rows) {{
        #pragma unroll 1
        for (int k = 0; k < {main_steps}; ++k) {{
{packet_body}        }}
{tail}    }}
    #pragma unroll
    for (int d = Wave / 2; d > 0; d /= 2)
        acc += __shfl_down_sync(0xffffffffffffffffULL, acc, d, Wave);

    if constexpr (WavesPerRow == 1) {{
        if (lane == 0 && row < Rows) y[row] = acc;
    }} else {{
        __shared__ float partial[Tile * WavesPerRow];
        if (lane == 0) partial[tid / Wave] = acc;
        __syncthreads();
        if (tid < Tile && base + tid < Rows) {{
            float result = partial[tid * WavesPerRow];
            #pragma unroll
            for (int w = 1; w < WavesPerRow; ++w) result += partial[tid * WavesPerRow + w];
            y[base + tid] = result;
        }}
    }}
}}
"""
    return source, {
        "semantics": "Y[i] = sum_j(abs(X[i,j])) in FP32. Reassociation allowed, no split. B is unused.",
        "rows_per_cta": g.tile_rows, "threads": g.threads, "waves_per_row": g.waves_per_row,
        "input_vector_bytes": 4 * g.vector, "iterations": g.iterations,
        **({"packets_per_lane_step": g.packets} if g.packets > 1 else {}),
        **({"load_issue_width": read.independent_load_groups, "complete_steps": main_steps}
           if read.load_packets_per_lane is not None else {}),
        "shared_bytes": 0, "static_shared_bytes": kernel.live_values.shared_static_bytes,
        "differences": differences,
        "unverified": [
            "ProgramPlan omits the scalar expression. This witness is only for the paired build_fold fixture.",
            "The compiler may fold absolute value into addition or alter lane instruction counts.",
        ],
    }
