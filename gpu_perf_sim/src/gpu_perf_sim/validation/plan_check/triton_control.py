"""Optional offline mcTriton controls for frozen BF16 contractions.

Only the logical traversal, tile and wave count are requested here. A compiler
can assign a different fragment layout, stage operands or allocate extra shared
memory. These observations never feed candidate generation or scoring.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import triton.language as tl

from gpu_perf_sim.op_sim.plans import ProgramPlan
from .backend import _bundle_device_elf, _resources
from .freeze import PROFILE
from .matrix import _dense_axes


def _configuration(plan: ProgramPlan, *, m: int, n: int, k: int, nt: bool) -> dict:
    if (not all(type(x) is int and x > 0 for x in (m, n, k)) or type(nt) is not bool
            or max(m * n, m * k, n * k) >= 2**31):
        raise ValueError("Expected a Boolean layout and positive shapes with signed 32-bit offsets")
    if plan.num_kernels != 1 or plan.temporary_allocations:
        raise ValueError("Only single-pass plans are supported")
    kernel = plan.kernels[0]
    grid = kernel.grid
    tm = grid.task_mapping
    if (tm is None or len(tm.task_axes) != 2 or tm.order not in ("lexicographic", "swizzle_group")
            or tm.segment_lengths or tm.segment_binding_ref or tm.split_factor != 1 or tm.split_axis
            or (tm.active_domain_bounds and tm.active_domain_bounds != ((0, m), (0, n)))):
        raise ValueError("Expected an unsplit dense two-dimensional task mapping")
    bm, bn = tm.tile_extents
    gm, gn = (m + bm - 1) // bm, (n + bn - 1) // bn
    if (tm.task_grid_shape != (gm, gn) or grid.productive_ctas != gm * gn
            or grid.launched_ctas != gm * gn or grid.active_predicate_fraction != 1):
        raise ValueError("Inconsistent grid or task domain")
    waves, remainder = divmod(grid.threads_per_cta, 64)
    if remainder or waves <= 0 or waves & (waves - 1):
        raise ValueError("mcTriton requires a power-of-two wave count")
    if kernel.prologue_phases or len(kernel.loop_phases) != 1 or len(kernel.epilogue_phases) != 1:
        raise ValueError("Expected a single contraction loop and a store phase")
    loop, end = kernel.loop_phases[0], kernel.epilogue_phases[0]
    if (len(loop.instructions) != 1 or loop.instructions[0].dtype != "bf16"
            or loop.instructions[0].unit_kind != "matrix_math_op" or kernel.live_values.working_dtype != "fp32"
            or len(end.memory_accesses) != 1 or end.memory_accesses[0].direction != "write"
            or _dense_axes(end.memory_accesses[0]) != tm.task_axes
            or end.memory_accesses[0].access_relation.tensor_shape != (m, n)):
        raise ValueError("Expected BF16 operands and output, FP32 accumulation")
    ma, na = tm.task_axes
    reads = {_dense_axes(r): r.access_relation for r in loop.memory_accesses
             if r.direction in ("read", "staged_global_to_shared")}
    lhs = next((axes for axes in reads if axes[0] == ma and axes[1] not in tm.task_axes), None)
    if len(reads) != 2 or lhs is None:
        raise ValueError("Expected two dense input views")
    ka = lhs[1]
    a, b = reads[lhs], reads.get((na, ka) if nt else (ka, na))
    if b is None or a.tensor_shape != (m, k) or b.tensor_shape != ((n, k) if nt else (k, n)):
        raise ValueError("Requested shape or layout differs from the frozen plan")
    bk = a.dim_loop_step[1]
    if (any(t < 16 or t & (t - 1) for t in (bm, bn, bk)) or a.dim_loop_step != (0, bk)
            or b.dim_loop_step != ((0, bk) if nt else (bk, 0)) or loop.iterations != (k + bk - 1) // bk):
        raise ValueError("Unsupported tile or inconsistent reduction step")
    group = tm.swizzle_group_size if tm.order == "swizzle_group" else 1
    major = tm.swizzle_major_axis if group > 1 else 0
    group = min(group, tm.task_grid_shape[major])
    return {
        "constants": dict(M=m, N=n, K=k, NT=nt, BM=bm, BN=bn, BK=bk, GROUP=group, MAJOR=major,
                          GX=grid.grid_shape[0], GY=grid.grid_shape[1],
                          OUTER=tm.task_grid_shape[major], INNER=tm.task_grid_shape[1 - major]),
        "num_warps": waves, "num_stages": loop.staging_depth, "grid": list(grid.grid_shape),
        "requested_staging": loop.staging_mode,
        "planned_shared_bytes": kernel.live_values.total_shared_bytes,
    }


def _wave_layout(ttgir: str) -> list[int] | None:
    layouts = set(re.findall(r"maca_mma<[^\n]*?warpsPerCTA\s*=\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]", ttgir))
    return list(map(int, next(iter(layouts)))) if len(layouts) == 1 else None


def _compile(config: dict, scenario: str) -> dict:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    args = config["constants"]
    signature = dict(A="*bf16", B="*bf16", Y="*bf16", **dict.fromkeys(args, "constexpr"))
    src = ASTSource(fn=dot_control, signature=signature, constexprs=args,
                    attrs={(i,): [["tt.divisibility", 16]] for i in range(3)})
    # The installed MACA backend maps its capability 80 to xcore1000, checked
    # independently against the actual offload bundle below.
    kernel = triton.compile(src, target=GPUTarget("maca", 80, 64), options={
        "num_warps": config["num_warps"], "num_stages": config["num_stages"], "scenario": scenario,
    })
    profile = json.loads(PROFILE.read_bytes())
    arch = profile["target"]["architecture"]
    device = _bundle_device_elf(kernel.asm["mcfatbin"], arch)
    metadata = kernel.metadata
    resources = _resources(device, entry=metadata.name)
    limit = profile["core"]["max_shared_bytes_per_block"]["value"]
    thread_limit = min(resources["max_block_size"], profile["core"]["max_threads_per_block"]["value"])
    shared = resources["static_shared_bytes"] + metadata.shared
    ttgir = kernel.asm["ttgir"]
    layout = _wave_layout(ttgir)
    unknowns = [
        "The compiler selects register fragments and global/shared movement. Requested staging is not enforced.",
        "No launch, numerical comparison, runtime residency or timing was performed.",
    ]
    if layout is None:
        unknowns.append("TTGIR did not expose a unique MACA matrix wave grid.")
    return {
        **resources, **config, "compiler": triton.__version__, "architecture": arch,
        "device_sha256": hashlib.sha256(device).hexdigest(),
        "ttgir_sha256": hashlib.sha256(ttgir.encode()).hexdigest(),
        "wave_layout": layout, "compiled_waves": metadata.num_warps, "wave_width": metadata.warp_size,
        "dynamic_shared_bytes": metadata.shared, "combined_shared_bytes": shared,
        "shared_limit_bytes": limit, "thread_limit": thread_limit,
        "over_limit": shared > limit or metadata.num_warps * metadata.warp_size > thread_limit,
        "scope": "offline_resource_control", "unverified": unknowns,
    }


def _isolated_compile(config: dict, scenario: str) -> dict:
    # Native compiler failures must neither terminate the caller nor modify
    # process-global Triton caches. Each invocation has a private scratch cwd.
    with tempfile.TemporaryDirectory(prefix="mc_triton_check_", dir="/tmp") as tmp:
        env = dict(os.environ, TRITON_CACHE_DIR=tmp + "/cache", TRITON_HOME=tmp,
                   TRITON_DUMP_DIR=tmp + "/dump", TRITON_OVERRIDE_DIR=tmp + "/override",
                   MACA_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=str(Path(__file__).resolve().parents[3]))
        proc = subprocess.run(
            [sys.executable, "-m", "gpu_perf_sim.validation.plan_check.triton_control"],
            input=json.dumps([config, scenario]), capture_output=True, text=True, cwd=tmp, env=env, timeout=90,
        )
        if proc.returncode:
            raise RuntimeError(f"mcTriton compiler exit {proc.returncode}: {proc.stderr[-1500:]}")
        return json.loads(proc.stdout.splitlines()[-1])


def inspect_triton(plan: ProgramPlan, *, m: int, n: int, k: int, nt: bool) -> dict:
    """Compile two independent controls with explicit target and no driver launch."""
    config = _configuration(plan, m=m, n=n, k=k, nt=nt)
    result = {}
    for key, scenario in (("default", ""), ("reduceSmemUsage", "reduceSmemUsage")):
        try:
            result[key] = _isolated_compile(config, scenario)
        except (OSError, RuntimeError, subprocess.TimeoutExpired, ValueError, IndexError) as exc:
            result[key] = {**config, "error": str(exc), "over_limit": None, "wave_layout": None}
    return result


def dot_control(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, NT: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
                MAJOR: tl.constexpr, GX: tl.constexpr, GY: tl.constexpr,
                OUTER: tl.constexpr, INNER: tl.constexpr):
    pid = tl.program_id(0) + GX * (tl.program_id(1) + GY * tl.program_id(2))
    first = pid // (GROUP * INNER) * GROUP
    span = tl.minimum(GROUP, OUTER - first)
    rem = pid % (GROUP * INNER)
    major, minor = first + rem % span, rem // span
    i = (major if MAJOR == 0 else minor) * BM + tl.arange(0, BM)
    j = (minor if MAJOR == 0 else major) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for step in range(0, tl.cdiv(K, BK)):
        p = step * BK + tl.arange(0, BK)
        ap = A + i[:, None] * K + p[None, :]
        if NT:
            bp = B + j[None, :] * K + p[:, None]
        else:
            bp = B + p[:, None] * N + j[None, :]
        if M % BM == 0 and N % BN == 0 and K % BK == 0:
            a, b = tl.load(ap), tl.load(bp)
        else:
            a = tl.load(ap, mask=(i[:, None] < M) & (p[None, :] < K), other=0.0)
            b = tl.load(bp, mask=(p[:, None] < K) & (j[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
    yp = Y + i[:, None] * N + j[None, :]
    if M % BM == 0 and N % BN == 0:
        tl.store(yp, acc)
    else:
        tl.store(yp, acc, mask=(i[:, None] < M) & (j[None, :] < N))


if __name__ == "__main__":
    import triton
    import triton.language as tl

    dot_control = triton.jit(dot_control)
    print(json.dumps(_compile(*json.load(sys.stdin))))
