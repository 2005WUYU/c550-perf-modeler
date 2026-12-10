"""Measure world=2 MCCL AllReduce & AllGather dispatch and wire rates on C550 (GPUs 1 & 2)."""
import argparse
import ctypes
import gzip
import json
import os
from pathlib import Path
import socket
from statistics import median
from tempfile import TemporaryDirectory


DEFAULT_ELEMENTS = [
    512, 1024, 2048, 3073, 4096, 8192, 16384, 24577, 32768,
    49152, 65536, 98304, 131072, 262144, 524288, 1048576,
    # Synchronized checks for TP=2 vLLM AllReduce (x 2048 BF16)
    120832, 229376, 290816, 382976, 577536,
    # Synchronized checks for TP=2 AllGather BF16
    75968, 113952,
]


def _percentile(sorted_vals, q):
    if not sorted_vals:
        return None
    idx = max(0, min(len(sorted_vals) - 1, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def measure(output_dir: Path, elements, repeats: int = 15):
    rank = int(os.environ["LOCAL_RANK"])
    vis = os.environ.get("MACA_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES") or "0,1"
    physical = vis.split(",")[rank]
    os.environ["MACA_VISIBLE_DEVICES"] = physical
    os.environ["CUDA_VISIBLE_DEVICES"] = physical

    import torch
    import torch.distributed as dist
    from perf_modeler.c550_harness.native_mccl import NativeMCCL

    torch.cuda.set_device(0)
    dist.init_process_group("gloo")
    world = dist.get_world_size()
    if world != 2:
        raise RuntimeError(f"Expected world=2, got {world}")

    print(f"rank {rank} initializing MCCL on container GPU {physical}", flush=True)
    comm = NativeMCCL(dist.group.WORLD)
    mccl_ver = ctypes.c_int(0)
    try:
        comm.call("mcclGetVersion", ctypes.byref(mccl_ver))
    except Exception:
        pass
    lib_path = os.path.realpath("/opt/maca-3.7.0/lib/libmccl.so")

    tasks = []
    for n in elements:
        tasks.append(("all_reduce", "bfloat16", int(n)))
        tasks.append(("all_gather", "bfloat16", int(n)))
    # Also probe exact byte-level AllGather dispatch in uint8 for 75968*2 and 113952*2 bytes
    tasks.append(("all_gather", "uint8", 75968))
    tasks.append(("all_gather", "uint8", 151936))
    tasks.append(("all_gather", "uint8", 227904))

    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    cases = []

    for op, dtype_name, n in tasks:
        dt = torch.bfloat16 if dtype_name == "bfloat16" else torch.uint8
        elem_b = 2 if dt == torch.bfloat16 else 1
        source = torch.full((n,), rank + 1, device="cuda", dtype=dt)
        dest = torch.empty(n if op == "all_reduce" else n * world, device="cuda", dtype=dt)

        def collective():
            if op == "all_reduce":
                comm.exchange(source, dest, "allreduce")
            else:
                ptr = ctypes.c_void_p
                comm.call(
                    "mcclAllGather",
                    ptr(source.data_ptr()),
                    ptr(dest.data_ptr()),
                    ctypes.c_size_t(n),
                    comm.dtype[dt],
                    comm.comm,
                    ptr(torch.cuda.current_stream().cuda_stream),
                )

        for _ in range(5):
            collective()
        torch.cuda.synchronize()

        if op == "all_reduce":
            ok = bool(dest.eq(world * (world + 1) // 2).all().item())
        else:
            expected = torch.arange(1, world + 1, device="cuda", dtype=dt)[:, None]
            ok = bool(dest.view(world, n).eq(expected).all().item())
        if not ok:
            raise RuntimeError(f"Correctness check failed: op={op}, dtype={dtype_name}, n={n}, rank={rank}")

        dist.barrier()
        with torch.profiler.profile(activities=activities) as profiler:
            dist.barrier()
            for _ in range(repeats):
                collective()
            torch.cuda.synchronize()
            dist.barrier()

        with TemporaryDirectory(dir=output_dir) as tmp:
            trace_path = Path(tmp) / "kineto.json"
            profiler.export_chrome_trace(str(trace_path))
            events = json.loads(trace_path.read_bytes())["traceEvents"]

        kernels = sorted(
            (e for e in events if e.get("cat") == "kernel" and e.get("name", "").lower().startswith("mcclkernel_")),
            key=lambda e: e["ts"],
        )
        if len(kernels) != repeats:
            raise RuntimeError(f"{op} {dtype_name} n={n}: expected {repeats} kernels, got {len(kernels)}")

        durs = [round(float(k["dur"]), 3) for k in kernels]
        durs_sorted = sorted(durs)
        first_args = kernels[0].get("args") or {}
        cases.append({
            "op": op,
            "dtype": dtype_name,
            "elements_per_rank": n,
            "bytes_per_rank": n * elem_b,
            "symbol": kernels[0]["name"],
            "symbols_unique": sorted({k["name"] for k in kernels}),
            "median_us": round(float(median(durs)), 3),
            "min_us": durs_sorted[0],
            "p10_us": _percentile(durs_sorted, 0.10),
            "samples_us": durs,
            "grid": first_args.get("grid"),
            "block": first_args.get("block"),
            "registers": first_args.get("registers per thread"),
            "smem": first_args.get("shared memory"),
            "correct": True,
        })
        if rank == 0:
            print(
                f"{op:10s} {dtype_name:8s} bytes={n*elem_b:8d} | med={cases[-1]['median_us']:7.3f}us "
                f"min={cases[-1]['min_us']:7.3f}us | {kernels[0]['name']}",
                flush=True,
            )

    comm.close()
    dist.destroy_process_group()
    out_obj = {
        "rank": rank,
        "world": world,
        "host": socket.gethostname(),
        "device": torch.cuda.get_device_name(0),
        "pytorch": torch.__version__,
        "mccl_version": int(mccl_ver.value),
        "libmccl_realpath": lib_path,
        "repeats": repeats,
        "cases": cases,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"rank-{rank}.json").write_text(json.dumps(out_obj))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=15)
    args = p.parse_args()
    measure(args.out, DEFAULT_ELEMENTS, repeats=args.repeats)
