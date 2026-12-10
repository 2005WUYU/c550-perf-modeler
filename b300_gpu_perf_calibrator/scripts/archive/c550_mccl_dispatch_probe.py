"""Measure default MCCL dispatch and rank-local kernel times with torchrun."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory

# BF16 elements per rank, including odd lengths and aligned controls.
ELEMENTS = (512, 3073, 8192, 24577, 49152, 262144, 2097152)
REPEATS = 9


def measure(output, elements):
    rank = int(os.environ["LOCAL_RANK"])
    physical = os.environ["MACA_VISIBLE_DEVICES"].split(",")[rank]
    os.environ.update(MACA_VISIBLE_DEVICES=physical, CUDA_VISIBLE_DEVICES=physical)
    import torch
    import torch.distributed as dist
    from perf_modeler.c550_harness.native_mccl import NativeMCCL

    torch.cuda.set_device(0)
    dist.init_process_group("gloo")
    world = dist.get_world_size()
    print(f"rank {rank} initializing MCCL on physical GPU {physical}", flush=True)
    comm = NativeMCCL(dist.group.WORLD)
    print(f"rank {rank} initialized", flush=True)
    cases = []
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    for n in elements:
        for op in ("all_reduce", "all_gather"):
            source = torch.full((n,), rank + 1.0, device="cuda", dtype=torch.bfloat16)
            dest = torch.empty(n if op == "all_reduce" else n * world, device="cuda", dtype=source.dtype)
            def collective():
                if op == "all_reduce":
                    comm.exchange(source, dest, "allreduce")
                else:
                    ptr = ctypes.c_void_p
                    comm.call("mcclAllGather", ptr(source.data_ptr()), ptr(dest.data_ptr()),
                              ctypes.c_size_t(n), comm.dtype[source.dtype], comm.comm,
                              ptr(torch.cuda.current_stream().cuda_stream))
            for _ in range(3):
                collective()
            torch.cuda.synchronize()
            if op == "all_reduce":
                matches = dest.eq(world * (world + 1) // 2).all()
            else:
                expected = torch.arange(1, world + 1, device="cuda")[:, None]
                matches = dest.view(world, n).eq(expected).all()
            if not matches.item():
                raise RuntimeError(f"incorrect {op} result on rank {rank}, n={n}")
            with torch.profiler.profile(activities=activities) as profiler:
                dist.barrier()
                for _ in range(REPEATS):
                    collective()
                torch.cuda.synchronize()
            with TemporaryDirectory(dir=output) as temp:
                path = Path(temp) / "kineto.json"
                profiler.export_chrome_trace(str(path))
                events = json.loads(path.read_bytes())["traceEvents"]
            kernels = sorted((e for e in events if e.get("cat") == "kernel"
                              and e["name"].lower().startswith("mcclkernel_")), key=lambda e: e["ts"])
            if len(kernels) != REPEATS:
                raise ValueError(f"{op}: {len(kernels)} profiled kernels for {REPEATS} calls")
            cases.append({"op": op, "elements": n, "kernels": kernels})
            if rank == 0:
                print(f"{op} {n}: {kernels[0]['name']}", flush=True)
    comm.close()
    dist.destroy_process_group()
    result = {"rank": rank, "world": world, "physical_gpu": int(physical), "host": socket.gethostname(),
              "device": torch.cuda.get_device_name(0), "pytorch": torch.__version__,
              "environment": {k: v for k, v in os.environ.items() if k.startswith("MCCL_")},
              "dtype": "bfloat16", "repeats": REPEATS, "cases": cases}
    (output / f"rank-{rank}.json").write_text(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--elements", nargs="+", type=int, default=ELEMENTS)
    args = parser.parse_args()
    measure(args.out, args.elements)
