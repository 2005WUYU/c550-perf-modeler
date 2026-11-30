"""Isolate two ATen binary broadcasts using identical FP32 values and a preallocated output."""
import argparse
import ctypes
import gzip
import json
import math
import socket
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from operator_pmu_control import sample_pmu
from pmu_inventory import inventory


def native_op(entry, x, rhs, out, multiply, mode, gx, threads, stream):
    rows, cols = x.shape
    s0, s1 = rhs.expand_as(x).stride()
    args = (x.data_ptr(), rhs.data_ptr(), out.data_ptr(), multiply, mode, rows, cols,
            x.stride(0), s0, s1, gx, threads, stream)
    def execute():
        result = entry(*args)
        if result:
            raise RuntimeError(f"binary_out returned {result}")
    return execute


def capture_trace(torch, actions):
    from perf_modeler.c550_harness.operator_trace import extract_invocations
    kinds = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    names = []
    with torch.profiler.profile(activities=kinds) as trace:
        for name, prepare, fn in actions:
            if prepare:
                prepare()
            names.append(name)
            with torch.profiler.record_function(name):
                fn()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "trace.json"
        trace.export_chrome_trace(str(path))
        raw = json.loads(path.read_bytes())["traceEvents"]
    return extract_invocations(raw, names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    import torch
    torch.cuda.set_device(0)
    torch.manual_seed(71129)
    device = torch.cuda.get_device_properties(0)
    stream = torch.cuda.current_stream().cuda_stream
    entry = ctypes.CDLL(str(args.library.resolve())).binary_out
    entry.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 9 + [ctypes.c_void_p]
    entry.restype = ctypes.c_int
    rows, max_cols = 79, 1153
    master_x = torch.randn((rows, max_cols), device="cuda")
    row = torch.randn((rows, 1), device="cuda")
    channel = torch.randn((max_cols,), device="cuda")
    master_activation = (master_x + row).relu()
    flush = torch.empty(64 * 1024**2 // 4, device="cuda")
    def cold():
        flush.fill_(1)
        torch.cuda.synchronize()
    available = inventory()
    wanted = ("dram_read_bytes", "dram_write_bytes", "l2_read_transactions", "inst_fp_32",
              "inst_executed", "inst_integer", "inst_compute_ld_st", "gld_transactions")
    metrics = [m for m in wanted if m in available]
    raw = dict(device=device.name, uuid=str(device.uuid), host=socket.gethostname(), torch=torch.__version__,
               captured_at=datetime.now(timezone.utc).isoformat(), seed=71129, repeats=args.repeats,
               metric_descriptions={m: available[m] for m in metrics}, flush_bytes=flush.numel()*4, groups=[])

    # The two padded cases share backing tensors. Removing one last column changes only the mask in
    # the equal-geometry native controls. Changing the pitch preserves shape and logical values.
    def backing(source, pitch):
        store = torch.empty((rows, pitch), device="cuda")
        store[:, :max_cols].copy_(source)
        return store
    for operation, source, vector in (("row_add", master_x, row), ("channel_mul", master_activation, channel)):
        multiply = operation == "channel_mul"
        fn = torch.mul if multiply else torch.add
        backings = {pitch: (backing(source, pitch), torch.empty((rows,pitch), device="cuda"))
                    for pitch in (max_cols, 1280)}
        for label, cols, pitch in (("base", 1153, 1153), ("padded", 1153, 1280),
                                    ("last_lane", 1152, 1280)):
            store, output_store = backings[pitch]
            x, out = store[:, :cols], output_store[:, :cols]
            v = vector[:cols] if multiply else vector
            dense = v.expand_as(x).contiguous()
            def aten_bcast(): return fn(x, v, out=out)
            def aten_dense(): return fn(x, dense, out=out)
            for _ in range(3):
                aten_bcast(); aten_dense()
            torch.cuda.synchronize()
            observed = capture_trace(torch, [("launch", None, aten_bcast)])["launch"]
            event, = observed
            geom = event["details"]
            # Every native arm uses the base ATen two-dimensional grid for the same operation,
            # including when a strided-output ATen implementation changes for the padded cases.
            if label == "base":
                gx, gy, gz = geom["grid"]
                nt, ty, tz = geom["block"]
                if (gy, gz, ty, tz) != (rows, 1, 1, 1):
                    raise ValueError(f"Expected a row-parallel broadcast: {geom}")
            ops = {"aten_bcast": aten_bcast, "aten_dense": aten_dense}
            for key, operand, mode, grid_x, block in (
                    ("native_runtime", v, 0, gx, nt),
                    ("native_dense", dense, 0, gx, nt),
                    ("native_special", v, 2 if multiply else 1, gx, nt),
                    ("native_wider", v, 2 if multiply else 1, max(1, math.ceil(gx*nt/256)), 256)):
                ops[key] = native_op(entry, x, operand, out, multiply, mode, grid_x, block, stream)
            expected = fn(x, v)
            for execute in ops.values():
                out.fill_(float("nan"))
                execute()
                torch.testing.assert_close(out, expected, atol=0, rtol=0)
            def warm(execute):
                def prepare():
                    execute()
                    torch.cuda.synchronize()
                return prepare
            states = ("hot", "flushed") if label == "base" else ("hot",)
            arms = [(name, state, warm(execute) if state=="hot" else cold, execute)
                    for name, execute in ops.items() for state in states]
            actions = []
            for iteration in range(args.repeats):
                offset = iteration % len(arms)
                order = arms[offset:] + arms[:offset]
                for name, state, prepare, execute in order:
                    actions.append((f"{name}/{state}/{iteration}", prepare, execute))
            spans = capture_trace(torch, actions)
            counters = {}
            if label == "base":
                for name, state, prepare, execute in arms:
                    counters[f"{name}/{state}"] = sample_pmu(torch, execute, prepare, 3, metrics=metrics)
            raw["groups"].append(dict(operation=operation, layout=label, rows=rows, cols=cols, pitch=pitch,
                                      input_ptr=x.data_ptr(), output_ptr=out.data_ptr(), vector_ptr=v.data_ptr(),
                                      vector_stride=list(v.expand_as(x).stride()), dense_stride=list(dense.stride()),
                                      real_broadcast=event, max_abs_error=0, invocations=spans, counters=counters))
    with gzip.open(args.out, "wt") as f:
        json.dump(raw, f, separators=(",",":"))


if __name__ == "__main__":
    main()
