"""Measure direct and graph-replayed contiguous device-to-device copy activities on one C550."""
import argparse
import ctypes
import json
import random
import socket
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--order-seed", type=int, help="shuffle size order; use distinct byte counts for transfer checks")
    args = parser.parse_args()
    import torch
    torch.cuda.set_device(0)
    lib = ctypes.CDLL("/opt/maca/lib/libmcruntime.so")
    memcpy = lib.mcMemcpyAsync
    ptr = ctypes.c_void_p
    memcpy.argtypes = [ptr, ptr, ctypes.c_size_t, ctypes.c_int, ptr]
    memcpy.restype = ctypes.c_int
    stream = torch.cuda.current_stream()
    from perf_modeler.c550_harness.maca_capture import capture_single_stream, maca_stream
    sizes = [64, 512, 2048, 8192, 32768, 131072, 524288, 2097152, 8388608, 33554432]
    if args.order_seed is not None:
        sizes += [6144, 49152, 196608, 786432, 3145728]
        random.Random(args.order_seed).shuffle(sizes)
    rows = []
    for n in sizes:
        src = torch.arange(n, dtype=torch.uint8, device="cuda")
        dst = torch.empty_like(src)
        def copy():
            status = memcpy(dst.data_ptr(), src.data_ptr(), n, 3, stream.cuda_stream)
            if status:
                raise RuntimeError(f"mcMemcpyAsync returned {status}")
        for _ in range(8):
            copy()
        stream.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(17):
                copy()
        stream.synchronize()
        torch.testing.assert_close(dst, src)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sdma.json"
            prof.export_chrome_trace(str(path))
            events = [e for e in json.loads(path.read_bytes())["traceEvents"]
                      if e.get("cat") == "gpu_memcpy"]
        with maca_stream(torch, 0) as capture_stream:
            graph = torch.cuda.CUDAGraph()
            with capture_single_stream(torch, capture_stream, graph):
                status = memcpy(dst.data_ptr(), src.data_ptr(), n, 3, capture_stream.cuda_stream)
                if status:
                    raise RuntimeError(f"mcMemcpyAsync status={status}")
            capture_stream.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA]) as prof:
                for _ in range(17):
                    graph.replay()
            torch.cuda.synchronize()
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "graph.json"
                prof.export_chrome_trace(str(path))
                graph_events = [e for e in json.loads(path.read_bytes())["traceEvents"]
                                if e.get("cat") == "gpu_memcpy"]
            del graph
        rows.append({"bytes": n, "activities": events, "graph_activities": graph_events})
    args.out.write_text(json.dumps({"host": socket.gethostname(), "torch": torch.__version__,
                                    "operation": "mcMemcpyAsync(DeviceToDevice), contiguous allocations, one stream",
                                    "samples": rows}, separators=(",", ":")))


if __name__ == "__main__":
    main()
