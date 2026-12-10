"""Profile the old and new layouts with identical FP32 arithmetic and pointers."""
import argparse
import ctypes
import gzip
import json
import socket
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def layout_arguments(strategy, scratch_edge):
    tile = tuple(extent for _, extent in strategy["tile_sizes"])
    mapping = 2 if scratch_edge else int(bool(strategy.get("row_vector_elements")))
    return (mapping, *tile, strategy["block_threads"], strategy["vector_width_bytes"])


def static_symbol(expression, layout):
    return "launch_static_" + expression + "_" + "_".join(map(str, layout))


def generate_header(plans, path):
    expressions = {"affine": "Affine", "row_bias_relu_scale": "RowBiasReluScale"}
    functions = {}
    for case in plans["cases"]:
        for name in ("old", "selected"):
            spec = case["implementations"][name]
            layout = layout_arguments(spec["strategy"], spec.get("shared_edge", False))
            mapping, rows, cols, threads, nbytes = layout
            expression = case["expression"]
            symbol = static_symbol(expression, layout)
            params = f"Expression::{expressions[expression]}, {nbytes // 4}, {rows}, {cols}, {threads}, {mapping}"
            functions[symbol] = (
                f'extern "C" int {symbol}(const float* x, const float* a, const float* b, float* out, '
                f'int rows, int cols, mcStream_t stream) {{\n'
                f'    return launch_static<{params}>(x, a, b, out, rows, cols, stream);\n}}\n')
    path.write_text("\n".join(functions.values()))


def bind(library, case, strategy, tensors, out, stream, scratch_edge, static=False):
    x, a, b = tensors
    layout = layout_arguments(strategy, scratch_edge)
    mapping, tile_rows, tile_cols, threads, width = layout
    if static:
        entry = getattr(library, static_symbol(case["expression"], layout))
        geometry = tuple(x.shape)
    elif case["expression"] == "row_bias_relu_scale":
        entry = library.launch_row_bias_relu_scale
        geometry = (*x.shape, *layout)
    elif mapping == 1:
        entry = library.launch_flat_affine
        geometry = (*x.shape, threads, threads, width)
    else:
        entry = library.launch_planned_affine
        geometry = (*x.shape, tile_rows, tile_cols, threads, width)
    entry.restype = ctypes.c_int
    entry.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * len(geometry) + [ctypes.c_void_p]
    args = (x.data_ptr(), a.data_ptr(), b.data_ptr(), out.data_ptr(), *geometry, stream)
    def run():
        status = entry(*args)
        if status:
            raise RuntimeError(f"MACA launch returned {status}")
    return run


def capture(torch, case, library, repeats, static_library, include_packed):
    tensors = [torch.randn(shape, device="cuda", dtype=torch.float32) for shape in case["shapes"]]
    x, a, b = tensors
    out = torch.empty_like(x)
    def reference():
        return (x + a).relu() * b if case["expression"] == "row_bias_relu_scale" else x * a + b
    expected = reference()
    stream = torch.cuda.current_stream().cuda_stream
    implementations = case["implementations"]
    if static_library:
        implementations = {}
        for name in ("old", "selected"):
            baseline = case["implementations"][name]
            implementations[name] = baseline
            implementations[name + "_static"] = {**baseline, "static": True}
        if include_packed:
            implementations["packed_control"] = case["implementations"]["packed_control"]
    ops = {}
    for name, data in implementations.items():
        static = data.get("static", False)
        ops[name] = bind(static_library if static else library, case, data["strategy"],
                         tensors, out, stream, data.get("shared_edge", False), static)
    for name, implementation in ops.items():
        out.fill_(float("nan"))
        implementation()
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
    ops["eager"] = reference
    names = list(ops)
    for _ in range(4):
        for run in ops.values():
            run()
    torch.cuda.synchronize()
    markers = []
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as profiler:
        for repeat in range(repeats):
            offset = repeat % len(names)
            for name in names[offset:] + names[:offset]:
                mark = f"{name}/{repeat}"
                markers.append(mark)
                with torch.profiler.record_function(mark):
                    ops[name]()
    torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "device.json"
        profiler.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    return {**case, "implementations": implementations, "max_abs_error_vs_eager": {k: 0 for k in implementations},
            "markers": markers, "trace_events": [e for e in events if e.get("cat") in
                                                  {"user_annotation", "kernel", "cuda_runtime", "cpu_op"}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--generate-static-header", type=Path)
    parser.add_argument("--static-library", type=Path)
    parser.add_argument("--include-packed", action="store_true",
                        help="Interleave the dynamic packed control with both dynamic/static layout pairs")
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    plans = json.loads(args.plans.read_text())
    if args.generate_static_header:
        generate_header(plans, args.generate_static_header)
        return
    if not args.library or not args.out:
        parser.error("capture requires --library and --out")
    import torch
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    lib = ctypes.CDLL(str(args.library.resolve()))
    static_lib = ctypes.CDLL(str(args.static_library.resolve())) if args.static_library else None
    raw = {"captured_at": datetime.now(timezone.utc).isoformat(), "device": props.name,
           "static_control": bool(static_lib),
           "includes_packed_control": args.include_packed,
           "uuid": str(props.uuid), "host": socket.gethostname(), "torch": torch.__version__, "cases": []}
    for case in plans["cases"]:
        torch.manual_seed(case["seed"])
        raw["cases"].append(capture(torch, case, lib, args.repeats, static_lib, args.include_packed))
    with gzip.open(args.out, "wt") as dst:
        json.dump(raw, dst, separators=(",", ":"))


if __name__ == "__main__":
    main()
