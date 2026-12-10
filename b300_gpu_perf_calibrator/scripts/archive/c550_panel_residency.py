"""Compare eight uses of one BSM panel with eight disjoint panels inside one native launch."""
import argparse
import ctypes
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import tempfile

COUNTERS = ("dram_read_transactions", "l2_read_transactions", "global_load_requests", "inst_executed")


def compile_probe():
    source = Path(__file__).with_suffix(".cu")
    lib_path, ir_path = Path("panel-residency.so"), Path("panel-residency.ll")
    flags = ["mxcc", "-gcc-version=11", "-std=c++17", "-x", "maca", "-O3"]
    subprocess.run([*flags, "-shared", "-fPIC", str(source), "-lmcruntime", "-o", str(lib_path)], check=True)
    subprocess.run([*flags, "-maca-device-only", "-emit-llvm", "-S", str(source), "-o", str(ir_path)], check=True)
    lib = ctypes.CDLL(str(lib_path.resolve()))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    lib.run_residency.argtypes = [ptr, ptr, ptr, integer, integer, integer, integer, ptr]
    lib.sweep.argtypes = [ptr, ptr, integer, integer, ptr]
    return lib, {p.name: sha256(p.read_bytes()).hexdigest() for p in (source, lib_path, ir_path)}


def checked(code):
    if code:
        raise RuntimeError(f"MACA launch returned {code}")


def check_output(out, expected, mode, threads, timed):
    actual = out.cpu()
    bad = actual != expected
    if bad.any():
        locs = bad.nonzero()[:12].tolist()
        examples = [(b, t, int(actual[b,t]), int(expected[b,t])) for b, t in locs]
        difference = (actual.long() - expected.long()).abs()
        raise ValueError(f"threads={threads} mode={mode} clock={timed} wrong={int(bad.sum())}/{bad.numel()} "
                         f"max_abs={int(difference.max())} (CTA,lane,actual,expected)={examples} "
                         f"first_CTA_lane_0_64={actual[0,::64].tolist()} expected={expected[0,::64].tolist()}")


def capture():
    import torch
    from operator_pmu_control import sample_pmu
    from perf_modeler.c550_harness.operator_trace import extract_invocations
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--profile", type=Path, default=Path("profiles/c550_operator_profile.json"))
    parser.add_argument("--partial-overlap", action="store_true",
                        help="Also exercise strides of one, two and three quarters of one panel.")
    parser.add_argument("--cross-grids", action="store_true", help="Cross both CTA sizes with both grid sizes.")
    args = parser.parse_args()
    profile = json.loads(args.profile.read_bytes())
    lib, hashes = compile_probe()
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    device = torch.cuda.get_device_properties(0)
    aps = device.multi_processor_count
    stream = torch.cuda.current_stream().cuda_stream
    sweep_bytes = profile["quota"]["l2_cache_total_bytes"] * 4
    sweep_src = torch.ones(sweep_bytes // 4, dtype=torch.int32, device="cuda")
    sweep_sink = torch.empty(aps * 256, dtype=torch.int32, device="cuda")

    def clear():
        checked(lib.sweep(sweep_src.data_ptr(), sweep_sink.data_ptr(), sweep_src.numel() // 4, aps, stream))

    def prepare_counter():
        clear()
        torch.cuda.synchronize()

    raw = {"device": device.name, "uuid": str(device.uuid), "torch": torch.__version__,
           "captured_at": datetime.now(timezone.utc).isoformat(), "compiled_sha256": hashes,
           "sweep_bytes": sweep_bytes, "clock_fields": ["start_offset", "issue_elapsed", "ready_elapsed"],
           "clock_owner": "thread 0 in the first wave of each CTA; cycles relative to that CTA's first issue",
           "cases": []}
    grids = [(128, aps), (256, 2 * aps)]
    if args.cross_grids:
        grids += [(128, 2 * aps), (256, aps)]
    for threads, blocks in grids:
        # Keep the two variants' base pointer, alignment and very first issued address identical.
        shape = (blocks, 8, threads, 4)
        host = torch.arange(blocks * 8 * threads * 4, dtype=torch.int32).remainder(65521).reshape(shape)
        source = host.reshape(-1).cuda()  # Preserve the native Vec array layout across the device copy.
        out = torch.empty((blocks, threads), dtype=torch.int32, device="cuda")
        stamps = torch.empty((blocks, 8, 3), dtype=torch.int32, device="cuda")
        ops, data = {}, {}
        strides = {"same_panel": 0, "disjoint_panels": threads}
        if args.partial_overlap:
            strides.update({f"stride_{quarters}q": threads * quarters // 4 for quarters in (1, 2, 3)})
        vectors = host.reshape(blocks, 8 * threads, 4)
        for name, stride in strides.items():
            def run(timed=False, stride=stride):
                checked(lib.run_residency(source.data_ptr(), out.data_ptr(), stamps.data_ptr(), threads, blocks,
                                          int(timed), stride, stream))
            refs = sum(vectors[:, step*stride:step*stride+threads].sum(-1) for step in range(8))
            expected = torch.roll(refs, shifts=-64, dims=1).int()
            run()
            check_output(out, expected, name, threads, False)
            entries = []
            for _ in range(7):
                clear()
                run(True)
                entries.append(stamps.cpu().tolist())
                check_output(out, expected, name, threads, True)
            ops[name] = run
            data[name] = {"stride_vectors": stride, "unique_source_bytes": blocks * (threads + 7 * stride) * 16,
                          "expected_wave_bsm_requests": blocks * (threads // 64) * 8,
                          "checksum_matches_all_words": True, "clock_runs": entries}
        tags = {name: [] for name in strides}
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
            for trial in range(9):
                order = list(strides)
                random.Random(98630 + trial).shuffle(order)
                for name in order:
                    clear()
                    tag = f"residency/{name}/{trial}"
                    tags[name].append(tag)
                    with torch.profiler.record_function(tag):
                        ops[name]()
            torch.cuda.synchronize()
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "profile.json"
            prof.export_chrome_trace(str(trace))
            events = extract_invocations(json.loads(trace.read_bytes())["traceEvents"], sum(tags.values(), []))
        for name in strides:
            data[name]["invocations"] = [events[t] for t in tags[name]]
            data[name]["pmu"] = sample_pmu(torch, ops[name], prepare_counter, 3, metrics=COUNTERS)
        raw["cases"].append({"threads": threads, "blocks": blocks, "panels": 8, "variants": data})
        print(threads, blocks, {k: v["pmu"]["sdk_counts"] for k, v in data.items()}, flush=True)
    with gzip.open(args.out, "wt") as output:
        json.dump(raw, output, separators=(",", ":"))


if __name__ == "__main__":
    capture()
