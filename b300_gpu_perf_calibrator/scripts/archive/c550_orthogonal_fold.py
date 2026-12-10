"""Measure resident FP32 reduction/exchange separately from indexed operand delivery."""
import argparse
import ctypes
import gzip
import json
import random
import subprocess
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from statistics import median

import torch
from c550_source_candidates import trace_pair
from perf_modeler.c550_harness.operator_trace import extract_invocations


def reference(seed, lanes, waves, count, rounds, exchange, channels=1):
    x = seed.reshape(waves, 64 // lanes, lanes, 1)
    coef = torch.arange(1, count + 1).float() / (count + 1)
    data = x * coef + 0.25
    offsets = torch.arange(channels).float() * 0.03125
    for _ in range(rounds):
        if exchange:
            row = data.mean(2, keepdim=True)
            maximum = row.amax()
            w = (row - maximum).exp2()
            if channels == 1:
                value = (w * data).mean((0, 1, 3), keepdim=True)
            else:
                vals = data.unsqueeze(-1) + offsets.view(1, 1, 1, 1, channels)
                accum = (w.unsqueeze(-1) * vals).sum((0, 1, 3), keepdim=True)
                mass = w.sum((0, 1, 3), keepdim=True).unsqueeze(-1)
                value = accum.sum(-1) / (channels * mass.squeeze(-1))
        else:
            row = data / lanes
            maximum = row.amax(-1, keepdim=True)
            w = (row - maximum).exp2()
            if channels == 1:
                value = (w * data).sum(-1, keepdim=True) / (count * waves * (64 // lanes))
            else:
                vals = data.unsqueeze(-1) + offsets.view(1, 1, 1, 1, channels)
                accum = (w.unsqueeze(-1) * vals).sum(-2, keepdim=True)
                mass = w.sum(-1, keepdim=True).unsqueeze(-1)
                value = accum.sum(-1) / (channels * mass.squeeze(-1))
        data = data * 0.25 + value * 0.25 + x * 0.25
    return data[..., 0].reshape(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels", default="1", help="Comma-separated channel counts (e.g. 1,4,8)")
    parser.add_argument("--lanes", default="1,4,8,16,64", help="Comma-separated lane counts")
    parser.add_argument("--output", type=Path, default=Path("fold.json.gz"))
    args = parser.parse_args()

    groups = tuple(int(x) for x in args.lanes.split(",") if x)
    channel_counts = tuple(int(x) for x in args.channels.split(",") if x)
    waves = (1, 2, 4, 8)
    items = (1, 4, 16, 32)
    configs = list(product(groups, waves, items, (False, True), channel_counts))
    lines = [
        f"case {index}: orthogonal_fold<{l},{w},{n},{str(exchange).lower()},{c}><<<grid,{w*64},0,stream>>>(seed,out,rounds); break;"
        for index, (l, w, n, exchange, c) in enumerate(configs)
    ]
    Path("fold_launches.inc").write_text("\n".join(lines))
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).split(".")[0].strip()
    command = ["mxcc", f"-gcc-version={gcc}", "-x", "maca", "-O3", "-std=c++17", "-I.", str(Path(__file__).with_suffix(".cu"))]
    subprocess.run(command + ["-fPIC", "-shared", "-lmcruntime", "-o", "fold.so"], check=True)
    subprocess.run(command + ["-maca-device-only", "-S", "-emit-llvm", "-o", "fold.ll"], check=True)
    lib = ctypes.CDLL(str(Path("fold.so").resolve()))
    lib.run_fold.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    device = torch.cuda.get_device_properties(0)
    stream = torch.cuda.current_stream().cuda_stream
    grids = (1, 16, 64, device.multi_processor_count)
    seed = torch.linspace(0.125, 0.875, 512, device="cuda")
    output = torch.empty((max(grids), 512), device="cuda")
    rows = []
    for grid in grids:
        def variant(index, rounds):
            def launch():
                status = lib.run_fold(index, seed.data_ptr(), output.data_ptr(), grid, rounds, stream)
                if status:
                    raise RuntimeError(f"MACA launch {status}")
            return launch

        methods = {}
        for index, (lanes, participants, count, exchange, channels) in enumerate(configs):
            for rounds in (2, 10):
                name = f"{lanes},{participants},{count},{int(exchange)},{channels},{rounds}"
                call = variant(index, rounds)
                call()
                if grid == 1:
                    baseline = reference(seed.cpu()[: participants * 64], lanes, participants, count, rounds, exchange, channels)
                    observed = output[0, :lanes].cpu()
                    torch.testing.assert_close(observed, baseline[:lanes], atol=1e-5, rtol=1e-4)
                methods[name] = call
        keys = list(methods)
        random.Random(grid).shuffle(keys)
        marks, raw = trace_pair({k: methods[k] for k in keys}, 7)
        activities = extract_invocations(raw, [m for ls in marks.values() for m in ls])
        for index, (lanes, participants, count, exchange, channels) in enumerate(configs):
            samples = {}
            for rounds in (2, 10):
                calls = marks[f"{lanes},{participants},{count},{int(exchange)},{channels},{rounds}"]
                samples[rounds] = [sum(v["duration_us"] for v in activities[c]) for c in calls]
            rows.append(
                dict(
                    grid=grid,
                    lanes=lanes,
                    waves=participants,
                    items=count,
                    exchange=exchange,
                    channels=channels,
                    samples=samples,
                    us=(median(samples[10]) - median(samples[2])) / 8,
                )
            )
    with gzip.open(args.output, "wt") as f:
        json.dump(
            dict(captured=datetime.now(timezone.utc).isoformat(), uuid=str(device.uuid), device=device.name, cases=rows),
            f,
            separators=(",", ":"),
        )


if __name__ == "__main__":
    main()
