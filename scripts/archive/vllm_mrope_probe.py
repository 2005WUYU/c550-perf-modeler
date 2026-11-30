"""Pair source-derived M-RoPE kernels with the compiled service bodies on one C550."""

import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from statistics import median
import subprocess

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from native_kernels import (
    triton_poi_fused_1 as native_rotate,
    triton_poi_fused_arange_bitwise_and_eq_index_lt_remainder_select_split_where_0 as native_angles,
)
from operator_pmu_control import sample_pmu
from probe_trace_utils import profile


@triton.jit
def select_before_load(
    positions,
    table,
    cosine,
    sine,
    pitch,
    n,
    table_rows: tl.constexpr,
    width: tl.constexpr,
    prefix: tl.constexpr,
    axes: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    half = width // 2
    channel = lane % half
    token = lane // half
    live = token < n
    axis = tl.where(channel < prefix, channel % axes, 0)
    position = tl.load(positions + axis * pitch + token, live, 0)
    position = tl.where(position < 0, position + table_rows, position)
    addr = position * width + channel
    a = tl.load(table + addr, live, 0)
    b = tl.load(table + addr + half, live, 0)
    tl.store(cosine + lane, a, live)
    tl.store(sine + lane, b, live)


@triton.jit
def rotate_pair(
    k,
    q,
    cosine,
    sine,
    kout,
    qout,
    n,
    hk: tl.constexpr,
    hq: tl.constexpr,
    half: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One lane computes the two BF16 halves from the same pair of FP32 inputs.
    block = tl.program_id(0)
    kblocks = tl.cdiv(n * hk * half, BLOCK)
    if block < kblocks:
        pair = block * BLOCK + tl.arange(0, BLOCK)
        valid = pair < n * hk * half
        c = pair % half
        row = pair // half
        angle = (row // hk) * half + c
        position = row * 2 * half + c
        lo = tl.load(k + position, valid, 0).to(tl.float32)
        hi = tl.load(k + position + half, valid, 0).to(tl.float32)
        cs = tl.load(cosine + angle, valid, 0).to(tl.float32)
        sn = tl.load(sine + angle, valid, 0).to(tl.float32)
        tl.store(kout + position, lo * cs - hi * sn, valid)
        tl.store(kout + position + half, hi * cs + lo * sn, valid)
    else:
        pair = (block - kblocks) * BLOCK + tl.arange(0, BLOCK)
        valid = pair < n * hq * half
        c = pair % half
        row = pair // half
        angle = (row // hq) * half + c
        position = row * 2 * half + c
        lo = tl.load(q + position, valid, 0).to(tl.float32)
        hi = tl.load(q + position + half, valid, 0).to(tl.float32)
        cs = tl.load(cosine + angle, valid, 0).to(tl.float32)
        sn = tl.load(sine + angle, valid, 0).to(tl.float32)
        tl.store(qout + position, lo * cs - hi * sn, valid)
        tl.store(qout + position + half, hi * cs + lo * sn, valid)


class Selection(ctypes.Structure):
    _fields_ = [
        (n, ctypes.c_void_p)
        for n in (
            "positions",
            "table",
            "negative",
            "indices",
            "gathered",
            "cosine",
            "sine",
        )
    ] + [
        (n, ctypes.c_int)
        for n in ("n", "pitch", "table_rows", "width", "prefix", "axes")
    ]


def compile_selection():
    gcc = (
        subprocess.check_output(["g++", "-dumpversion"], text=True)
        .split(".")[0]
        .strip()
    )
    out = Path("mrope_select.so").resolve()
    src = Path(__file__).with_name("vllm_mrope_select.cu")
    subprocess.run(
        [
            "mxcc",
            f"-gcc-version={gcc}",
            "-std=c++17",
            "-O3",
            "-x",
            "maca",
            str(src),
            "-shared",
            "-fPIC",
            "-lmcruntime",
            "-o",
            str(out),
        ],
        check=True,
    )
    launch = ctypes.CDLL(str(out)).launch_selection
    launch.argtypes = [Selection] + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    launch.restype = ctypes.c_int
    return launch


def selected_settings(case):
    n = case["tokens"]
    groups = [
        ["st_0_pointwise"],
        ["st_1_pointwise"],
        ["st_3_gather"],
        ["st_4_cat", "st_6_cat"],
        ["st_5_cat", "st_7_cat"],
    ]
    if [r["stages"] for r in case["launches"]] != groups:
        return None
    configs = []
    for step, launch in enumerate(case["launches"]):
        p = launch["strategy"]
        tiles = dict(p["tile_sizes"])
        if p["vector_width_bytes"] != 16 or (step < 3 and tiles["P0_3"] != 3):
            return None
        if step in (3, 4) and (tiles["P1_20"] != 20 or tiles["P2_3"] != 3):
            return None
        rows = tiles[("P1_" if step < 3 else "P0_") + str(n)]
        cols = tiles["P2_128"] if step == 2 else tiles["P1_64"] if step > 2 else 1
        configs.append((step, rows, cols, p["block_threads"]))
    return configs


def prepare(case, table, launch, coordinate_case):
    src = case["contract"]
    n = case["tokens"]
    gen = torch.Generator(device="cuda").manual_seed(98913 + n)

    def draw(shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=gen)

    def reference(*args):
        scope = {"torch": torch, "F": F}
        exec(src["code"], scope)
        name = src["code"].split("def ")[1].split("(")[0]
        return scope[name](*args)

    stream = torch.cuda.current_stream().cuda_stream
    if case["family"] == "select_angles":
        (pitch, _) = src["inputs"]["positions"]["strides"]
        pos = torch.empty_strided((3, n), (pitch, 1), dtype=torch.int64, device="cuda")
        if coordinate_case == "text":
            pos.copy_(
                (torch.arange(n, device="cuda", dtype=torch.int64) + 73).expand(3, n)
            )
        else:
            pos.copy_(
                torch.randint(
                    -table.shape[0],
                    table.shape[0],
                    (3, n),
                    device="cuda",
                    generator=gen,
                )
            )
        expected = reference(pos, table)
        a, b = (torch.empty_like(x) for x in expected)
        anchor = a, b

        def native():
            native_angles[(triton.cdiv(n * 64, 1024),)](
                pos, table, a, b, pitch, n * 64, XBLOCK=1024, num_warps=4, num_stages=1
            )

        def direct():
            select_before_load[(triton.cdiv(n * 64, 1024),)](
                pos,
                table,
                a,
                b,
                pitch,
                n,
                table.shape[0],
                128,
                60,
                3,
                BLOCK=1024,
                num_warps=4,
                num_stages=1,
            )

        funcs = {"native": native, "one_pass_control": direct}
        configs = selected_settings(case)
        if configs is not None:
            negative = torch.empty((3, n), dtype=torch.bool, device="cuda")
            indices = torch.empty((3, n), dtype=torch.int64, device="cuda")
            rows = torch.empty((3, n, 128), dtype=table.dtype, device="cuda")
            retained = (negative, indices, rows)
            cfg = Selection(
                pos.data_ptr(),
                table.data_ptr(),
                negative.data_ptr(),
                indices.data_ptr(),
                rows.data_ptr(),
                a.data_ptr(),
                b.data_ptr(),
                n,
                pitch,
                table.shape[0],
                128,
                60,
                3,
            )

            def selected():
                _ = retained
                for args in configs:
                    rc = launch(cfg, *args, stream)
                    if rc:
                        raise RuntimeError(
                            f"launch_selection stage {args[0]} returned {rc}"
                        )

            funcs["selected"] = selected
    else:
        k = draw((n, 2, 128))
        q = draw((n, 16, 128))
        c = draw((n, 64))
        s = draw((n, 64))
        expected = reference(k, q, c, s)
        out_k, out_q = (torch.empty_like(x) for x in expected)
        anchor = out_k, out_q
        grid = triton.cdiv(k.numel(), 1024) + triton.cdiv(q.numel(), 1024)

        def native():
            native_rotate[(grid,)](
                k,
                c,
                s,
                q,
                out_k,
                out_q,
                k.numel(),
                q.numel(),
                XBLOCK=1024,
                num_warps=8,
                num_stages=1,
            )

        def control():
            rotate_pair[(grid,)](
                k,
                q,
                c,
                s,
                out_k,
                out_q,
                n,
                2,
                16,
                64,
                BLOCK=512,
                num_warps=8,
                num_stages=1,
            )

        funcs = {"native": native, "one_pass_control": control}
    accuracy = {}
    for name, fn in funcs.items():
        for buffer in anchor:
            buffer.fill_(float("nan"))
        fn()
        accuracy[name] = [
            {
                "mismatch": int((a != ref).count_nonzero()),
                "outside_tolerance": int(
                    (
                        ~torch.isclose(a.float(), ref.float(), **src["precision"])
                    ).count_nonzero()
                ),
                "max_abs": float((a.float() - ref.float()).abs().max()),
            }
            for a, ref in zip(anchor, expected)
        ]
    return funcs, accuracy


def main(plans_path, out, family=None):
    plans = json.load(gzip.open(plans_path))
    launch = compile_selection()
    table = torch.empty((1048576, 128), dtype=torch.bfloat16, device="cuda").uniform_(
        -1, 1
    )
    results = []
    for case in plans["cases"]:
        if family and case["family"] != family:
            continue
        modes = (
            ["text", "independent_axis_indices"]
            if case["family"] == "select_angles" and case["tokens"] in (4, 59)
            else ["text"]
        )
        for mode in modes:
            fns, accuracy = prepare(case, table, launch, mode)
            traces = profile(fns, 11)
            samples = {
                name: [sum(e["duration_us"] for e in run) for run in trials]
                for name, trials in traces.items()
            }
            pmu = {
                name: sample_pmu(
                    torch,
                    fn,
                    torch.cuda.synchronize,
                    2,
                    metrics=(
                        "dram_read_bytes",
                        "dram_write_bytes",
                        "l2_read_transactions",
                        "global_load_requests",
                        "global_store_requests",
                    ),
                )
                for name, fn in fns.items()
            }
            row = {
                "family": case["family"],
                "tokens": case["tokens"],
                "positions": mode,
                "accuracy": accuracy,
                "traces": traces,
                "device_us": {name: median(v) for name, v in samples.items()},
                "samples_us": samples,
                "counters": pmu,
            }
            results.append(row)
            with gzip.open(out, "wt") as f:
                json.dump(
                    {
                        "rows": results,
                        "device": str(torch.cuda.get_device_properties(0).uuid),
                        "finished": datetime.now(timezone.utc).isoformat(),
                    },
                    f,
                    separators=(",", ":"),
                )
            print(row["family"], row["tokens"], mode, row["device_us"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--family", choices=("select_angles", "rotate_key_query"))
    args = parser.parse_args()
    main(args.plans, args.raw, args.family)
