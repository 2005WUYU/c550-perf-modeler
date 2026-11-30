"""Replay the captured BF16 packed cache ABI using the selected tiled slot-write schedule."""

import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from statistics import median
import subprocess


class Layout(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_int)
        for name in (
            "tokens heads width page_size key_token key_head key_column value_token value_head "
            "value_column cache_page cache_head cache_token cache_column"
        ).split()
    ]


def signature(case):
    strategy = case["strategy"]
    if strategy["dag_id"] != "masked_indexed_writes":
        return None
    tile = dict(strategy["tile_sizes"])
    return (
        tile["rows"],
        tile["heads"],
        tile["columns"],
        strategy["block_threads"],
        strategy["vector_width_bytes"] // 2,
    )


def build(signatures, directory=None):
    directory = Path.cwd() if directory is None else Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    lines = []
    for index, sizes in enumerate(signatures):
        template = ",".join(map(str, sizes))
        lines.append(
            f"case {index}: return enqueue<{template}>(key,value,cache,slots,layout,stream);\n"
        )
    (directory / "kv_bindings.inc").write_text("".join(lines))
    gcc = (
        subprocess.check_output(["g++", "-dumpversion"], text=True)
        .split(".")[0]
        .strip()
    )
    output = (directory / "kv.so").resolve()
    source = Path(__file__).with_name("vllm_slot_write.cu")
    subprocess.run(
        [
            "mxcc",
            f"-gcc-version={gcc}",
            "-x",
            "maca",
            "-O3",
            "-std=c++17",
            "-I",
            str(directory),
            str(source),
            "-fPIC",
            "-shared",
            "-lmcruntime",
            "-o",
            str(output),
        ],
        check=True,
    )
    return load_launch(output)


def load_launch(output):
    library = ctypes.CDLL(str(output))
    function = library.launch_write
    function.argtypes = (
        [ctypes.c_int] + [ctypes.c_void_p] * 4 + [Layout, ctypes.c_void_p]
    )
    function.restype = ctypes.c_int
    return function


def allocate(spec, torch):
    shape, strides, offset = spec["shape"], spec["strides"], spec["offset_elements"]
    elements = offset + 1 + sum((s - 1) * d for s, d in zip(shape, strides))
    storage = torch.empty(elements, dtype=torch.bfloat16, device="cuda")
    return storage, storage.as_strided(shape, strides, offset)


def run_one(case, index, launch):
    import torch
    from vllm import _custom_ops as ops
    from probe_trace_utils import profile
    from operator_pmu_control import sample_pmu

    generator = torch.Generator(device="cuda").manual_seed(98907)
    _, key = allocate(case["key"], torch)
    _, value = allocate(case["value"], torch)
    for source in (key, value):
        source.copy_(
            torch.rand(
                source.size(), dtype=source.dtype, device="cuda", generator=generator
            )
        )
    storage, cache = allocate(case["cache"], torch)
    width = case["width"]
    pages, heads, page_size, _ = cache.shape
    k_cache, v_cache = cache.transpose(1, 2).split(width, dim=-1)
    slots = torch.tensor(case["slots"], dtype=torch.int64, device="cuda")
    live = slots >= 0
    locations = slots[live]
    if locations.unique().numel() != len(locations):
        raise ValueError(
            "Overlapping destinations do not define a deterministic KV write."
        )
    selected_page = locations // page_size
    selected_index = locations % page_size
    scale = torch.ones(1, device="cuda", dtype=torch.float32)
    layout = Layout(
        case["tokens"],
        heads,
        width,
        page_size,
        *key.stride(),
        *value.stride(),
        *cache.stride(),
    )
    stream = torch.cuda.current_stream().cuda_stream

    def candidate():
        rc = launch(
            index,
            key.data_ptr(),
            value.data_ptr(),
            cache.data_ptr(),
            slots.data_ptr(),
            layout,
            stream,
        )
        if rc:
            raise RuntimeError(f"write_slots launch returned {rc}")

    def native():
        ops.reshape_and_cache_flash(
            key, value, k_cache, v_cache, slots, "auto", scale, scale
        )

    # The source draws [0, 1). Every written BF16 differs from this sentinel.
    # Check both destination fields and scan every storage element for extra writes.
    sentinel = 99.0
    expected_updates = len(locations) * heads * width * 2
    functions = {"candidate": candidate, "native": native}
    errors = {}
    for name, fn in functions.items():
        storage.fill_(sentinel)
        fn()
        bad_k = int(
            (k_cache[selected_page, selected_index] != key[live]).count_nonzero()
        )
        bad_v = int(
            (v_cache[selected_page, selected_index] != value[live]).count_nonzero()
        )
        changed = sum(
            int((chunk != sentinel).count_nonzero())
            for chunk in storage.split(4 * 1024 * 1024)
        )
        errors[name] = {
            "wrong_key": bad_k,
            "wrong_value": bad_v,
            "changed_elements": changed,
            "expected_changed": expected_updates,
            "scan_storage_elements": storage.numel(),
        }
    torch.cuda.synchronize()
    traces = profile(functions, 11)
    samples = {
        k: [sum(e["duration_us"] for e in one) for one in trials]
        for k, trials in traces.items()
    }
    counters = {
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
        for name, fn in functions.items()
    }
    return {
        "case_id": case["case_id"],
        "signature": signature(case),
        "pages": pages,
        "storage_bytes": storage.numel() * storage.element_size(),
        "accuracy": errors,
        "traces": traces,
        "correct": all(
            not e["wrong_key"]
            and not e["wrong_value"]
            and e["changed_elements"] == expected_updates
            for e in errors.values()
        ),
        "samples_us": samples,
        "device_us": {k: median(v) for k, v in samples.items()},
        "counters": counters,
    }


def main(plans_path, raw):
    import torch, vllm
    from vllm import _custom_ops

    with gzip.open(plans_path, "rt") as f:
        plans = json.load(f)
    configs = list(
        dict.fromkeys(x for r in plans["cases"] if (x := signature(r)) is not None)
    )
    launch = build(configs)
    result = {
        "torch": torch.__version__,
        "vllm": vllm.__version__,
        "uuid": str(torch.cuda.get_device_properties(0).uuid),
        "native_schema": str(
            torch.ops._C_cache_ops.reshape_and_cache_flash.default._schema
        ),
        "cases": [],
    }
    for case in plans["cases"]:
        config = signature(case)
        measured = (
            run_one(case, configs.index(config), launch)
            if config is not None
            else {
                "case_id": case["case_id"],
                "reason": "Selected DAG has no slot-write implementation.",
            }
        )
        result["cases"].append(measured)
        result["finished"] = datetime.now(timezone.utc).isoformat()
        with gzip.open(raw, "wt") as f:
            json.dump(result, f, separators=(",", ":"))
        print(
            "case",
            len(result["cases"]),
            case["case_id"],
            measured.get("correct"),
            measured.get("device_us"),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plans", type=Path)
    p.add_argument("evidence", type=Path)
    args = p.parse_args()
    main(args.plans, args.evidence)
