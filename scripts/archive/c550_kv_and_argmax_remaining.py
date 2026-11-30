"""Measure remaining unverified vLLM KV cache writes and aten::argmax shapes on C550."""

import argparse
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import socket
import subprocess
import tempfile

from c550_indirect_store_cases import layout_constants
from c550_pull_split_eval import _eval_case as eval_split_case, _setup_kernels
from operator_pmu_control import sample_pmu
from probe_trace_utils import profile, representative
from vllm_kv_probe import Layout, allocate, load_launch


def compile_kv_cases(cases, build_dir: Path):
    """Compile static-layout write_slots kernels from vllm_slot_write.cu."""
    build_dir.mkdir(parents=True, exist_ok=True)
    bindings = []
    layouts = []
    position = {}
    for case in cases:
        numbers = layout_constants(case)
        alignment = case["model"]["kernel_spec"]["tags"]["masked_write"]["full_lane_vector_alignment_bytes"]
        for name, config in case["configs"].items():
            rows, heads, cols, threads, vbytes = config["geometry"]
            vec = vbytes // 2
            modes = (True, False) if name == "chosen" else (True,)
            for static in modes:
                ordinal = len(bindings)
                args = [str(i) for i in (rows, heads, cols, threads, vec)]
                if static:
                    fields = ",".join(map(str, numbers))
                    aligned = alignment >= vbytes and cols % vec == 0
                    flat = numbers[10] == numbers[3] * numbers[12]
                    layouts.append(
                        f"struct Layout{ordinal} {{ "
                        f"static constexpr bool flat_slots={str(flat).lower()}, full_vectors={str(aligned).lower()};"
                        f"__device__ static Layout resolve(Layout) {{return Layout{{{fields}}};}} }};\n"
                    )
                    args.append(f"Layout{ordinal}")
                run_name = name if static else "runtime_geometry"
                position[case["case_id"], run_name] = ordinal
                bindings.append(
                    f"case {ordinal}: return enqueue<{','.join(args)}>(key,value,cache,slots,layout,stream);\n"
                )
    (build_dir / "kv_layouts.inc").write_text("".join(layouts), encoding="utf8")
    (build_dir / "kv_bindings.inc").write_text("".join(bindings), encoding="utf8")
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    source = Path(__file__).with_name("vllm_slot_write.cu").resolve()
    so_path = (build_dir / "kv_remaining.so").resolve()
    subprocess.run(
        [
            "mxcc",
            f"-gcc-version={gcc}",
            "-x",
            "maca",
            "-O3",
            "-std=c++17",
            "-DSTATIC_SLOT_LAYOUTS",
            "-I",
            str(build_dir),
            str(source),
            "-fPIC",
            "-shared",
            "-lmcruntime",
            "-o",
            str(so_path),
        ],
        check=True,
    )
    return load_launch(so_path), position


def resolve_native_kv_op(torch, native_library):
    """Locate vLLM reshape_and_cache_flash either from custom library or installed package."""
    if native_library is not None:
        torch.ops.load_library(str(native_library))
        return torch.ops._C_cache_ops.reshape_and_cache_flash.default
    from vllm import _custom_ops as ops

    def _call(key, value, k_cache, v_cache, slots, kv_cache_dtype, k_scale, v_scale):
        ops.reshape_and_cache_flash(
            key, value, k_cache, v_cache, slots, kv_cache_dtype, k_scale, v_scale
        )

    return _call


def measure_kv_case(case, launch, position, native_op, flush):
    """Run full-buffer sentinel accuracy check and 30-iter L2-flushed profiling."""
    import torch

    inputs = case["contract"]["inputs"]
    _, key = allocate(inputs["key"], torch)
    _, value = allocate(inputs["value"], torch)
    rng = torch.Generator(device="cuda").manual_seed(98986)
    for tensor in (key, value):
        tensor.copy_(torch.rand(tensor.shape, device="cuda", dtype=tensor.dtype, generator=rng))
    storage, cache = allocate(inputs["cache"], torch)
    slots = torch.tensor(case["slots"], dtype=torch.int64, device="cuda")
    live = slots >= 0
    loc = slots[live]
    width = key.shape[-1]
    k_view, v_view = cache.transpose(1, 2).split(width, dim=-1)
    idx = (loc // cache.shape[2], loc % cache.shape[2])
    scale = torch.ones(1, device="cuda", dtype=torch.float32)
    stream = torch.cuda.current_stream().cuda_stream
    shape = Layout(*layout_constants(case))

    def invoke(ordinal):
        rc = launch(
            ordinal,
            key.data_ptr(),
            value.data_ptr(),
            cache.data_ptr(),
            slots.data_ptr(),
            shape,
            stream,
        )
        if rc:
            raise RuntimeError(f"launch_write returned {rc}")

    fns = {
        "native": lambda: native_op(key, value, k_view, v_view, slots, "auto", scale, scale)
    }
    for name in [*case["configs"], "runtime_geometry"]:
        index = position[case["case_id"], name]
        fns[name] = lambda i=index: invoke(i)

    expected = loc.numel() * key.shape[1] * width * 2
    accuracy = {}
    for name, fn in fns.items():
        storage.fill_(99)
        fn()
        changed = sum(int(torch.count_nonzero(chunk != 99)) for chunk in storage.split(4194304))
        bad_k = int(torch.count_nonzero(k_view[idx] != key[live]))
        bad_v = int(torch.count_nonzero(v_view[idx] != value[live]))
        accuracy[name] = {
            "wrong_key": bad_k,
            "wrong_value": bad_v,
            "changed": changed,
            "expected_changed": expected,
            "correct": (bad_k == 0 and bad_v == 0 and changed == expected),
        }

    def prep():
        flush.fill_(1.0)
        torch.cuda.synchronize()

    traces = profile(fns, 30, prepare=prep)
    timing = {}
    for name, trials in traces.items():
        center, samples, typical = representative(trials)
        timing[name] = {
            "median_us": round(center, 3),
            "samples_us": [round(float(x), 3) for x in samples],
            "typical": typical,
        }

    counters = {}
    for name in ("native", "chosen", "runtime_geometry"):
        if name in fns:
            counters[name] = sample_pmu(
                torch,
                fns[name],
                prep,
                2,
                metrics=(
                    "global_load_requests",
                    "global_store_requests",
                    "l2_read_transactions",
                    "dram_read_bytes",
                    "dram_write_bytes",
                ),
            )
    return {
        "case_id": case["case_id"],
        "accuracy": accuracy,
        "timing": timing,
        "traces": traces,
        "counters": counters,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--native-library", type=Path, default=None)
    args = parser.parse_args()

    import torch

    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(98986)

    with gzip.open(args.plans, "rt", encoding="utf8") as stream:
        plans = json.load(stream)

    flush = torch.empty(16 * 1024 * 1024, dtype=torch.float32, device="cuda")
    native_op = resolve_native_kv_op(torch, args.native_library)

    kv_results = []
    with tempfile.TemporaryDirectory() as tmp:
        launch, position = compile_kv_cases(plans["kv_cases"], Path(tmp))
        for case in plans["kv_cases"]:
            obs = measure_kv_case(case, launch, position, native_op, flush)
            kv_results.append(obs)
            print(
                "KV",
                case["case_id"],
                {k: v["median_us"] for k, v in obs["timing"].items()},
                "correct=",
                {k: v["correct"] for k, v in obs["accuracy"].items()},
                flush=True,
            )

    kernels = _setup_kernels()
    argmax_results = [eval_split_case(case, kernels, flush) for case in plans["argmax_cases"]]

    props = torch.cuda.get_device_properties(0)
    payload = {
        "round": "kv-remaining-98986",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "device": props.name,
        "uuid": str(props.uuid),
        "torch_version": torch.__version__,
        "kv_rows": kv_results,
        "argmax_rows": argmax_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf8") as stream:
        json.dump(payload, stream, separators=(",", ":"))
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
