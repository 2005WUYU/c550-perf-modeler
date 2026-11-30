"""Execute the precomputed 98957 schedules under Kineto and count wave memory requests."""

import ctypes
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch
from operator_pmu_control import sample_pmu
from probe_trace_utils import profile, representative


def sha(filename):
    return hashlib.sha256(Path(filename).read_bytes()).hexdigest()


def compile_cases(cases):
    source = "inference_diversity.cu"
    lines, symbols = [], {}
    for case in cases:
        for name, prediction in case["plans"].items():
            g = prediction["lowering"]
            r, c = case["shape"][:2]
            tile = g["tile"] or [1, 1]
            symbol = f"launch_{len(lines)}"
            mode = {"linear": "Linear", "row": "PackedRows", "tile": "Cartesian", "wave": "WaveRows"}[
                g["mapping"]
            ]
            params = [case["kind"].capitalize(), mode, r, c, *tile, g["threads"], g["vector_elements"]]
            lines.append(
                f'extern "C" int {symbol}(const float* x, const long long* ids, float* y, mcStream_t st) {{\n'
                f'    diversity<{",".join(map(str,params))}><<<{g["grid"]},{g["threads"]},0,st>>>(x,ids,y);\n'
                "    return mcGetLastError();\n}"
            )
            symbols[case["case_id"], name] = symbol
    Path("diversity_bindings.inc").write_text("\n".join(lines))
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).split(".")[0].strip()
    flags = ["mxcc", f"-gcc-version={gcc}", "-O3", "-std=c++17", "-x", "maca"]
    subprocess.run([*flags, "-shared", "-fPIC", source, "-lmcruntime", "-o", "kernels.so"], check=True)
    subprocess.run(
        [*flags, "-maca-device-only", "-S", "-emit-llvm", source, "-o", "kernels.ll"], check=True
    )
    return symbols, ctypes.CDLL(str(Path("kernels.so").resolve()))


def inputs(case):
    kind, shape = case["kind"], case["shape"]
    rows, cols = shape[:2]
    # Generate fixed inputs on the CPU; the reference never launches accelerator work.
    if kind == "embedding":
        table = torch.randn((shape[2], cols))
        ids = torch.randint(shape[2], (rows,), dtype=torch.int64)
        reference = table[ids]
        x, y = table.cuda(), ids.cuda()
        return (
            x,
            y,
            lambda: torch.nn.functional.embedding(y, x),
            reference,
            {"distinct_ids": ids.unique().numel()},
        )
    x = torch.randn((cols, rows) if kind == "transpose" else (rows, cols)) * 5
    device = x.cuda()
    if kind == "silu":
        reference = (x.double() / (1 + (-x.double()).exp())).float()
        eager = lambda: torch.nn.functional.silu(device)
    elif kind == "transpose":
        reference = x.t().contiguous()
        eager = lambda: device.transpose(0, 1).contiguous()
    else:
        reference = torch.maximum(torch.minimum(x, torch.tensor(5.5)), torch.tensor(-4.25))
        eager = lambda: torch.clamp(device, -4.25, 5.5)
    return device, None, eager, reference, {}


def run_case(case, library, symbols):
    key = case["case_id"]
    x, ids, eager, reference, stats = inputs(case)
    functions = {"native": eager}
    for name in case["plans"]:
        fn = getattr(library, symbols[key, name])
        fn.argtypes = [ctypes.c_void_p] * 4
        fn.restype = ctypes.c_int
        result = torch.full(reference.shape, float("nan"), device=x.device)
        args = (
            x.data_ptr(),
            ids.data_ptr() if ids is not None else None,
            result.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )

        def launch(fn=fn, args=args, result=result):
            code = fn(*args)
            if code:
                raise RuntimeError(f"Kernel returned {code}")
            return result

        functions[name] = launch
    data = {}
    limits = case["contract"]["precision"]
    for name, invoke in functions.items():
        result = invoke().cpu()
        layout = result.shape == reference.shape and result.stride() == reference.stride()
        same_dtype = reference.dtype == result.dtype == torch.float32
        data[name] = dict(
            correct=layout and same_dtype and torch.allclose(result, reference, **limits),
            max_abs=float((result - reference).abs().max()),
            same_dtype=same_dtype,
            same_shape_and_stride=layout,
            input_stats=stats,
        )
    for name, waves in profile(functions, 15).items():
        center, samples, events = representative(waves)
        data[name].update(median_us=center, samples_us=samples, events=events)
        data[name]["pmu"] = sample_pmu(
            torch,
            functions[name],
            lambda: None,
            3,
            ("global_load_requests", "global_store_requests", "l2_read_transactions"),
        )
    return data


def main(plans, output):
    torch.set_num_threads(1)
    torch.manual_seed(98957)
    dev = torch.cuda.get_device_properties(0)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("The experiment expects just the assigned device")
    cases = json.load(gzip.open(plans, "rt"))["cases"]
    symbols, library = compile_cases(cases)
    report = dict(
        device=dev.name,
        uuid=str(dev.uuid),
        pytorch=torch.__version__,
        started=datetime.now(timezone.utc).isoformat(),
        plans_sha256=sha(plans),
        build_sha256={
            p: sha(p)
            for p in ("inference_diversity.cu", "diversity_bindings.inc", "kernels.so", "kernels.ll")
        },
        cases={},
    )
    for case in cases:
        data = run_case(case, library, symbols)
        report["cases"][case["case_id"]] = data
        report["completed"] = datetime.now(timezone.utc).isoformat()
        with gzip.open(output, "wt") as handle:
            json.dump(report, handle, separators=(",", ":"))
        print(
            case["case_id"],
            [(name, rec["correct"], rec["median_us"]) for name, rec in data.items()],
            flush=True,
        )


if __name__ == "__main__":
    with torch.inference_mode():
        main(Path(sys.argv[1]), Path(sys.argv[2]))
