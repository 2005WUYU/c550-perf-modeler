"""Build each predeclared mapping, compare its output with eager, and measure its device service."""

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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bindings(cases):
    lines = []
    symbols = {}
    for case in cases:
        kind, shape = case["kind"], case["shape"]
        b = shape[0]
        width = sum(shape[1:]) if kind == "concat" else shape[1]
        for name, plan in case["plans"].items():
            g = plan["lowering"]
            if g is None or not g["grid"]:
                continue
            tile = (g["tile"] or [1, 1]) + [1, 1, 1]
            symbol = f"launch_{len(lines)}"
            mapping = {"linear": "Linear", "row": "PackedRows", "tile": "Cartesian"}[g["mapping"]]
            args = [
                kind.title(),
                mapping,
                b,
                width,
                shape[1],
                *tile[:3],
                g["threads"],
                g["vector_elements"],
            ]
            lines.append(
                f'extern "C" int {symbol}(const void* x,const void* y,float* z,mcStream_t st) {{\n'
                f'    portfolio<{",".join(map(str,args))}><<<{g["grid"]},{g["threads"]},0,st>>>(x,y,z);\n'
                f"    return mcGetLastError();\n}}"
            )
            symbols[(case["case_id"], name)] = symbol
    Path("portfolio_bindings.inc").write_text("\n".join(lines))
    return symbols


def operands(case):
    k, s = case["kind"], case["shape"]
    if k == "concat":
        x = torch.randn((s[0], s[1]), device="cuda")
        y = torch.randn((s[0], s[2]), device="cuda")

        def joined():
            value = torch.cat((x, y), dim=-1)
            if case.get("variant") == "joined_transpose":
                return value.transpose(0, 1)
            if case.get("variant") == "joined_slices":
                return value[:, :31], value[:, 31:]
            return value

        return x, y, joined
    if k == "dequant":
        x = torch.randint(-128, 128, s, dtype=torch.int8, device="cuda")
        y = torch.randn((1, s[1]), device="cuda")
        return x, y, lambda: x.float() * y
    x = torch.randn(s, device="cuda")
    if k == "metadata":
        return x, None, lambda: x[:, 1::2].transpose(0, 1)
    if case.get("variant") == "expanded":
        return x, None, lambda: x.unsqueeze(2).expand(s[0], s[1], 3).contiguous().reshape(s[0], 3 * s[1])
    if k == "repeat":
        return x, None, lambda: x.repeat_interleave(3, dim=1)
    y = torch.rand(s, device="cuda") < 0.3
    return x, y, lambda: x.masked_fill(y, -10000.0)


def derived_outputs(storage, case):
    contracts = case["kernel_spec"]["tags"]["output_contracts"]
    values = tuple(
        storage.as_strided(
            t["shape"], t["strides"], t["relative_storage_offset_bytes"] // storage.element_size()
        )
        for t in contracts
    )
    return values[0] if len(values) == 1 else values


def measure(case, library, symbols):
    key = case["case_id"]
    x, y, eager = operands(case)
    expected = eager()
    functions = {"native": eager}
    data = {"native": {"correct": True, "max_abs": 0.0}}
    outputs = []
    for name, plan in case["plans"].items():
        if plan["lowering"] is None:
            continue
        if plan["lowering"]["mapping"] == "metadata":

            def run():
                return derived_outputs(x, case)

        else:
            launch = getattr(library, symbols[key, name])
            launch.argtypes = [ctypes.c_void_p] * 4
            launch.restype = ctypes.c_int
            b, n = case["shape"][:2]
            width = (
                sum(case["shape"][1:])
                if case["kind"] == "concat"
                else n * (3 if case["kind"] == "repeat" else 1)
            )
            storage = torch.full((b, width), float("nan"), device=x.device)
            outputs.append(storage)
            args = (
                x.data_ptr(),
                y.data_ptr() if y is not None else None,
                storage.data_ptr(),
                torch.cuda.current_stream().cuda_stream,
            )

            def run(launch=launch, args=args, storage=storage):
                result = launch(*args)
                if result:
                    raise RuntimeError(f"Kernel launch returned {result}")
                return derived_outputs(storage, case)

        values = run()
        torch.cuda.synchronize()
        actual = values if isinstance(values, tuple) else (values,)
        target = expected if isinstance(expected, tuple) else (expected,)
        layout = all(
            a.stride() == b.stride() and a.storage_offset() == b.storage_offset()
            for a, b in zip(actual, target)
        )

        def aliases(tensors):
            pointers = [t.untyped_storage().data_ptr() for t in (*tensors, x)]
            return [[a == b for b in pointers] for a in pointers]

        alias_ok = aliases(actual) == aliases(target)
        data[name] = {
            "correct": layout and alias_ok and all(torch.equal(a, b) for a, b in zip(actual, target)),
            "shape_stride_offset_match": layout,
            "same_storage_relationships": alias_ok,
            "max_abs": max((a - b).abs().max().item() for a, b in zip(actual, target)),
        }
        functions[name] = run
    for name, samples in profile(functions, 15).items():
        center, us, events = representative(samples)
        data[name].update(median_us=center, samples_us=us, events=events)
        data[name]["pmu"] = sample_pmu(
            torch,
            functions[name],
            lambda: None,
            3,
            ("global_load_requests", "global_store_requests", "l2_read_transactions"),
        )
    return data


def main(plans, output):
    start = datetime.now(timezone.utc).isoformat()
    cases = json.load(gzip.open(plans, "rt"))["cases"]
    symbols = bindings(cases)
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    flags = ["mxcc", f"-gcc-version={gcc}", "-O3", "-std=c++17", "-x", "maca"]
    src = "inference_portfolio.cu"
    subprocess.run(flags + ["-shared", "-fPIC", src, "-lmcruntime", "-o", "kernels.so"], check=True)
    subprocess.run(
        flags + ["-maca-device-only", "-S", "-emit-llvm", src, "-o", "kernels.ll"], check=True
    )
    library = ctypes.CDLL(str(Path("kernels.so").resolve()))
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1:
        raise ValueError("Expected the single assigned GPU")
    dev = torch.cuda.get_device_properties(0)
    report = {
        "started": start,
        "device": dev.name,
        "uuid": str(dev.uuid),
        "pytorch": torch.__version__,
        "plans_sha256": sha(plans),
        "build_sha256": {
            path: sha(path) for path in (src, "portfolio_bindings.inc", "kernels.so", "kernels.ll")
        },
        "cases": {},
    }
    torch.manual_seed(98950)
    for case in cases:
        data = measure(case, library, symbols)
        key = case["case_id"]
        report["cases"][key] = data
        report["completed"] = datetime.now(timezone.utc).isoformat()
        with gzip.open(output, "wt") as f:
            json.dump(report, f, separators=(",", ":"))
        print(
            key,
            [
                (n, v["correct"], v["median_us"], v["pmu"]["sdk_counts"].get("global_load_requests"))
                for n, v in data.items()
            ],
            flush=True,
        )


if __name__ == "__main__":
    with torch.inference_mode():
        main(Path(sys.argv[1]), Path(sys.argv[2]))
