"""Dispatch source-selected row-resident RMS kernels from the installed vLLM backend."""

import ctypes
from functools import lru_cache
import gzip
import json
from math import prod
import os
from pathlib import Path
import subprocess


def geometry(shape, strides):
    if not shape or min(shape) == 0 or strides[-1] != 1:
        return None
    if len(shape) < 3:
        pitch = strides[-2] if len(shape) == 2 else shape[-1]
        return 1, pitch, pitch
    if any(
        shape[i] > 1 and strides[i] != shape[i + 1] * strides[i + 1]
        for i in range(len(shape) - 3)
    ):
        return None
    return shape[-2], strides[-2], strides[-3]


def alignment_offset(tensor_offset):
    # add_input records only gcd(128, BF16 storage offset in bytes).
    return tensor_offset % 64


def source_key(fused, x, weight, dest, epsilon):
    def describe(tensor):
        return (
            tuple(tensor["shape"]),
            tuple(tensor["strides"]),
            alignment_offset(tensor.get("offset_elements", 0)),
        )

    return fused, describe(x), describe(weight), describe(dest), float(epsilon)


def forecast_row(spec, fused):
    from vllm_rms_probe import schedule

    key = schedule(spec)
    if key is None:
        return None
    inputs = spec["contract"]["inputs"]
    out = inputs["residual"] if fused else spec["contract"]["outputs"]
    return {
        "fused": fused,
        "signature": list(key[:3]),
        "x": inputs["x"],
        "weight": inputs["weight"],
        "dest": out,
        "eps": spec["eps"],
        "capture_id": spec.get("capture_id"),
        "rank": spec.get("rank"),
    }


def export(plans, target):
    rows = []
    for path in plans:
        with gzip.open(path, "rt") as src:
            for spec in json.load(src)["cases"]:
                row = forecast_row(spec, "residual" in spec["contract"]["inputs"])
                if row is not None:
                    rows.append(row)
    target.write_text(json.dumps(rows, separators=(",", ":")))
    print("Exported source-selected schedules", len(rows), flush=True)


def compile_selected(directory, output, fused, signatures):
    """Build the concrete schedules for this worker, preserving the model's tile widths."""
    output.mkdir(exist_ok=True, parents=True)
    bindings = []
    for number, (width, threads, vector) in enumerate(signatures):
        template = f"{width},{threads},{vector},true"
        if fused:
            args = (
                "x,weight,x,1,x_stride,x_stride,x_stride,x_stride,"
                "epsilon,residual,residual_stride"
            )
            template += ",true"
        else:
            args = (
                "x,w,out,rows_per_group,input_stride,output_stride,"
                "input_group_stride,output_group_stride,epsilon"
            )
        bindings.append(
            f"case {number}: return enqueue_rows<{template}>(rows,stream,{args});\n"
        )
    header = "fused_rms_bindings.inc" if fused else "rms_bindings.inc"
    (output / header).write_text("".join(bindings))
    gcc = (
        subprocess.check_output(["g++", "-dumpversion"], text=True)
        .split(".")[0]
        .strip()
    )
    lib = output / "candidate.so"
    source = directory / "vllm_row_rms.cu"
    args = [
        "mxcc",
        f"-gcc-version={gcc}",
        "-x",
        "maca",
        "-std=c++17",
        "-O3",
        "-I",
        str(output),
        str(source),
        "-fPIC",
        "-shared",
        "-lmcruntime",
        "-o",
        str(lib),
    ]
    if fused:
        args.insert(1, "-DBUILD_FUSED_ADD")
    subprocess.run(args, check=True)
    return lib


def load_launch(binary, fused):
    library = ctypes.CDLL(str(binary))
    fn = library.launch_fused_rms if fused else library.launch_rms
    p, i = ctypes.c_void_p, ctypes.c_int
    fn.argtypes = [p, p, p] + [i] * (4 if fused else 7) + [ctypes.c_float, p]
    fn.restype = i
    return library, fn


def install(worker):
    import torch
    import vllm.kernels.vllm_c as backend
    from vllm import _custom_ops as wrappers
    from perf_modeler.operator_entry import evaluate_source
    from perf_modeler.schemas.profile_schema import HardwareProfile
    from vllm_fused_contracts import lower_fused
    from vllm_rms_probe import schedule

    root = Path(os.environ["VLLM_RMS_LIBDIR"])
    from vllm_plan_cache import ScheduleCache

    sources = [
        root / f
        for f in (
            "vllm_plan_cache.py",
            "vllm_rms_install.py",
            "vllm_rms_probe.py",
            "vllm_fused_contracts.py",
            "vllm_row_rms.cu",
        )
    ]
    cache = {
        fused: ScheduleCache(
            root, "fused-rms" if fused else "rms", sources, worker.rank
        )
        for fused in (False, True)
    }
    profile = HardwareProfile.load_json(
        str(root / "profiles/c550_operator_profile.json")
    )
    table = {}
    handles = {}
    rows = json.loads((root / "deploy.json").read_text())
    for fused in (True, False):
        group = [row for row in rows if row["fused"] == fused]
        signatures = list(dict.fromkeys(tuple(row["signature"]) for row in group))
        if not signatures:
            continue
        lib, fn = load_launch(root / ("fused.so" if fused else "rms.so"), fused)
        for index, sig in enumerate(signatures):
            handles[fused, sig] = (lib, fn, index)
        for row in group:
            table[
                source_key(fused, row["x"], row["weight"], row["dest"], row["eps"])
            ] = tuple(row["signature"])

    def tensor_dict(signature, alias):
        shape, strides, offset = signature
        return {
            "shape": list(shape),
            "stride": list(strides),
            "offset": offset,
            "dtype": "torch.bfloat16",
            "alias": alias,
        }

    def price(key):
        fused, x, w, dest, eps = key
        # Unseen layouts are priced from the public source, dimensions and precision.
        # The same compiler materializes a missing width or launch configuration.
        if (
            not geometry(*x[:2])
            or not geometry(*dest[:2])
            or (fused and len(x[0]) != 2)
        ):
            return None
        in_x, weight, other = (
            tensor_dict(t, a) for t, a in ((x, 0), (w, 1), (dest, 2))
        )
        schema = (
            torch.ops._C.fused_add_rms_norm.default._schema
            if fused
            else torch.ops._C.rms_norm.default._schema
        )
        entry = {
            "schema": str(schema),
            "kwargs": {},
            "args": [in_x, other, weight, eps] if fused else [other, in_x, weight, eps],
            "writes": [
                field.name
                for field in schema.arguments
                if field.alias_info and field.alias_info.is_write
            ],
        }
        contract = lower_fused(entry)
        forecast = evaluate_source(**contract, profile=profile)
        choice = schedule(
            {"strategy": forecast["selected"]["strategy"], "width": x[0][-1]}
        )
        if choice is None:
            return None
        return tuple(choice[:3])

    @lru_cache(maxsize=None)
    def choose(key):
        fused = key[0]
        signature = table.get(key)
        if signature is None:
            signature = cache[fused].get(key, lambda: price(key))
        if signature is None:
            return None
        if (fused, signature) not in handles:
            binary = cache[fused].binary(
                signature, lambda path: compile_selected(root, path, fused, [signature])
            )
            lib, fn = load_launch(binary, fused)
            handles[fused, signature] = lib, fn, 0
        _, fn, index = handles[fused, signature]
        return fn, index

    originals = torch.ops._C.rms_norm, torch.ops._C.fused_add_rms_norm
    runtime = ctypes.CDLL("/opt/maca/lib/libmcruntime.so")
    runtime.mcStreamIsCapturing.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
    ]
    runtime.mcGetErrorString.argtypes = [ctypes.c_int]
    runtime.mcGetErrorString.restype = ctypes.c_char_p

    def state(stream):
        capture = ctypes.c_int()
        status = runtime.mcStreamIsCapturing(stream, ctypes.byref(capture))
        last = runtime.mcPeekAtLastError()
        return {
            "stream": int(stream),
            "query": status,
            "capture": capture.value,
            "last_error": last,
            "last_description": runtime.mcGetErrorString(last).decode(),
        }

    def execute(fused, x, weight, dest, eps):
        if weight is None or any(t.dtype != torch.bfloat16 for t in (x, weight, dest)):
            return False
        if (
            x.shape != dest.shape
            or weight.shape != x.shape[-1:]
            or weight.stride() != (1,)
        ):
            return False
        if dest.data_ptr() in (x.data_ptr(), weight.data_ptr()):
            return False

        def desc(t):
            return (
                tuple(t.shape),
                tuple(t.stride()),
                alignment_offset(t.storage_offset()),
            )

        x_desc, dest_desc = desc(x), desc(dest)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        entering = runtime.mcPeekAtLastError()
        selected = choose((fused, x_desc, desc(weight), dest_desc, float(eps)))
        if selected is None:
            return False
        fn, index = selected
        groups, src_stride, src_group = geometry(*x_desc[:2])
        _, dst_stride, dst_group = geometry(*dest_desc[:2])
        rows = prod(x.shape[:-1])
        after_choice = runtime.mcPeekAtLastError()
        if fused:
            status = fn(
                x.data_ptr(),
                dest.data_ptr(),
                weight.data_ptr(),
                rows,
                index,
                src_stride,
                dst_stride,
                eps,
                stream,
            )
        else:
            status = fn(
                x.data_ptr(),
                weight.data_ptr(),
                dest.data_ptr(),
                rows,
                index,
                groups,
                src_stride,
                dst_stride,
                src_group,
                dst_group,
                eps,
                stream,
            )
        if status:
            raise RuntimeError(
                f"row_rms launch={status} ({runtime.mcGetErrorString(status).decode()}), "
                f"entering={entering} after_choice={after_choice} stream_state={state(stream)} "
                f"device={x.device} shape={tuple(x.shape)} fused={fused} sig_index={index}"
            )
        return True

    @torch.library.custom_op("c550_probe::rms_norm_out", mutates_args=("out",))
    def rms(
        out: torch.Tensor,
        input: torch.Tensor,
        weight: torch.Tensor | None,
        epsilon: float,
    ) -> None:
        if not execute(False, input, weight, out, epsilon):
            originals[0](out, input, weight, epsilon)

    @rms.register_fake
    def rms_fake(out, input, weight, epsilon):
        return None

    @torch.library.custom_op(
        "c550_probe::fused_add_rms_out", mutates_args=("input", "residual")
    )
    def add(
        input: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor | None,
        epsilon: float,
    ) -> None:
        if not execute(True, input, weight, residual, epsilon):
            originals[1](input, residual, weight, epsilon)

    @add.register_fake
    def add_fake(input, residual, weight, epsilon):
        return None

    class WithOverride:
        def __init__(self, base, **attrs):
            self.base = base
            self.__dict__.update(attrs)

        def __getattr__(self, name):
            return getattr(self.base, name)

    names = WithOverride(torch.ops._C, rms_norm=rms, fused_add_rms_norm=add)
    backend_torch = WithOverride(torch, ops=WithOverride(torch.ops, _C=names))
    backend.torch = backend_torch
    wrappers.torch = backend_torch
    return handles, rms, add


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("plans", type=Path, nargs="+")
    args = parser.parse_args()
    export(args.plans, args.output)
