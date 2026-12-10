"""Materialize the selected resident-row RMSNorm and compare with the installed vLLM op."""

import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from statistics import median


def contract(rows, columns, epsilon, rounding="normalized_then_weight"):
    output = {
        "normalized_then_weight": "(f * inv).to(torch.bfloat16) * weight",
        "weighted_then_round": "(f * inv * weight.float()).to(torch.bfloat16)",
    }[rounding]
    code = (
        "def rms(x, weight):\n"
        "    f = x.float()\n"
        f"    inv = torch.rsqrt((f * f).mean(-1, keepdim=True) + {epsilon!r})\n"
        f"    return {output}"
    )
    signature = {"shape": [rows, columns], "dtype": "bf16"}
    return {
        "code": code,
        "inputs": {"x": signature, "weight": {"shape": [columns], "dtype": "bf16"}},
        "outputs": signature,
        "precision": {"atol": 0.0001, "rtol": 0.016},
    }


def plan(config, shapes, rounding):
    from source_operator_round import evaluate_source, predictor_fingerprint

    text = json.loads(config.read_text())["text_config"]
    data = []
    for rows, width_name in shapes:
        width = text[width_name]
        source = contract(rows, width, text["rms_norm_eps"], rounding)
        result = evaluate_source(**source)
        data.append(
            {
                "contract": source,
                "rows": rows,
                "width": width,
                "rounding": rounding,
                "eps": text["rms_norm_eps"],
                "P_us": result["device_body_us"],
                "strategy": result["selected"]["strategy"],
                "stages": result["selected"]["stages"],
            }
        )
    return {
        "completed": datetime.now(timezone.utc).isoformat(),
        "model_hash": predictor_fingerprint(),
        "scope": "模型配置导出的独立 BF16 RMSNorm，用例行数为事前指定；服务调用覆盖由轨迹另计。",
        "cases": data,
    }


def schedule(case):
    cfg = case["strategy"]
    width = case["width"]
    if (
        cfg["dag_id"] != "row_resident_epilogue"
        or dict(cfg["tile_sizes"]) != {"rows": 1, "columns": width}
        or cfg["reduction_policy"] != "wave_shuffle"
    ):
        return None
    return (
        width,
        cfg["block_threads"],
        cfg["vector_width_bytes"] // 2,
        case.get("rounding", "normalized_then_weight"),
    )


def compile_library(plans):
    import subprocess

    choices = list(dict.fromkeys(filter(None, map(schedule, plans["cases"]))))
    bindings = []
    for index, (width, threads, vector, rounding) in enumerate(choices):
        intermediate = str(rounding == "normalized_then_weight").lower()
        bindings.append(
            f"case {index}: row_rms<{width}, {threads}, {vector}, {intermediate}><<<rows, {threads}, 0, stream>>>"
            "(x, w, out, rows_per_group, input_stride, output_stride, input_group_stride, output_group_stride, epsilon); break;\n"
        )
    src = Path(__file__).with_name("vllm_row_rms.cu").resolve()
    Path("rms_bindings.inc").write_text("".join(bindings))
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).split(".")[0].strip()
    cmd = [
        "mxcc",
        f"-gcc-version={gcc}",
        "-x",
        "maca",
        "-O3",
        "-std=c++17",
        "-I",
        str(Path.cwd()),
        str(src),
        "-fPIC",
        "-shared",
        "-lmcruntime",
        "-o",
        "rms.so",
    ]
    subprocess.run(cmd, check=True)
    return choices


def captured_cases(paths):
    from math import prod
    from source_operator_round import evaluate_source, predictor_fingerprint, read_json, timestamp

    def row_layout(tensor):
        shape, strides = tensor["shape"], tensor["stride"]
        if not shape or strides[-1] != 1:
            return None
        if len(shape) < 3:
            row_pitch = strides[-2] if len(shape) == 2 else shape[-1]
            return 1, row_pitch, row_pitch
        # A packed token/head tensor may have padding between tokens. Outer
        # batch dimensions can share that pitch if their groups are adjacent.
        if any(
            shape[i] > 1 and strides[i] != shape[i + 1] * strides[i + 1] for i in range(len(shape) - 3)
        ):
            return None
        return shape[-2], strides[-2], strides[-3]

    cases, excluded = {}, {}
    for directory in paths:
        for path in (
            sorted(directory.rglob("contracts-*.json.gz")) if directory.is_dir() else [directory]
        ):
            span = read_json(path)
            for key, record in span["contracts"].items():
                name = record["schema"].split("(", 1)[0]
                if name.split("::")[-1] != "rms_norm" or key in cases:
                    continue
                args = list(record["args"])
                kw = record["kwargs"]
                if len(args) < 3 or (args[4] if len(args) > 4 else kw.get("zero_centered", False)):
                    excluded[key] = "该 schema 的张量参数需要单独桥接"
                    continue
                out, x, weight = args[:3]
                eps = args[3] if len(args) > 3 else kw.get("epsilon")
                if (
                    not all(
                        isinstance(t, dict) and t.get("dtype") == "torch.bfloat16"
                        for t in (out, x, weight)
                    )
                    or eps is None
                ):
                    excluded[key] = "该 BF16 核的输入或 epsilon 与实现不符"
                    continue
                shapes = x["shape"]
                src_layout, dst_layout = row_layout(x), row_layout(out)
                if (
                    not shapes
                    or min(shapes) <= 0
                    or shapes != out["shape"]
                    or weight["shape"] != shapes[-1:]
                    or weight["stride"] != [1]
                    or src_layout is None
                    or dst_layout is None
                    or out["alias"] in (x["alias"], weight["alias"])
                ):
                    excluded[key] = "该行布局或输出别名需要另外的实现"
                    continue
                rows, width = prod(shapes[:-1]), shapes[-1]
                request = contract(rows, width, eps)
                request["inputs"]["x"].update(
                    shape=shapes, strides=x["stride"], offset_elements=x["offset"]
                )
                request["inputs"]["weight"].update(
                    strides=weight["stride"], offset_elements=weight["offset"]
                )
                request["outputs"] = {
                    "shape": out["shape"],
                    "dtype": "bf16",
                    "strides": out["stride"],
                    "offset_elements": out["offset"],
                }
                result = evaluate_source(**request)
                cases[key] = {
                    "contract": request,
                    "capture_id": key,
                    "schema": record["schema"],
                    "rows": rows,
                    "width": width,
                    "eps": eps,
                    "P_us": result["device_body_us"],
                    "strategy": result["selected"]["strategy"],
                    "stages": result["selected"]["stages"],
                    "x_row_stride": src_layout[1],
                    "out_row_stride": dst_layout[1],
                    "rows_per_group": src_layout[0],
                    "x_group_stride": src_layout[2],
                    "out_group_stride": dst_layout[2],
                    "phase": span.get("phase"),
                    "rank": span.get("rank"),
                }
    return {
        "completed": timestamp(),
        "model_hash": predictor_fingerprint(),
        "scope": "服务捕获的独立 RMSNorm 调用合同",
        "cases": list(cases.values()),
        "excluded": excluded,
    }


def tensor_with_layout(values, signature, device):
    import torch

    shapes = signature["shape"]
    strides = signature.get("strides", values.view(shapes).stride())
    offset = signature.get("offset_elements", 0)
    size = 1 + offset + sum((n - 1) * s for n, s in zip(shapes, strides))
    storage = torch.empty(size, device=device, dtype=values.dtype)
    view = torch.as_strided(storage, shapes, strides, offset)
    view.copy_(values.reshape(shapes))
    return view


def probe(plans):
    import torch
    import vllm
    from vllm import _custom_ops as ops
    from operator_pmu_control import sample_pmu
    from probe_trace_utils import profile

    choices = compile_library(plans)
    library = ctypes.CDLL(str(Path("rms.so").resolve()))
    launch = library.launch_rms
    pointer = ctypes.c_void_p
    launch.argtypes = [
        pointer,
        pointer,
        pointer,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        pointer,
    ]
    launch.restype = ctypes.c_int
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(98902)
    records = []
    for case in plans["cases"]:
        rows, width, eps = case["rows"], case["width"], case["eps"]
        key = schedule(case)
        if key is None:
            records.append(
                {"rows": rows, "width": width, "reason": "selected schedule requires another lowering"}
            )
            continue
        request = case["contract"]
        cpu_x = torch.randn(rows, width, generator=generator).bfloat16()
        cpu_w = torch.randn(width, generator=generator).bfloat16()
        src_stride, dst_stride = case.get("x_row_stride", width), case.get("out_row_stride", width)
        x = tensor_with_layout(cpu_x, request["inputs"]["x"], "cuda")
        w = tensor_with_layout(cpu_w, request["inputs"]["weight"], "cuda")
        native_out = tensor_with_layout(torch.zeros_like(cpu_x), request["outputs"], "cuda")
        out = tensor_with_layout(torch.zeros_like(cpu_x), request["outputs"], "cuda")
        groups = case.get("rows_per_group", 1)
        src_group = case.get("x_group_stride", src_stride)
        dst_group = case.get("out_group_stride", dst_stride)
        normalized = cpu_x.float() * (cpu_x.float().square().mean(-1, keepdim=True) + eps).rsqrt()
        two_round = normalized.bfloat16() * cpu_w
        single_round = (normalized * cpu_w.float()).bfloat16()
        reference = single_round if case.get("rounding") == "weighted_then_round" else two_round
        high = cpu_x.double()
        weighted_fp64 = (
            high * (high.square().mean(-1, keepdim=True) + eps).rsqrt() * cpu_w.double()
        ).bfloat16()
        stream = torch.cuda.current_stream().cuda_stream
        index = choices.index(key)

        def candidate():
            result = launch(
                x.data_ptr(),
                w.data_ptr(),
                out.data_ptr(),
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
            if result:
                raise RuntimeError(f"RMS launch returned {result}")

        def native():
            ops.rms_norm(native_out, x, w, eps)

        operations = {"candidate": candidate, "native": native}
        candidate()
        native()
        quality = {}
        for label, tensor in (("candidate", out), ("native", native_out)):
            value = tensor.cpu().float().reshape(rows, width)
            quality[label] = {
                "different": int((value != reference.float()).sum()),
                "different_from_single_round": int((value != single_round.float()).sum()),
                "different_from_two_round": int((value != two_round.float()).sum()),
                "different_from_fp64_final_bf16": int((value != weighted_fp64.float()).sum()),
                "outside_tolerance": int(
                    (~torch.isclose(value, reference.float(), **request["precision"])).sum()
                ),
                "max_abs": float(torch.max(torch.abs(value - reference.float()))),
            }
        traces = profile(operations, repeats=11)
        times = {
            key: [sum(e["duration_us"] for e in events) for events in trials]
            for key, trials in traces.items()
        }
        counts = {}
        for label, fn in operations.items():
            # The paired traces and counter replays both start from repeatedly accessed buffers.
            counts[label] = sample_pmu(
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
                    "inst_fp_32",
                ),
            )
        records.append(
            {
                "rows": rows,
                "width": width,
                "capture_id": case.get("capture_id"),
                "accuracy": quality,
                "candidate_native_different": int((out != native_out).sum()),
                "samples_us": times,
                "device_us": {k: median(v) for k, v in times.items()},
                "traces": traces,
                "counters": counts,
            }
        )
    prop = torch.cuda.get_device_properties(0)
    return {
        "finished": datetime.now(timezone.utc).isoformat(),
        "device": str(prop),
        "uuid": str(prop.uuid),
        "torch": torch.__version__,
        "vllm": vllm.__version__,
        "rows": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    predictor = sub.add_parser("plan")
    predictor.add_argument("config", type=Path)
    predictor.add_argument("output", type=Path)
    predictor.add_argument(
        "--rounding",
        choices=("normalized_then_weight", "weighted_then_round"),
        default="normalized_then_weight",
    )
    predictor.add_argument("--fresh", action="store_true", help="Use independent held-out row counts.")
    imported = sub.add_parser("plan-captured")
    imported.add_argument("output", type=Path)
    imported.add_argument("spans", nargs="+", type=Path)
    runner = sub.add_parser("measure")
    runner.add_argument("plans", type=Path)
    runner.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        shapes = [(n, "hidden_size") for n in (1, 7, 41, 193)]
        shapes += [(n, "head_dim") for n in (16, 113)]
        if args.fresh:
            shapes = [(n, "hidden_size") for n in (3, 29, 257)] + [
                (n, "head_dim") for n in (5, 73, 251)
            ]
        value = plan(args.config, shapes, args.rounding)
    elif args.command == "plan-captured":
        value = captured_cases(args.spans)
    else:
        with gzip.open(args.plans, "rt") as stream:
            value = probe(json.load(stream))
    with gzip.open(args.output, "wt") as stream:
        json.dump(value, stream, separators=(",", ":"))
