"""Check both writes of the captured vLLM residual-add RMSNorm against its FP32 reference."""

import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from statistics import median
import subprocess
from vllm_rms_probe import tensor_with_layout, schedule


def plan(paths):
    from source_operator_round import evaluate_source, predictor_fingerprint, read_json, timestamp
    from vllm_fused_contracts import lower_fused

    instances, skipped = {}, {}
    for path in paths:
        for file in sorted(path.glob("contracts-*.json.gz")) if path.is_dir() else [path]:
            span = read_json(file)
            for key, entry in span["contracts"].items():
                if key in instances or entry["schema"].split("(")[0] != "_C::fused_add_rms_norm":
                    continue
                request = lower_fused(entry)
                fields = request["inputs"]
                x, r, w = (fields[n] for n in ("x", "residual", "weight"))
                if (
                    len(x["shape"]) != 2
                    or x["shape"] != r["shape"]
                    or min(x["shape"]) <= 0
                    or w["shape"] != x["shape"][-1:]
                    or any(t["strides"][-1] != 1 or t["dtype"] != "bf16" for t in (x, r, w))
                ):
                    skipped[key] = "布局需要另外的实现"
                    continue
                result = evaluate_source(**request)
                instances[key] = {
                    "capture_id": key,
                    "rank": span["rank"],
                    "phase": span["phase"],
                    "contract": request,
                    "rows": x["shape"][0],
                    "width": x["shape"][1],
                    "eps": entry["args"][3],
                    "writes": entry["writes"],
                    "aliases": {
                        name: t["alias"]
                        for name, t in zip(("x", "residual", "weight"), entry["args"][:3])
                    },
                    "output_aliases": [o.get("aliases_input") for o in result["outputs"]],
                    "P_us": result["device_body_us"],
                    "strategy": result["selected"]["strategy"],
                    "stages": result["selected"]["stages"],
                }
    return {
        "completed": timestamp(),
        "model_hash": predictor_fingerprint(),
        "scope": "实际 MoE vLLM 服务的融合残差加法与 RMSNorm；比较两个原位输出。",
        "excluded": skipped,
        "cases": list(instances.values()),
    }


def measure(plans):
    import torch
    import vllm
    from vllm import _custom_ops as ops
    from probe_trace_utils import profile
    from operator_pmu_control import sample_pmu
    from vllm.ir.tolerances import DEFAULT_TOLERANCES

    tolerances = DEFAULT_TOLERANCES[torch.bfloat16]

    choices = list(dict.fromkeys(filter(None, map(schedule, plans["cases"]))))
    lines = []
    for index, (width, threads, vector, _) in enumerate(choices):
        lines.append(
            f"case {index}: row_rms<{width},{threads},{vector},true,true><<<rows,{threads},0,stream>>>"
            "(x,weight,x,1,x_stride,x_stride,x_stride,x_stride,epsilon,residual,residual_stride); break;\n"
        )
    Path("fused_rms_bindings.inc").write_text("".join(lines))
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).split(".")[0].strip()
    subprocess.run(
        [
            "mxcc",
            f"-gcc-version={gcc}",
            "-x",
            "maca",
            "-O3",
            "-std=c++17",
            "-DBUILD_FUSED_ADD",
            "-I",
            str(Path.cwd()),
            str(Path(__file__).with_name("vllm_row_rms.cu")),
            "-fPIC",
            "-shared",
            "-lmcruntime",
            "-o",
            "fused-rms.so",
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(Path("fused-rms.so").resolve()))
    launch = lib.launch_fused_rms
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    launch.argtypes = [ptr, ptr, ptr, integer, integer, integer, integer, ctypes.c_float, ptr]
    launch.restype = integer
    generator = torch.Generator().manual_seed(98906)
    torch.set_num_threads(1)
    stream = torch.cuda.current_stream().cuda_stream
    rows = []
    for case in plans["cases"]:
        signature = schedule(case)
        if signature is None or case["output_aliases"] != ["x", "residual"]:
            rows.append({"reason": "此策略或输出别名没有对应实现"})
            continue
        inputs = case["contract"]["inputs"]

        def draw(name):
            return torch.randn(inputs[name]["shape"], generator=generator).bfloat16()

        cx, cr, cw = (draw(n) for n in ("x", "residual", "weight"))
        dx, dr, dw = (
            tensor_with_layout(t, inputs[n], "cuda")
            for t, n in zip((cx, cr, cw), ("x", "residual", "weight"))
        )
        original_x, original_r = dx.clone(), dr.clone()
        saved = cx.float() + cr.float()
        norm = saved * (saved.square().mean(-1, keepdim=True) + case["eps"]).rsqrt()
        refs = {"x": (norm.bfloat16() * cw).float(), "residual": saved.bfloat16().float()}
        one_round = (norm * cw.float()).bfloat16().float()

        def prepare():
            dx.copy_(original_x)
            dr.copy_(original_r)
            torch.cuda.synchronize()

        def candidate():
            status = launch(
                dx.data_ptr(),
                dr.data_ptr(),
                dw.data_ptr(),
                case["rows"],
                choices.index(signature),
                dx.stride(0),
                dr.stride(0),
                case["eps"],
                stream,
            )
            if status:
                raise RuntimeError(f"launch_fused_rms returned {status}")

        def native():
            ops.fused_add_rms_norm(dx, dr, dw, case["eps"])

        funcs = {"candidate": candidate, "native": native}
        quality, outputs = {}, {}
        for label, fn in funcs.items():
            prepare()
            fn()
            outputs[label] = {"x": dx.cpu().float(), "residual": dr.cpu().float()}
            quality[label] = {}
            for field, value in outputs[label].items():
                ref = refs[field]
                quality[label][field] = {
                    "different": int((ref != value).sum()),
                    "max_abs": float((ref - value).abs().max()),
                    "outside_tolerance": int((~torch.isclose(ref, value, **tolerances)).sum()),
                }
            quality[label]["x"]["different_from_single_round"] = int(
                (outputs[label]["x"] != one_round).sum()
            )
        traces = profile(funcs, 11, prepare=prepare)
        samples = {
            label: [sum(e["duration_us"] for e in one) for one in group]
            for label, group in traces.items()
        }
        counters = {
            label: sample_pmu(
                torch,
                fn,
                prepare,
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
            for label, fn in funcs.items()
        }
        rows.append(
            {
                "capture_id": case["capture_id"],
                "rows": case["rows"],
                "width": case["width"],
                "accuracy": quality,
                "candidate_native_different": {
                    f: int((outputs["candidate"][f] != outputs["native"][f]).sum()) for f in refs
                },
                "traces": traces,
                "counters": counters,
                "samples_us": samples,
                "device_us": {k: median(v) for k, v in samples.items()},
            }
        )
    return {
        "finished": datetime.now(timezone.utc).isoformat(),
        "torch": torch.__version__,
        "vllm": vllm.__version__,
        "uuid": str(torch.cuda.get_device_properties(0).uuid),
        "comparison_tolerances": tolerances,
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    meta = sub.add_parser("plan")
    meta.add_argument("output", type=Path)
    meta.add_argument("spans", nargs="+", type=Path)
    run = sub.add_parser("measure")
    run.add_argument("plans", type=Path)
    run.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "plan":
        result = plan(args.spans)
    else:
        with gzip.open(args.plans, "rt") as file:
            result = measure(json.load(file))
    with gzip.open(args.output, "wt") as file:
        json.dump(result, file, separators=(",", ":"))
