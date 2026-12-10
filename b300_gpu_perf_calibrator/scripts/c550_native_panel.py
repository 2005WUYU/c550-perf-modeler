"""Compile preselected GEMM tiles as MACA kernels and compare identical input buffers."""
import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess

from operator_pmu_control import sample_pmu
from perf_modeler.c550_harness.operator_trace import extract_invocations


COUNTERS = ("global_load_requests", "global_store_requests", "l2_read_transactions",
            "dram_read_transactions", "inst_executed")
SOURCE = Path(__file__).with_name("operator_native_panel.cu")


def instantiation(strategy):
    tiles = dict(strategy["tile_sizes"])
    tm, tn, tk = (next(size for name, size in tiles.items() if name.startswith(axis))
                  for axis in ("M", "N", "K"))
    if strategy["split_k"] != 1 or tk % 16:
        raise ValueError("This kernel implements single-split GEMM with full MMA K panels")
    movement = {"ldg_sts": 0, "bsm_direct": 1, "lsu_scalar_vec": 2}[strategy["movement_engine"]]
    return (tm, tn, tk, strategy["block_threads"], strategy["pipeline_stages"],
            strategy["group_m"], int(strategy["swizzle_mode"] == "global_src_xor"),
            movement, 0)


def specialization_bindings(configurations, post_ops=()):
    bindings = []
    if any(len(config) > 30 and config[30] for config in configurations):
        split_program = Path(__file__).with_name("c550_gemm_overlap.cu")
        bindings.append(split_program.read_text())
    for index, config in enumerate(configurations):
        tm, tn, tk, threads, stages, *_ = config
        if len(config) > 30 and config[30]:
            span = config[30]
            bindings.append(f"""
extern "C" int launch_{index}(const Word* x, const Word* w, Word* out, int m, int n, int k, mcStream_t stream) {{
    return overlap_{span}_2(x, w, out, m, n, k, stream, nullptr);
}}
""")
            continue
        panel_rows = ((tm + 15) // 16 + (tn + 15) // 16) * 16
        shared_bytes = 0 if config[7] == 2 else panel_rows * tk * 2 * stages
        if len(config) > 12 and config[12]:
            channel_words = tn if len(config) > 15 and config[15] else 0
            shared_bytes = max(shared_bytes, (tm * tn + channel_words) * 2)
        template_args = ",".join(map(str, config))
        channel_arg = ", const Word* channel" if config[8] in (3, 4) else ""
        channel_value = ", channel" if channel_arg else ""
        bindings.append(f"""
extern "C" int launch_{index}(const Word* x, const Word* w, Word* out,
                             int m, int n, int k, mcStream_t stream{channel_arg}) {{
    const int grid = ((m + {tm} - 1) / {tm}) * ((n + {tn} - 1) / {tn});
    native_panel<{template_args}><<<grid, {threads}, {shared_bytes}, stream>>>(x, w, out, m, n, k{channel_value});
    return mcGetLastError();
}}
""")
    for index, (operation, threads, elements) in enumerate(post_ops):
        bindings.append(f"""
extern "C" int post_{index}(const Word* in, const Word* channel, Word* out,
                           int n, int size, int grid, mcStream_t stream) {{
    separate_epilogue<{operation}, {threads}, {elements}><<<grid, {threads}, 0, stream>>>(
        in, channel, out, n, size, grid * {threads} * {elements});
    return mcGetLastError();
}}
""")
    return "".join(bindings)


def compile_library(configurations, post_ops=()):
    Path("native_panel_bindings.inc").write_text(specialization_bindings(configurations, post_ops))
    source = SOURCE
    # A split-K binding calls its independent entry point. The fragment
    # accumulation modes use the extended native_panel template itself.
    ordinary = [config for config in configurations if not (len(config) > 30 and config[30])]
    if source == Path(__file__).with_name("operator_native_panel.cu") and any(len(cfg) > 17 for cfg in ordinary):
        from c550_grouped_pipeline_98731 import render_grouped

        source = Path("native-panel-specialized.cu")
        source.write_text(render_grouped(SOURCE.read_text()))
    gcc_major = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    flags = ["mxcc", f"-gcc-version={gcc_major}", "-x", "maca", "-std=c++17", "-O3", "-I", str(Path.cwd())]
    library = Path("native-panel.so")
    subprocess.run(flags + ["-shared", "-fPIC", str(source), "-lmcruntime", "-o", str(library)], check=True)
    ir = Path("native-panel.ll")
    subprocess.run(flags + ["-maca-device-only", "-S", "-emit-llvm", str(source), "-o", str(ir)], check=True)
    return ctypes.CDLL(str(library.resolve())), {
        "gcc_major": gcc_major,
        "binary_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "llvm_intrinsics": sorted(set(re.findall(r'@llvm\.mxc\.[\w.]+', ir.read_text()))),
        "ir_sha256": hashlib.sha256(ir.read_bytes()).hexdigest(),
    }


def launcher(lib, index, x, w, out, stream, channel=None):
    entry = getattr(lib, "launch_" + str(index))
    entry.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    if channel is not None:
        entry.argtypes += [ctypes.c_void_p]
    entry.restype = ctypes.c_int
    args = (x.data_ptr(), w.data_ptr(), out.data_ptr(), x.shape[0], w.shape[0], x.shape[1], stream)
    if channel is not None:
        args += (channel.data_ptr(),)

    def run():
        status = entry(*args)
        if status:
            raise RuntimeError(f"MACA GEMM launch returned {status}")
    return run


def measure(case, seed, variants, configurations, library, flush, repeats):
    import torch
    from c550_source_candidates import trace_pair

    generator = torch.Generator().manual_seed(seed)
    cpu = {name: torch.randn(spec["shape"], generator=generator).bfloat16()
           for name, spec in case["inputs"].items()}
    x, weight = cpu["x"].cuda(), cpu["weight"].cuda()
    reference = torch.mm(x, weight.T)
    oracle = (cpu["x"].double() @ cpu["weight"].double().T).bfloat16()
    rectified = case["op"] == "rectified_projection"
    if rectified:
        reference = reference.relu()
        oracle = oracle.relu()
    out = torch.empty_like(reference)
    tmp = torch.empty_like(out) if rectified else out

    def baseline():
        torch.mm(x, weight.T, out=tmp)
        if rectified:
            torch.clamp(tmp, min=0, out=out)

    operations = {"mcblas": baseline}
    rows = {"mcblas": {"reference": "mcBLAS"}}
    tolerance = {key: case["precision"][key] for key in ("atol", "rtol")}
    for name, (index, plan) in variants.items():
        gemm = launcher(library, index, x, weight, tmp, torch.cuda.current_stream().cuda_stream)
        run = gemm
        if rectified:
            from c550_operator_choices import relu_flat
            strategy = plan["strategy"]
            threads = strategy["block_threads"]
            elements = min(4, strategy["vector_width_bytes"] // tmp.element_size())
            grid = (plan["stage_ctas"][1],)
            width = threads * elements
            def run(gemm=gemm, grid=grid, width=width, threads=threads):
                gemm()
                relu_flat[grid](tmp, out, out.numel(), width, num_warps=threads // 64)
        out.fill_(float("nan"))
        run()
        result = out.cpu()
        rows[name] = {
            "plan": plan,
            "configuration": configurations[index],
            "accuracy": {
                "matches_contract": list(out.shape) == case["outputs"][0]["shape"] and out.dtype == reference.dtype,
                "allclose_eager": torch.allclose(result, reference.cpu(), **tolerance),
                "allclose_fp64": torch.allclose(result, oracle, **tolerance),
                "max_abs_vs_fp64": (result.float() - oracle.float()).abs().max().item(),
                "differing_values_fp64": int((result != oracle).sum().item()),
            },
        }
        operations[name] = run

    def clear_l2():
        flush.fill_(1)
        torch.cuda.synchronize()

    markers, events = trace_pair(operations, repeats)
    invocations = extract_invocations(events, [tag for group in markers.values() for tag in group])
    for name, run in operations.items():
        rows[name]["invocations"] = [invocations[tag] for tag in markers[name]]
        rows[name]["pmu"] = sample_pmu(torch, run, clear_l2, 3, metrics=COUNTERS)
    return {"case_id": case["case_id"], "contract": case, "implementations": rows}


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plans", "manifest", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--include-rectified", action="store_true", help="also run the materialized GEMM and ReLU schedule")
    parser.add_argument("--compare-static", action="store_true", help="interleave each schedule with its shape-specialized form")
    parser.add_argument("--repeats", type=int, default=11)
    args = parser.parse_args()
    plans = json.loads(args.plans.read_text())
    manifest = json.loads(args.manifest.read_text())
    by_id = {case["case_id"]: case["implementations"] for case in plans["cases"]}
    entries = []
    configurations = []
    for offset, contract in enumerate(manifest["cases"]):
        if contract["op"] != "projection" and not (args.include_rectified and contract["op"] == "rectified_projection"):
            continue
        variants = {}
        for name, plan in by_id[contract["case_id"]].items():
            config = instantiation(plan["strategy"])
            if config not in configurations:
                configurations.append(config)
            variants[name] = (configurations.index(config), plan)
            if args.compare_static:
                m, k = contract["inputs"]["x"]["shape"]
                n = contract["inputs"]["weight"]["shape"][0]
                specialized = config + (m, n, k)
                if specialized not in configurations:
                    configurations.append(specialized)
                variants[name + "_static"] = (configurations.index(specialized), plan)
        entries.append((contract, manifest["seed"] + offset, variants))

    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    library, compiler = compile_library(configurations)
    props = torch.cuda.get_device_properties(0)
    flush = torch.empty(32 * 1024**2, device="cuda", dtype=torch.uint8)
    report = {
        "device": props.name, "uuid": str(props.uuid), "torch": torch.__version__,
        "started_at": datetime.now(timezone.utc).isoformat(), "compiler": compiler,
        "plan_sha256": hashlib.sha256(args.plans.read_bytes()).hexdigest(), "cases": [],
    }
    for case, seed, variants in entries:
        result = measure(case, seed, variants, configurations, library, flush, args.repeats)
        report["cases"].append(result)
        print(case["case_id"], flush=True)
        with gzip.open(args.out, "wt") as stream:
            json.dump(report, stream, separators=(",", ":"))


if __name__ == "__main__":
    main()
