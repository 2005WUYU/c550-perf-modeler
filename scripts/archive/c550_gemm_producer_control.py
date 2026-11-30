"""Measure native BF16 mm.out, a single-panel wait, and the predicted producer grouping."""

import argparse
import ctypes
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
import time

import torch

import c550_native_panel as native
from c550_grouped_pipeline_98731 import panel_variant, render_grouped
from c550_source_candidates import trace_pair
from operator_pmu_control import sample_pmu
from perf_modeler.c550_harness.operator_trace import extract_invocations
from pmu_inventory import inventory


def compiler_children(driver, work):
    """Collect only this compiler's child argv; mxcc 3.9 does not print its device cc1 recipe."""
    commands = {}
    with (work / "driver.log").open("w") as log:
        process = subprocess.Popen(driver, stdout=log, stderr=subprocess.STDOUT)
        while process.poll() is None:
            children = [process.pid]
            while children:
                pid = children.pop()
                task = Path(f"/proc/{pid}")
                try:
                    children.extend(map(int, (task / f"task/{pid}/children").read_text().split()))
                    args = tuple(a.decode() for a in (task / "cmdline").read_bytes().split(b"\0") if a)
                except (FileNotFoundError, ProcessLookupError):
                    continue
                if args:
                    commands[args] = list(args)
            time.sleep(0.002)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, driver)
    return list(commands.values())


def compiled_opcodes(source, gcc_major):
    """Associate static mnemonic counts with the exact measured MACA functions."""
    from c550_match_device_asm import match

    with TemporaryDirectory(dir=Path.cwd()) as directory:
        work = Path(directory)
        command = [
            "mxcc",
            f"-gcc-version={gcc_major}",
            "-x",
            "maca",
            "-std=c++17",
            "-O3",
            "-I",
            str(Path.cwd()),
            "-shared",
            "-fPIC",
            str(source),
            "-lmcruntime",
            "-o",
            str(work / "repeat.so"),
        ]
        commands = work / "commands.json"
        commands.write_text(json.dumps(compiler_children(command, work)))
        try:
            result = match(source, Path("native-panel.so"), work, commands)
        except (OSError, subprocess.SubprocessError, StopIteration, ValueError) as exc:
            return {"status": "device text comparison unavailable", "diagnostic": str(exc)}
        with gzip.open("verified-isa.json.gz", "wt") as dest:
            json.dump(result, dest, separators=(",", ":"))
        return {
            name: dict(
                matching_bytes=row["matching_bytes"],
                executable_sha256=row["executable_sha256"],
                symbol_bytes=row["symbol_bytes"],
                mnemonics=row["mnemonics"] if row["matching_bytes"] else None,
            )
            for name, row in result["functions"].items()
        }


def compare(values, reference):
    diff = (values.float() - reference.float()).abs()
    try:
        torch.testing.assert_close(values, reference)
        default_ok = True
    except AssertionError:
        default_ok = False
    return dict(
        differing=int((values != reference).sum()),
        max_abs=float(diff.max()),
        finite=bool(values.isfinite().all()),
        torch_default=default_ok,
    )


def tail_control(plan, source):
    """Compile identical grouped kernels except for padded vs live K16 consumption."""
    source = source.replace("const int panel_depth = live_panel_depth",
                            "const int panel_depth = ConsumePaddedK ? TK : live_panel_depth")
    for case in plan["cases"]:
        # The template parameters above the paired plan are accumulation (matrix carry)
        # and a producer-only wait (off). Both arms use exactly the original pair.
        paired = case["paired"]
        case["padded_k"] = panel_variant(paired, padded_k=True)
        case["live_k"] = panel_variant(paired, padded_k=False)
    return source


def capture(plan_file, output, compare_k_tail=False):
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    with gzip.open(plan_file, "rt") as stream:
        plan = json.load(stream)
    variants = ("padded_k", "live_k") if compare_k_tail else ("rolling", "paired", "serialize_copies")
    rendered = render_grouped(native.SOURCE.read_text())
    if compare_k_tail:
        rendered = tail_control(plan, rendered)
    configs = [case[key] for case in plan["cases"] for key in variants]
    source = Path("panel.cu").resolve()
    source.write_text(rendered)
    native.SOURCE = source
    library, compiler = native.compile_library(configs)
    # The producer ordering is the only source difference in these two specializations.
    compiler["generated_source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    compiler["static_device_functions"] = compiled_opcodes(source, compiler["gcc_major"])
    props = torch.cuda.get_device_properties(0)
    metrics = inventory()
    requested = [
        key
        for key in metrics
        if key
        in (
            "shared_load_requests",
            "shared_store_requests",
            "shared_load_transactions",
            "inst_executed_pipe_tensor",
            "inst_executed_tensor",
            "barrier_instructions",
            "inst_tensor",
            "inst_mma",
            "inst_barrier",
        )
    ]
    requested.extend(name for name in native.COUNTERS if name in metrics)
    result = dict(
        device=props.name,
        uuid=str(props.uuid),
        torch=torch.__version__,
        compiler=compiler,
        plan_sha256=hashlib.sha256(plan_file.read_bytes()).hexdigest(),
        sdk_metric_names=sorted(metrics),
        sampled_metric_names=requested,
        comparison="shared_k_tail" if compare_k_tail else "producer_group",
        cases=[],
    )
    rt = ctypes.CDLL("/opt/maca/lib/libmcruntime.so")
    for index, case in enumerate(plan["cases"]):
        m, n, k = case["dims"]
        gen = torch.Generator().manual_seed(98911 + index)
        hx = torch.randn((m, k), generator=gen).bfloat16()
        hw = torch.randn((n, k), generator=gen).bfloat16()
        x, w = hx.cuda(), hw.cuda()
        out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
        methods = {"native": lambda: torch.mm(x, w.T, out=out)}
        for key in variants:
            methods[key] = native.launcher(
                library, configs.index(case[key]), x, w, out, torch.cuda.current_stream().cuda_stream
            )
        reference = (hx.double() @ hw.double().T).bfloat16().cuda()
        vectors = {}
        for name, run in methods.items():
            out.fill_(float("nan"))
            run()
            vectors[name] = out.clone()
        row = dict(
            id=case["id"],
            dims=case["dims"],
            gaussian_fp64={name: compare(x, reference) for name, x in vectors.items()},
            profiles={},
        )
        row[f"{variants[1]}_vs_{variants[0]}"] = compare(vectors[variants[1]], vectors[variants[0]])
        markers, trace = trace_pair(methods, 21)
        by_marker = extract_invocations(trace, [key for keys in markers.values() for key in keys])
        for name, run in methods.items():
            profile = [by_marker[key] for key in markers[name]]
            us = [sum(e["duration_us"] for e in call) for call in profile]
            # MCPTI control functions can also set the runtime's per-thread last-error slot.
            # Record this separately before each launch, which checks its own result.
            prior_status = {}

            def isolated():
                code = rt.mcGetLastError()
                if code:
                    prior_status[code] = prior_status.get(code, 0) + 1
                return run()

            pmu = sample_pmu(torch, isolated, lambda: (isolated(), torch.cuda.synchronize()), 3, requested)
            row["profiles"][name] = dict(
                samples_us=us,
                us=median(us),
                invocations=profile,
                pmu=pmu,
                runtime_status_cleared_before_launch=prior_status,
            )
        hx = torch.randint(-1, 2, hx.shape, generator=gen).bfloat16()
        hw = torch.randint(-1, 2, hw.shape, generator=gen).bfloat16()
        x.copy_(hx)
        w.copy_(hw)
        exact = (hx.double() @ hw.double().T).bfloat16().cuda()
        row["integer_fp64"] = {}
        for name, run in methods.items():
            out.fill_(float("nan"))
            run()
            row["integer_fp64"][name] = compare(out, exact)
        result["cases"].append(row)
        with gzip.open(output, "wt") as stream:
            json.dump(result, stream, separators=(",", ":"))
        print(case["dims"], {k: v["us"] for k, v in row["profiles"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare-k-tail", action="store_true",
                        help="Interleave native, padded shared K16 and the live-only lowering.")
    args = parser.parse_args()
    capture(args.plan, args.output, args.compare_k_tail)
