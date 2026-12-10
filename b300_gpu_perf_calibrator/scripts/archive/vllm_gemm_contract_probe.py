"""Time a saved, stride-matched mm.out contract and its emitted kernel on one C550."""
import argparse
import ctypes
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

import torch

import c550_native_panel as native
from c550_grouped_pipeline_98731 import render_grouped
from c550_source_candidates import trace_pair
from operator_pmu_control import sample_pmu
from perf_modeler.c550_harness.operator_trace import extract_invocations


def metrics(output, reference):
    delta = (output.float() - reference.float()).abs()
    return {
        "different_elements": int((output.view(torch.int16) != reference.view(torch.int16)).sum()),
        "elements": output.numel(), "max_abs": float(delta.max()), "all_finite": bool(output.isfinite().all()),
    }


def capture(plan_path, output, defaults_only=False):
    plan = json.loads(plan_path.read_bytes())
    configs = list(dict.fromkeys(tuple(c["programs"]["selected"]) for c in plan["cases"]))
    if defaults_only:
        binary = Path("native-panel.so").resolve()
        library = ctypes.CDLL(str(binary))
        compiler = {"binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest()}
    else:
        source = Path("contract-panel.cu").resolve()
        source.write_text(render_grouped(native.SOURCE.read_text()))
        native.SOURCE = source
        library, compiler = native.compile_library(configs)
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    torch.set_num_threads(1)
    report = {"profiled_on": str(props.uuid), "device": props.name, "torch": torch.__version__,
              "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(), "compiler": compiler, "cases": []}
    for index, case in enumerate(plan["cases"]):
        m, n, k = case["dims"]
        generator = torch.Generator().manual_seed(98901 + index)
        host_x = torch.randn((m, k), generator=generator).bfloat16()
        host_w = torch.randn((n, k), generator=generator).bfloat16()
        x, weight = host_x.cuda(), host_w.cuda()
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        op = native.launcher(library, configs.index(tuple(case["programs"]["selected"])),
                             x, weight, out, torch.cuda.current_stream().cuda_stream)

        def baseline():
            torch.mm(x, weight.T, out=out)

        reference = (host_x.double() @ host_w.double().T).bfloat16().cuda()
        baseline()
        baseline_values = out.clone()
        out.fill_(float("nan"))
        op()
        gaussian = {"native_vs_fp64": metrics(baseline_values, reference),
                    "candidate_vs_fp64": metrics(out, reference), "candidate_vs_native": metrics(out, baseline_values)}
        if defaults_only:
            checks = {}
            for label, observed, expected in (("candidate_vs_native", out, baseline_values),
                                             ("candidate_vs_fp64", out, reference),
                                             ("native_vs_fp64", baseline_values, reference)):
                try:
                    torch.testing.assert_close(observed, expected)
                    checks[label] = {"matches": True}
                except AssertionError as error:
                    checks[label] = {"matches": False, "diagnostic": str(error)}
            report["cases"].append({"id": case["case_id"], "rank": case["rank"], "torch_defaults": checks})
            with gzip.open(output, "wt") as stream:
                json.dump(report, stream, separators=(",", ":"))
            continue
        methods = {"native": baseline, "selected": op}
        markers, events = trace_pair(methods, 9)
        trace = extract_invocations(events, [mark for seq in markers.values() for mark in seq], include_cpu_stack=True)
        profiles = {}
        for name, run in methods.items():
            calls = [trace[mark] for mark in markers[name]]
            profiles[name] = {"invocations": calls, "us": median(sum(e["duration_us"] for e in call) for call in calls),
                              "pmu": sample_pmu(torch, run, lambda: (run(), torch.cuda.synchronize()), 2, native.COUNTERS)}

        # The exact integer dot is accumulated in FP64 from the original BF16 operands.
        hx = torch.randint(-1, 2, (m, k), generator=generator).bfloat16()
        hw = torch.randint(-1, 2, (n, k), generator=generator).bfloat16()
        exact = (hx.double() @ hw.double().T).bfloat16().cuda()
        x.copy_(hx)
        weight.copy_(hw)
        integer = {}
        for name, run in methods.items():
            out.fill_(float("nan"))
            run()
            integer[name] = metrics(out, exact)
        # The recorded mm.out contracts have no tolerance. Preserve the measurements
        # when a non-bitwise result cannot be classified from the caller's contract.
        if not gaussian["candidate_vs_fp64"]["all_finite"]:
            correct = False
        elif (gaussian["candidate_vs_native"]["different_elements"] == 0
              and integer["selected"]["different_elements"] == 0):
            correct = True
        else:
            correct = None
        expected_group = case.get("forecast_panels_per_wait", case["strategy"].get("panel_group_size"))
        actual_group = case["programs"]["selected"][20]
        schedule_matches = expected_group == actual_group if expected_group is not None else None
        if not plan.get("matches_original_instruction_schedule", True):
            schedule_matches = False
        row = {"id": case["case_id"], "rank": case["rank"], "occurrences": case["occurrences"],
               "dims": case["dims"], "contract": case["contract"], "correct": correct,
               "matches_strategy": schedule_matches,
               "candidate_us": profiles["selected"]["us"], "native_us": profiles["native"]["us"],
               "predicted_us": case["predicted_us"], "gaussian": gaussian, "integer": integer, "profiles": profiles}
        report["cases"].append(row)
        with gzip.open(output, "wt") as stream:
            json.dump(report, stream, separators=(",", ":"))
        print(index + 1, case["rank"], (m, n, k), row["native_us"], row["candidate_us"], correct, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--torch-defaults-only", action="store_true",
                        help="reuse the compiled candidate and run torch.testing.assert_close on the identical draws")
    args = parser.parse_args()
    capture(args.plan, args.output, args.torch_defaults_only)
