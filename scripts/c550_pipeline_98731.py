"""Run the three preregistered projections with a controlled shared-memory ring and producer lookahead."""

import argparse
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from c550_projection_98621 import EVIDENCE, native_config, specialize

ROUND = "pipeline-98731"


def render(source):
    source = specialize(source)
    source = source.replace(
        "bool Reuse = false>",
        "bool Reuse = false, int Lookahead = Stages - 1, bool FenceAfterPrefetch = false>",
    )
    source = source.replace(
        "static_assert(TK % 16 == 0 && Stages >= 1);",
        "static_assert(TK % 16 == 0 && Stages >= 1 && Lookahead < Stages);",
    )
    source = source.replace("min(trips, Stages - 1)", "min(trips, Lookahead)")
    source = source.replace("trip + Stages - 1", "trip + Lookahead")
    before = "            const Word* a = panels + (trip % Stages) * stride;"
    return source.replace(
        before,
        """            // Diagnostic serialization: finish the newly issued copy before computing this tile.
            if constexpr (FenceAfterPrefetch) { __builtin_mxc_arrive(64); __syncthreads(); }
"""
        + before,
    )


def plans():
    manifest = json.loads((EVIDENCE / f"{ROUND}-manifest.json").read_bytes())
    initial_path = EVIDENCE / f"{ROUND}-initial.json"
    estimates = json.loads(initial_path.read_bytes())
    rows = []
    for case, forecast in zip(manifest["cases"], estimates["cases"], strict=True):
        m, k = case["inputs"]["x"]["shape"]
        n = case["inputs"]["weight"]["shape"][0]
        selected = native_config(forecast["report"]["selected"]["strategy"], (1, m, n, k)) + [1]
        programs = {"initial_selection": [*selected, selected[4] - 1, 0]}
        for label, slots, lead, fence in (
            ("large_two", 2, 1, 0),
            ("large_four", 4, 3, 0),
            ("four_one_ahead", 4, 1, 0),
            ("four_wait_after_copy", 4, 3, 1),
        ):
            programs[label] = [128, 128, 32, 256, slots, 1, 1, 1, 0, m, n, k, 0, 0, 0, 0, 0, 1, lead, fence]
        rows.append(
            {
                "case_id": case["case_id"],
                "dims": [m, n, k],
                "programs": programs,
                "precision": case["precision"],
                "initial_body_us": forecast["report"]["device_body_us"],
            }
        )
    return {
        "initial_sha256": sha256(initial_path.read_bytes()).hexdigest(),
        "manifest_sha256": sha256((EVIDENCE / f"{ROUND}-manifest.json").read_bytes()).hexdigest(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "cases": rows,
    }


def verify_binary(source, tag=ROUND):
    from c550_match_device_asm import match

    with TemporaryDirectory(dir=Path.cwd()) as temporary:
        work = Path(temporary)
        result = match(source.resolve(), Path("native-panel.so").resolve(), work)
        with gzip.open(f"{tag}-object.gz", "wb") as out:
            out.write((work / "reassembled.o").read_bytes())
    with gzip.open(f"{tag}-isa.json.gz", "wt") as out:
        json.dump(result, out, separators=(",", ":"))


def capture(plan_path, raw_path, emit_source=render, tag=ROUND, extra_programs=None, after_pmu=None):
    import torch
    import c550_native_panel as native
    from c550_source_candidates import trace_pair
    from operator_pmu_control import sample_pmu
    from perf_modeler.c550_harness.operator_trace import extract_invocations

    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    plan = json.loads(plan_path.read_bytes())
    source = Path("pipeline-panel.cu")
    source.write_text(emit_source(native.SOURCE.read_text()))
    native.SOURCE = source.resolve()
    configs = list(dict.fromkeys(tuple(cfg) for case in plan["cases"] for cfg in case["programs"].values()))
    lib, compiler = native.compile_library(configs)
    prop = torch.cuda.get_device_properties(0)
    raw = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "uuid": str(prop.uuid),
        "device": prop.name,
        "compiler": compiler,
        "plan_sha256": sha256(plan_path.read_bytes()).hexdigest(),
        "cases": [],
    }
    flush = torch.empty(32 * 1024**2, dtype=torch.uint8, device="cuda")

    def cold():
        flush.fill_(3)
        torch.cuda.synchronize()

    for index, case in enumerate(plan["cases"]):
        m, n, k = case["dims"]
        g = torch.Generator().manual_seed(98731 + index)
        x = torch.randn(m, k, generator=g).bfloat16().cuda()
        weight = torch.randn(n, k, generator=g).bfloat16().cuda()
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

        def library():
            torch.mm(x, weight.T, out=out)

        ops = {"mcblas": library}
        for name, cfg in case["programs"].items():
            ops[name] = native.launcher(
                lib, configs.index(tuple(cfg)), x, weight, out, torch.cuda.current_stream().cuda_stream
            )
        if extra_programs:
            ops.update(extra_programs(x, weight, out))
        library()
        expected = out.clone()
        # Full output, exact BF16 inputs and one round to BF16 after the FP64 dot.
        oracle = (x.double() @ weight.double().T).to(torch.bfloat16)
        checks = {}
        for name, fn in ops.items():
            out.fill_(float("nan"))
            fn()
            checks[name] = {}
            for comparison, ref in (("mcblas", expected), ("fp64", oracle)):
                err = (out.float() - ref.float()).abs()
                outside = ~(err <= case["precision"]["atol"] + case["precision"]["rtol"] * ref.float().abs())
                checks[name][comparison] = {
                    "outside_tolerance": int(outside.sum()),
                    "differing": int((out != ref).sum()),
                    "elements": out.numel(),
                    "max_abs": float(err.max()),
                    "finite": bool(out.isfinite().all()),
                }
        marks, events = trace_pair(ops, 9)
        traces = extract_invocations(
            events, [key for trials in marks.values() for key in trials], include_cpu_stack=True
        )
        results = {}
        for name, fn in ops.items():

            def hot():
                fn()
                torch.cuda.synchronize()

            results[name] = {
                "checks": checks[name],
                "invocations": [traces[key] for key in marks[name]],
                "hot_pmu": sample_pmu(torch, fn, hot, 3, native.COUNTERS),
                "cold_pmu": sample_pmu(torch, fn, cold, 3, native.COUNTERS),
            }
            if after_pmu:
                results[name]["pmu_runtime_status"] = after_pmu()
        raw["cases"].append({"case_id": case["case_id"], "measurements": results})
        with gzip.open(raw_path, "wt") as writer:
            json.dump(raw, writer, separators=(",", ":"))
    verify_binary(source, tag)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "capture"))
    parser.add_argument("--plan", type=Path, default=EVIDENCE / f"{ROUND}-plans.json")
    parser.add_argument("--out", type=Path, default=Path(f"{ROUND}-raw.json.gz"))
    args = parser.parse_args()
    if args.action == "plan":
        args.plan.write_text(json.dumps(plans(), indent=2) + "\n")
    else:
        capture(args.plan, args.out)
