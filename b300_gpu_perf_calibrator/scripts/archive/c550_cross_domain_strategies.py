"""Compile the predeclared candidate grid and profile the native and alternative implementations."""

import ctypes
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import torch
import torch.nn.functional as F
from operator_pmu_control import sample_pmu
from probe_trace_utils import profile, representative


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(cases):
    rows = []
    bindings = {}
    for case in cases:
        for name, plan in case["strategies"].items():
            geom = plan["lowering"]
            if not geom:
                continue
            shp, tile, thr = case["shape"], geom["tile"], geom["threads"]
            grid = geom["grid"]
            operation = case["family"]
            element_bytes = 2 if operation == "space" else 4
            v = geom["vector_bytes"] // element_bytes
            if operation == "bag":
                b, k, d, _ = shp
                params = [b, k, d, tile[0], tile[2], thr, v]
                fun = "embedding_bag_sum"
                args = "(const float*)x,(const int64_t*)ids,(float*)out"
            elif operation == "space":
                params = [*shp, *tile, thr, v]
                fun = "space_to_depth"
                args = "(const uint16_t*)x,(uint16_t*)out"
            else:
                params = [*shp, *tile, thr, v]
                fun = "preemphasis"
                args = "(const float*)x,(float*)out"
            symbol = f"launch_{len(rows)}"
            rows.append(
                f'extern "C" int {symbol}(void* x, void* ids,void* out,mcStream_t s) {{\n'
                f'    {fun}<{",".join(map(str,params))}><<<{grid},{thr},0,s>>>({args});\n'
                "    return mcGetLastError();\n}"
            )
            bindings[case["case_id"], name] = symbol
    Path("cross_domain_bindings.inc").write_text("\n".join(rows))
    return bindings


def operands(case):
    b = case["shape"][0]
    if case["family"] == "bag":
        _, k, d, vocab = case["shape"]
        x = torch.randn((vocab, d), device="cuda")
        ids = torch.randint(vocab, (b, k), device="cuda")
        return x, ids, lambda: F.embedding(ids, x).sum(dim=1)
    if case["family"] == "space":
        _, c, h, w = case["shape"]
        x = torch.randn((b, c, h, w), device="cuda", dtype=torch.float16)
        return (
            x,
            None,
            lambda: x.view(b, c, h // 2, 2, w // 2, 2)
            .permute(0, 1, 3, 5, 2, 4)
            .contiguous()
            .view(b, 4 * c, h // 2, w // 2),
        )
    x = torch.randn(case["shape"], device="cuda")
    return x, None, lambda: x[:, 1:] - 0.9375 * x[:, :-1]


def main():
    plans = Path(sys.argv[1])
    with gzip.open(plans, "rt") as f:
        doc = json.load(f)
    aliases_path = plans.with_name(plans.name.replace("-plans.json.gz", "-bindings.json"))
    proof = json.loads(aliases_path.read_text())
    if digest(plans) != proof["forecast_sha256"]:
        raise ValueError("Lowering bindings refer to a different forecast")
    for case in doc["cases"]:
        alias = proof["aliases"].get(case["case_id"])
        if alias:
            # Both policies compile to the same single-use gather; profile its binary once.
            equivalent = case["strategies"].pop(alias["selected"])
            case["strategies"]["selected"]["lowering"] = equivalent["lowering"]
    cases = (
        doc["cases"] if len(sys.argv) == 3 else [c for c in doc["cases"] if c["family"] == sys.argv[3]]
    )
    start = datetime.now(timezone.utc).isoformat()
    print("Compiling predeclared strategies", flush=True)
    symbols = generate(cases)
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    flags = ["mxcc", f"-gcc-version={gcc}", "-std=c++17", "-O3", "-ffp-contract=off", "-x", "maca"]
    src = "cross_domain_strategies.cu"
    subprocess.run(flags + ["-shared", "-fPIC", src, "-lmcruntime", "-o", "kernels.so"], check=True)
    subprocess.run(
        flags + ["-maca-device-only", "-S", "-emit-llvm", src, "-o", "kernels.ll"], check=True
    )
    lines = Path("kernels.ll").read_text().splitlines()
    ir = {}
    for line in lines:
        if line.startswith("define "):
            label = line.partition("@")[2].split("(")[0]
            ir[label] = {"vector_reads": 0, "vector_stores": 0, "shuffle_ops": 0}
        elif "label" in locals():
            for flag, pattern in (
                ("vector_reads", r"\bload <"),
                ("vector_stores", r"\bstore <"),
                ("shuffle_ops", "call.*(?:shfl|shuffle)"),
            ):
                if re.search(pattern, line):
                    ir[label][flag] += 1
    print("Loading compiled library", flush=True)
    lib = ctypes.CDLL(str(Path("kernels.so").resolve()))
    torch.set_num_threads(1)
    props = torch.cuda.get_device_properties(0)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Allocated container must expose one C550")
    results = {
        "started": start,
        "plans_sha256": digest(plans),
        "device": props.name,
        "uuid": str(props.uuid),
        "pci": str(getattr(props, "pci_bus_id", "")),
        "version": torch.__version__,
        "compiler": {
            str(p): digest(p)
            for p in map(Path, [src, "cross_domain_bindings.inc", "kernels.so", "kernels.ll"])
        },
        "llvm_static": ir,
        "lowering_aliases": proof["aliases"],
        "cases": {},
    }
    torch.manual_seed(98943)
    for case in doc["cases"]:
        if case not in cases:
            operands(case)  # Advance the device RNG to the same inputs used by the full capture.
            continue
        key = case["case_id"]
        print("Validating", key, flush=True)
        x, ids, native = operands(case)
        reference = native()
        operations = {"native": native}
        precision = case["contract"]["precision"]
        details = {"native": {"correct": True, "max_abs": 0.0}}
        stream = torch.cuda.current_stream().cuda_stream
        outputs = []
        for name, plan in case["strategies"].items():
            if not plan["lowering"]:
                continue
            fn = getattr(lib, symbols[key, name])
            fn.argtypes = [ctypes.c_void_p] * 4
            fn.restype = ctypes.c_int
            out = torch.full_like(reference, float("nan"))
            outputs.append(out)
            args = (x.data_ptr(), ids.data_ptr() if ids is not None else None, out.data_ptr(), stream)

            def go(fn=fn, args=args):
                status = fn(*args)
                if status:
                    raise RuntimeError(f"MACA kernel returned {status}")

            go()
            torch.cuda.synchronize()
            details[name] = {
                "correct": bool(torch.allclose(reference, out, **precision)),
                "max_abs": float((out.float() - reference.float()).abs().max()),
                "geometry": plan["lowering"],
            }
            operations[name] = go
        print("Kineto", key, flush=True)
        invocations = profile(operations, 15)
        for name, runs in invocations.items():
            med, samples, events = representative(runs)
            details[name].update(
                median_us=med, samples_us=samples, events=events, kernel_count=len(events)
            )
            print("PMU", key, name, flush=True)
            # Count issued requests directly as well as downstream cache sectors.
            metrics = (
                "global_load_requests",
                "global_store_requests",
                "l2_read_transactions",
                "dram_read_bytes",
                "dram_write_bytes",
                "inst_executed",
            )
            details[name]["pmu"] = sample_pmu(torch, operations[name], lambda: None, 3, metrics)
        results["cases"][key] = details
        results["completed"] = datetime.now(timezone.utc).isoformat()
        with gzip.open(sys.argv[2], "wt") as f:
            json.dump(results, f, separators=(",", ":"))
        print(key, [(n, d["correct"], d["median_us"]) for n, d in details.items()], flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
