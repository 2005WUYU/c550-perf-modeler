"""Replay an archived GEMM binary with independent activation and weight cache treatments."""
import ctypes
import gzip
import hashlib
import json
from pathlib import Path

import torch
from c550_native_panel import launcher
from operator_pmu_control import sample_pmu
from probe_trace_utils import profile, representative


def main():
    manifest = json.loads(Path("experiment.json").read_text())
    archive = Path("plans.json.gz")
    contract = json.load(gzip.open(archive))["cases"][manifest["case_index"]]
    m, n, k = contract["dims"]
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    stream = torch.cuda.current_stream().cuda_stream
    lib_path = Path("selected.so").resolve()
    runtime = ctypes.CDLL("/opt/maca/lib/libmcruntime.so")
    generator = torch.Generator().manual_seed(contract["seed"])
    a, b = (torch.randn(shape, generator=generator).bfloat16() for shape in ((m, k), (n, k)))
    reference = (a.double() @ b.double().T).bfloat16().float()
    x, w = a.cuda(), b.cuda()
    dummy_x, dummy_w = x.clone(), w.clone()
    output = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    sweep = torch.zeros(manifest["sweep_bytes"] // 4, device="cuda", dtype=torch.int32)
    sink = torch.empty((), device="cuda", dtype=torch.int32)
    selected = launcher(ctypes.CDLL(str(lib_path)), manifest["case_index"], x, w, output, stream)
    methods = {"native": lambda: torch.mm(x, w.T, out=output), "selected": selected}

    def condition(input_x, input_w):
        sweep.add_(1)
        for tensor in (input_x, input_w):
            words = tensor.view(torch.int32)
            torch.sum(words, dim=(0, 1), out=sink, dtype=torch.int32)

    pairs = {"decoys": (dummy_x, dummy_w), "activation": (x, dummy_w),
             "weight": (dummy_x, w), "both": (x, w)}
    actions, preps, tests, states = {}, {}, {}, {}
    for name, execute in methods.items():
        output.fill_(float("nan"))
        execute()
        actual = output.float().cpu()
        difference = (actual - reference).abs()
        precision = contract["contract"]["precision"]
        passed = difference <= precision["atol"] + precision["rtol"] * reference.abs()
        tests[name] = {"outside": int((~passed).sum()), "max_abs": float(difference.max())}
        for state, inputs in pairs.items():
            tag = state + "-" + name
            actions[tag] = execute
            preps[tag] = lambda inputs=inputs: condition(*inputs)

    natural = profile(methods, manifest["repeats"])
    measured = profile(actions, manifest["repeats"], prepare=preps)
    for state in ("unconditioned", *pairs):
        rows = {}
        for name, execute in methods.items():
            key = state + "-" + name
            samples = natural[name] if state == "unconditioned" else measured[key]
            median_us, sample_us, events = representative(samples)
            row = {"median_us": median_us, "samples_us": sample_us, "events": events, "invocations": samples}
            if state in pairs:
                def prep():
                    preps[key]()
                    torch.cuda.synchronize()
                def counted():
                    runtime.mcGetLastError()
                    execute()
                row["pmu"] = sample_pmu(torch, counted, prep, 3,
                    ("global_load_requests", "l2_read_transactions", "dram_read_transactions", "shared_load_transactions"))
            rows[name] = row
        states[state] = rows
        print(state, {name: row["median_us"] for name, row in rows.items()}, flush=True)
    props = torch.cuda.get_device_properties(0)
    report = {"contract_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
              "binary_sha256": hashlib.sha256(lib_path.read_bytes()).hexdigest(),
              "manifest": manifest, "torch": torch.__version__, "device": str(props),
              "device_count": torch.cuda.device_count(), "numeric": tests, "treatments": states}
    with gzip.open("capture.json.gz", "wt") as out:
        json.dump(report, out, separators=(",", ":"))


if __name__ == "__main__":
    main()
