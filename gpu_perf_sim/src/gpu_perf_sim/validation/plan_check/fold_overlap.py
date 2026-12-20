"""Paired MACA diagnostic for the 997 x 4093 FP32 absolute row sum.

Run python -m gpu_perf_sim.validation.plan_check.fold_overlap OUTPUT for the
CPU design, add --compile for offline ELF verification, or explicitly add
--gpu-2 for the physical C550 at 0000:48:00.0. Use a new output path per run.
The default is the archived round-2 pick. --forecast accepts JSON or JSON.gz. No measured
time is used in search. Only the peeled pair isolates a wait position.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

from gpu_perf_sim.op_sim.plans import ProgramPlan
from . import backend, fold, freeze, verify_isa


PCI = "0000:48:00.0"
DATA = Path(__file__).resolve().parents[4] / "validation/plan_check"
ROUND2_SHA256 = "41396ab84be101d22b4b0c29a80d4be1e81ace2a1a378070963cba2b8b9633fd"
VARIANTS = ("immediate", "deferred", "original")
DESIGN = {
    "scope": "paired mechanism diagnostic only",
    "hypothesis": "With two independent scalar requests per wave, issuing both before waiting "
                  "reduces stream time if exposed read latency limits this geometry.",
    "prediction": "For each cache protocol, median paired immediate/deferred ratio > 1. "
                  "Report all four ratios. Mixed signs provide weak evidence.",
    "limits": "No prediction of the size of the effect. The original keeps a tail guard inside "
              "the loop. Compare it separately. Event times include chained dispatch. "
              "Instruction order alone cannot prove concurrent HBM service.",
    "order": [VARIANTS, VARIANTS[::-1], VARIANTS[::-1], VARIANTS],
    "rings": [1, 3], "repeats": 9, "seed": freeze.SEED,
}


def read_forecast(path: Path | None = None) -> dict:
    """Pin the archived geometry independently of changes to search and pricing."""
    packed = DATA / "r3/reduce_tail.json.gz"
    source = path or (packed if packed.is_file() else DATA / "round2/search/reduce_tail.json")
    raw = source.read_bytes()
    if source.suffix == ".gz":
        raw = gzip.decompress(raw)
    if path is None and freeze.digest(raw) != ROUND2_SHA256:
        raise ValueError("round-2 forecast changed")
    return json.loads(raw)


def sources(forecast: dict) -> dict[str, str]:
    """Preserve the original mapping and shuffle. Peel the final partial packet in both arms."""
    if forecast["case"] != "reduce_tail" or forecast["args"] != {"rows": 997, "width": 4093}:
        raise ValueError("expected the 997 x 4093 absolute row sum")
    record = forecast["records"][0]
    raw = record["evaluated"]["plan"]
    if record["role"] != "pick" or freeze.digest(freeze.encode(raw)) != record["plan_hash"]:
        raise ValueError("invalid reference plan")
    original, g = fold.emit_fold(ProgramPlan.from_dict(raw), **forecast["args"])
    if (g["rows_per_cta"], g["threads"], g["waves_per_row"], g["input_vector_bytes"],
            g["iterations"], g.get("packets_per_lane_step")) != (4, 256, 1, 4, 32, 2):
        raise ValueError("expected four wave64 rows and two scalar loads per lane per step")
    first = original.index("        #pragma unroll 1")
    last = original.index("    }\n    #pragma unroll\n    for (int d = Wave", first)
    wait = "__builtin_mxc_arrive(64);"
    load = "float x1 = ptr[64];"
    result = {"original": original}
    for name, (before, after) in [("immediate", (wait, load)), ("deferred", (load, wait))]:
        # Two waits in either case, keeping instruction count identical.
        result[name] = original[:first] + f"""        const float *baseptr = x + size_t(row) * Width + lane;
        #pragma unroll 1
        for (int k = 0; k < 31; ++k) {{
            const float *ptr = baseptr + k * 128;
            float x0 = ptr[0];
            {before}
            {after}
            {wait}
            acc += fabsf(x0);
            acc += fabsf(x1);
        }}
        acc += fabsf(baseptr[3968]);
        if (lane < 61) acc += fabsf(baseptr[4032]);
""" + original[last:]
    return result


def verify_swap(a: bytes, b: bytes) -> int:
    """Require identical ELF bytes except for one adjacent swap of 8-byte words."""
    if len(a) != len(b) or a == b:
        raise ValueError("images must differ only in one swap")
    i = next(k for k in range(0, len(a), 8) if a[k:k+8] != b[k:k+8])
    if i + 16 > len(a) or a[:i] + a[i+8:i+16] + a[i:i+8] + a[i+16:] != b:
        raise ValueError("additional machine code differences")
    return i


def _compile(root: Path, code: dict[str, str]) -> dict:
    evidence = {}
    for name in VARIANTS:
        dest = root / name
        meta = backend.compile_kernel(code[name], dest, grid=(250, 1, 1), threads=256,
                                      shared_bytes=0, output_bytes=997 * 4)
        check = verify_isa.verify(dest)
        if not (check["verified"] and check["source_verified"] and meta["runnable"]
                and not meta["private_bytes"] and not meta["isa"]["instruction_counts"]["spill_ops"]):
            raise ValueError(f"image or resource check failed for {name}")
        evidence[name] = {"compile": meta, "verification": check}
    a, b = (root / "immediate", root / "deferred")
    lines = (a / "device.s").read_text().splitlines()
    i = next(k for k, line in enumerate(lines) if line.strip().startswith("ldg_"))
    if not (re.fullmatch(r"ldg_b32 r\d+, r\d+, 0x0", lines[i].strip())
            and lines[i+1].strip() == lines[i+3].strip() == "arrive gvmcnt(0)"
            and re.fullmatch(r"ldg_b32 r\d+, r\d+, 0x100", lines[i+2].strip())):
        raise ValueError("unexpected scalar issue/wait sequence")
    lines[i+1], lines[i+2] = lines[i+2], lines[i+1]
    if lines != (b / "device.s").read_text().splitlines():
        raise ValueError("assembly does not isolate the wait")
    offset = verify_swap((a / "device.elf").read_bytes(), (b / "device.elf").read_bytes())
    return {"images": evidence, "swapped_elf_byte_offset": offset, "swapped_asm_lines": [i+2, i+3]}


def check_idle(status: str) -> None:
    if not (re.search(r"\|\s*2\s+MetaX C550\s*\|\s*2\s+\w+\s*\|\s*"
                      + re.escape(PCI) + r"\s*\|\s*0%", status)
            and "Available" in status and "no process found" in status):
        raise RuntimeError("physical GPU 2 unavailable, occupied or unexpected PCI address")


def _measure(root: Path) -> dict:
    import time

    def idle(label):
        for _ in range(24):
            status = subprocess.check_output(["mx-smi", "-i", "2"], text=True)
            if "no process found" not in status or re.search(r"\|\s*0%", status):
                break
            time.sleep(0.2)  # Allow trailing utilization from our previous short batch.
        freeze.write_new(root / f"{label}.smi", status.encode())
        check_idle(status)

    idle("before")
    os.environ.update(MACA_VISIBLE_DEVICES="2", HIP_VISIBLE_DEVICES="2")
    lookup = """import ctypes as c
bus=c.create_string_buffer(64)
rt=c.CDLL('libmcruntime.so')
if rt.mcDeviceGetPCIBusId(bus, len(bus), 0) != 0: raise RuntimeError('PCI query failed')
print(bus.value.decode())"""
    if subprocess.check_output([sys.executable, "-c", lookup], text=True).strip().lower() != PCI:
        raise RuntimeError("runtime device 0 does not map to physical GPU 2")
    x, b, ref = fold.fold_inputs(rows=997, width=4093, seed=DESIGN["seed"])
    a, dummy = x.tobytes(), b.tobytes()

    def launch(label, name, rings, repeats):
        idle(label)
        output, run = backend.run_kernel(root / name, a, dummy, device=0, rings=rings, repeats=repeats)
        ok = output == ref.tobytes()
        run.update(name=name, exact_first_slot=ok, reference_sha256=freeze.digest(ref.tobytes()))
        freeze.write_new(root / f"{label}.json", freeze.encode(run))
        if not ok or run["pci_bus_id"].lower() != PCI:
            raise RuntimeError(f"preflight or runtime check failed at {label}")
        return run["median_us"]

    for name in VARIANTS:
        launch(f"check-{name}", name, 1, 1)
    rounds = {rings: [] for rings in DESIGN["rings"]}
    for j, order in enumerate(DESIGN["order"]):
        for rings in DESIGN["rings"][::1 if j % 2 == 0 else -1]:
            group = {v: launch(f"round-{j}-{rings}-{v}", v, rings, DESIGN["repeats"]) for v in order}
            rounds[rings].append(group)
    result = {}
    for rings, series in rounds.items():
        ratios = [r["immediate"] / r["deferred"] for r in series]
        result[str(rings)] = {
            "median_us": {v: median(r[v] for r in series) for v in VARIANTS},
            "rounds_us": series, "paired_ratios": ratios, "median_paired_ratio": median(ratios),
        }
    return result


def compact_report(root: Path) -> dict:
    """Retain paired timing samples and evidence identifiers without distributing executables."""
    def read(filename):
        return json.loads((root / filename).read_bytes())

    proof = read("proof.json")
    images = {}
    for name, image in proof.pop("images").items():
        meta, check = image["compile"], image["verification"]
        images[name] = {
            **{k: meta[k] for k in ("compiler", "architecture", "device_sha256", "host_sha256",
                                    "grid", "threads", "mt_regs", "st_regs", "private_bytes",
                                    "static_shared_bytes", "dynamic_shared_bytes")},
            **{k: check[k] for k in ("assembly_sha256", "match", "source_verified", "verified")},
            "spill_ops": meta["isa"]["instruction_counts"]["spill_ops"],
        }
    samples, reference, design = {}, read("check-immediate.json"), read("design.json")
    labels = [f"round-{j}-{n}" for j in range(len(design["order"])) for n in design["rings"]]
    for name in VARIANTS:
        for label in ["check", *labels]:
            run = read(f"{label}-{name}.json")
            if (run["pci_bus_id"].lower() != PCI or not run["exact_first_slot"]
                    or run["output_sha256"] != reference["reference_sha256"]
                    or run["device_sha256"] != images[name]["device_sha256"]
                    or run["a_sha256"] != reference["a_sha256"]):
                raise ValueError(f"mismatched measurement for {label}-{name}")
            samples[f"{label}-{name}"] = {k: run[k] for k in (
                "active_blocks_per_cu", "batch", "warmup_us", "warmup_launches", "samples_us",
            )}
    return {
        "design": design, "summary": read("summary.json"),
        "forecast_sha256": freeze.digest((root / "reduce_tail.json").read_bytes()),
        "images": images, "swap": proof, "samples": samples, "exact_first_slot_count": len(samples),
        **{k: reference[k] for k in ("pci_bus_id", "a_sha256", "reference_sha256", "timing_scope")},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--forecast", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--compile", action="store_true")
    action.add_argument("--gpu-2", action="store_true")
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True)
    forecast = read_forecast(args.forecast)
    code = sources(forecast)
    freeze.write_new(root / "reduce_tail.json", freeze.encode(forecast))
    freeze.write_new(root / "design.json", freeze.encode({
        **DESIGN, "plan_hash": forecast["records"][0]["plan_hash"],
        "source_sha256": {v: freeze.digest(s.encode()) for v, s in code.items()},
    }))
    if args.compile or args.gpu_2:
        proof = _compile(root, code)
        freeze.write_new(root / "proof.json", freeze.encode(proof))
    if args.gpu_2:
        summary = _measure(root)
        freeze.write_new(root / "summary.json", freeze.encode(summary))
        freeze.write_new(root / "fold_overlap.json", freeze.encode(compact_report(root)))
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
