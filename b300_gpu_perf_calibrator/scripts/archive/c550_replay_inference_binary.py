"""Measure the same native binary and public plans on another device."""
import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import tarfile

from c550_diverse_capture import digest, measure_tile
from c550_inference_capture import numerical_edges, reference64


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "plans", "original_trace", "archive", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = json.loads(args.manifest.read_bytes())
    plans = json.loads(args.plans.read_bytes())
    with gzip.open(args.original_trace, "rt") as saved:
        original = json.load(saved)
    with tarfile.open(args.archive) as archived:
        library = args.out.with_suffix(".so")
        library.write_bytes(archived.extractfile("diverse-tiles.so").read())
    compiler = original["compiler"]
    if digest(library) != compiler["other_tiles"]["binary_sha256"]:
        raise ValueError("Compiler archive does not match the executable identified by the first trace")
    if (digest(args.plans), digest(args.manifest)) != (original["plans_sha256"], original["manifest_sha256"]):
        raise ValueError("Plans or input contract differ from the original run")
    lib = ctypes.CDLL(str(library.resolve()))
    library.unlink()  # Linux keeps loaded objects mapped until process exit.
    prop = torch.cuda.get_device_properties(0)
    data = {"device": prop.name, "uuid": str(prop.uuid), "torch": torch.__version__,
            "manifest_sha256": original["manifest_sha256"], "plans_sha256": original["plans_sha256"],
            "captured_at": datetime.now(timezone.utc).isoformat(), "origin_uuid": original["uuid"],
            "original_trace_sha256": digest(args.original_trace), "compiler": compiler, "cases": []}
    index = 0
    with torch.inference_mode():
        flush = torch.empty(32 * 1024**2, device="cuda", dtype=torch.uint8)
        for i, (case, sampled, plan) in enumerate(zip(manifest["cases"], original["cases"], plans["cases"], strict=True)):
            key = case["case_id"]
            if not (key == sampled["case_id"] == plan["case_id"]):
                raise ValueError("Input order does not match kernel binding order")
            variants = {}
            for name, schedule in plan["implementations"].items():
                config = sampled["implementations"][name]["native_tile"]
                variants[name] = (index, config, schedule)
                index += 1
            row = measure_tile(torch, case, variants, lib, flush, 11, manifest["seed"]+i,
                               reference64, numerical_edges)
            row["compiler_key"] = "other_tiles"
            data["cases"].append(row)
    with gzip.open(args.out, "wt") as dest:
        json.dump(data, dest, separators=(",", ":"))
    print(data["origin_uuid"], "->", data["uuid"], len(data["cases"]))


if __name__ == "__main__":
    main()
