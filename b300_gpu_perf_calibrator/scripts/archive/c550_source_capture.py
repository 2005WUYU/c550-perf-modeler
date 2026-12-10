"""Measure eager PyTorch functions from a trusted local campaign manifest on the selected C550."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import socket

from c550_operator_round import profile_work


def as_tuple(value):
    return tuple(value) if isinstance(value, (tuple, list)) else (value,)


def prepare(torch, case, seed, device):
    # This CLI executes code authored for the campaign. The WebUI uses its symbolic reader.
    namespace = {"torch": torch}
    exec(compile(case["code"], case["case_id"], "exec"), namespace)
    fn = namespace[case["op"]]
    generator = torch.Generator().manual_seed(seed)
    names = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    cpu_inputs = {k: torch.randn(c["shape"], generator=generator).to(names[c["dtype"]])
                  for k, c in case["inputs"].items()}
    inputs = {k: v.to(device) for k, v in cpu_inputs.items()}
    def work():
        return fn(**inputs)
    expected = as_tuple(fn(**cpu_inputs))
    actual = as_tuple(work())
    tolerance = {name: case["precision"][name] for name in ("rtol", "atol")}
    accuracy = {"path": "eager PyTorch CPU at input dtype", "tolerances": tolerance, "outputs": []}
    for ref, out, sig in zip(expected, actual, case["outputs"]):
        observed = out.detach().cpu()
        matched = list(observed.shape) == sig["shape"] and observed.dtype == ref.dtype == names[sig["dtype"]]
        same_shape = observed.shape == ref.shape
        delta = (observed.float() - ref.float()).abs() if same_shape else None
        accuracy["outputs"].append({"shape": list(observed.shape), "dtype": str(observed.dtype),
                                    "matches_contract": matched, "allclose": matched and
                                    torch.allclose(observed, ref, **tolerance),
                                    "max_abs_error": delta.max().item() if delta is not None and delta.numel() else None})
    accuracy["allclose"] = (len(actual) == len(expected) == len(case["outputs"])
                            and all(item["allclose"] for item in accuracy["outputs"]))
    return work, accuracy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    capture = {"host": socket.gethostname(), "device": properties.name,
               "device_uuid": str(getattr(properties, "uuid", "")), "torch": torch.__version__,
               "captured_at": datetime.now(timezone.utc).isoformat(), "seed": manifest["seed"],
               "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "cases": []}
    with torch.inference_mode():
        for i, case in enumerate(manifest["cases"]):
            work, accuracy = prepare(torch, case, manifest["seed"] + i, "cuda")
            record = profile_work(torch, work, args.repeats)
            capture["cases"].append({"case_id": case["case_id"], **record,
                                     "details": {"path": "pytorch_eager", "accuracy": accuracy}})
            print(case["case_id"], "accuracy", accuracy["allclose"], flush=True)
            del work
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt") as out:
        json.dump(capture, out, separators=(",", ":"))


if __name__ == "__main__":
    main()
