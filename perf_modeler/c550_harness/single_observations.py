"""Per-case evidence for single-device reference timings and restartable shards."""
import hashlib
import json
import os
import socket
from pathlib import Path


def case_seed(spec):
    key = (spec.op_id + "/" + spec.config_id).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


def device_identity(torch_mod, device):
    props = torch_mod.cuda.get_device_properties(device)
    return {
        "host": socket.gethostname(),
        "logical_device": str(device),
        "name": props.name,
        "total_memory_bytes": props.total_memory,
        "device_properties": str(props),
        "maca_visible_devices": os.getenv("MACA_VISIBLE_DEVICES"),
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "node_rank": os.getenv("NODE_RANK"),
        "torch_version": torch_mod.__version__,
    }


def reference_evidence(spec):
    """Describe the named implementation being compared to the catalog prediction."""
    proxy_notes = {
        "llm_m04": "Dense KV tensors and expanded heads with SDPA instead of page-table lookup.",
        "llm_c01": "Dense SDPA with INT8 storage simulating FP8 KV. No speculative tree mask or page-table traversal.",
        "llm_c02": "Dense batched GEMM with an equal shape per expert.",
        "llm_c04": "Dense SDPA over materialized K/V. No page-table lookup or mixed request lengths.",
        "llm_c06": "Dense SDPA over concatenated latent and positional channels. No page-table lookup.",
        "llm_c09": "Expanded prefix and suffix are concatenated before dense SDPA.",
        "llm_m03": "INT8 tensor converted to floating point simulates FP8 storage.",
        "aigc_c05": "Integer Q/K converted to floating point before SDPA.",
        "aigc_c04": "Dense SDPA over synthetic local K/V instead of a block-sparse tile traversal.",
        "aigc_m03": "Symmetrically padded Conv3D implements a dense convolution reference.",
        "aigc_m10": "Coordinates generate a synthetic spatial hash and interpolation weights.",
        "aigc_c01": "Synthetic scatter indices and normalization model the backward traffic.",
        "aigc_c03": "Synthetic alpha/transmittance inputs drive a scatter backward reference.",
        "aigc_c10": "Full-volume Conv3D normalization and temporal upsampling.",
        "rec_c01": "Fixed-size bags from one table simulate multiple jagged tables.",
        "rec_c02": "Index-add over synthetic gradients simulates the sparse update.",
        "rec_c03": "Dense query-key scores and bias replace the jagged sequence representation.",
        "rec_c05": "One hashed lookup sequence replaces cuckoo probing.",
        "rec_m10": "Full moment/parameter tensors update following sparse index-add.",
        "rec_c08": "Synthetic preselected indices represent the first retrieval stage.",
        "rec_s09": "Synthetic integer mix and modulo replace the complete hash.",
    }
    prefix = "_".join(spec.op_id.split("_")[:2])
    note = proxy_notes.get(prefix)
    return {
        "measurement_target": "pytorch_algorithm_proxy" if note else "pytorch_reference",
        "implementation_note": note,
        "correctness_oracle": "not_compared",
        "tensor_contracts": {
            t.name: {"shape": t.shape, "dtype": t.dtype.value, "role": t.role}
            for t in spec.tensors
        },
    }


def sample_outputs(torch_mod, output):
    """Copy first, central and last logical elements without copying a strided tensor."""
    outputs = (output,) if torch_mod.is_tensor(output) else output
    samples = []
    for tensor in outputs:
        flat_indices = sorted({0, tensor.numel() // 2, tensor.numel() - 1}) if tensor.numel() else []
        values = []
        for flat in flat_indices:
            position = []
            for size in reversed(tensor.shape):
                flat, axis_index = divmod(flat, size)
                position.append(axis_index)
            values.append(tensor[tuple(reversed(position))])
        values = torch_mod.stack(values).cpu() if values else torch_mod.empty(0, dtype=tensor.dtype)
        samples.append((tuple(tensor.shape), str(tensor.dtype), values))
    return samples


def compare_samples(torch_mod, left, right):
    if len(left) != len(right):
        return {"match": False, "reason": "output count changed"}
    summaries = []
    for (shape, dtype, expected), (new_shape, new_dtype, actual) in zip(left, right):
        match = (shape, dtype) == (new_shape, new_dtype)
        if expected.is_floating_point():
            tolerance = 0.02 if dtype == "torch.bfloat16" else (0.002 if dtype == "torch.float16" else 1e-5)
            match = match and torch_mod.allclose(actual, expected, atol=tolerance, rtol=tolerance)
        else:
            tolerance = 0.0
            match = match and torch_mod.equal(actual, expected)
        summaries.append({"shape": shape, "dtype": dtype, "samples": len(expected),
                          "match": match, "atol": tolerance, "rtol": tolerance})
    return {"match": all(row["match"] for row in summaries), "outputs": summaries}


def checkpoint_file(output_json_path, shard_id, spec):
    return Path(output_json_path + ".cases") / f"{shard_id:02d}-{spec.op_id}-{spec.config_id}.json"


def save_checkpoint(path, identity, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps({"run": identity, "record": row}, ensure_ascii=False))
    os.replace(pending, path)


def read_checkpoint(path, identity):
    if path.is_file():
        saved = json.loads(path.read_text())
        if saved["run"] == identity:
            return saved["record"]
    return None
