"""Price unique vLLM contract inputs once per sweep. The worker receives no measured durations."""

from copy import deepcopy
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
from functools import lru_cache
from pathlib import Path

from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.profile_schema import HardwareProfile
from scripts.vllm_host_transfer import observed_host_kind


_SCHEMA_ARG_SYNONYMS = {
    "topk_weights": "weights",
    "topk_indices": "ids",
    "token_expert_indices": "indices",
    "gating_output": "logits",
    "is_padding": "padding",
    "input": "x",
    "self": "x0",
    "result": "out",
    "output": "out",
}
_TORCH_DTYPE_NAMES = {
    "torch.bfloat16": "bf16",
    "torch.float16": "fp16",
    "torch.float32": "fp32",
    "torch.float64": "fp64",
    "torch.int32": "int32",
    "torch.int64": "int64",
    "torch.bool": "bool",
}


def _tensor_span(arg):
    shape = arg.get("shape") or ()
    stride = arg.get("stride") or ()
    offset = int(arg.get("offset", 0) or 0)
    if not shape or len(shape) != len(stride):
        return offset, offset + 1
    end = offset + 1 + sum((max(1, s) - 1) * d for s, d in zip(shape, stride))
    return offset, end


def _attach_disjoint_aliases(contract, raw):
    schema = raw.get("schema") or ""
    args = raw.get("args") or ()
    sig_head = schema.rsplit(" -> ", 1)[0]
    if "(" not in sig_head or ")" not in sig_head or not isinstance(args, list):
        return contract
    params_part = sig_head.split("(", 1)[1].rsplit(")", 1)[0]
    param_names = []
    for piece in params_part.split(","):
        piece = piece.strip()
        if not piece or piece == "*":
            continue
        name = piece.split("=")[0].strip().split()[-1]
        param_names.append(name)

    inputs = contract.get("inputs") or {}
    matched = []
    for idx, arg in enumerate(args):
        if idx >= len(param_names) or not isinstance(arg, dict) or arg.get("alias") is None:
            continue
        pname = param_names[idx]
        target = pname if pname in inputs else _SCHEMA_ARG_SYNONYMS.get(pname)
        if not target or target not in inputs:
            continue
        in_spec = inputs[target]
        if list(arg.get("shape") or ()) != list(in_spec.get("shape") or ()):
            continue
        if _TORCH_DTYPE_NAMES.get(arg.get("dtype")) != in_spec.get("dtype"):
            continue
        matched.append((target, arg))

    if len(matched) < 2:
        return contract

    # Group tensor arguments sharing an allocator alias into non-overlapping interval components.
    intervals = {t: (a["alias"], *_tensor_span(a)) for t, a in matched}
    group_id = {}
    next_id = 0
    for target, (base_alias, lo, hi) in intervals.items():
        assigned = None
        for other, o_id in group_id.items():
            o_alias, o_lo, o_hi = intervals[other]
            if o_alias == base_alias and not (hi <= o_lo or o_hi <= lo):
                assigned = o_id
                break
        if assigned is None:
            assigned = next_id
            next_id += 1
        group_id[target] = assigned

    updated = deepcopy(contract)
    for target, gid in group_id.items():
        updated["inputs"][target]["alias"] = gid
    return updated


def program_for(store, key):
    forecast = store._full_forecasts.get(key, {})
    contract = forecast.get("contract") or store._service_cases.get(key, {}).get("contract") or {}
    raw = store._raw_captures.get(key, (None, {}))[1] or contract
    if {"code", "inputs", "outputs", "precision"} <= contract.keys():
        if raw and len(contract.get("outputs") or ()) > 1 and isinstance(contract.get("inputs"), dict):
            contract = _attach_disjoint_aliases(contract, raw)
        return {"kind": "source", "contract": contract}
    return {
        "kind": "dispatcher",
        "raw": raw,
        "host_memory": observed_host_kind(store.contracts[key]["native_kernels"]),
    }


def content_key(program):
    return sha256(json.dumps(program, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@lru_cache(1)
def hardware(path):
    return HardwareProfile.load_json(path)


def price_program(task):
    key, program, path = task
    profile = hardware(path)
    if program["kind"] == "source":
        result = evaluate_source(**program["contract"], profile=profile, include_kernel_spec=True)
    else:
        from scripts.vllm_recovered_contracts import price_recovered

        result = price_recovered(program["raw"], profile, program["host_memory"])
    if result is None:
        return key, {
            "status": "unmodeled",
            "reason": "No captured source or supported dispatcher contract",
        }
    fields = (
        "device_body_us",
        "optimal_us",
        "selected",
        "kernel_spec",
        "prediction_status",
        "body_scope",
        "candidate_graphs",
        "matrix_arithmetic_candidates",
        "search",
        "validation_tolerances",
        "numerical_admission",
        "roundoff_contract",
        "precision_evidence",
        "endpoint_domain_source",
        "routed_experts",
        "submission",
        "contract",
    )
    return key, {k: result[k] for k in fields if k in result}


def run_one(task):
    key = task[0]
    try:
        return price_program(task)
    except (ValueError, TypeError, KeyError, NotImplementedError, SyntaxError, AttributeError) as exc:
        return key, {"status": "unmodeled", "reason": f"{type(exc).__name__}: {exc}"}


def compute(store, profile, workers, output_dir, partition="all"):
    from concurrent.futures import ProcessPoolExecutor, as_completed

    inputs, programs = {}, {}
    attention, matrices, masked_writes = set(), set(), set()
    for cid in store.gpu_contract_ids:
        program = program_for(store, cid)
        key = content_key(program)
        programs[key] = program
        inputs[cid] = key
        forecast = store._full_forecasts.get(cid, {})
        tags = (forecast.get("kernel_spec") or {}).get("tags", {})
        if tags.get("paged_kv") or store.contracts[cid]["op"] == "vllm::unified_attention_with_output":
            attention.add(key)
        ks = forecast.get("kernel_spec") or {}
        if any(dag["dag_id"] == "masked_indexed_writes" for dag in ks.get("candidate_dags", ())):
            masked_writes.add(key)
        code = (program.get("contract") or {}).get("code", "")
        if any(
            st["kind"] == "mma_loop" for dag in ks.get("candidate_dags", ()) for st in dag["stages"]
        ) or any(token in code for token in ("linear(", "matmul(", "mm(", " @ ")):
            matrices.add(key)
    subsets = {
        "attention": attention,
        "other": set(programs) - attention,
        "matrix": matrices - attention,
        "masked_writes": masked_writes - matrices - attention,
        "remaining": set(programs) - attention - matrices - masked_writes,
    }
    if partition != "all":
        programs = {k: v for k, v in programs.items() if k in subsets[partition]}
    output_dir.mkdir(parents=True, exist_ok=True)
    from scripts.source_operator_round import predictor_fingerprint

    receipt = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "model_sha256": predictor_fingerprint(),
        "profile_sha256": sha256(Path(profile).read_bytes()).hexdigest(),
        "scope": partition,
    }
    (output_dir / "bindings.json").write_text(json.dumps(inputs))
    print(len(inputs), "contracts", len(programs), "distinct inputs", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        pending = [pool.submit(run_one, (k, v, str(profile))) for k, v in programs.items()]
        for i, future in enumerate(as_completed(pending), 1):
            k, v = future.result()
            with gzip.open(output_dir / (k + ".json.gz"), "wt", compresslevel=2) as f:
                json.dump(v, f, separators=(",", ":"))
            if i % 50 == 0 or i == len(pending):
                print(i, "/", len(pending), flush=True)
    receipt.update(
        completed_at=datetime.now(timezone.utc).isoformat(),
        distinct_programs=len(programs),
        ending_model_sha256=predictor_fingerprint(),
        ending_profile_sha256=sha256(Path(profile).read_bytes()).hexdigest(),
    )
    (output_dir / ("receipt-" + partition + ".json")).write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    import sys
    from perf_modeler.vllm_audit_view import AUDIT_STORE

    AUDIT_STORE.ensure_loaded()
    from argparse import ArgumentParser

    args = ArgumentParser(description=__doc__)
    args.add_argument("workers", type=int)
    args.add_argument("directory", type=Path)
    args.add_argument(
        "--partition", choices=("all", "attention", "other", "matrix", "masked_writes", "remaining"),
        default="all",
    )
    opts = args.parse_args()
    compute(
        AUDIT_STORE,
        Path("profiles/c550_operator_profile.json"),
        opts.workers,
        opts.directory,
        opts.partition,
    )
