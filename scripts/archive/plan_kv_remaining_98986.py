"""Freeze pre-execution C550 plans for remaining unverified vLLM KV cache writes and aten::argmax."""

from pathlib import Path
import gzip
import json

from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.kernel_schema import KernelSpec
from perf_modeler.schemas.profile_schema import HardwareProfile
from plan_indirect_store_round import constrained_price, physical_schedule
from source_operator_round import DEFAULT_PROFILE, ROOT, predictor_fingerprint, timestamp
from vllm_kv_contract import CODE


EVIDENCE = ROOT / "build/operator_evidence"
ROUND = "kv-remaining-98986"


def kv_spec_entry(case_id, tokens, pages, slots, covered_contracts, covered_calls):
    """Build one unverified vLLM KV write contract matching captured strides and layer-relative offset=0."""
    heads, page_size, width = 2, 16, 128
    packed = 2 * width
    inputs = {
        "cache": {
            "shape": [pages, heads, page_size, packed],
            "strides": [page_size * heads * packed, packed, heads * packed, 1],
            "offset_elements": 0,
            "dtype": "bf16",
        },
        "slots": {
            "shape": [tokens],
            "strides": [1],
            "offset_elements": 0,
            "dtype": "int64",
            "sample_indices": list(slots),
        },
        "key": {
            "shape": [tokens, heads, width],
            "strides": [heads * width, width, 1],
            "offset_elements": 0,
            "dtype": "bf16",
        },
        "value": {
            "shape": [tokens, heads, width],
            "strides": [2560, width, 1],
            "offset_elements": 2304,
            "dtype": "bf16",
        },
    }
    return {
        "case_id": case_id,
        "covered_contracts": covered_contracts,
        "covered_calls": covered_calls,
        "slots": list(slots),
        "contract": {
            "code": CODE,
            "inputs": inputs,
            "outputs": inputs["cache"],
            "precision": {"atol": 0, "rtol": 0},
        },
    }


def plan_kv_case(item, profile):
    """Evaluate selected schedule plus constrained control geometries for one KV layout."""
    contract = item["contract"]
    model = evaluate_source(**contract, profile=profile, include_kernel_spec=True)
    selected = model["selected"]["strategy"]
    tile = physical_schedule(selected)
    spec = KernelSpec.from_dict(model["kernel_spec"])
    dag = next(d for d in spec.candidate_dags if d.dag_id == selected["dag_id"])
    configs = {"chosen": {"geometry": tile, "predicted_us": model["device_body_us"]}}
    controls = (
        ("wide_rows", (max(dag.axes[0].tile_candidates), *tile[1:])),
        ("one_row", (1, *tile[1:])),
        ("narrow_vectors", (*tile[:4], 4)),
    )
    for name, geometry in controls:
        if tuple(geometry) in {tuple(v["geometry"]) for v in configs.values()}:
            continue
        configs[name] = {
            "geometry": geometry,
            "predicted_us": constrained_price(spec, dag, geometry, profile),
        }
    return {
        "case_id": item["case_id"],
        "new_shape": False,
        "covered_contracts": item["covered_contracts"],
        "covered_calls": item["covered_calls"],
        "slots": item["slots"],
        "contract": contract,
        "model": model,
        "configs": configs,
    }


def plan_argmax_case(case_id, batch_size, covered_contracts, covered_calls, profile):
    """Evaluate split-R deterministic argmax plan for one remaining batch shape."""
    code = "def operator(x0):\n    return x0.argmax(-1)\n"
    inputs = {"x0": {"shape": [batch_size, 151936], "dtype": "bf16"}}
    outputs = {"shape": [batch_size], "dtype": "int64"}
    model = evaluate_source(
        code=code,
        inputs=inputs,
        outputs=outputs,
        precision={},
        profile=profile,
        include_kernel_spec=True,
    )
    return {
        "case_id": case_id,
        "domain": "llm_inference",
        "op": "aten::argmax",
        "category": "split_reduce",
        "covered_contracts": covered_contracts,
        "covered_calls": covered_calls,
        "code": code,
        "inputs": inputs,
        "outputs": outputs,
        "precision": {},
        "predicted_us": model["device_body_us"],
        "selected_dag": (model.get("selected") or {}).get("dag"),
        "strategy": (model.get("selected") or {}).get("strategy") or {},
    }


def main():
    profile = HardwareProfile.load_json(str(DEFAULT_PROFILE))
    kv_items = [
        kv_spec_entry("kv_rem_t2", 2, 38839, [17, 529], 96, 4224),
        kv_spec_entry("kv_rem_t4", 4, 38310, [17, 529, 1041, 1553], 96, 4368),
        kv_spec_entry("kv_rem_t57", 57, 38839, list(range(256, 313)), 96, 96),
        kv_spec_entry("kv_rem_t75", 75, 38839, list(range(512, 587)), 96, 96),
    ]
    kv_cases = [plan_kv_case(item, profile) for item in kv_items]
    argmax_cases = [
        plan_argmax_case("llm_argmax_vocab_b2", 2, 2, 92, profile),
        plan_argmax_case("llm_argmax_vocab_b3", 3, 1, 2, profile),
    ]
    payload = {
        "created": timestamp(),
        "round": ROUND,
        "model_sha256": predictor_fingerprint(),
        "kv_cases": kv_cases,
        "argmax_cases": argmax_cases,
    }
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    dest = EVIDENCE / f"{ROUND}-plans.json.gz"
    with gzip.open(dest, "wt", encoding="utf8") as stream:
        json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
    print("WROTE", dest)
    for case in kv_cases:
        print("KV:", case["case_id"], "chosen=", case["configs"]["chosen"])
    for case in argmax_cases:
        print(
            "ARGMAX:",
            case["case_id"],
            "pred=",
            case["predicted_us"],
            "split_k=",
            case["strategy"].get("split_k"),
            "policy=",
            case["strategy"].get("reduction_policy"),
        )


if __name__ == "__main__":
    main()
