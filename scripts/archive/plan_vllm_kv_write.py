"""Group captured vLLM KV writes by tensor layout and actual slot vector before scoring."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
from pathlib import Path

from source_operator_round import evaluate_source, predictor_fingerprint
from vllm_kv_contract import request


def digest(value):
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def main(folder):
    layouts, paired, missing = {}, {}, set()
    original_offsets = {}
    counts = Counter()
    for f in sorted(folder.glob("contracts-*.json.gz")):
        with gzip.open(f, "rt") as stream:
            span = json.load(stream)
        selected = {
            key: entry
            for key, entry in span["contracts"].items()
            if entry["schema"].split("(", 1)[0] == "vllm::unified_kv_cache_update"
        }
        if not selected:
            continue
        by_marker = {
            marker: e["values"]
            for e in span.get("attention_lengths", [])
            if e["name"] == "slot_mapping"
            for marker in e["markers"]
        }
        for call in span["calls"]:
            key = call["id"]
            if key not in selected:
                continue
            if key not in layouts:
                op = request(selected[key])
                cache = op["inputs"]["cache"]
                original_offsets[key] = cache["offset_elements"]
                # The worker gives each layer a slice of a much larger arena.
                # Rebase its independent buffer by full pages; K and V still alias
                # the same physical row, with all element strides and field offsets.
                cache["offset_elements"] %= 4096 // 2
                layouts[key] = (digest(op), op)
            layout, op = layouts[key]
            counts[span["phase"]] += 1
            slots = by_marker.get(call["marker"])
            if slots is None:
                missing.add((key, layout))
                continue
            pair = digest((layout, slots))
            if pair not in paired:
                paired[pair] = {
                    "layout": layout,
                    "request": op,
                    "slots": slots,
                    "handles": {},
                }
            h = paired[pair]["handles"]
            h[key] = h.get(key, 0) + 1
    costs = {}
    for layout, req in layouts.values():
        if layout in costs:
            continue
        pred = evaluate_source(**req)
        costs[layout] = {
            "contract": req,
            "P_us": pred["device_body_us"],
            "strategy": pred["selected"]["strategy"],
            "stages": pred["selected"]["stages"],
            "outputs": pred["outputs"],
        }
    cases = []
    for uid, trial in paired.items():
        layout = trial["layout"]
        predicted = costs[layout]
        inputs = predicted["contract"]["inputs"]
        tokens, heads, width = inputs["key"]["shape"]
        cases.append(
            {
                "case_id": uid,
                "tokens": tokens,
                "heads": heads,
                "width": width,
                "slots": trial["slots"],
                "key": inputs["key"],
                "value": inputs["value"],
                "cache": inputs["cache"],
                "strategy": predicted["strategy"],
                "P_us": predicted["P_us"],
                "layout": layout,
                "handles": trial["handles"],
                "slot_source": "运行期 slot_mapping 张量齐全",
            }
        )
    for case in cases:
        if case["tokens"] < 3:
            continue
        control = dict(case)
        page_size = case["cache"]["shape"][2]
        vector = list(case["slots"])
        vector[0] = -1
        vector[-1] = case["cache"]["shape"][0] * page_size - 1
        if len(set(i for i in vector if i >= 0)) != sum(i >= 0 for i in vector):
            continue
        control.update(
            case_id="negative-slot-and-final-page",
            slots=vector,
            handles={},
            slot_source="独立控制：首 token 不写，末 token 写最后一个物理槽位",
        )
        cases.append(control)
        break
    return {
        "created": datetime.now(timezone.utc).isoformat(),
        "model_hash": predictor_fingerprint(),
        "cases": cases,
        "layouts": costs,
        "layout_for_capture": {k: v[0] for k, v in layouts.items()},
        "arena_offset_elements_by_capture": original_offsets,
        "address_basis": "独立重放从各层缓冲起址计，保留4096字节内偏移、完整页容量及所有步幅；不另建整模跨层 arena。",
        "missing_slot_ids": sorted(missing),
        "calls_by_phase": dict(counts),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spans", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = main(args.spans)
    with gzip.open(args.output, "wt") as f:
        json.dump(result, f, separators=(",", ":"))
    print(
        len(result["cases"]),
        "slot/layout pairs",
        len(result["layouts"]),
        "unique layouts",
        Counter(r["strategy"]["dag_id"] for r in result["cases"]),
    )
