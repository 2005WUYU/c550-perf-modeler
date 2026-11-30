"""Bind packed-cache write replays to the child dispatcher calls that made those writes."""

from collections import defaultdict
import ast
from functools import lru_cache
from gzip import open as gzopen
import json
import tarfile


@lru_cache(maxsize=64)
def _body(code, full_length_sources):
    # The later dispatcher adapter trims padded K/V to len(slots). A [:N]
    # slice on an input with exactly N rows has the same values and layout.
    identity_slices = {ast.dump(ast.parse(f"{name} = {name}[:slots.shape[0]]").body[0])
                       for name in full_length_sources}
    return tuple(ast.dump(node) for node in ast.parse(code).body[0].body
                 if ast.dump(node) not in identity_slices)


def _source_schedule(strategy):
    # These are the template arguments instantiated by vllm_slot_write.cu.
    tiles = dict(strategy["tile_sizes"])
    if strategy["dag_id"] == "masked_indexed_writes":
        return (*(tiles[name] for name in ("rows", "heads", "columns")),
                strategy["block_threads"], strategy["vector_width_bytes"])
    return None


def kv_write_verification(evidence_dir, round_dir):
    """An ID may have multiple observed slot vectors and hence several paired results."""
    inputs = evidence_dir / "vllm-kv-write-98907-plans.json.gz"
    child_prices = evidence_dir / "vllm-moe-98901-cache-child-forecasts.json.gz"
    observations = evidence_dir / "vllm-moe-98901-expert-capture.tar.gz"
    comparison_path = round_dir / "vllm-kv-write-98907.json"
    if not all(path.is_file() for path in (inputs, child_prices, observations, comparison_path)):
        return {}
    with gzopen(inputs, "rt") as stream:
        plans = json.load(stream)
    with gzopen(child_prices, "rt") as stream:
        children = json.load(stream)
    measured = {c["case_id"]: c for c in json.loads(comparison_path.read_bytes())["contract_comparison"]}
    trials = {(parent, tuple(case["slots"])): case for case in plans["cases"] for parent in case["handles"]}
    result = defaultdict(dict)
    with tarfile.open(observations) as archive:
        for member in archive:
            if not member.name.startswith("inner-context/") or not member.name.endswith(".json.gz"):
                continue
            with gzopen(archive.extractfile(member), "rt") as stream:
                span = json.load(stream)
            calls = {call["marker"]: call for call in span.get("calls", ())}
            slots = {marker: tuple(row["values"]) for row in span.get("attention_lengths", ())
                     if row["name"] == "slot_mapping" for marker in row["markers"]}
            for call in calls.values():
                child = children["forecasts"].get(call["id"])
                parent_marker = call.get("parent")
                if child is None or parent_marker not in slots:
                    continue
                parent = calls[parent_marker]["id"]
                trial = trials.get((parent, slots[parent_marker]))
                if trial is None or trial["case_id"] not in measured:
                    continue
                # The standalone allocator moved the arena base by whole pages.
                # Check the original storage offset as well as every rebased input field.
                contract = child["contract"]
                raw_cache = contract["inputs"]["cache"]
                if raw_cache["offset_elements"] != plans["arena_offset_elements_by_capture"][parent]:
                    continue
                rebased = {**raw_cache, "offset_elements": raw_cache["offset_elements"] % 2048}
                reference = plans["layouts"][trial["layout"]]["contract"]
                args = {**contract["inputs"], "cache": rebased}
                full = tuple(name for name in ("key", "value")
                             if args[name]["shape"][0] == args["slots"]["shape"][0])
                if (args != reference["inputs"] or contract["outputs"] != raw_cache or
                        rebased != reference["outputs"] or contract["precision"] != reference["precision"] or
                        _body(contract["code"], full) != _body(reference["code"], full)):
                    continue
                cid = trial["case_id"]
                comparison = measured[cid]
                child_plan = children["plans"][child["kernel_spec_id"]]["selected"]["strategy"]
                same = _source_schedule(trial["strategy"]) == _source_schedule(child_plan)
                matches = result[call["id"]]
                if cid not in matches:
                    matches[cid] = {key: comparison[key] for key in ("case_id", "P_us", "N_us", "C_us", "correct")}
                    matches[cid].update(slots=trial["slots"], same_schedule=same, matched_calls=0)
                matches[cid]["matched_calls"] += 1
    basis = ("同场父子 marker、完整输入输出契约、缓存原始偏移和实际 slot 向量，"
             "独立对照的 K/V 输入为重新生成的相同数据。")
    return {cid: {"cases": list(rows.values()), "matched_calls": sum(r["matched_calls"] for r in rows.values()),
                  "basis": basis} for cid, rows in result.items()}
