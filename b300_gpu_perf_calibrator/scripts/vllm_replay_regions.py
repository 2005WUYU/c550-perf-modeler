"""Describe complete device regions verified from clean graph launches."""

from collections import defaultdict
from pathlib import Path

from source_operator_round import read_json


def mrope_key(family, tokens):
    return f"mrope_{family}_{tokens}"


def attention_key(length):
    return f"decode_paged_kv_{length}"


def operation_regions(evidence):
    windows = defaultdict(list)
    mrope = evidence / "vllm-moe-98901-mrope-replay-prices.json.gz"
    if mrope.is_file():
        for window, raw in read_json(mrope)["windows"].items():
            label = Path(window).parent.name.rsplit("-", 1)[-1]
            rank = window.split("_rank", 1)[1].split(".", 1)[0]
            for event in raw["activities"]:
                if event.get("clean_ts") is None:
                    continue
                original = event["variants"]["original"]
                windows[f"{label}/rank{rank}"].append(
                    {
                        "family": event["family"],
                        "key": mrope_key(event["family"], event["tokens"]),
                        "P_us": original["P_us"],
                        "C_us": original["C_us"],
                        "members": [(event["clean_stream"], event["clean_ts"])],
                    }
                )
    attention = evidence / "vllm-decode-paged-98915-plans.json.gz"
    if attention.is_file():
        data = read_json(attention)
        control = evidence / "vllm-decode-paged-98915-lowering.json.gz"
        vector = {r["tiles"][0][2]: r["vector_direct"]["us"] for r in read_json(control)
                  if r.get("vector_direct", {}).get("within_default")} if control.is_file() else {}
        for window, groups in data["windows"].items():
            for group in groups:
                length = group["length"]
                forecast = data["forecasts"][str(length)]
                windows[window].append(
                    {
                        "family": "vllm::unified_attention_with_output",
                        "key": attention_key(length),
                        "P_us": forecast.get("device_body_us"),
                        "C_us": None,
                        "vector_control_us": vector.get(length),
                        "members": [(stream, ts) for stream, ts, us in group["members"]],
                    }
                )
    return windows
