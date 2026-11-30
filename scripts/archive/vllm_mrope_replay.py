"""Price matched M-RoPE GPU activities by original trace index and rank."""

import argparse
import gzip
import json
from pathlib import Path


def read(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        return json.load(stream)


def price_rows(round_data):
    return {
        (r["family"], r["tokens"]): r
        for r in round_data["contract_comparison"]
        if r["positions"] == "text" and r["numeric_ok"]
    }


def window_identity(window):
    directory = Path(window["trace"]).parts[0]
    return directory.rsplit("-", 1)[-1], window["rank"]


def paired_clean_activities(marked, clean):
    """The two recordings share steps but have independent clocks and event indexes."""
    if clean is None:
        return {}
    def streams(window):
        grouped = {}
        for pair in window["pairs"]:
            grouped.setdefault(pair[3], []).append(pair)
        return {s: sorted(ps, key=lambda p: p[4]) for s, ps in grouped.items()}

    clean_streams = streams(clean)
    matched = {}
    for stream, annotated in streams(marked).items():
        native = clean_streams.get(stream, [])
        # Token count, both valid XBLOCK sets, and order must agree over this
        # entire stream. Repeated one-token layers alone are not unique keys.
        def sequence(pairs):
            return [(p[2], p[9], p[10]) for p in pairs]

        if sequence(annotated) != sequence(native):
            continue
        for m, n in zip(annotated, native, strict=True):
            for j in (0, 1):
                matched[m[j]] = {
                    "clean_raw_index": n[j],
                    "clean_stream": n[3],
                    "clean_ts": n[4 + j],
                    "clean_N_us": n[6 + j],
                }
    return matched


def generate(links, clean_links, first, revised):
    plans = {"original": price_rows(first), "activity_revision": price_rows(revised)}
    clean_windows = {window_identity(w): w for w in clean_links["windows"]}
    windows = {}
    for window in links["windows"]:
        clean = clean_windows.get(window_identity(window))
        matched = paired_clean_activities(window, clean)
        rows = []
        for pair in window["pairs"]:
            angle, rotate, tokens, stream, at, rt, ad, rd, _cache, ag, rg = pair
            for index, ts, us, family, blocks in (
                (angle, at, ad, "select_angles", ag),
                (rotate, rt, rd, "rotate_key_query", rg),
            ):
                variants = {}
                for version, projection in plans.items():
                    trial = projection.get((family, tokens))
                    if trial is None:
                        continue
                    variants[version] = {
                        "P_us": trial["P_us"],
                        "C_us": trial["C_us"],
                        "P_stream_us": trial["P_stream_us"],
                        "control_us": trial["one_pass_control_us"],
                        "standalone_N_us": trial["N_us"],
                        "selected_launches": trial["materialized_launches"],
                    }
                rows.append(
                    {
                        "raw_index": index,
                        "ts": ts,
                        "stream": stream,
                        "N_us": us,
                        "family": family,
                        "tokens": tokens,
                        "native_XBLOCK_options": blocks,
                        "variants": variants,
                        **matched.get(index, {}),
                    }
                )
        windows[window["trace"]] = {
            "rank": window["rank"],
            "clean_trace": clean["trace"] if clean else None,
            "bound_clean_activities": len(matched),
            "unbound_marked_activities": len(rows) - len(matched),
            "unbound_clean_pair_activities": 2 * clean["pair_count"] - len(matched) if clean else None,
            "clean_unmatched_same_name_rotation": clean["unpaired_rotation"] if clean else None,
            "activities": sorted(rows, key=lambda r: r["raw_index"]),
            "unmatched_same_name_rotation": window["unpaired_rotation"],
        }
    return {
        "schema": "vllm_mrope_event_prices_v2",
        "rounds": {
            "original": first["round_id"],
            "activity_revision": revised["round_id"],
        },
        "units": "us",
        "identity": "windows are keyed by marked-kineto/windows relative paths; clean_trace is relative to native-kineto/windows. raw_index/ts/N_us are from the marked recording; clean_raw_index/clean_ts/clean_N_us are from its matching default-worker recording. Each rank and stream has the same complete ordered series of token count and both launches' grid/block geometry. Source producer/consumer and neighboring cache write are checked independently in both recordings.",
        "fields": {
            "N_us": "标记窗口中该 rank 本次活动的实际时长",
            "clean_N_us": "默认 Worker 原生窗口这次活动的时长，clean_ts 是同一默认窗口中的时间戳",
            "P_us": "同输入契约硬件模型给出的独立设备活动累计",
            "P_stream_us": "包含独立发射的同流总预算",
            "C_us": "可逐位/容差比对且确实照所选策略实做的独立设备活动之和；旋转为空",
            "control_us": "另写的单遍机制探针，未被选中",
            "standalone_N_us": "同卡对照所用的原生源码和 rank0 XBLOCK；rank1旋转原始实测请取 N_us",
        },
        "scope": "C 取 .112 GPU2 同版本离线11次交替 Kineto 设备活动合计中位数，使用合成文本同坐标/随机 BF16 输入。角度表有5次独立发射，图内单个原生节点替换为其设备时间累计，不含这些发射的额外主机间隙。旋转只提供替代机制实测。窗口以外的负载、重叠和端到端时延另计。",
        "windows": windows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_links", type=Path)
    parser.add_argument("clean_trace_links", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("revision", type=Path)
    parser.add_argument("destination", type=Path)
    a = parser.parse_args()
    result = generate(read(a.trace_links), read(a.clean_trace_links), read(a.original), read(a.revision))
    with gzip.open(a.destination, "wt") as stream:
        json.dump(result, stream, separators=(",", ":"), ensure_ascii=False)
    print(
        len(result["windows"]),
        sum(len(w["activities"]) for w in result["windows"].values()),
        "mapped activities",
    )
