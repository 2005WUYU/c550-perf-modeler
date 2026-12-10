"""Associate Inductor M-RoPE's two launches by dataflow, same-stream neighbours and grid."""

import argparse
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import json
from pathlib import Path
import re
from statistics import median

ANGLE = "triton_poi_fused_arange_bitwise_and_eq_index_lt_remainder_select_split_where_0"
ROTATE = "triton_poi_fused_1"


def runner_proofs(source_folder):
    ranks = {}
    for path in source_folder.glob("*.py"):
        code = path.read_text()
        if ANGLE + ".run(" not in code or ROTATE + ".run(" not in code:
            continue
        tree = ast.parse(code)
        for run in (
            f
            for c in tree.body
            if isinstance(c, ast.ClassDef) and c.name == "Runner"
            for f in c.body
            if isinstance(f, ast.FunctionDef) and f.name == "call"
        ):
            calls = [
                x
                for x in ast.walk(run)
                if isinstance(x, ast.Call)
                and isinstance(x.func, ast.Attribute)
                and x.func.attr == "run"
                and isinstance(x.func.value, ast.Name)
            ]
            calls.sort(key=lambda x: x.lineno)
            for select, rotate in zip(calls, calls[1:]):
                if (select.func.value.id, rotate.func.value.id) != (ANGLE, ROTATE):
                    continue
                produced = [ast.unparse(a) for a in select.args[2:4]]
                consumed = [ast.unparse(a) for a in rotate.args[1:3]]
                if produced != consumed:
                    continue
                devices = set(
                    map(int, re.findall(r"get_raw_stream\((\d+)\)", ast.unparse(run)))
                )
                if len(devices) != 1:
                    continue
                (rank,) = devices
                ranks[rank] = {
                    "source_file": path.name,
                    "sha256": sha256(path.read_bytes()).hexdigest(),
                    "angle_line": select.lineno,
                    "rotate_line": rotate.lineno,
                    "producer_outputs": produced,
                    "consumer_angle_inputs": consumed,
                }
    if not ranks:
        raise ValueError("No compiled Runner contains the adjacent producer/consumer.")
    return ranks


def configurations(source_folder):
    # JSON and TTIR from the same Triton cache key identify warps and XBLOCK.
    cache = defaultdict(dict)
    for row in json.loads((source_folder.parent / "manifest.json").read_text()):
        p = Path(row["path"])
        if p.stem not in (ANGLE, ROTATE) or p.suffix not in (".json", ".ttir"):
            continue
        cache[(str(p.parent), p.stem)][p.suffix] = source_folder.parent / row["source"]
    result = defaultdict(list)
    for (key, symbol), files in cache.items():
        if files.keys() != {".json", ".ttir"}:
            continue
        meta = json.loads(files[".json"].read_text())
        blocks = set(
            map(
                int,
                re.findall(
                    r"tt.make_range \{end = (\d+) : i32", files[".ttir"].read_text()
                ),
            )
        )
        if len(blocks) == 1:
            result[symbol].append(
                {"cache": key, "XBLOCK": blocks.pop(), "warps": meta["num_warps"]}
            )
    return dict(result)


def main(src, windows, target):
    sources = runner_proofs(src)
    configs = configurations(src)
    for symbol, warps in ((ANGLE, 4), (ROTATE, 8)):
        if not any(
            r["warps"] == warps and r["XBLOCK"] == 1024 for r in configs.get(symbol, [])
        ):
            raise ValueError(f"Missing archived compiled geometry for {symbol}")
    out = {
        "runner_proofs": sources,
        "compiled_launch_options": configs,
        "rule": "Raw event indexes address traceEvents. A paired angle producer writes both angle buffers read by the immediately following Q/K rotation in the compiled Runner. Match consecutive device kernels on the same rank/stream, both block sizes and both grid formulae; use the immediately following cache-write grid for token count and check the same-version lookup/rotation grid formulae against the archived TTIR/warps. Exact archived options can coincide on short tensors. The independent vllm-kv-write-98907 raw device trace confirms one CTA per slot for 13 paired layouts. Locations without the pair stay unassigned.",
        "windows": [],
    }
    for path in sorted(windows.glob("*/dp*rank*.pt.trace.json.gz")):
        rank = int(re.search(r"rank(\d+)\.", path.name)[1])
        if rank not in sources:
            continue
        with gzip.open(path, "rt") as f:
            all_events = json.load(f)["traceEvents"]
        streams = defaultdict(list)
        for idx, event in enumerate(all_events):
            if event.get("cat") == "kernel":
                streams[event["args"].get("stream")].append((idx, event))
        pairs = []
        totals = Counter()
        summary = defaultdict(lambda: [[], []])
        for stream, events in streams.items():
            events.sort(key=lambda p: p[1]["ts"])
            totals.update(e["name"] for _, e in events if e["name"] in (ANGLE, ROTATE))
            for i in range(len(events) - 1):
                ai, a = events[i]
                bi, b = events[i + 1]
                if a["name"] != ANGLE or b["name"] != ROTATE:
                    continue
                aa, bb = a["args"], b["args"]
                if aa["block"] != [256, 1, 1] or bb["block"] != [512, 1, 1]:
                    continue
                next_cache = (
                    i + 2 < len(events)
                    and "reshape_and_cache_flash_kernel" in events[i + 2][1]["name"]
                )
                if not next_cache:
                    continue
                # The cache write uses one CTA per slot; independent same-version
                # slot/write pairs retain this grid and their public input lengths.
                n = events[i + 2][1]["args"]["grid"][0]
                angles = {
                    r["XBLOCK"]
                    for r in configs[ANGLE]
                    if r["warps"] * 64 == aa["block"][0]
                    and (64 * n + r["XBLOCK"] - 1) // r["XBLOCK"] == aa["grid"][0]
                }
                rotations = {
                    r["XBLOCK"]
                    for r in configs[ROTATE]
                    if r["warps"] * 64 == bb["block"][0]
                    and sum(
                        (n * channels + r["XBLOCK"] - 1) // r["XBLOCK"]
                        for channels in (256, 2048)
                    )
                    == bb["grid"][0]
                }
                if not angles or not rotations:
                    continue
                samples = summary[n]
                samples[0].append(a["dur"])
                samples[1].append(b["dur"])
                pairs.append(
                    [
                        ai,
                        bi,
                        n,
                        stream,
                        a["ts"],
                        b["ts"],
                        a["dur"],
                        b["dur"],
                        next_cache,
                        sorted(angles),
                        sorted(rotations),
                    ]
                )
        out["windows"].append(
            {
                "trace": str(path.relative_to(windows)),
                "rank": rank,
                "pair_count": len(pairs),
                "observed_symbols": dict(totals),
                "unpaired_rotation": totals[ROTATE] - len(pairs),
                "rows": [
                    "angle_index",
                    "rotation_index",
                    "grid_derived_tokens",
                    "stream",
                    "angle_ts",
                    "rotation_ts",
                    "angle_us",
                    "rotation_us",
                    "followed_by_cache_write",
                    "angle_XBLOCK_options",
                    "rotation_XBLOCK_options",
                ],
                "pairs": pairs,
                "by_token": {
                    str(n): {
                        "count": len(a),
                        "angle_sum_us": sum(a),
                        "angle_p50_us": median(a),
                        "rotation_sum_us": sum(b),
                        "rotation_p50_us": median(b),
                    }
                    for n, (a, b) in summary.items()
                },
            }
        )
    for win in {w["trace"].split("/")[0] for w in out["windows"]}:
        hosts = [w for w in out["windows"] if w["trace"].split("/")[0] == win]
        if len(hosts) == 2:
            left, right = hosts
            sequence_equal = [r[2] for r in left["pairs"]] == [
                r[2] for r in right["pairs"]
            ]
            for host in hosts:
                host["ordered_token_sequence_agrees_with_other_rank"] = sequence_equal
                host["rotation_XBLOCK_consistent_across_window"] = (
                    sorted(set.intersection(*[set(e[-1]) for e in host["pairs"]]))
                    if host["pairs"]
                    else []
                )
    with gzip.open(target, "wt") as f:
        json.dump(out, f, separators=(",", ":"))
    print(
        [
            (
                w["trace"].split("/")[0],
                w["rank"],
                w["pair_count"],
                w["unpaired_rotation"],
            )
            for w in out["windows"]
        ]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("compiled_sources", type=Path)
    p.add_argument("windows", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    main(args.compiled_sources, args.windows, args.output)
