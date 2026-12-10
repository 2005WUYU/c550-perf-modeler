"""Compile prospective schedules for inference primitives and capture native/eager device traces."""
import argparse
import gzip
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from c550_diverse_capture import compile_tiles, digest, measure_tile

MAPS = {
    "guidance_blend": "GuidanceBlend",
    "geglu": "GeGlu",
    "channel_dequant": "ChannelDequant",
    "head_join": "HeadJoin",
    "embedding_bias": "EmbeddingBias",
}


def binding(index, case, plan):
    strategy = plan["strategy"]
    tiles = list(dict(strategy["tile_sizes"]).values())
    op = case["op"]
    threads = strategy["block_threads"]
    width = strategy["axis_vector_elements"] or strategy["row_vector_elements"] or strategy["vector_width_bytes"] // 4
    grid = plan["stage_ctas"][-1]
    if any(mode == "materialize_global" for _, mode in strategy["edge_residences"]):
        raise ValueError(f"{op} requires an intermediate device launch for this plan")
    if op in MAPS:
        m, n = case["outputs"][0]["shape"]
        left_width = case["inputs"]["plain"]["shape"][-1] if op == "head_join" else 0
        params = ["InferenceMap::" + MAPS[op], m, n, *tiles[:2], threads, width,
                  int(bool(strategy["row_vector_elements"])), left_width]
        kernel = "inference_map"
    elif op == "route_max" and strategy["reduction_policy"] == "wave_per_row":
        row = plan["stages"][-1]["wave_reduction"]
        shape = case["inputs"]["logits"]["shape"]
        params = [row["rows"], row["columns"], row["rows_per_cta"], row["vector_elements"]]
        layout = row["outer_shape_strides"]
        if any(stride != math.prod(shape[i+1:]) for i, (_, stride) in enumerate(layout)):
            params.extend(value for pair in layout for value in pair)
        kernel = "wave_value_max"
    else:
        m, n = next(iter(case["inputs"].values()))["shape"]
        params = [m, n, tiles[0], tiles[-1], threads, width, int(op == "feature_dot")]
        kernel = "inference_reduce"
    args = ",".join(map(str, params))
    definition = f"""
extern "C" int run_{index}(const void* a, const void* b, const void* c, float* out, mcStream_t stream) {{
    {kernel}<{args}><<<{grid}, {threads}, 0, stream>>>(a, b, c, out);
    return mcGetLastError();
}}
"""
    return definition, {"kernel": kernel, "specialization": params, "grid": grid, "threads": threads,
                        "vector_elements": width, "definition_sha256": hashlib.sha256(definition.encode()).hexdigest()}


def reference64(op, fn, x):
    # FP64 computes each primitive, then rounds at the FP32 tensor boundaries.
    if op == "guidance_blend":
        delta = (x["cond"] - x["base"]).float().double()
        return (x["base"] + (delta * 6.5).float().double()).float()
    if op == "channel_dequant":
        centered = (x["q"].double() - x["zero"]).float().double()
        return (centered * x["scale"]).float()
    return fn(**x).float()


def numerical_edges(op, gpu, run, out):
    if op != "route_max":
        return {}
    import torch
    logits = gpu["logits"]
    saved = logits[:3].clone()
    logits[0].fill_(-float("inf"))
    logits[1, -1] = float("nan")
    logits[2, 0] = float("inf")
    run()
    check = torch.allclose(out[:3], logits[:3].amax(-1), rtol=0, atol=0, equal_nan=True)
    logits[:3].copy_(saved)
    return {"nonfinite_rows_match": check}


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "plans", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = json.loads(args.manifest.read_bytes())
    plans = json.loads(args.plans.read_bytes())
    by_id = {c["case_id"]: c["implementations"] for c in plans["cases"]}
    # The shared source supplies vector access and reduction helpers. Its own
    # launch definitions belong to a separate translation unit.
    Path("diverse_bindings.inc").write_text("")
    lib, evidence, variants = compile_tiles(manifest["cases"], by_id, binding, "operator_inference_tiles.cu",
                                            "inference_bindings.inc", ("-ffp-contract=off",))
    prop = torch.cuda.get_device_properties(0)
    data = {"device": prop.name, "uuid": str(prop.uuid), "torch": torch.__version__,
            "manifest_sha256": digest(args.manifest), "plans_sha256": digest(args.plans),
            "captured_at": datetime.now(timezone.utc).isoformat(), "cases": [], "compiler": {"other_tiles": evidence}}
    with torch.inference_mode():
        flush = torch.empty(32 * 1024**2, device="cuda", dtype=torch.uint8)
        for i, case in enumerate(manifest["cases"]):
            key = case["case_id"]
            row = measure_tile(torch, case, variants[key], lib, flush, 11, manifest["seed"] + i,
                               reference64, numerical_edges)
            row["compiler_key"] = "other_tiles"
            data["cases"].append(row)
            with gzip.open(args.out, "wt") as dest:
                json.dump(data, dest, separators=(",", ":"))
            print(key, flush=True)


if __name__ == "__main__":
    main()
