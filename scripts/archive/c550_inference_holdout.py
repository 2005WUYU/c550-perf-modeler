"""Replay prepriced single-operator schedules using native MACA and paired Kineto/MCPTI."""
import argparse
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path

from c550_diverse_capture import compile_tiles, digest, measure_tile
from c550_map_reduce_capture import binding as distance_binding
from c550_pointwise_capture import binding as pointwise_binding


def peak_binding(index, case, plan):
    m, n = case["inputs"]["x"]["shape"]
    strategy = plan["strategy"]
    rows, _, panel = [size for _, size in strategy["tile_sizes"]]
    threads = strategy["block_threads"]
    grid = plan["stage_ctas"][-1]
    body = f"""
extern "C" int run_{index}(const float* x,const float*,const float*,float* out,mcStream_t stream) {{
    frame_peak<{m},{n},{rows},{panel},{threads}><<<{grid},{threads},0,stream>>>(x,out);
    return mcGetLastError();
}}
"""
    return body, {"grid": grid, "rows_per_cta": rows, "panel": panel, "threads": threads,
                  "kernel": "frame_peak", "reduction": "wave shuffle; inter-wave shared partials if needed"}


GENERATORS = {
    "squared_distance": (distance_binding, "operator_map_reduce.cu", "map_reduce_bindings.inc",
                         "按预测的 CTA、行归属、向量宽度和波内归约生成。编译器可复用重复出现的表达式。"),
    "gated_mix": (pointwise_binding, "operator_pointwise_tiles.cu", "pointwise_bindings.inc",
                  "原生 MACA 按所选二维分块、线程数和向量宽度从 PyTorch 表达式生成。"),
    "frame_peak": (peak_binding, "operator_frame_peak.cu", "peak_bindings.inc",
                   "按所选行块、列面板、CTA 和 wave shuffle 实作。向量化、重复读与跨波合并另由实作决定。"),
}


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plans, output = args.plans.resolve(), args.output.resolve()
    with gzip.open(plans, "rt") as stream:
        forecasts = json.load(stream)["forecasts"]
    torch.set_num_threads(1)
    device = torch.cuda.get_device_properties(0)
    results = {"device": device.name, "uuid": str(device.uuid), "torch": torch.__version__,
               "forecast_sha256": digest(plans), "started": datetime.now(timezone.utc).isoformat(),
               "compiler": {}, "cases": {}}
    root = Path.cwd()
    with torch.inference_mode():
        flush = torch.empty(32 * 1024**2, device="cuda", dtype=torch.uint8)
        for name, (binding, source, include, scope) in GENERATORS.items():
            build = root / name
            build.mkdir(exist_ok=True)
            os.chdir(build)
            Path("diverse_bindings.inc").touch()
            cases, selections = [], {}
            for key, item in forecasts.items():
                if item["name"] != name:
                    continue
                contract = item["contract"]
                cases.append(dict(contract, case_id=key, op=name, outputs=[contract["outputs"]]))
                plan = item["report"]["selected"]
                selections[key] = {"candidate": dict(plan, stage_ctas=[s["grid_blocks"] for s in plan["stages"]])}
            library, compiler, variants = compile_tiles(cases, selections, binding, source, include,
                                                        ("-ffp-contract=off",))
            results["compiler"][name] = compiler
            for case in cases:
                key = case["case_id"]
                trial = measure_tile(torch, case, variants[key], library, flush, 11, 2990 + len(results["cases"]))
                results["cases"][key] = {**trial["implementations"], "input_strides": trial["input_strides"],
                                         "lowering": {"scope": scope}}
                with gzip.open(output, "wt") as stream:
                    json.dump(results, stream, separators=(",", ":"))
                print(key, flush=True)


if __name__ == "__main__":
    main()
