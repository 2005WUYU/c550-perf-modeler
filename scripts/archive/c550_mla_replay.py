"""Measure repeatedly replayed MLA graphs on the same stream, outside Python stage markers."""

import argparse
from functools import partial
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import torch
from operator_mla_kernels import residual_mla_softcap
from c550_mla_capture import functions, make_inputs, softcap_table, compare, head_dimensions


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    case = manifest["cases"][0]
    inputs = make_inputs(case, manifest["seed"] + 1, True)
    heads, nope, rope, _ = head_dimensions(case["code"])
    table = softcap_table(nope + rope)
    gstream = torch.cuda.Stream()
    source = case["code"]
    ns = {}
    exec(compile(source, "user-mla", "exec"), ns)
    eager = ns[case["op"]]
    oracle = eager(**inputs)
    dense_inputs = make_inputs(case, manifest["seed"], False)
    dense_oracle = eager(**dense_inputs)
    rows = {}
    for name in args.names:
        if name in ("public", "public_rms"):
            fn = partial(residual_mla_softcap, heads=heads, fused_norm=(name == "public_rms"))
        else:
            fn = eager if name == "eager" else functions(source, name, table)
        dense = make_inputs(case, manifest["seed"], False)
        dense_check = compare(fn(**dense), eager(**dense))
        del dense
        with torch.cuda.stream(gstream):
            gstream.wait_stream(torch.cuda.default_stream())
            for _ in range(3):
                fn(**inputs)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=gstream):
            out = fn(**inputs)
        graph.replay()
        checks = compare(out, oracle)
        dense_checks = compare(fn(**dense_inputs), dense_oracle)
        for _ in range(5):
            graph.replay()
        samples = []
        for _ in range(9):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(16):
                graph.replay()
            end.record()
            end.synchronize()
            samples.append(1000 * start.elapsed_time(end) / 16)
        rows[name] = dict(
            samples_us=samples, median_us=median(samples), numerics=checks, dense_bias_numerics=dense_check
        )
        del graph, out
    data = dict(
        captured_at=datetime.now(timezone.utc).isoformat(),
        device_uuid=str(torch.cuda.get_device_properties(0).uuid),
        mask="causal",
        scope="same-stream graph replay, warm buffers; 9 event windows of 16 invocations",
        results=rows,
    )
    args.output.write_text(json.dumps(data, indent=2))
    print({k: round(v["median_us"], 3) for k, v in rows.items()})


if __name__ == "__main__":
    main()
