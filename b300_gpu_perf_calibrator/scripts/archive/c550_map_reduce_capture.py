"""Realize a signed FP32 source arithmetic DAG with the solver's wave/CTA ownership."""
import argparse
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path

from c550_diverse_capture import compile_tiles, digest, measure_tile


def row_program(plan):
    return next(st["wave_reduction"] for st in reversed(plan["stages"])
                if st.get("wave_reduction") and st["wave_reduction"].get("map_program"))


def binding(index, case, plan):
    row = row_program(plan)
    mapped = row["map_program"]
    ops = {"sub":"-", "add":"+", "mul":"*"}
    statements = [f"const float {op['result']} = {op['arguments'][0]} {ops[op['op']]} {op['arguments'][1]};"
                  for op in mapped["instructions"]]
    names = list(case["inputs"])
    pointers = [f"in{names.index(op['name'])}" for op in mapped['inputs']]
    if len(pointers) > 3 or any(edge[1].startswith('smem') for edge in plan['strategy']['edge_residences']):
        raise ValueError("This profiling ABI carries three pointers and has no shared-storage map intermediate")
    pointers.extend(["nullptr"]*(3-len(pointers)))
    offsets = []
    for slot, operand in enumerate(mapped["inputs"]):
        terms = [str(operand["offset_elements"])]
        inner = 1
        for size, stride in reversed(list(zip(mapped["outer_shape"], operand["outer_strides"]))):
            if stride:
                terms.append(f"((row/{inner})%{size})*{stride}")
            inner *= size
        offsets.append(f"if (slot == {slot}) return {'+'.join(terms)};")
    name = f"Program{index}"
    t = plan["strategy"]["block_threads"]
    cfg = (mapped['rows'],mapped['columns'],row['rows_per_cta'],row.get('panel_elements',mapped['columns']),
           t,row.get('row_groups',t//64),row['vector_elements'],int(mapped['primitive']=='mean'))
    params = ",".join(map(str,cfg))
    definition = f"""
struct {name} {{
    static constexpr int inputs = {len(mapped['inputs'])};
    __device__ static float apply(float input0, float input1, float input2) {{
        {' '.join(statements)}
        return {mapped['output']};
    }}
    __device__ static int offset(int slot, int row) {{
        {' '.join(offsets)} return 0;
    }}
}};
extern "C" int run_{index}(const float* in0,const float* in1,const float* in2,float* out,mcStream_t stream) {{
    mapped_row_reduce<{name},{params}><<<{row['grid_blocks']},{t},0,stream>>>({','.join(pointers)},out);
    return mcGetLastError();
}}
"""
    return definition, {"kernel":"mapped_row_reduce","specialization":list(cfg),"grid":row["grid_blocks"],
                        "threads":t,"map_program":mapped, "vector_elements":row["vector_elements"]}


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","plans","out"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest, plans = [json.loads(p.read_bytes()) for p in (args.manifest,args.plans)]
    by_id = {row["case_id"]:row["implementations"] for row in plans["cases"]}
    library, compiler, variants = compile_tiles(manifest["cases"],by_id,binding,"operator_map_reduce.cu",
                                                "map_reduce_bindings.inc",("-ffp-contract=off",))
    device = torch.cuda.get_device_properties(0)
    raw = {"device":device.name,"uuid":str(device.uuid),"torch":torch.__version__,"compiler":{"other_tiles":compiler},
           "manifest_sha256":digest(args.manifest),"plans_sha256":digest(args.plans),
           "captured_at":datetime.now(timezone.utc).isoformat(),"cases":[]}
    with torch.inference_mode():
        flush = torch.empty(32*1024**2,device="cuda",dtype=torch.uint8)
        for i,case in enumerate(manifest["cases"]):
            row = measure_tile(torch,case,variants[case["case_id"]],library,flush,11,manifest["seed"]+i)
            row["compiler_key"] = "other_tiles"
            raw["cases"].append(row)
            with gzip.open(args.out,"wt") as f:
                json.dump(raw,f,separators=(",",":"))
            print(row["case_id"],flush=True)


if __name__ == "__main__":
    main()
