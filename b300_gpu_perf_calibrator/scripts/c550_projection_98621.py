"""Replay a materialized dense projection with shared-weight flattening and explicit MMA operand reuse."""
import argparse
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "build/operator_evidence"
SOURCE = ROOT / "scripts/operator_native_panel.cu"

REUSE = """
            // Keep each accumulator's K fragments in source order. For this K fragment a wave
            // only needs a new A when its output row changes, and a B for each distinct output column.
            constexpr int period = cn / gcd_positive(cn, waves);
            constexpr int kept = fragments < period ? fragments : period;
            #pragma unroll
            for (int kk = 0; kk < TK; kk += 16) {
                if (kk >= panel_depth) break;
                const int subk = kk + (lane / 16) * 4;
                Pair a_reg = {};
                Pair b_reg[kept];
                #pragma unroll
                for (int f = 0; f < fragments; ++f) {
                    const int tile = owner + f * waves;
                    if (needs_mma(tile)) {
                        if (f == 0 || tile / cn != (tile - waves) / cn)
                            a_reg = operand<TK, Xor>(a, (tile / cn) * 16 + lane % 16, subk);
                        if (f < kept)
                            b_reg[f] = operand<TK, Xor>(b, (tile % cn) * 16 + lane % 16, subk);
                        accum[f] = accumulate_bf16<accumulation_mode>(a_reg, b_reg[f % kept], accum[f], rounding_errors[f]);
                    }
                }
            }
"""


def specialize(source):
    marker = "template<int TM, int TN, int TK, int Threads"
    source = source.replace(marker, "constexpr int gcd_positive(int a, int b) { return b ? gcd_positive(b, a % b) : a; }\n\n" + marker)
    source = source.replace("bool MaskEmptyFragments = false>", "bool MaskEmptyFragments = false, bool Reuse = false>")
    start = source.index("            #pragma unroll", source.index("const Word* b = a + rows * TK;"))
    stop = source.index("            if constexpr (PingPong && Stages > 1)", start)
    return (source[:start] + "            const int panel_depth = live_panel_depth<TK, StaticK, MaskEmptyFragments>(trip, k);\n"
            + "            if constexpr (owner_rows > 0) {\n"
            + "                consume_fragment_grid<TK, Xor, row_groups, col_groups, rm, cn,\n"
            + "                                      live_m, live_n, accumulation_mode>(\n"
            + "                    a, b, owner, lane, origin_m, origin_n, m, n, panel_depth, accum, rounding_errors);\n"
            + "            } else if constexpr (Reuse) {\n" + REUSE
            + "\n            } else {\n" + source[start:stop] + "            }\n" + source[stop:])


def native_config(strategy, shape, stage_tiles=None):
    b, m, n, k = shape
    tiles = dict(stage_tiles or strategy["tile_sizes"])
    axes = (("M0_", m), ("N1_", n), ("K2_", k))
    tm, tn, tk = (tiles[prefix + str(extent)] for prefix, extent in axes)
    move = {"ldg_sts": 0, "bsm_direct": 1, "lsu_scalar_vec": 2}[strategy["movement_engine"]]
    if strategy["split_k"] != 1 or strategy["vector_width_bytes"] != 16 or move == 2:
        raise ValueError("This matched replay requires an aligned staged single-split projection")
    return [tm, tn, tk, strategy["block_threads"], strategy["pipeline_stages"], strategy["group_m"],
            int(strategy["swizzle_mode"] == "global_src_xor"), move, 0, b*m, n, k, 0,
            int(strategy["wave_role_mode"] == "pingpong_wave_group"), 0, 0, 0]


def plans():
    isolated = json.loads((EVIDENCE / "projection-98621-isolated-before.json").read_bytes())
    rows = []
    for tag, version in (("user", "after"), ("heldout", "forecast")):
        c = json.loads((EVIDENCE / f"mla-{tag}-manifest.json").read_bytes())["cases"][0]
        b, m = c["inputs"]["x"]["shape"][:2]
        n, k = c["inputs"]["w_o"]["shape"]
        shape = (b, m, n, k)
        report = json.loads((EVIDENCE / f"mla-{tag}-{version}.json").read_bytes())["cases"][0]["report"]
        names = {}
        for label, entry in (("full", report), ("single", isolated[tag+"_rank3"])):
            cfg = native_config(entry["selected"]["strategy"], shape)
            stage = entry["selected"]["stages"][-1]
            assert ceil(b*m/cfg[0])*ceil(n/cfg[1]) == stage["grid_blocks"]
            names[label] = {"config": cfg, "prior_stage_body_us": stage["stage_total_us"] - stage["launch_sync_us"]}
        flat = isolated[tag+"_rank2"]
        flat_cfg = native_config(flat["selected"]["strategy"], (1,b*m,n,k))
        names["flat"] = {"config": flat_cfg, "prior_stage_body_us": flat["device_body_us"]}
        rows.append({"tag": tag, "shape": shape, "programs": names, "precision": c["precision"]})
    return {"created_at":datetime.now(timezone.utc).isoformat(),"cases":rows}


def reselected_plans():
    original = json.loads((EVIDENCE/"projection-98621-plans.json").read_bytes())
    replay = json.loads((EVIDENCE/"projection-98621-replay.json").read_bytes())["results"]
    for case in original["cases"]:
        b,m,n,k = case["shape"]
        previous = [item["config"] for item in case["programs"].values()]
        chosen = {}
        for name in ("full","rank3","rank2"):
            selection = replay[case["tag"]+"_"+name]
            shape = (1,b*m,n,k) if name == "rank2" else case["shape"]
            cfg = native_config(selection["strategy"],shape)
            if cfg not in previous:
                stage = selection["new"]
                chosen[name] = {"config":cfg,"prior_stage_body_us":stage["stage_total_us"]-stage["launch_sync_us"],
                                "reuse_only":True}
                previous.append(cfg)
        case["programs"] = chosen
    return {"created_at":datetime.now(timezone.utc).isoformat(),"cases":original["cases"]}


def capture(plan_file, output):
    import torch
    import c550_native_panel as native
    from c550_source_candidates import quality, trace_pair
    from operator_pmu_control import sample_pmu
    from perf_modeler.c550_harness.operator_trace import extract_invocations
    rows = json.loads(plan_file.read_bytes())["cases"]
    source = Path("projection-panel.cu")
    source.write_text(specialize(SOURCE.read_text()))
    native.SOURCE = source.resolve()
    all_configs = []
    groups = []
    for case in rows:
        group = {}
        for label, item in case["programs"].items():
            for reuse in ((True,) if item.get("reuse_only") else (False, True)):
                cfg = [*item["config"], int(reuse)]
                if cfg not in all_configs:
                    all_configs.append(cfg)
                group[label+("_reuse" if reuse else "_original")] = all_configs.index(cfg)
        groups.append(group)
    lib, compiler = native.compile_library(all_configs)
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    prop = torch.cuda.get_device_properties(0)
    flush = torch.empty(32*1024**2, dtype=torch.uint8, device="cuda")
    def clear_l2():
        flush.fill_(1)
        torch.cuda.synchronize()
    raw = {"captured_at":datetime.now(timezone.utc).isoformat(),"device":prop.name,"uuid":str(prop.uuid),
           "compiler":compiler, "plans_sha256":sha256(plan_file.read_bytes()).hexdigest(),"cases":[]}
    for i,(c,by_name) in enumerate(zip(rows,groups)):
        b,m,n,k = c["shape"]
        g = torch.Generator().manual_seed(98621+i)
        host_x = torch.randn(b,m,k,generator=g).to(torch.bfloat16)
        host_w = torch.randn(n,k,generator=g).to(torch.bfloat16)
        x,w = host_x.cuda(),host_w.cuda()
        flat = x.view(b*m,k)
        out = torch.empty((b*m,n),device="cuda",dtype=torch.bfloat16)
        ref = torch.nn.functional.linear(x,w)
        # CPU FP64 dots on evenly spaced rows and columns keep this serial replay light.
        rids = torch.linspace(0,b*m-1,min(b*m,37)).long()
        cids = torch.linspace(0,n-1,min(n,73)).long()
        oracle = (host_x.view(b*m,k)[rids].double() @ host_w[cids].double().T).bfloat16()
        rid_gpu,cid_gpu = rids.cuda(),cids.cuda()
        ops = {"torch_linear":lambda: torch.nn.functional.linear(x,w), "flat_mm_out":lambda: torch.mm(flat,w.T,out=out)}
        expanded_w,batched_out = w.T.expand(b,k,n),out.view(b,m,n)
        ops["broadcast_bmm_out"] = lambda: torch.bmm(x,expanded_w,out=batched_out)
        def build_call(index):
            launch = native.launcher(lib,index,flat,w,out,torch.cuda.current_stream().cuda_stream)
            def call():
                launch()
                return out
            return call
        for name,index in by_name.items():
            ops[name] = build_call(index)
        checks={}
        # torch.testing.assert_close defaults for bfloat16 when the source supplies no tolerances.
        precision = {"atol": 1e-5, "rtol": 0.016, **c["precision"]}
        for name,op in ops.items():
            out.fill_(float("nan"))
            value = op().view(b*m,n)
            checks[name]={"full_vs_eager":quality(value,ref.view(b*m,n),precision),
                          "stratified_vs_fp64":quality(value[rid_gpu[:,None],cid_gpu].cpu(),oracle,precision)}
        tags, events = trace_pair(ops,9)
        inv = extract_invocations(events,[m for seq in tags.values() for m in seq],include_cpu_stack=True)
        records = {}
        for name,op in ops.items():
            records[name] = {"configuration":all_configs[by_name[name]] if name in by_name else None,
                             "precision":checks[name],"invocations":[inv[t] for t in tags[name]],
                             "pmu":sample_pmu(torch,op,clear_l2,3,metrics=native.COUNTERS)}
        raw["cases"].append({**c,"implementations":records,"fp64_rows":rids.tolist(),"fp64_cols":cids.tolist(),
                             "strides":{"x":list(x.stride()),"w":list(w.stride()),"expanded_w":list(expanded_w.stride())}})
        print(c["tag"],{n:median(sum(e["duration_us"] for e in l) for l in d["invocations"]) for n,d in records.items()},flush=True)
        with gzip.open(output,"wt") as f:json.dump(raw,f,separators=(",",":"))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","reselect","capture"))
    p.add_argument("--plan",type=Path,default=EVIDENCE/"projection-98621-plans.json")
    p.add_argument("--out",type=Path,default=Path("projection-98621-raw.json.gz"))
    a=p.parse_args()
    if a.action=="capture":
        capture(a.plan,a.out)
    else:
        result = plans() if a.action == "plan" else reselected_plans()
        a.plan.write_text(json.dumps(result,indent=2)+"\n")
