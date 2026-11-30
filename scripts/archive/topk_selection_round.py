"""Prospective top-k contracts, selected geometry and raw C550 measurements."""
import argparse
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
from pathlib import Path


def forecast(round_number):
    from perf_modeler.operator_entry import evaluate_source
    probes = [
        ("router_scores", [31, 59], 1, 5, "bf16", True, True),
        ("per_channel_min", [7, 83, 3], 1, 4, "fp32", False, True),
        ("ann_rerank", [79, 129], 1, 9, "fp32", True, False),
        ("greedy_first", [8, 577], 1, 1, "bf16", False, True),
        ("retrieval_chunk", [13, 257], 1, 16, "bf16", True, True),
    ]
    if round_number == 98808:
        probes = [
            ("rerank_short", [43, 73], 1, 6, "bf16", True, False),
            ("headwise_min", [9, 71, 5], 1, 7, "fp32", False, True),
            ("router_flat", [61, 149], 1, 11, "fp32", True, True),
            ("greedy_vocab_slice", [11, 487], 1, 1, "bf16", True, True),
            ("late_interaction", [17, 281], 1, 12, "bf16", False, False),
        ]
    if round_number == 98810:
        probes = [
            ("ann_key_window", [37, 777], 1, 7, "fp32", True, True),
            ("router_candidates", [13, 901], 1, 17, "bf16", True, False),
            ("sequence_mean_neighbors", [3, 1033, 7], 1, 11, "bf16", False, True),
            ("retrieval_passages", [21, 1471], 1, 33, "fp32", False, False),
            ("greedy_single", [8, 137], 1, 1, "bf16", True, True),
        ]
    if round_number == 98811:
        probes = [
            ("unseen_heads", [29, 811], 1, 9, "fp32", True, True),
            ("unseen_experts", [25, 933], 1, 13, "bf16", False, True),
            ("unseen_head_axis", [5, 1111, 3], 1, 7, "bf16", True, False),
            ("unseen_rerank", [27, 1531], 1, 21, "fp32", True, True),
        ]
    rows = []
    for name, shape, dim, k, dtype, largest, sorted_output in probes:
        code = f"def select(x):\n    return torch.topk(x, {k}, dim={dim}, largest={largest}, sorted={sorted_output})"
        output_shape = shape.copy()
        output_shape[dim] = k
        inputs = {"x": {"shape": shape, "dtype": dtype}}
        outputs = [{"shape": output_shape, "dtype": d} for d in (dtype, "int64")]
        precision = {"rtol": 0, "atol": 0}
        contract = dict(code=code, inputs=inputs, outputs=outputs, precision=precision)
        r = evaluate_source(code, inputs, outputs=outputs, precision=precision)
        rows.append(dict(name=name, contract=contract, selected=r["selected"]["strategy"],
                         primitive=r["primitive_contracts"][0]["topk"], selected_grid=r["selected"]["occupancy"]["grid_blocks"],
                         device_body_us=r["device_body_us"], predicted_stages=r["selected"]["stages"],
                         algorithms=r["candidate_graphs"]))
    return {"utc": datetime.now(timezone.utc).isoformat(), "rows": rows}


def probe(plans, so_path, control_path=None):
    import ctypes
    import torch
    from operator_pmu_control import sample_pmu
    from probe_trace_utils import profile
    import math

    torch.cuda.set_device(0)
    lib = ctypes.CDLL(str(so_path.resolve()))
    launch = lib.launch_selection
    launch.restype = ctypes.c_int
    launch.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int]*12 + [ctypes.c_void_p]
    shared = getattr(lib, "launch_shared", None)
    if shared:
        shared.restype = ctypes.c_int
        shared.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int]*7 + [ctypes.c_void_p]
    control_library = ctypes.CDLL(str(control_path.resolve())) if control_path else None
    other_shared = control_library.launch_shared if control_library else None
    if other_shared:
        other_shared.argtypes = shared.argtypes
        other_shared.restype = shared.restype
    results = []
    rng = torch.Generator().manual_seed(98807)
    for row in plans["rows"]:
        sig = row["contract"]["inputs"]["x"]
        x = torch.randn(sig["shape"], generator=rng)
        # Include duplicate extrema, NaNs and signed zeros at known source indices.
        x.reshape(-1)[::43] = math.nan
        x.reshape(-1)[::37] = -0.0
        x = x.to({"bf16": torch.bfloat16, "fp32": torch.float32}[sig["dtype"]]).cuda()
        attrs, strategy = row["primitive"], row["selected"]
        dim, k = attrs["dim"], attrs["k"]
        output_shape = row["contract"]["outputs"][0]["shape"]
        values = torch.empty(output_shape, device=x.device, dtype=x.dtype)
        indices = torch.empty(output_shape, device=x.device, dtype=torch.long)
        tiles = dict(strategy["tile_sizes"])
        n = x.shape[dim]
        # These contracts use [outer, selected] or [outer, selected, inner].
        outer, inner = math.prod(x.shape[:dim]), math.prod(x.shape[dim+1:])
        block = strategy["block_threads"]

        def selected(launch_network=shared):
            buffers = x.data_ptr(), values.data_ptr(), indices.data_ptr()
            flags = int(attrs["largest"]), x.element_size(), torch.cuda.current_stream().cuda_stream
            if strategy["dag_id"] == "topk_shared_bitonic":
                status = launch_network(*buffers, outer, n, inner, k, block, *flags)
            elif strategy["dag_id"] in ("topk_pairwise_rank", "topk_pair_reduce"):
                outer_tile = tiles[f"P0_{outer}"]
                inner_tile = tiles[f"P2_{inner}"] if x.ndim == 3 else 1
                keys_per_tile = tiles.get(f"Candidate{dim}_{n}", 1)
                red_tile = tiles[f"R{dim}_{n}"]
                pack = strategy["vector_width_bytes"] // x.element_size()
                status = launch(*buffers, outer, n, inner, k, outer_tile, inner_tile, keys_per_tile,
                                red_tile, block, pack, *flags)
            else:
                raise NotImplementedError(strategy["dag_id"])
            if status:
                raise RuntimeError(f"Kernel launch returned {status}")
            return values, indices

        def native():
            return torch.topk(x, k, dim=dim, largest=attrs["largest"], sorted=attrs["sorted"])

        functions = {"selected": selected, "torch_topk": native}
        if other_shared and strategy["dag_id"] == "topk_shared_bitonic":
            functions["divided_partners"] = lambda: selected(other_shared)
        trace = profile(functions, 9)
        val, idx = selected()
        expected, _ = native()
        indexed = x.gather(dim, idx)
        # Equal keys may return any distinct source index. Unsorted top-k promises a set.
        equal_nan = lambda a, b: a.eq(b) | (a.isnan() & b.isnan())
        index_order = idx.sort(dim).values
        duplicates = index_order.diff(dim=dim).eq(0).sum().item()
        if not attrs["sorted"]:
            expected = expected.sort(dim=dim, descending=attrs["largest"]).values
        accuracy = {"incorrect_values": (~equal_nan(val, expected)).sum().item(), "repeated_indices_in_row": duplicates,
                    "indices_point_to_other_value": (~equal_nan(val, indexed)).sum().item(), "output_elements": val.numel()}
        counts = {name:sample_pmu(torch, fn, torch.cuda.synchronize, 2) for name,fn in functions.items()}
        results.append(dict(name=row["name"], accuracy=accuracy, traces=trace, pmu=counts))
    return {"device":torch.cuda.get_device_name(0), "torch":torch.__version__, "rows":results}

def publish(path, archive, round_number):
    import tarfile
    from statistics import median
    from source_operator_round import ROOT, write_json, read_json
    with gzip.open(path, "rt") as f:
        plans = json.load(f)
    with tarfile.open(archive) as t:
        raw = json.loads(gzip.decompress(t.extractfile("trace.json.gz").read()))
    if raw["plans_sha256"] != sha256(path.read_bytes()).hexdigest():
        raise ValueError("Run used another set of prospective contracts")
    name = f"topk-selection-{round_number}"
    cases = []
    for plan, run in zip(plans["rows"], raw["rows"]):
        lanes = {}
        samples = {}
        for label, traces in run["traces"].items():
            durations = [sum(event["duration_us"] for event in sample) for sample in traces]
            center = median(durations)
            sample = traces[min(range(len(durations)), key=lambda i: abs(durations[i]-center))]
            lanes[label] = [dict(event, lane_name=label) for event in sample]
            samples[label] = durations
        n, c = median(samples["torch_topk"]), median(samples["selected"])
        comparison = lanes["torch_topk"] + lanes.get("divided_partners", [])
        p = plan["device_body_us"]
        key = plan["name"]
        strategy = plan["selected"]
        cases.append({"case_id":key, "op":"TopK 值与索引", "dtype":plan["contract"]["inputs"]["x"]["dtype"],
            "shapes":{"x":plan["contract"]["inputs"]["x"]["shape"]}, "contract":plan["contract"],
            "prediction":{"predicted_us":p,"events":[{"name":strategy["dag_id"],"start_us":0,"duration_us":p}],
                          "policy":strategy,"stages":plan["predicted_stages"]},
            "actual":{"samples_us":samples["selected"],"events":lanes["selected"],"comparison_events":comparison,
                      "details":{"accuracy":run["accuracy"],"native_us":n,"candidate_us":c,
                                 **({"division_control_us":median(samples["divided_partners"])} if "divided_partners" in samples else {}),
                                 "C_minus_P_us":round(c-p,3),"N_minus_C_us":round(n-c,3),
                                 "sdk_counts":{key:val["sdk_counts"] for key,val in run["pmu"].items()}}},
            "analysis":f"选定分块 {plan['selected_grid']} CTA。预测 {p:.3f} µs；MACA 实现 {c:.3f} µs；"
                       f"torch.topk {n:.3f} µs。值、索引所指值及同一行索引唯一性分别核对。"})
    desc = {
        98807:"TopK 首轮五组预测与真机轨迹，中间维的 2 个 CTA 将大量 wave 归约串行化。",
        98808:"TopK 对五组新尺寸按 wave 归属选分块，比较真机索引、数值和设备轨迹。",
        98809:"TopK 回测同五组输入与同一二进制，量化仅改变分块后的核时和读请求变化。",
        98810:"TopK 增加共享内存 bitonic 排序网络，检验长选择轴的行归属、屏障与双缓冲。",
        98811:"TopK 在四组新长轴上保持网络和分块不变，比较整除取余与位运算算出的交换地址。",
    }[round_number]
    if round_number == 98809:
        prior = read_json(ROOT/"build/operator_rounds/topk-selection-98807.json")
        for c, old in zip(cases, prior["cases"]):
            old_us = old["actual"]["details"]["candidate_us"]
            new_us = c["actual"]["details"]["candidate_us"]
            c["actual"]["details"]["previous_geometry_us"] = old_us
            c["actual"]["comparison_events"] += [dict(e, lane_name="前轮所选分块") for e in old["actual"]["events"]]
            c["analysis"] += f" 同一二进制按前轮分块实测 {old_us:.3f} µs，本轮减少 {old_us-new_us:.3f} µs。"
    if round_number == 98811:
        import re
        with tarfile.open(archive) as t:
            counts = {}
            for variant in ("direct", "divide"):
                ir = gzip.decompress(t.extractfile(variant+".ll.gz").read()).decode()
                matched = [part.split("\n}",1)[0] for part in ir.split("\ndefine ")
                           if "shared_bitonic" in part.split("\n",1)[0]]
                counts[variant] = [len(re.findall(r"\bsdiv\b", body)) for body in matched]
        for c in cases:
            details = c["actual"]["details"]
            details["llvm_sdiv_sites_in_shared_kernels"] = counts
            if "division_control_us" in details:
                control = details["division_control_us"]
                c["analysis"] += f" 交换地址由整除改位运算后，比同分块整除版的 {control:.3f} µs 减少 {control-details['candidate_us']:.3f} µs。"
    record = {"round_id":name,"description":desc,"device":raw["device"],"cases":cases,
              "forecast_completed_at":plans["utc"],"forecast_file":str(path.relative_to(ROOT)),
              "compiler_and_trace_archive":str(archive.relative_to(ROOT))}
    write_json(ROOT/"build/operator_rounds"/(name+".json"),record)
    journal = ROOT/"build/operator_evidence/iteration-journal.json"
    write_json(journal, {name:desc, **{k:v for k,v in read_json(journal).items() if k != name}})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("forecast", "probe", "publish"))
    ap.add_argument("--plans", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--so", type=Path)
    ap.add_argument("--control-so", type=Path)
    ap.add_argument("--archive", type=Path)
    ap.add_argument("--round", type=int, default=98807)
    args = ap.parse_args()
    if args.mode == "publish":
        publish(args.plans.resolve(), args.archive.resolve(), args.round)
        raise SystemExit
    if args.mode == "forecast":
        path, data = args.plans, forecast(args.round)
    else:
        with gzip.open(args.plans, "rt") as f:
            plans = json.load(f)
        path, data = args.out, probe(plans, args.so, args.control_so)
        data["plans_sha256"] = sha256(args.plans.read_bytes()).hexdigest()
    with gzip.open(path, "wt") as f:
        json.dump(data, f, separators=(",", ":"))
