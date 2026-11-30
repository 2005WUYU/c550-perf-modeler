"""Execute prospective paged decode and indexed cache-write schedules on a single device."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import sys

import torch
import triton
import triton.language as tl

from c550_source_candidates import compiler_record, trace_pair
from operator_pmu_control import sample_pmu
from perf_modeler.c550_harness.operator_trace import extract_invocations

COUNTERS = ("global_load_requests", "global_store_requests", "l2_read_transactions",
            "dram_read_transactions", "inst_executed")


@triton.jit
def update_rows(k_out, v_out, slots, k, v, ROWS: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                TR: tl.constexpr, TH: tl.constexpr, TD: tl.constexpr, LANES: tl.constexpr):
    lane = tl.arange(0, LANES)
    row = tl.program_id(2) * TR + lane // (TH * TD)
    head = tl.program_id(1) * TH + lane // TD % TH
    col = tl.program_id(0) * TD + lane % TD
    valid = (lane < TR * TH * TD) & (row < ROWS) & (head < H) & (col < D)
    slot = tl.load(slots + row, valid, other=0)
    src = (row * H + head) * D + col
    dest = (slot * H + head) * D + col
    tl.store(k_out + dest, tl.load(k + src, valid, other=0.), valid)
    tl.store(v_out + dest, tl.load(v + src, valid, other=0.), valid)


@triton.jit
def paged_decode(q, k_pool, v_pool, table, lengths, out,
                 HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
                 PAGES: tl.constexpr, KV_TILE: tl.constexpr, VALUE_TILE: tl.constexpr,
                 USE_MMA: tl.constexpr, DOT_CHUNK: tl.constexpr, KV_LANES: tl.constexpr,
                 request_ids=None, SCALE: tl.constexpr=None, TABLE_STEP: tl.constexpr=1, ID_STEP: tl.constexpr=1,
                 LEN_STEP: tl.constexpr=1, Q0: tl.constexpr=None, Q1: tl.constexpr=None, Q2: tl.constexpr=1,
                 O0: tl.constexpr=None, O1: tl.constexpr=None, O2: tl.constexpr=1,
                 K0: tl.constexpr=None, K1: tl.constexpr=None, K2: tl.constexpr=1,
                 V0: tl.constexpr=None, V1: tl.constexpr=None, V2: tl.constexpr=1,
                 LOCAL_PROB_BF16: tl.constexpr=False):
    """Direct online attention through request rows and physical token slots."""
    head = tl.program_id(1)
    batch = tl.program_id(2)
    kv_head = head // (HQ // HK)
    if request_ids is None:
        request_row = batch
    else:
        request_row = tl.load(request_ids + batch * ID_STEP).to(tl.int64)
    scale: tl.constexpr = D ** -.5 if SCALE is None else SCALE
    q_batch: tl.constexpr = HQ * D if Q0 is None else Q0
    q_head: tl.constexpr = D if Q1 is None else Q1
    o_batch: tl.constexpr = HQ * D if O0 is None else O0
    o_head: tl.constexpr = D if O1 is None else O1
    k_slot: tl.constexpr = HK * D if K0 is None else K0
    k_head: tl.constexpr = D if K1 is None else K1
    v_slot: tl.constexpr = HK * D if V0 is None else V0
    v_head: tl.constexpr = D if V1 is None else V1
    length = tl.load(lengths + batch * LEN_STEP)
    seq = tl.arange(0, KV_LANES)
    dims = tl.arange(0, D)
    cols = tl.program_id(0) * VALUE_TILE + tl.arange(0, VALUE_TILE)
    lane_rows = tl.arange(0, 16)
    q_base = q + batch * q_batch + head * q_head
    if USE_MMA:
        # The native matrix instruction requires a complete row fragment.
        max_m = tl.full((16,), -float("inf"), tl.float32)
        norm_m = tl.full((16,), 0, tl.float32)
        sum_m = tl.full((16, VALUE_TILE), 0, tl.float32)
    else:
        q_vector = tl.load(q_base + dims * Q2).to(tl.float32)
        max_s = -float("inf")
        norm_s = 0.
        sum_s = tl.full((VALUE_TILE,), 0, tl.float32)

    for start in range(0, length, KV_TILE):
        token = start + seq
        live = (token < length) & (seq < KV_TILE)
        page = tl.load(table + request_row * PAGES + (token // PAGE) * TABLE_STEP, live, other=0)
        slot = page.to(tl.int64) * PAGE + token % PAGE
        k_addr = slot * k_slot + kv_head * k_head
        v_addr = slot * v_slot + kv_head * v_head
        vals = tl.load(v_pool + v_addr[:, None] + cols[None, :] * V2, live[:, None], other=0.)
        if USE_MMA:
            score_m = tl.full((16, KV_LANES), 0, tl.float32)
            for contract in tl.static_range(0, D, DOT_CHUNK):
                depth = contract + tl.arange(0, DOT_CHUNK)
                q_matrix = tl.load(q_base + depth[None, :] * Q2 + 0 * lane_rows[:, None])
                keys = tl.load(k_pool + k_addr[:, None] + depth[None, :] * K2, live[:, None], other=0.)
                score_m += tl.dot(q_matrix, tl.trans(keys))
            score_m *= scale
            score_m = tl.where(live[None, :], score_m, -float("inf"))
            next_m = tl.maximum(max_m, tl.max(score_m, 1))
            prob_m = tl.exp(score_m - next_m[:, None])
            old_m = tl.exp(max_m - next_m)
            norm_m = norm_m * old_m + tl.sum(prob_m, 1)
            high = prob_m.to(tl.bfloat16)
            sum_m = sum_m * old_m[:, None] + tl.dot(high, vals)
            max_m = next_m
        else:
            keys = tl.load(k_pool + k_addr[:, None] + dims[None, :] * K2, live[:, None], other=0.)
            score_s = tl.sum(keys.to(tl.float32) * q_vector[None, :], 1) * scale
            score_s = tl.where(live, score_s, -float("inf"))
            panel_max = tl.max(score_s, 0)
            next_s = tl.maximum(max_s, panel_max)
            old_s = tl.exp(max_s - next_s)
            if LOCAL_PROB_BF16:
                # Some release kernels compute P*V using BF16 unnormalized weights per split.
                # Keep the independent normalization and cross-split combination in FP32.
                prob_s = tl.exp(score_s - panel_max)
                relative = tl.exp(panel_max - next_s)
                norm_s = norm_s * old_s + relative * tl.sum(prob_s, 0)
                p_operand = prob_s.to(tl.bfloat16).to(tl.float32)
                sum_s = sum_s * old_s + relative * tl.sum(p_operand[:, None] * vals.to(tl.float32), 0)
            else:
                prob_s = tl.exp(score_s - next_s)
                norm_s = norm_s * old_s + tl.sum(prob_s, 0)
                sum_s = sum_s * old_s + tl.sum(prob_s[:, None] * vals.to(tl.float32), 0)
            max_s = next_s
    out_base = out + batch * o_batch + head * o_head
    if USE_MMA:
        normalized = sum_m / tl.where(norm_m > 0., norm_m, 1.)[:, None]
        tl.store(out_base + 0 * lane_rows[:, None] + cols[None, :] * O2, normalized, lane_rows[:, None] == 0)
    else:
        tl.store(out_base + cols * O2, sum_s / tl.where(norm_s > 0., norm_s, 1.))


def contract_data(case, seed):
    generator = torch.Generator().manual_seed(seed)
    args = {}
    for name, arg in case["inputs"].items():
        shape = arg["shape"]
        if name == "page_table":
            pool = case["inputs"]["k_pool"]["shape"][0]
            x = torch.randperm(pool, generator=generator)[:shape[0]*shape[1]].reshape(shape).int()
        elif name == "kv_lens":
            capacity = case["inputs"]["page_table"]["shape"][1] * case["inputs"]["k_pool"]["shape"][1]
            x = torch.tensor(arg.get("sample_indices", [capacity] * shape[0]), dtype=torch.int32)
        elif name == "slots":
            x = torch.randperm(case["inputs"]["k_cache"]["shape"][0], generator=generator)[:shape[0]]
        else:
            x = torch.randn(shape, generator=generator).bfloat16()
        args[name] = x
    return args


def independent_reference(case, cpu):
    if case["op"] == "kv_cache_update":
        result = [cpu[key + "_cache"].clone() for key in ("k","v")]
        for i, target in enumerate(cpu["slots"].tolist()):
            for dest, key in zip(result, ("k","v")):
                dest[target] = cpu[key][i]
        return result
    q, k, v, table, lengths = cpu.values()
    batch, hq, _, width = q.shape
    _, page, hk, _ = k.shape
    output = torch.zeros_like(q)
    for b, n in enumerate(lengths.tolist()):
        if n:
            ids = torch.arange(n)
            physical = table[b, ids // page].long()
            keys = k[physical, ids % page].double().repeat_interleave(hq // hk, dim=1).transpose(0, 1)
            vals = v[physical, ids % page].double().repeat_interleave(hq // hk, dim=1).transpose(0, 1)
            scores = (q[b].double() @ keys.transpose(-1, -2)) * width ** -.5
            output[b] = torch.softmax(scores, -1) @ vals
    return [output]


def correctness(outputs, expected, precision):
    rows = []
    for value, ref in zip(outputs, expected):
        value = value.cpu()
        actual, gold = value.double(), ref.double()
        absolute = (actual-gold).abs()
        outside = absolute > precision["atol"] + precision["rtol"] * gold.abs()
        rows.append({"shape_matches": list(value.shape) == list(ref.shape), "dtype_matches": value.dtype == ref.dtype,
                     "finite": bool(torch.isfinite(actual).all()), "outside_tolerance": int(outside.sum()),
                     "max_abs": float(absolute.max()), "elements": ref.numel()})
    return rows


def variants(case, report, cpu):
    source = {"torch": torch}
    exec(compile(case["code"], case["case_id"], "exec"), source)
    native = source[case["op"]]
    # The MetaX PyTorch 4D CPU-to-device copy may choose channels-last.
    # Transfer flat storage and restore the declared contiguous layout explicitly.
    args = {key: value.flatten().cuda().view(value.shape) for key,value in cpu.items()}
    strategy = report["selected"]["strategy"]
    warps = strategy["block_threads"] // 64
    tiles = [extent for _, extent in strategy["tile_sizes"]]
    operations, outputs, compilation = {}, {}, {}
    if case["op"] == "kv_cache_update":
        base = [args[n] for n in ("k_cache","v_cache")]
        custom = [t.clone() for t in base]
        tr, th, td = tiles
        nr, heads, width = args["k"].shape
        grid = (triton.cdiv(width,td),triton.cdiv(heads,th),triton.cdiv(nr,tr))
        def launch():
            return update_rows[grid](*custom,args["slots"],args["k"],args["v"],nr,heads,width,tr,th,td,
                                     triton.next_power_of_2(tr*th*td), num_warps=warps, num_stages=1)
        operations["torch_eager"] = lambda: native(**args)
        outputs["torch_eager"] = lambda: base
        operations["selected"] = launch
        outputs["selected"] = lambda: custom
        compilation["selected"] = compiler_record(launch())
    else:
        q,k,v,table,lengths=args.values()
        b,hq,_,width=q.shape
        hk=k.shape[2]
        row, vt, kt = tiles[-3:]
        grid=(triton.cdiv(width,vt),hq,b)
        operations["torch_eager"] = lambda: native(**args)
        outputs["torch_eager"] = lambda: [operations["torch_eager"]()]
        mma_label = "selected" if strategy["dag_id"] == "paged_online_attention" else "direct_mma_control"
        for label, mma in ((mma_label,True),("simt_control",False)):
            out = torch.empty(q.numel(),device=q.device,dtype=q.dtype).view(q.shape)
            dot_width = width
            attempts = []
            def run_chunk(chunk, target=out, matrix=mma):
                return paged_decode[grid](q,k,v,table,lengths,target,hq,hk,width,k.shape[1],table.shape[1],
                    kt,vt,matrix,chunk,triton.next_power_of_2(kt),num_warps=warps,num_stages=strategy["pipeline_stages"])
            while True:
                try:
                    compiled = run_chunk(dot_width)
                    break
                except triton.runtime.errors.OutOfResources as exc:
                    attempts.append({"qk_contract_chunk":dot_width,"error":str(exc)})
                    if not mma or dot_width <= 16:
                        raise
                    dot_width //= 2
            def run(launch=run_chunk, chunk=dot_width):
                return launch(chunk)
            operations[label] = run
            outputs[label] = lambda target=out: [target]
            compilation[label] = {**compiler_record(compiled), "qk_contract_chunk":dot_width,
                                   "shared_bytes":compiled.metadata.shared, "resource_attempts":attempts}
    return operations, outputs, compilation, {k:list(v.stride()) for k,v in args.items()}


def main(manifest, forecasts, destination, op=None):
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    jobs, reports = (json.loads(p.read_bytes()) for p in (manifest, forecasts))
    prop = torch.cuda.get_device_properties(0)
    raw = {"device":prop.name,"uuid":str(prop.uuid),"torch":torch.__version__,"triton":triton.__version__,
           "captured_at":datetime.now(timezone.utc).isoformat(), "cases":[],
           "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
           "forecast_sha256": hashlib.sha256(forecasts.read_bytes()).hexdigest()}
    for i, (case, forecast) in enumerate(zip(jobs["cases"], reports["cases"])):
        if op is not None and case["op"] != op:
            continue
        cpu = contract_data(case,jobs["seed"]+i)
        expected = independent_reference(case,cpu)
        ops, outputs, compiler, strides = variants(case,forecast["report"],cpu)
        for apply in ops.values():
            apply()
        torch.cuda.synchronize()
        markers, events = trace_pair(ops,9)
        linked = extract_invocations(events,[tag for tags in markers.values() for tag in tags],include_cpu_stack=True)
        native_reference = [item.cpu() for item in outputs["torch_eager"]()]
        rows={}
        for name,apply in ops.items():
            apply()
            observed = outputs[name]()
            checks=correctness(observed,expected,case["precision"])
            paired=correctness(observed,native_reference,case["precision"])
            def warm():
                apply()
                torch.cuda.synchronize()
            measurements=sample_pmu(torch,apply,warm,3,metrics=COUNTERS)
            rows[name]={"invocations":[linked[tag] for tag in markers[name]],"checks":checks,"against_native":paired,"pmu_hot":measurements}
        raw["cases"].append({"case_id":case["case_id"],"implementations":rows,"compiler":compiler,"device_strides":strides,
                             "markers":markers, "trace_events":events,
                             "actual_kv_lens":cpu["kv_lens"].tolist() if "kv_lens" in cpu else None})
        with gzip.open(destination,"wt") as stream:
            json.dump(raw,stream,separators=(",",":"))
        print(case["case_id"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","forecasts","destination"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--op")
    with torch.inference_mode():
        main(**vars(parser.parse_args()))
