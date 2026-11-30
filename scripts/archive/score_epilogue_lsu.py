"""Compare frozen panel choices to measured MACA code with two distinct operand paths."""
import argparse
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from score_c550_native_panel import scheduled_reads
from score_epilogue_controls import compiled_kernel, output_issue, target_ir


@lru_cache(maxsize=4096)
def fragment_reads(valid_rows, first_row_mod8, k, k0):
    """One wave's source instructions for one 16-row operand and one MMA K step."""
    vector = False
    scalar = set()
    for lane in range(64):
        row = lane % 16
        start = k0 + lane // 16 * 4
        if row >= valid_rows or start >= k:
            continue
        aligned_start = start // 8 * 8
        if ((first_row_mod8 + row) * k + aligned_start) % 8 == 0 and aligned_start + 8 <= k:
            vector = True
        else:
            scalar.update(range(min(4, k - start)))
    return int(vector), len(scalar)


def direct_reads(m, n, k, tm, tn):
    # One independent A/B load for each fragment. Across waves, equal addresses
    # can hit in cache but cannot be passed through ordinary lane registers.
    counts = {"x": [0, 0], "weight": [0, 0]}
    for m0 in range(0, m, tm):
        for n0 in range(0, n, tn):
            for i in range(0, tm, 16):
                for j in range(0, tn, 16):
                    for name, origin, rows in (("x", m0+i, min(16, m-m0-i, tm-i)),
                                               ("weight", n0+j, min(16, n-n0-j, tn-j))):
                        for k0 in range(0, k, 16):
                            vector, scalar = fragment_reads(max(0, rows), origin % 8, k, k0)
                            counts[name][0] += vector
                            counts[name][1] += scalar
    return {name: {"aligned_b128_wave_loads": vec, "fallback_scalar_source_wave_loads": scal}
            for name, (vec, scal) in counts.items()}


def ledger(cfg):
    tm, tn, tk, threads = cfg[:4]
    m, n, k = cfg[9:12]
    direct = cfg[7] == 2
    if direct:
        by_operand = direct_reads(m, n, k, tm, tn)
        reads = sum(sum(op.values()) for op in by_operand.values())
    else:
        by_operand = None
        reads = scheduled_reads(m, n, k, cfg)
    stores, reused_channel = output_issue(m, n, cfg, "owner")
    channel = [reused_channel, stores] if cfg[8] == 3 else [0, 0]
    panels = math.ceil(k/tk)
    blocks = math.ceil(m/tm)*math.ceil(n/tn)
    fragments = math.ceil(tm/16)*math.ceil(tn/16)
    return dict(operand_path="direct_to_registers" if direct else "BSM_to_shared",
                source_matrix_wave_loads=reads, operands=by_operand, source_channel_wave_load_range=channel,
                source_global_wave_load_range=[reads+x for x in channel] if reads is not None else None,
                source_output_wave_stores=stores, source_ctas=blocks, waves_per_cta=threads//64,
                source_cta_mainloop_barriers=(0 if direct else panels*blocks*(2 if cfg[4]==1 else 1)),
                preoptimization_padded_mma_wave_calls=blocks*fragments*panels*(tk//16),
                units="Issued instructions per wave; predicated lanes share an instruction. "
                      "Equal addresses across issuing waves can reuse cache lines. "
                      "The scalar fallback is a source instruction count before compiler lowering.")


def score(raw_path, plans_path, archive, destination):
    raw=json.loads(gzip.decompress(raw_path.read_bytes()))
    plan_bytes=plans_path.read_bytes()
    plans=json.loads(plan_bytes)
    ir, ir_sha, so_sha=target_ir(archive)
    if (ir_sha,so_sha)!=(raw["compiler"]["ir_sha256"],raw["compiler"]["binary_sha256"]):
        raise ValueError("Target LLVM and shared library do not match the profiled build")
    if hashlib.sha256(plan_bytes).hexdigest()!=raw["plans_sha256"]:
        raise ValueError("The saved choices differ from the profiled plan")
    cases, comparisons=[],[]
    by_id={p["case_id"]:p for p in plans["cases"]}
    for case in raw["cases"]:
        case_id=case["case_id"]
        plan=by_id[case_id]
        contract=case["contract"]
        candidates={}
        for name,impl in case["implementations"].items():
            if name=="eager":
                continue
            cfg=impl["configuration"]
            compiled=compiled_kernel(ir, cfg)
            seen=impl["invocations"]
            times=[sum(ev["duration_us"] for ev in invocation) for invocation in seen]
            middle=median(times)
            events=min(seen,key=lambda invocation:abs(sum(ev["duration_us"] for ev in invocation)-middle))
            pmu=impl["pmu"]["sdk_counts"]
            counts=ledger(cfg)
            source=plan["implementations"][name]
            predicted=source["device_body_us"]
            accuracy={k:impl[k] for k in ("vs_cpu","vs_eager","vs_fp64_with_intermediate_rounding")}
            candidates[name]=dict(median_body_us=middle, prospective_device_body_us=predicted,
                                  within_tolerance=all(a["allclose"] and a["matches_contract"] for a in accuracy.values()),
                                  counters=pmu)
            details=dict(counters=pmu,source_model=counts,configuration=cfg,compiler=compiled,
                         precision=accuracy,pmu_events=impl["pmu"]["events"],raw=str(raw_path))
            low,high=counts["source_global_wave_load_range"]
            expected=f"{low:,}" if low==high else f"{low:,} 至 {high:,}"
            analysis=(f"按当前实现的每波读数及通道参数复用计算，预计发出 {expected} 个全局读请求，"
                      f"PMU 记录 {pmu['global_load_requests']:,} 个。全局写共享相同的输出映射，"
                      f"按有效线程预计 {counts['source_output_wave_stores']:,} 个，实测 {pmu['global_store_requests']:,} 个。")
            if cfg[7]==2:
                analysis+=(f" 目标 LLVM 有 {compiled['static_volatile_vector_loads']} 个显式向量读站点、"
                           f"{compiled['static_mma_calls']} 个 MMA 站点、{compiled['static_barrier_calls']} 个 CTA 屏障站点。"
                           "各 MMA 波从全局内存读取自己的 A/B 片段，相同地址可在缓存中复用。")
            cases.append(dict(case_id=f"{case_id}-{name}",op=f"{contract['op']} · {name}",dtype="bf16",
                              shapes=[t["shape"] for t in contract["inputs"].values()],contract=contract,
                              actual=dict(events=events,samples_us=times,details=details),
                              prediction=dict(events=[dict(name=name,start_us=0,duration_us=predicted)],predicted_us=predicted,
                                              policy=source["strategy"]),analysis=analysis))
        staged=plan["same_tile_bsm_key"]
        direct=candidates["fastest_lsu"]
        pair=candidates[staged]
        comparisons.append(dict(case_id=case_id,same_tile_bsm_key=staged,candidates=candidates,
                                matched_lsu_minus_bsm_us=round(direct["median_body_us"]-pair["median_body_us"],3),
                                prospective_matched_lsu_minus_bsm_us=round(direct["prospective_device_body_us"]-pair["prospective_device_body_us"],3)))
        for row in cases[-len(candidates):]:
            row["analysis"]+=(f" 同一输出分块下，事前对寄存器直读和 BSM 暂存的核体预测分别为 "
                              f"{direct['prospective_device_body_us']:.3f}、{pair['prospective_device_body_us']:.3f} µs，"
                              f"同批实测 {direct['median_body_us']:.3f}、{pair['median_body_us']:.3f} µs。")
            if staged != "selected_bsm":
                selected = candidates["selected_bsm"]
                row["analysis"] += (f" 原先选中的另一 BSM 候选为 {selected['median_body_us']:.3f} µs，"
                                    f"事前预测 {selected['prospective_device_body_us']:.3f} µs。")
    output=dict(round_id=destination.stem,device=raw["device"],captured_at=raw["captured_at"],
                planned_at=plans["created_at"],description="同一个 MMA 输出分块的全局寄存器直读与 BSM 暂存对照",
                raw=str(raw_path),plans=str(plans_path),compiler=str(archive),comparisons=comparisons,cases=cases,
                notes=["从原 81947 候选池取寄存器直读最快项、原选 BSM 及匹配主分块的 BSM。",
                       "主分块对照固定 MMA 的 M、N、K、线程和输出映射，各内存引擎保留各自的缓冲、同步和读取映射。",
                       "每个实现轮转 11 次，时间取 Kineto 单次设备活动之和的中位数。各个 PMU 事件分别重放三次。",
                       "读写推算在结果分析时按具体内核源码计算。时间预测在上卡前保存。"])
    destination.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","plans","compiler","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    score(args.raw,args.plans,args.compiler,args.output)
