"""Attribute native epilogue controls on a common kernel, with source and target-LLVM counts."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import tarfile

from score_c550_native_panel import scheduled_reads


def output_issue(m, n, cfg, mapping):
    tm, tn, _, threads = cfg[:4]
    cn = math.ceil(tn / 16)
    fragments = math.ceil(tm / 16) * cn
    waves = threads // 64
    issued_stores = 0
    distinct_channel_waves = 0
    for m0 in range(0, m, tm):
        for n0 in range(0, n, tn):
            for warp in range(waves):
                active_columns = set()
                if mapping == "linear":
                    for offset in range(warp * 64, tm * tn, threads):
                        lanes = [(offset + lane) for lane in range(64) if offset + lane < tm * tn]
                        cols = tuple(index % tn if m0 + index // tn < m and n0 + index % tn < n else -1 for index in lanes)
                        if any(col >= 0 for col in cols):
                            issued_stores += 1
                            active_columns.update((i,col) for i,col in enumerate(cols) if col >= 0)
                else:
                    owner = (warp % (waves // 2)) * 2 + warp // (waves // 2) if cfg[13] and waves % 2 == 0 else warp
                    for fragment in range(owner, fragments, waves):
                        for h in range(4):
                            cols = []
                            for lane in range(64):
                                i = fragment // cn * 16 + lane // 16 * 4 + h
                                j = fragment % cn * 16 + lane % 16
                                if i < tm and j < tn and m0 + i < m and n0 + j < n:
                                    cols.append((lane,j))
                            if cols:
                                issued_stores += 1
                                active_columns.update(cols)
                # One width-2 instruction supplies only one column to each participating lane.
                if active_columns:
                    distinct_channel_waves += max(sum(lane_id == lane for lane_id,_ in active_columns)
                                                   for lane in range(64))
    return issued_stores, distinct_channel_waves


def counts(m,n,k,cfg, name):
    mapping = "linear" if name.startswith("shared_linear") else "owner"
    reads = scheduled_reads(m,n,k,cfg)
    stores, hoisted_channel = output_issue(m,n,cfg,mapping)
    blocks = math.ceil(m/cfg[0])*math.ceil(n/cfg[1])
    channel = cfg[8] == 3
    staged = bool(cfg[15])
    if not channel:
        extra = [0,0]
    elif staged:
        channel_waves = sum(math.ceil(min(cfg[1], n-j) / 64) for j in range(0, n, cfg[1]))
        extra = [channel_waves * math.ceil(m / cfg[0])] * 2
    else:
        extra = [hoisted_channel, stores]
    return dict(matrix_b128_active_wave_loads=reads, output_active_wave_stores=stores,
                channel_wave_loads_min_if_reused_max_if_per_store=extra,
                global_load_wave_instructions_range=[reads+x for x in extra],
                output_dtype="bf16", input_dtype="bf16", wave_size=64, ctas=blocks,
                additional_post_cta_barriers=2*blocks if cfg[12] else 0)


def configurations(case, selected):
    m,k=case["inputs"]["x"]["shape"]
    n=case["inputs"]["weight"]["shape"][0]
    strategy=selected["strategy"]
    tiles = [next(v for axis,v in strategy["tile_sizes"] if axis.startswith(dim)) for dim in ("M","N","K")]
    prefix = tiles+[strategy["block_threads"], strategy["pipeline_stages"], strategy["group_m"],
                    int(strategy["swizzle_mode"]=="global_src_xor"), int(strategy["movement_engine"]=="bsm_direct")]
    pingpong = int(strategy["wave_role_mode"]=="pingpong_wave_group")
    operation = {"scaled_projection":2, "channel_projection":3}[case["op"]]
    for layout,mapping in (("register",0),("shared_owner",1),("shared_linear",2)):
        shared = int(mapping != 0)
        for form,op in (("identity",0),("operator",operation)):
            yield f"{layout}_{form}", prefix+[op,m,n,k,shared,pingpong,mapping,0]
        if shared and operation==3:
            yield f"{layout}_channel_cooperative", prefix+[operation,m,n,k,shared,pingpong,mapping,1]


def prerecord(manifest, plans, output):
    contracts=json.loads(manifest.read_bytes())["cases"]
    choices = {c["case_id"]:c["implementations"]["selected"] for c in json.loads(plans.read_bytes())["cases"]}
    rows=[]
    for case in contracts:
        m,k=case["inputs"]["x"]["shape"]
        n=case["inputs"]["weight"]["shape"][0]
        for name,cfg in configurations(case,choices[case["case_id"]]):
            rows.append(dict(case_id=case["case_id"],variant=name,configuration=cfg,expected=counts(m,n,k,cfg,name)))
    out=dict(created_at=datetime.now(timezone.utc).isoformat(), manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
             plans_sha256=hashlib.sha256(plans.read_bytes()).hexdigest(),
             units="wave-level issued operations under the source mapping; compiler reuse can reduce channel operations", cases=rows)
    output.write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n")


def target_ir(archive):
    with tarfile.open(archive) as tar:
        ir=tar.extractfile("native-panel.ll").read()
        binary=tar.extractfile("native-panel.so").read()
    targets={}
    for symbol,body in re.findall(r'^define [^\n]*?@(_Z12native_panel[^ (]+)\([^\n]*\)[^\n]*\{(.*?)^\}',
                                  ir.decode(),re.S|re.M):
        cfg=tuple(int(v) for v in re.findall(r'L[ib](\d+)E',symbol))
        ls=body.splitlines()
        defs=dict(re.findall(r'^  (%[\w.]+) = (.*)$',body,re.M))
        def shared_volatile(line,opcode):
            if opcode+" volatile" not in line:
                return False
            references=re.findall(r'ptr(?: addrspace\(\d+\))? (%[\w.]+)',line)
            return ("ptr addrspace(3)" in line or any(
                "@shared_bytes" in defs.get(ptr, "") for ptr in references))
        targets[cfg]=dict(symbol=symbol, static_bsm_calls=body.count("@llvm.mxc.ldg.predicator.bsm.v4i32"),
                          static_mma_calls=body.count("@llvm.mxc.mma."), static_barrier_calls=body.count("@llvm.mxc.barrier("),
                          static_arrive_calls=body.count("@llvm.mxc.arrive("),
                          static_volatile_vector_loads=sum("load volatile <4 x i32>" in l for l in ls),
                          uses_dynamic_shared_symbol="@shared_bytes" in body,
                          static_shared_volatile_reads=sum(shared_volatile(l,"load") for l in ls),
                          static_shared_volatile_writes=sum(shared_volatile(l,"store") for l in ls),
                          evidence="target LLVM static sites (loops and predication not expanded)")
    return targets,hashlib.sha256(ir).hexdigest(),hashlib.sha256(binary).hexdigest()


def compiled_kernel(targets, cfg):
    # mxcc encodes defaulted template parameters in its target symbols. Older
    # bindings predate some optional controls and omit their zero defaults.
    prefix = tuple(cfg)
    return next(facts for key, facts in targets.items()
                if key[:len(prefix)] == prefix and not any(key[len(prefix):]))


def differences(values,a,b):
    return {key:round(values[b][key]-values[a][key],3)
            for key in ("body_us","inst_executed","global_load_requests","global_store_requests")}


def score(raw_path, archive, before_path, destination):
    raw=json.loads(gzip.decompress(raw_path.read_bytes()))
    before=json.loads(before_path.read_bytes())
    expected={(c["case_id"],c["variant"]):c for c in before["cases"]}
    targets,ir_sha,so_sha=target_ir(archive)
    if (ir_sha,so_sha)!=(raw["compiler"]["ir_sha256"],raw["compiler"]["binary_sha256"]):
        raise ValueError("The compiler archive differs from the profiled library")
    rows,gaps=[],[]
    for case in raw["cases"]:
        contract=case["contract"]
        op=contract["op"]
        values={}
        for name,impl in case["implementations"].items():
            times=[sum(e["duration_us"] for e in invocation) for invocation in impl["invocations"]]
            t=median(times)
            representative=min(range(len(times)),key=lambda i:abs(times[i]-t))
            events=impl["invocations"][representative]
            counter=impl["pmu"]["sdk_counts"]
            values[name]=dict(body_us=t,**counter)
            conf=impl["configuration"]
            record=expected[case["case_id"],name]
            if conf!=record["configuration"]:
                raise ValueError(f"The precomputed wave layout differs for {name}")
            metrics=record["expected"]
            details=dict(counters=counter, planned_issue=metrics, target=compiled_kernel(targets, conf),
                         precision={k:impl[k] for k in ("matches_same_gemm_bits","vs_eager","vs_fp64_rounded")},
                         requested_kernel=f"{conf[0]}×{conf[1]}×{conf[2]}, {conf[3]} threads", all_counter_replays=impl["pmu"]["events"],
                         invocation_trace="same kernel, preallocated output", raw=str(raw_path))
            body=case["source_forecast"]["device_body_us"]
            if name=="register_operator":
                pred=dict(predicted_us=body,events=[dict(name="原始源码所选策略",start_us=0,duration_us=body,details=case["source_forecast"]["stages"][0])],
                          policy="沿用81947公共入口事前估计")
            else:
                pred=dict(events=[],policy="源码读写发射量已单独记录，此实现没有独立核体时间预测")
            analysis=(f"主核中位数 {t:.3f} µs，实测全局读 {counter['global_load_requests']:,}、写 {counter['global_store_requests']:,}。"
                      f"按输出映射推算 {metrics['output_active_wave_stores']:,} 条 wave 写。")
            rows.append(dict(case_id=case["case_id"]+"-"+name,op=op+" · "+name,dtype="bf16",
                             shapes=[t["shape"] for t in contract["inputs"].values()],actual=dict(events=events,samples_us=times,details=details),
                             prediction=pred,analysis=analysis))
        m,k = contract["inputs"]["x"]["shape"]
        n = contract["inputs"]["weight"]["shape"][0]
        tm,tn,tk,threads = case["implementations"]["register_identity"]["configuration"][:4]
        blocks = math.ceil(m/tm) * math.ceil(n/tn)
        panels = math.ceil(k/tk)
        fragments = math.ceil(tm/16) * math.ceil(tn/16)
        declared = case["source_forecast"]["stages"][0]
        generic_mma = declared.get("matrix_loop", {}).get("mma_wave_instructions")
        scalar = values["register_identity"]["body_us"]
        fused = values["register_operator"]["body_us"]
        first = declared["stage_total_us"] - declared["launch_sync_us"]
        mechanisms = dict(
            generic_mma_wave_instructions=generic_mma,
            source_native_mma_wave_instructions=blocks * fragments * panels * (tk//16),
            source_native_k_panels_per_cta=panels, source_native_cta_barriers=blocks*panels,
            ctas=blocks, owner_waves_per_cta=min(fragments, threads//64),
            hardware_candidate_gemm_component_us=round(first,3), realized_gemm_identity_us=scalar,
            native_register_post_delta_us=round(fused-scalar,3),
            source_post_component_us=round(case["source_forecast"]["device_body_us"]-first,3),
            inference="This implementation computes all padded output fragments of an edge CTA. "
                      "Masked inputs can be zero-filled; their MMA, shared handoff and barriers still issue.")
        contrast = {}
        for layout in ("register","shared_owner","shared_linear"):
            contrast[layout+"_pointwise_over_identity"]=differences(values,layout+"_identity",layout+"_operator")
        for form in ("identity","operator"):
            contrast[form+"_shared_handoff_same_owner"]=differences(values,"register_"+form,"shared_owner_"+form)
            contrast[form+"_writer_remap"]=differences(values,"shared_owner_"+form,"shared_linear_"+form)
        if op=="channel_projection":
            for layout in ("shared_owner","shared_linear"):
                contrast[layout+"_cooperative_channel_over_direct"]=differences(values,layout+"_operator",layout+"_channel_cooperative")
            contrast["cooperative_channel_writer_remap"]=differences(values,"shared_owner_channel_cooperative","shared_linear_channel_cooperative")
        gaps.append(dict(case_id=case["case_id"],kernel_medians_and_counters=values,controlled_differences=contrast,gemm_body=mechanisms))
        for record in rows[-len(values):]:
            record["actual"]["details"]["same_input_paired_differences"]=contrast
            record["actual"]["details"]["gemm_body"]=mechanisms
            record["analysis"] += (f" 同批寄存器 identity 的 GEMM 为 {scalar:.3f} µs，公共预测中 GEMM 占 {first:.3f} µs。"
                                   f"原生实现对边缘 CTA 的输出片段和末个 K 面板也执行 MMA，源码发射数 "
                                   f"{mechanisms['source_native_mma_wave_instructions']:,}，通用候选为 {generic_mma:,}。"
                                   f"寄存器加入后处理的实测差值 {fused-scalar:.3f} µs。")
            name = record["case_id"].removeprefix(case["case_id"] + "-")
            if op == "channel_projection" and "channel_cooperative" in name:
                direct = values[name.replace("channel_cooperative", "operator")]
                coop = values[name]
                record["analysis"] += (f" 固定相同写回线程，每 CTA 协作读通道后，全局读从 "
                                       f"{direct['global_load_requests']:,} 降至 {coop['global_load_requests']:,}，"
                                       f"核体从 {direct['body_us']:.3f} 变为 {coop['body_us']:.3f} µs。")
    out=dict(round_id=destination.stem,device=raw["device"],captured_at=raw["captured_at"],description="固定 GEMM 后逐项比较 BF16 舍入、共享交接、写回映射及通道参数读取",
             raw=str(raw_path),compiler=str(archive),count_forecast=str(before_path),comparisons=gaps,
             count_reference_at=before["created_at"],
             notes=["发射数参考在设备采集启动后、本机收到原始结果前生成。源码耗时预测沿用更早的 81947 事前记录。",
                    "每个布局均有相同 GEMM 与相同写回映射的 identity 基线。寄存器直接写出与同所有者 shared 控制保留原有 MMA 输出位置。",
                    "同所有者和线性写回均强制经共享内存并使用相同的两次 CTA 屏障。通道协作读取在原有屏障内完成，输出线程映射不变。",
                    "时间取 11 次轮转的 Kineto 核体中位数；差额为两个中位数相减。各 PMU 事件另行测量。"],cases=rows)
    destination.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    for command,names in (("counts",("manifest","plans","output")),("score",("raw","compiler","before","output"))):
        p=sub.add_parser(command)
        for name in names:p.add_argument(name,type=Path)
    args=parser.parse_args()
    if args.action=="counts":prerecord(args.manifest,args.plans,args.output)
    else:score(args.raw,args.compiler,args.before,args.output)
