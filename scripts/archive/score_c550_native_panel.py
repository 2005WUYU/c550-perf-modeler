"""Attach native wave-level measurements to the same source forecast used for Triton."""
import argparse
import gzip
import hashlib
import json
import math
import re
import tarfile
from pathlib import Path
from statistics import median

from score_operator_choices import timeline
from perf_modeler.core.matrix_cache_lines import _two_dimensional
from perf_modeler.schemas.profile_schema import HardwareProfile


def packed_active_waves(rows, start, tile, span, use_xor):
    """Count waves having an active vector lane in one operand's cooperative load."""
    vectors = tile // 8
    mask = (vectors & -vectors) - 1 if use_xor else 0
    active = set()
    for row in range(rows):
        for physical in range(vectors):
            logical = physical ^ (row & mask)
            if start + 8 * logical + 7 < span:
                active.add((row * vectors + physical) // 64)
    return len(active)


def scheduled_reads(m, n, k, config):
    tm, tn, tk, _, _, _, use_xor, _, _ = config[:9]
    if k % 8:
        return None  # Misaligned K rows also use scalar tail instructions.
    total = 0
    for i in range(0, m, tm):
        for j in range(0, n, tn):
            for start in range(0, k, tk):
                total += packed_active_waves(min(tm, m - i), start, tk, k, use_xor)
                total += packed_active_waves(min(tn, n - j), start, tk, k, use_xor)
    return total


def compiler_facts(path):
    with tarfile.open(path) as archive:
        text = archive.extractfile("native-panel.ll").read().decode()
        binary_sha = hashlib.sha256(archive.extractfile("native-panel.so").read()).hexdigest()
    functions = re.findall(r'^define [^\n]*?@(_Z12native_panel[^ (]+)\([^\n]*\)[^\n]*\{(.*?)^\}',
                           text, re.M | re.S)
    index = {}
    for symbol, body in functions:
        config = tuple(int(v) for v in re.findall(r'L[ib](\d+)E', symbol))
        calls = re.findall(r'call [^\n]*?@(llvm\.mxc\.[^(]+)\(', body)
        key = config + (0,) * (12 - len(config))
        index[key] = dict(symbol=symbol, binary_sha256=binary_sha, artifact=str(path),
                             evidence_level="MACA target LLVM",
                             static_call_sites={op: calls.count(op) for op in (
                                 "llvm.mxc.mma.f32.16x16x2bf16", "llvm.mxc.ldg.predicator.bsm.v4i32",
                                 "llvm.mxc.barrier", "llvm.mxc.arrive")},
                             loop_metadata_branches=[l.strip() for l in body.splitlines() if "!llvm.loop" in l])
    return index


def lowering_facts(impl, compiler, m, n, k, profile):
    cfg = impl["configuration"]
    key = tuple(cfg) + (0,) * (12 - len(cfg))
    tm, tn, tk, threads, stages = cfg[:5]
    slots = math.ceil(tm / 16) * math.ceil(tn / 16)
    waves = threads // 64
    ctas = math.ceil(m / tm) * math.ceil(n / tn)
    panels = math.ceil(k / tk)
    # The native kernel masks output stores at an edge. The MMA owner guard only
    # tests the fragment index within its CTA and still executes padded fragments.
    mma = ctas * panels * slots * (tk // 16)
    barriers = ctas * panels * (2 if stages == 1 else 1)
    # This realization reads two contiguous BF16 matrices, x[M,K] and w[N,K].
    # Device allocation alignment and matrix row strides are part of the native contract.
    line = profile.quota.cache_line_bytes
    left = _two_dimensional(m, k, tm, tk, 1, k * 2, 2, 2, line, 0)
    right = _two_dimensional(n, k, tn, tk, 1, k * 2, 2, 2, line, 0)
    footprints = [x * math.ceil(n / tn) + y * math.ceil(m / tm) for x,y in zip(left,right)]
    pmu = impl["pmu"]
    raw_ranges = {name: [min(values), max(values)] for name, counter in pmu["events"].items()
                  if name.startswith(("fb_subp", "l2_subp"))
                  and (values := [sample["total"] for sample in counter["samples"]])}
    invocations = impl["invocations"]
    return dict(target_compiler=compiler[key],
                main_operand_line_footprint={"line_bytes": line, "adjacent_k_retained": footprints[0],
                                             "independent_k_panels": footprints[1], "row_strides_bytes": [2*k,2*k],
                                             "input_dtype": "bf16", "base_alignment_bytes": line,
                                             "scope": "Within one CTA, sum across operand panels and isolated CTAs"},
                ctas=ctas, waves_per_cta=waves,
                mma_owner_waves_per_cta=min(waves, slots), k_panels_per_cta=panels,
                source_scheduled_mma_wave_instructions=mma, source_scheduled_cta_barriers=barriers,
                source_scheduled_wave_barrier_arrivals=barriers * waves,
                source_scheduled_cta_arrive_waits=ctas * panels,
                main_kernel_median_us=median(t[0]["duration_us"] for t in invocations),
                per_kernel_median_us=[median(t[i]["duration_us"] for t in invocations)
                                      for i in range(len(invocations[0]))],
                independent_counter_replay_ranges=raw_ranges)


def compare_fixed_schedules(rows):
    for suffix in ("", "_static"):
        a = rows.get("selected" + suffix)
        if a is None:
            continue
        for other in ("previous", "alternate_k_panel"):
            b = rows.get(other + suffix)
            if b is None:
                continue
            ad, bd = (r["actual"]["details"] for r in (a, b))
            fa, fb = ad["lowering"], bd["lowering"]
            changed = [i for i, (x,y) in enumerate(zip(ad["configuration"], bd["configuration"])) if x != y]
            if changed not in ([2], [3]):
                continue
            old, new = ((b, a) if changed == [3] else (a, b))
            od, nd = (r["actual"]["details"] for r in (old, new))
            of, nf = od["lowering"], nd["lowering"]
            oi, ni = od["counters"]["inst_executed"], nd["counters"]["inst_executed"]
            reads = [r["active_vector_load_waves"] for r in (od, nd)]
            if changed == [3]:
                note = (f"每 CTA 从 {of['waves_per_cta']} 增到 {nf['waves_per_cta']} 个 wave，"
                        f"承担 MMA 的仍是 {nf['mma_owner_waves_per_cta']} 个。两次均发射 "
                        f"{nf['source_scheduled_mma_wave_instructions']:,} 条 wave MMA，主核活跃向量读均为 {reads[1]:,}。"
                        f"整核动态指令从 {oi:,} 变为 {ni:,}，增加的指令属于 MMA 以外的工作，"
                        f"主核中位数分别为 {of['main_kernel_median_us']:.3f} 和 {nf['main_kernel_median_us']:.3f} µs。")
            else:
                preds = [r["prediction"]["events"][0]["details"] for r in (old, new)]
                ir = [d["target_compiler"] for d in (of,nf)]
                note = (f"固定行列块、线程、搬运引擎和输出分配，K 分块从 {od['configuration'][2]} 变为 {nd['configuration'][2]}。"
                        f"主核中位数 {of['main_kernel_median_us']:.3f}→{nf['main_kernel_median_us']:.3f} µs。"
                        f"每 CTA 的 K 面板 {of['k_panels_per_cta']}→{nf['k_panels_per_cta']}，"
                        f"全网格块级屏障 {of['source_scheduled_cta_barriers']:,}→{nf['source_scheduled_cta_barriers']:,}，"
                        f"全网格 wave MMA 为 {of['source_scheduled_mma_wave_instructions']:,} 和 {nf['source_scheduled_mma_wave_instructions']:,}。"
                        f"主核活跃向量读 {reads[0]:,}→{reads[1]:,}，整次调用动态指令 {oi:,}→{ni:,}。"
                        f"模型估计访存 {preds[0]['mem_net_us']:.3f}→{preds[1]['mem_net_us']:.3f} µs，"
                        f"流水首尾 {preds[0]['pipe_fill_drain_us']:.3f}→{preds[1]['pipe_fill_drain_us']:.3f} µs。")
                if ir[0]["loop_metadata_branches"] and not ir[1]["loop_metadata_branches"]:
                    note += "前一实现的目标 LLVM 保留循环回边，后一实现已完全展开。"
                lines_old, lines_new = of["main_operand_line_footprint"], nf["main_operand_line_footprint"]
                note += (f"按 {lines_old['line_bytes']} B 缓存行，同一 CTA 的相邻 K 面板若保留已读行，"
                         f"两端分别触及 {lines_old['adjacent_k_retained']:,} 和 {lines_new['adjacent_k_retained']:,} 行；"
                         f"若每个面板独立取行，则为 {lines_old['independent_k_panels']:,}→{lines_new['independent_k_panels']:,} 行。")
                note += ("同一请求数可以覆盖不同扇区。扇区计数分子分区独立重放，可在详情查看三次取值范围。"
                         "本轮没有每个等待点的停顿周期，无法把核时差分摊给屏障、地址指令和缓存访问。")
            for item in (a,b):
                item["analysis"] += " " + note


def score(raw_path, plans_path, destination, round_id, compiler_path=None):
    with gzip.open(raw_path, "rt") as stream:
        raw = json.load(stream)
    plans = json.loads(plans_path.read_bytes())
    if hashlib.sha256(plans_path.read_bytes()).hexdigest() != raw["plan_sha256"]:
        raise ValueError("Capture was made with a different set of strategies")
    if compiler_path is None and round_id == "native-static-79143":
        compiler_path = raw_path.with_name(round_id + "-compiler.tgz")
    compiler = compiler_facts(compiler_path) if compiler_path else {}
    profile = HardwareProfile.load_json(str(Path(__file__).resolve().parents[1] / "profiles/c550_operator_profile.json"))
    sector_path = raw_path.with_name("native-sector-control-79143.json.gz")
    sector = None
    if round_id == "native-static-79143" and sector_path.is_file():
        with gzip.open(sector_path, "rt") as stream:
            sector = json.load(stream)
    cases, ranking = [], []
    for case in raw["cases"]:
        contract = case["contract"]
        (m, k), (n, _) = [spec["shape"] for spec in contract["inputs"].values()]
        implementations = case["implementations"]
        selected = implementations["selected"]["plan"]
        medians, valid, rows = {}, [], {}
        for name, impl in implementations.items():
            events = impl["invocations"]
            samples = [sum(event["duration_us"] for event in trial) for trial in events]
            medians[name] = middle = median(samples)
            representative = min(range(len(events)), key=lambda i: abs(samples[i] - middle))
            counts = impl["pmu"]["sdk_counts"]
            details = {"counters": counts, "pmu": impl["pmu"], "compiler": raw["compiler"],
                       "raw": str(raw_path), "output_buffer": "preallocated"}
            pred = timeline(impl.get("plan", selected))
            if name == "mcblas":
                pred["policy"]["对照"] = "显示同一算子的所选硬件策略预测；此条真机轨迹为 mcBLAS。"
                summary = f"同批输入上，mcBLAS 设备核累计中位数 {middle:.3f} µs。"
            else:
                config = impl["configuration"]
                quality = impl["accuracy"]
                if all(quality[flag] for flag in ("matches_contract", "allclose_eager", "allclose_fp64")):
                    valid.append(name)
                expected = scheduled_reads(m, n, k, config)
                details.update(numerics=quality, configuration=config, active_vector_load_waves=expected)
                if compiler:
                    details["lowering"] = lowering_facts(impl, compiler, m, n, k, profile)
                    if (sector and sector["library_sha256"] == raw["compiler"]["binary_sha256"]
                            and sector["shape_mnk"] == [m,n,k]):
                        variant = ("static" if len(config) == 12 else "dynamic") + f"_k{config[2]}"
                        details["independent_sector_control"] = {
                            "round_id": "native-sector-control-79143", "cases": [variant + "-hot", variant + "-flushed"],
                            "scope": "仅同一二进制的主 GEMM，逐轮随机顺序、独立热/刷缓存、各自配对空窗"}
                summary = (f"同一分块的 MACA 原生实现实测 {middle:.3f} µs，事前预测 {pred['predicted_us']:.3f} µs。"
                           f"主矩阵核按向量读取的活跃掩码计算为 {expected} 次，完整调用 PMU global_load_requests 为 "
                           f"{counts.get('global_load_requests')}。输出与 FP64 参考经 BF16 舍入后有 "
                           f"{quality['differing_values_fp64']} 个元素不同。")
            cases.append({"case_id": case["case_id"] + "-" + name, "contract": contract,
                          "op": "BF16 GEMM · " + name, "dtype": "bf16", "shapes": [[m,k],[n,k]],
                          "actual": {"samples_us": samples, "events": events[representative], "details": details},
                          "prediction": pred, "analysis": summary})
            rows[name] = cases[-1]
        if compiler:
            compare_fixed_schedules(rows)
        ranking.append({"case_id": case["case_id"], "median_us": medians, "numerically_valid": valid,
                        "fastest_valid_native": [key for key in valid if medians[key] == min(map(medians.get, valid))]})
    for case in cases:
        if case["actual"]["details"].get("independent_sector_control"):
            case["analysis"] += " 同一二进制的纯主核、热/刷缓存和配对空窗详见 native-sector-control-79143。"
    description = ("相同执行策略、输入、输出和网格，比较运行时传入 M/N/K 与依据输入签名在编译期展开。"
                   if round_id == "native-static-79143" else
                   "两组新投影按事前选出的分块以 MACA C++ 实现，使用原生 BF16 MMA 和显式共享内存流水。")
    record = {"round_id": round_id, "device": raw["device"], "uuid": raw["uuid"],
              "captured_at": raw["started_at"], "planned_at": plans["created_at"],
              "description": description,
              "timing": "同一批输入和预分配的输出，交替正反序，各 11 次 Kineto 核时长。独立回放采集 MCPTI 计数。",
              "rank_results": ranking, "cases": cases}
    destination.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "plans", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--round-id", default="native-panel-79143")
    parser.add_argument("--compiler", type=Path)
    args = parser.parse_args()
    score(args.raw, args.plans, args.output, args.round_id, args.compiler)
