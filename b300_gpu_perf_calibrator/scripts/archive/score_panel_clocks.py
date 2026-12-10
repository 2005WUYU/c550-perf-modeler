"""Score C550 wave-local GEMM clocks and endpoint-calibrated dependent-loop controls."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import re
from statistics import median
import tarfile

PATHS = ("alu", "barrier", "ldg", "bsm", "bsm_barrier")
CONTRASTS = (("barrier", "alu"), ("bsm", "ldg"), ("bsm_barrier", "ldg"), ("bsm_barrier", "bsm"))
PHASE_NAMES = ("前置工作和首面板发起", "K 循环", "后处理及输出发起")
ROLE_NAMES = {"valid_owner": "有有效输出的 MMA wave", "masked_owner": "输出完全被遮罩的 MMA wave",
              "non_owner": "无 MMA 分片的 wave"}


def read_raw(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def compiler_sites(path, member):
    with tarfile.open(path) as archive:
        ir = archive.extractfile(member).read().decode()
    result = {}
    kernels = re.findall(r"^define [^\n]*metaxgpu_kernel void @([^ (]+)[^\n]*\{\n(.*?)^\}",
                         ir, re.MULTILINE | re.DOTALL)
    for symbol, body in kernels:
        intrinsic_names = re.findall(r"call[^\n]*?@(llvm\.(?:readcyclecounter|mxc\.(?:arrive|barrier|ldg[^ (]*|mma[^ (]*)))\(", body)
        sites = dict(Counter(intrinsic_names))
        sites["volatile_global_load_sites"] = len(re.findall(r"load volatile [^\n]+ ptr addrspace\(1\)", body))
        sites["volatile_shared_load_sites"] = len(re.findall(r"load volatile [^\n]+ ptr addrspace\(3\)", body))
        result[symbol] = sites
    return result


def kernel_events(invocations):
    events = []
    for invocation in invocations:
        event, = invocation
        if event["details"]["kind"] != "kernel":
            raise ValueError(f"Expected a single device kernel, saw {event['name']}")
        events.append(event)
    return events


def nearest_event(events):
    center = median(event["duration_us"] for event in events)
    return min(events, key=lambda event: abs(event["duration_us"] - center))


def overhead_table(implementations, placement):
    values = {}
    for probe in ("plain", "outer", "inner"):
        events = kernel_events(implementations[f"{placement}_{probe}"]["invocations"])
        times = [event["duration_us"] for event in events]
        values[probe] = {"kineto_median_us": median(times), "samples_us": times,
                         "registers_per_thread": events[0]["details"]["registers per thread"]}
    plain = values["plain"]["kineto_median_us"]
    for record in values.values():
        record["minus_plain_us"] = round(record["kineto_median_us"] - plain, 6)
    return values


def wave_role(config, block, wave):
    """CTA swizzle, ping-pong ownership and output mask from panel-clock.cu."""
    tm, tn, _, threads, _, group = config[:6]
    m, n = config[9:11]
    pingpong = config[13]
    mt, nt = math.ceil(m / tm), math.ceil(n / tn)
    first_m = (block // (group * nt)) * group
    group_rows = min(group, mt - first_m)
    in_group = block % (group * nt)
    origin_m = (first_m + in_group % group_rows) * tm
    origin_n = in_group // group_rows * tn
    waves = threads // 64
    half = math.ceil(waves / 2)
    owner = (wave % half) * 2 + wave // half if pingpong and waves % 2 == 0 else wave
    rm, cn = math.ceil(tm / 16), math.ceil(tn / 16)
    fragments = list(range(owner, rm * cn, waves))
    valid = any(origin_m + 16 * (tile // cn) < m and origin_n + 16 * (tile % cn) < n
                for tile in fragments)
    role = ("valid_owner" if valid else "masked_owner") if fragments else "non_owner"
    return role, {"cta": block, "wave": wave, "output_tile_origin_mn": [origin_m, origin_n],
                  "mma_fragments_owned": fragments, "prefetch_group": "early" if not pingpong or wave < half else "late"}


def local_deltas(stamps):
    start, ready, after_k, finish, arrive, barrier, early_work = stamps
    return {"prologue": ready-start, "k_loop": after_k-ready, "epilogue": finish-after_k,
            "total": finish-start, "sum_arrive": arrive, "sum_cta_barrier": barrier,
            "sum_early_load_shared_reads_mma": early_work,
            "unbracketed_k": after_k-ready-arrive-barrier-early_work}


def local_cases(case, implementation, probe, clocks, rates, overhead, llvm, reference_ids):
    """Choose an actual wave and launch for the timeline; never splice quantiles into a timeline."""
    cfg = implementation["config"]
    kineto = kernel_events(implementation["invocations"])
    groups = defaultdict(list)
    for block, waves in enumerate(clocks[0]):
        for wave in range(len(waves)):
            role, identity = wave_role(cfg, block, wave)
            launches = [local_deltas(repeat[block][wave]) for repeat in clocks]
            groups[role].append((identity, launches))

    samples = []
    for role, records in groups.items():
        # Anchor all four probes/placements to one physical identity selected on register_outer.
        centers = [median(s["total"] for s in series) for _, series in records]
        center = median(centers)
        if role not in reference_ids:
            index = min(range(len(records)), key=lambda i: abs(centers[i] - center))
            ref = records[index][0]
            reference_ids[role] = (ref["cta"], ref["wave"])
        index = next(i for i, (identity, _) in enumerate(records)
                     if (identity["cta"], identity["wave"]) == reference_ids[role])
        identity, series = records[index]
        rep = min(range(len(series)), key=lambda i: abs(series[i]["total"] - centers[index]))
        stamped = clocks[rep][identity["cta"]][identity["wave"]]
        stage_values = series[rep]
        units = "该 wave 的 clock64 刻度"
        info = {"样本": rep, **identity, "换算 ticks/µs": rates}
        timeline = []
        for i, name in enumerate(PHASE_NAMES):
            details = dict(info)
            if i == 1 and probe == "inner":
                details["K 循环内分段累计（各次迭代求和）"] = {
                    k: stage_values[k] for k in ("sum_arrive", "sum_cta_barrier", "sum_early_load_shared_reads_mma", "unbracketed_k")}
                details["单位"] = units
            timeline.append({"name": name, "lane_name": f"CTA {identity['cta']} · wave {identity['wave']} 局部时钟", "start_us": (stamped[i] - stamped[0])/rates,
                             "duration_us": (stamped[i+1] - stamped[i])/rates, "details": details})
        keys = list(series[0]) if probe == "inner" else ("prologue", "k_loop", "epilogue", "total")
        distribution = {key: median(s[key] for _, launches in records for s in launches) / rates for key in keys}
        details = {"展示范围": "单次发射、单 CTA、同一硬件 wave 的连续局部时段",
                   "两个时间原点": "Kineto 与局部时钟取自独立发射，各自从 0 开始，不能据此对齐整核内的绝对偏移。",
                   "真实 wave": identity, "代表发射编号（从 0 开始）": rep, "同角色 wave 数/次": len(records),
                   "同角色（所有 wave × 7 次）各时段独立中位数 µs": distribution,
                   "同一展示 wave 七次的分段时钟刻度": [{k: s[k] for k in keys} for s in series],
                   "整核 Kineto（13 次，含插桩）": overhead, "目标 LLVM 调用点": llvm,
                   "设备输出满足源码容差": implementation["matches_eager"]}
        placement = "shared" if cfg[12] else "register"
        span_text = f"此 wave 的 K 循环耗时 {stage_values['k_loop']/rates:.3f} µs，后处理及写指令发起耗时 {stage_values['epilogue']/rates:.3f} µs。"
        if probe == "inner":
            span_text += (f"K 循环内 arrive 区间合计 {stage_values['sum_arrive']/rates:.3f} µs，"
                          f"CTA barrier 区间合计 {stage_values['sum_cta_barrier']/rates:.3f} µs。"
                          "每段含时钟读取，等待计时也受同 CTA 其他 wave 的到达时间影响。")
        samples.append({"case_id": f"{case['case_id']}-{placement}-{probe}-{role}",
                        "op": f"{case['contract']['op']} · {placement} {probe} · {ROLE_NAMES[role]}的局部时序",
                        "shapes": [v["shape"] for v in case["contract"]["inputs"].values()],
                        "dtype": "bf16", "contract": case["contract"], "analysis": span_text,
                        "actual": {"events": [nearest_event(kineto)], "samples_us": [e["duration_us"] for e in kineto],
                                   "wave_phases": timeline, "details": details},
                        "prediction": {"predicted_us": None, "events": [], "policy": {"范围": "Kineto 整核与设备内单 wave 的 clock64 观测分别取零"}}})
    return samples


def score_phases(raw, paths, rate):
    kernels = compiler_sites(paths["compiler"], "panel-clock.ll")
    cases = []
    source_ids = {}
    for case in raw["cases"]:
        impls = case["implementations"]
        reference_ids = {}
        for placement in ("register", "shared"):
            overhead = overhead_table(impls, placement)
            for probe in ("plain", "outer", "inner"):
                impl = impls[f"{placement}_{probe}"]
                cfg = impl["config"]
                # The local source instantiates integer shapes and bools in a fixed template order.
                args = "".join(f"L{'b' if i in (6,7,12,13) else 'i'}{int(v)}E" for i, v in enumerate(cfg))
                symbol, = [sym for sym in kernels if f"native_panelI{args}E" in sym]
                llvm = {"symbol": symbol, "sites": kernels[symbol]}
                if probe != "plain":
                    cases.extend(local_cases(case, impl, probe, impl["clock_samples"], rate, overhead, llvm, reference_ids))
                    continue
                source_ids[f"{case['case_id']}-{placement}"] = overhead
                events = kernel_events(impl["invocations"])
                cases.append({"case_id": f"{case['case_id']}-{placement}-plain", "op": f"{case['contract']['op']} · {placement} 无插桩整核",
                              "contract": case["contract"], "shapes": [v["shape"] for v in case["contract"]["inputs"].values()],
                              "dtype": "bf16", "actual": {"events": [nearest_event(events)],
                              "samples_us": overhead["plain"]["samples_us"], "details": {"整核插桩开销": overhead, "目标 LLVM": llvm,
                              "设备输出满足源码容差": impl["matches_eager"]}}, "analysis": "图中为单次完整 Kineto 核活动。旁表给出 plain、outer、inner 的独立 13 次计时，局部时段见对应 wave 样本。",
                              "prediction": {"predicted_us": None, "events": [], "policy": {"范围": "Kineto 整核"}}})
    forecasts = json.loads(paths["plans"].read_bytes())
    original = json.loads(paths["prior_round"].read_bytes())
    prior_rows = {c["case_id"]: c for c in original["cases"]}
    plans = {c["case_id"]: c["implementations"] for c in forecasts["cases"]}
    for sample in cases:
        key = sample["case_id"]
        if not key.endswith(("-valid_owner", "-plain")):
            continue
        prefix = sample["contract"]["case_id"]
        candidate = "same_tile_shared" if key.startswith(prefix + "-shared-") else "selected"
        old_id = f"{prefix}-{candidate}"
        old = prior_rows[old_id]["prediction"]
        saved = plans[prefix][candidate]
        assert old["predicted_us"] == saved["device_body_us"]
        sample["prediction"] = {**old, "policy": {**old["policy"], "事前轮次及用例": "epilogue-81947 / " + old_id,
                                "预测时间": forecasts["created_at"], "同轴口径": "模型估计未插桩整核。局部硬件 wave 从独立起点计时，模型仅给出整个融合核体。"}}
        local = sample["actual"].get("wave_phases")
        if local:
            k_span = local[1]["duration_us"]
            sample["analysis"] += (f" 同一实现事前预测整个未插桩核体 {old['predicted_us']:.3f} µs，"
                                   f"该代表 wave 插桩后的 K 循环已用 {k_span:.3f} µs。")
    diffs = [value["inner"]["minus_plain_us"] for value in source_ids.values()]
    return {"round_id": "phase-clock-93617", "device": raw["device"], "uuid": raw["uuid"], "captured_at": raw["captured_at"],
            "source": str(paths["raw"]), "compiler": str(paths["compiler"]), "calibration": str(paths["calibration"]), "forecast_source": str(paths["plans"]),
            "clock_ticks_per_us": rate,
            "description": f"C550 BF16 缩放与逐通道加法投影，各采集七次设备内时钟和十三次独立整核计时。内层插桩较无插桩增加 {min(diffs):.3f}–{max(diffs):.3f} µs。整核与同一 wave 的阶段时序分别取零，另叠加原事前整核预测。",
            "notes": ["plain 是独立 Kineto 整核。outer 与 inner 同时显示 Kineto 整核和一个真实 wave 在另次发射中的三个连续阶段。两条时间轴各自取零。每个 wave 有七次局部时间戳样本，所有实现各有十三次独立整核采样。",
                      "读取同一个 wave 的时钟消除跨 CTA 时钟原点问题。首段包含寻址与首面板发起，尾段包含结果处理及输出指令发起。结束点在写入时间戳前，硬件仍可能有在途写。",
                      "inner 的三类 K 内区间分别按迭代累计。第四类为剩余 K 循环时间，包括晚组面板发起、循环、时钟间隙及记账指令。原始文件没有每次迭代的时间戳，图中只画三个有先后边界的完整区间。",
                      "同一算子和角色四种插桩实现固定同一个 CTA、wave 编号。该编号按寄存器 outer 的七次中位数从同角色选取。各实现展示这个 wave 的七次样本中最接近其中位数的一次。归属依据实际 MACA 分片映射和输出边界。无 MMA 分片的 wave 仍可能发起面板搬运、参与屏障或在共享后处理中写输出。"],
            "kineto_overhead": source_ids, "cases": cases}


def endpoint_fit(times):
    """Use exactly the endpoint kernel medians; the middle trip count is held out."""
    slope = (times[109] - times[17]) / (109-17)
    pred = times[17] + slope * (61-17)
    return {"step17_us": times[17], "step109_us": times[109], "slope_ns_per_step": slope*1000,
            "step61_predicted_us": pred, "step61_observed_us": times[61],
            "step61_prediction_minus_observation_us": pred-times[61]}


def score_primitives(raw, paths):
    kernels = compiler_sites(paths["compiler"], "primitives.ll")
    cases = []
    groups = []
    for group in sorted(raw["cases"], key=lambda g: (g["grid"], g["threads"])):
        grid, threads = group["grid"], group["threads"]
        medians = {}
        trace = {}
        for path in PATHS:
            trace[path] = {t: kernel_events(group["invocations"][f"{path}/{t}"]) for t in (17, 61, 109)}
            medians[path] = {t: median(e["duration_us"] for e in events) for t, events in trace[path].items()}
        diff = {}
        for lhs, rhs in CONTRASTS:
            deltas = {t: medians[lhs][t] - medians[rhs][t] for t in medians[lhs]}
            diff[f"{lhs}-{rhs}"] = endpoint_fit(deltas)
        groups.append({"grid_ctas": grid, "waves_per_cta": threads//64, "block_threads": threads, "contrasts": diff})
        for path_id, path in enumerate(PATHS):
            actual = trace[path][61]
            fit = endpoint_fit(medians[path])
            symbol, = [sym for sym in kernels if f"dependentILi{threads}EL4Path{path_id}E" in sym]
            details = {"各步数的整核中位数 µs": medians[path],
                       "每种步数九次 Kineto 原始耗时 µs": {t: [e["duration_us"] for e in ev] for t, ev in trace[path].items()},
                       "本配置四个差分": diff, "目标 LLVM 调用点": kernels[symbol], "设备符号": symbol}
            cases.append({"case_id": f"grid{grid}-waves{threads//64}-{path}", "op": f"{path} · {grid} CTA · 每 CTA {threads//64} wave · 留出 61 步",
                          "dtype": "uint32", "shapes": [], "actual": {"events": [nearest_event(actual)],
                          "samples_us": [e["duration_us"] for e in actual], "details": details},
                          "prediction": {"predicted_us": fit["step61_predicted_us"],
                              "events": [{"name": "由 17/109 步端点预测的 61 步主核", "start_us": 0,
                                          "duration_us": fit["step61_predicted_us"]}], "policy": fit},
                          "analysis": (f"在同一配置的 17/109 步上估计斜率 {fit['slope_ns_per_step']:.2f} ns/步。"
                                       f"61 步整核预测 {fit['step61_predicted_us']:.3f} µs，实测 {fit['step61_observed_us']:.3f} µs。"
                                       "本配置四列差分另列在实测详情。")})
    errors = {f"{lhs}-{rhs}": max(abs(g["contrasts"][f"{lhs}-{rhs}"]["step61_prediction_minus_observation_us"]) for g in groups)
              for lhs, rhs in CONTRASTS}
    rate = raw["clock_ticks_per_us"]
    spin = {ticks: [e["duration_us"] for e in kernel_events(seq)] for ticks, seq in raw["spin_invocations"].items()}
    return {"round_id": "panel-primitives-93617", "device": raw["device"], "uuid": raw["uuid"],
            "captured_at": raw["captured_at"], "source": str(paths["raw"]), "compiler": str(paths["compiler"]),
            "description": (f"同一条热缓存依赖链比较寄存器读、BSM 和 CTA 屏障。在 1/104 CTA、每 CTA 1/2/4/8/16 wave 上"
                            f"用 17/109 步求斜率，单独验证 61 步。四种差分的最大留出绝对误差为 {max(errors.values()):.3f} µs。"),
            "notes": ["每个设备核一条依赖链。输入 uint32 全为 1，每个 lane 的前一步值决定后一步读地址。"
                      "重复访问 1 MiB 输入。两种读路径均执行 16 B 全局读，BSM 路径额外读取共享内存中的第一项；各路径最终递推结果相同。",
                      "barrier-alu 对比纯运算与加入 CTA 屏障。bsm-ldg 对比 BSM+arrive+共享读与寄存器读。"
                      "bsm_barrier-ldg 同时包含 CTA 屏障，bsm_barrier-bsm 只增加 CTA 屏障。所有差分均在同一 grid、block、迭代数下计算。",
                      "表内以各组九次 Kineto 主核时长中位数求差。在 17 和 109 步拟合直线，61 步只用于检验。"
                      "差分是此串行链的增量时间，GEMM 中可能有独立 MMA、重叠搬运和部分 wave 未执行 MMA。",
                      "spin 以 4,000 和 40,000 两个目标间隔各十三次 Kineto 整核中位数之差换算时钟。"],
            "clock_ticks_per_us": rate, "spin_median_us": {k: median(v) for k, v in spin.items()},
            "spin_samples_us": spin, "max_abs_heldout_residual_us": errors, "differential_slopes": groups, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, default=Path("build/operator_evidence"))
    parser.add_argument("--rounds-dir", type=Path, default=Path("build/operator_rounds"))
    args = parser.parse_args()
    def files(trial):
        return {"raw": args.evidence_dir / f"{trial}-93617-raw.json.gz",
                "compiler": args.evidence_dir / f"{trial}-93617-compiler.tgz"}
    primitive_paths = files("panel-primitives")
    primitive = score_primitives(read_raw(primitive_paths["raw"]), primitive_paths)
    phase_paths = {**files("phase-clock"), "calibration": primitive_paths["raw"],
                   "plans": args.evidence_dir / "epilogue-81947-plans.json",
                   "prior_round": args.rounds_dir / "epilogue-81947.json"}
    phase = score_phases(read_raw(phase_paths["raw"]), phase_paths, primitive["clock_ticks_per_us"])
    for output in (phase, primitive):
        destination = args.rounds_dir / (output["round_id"] + ".json")
        destination.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
