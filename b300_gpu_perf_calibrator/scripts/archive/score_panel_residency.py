"""Report same-binary intra-kernel BSM reuse as clocks and whole-launch sector observations."""
import argparse
import re
from statistics import median
import tarfile

from score_diverse_operator_round import measured
from score_transient_probes import dist
from source_operator_round import ROOT, fingerprint, read_json, write_json

ROUND = "panel-residency-98630"
EVIDENCE = ROOT / "build/operator_evidence"


def wave_waits(clock_runs):
    """Each CTA contributes one first-wave sample. Subtract clocks only within this same wave."""
    samples = []
    for run in clock_runs:
        ctas = []
        for rounds in run:
            ctas.append([{"issue_cycles": issue, "begin_to_ready_cycles": ready,
                          "post_issue_wait_cycles": ready - issue, "start_offset_cycles": offset}
                         for offset, issue, ready in rounds])
        samples.append(ctas)
    keys = samples[0][0][0].keys()
    profiles = []
    for i in range(8):
        per_rep = {k: [median(row[i][k] for row in run) for run in samples] for k in keys}
        profiles.append({"round": i + 1, **{k: dist(v) for k, v in per_rep.items()}})
    phase_change = []
    later_wait = []
    for run in samples:
        later_ctas = [median(row[i]["post_issue_wait_cycles"] for i in range(1,8)) for row in run]
        phase_change.append(median(row[0]["post_issue_wait_cycles"] - l for row, l in zip(run, later_ctas)))
        later_wait.append(median(later_ctas))
    return {"per_round_first_wave": profiles, "later_round_wait_cycles": dist(later_wait),
            "within_cta_first_minus_later_wait_cycles": dist(phase_change),
            "clock_aggregation": "每次调用先在各 CTA 的首 wave 间取中位数，再汇总七次调用。后七轮取每 CTA 的中位数。"
                                 "首轮减后七轮使用同一次调用、同一 CTA 的设备时钟。两个地址条件各自独立采样。"}


def report(raw, archive=None):
    compiler, symbols = {}, {}
    if archive:
        with tarfile.open(archive) as tar:
            for member in tar.getmembers():
                name = member.name.removeprefix("./")
                if name in raw["compiled_sha256"]:
                    content = tar.extractfile(member).read()
                    sha = fingerprint(content)
                    if sha != raw["compiled_sha256"][name]:
                        raise ValueError(f"Capture and archived {name} differ")
                    compiler[name] = sha
                    if name.endswith(".ll"):
                        definitions = re.finditer(r"(?ms)^define protected metaxgpu_kernel void "
                                                  r"@(_Z9residencyILi(\d+)ELb(\d)E[^ (]+)\(.*?^}", content.decode())
                        for match in definitions:
                            body = match.group()
                            symbols[f"{match[2]}t-clock{match[3]}"] = {
                                "symbol": match[1], "runtime_stride": "%panel_stride" in body,
                                "bsm_calls": body.count("call <4 x i32> @llvm.mxc.ldg.predicator.bsm"),
                                "arrive_calls": body.count("call void @llvm.mxc.arrive("),
                                "barrier_calls": body.count("call void @llvm.mxc.barrier("),
                                "volatile_u32_shared_load_sites": body.count("load volatile i32, ptr addrspace(3)"),
                            }
    cases, summaries = [], []
    for pair in raw["cases"]:
        threads, grid = pair["threads"], pair["blocks"]
        clocks, observed = {}, {}
        for mode, variant in pair["variants"].items():
            observed[mode] = measured(variant)
            clocks[mode] = wave_waits(variant["clock_runs"])
        summary = {"threads": threads, "grid": grid}
        for mode, variant in pair["variants"].items():
            sdk = variant["pmu"]["sdk_counts"]
            summary[mode] = {
                "body_us": median(observed[mode]["samples_us"]),
                "first_wait_cycles": clocks[mode]["per_round_first_wave"][0]["post_issue_wait_cycles"]["median"],
                "later_wait_cycles": clocks[mode]["later_round_wait_cycles"]["median"],
                "within_cta_first_minus_later_cycles": clocks[mode]["within_cta_first_minus_later_wait_cycles"]["median"],
                "wave_request_prior": variant["expected_wave_bsm_requests"], "sdk_counts": sdk,
                "raw_event_medians": {k: v["median_total"] for k, v in variant["pmu"]["events"].items()},
            }
        same, disjoint = summary["same_panel"], summary["disjoint_panels"]
        keys = same["sdk_counts"].keys() & disjoint["sdk_counts"].keys()
        summary["disjoint_minus_same"] = {
            "body_us": disjoint["body_us"] - same["body_us"],
            "first_wait_cycles": disjoint["first_wait_cycles"] - same["first_wait_cycles"],
            "later_wait_cycles": disjoint["later_wait_cycles"] - same["later_wait_cycles"],
            "sdk_count_change": {k: disjoint["sdk_counts"][k] - same["sdk_counts"][k] for k in sorted(keys)}}
        summaries.append(summary)
        for mode, variant in pair["variants"].items():
            actual = observed[mode]
            paired = "same_panel" if mode == "disjoint_panels" else "disjoint_panels"
            def lane_events(which):
                lane = "同一面板" if which == "same_panel" else "八个不同面板"
                return [{**event, "lane_name": lane + " · 未插桩"} for event in observed[which]["events"]]
            actual["events"] = lane_events(mode)
            actual["comparison_events"] = lane_events(paired)
            m = summary[mode]
            actual["details"].update({
                "counters": variant["pmu"]["sdk_counts"], "raw_event_medians": m["raw_event_medians"],
                "pmu_issues": variant["pmu"]["issues"], "logical_wave_requests": variant["expected_wave_bsm_requests"],
                "unique_source_bytes": variant["unique_source_bytes"], "all_words_correct": variant["checksum_matches_all_words"],
                "first_wave_clocks": clocks[mode], "comparison": summary,
            })
            name = "反复读取同一面板" if mode == "same_panel" else "依次读取八个面板"
            cases.append({
                "case_id": f"{threads}t-{grid}cta-{mode}", "op": name, "shapes": [grid, 8, threads, 4], "dtype": "uint32",
                "actual": actual, "prediction": {"events": [], "predicted_us": None, "policy": {
                    "每 CTA 投递": "8 轮，每 lane 16 B，每 wave 每轮一个 BSM 请求",
                    "启动前读过的独立缓冲区 (B)": raw["sweep_bytes"], "预计全局读请求": m["wave_request_prior"]}},
                "analysis": (f"{name}，预计每核发出 {m['wave_request_prior']} 条 wave 全局读请求，MCPTI 实测 "
                             f"{m['sdk_counts'].get('global_load_requests','未采到')}。从发出后到整 CTA 就绪，"
                             f"首轮 {m['first_wait_cycles']:g} 周期，后七轮 {m['later_wait_cycles']:g} 周期。"
                             f"未插桩核体中位数为 {m['body_us']:.3f} µs。"),
            })
    pieces = [f"{p['threads']} 线程 × {p['grid']} CTA 在不复用时，全局读请求差 "
              f"{p['disjoint_minus_same']['sdk_count_change'].get('global_load_requests', '未采到')}，"
              f"FB 读事务差 {p['disjoint_minus_same']['sdk_count_change'].get('dram_read_transactions','未采到')}，"
              f"后七轮等待中位数差 {p['disjoint_minus_same']['later_wait_cycles']:+g} 周期" for p in summaries]
    return {"round_id": ROUND, "device": raw["device"], "description": "。".join(pieces) + "。",
            "input_layout": {"device_input": "flat contiguous uint32 buffer, Vec view in the kernel",
                             "first_attempt": "四维张量在 MACA 上传后，实际读取次序与 NHWC 相符。根据 NHWC 从输入反推，"
                                              "CTA 0 的 lane 0、1、2、3、64 校验和依次为 25600、91136、25632、91168、24576，"
                                              "与首次失配均相等。正式采集先在 CPU 展平再上传，逐行对照独立 CPU 四字和。"},
            "notes": ["首轮的源地址相同，所有 CTA 各有八块互不重叠的源面板。唯一变化是运行时面板步幅。"
                      "每轮 BSM 加载、arrive、CTA 就绪屏障、跨 wave 消费四字及复用屏障相同。",
                      "首 wave 的 post_issue_wait 包含 BSM 等待、其余 wave 就绪与 CTA 同步。"
                      "MCPTI 单独重放未插桩的整核，不能将总事务分配到任何一轮，也不能从该差值确定独立 HBM 时延。"],
            "capture": {k: v for k, v in raw.items() if k != "cases"}, "archived_files": compiler, "target_llvm_static_call_sites": symbols,
            "paired_conditions": summaries, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", action="store_true")
    args = parser.parse_args()
    archive = EVIDENCE / (ROUND + "-compiler.tgz")
    raw_path = EVIDENCE / (ROUND + "-raw.json.gz")
    data = report(read_json(raw_path), archive if archive.exists() else None)
    data["capture"]["raw_file"] = raw_path.name
    data["capture"]["raw_sha256"] = fingerprint(raw_path.read_bytes())
    write_json(ROOT / "build/operator_rounds" / (ROUND + ".json"), data)
    if args.journal:
        path = EVIDENCE / "iteration-journal.json"
        journal = read_json(path)
        journal.pop(ROUND, None)
        write_json(path, {ROUND: data["description"], **journal})
    print(data["description"])
