"""Attach same-input eager, native, geometry and physical-counter comparisons to the held-out round."""
import argparse
import json
import re
import tarfile
from pathlib import Path
from statistics import mean, median

from score_diverse_operator_round import score
from source_operator_round import read_json, write_json


def rank_movements(before_path, after_path):
    """Compare configuration ranks across the addition of an optional schema field."""
    def entries(case):
        positions = {}
        for rank, plan in enumerate(case["ranked"], start=1):
            geometry = {"stage_tile_sizes": [], **plan["strategy"]}
            positions[json.dumps(geometry, sort_keys=True)] = (rank, plan["device_body_us"])
        return positions

    old = {case["case_id"]: entries(case) for case in read_json(before_path)}
    summaries = {}
    for case in read_json(after_path):
        earlier = old[case["case_id"]]
        current = entries(case)
        shared = earlier.keys() & current.keys()
        summaries[case["case_id"]] = {
            "ranked_before": len(earlier), "ranked_after": len(current), "same_strategies": len(shared),
            "changed_rank": sum(earlier[key][0] != current[key][0] for key in shared),
            "changed_body_estimate": sum(earlier[key][1] != current[key][1] for key in shared),
            "ranking_scope": "比较同一组求解器配置在各自事前清单中的位置。旧版缺省的逐阶段 tile 视为空表。编译实现的变化另列实测。",
        }
    return summaries


def comparison(measured):
    actual = measured["actual"]
    counts = actual["details"]["counters"]
    return {"kernel_symbols": [s["name"] for s in actual["events"]],
            "physical_launches": len(actual["events"]), "samples": len(actual["samples_us"]),
            "median_body_us": median(actual["samples_us"]), "range_us": [min(actual["samples_us"]), max(actual["samples_us"])],
            "global_load_requests": counts.get("global_load_requests"), "global_store_requests": counts.get("global_store_requests"),
            "instructions_executed": counts.get("inst_executed")}


def indexed_lowering(archive):
    """Static target-LLVM sites for old value/index pairs and monotone integer keys."""
    with tarfile.open(archive) as tar:
        ir = tar.extractfile("diverse-tiles.ll").read().decode()
    summaries = {}
    for symbol, body in re.findall(r"(?ms)^define [^\n]*?@([^ (]+)\([^\n]*?\) [^\n]*?\{\n(.*?)\n\}", ir):
        if "indexed_row_max" not in symbol and "wave_indexed_max" not in symbol:
            continue
        summaries[symbol] = {
            "fp_compare_sites": len(re.findall(r"= fcmp ", body)),
            "integer_compare_sites": len(re.findall(r"= icmp ", body)),
            "select_sites": len(re.findall(r"= select ", body)),
            "warp_shuffle_sites": len(re.findall(r"call[^\n]*?@llvm\.mxc\.bsm\.bpermute\(", body)),
            "cta_barrier_sites": len(re.findall(r"call[^\n]*?@llvm\.mxc\.barrier\(", body)),
            "global_load_sites": len(re.findall(r"= load [^\n]*?ptr addrspace\(1\)", body)),
            "scope": "实际被调用的设备函数中静态目标 LLVM 指令位置。动态请求与指令总数由同一闭包的硬件计数器给出。",
        }
    return summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "plans", "before", "after", "raw", "compiler", "before_pool", "pool", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--original-round", type=Path, help="Compare a repeated contract with its recorded earlier two-version ranking")
    p.add_argument("--envelope", type=Path, help="Independent native-kernel activity envelope data")
    p.add_argument("--transfer", type=Path, help="Independent row timing and counter comparison")
    args = p.parse_args()
    report = score(args.manifest, args.plans, args.before, args.after, args.raw, args.out.stem,
                   pool=args.pool, compiler_archive=args.compiler)
    report.update(before_pool=str(args.before_pool), pool=str(args.pool))
    movements = rank_movements(args.before_pool, args.pool)
    rows = {c["case_id"]: c for c in report["cases"]}
    old = {c["case_id"]: c["report"] for c in read_json(args.before)["cases"]}
    plans = {c["case_id"]: c for c in read_json(args.plans)["cases"]}
    for ranking in report["rank_results"]:
        prefix = ranking["case_id"]
        ranking["full_pool_ranking_changes"] = movements[prefix]
        names = [*ranking["candidate_medians_us"], "eager"]
        data = {name: comparison(rows[prefix + "-" + name]) for name in names}
        previous = plans[prefix].get("previous_physical_implementation")
        if previous:
            old_body = old[prefix]["device_body_us"]
            measured = data[previous]["median_body_us"]
            valid = ranking["within_tolerance"]
            ranking["old_selection"] = {"implementation": previous, "predicted_body_us": old_body,
                "measured_body_us": measured, "body_error_pct": 100 * (old_body / measured - 1),
                "rank": 1 + sum(data[name]["median_body_us"] < measured for name in valid) if previous in valid else None,
                "compared_candidates": len(valid)}
        ranking["physical_comparison"] = data
        chosen = rows[prefix + "-selected"]["actual"]
        differences = {}
        for name in names:
            if name == "selected":
                continue
            other = rows[prefix + "-" + name]["actual"]
            if chosen["details"]["uncorrelated_invocations"] or other["details"]["uncorrelated_invocations"]:
                continue
            delta = [s - o for s, o in zip(chosen["samples_us"], other["samples_us"])]
            differences[name] = {"selected_minus_other_median_us": median(delta), "repeats": len(delta),
                                 "selected_faster_repeats": sum(t < 0 for t in delta),
                                 "ties": sum(t == 0 for t in delta)}
        ranking["paired_comparisons"] = differences
        for name in names:
            row = rows[prefix + "-" + name]
            stats = data[name]
            counters = [f"{stats[field]:,} {units}" for field, units in (
                ("global_load_requests", "次全局读请求"), ("global_store_requests", "次写请求"),
                ("instructions_executed", "条执行指令")) if stats[field] is not None]
            if counters:
                row["analysis"] += "同一闭包另行采集到" + "、".join(counters) + "。"
            edges = row["actual"]["details"].get("edge_indices")
            if edges:
                row["analysis"] += ("边界输入 " + "、".join(edges["input"]) + " 的索引分别为 "
                                    + "、".join(map(str, edges["native"])) + "。")
        selected_row = rows[prefix + "-selected"]
        eager_events = rows[prefix + "-eager"]["actual"]["events"]
        if selected_row["contract"]["op"] == "row_argmax":
            kernel = selected_row["actual"]["events"][0]["details"]
            baseline = eager_events[0]["details"]
            selected_row["analysis"] += (
                f"保持首个最大值和首个 NaN 的索引时，两种实现均正确。"
                f"所选内核以 {kernel['grid'][0]} 个 CTA、每块 {kernel['block']} 线程处理各行，"
                f"eager 以 {baseline['grid'][0]} 个 CTA、每块 {baseline['block']} 线程处理，"
                f"共执行 {data['eager']['instructions_executed']:,} 条指令。"
                f"所选内核耗时约为 eager 的 {data['selected']['median_body_us']/data['eager']['median_body_us']:.2f} 倍。")
        if selected_row["contract"]["op"] == "row_mean":
            comp = selected_row["actual"]["details"]["load_request_comparison"]
            if previous and previous != "selected":
                selected_row["analysis"] += (f"旧实现实测 {data[previous]['global_load_requests']} 次读请求，"
                                             f"原生核体中位数 {data[previous]['median_body_us']:.3f} µs。")
            selected_row["analysis"] += (
                f"所选实现的 {comp['source_wave_requests']} 次预测读取与硬件计数"
                + ("一致。" if comp["source_wave_requests"] == comp["observed_wave_requests"] else "存在差异。")
                + f"新版时间估计与本次实测相差 {data['selected']['median_body_us'] - selected_row['prediction']['predicted_us']:.3f} µs。")
    if args.original_round:
        compiled = indexed_lowering(args.compiler)
        for row in rows.values():
            details = row["actual"]["details"]
            lowering = details.get("measured_kernel_lowering", [])
            indexed = next((compiled[s["target_symbol"]] for s in lowering if s["target_symbol"] in compiled), None)
            if indexed:
                details["索引归约编译"] = indexed
                row["analysis"] += (f"目标 LLVM 中有 {indexed['warp_shuffle_sites']} 处跨 lane 交换、"
                                    f"{indexed['cta_barrier_sites']} 处块级屏障、"
                                    f"{indexed['fp_compare_sites']} 处浮点比较和 {indexed['select_sites']} 处选择。")
        history = read_json(args.original_round)["rank_results"]
        decomposition = []
        for r in history:
            a, b = r["old_selection"], r["new_selection"]
            old_ape, new_ape = (100 * abs(x["predicted_body_us"] / x["measured_body_us"] - 1) for x in (a, b))
            delta = (new_ape - old_ape) / len(history)
            decomposition.append({"case": r["case_id"], "old_predicted": a["predicted_body_us"], "old_actual": a["measured_body_us"],
                                  "new_predicted": b["predicted_body_us"], "new_actual": b["measured_body_us"],
                                  "old_abs_error_pct": old_ape, "new_abs_error_pct": new_ape,
                                  "contribution_to_mean_error_percentage_points": round(delta, 4)})
            row = rows[r["case_id"] + "-selected"]
            row["analysis"] += f"在原 98473 轮中，该输入对五项平均绝对百分比误差的变化贡献 {delta:+.3f} 个百分点。"
            plan = plans[r["case_id"]]["implementations"]["selected"]
            stage = plan["stages"][0]
            pointwise = stage.get("pointwise_issue")
            if pointwise:
                physical = row["actual"]["details"]
                physical["逐点工作量对照"] = {
                    "活跃 lane 数的块内最大值": pointwise["max_working_lanes_per_cta"],
                    "每块线程数": plan["strategy"]["block_threads"], "CTA 数": plan["stage_ctas"][0],
                    "模型按单元统计的运算": stage["work_by_unit"], "模型内存服务 (µs)": stage["mem_net_us"],
                    "模型计算服务 (µs)": stage["comp_net_us"], "实际完整 wave 指令": physical["counters"]["inst_executed"],
                }
                row["analysis"] += (
                    f"模型估计内存服务 {stage['mem_net_us']:.3f} µs、计算服务 {stage['comp_net_us']:.3f} µs；"
                    f"每块最多有 {pointwise['max_working_lanes_per_cta']} 个工作 lane，"
                    f"实际发射 {plan['strategy']['block_threads']} 线程。逐点运算数与硬件全核指令数的统计单位不同。")
        report["original_round"] = str(args.original_round)
        report["original_error_decomposition"] = decomposition
        report["description"] = "重放五种推理算子，比较原选型、独立空核标定及索引归约实现"
        report["notes"] += " 本轮复用原始输入，新方案在本轮上机前签署。"
        if args.envelope:
            report["envelope_raw"] = str(args.envelope)
        if args.transfer:
            report["independent_row_transfer"] = str(args.transfer)
            transfer = read_json(args.transfer)
            group = transfer["empty_group_median_range_us"]
            individual = transfer["empty_sample_range_us"]
            for row in rows.values():
                if row["case_id"].endswith("-eager"):
                    continue
                comp = row["actual"]["details"].get("load_request_comparison")
                if comp and not row["case_id"].endswith("-previous"):
                    row["actual"]["details"]["独立空核采集口径"] = {
                        "同设备同一 Kineto 计时范围的典型空核体 (µs)": transfer["calibrated_empty_us"],
                        "16 种几何的中位数范围 (µs)": group, "所有单次观测范围 (µs)": individual,
                        "观测数": transfer["empty_sample_count"],
                        "适用范围": "只给基于核内服务时间定价的每 wave 一行归约加一次。其他内核、其他工具及设备有各自的进入与退出成本。",
                    }
    old_errors = [r["old_selection"]["body_error_pct"] for r in report["rank_results"] if "old_selection" in r]
    report["selection_body_errors"]["old_selection"] = {"cases": len(old_errors), "mape_pct": mean(map(abs, old_errors))}
    if not args.original_round:
        report["description"] = "SwiGLU、平方 ReLU、argmax、BF16 投影和行均值的未见输入比较"
    write_json(args.out, report)


if __name__ == "__main__":
    main()
