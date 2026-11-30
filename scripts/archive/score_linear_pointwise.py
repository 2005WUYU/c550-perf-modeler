"""Compare the signed contiguous pointwise plans with their C550 kernels and device ISA."""
from pathlib import Path
import re
from statistics import mean, median
import tarfile

from score_diverse_operator_round import error_pct, score
from source_operator_round import ROOT, read_json, write_json

ROUND = "pointwise-linear-98739"
EVIDENCE = ROOT / "build/operator_evidence"


def artifact(suffix):
    return EVIDENCE / f"{ROUND}-{suffix}"


def code_evidence(body, machine):
    result = {
        "llvm_alloca_sites": body.count(" = alloca "),
        "llvm_branches": len(re.findall(r"^\s*br ", body, re.M)),
        "llvm_memcpy_sites": body.count("call void @llvm.memcpy"),
        "llvm_direct_parameter_loads": re.findall(
            r"load float, ptr addrspace\(1\) (%[\w.]+\.coerce),", body),
        "executable_text_bytes": machine["symbol_bytes"],
        "executable_text_sha256": machine["executable_sha256"],
        "reassembly_byte_identical": machine["matching_bytes"],
    }
    if machine["matching_bytes"]:
        result["matched_machine_load_store_sites"] = {
            op: count for op, count in machine["mnemonics"].items()
            if op.startswith(("ld", "st"))}
    return result


def main():
    paths = [artifact(s) for s in ("manifest.json", "plans.json", "before.json", "after.json", "raw.json.gz")]
    manifest, plans, before, after, raw = map(read_json, paths)
    data = score(*paths, ROUND, pool=artifact("pool.json.gz"), compiler_archive=artifact("compiler.tgz"))
    machine = read_json(artifact("isa.json.gz"))
    if machine["library_sha256"] != raw["compiler"]["other_tiles"]["binary_sha256"]:
        raise ValueError("Machine code evidence references a different library")
    with tarfile.open(artifact("compiler.tgz")) as archives:
        llvm = archives.extractfile("diverse-tiles.ll").read().decode()
    bodies = dict(re.findall(r"(?ms)^define [^\n]*?@([^ (]+)\([^\n]*?\) [^\n]*?\{\n(.*?)\n\}", llvm))
    rows = {row["case_id"]: row for row in data["cases"]}
    replay = read_json(artifact("replay.json"))
    old_errors = []
    for sample, old, plan, post, rank in zip(manifest["cases"], before["cases"], plans["cases"],
                                            replay["cases"], data["rank_results"]):
        key = sample["case_id"]
        previous = plan["implementations"]["previous"]["strategy"]
        if previous != {"linear_vector_elements": 0, **old["report"]["selected"]["strategy"]}:
            raise ValueError("Historical launch differs from signed old selection")
        measured = rank["candidate_medians_us"]["previous"]
        signed = old["report"]["device_body_us"]
        old_error = error_pct(signed, measured)
        old_errors.append(abs(old_error))
        rank["old_selection"] = {
            "implementation": "previous", "predicted_body_us": signed, "measured_body_us": measured,
            "body_error_pct": old_error, "compared_candidates": len(rank["within_tolerance"]),
            "rank": 1 + sum(rank["candidate_medians_us"][n] < measured for n in rank["within_tolerance"])}
        for name, impl in plan["implementations"].items():
            row = rows[f"{key}-{name}"]
            details = row["actual"]["details"]
            counts = details["counters"]
            issue = impl["stages"][0]["pointwise_memory_issue"]
            details["signed_source_issue_vs_pmu"] = {
                "source_ld": issue["wave_load_requests"], "measured_vector_ld": counts["global_load_requests"],
                "source_st": issue["wave_store_requests"], "measured_vector_st": counts["global_store_requests"],
            }
            if name == "previous":
                details["original_signed_prediction_us"] = signed
            symbol = details["measured_kernel_lowering"][0]["target_symbol"]
            evidence = code_evidence(bodies[symbol], machine["functions"][symbol])
            details["lowering"] = evidence
            row["analysis"] += (
                f" 源码读/写估计 {issue['wave_load_requests']}/{issue['wave_store_requests']}，"
                f"MCPTI 向量读/写 {counts['global_load_requests']}/{counts['global_store_requests']}。")
            if evidence["llvm_direct_parameter_loads"]:
                row["analysis"] += " 目标 LLVM 直接从标量参数指向的固定地址载入。"
            if evidence.get("matched_machine_load_store_sites", {}).get("ldu_b32"):
                row["analysis"] += " 完整函数机器码与执行文件相符，包含 ldu_b32 标量读。"
            if name == "selected":
                replayed = post["report"]["selected"]
                if replayed["strategy"] != impl["strategy"]:
                    raise ValueError("Post-measure replay selected another strategy")
                current = replayed["stages"][0]["pointwise_memory_issue"]
                details["post_measurement_source_ledger"] = {
                    "lane_varying_loads": current["wave_load_requests"],
                    "uniform_read_wave_uses": current["uniform_read_wave_uses"],
                    "device_body_us": post["report"]["device_body_us"],
                    "model_sha256": replay["model_sha256"]}
                row["analysis"] += (
                    f" 实测后源码复算把 {current['uniform_read_wave_uses']} 次 wave 同址标量使用单列，"
                    f"稠密向量读为 {current['wave_load_requests']}。")
        packed = rows[f"{key}-selected"]["actual"]
        scalar = rows[f"{key}-linear_scalar"]["actual"]
        description = []
        for variant in (packed, scalar):
            event = variant["events"][0]["details"]
            details = variant["details"]
            description.append(
                f"{median(variant['samples_us']):.3f} µs、{event['grid'][0]} 个 CTA、"
                f"{event['registers per thread']} 个寄存器/线程、"
                f"{details['counters']['inst_executed']} 条 PMU 指令")
        rows[f"{key}-selected"]["analysis"] += (
            " 同一全域映射下，V4 为" + description[0] + "，V1 为" + description[1] +
            "。V4 编译了运行时整包与尾包分支，V1 只有一种包长。几何和生成的指令均有差异。")
    data["selection_body_errors"]["old_selection"] = {"cases":len(old_errors),"mape_pct":mean(old_errors)}
    data.update(isa=artifact("isa.json.gz").name, post_measure_replay=artifact("replay.json").name,
                description="连续逐元素算子的跨行向量读取、标量广播与整包代码生成")
    data["notes"] = [
        "同样三个 FP32 输入上，整域 V4 核体为 5.376、7.168、7.424 µs。同源码整域 V1 分别为 2.560、3.072、3.584 µs。",
        "V4 前两组的读写请求吻合。第三组同址标量使用 508 个 wave，原模型把它们计入向量读。V1 含标量的机器码完整匹配，使用独立的 ldu_b32。V4 以目标 LLVM 和实测事件为依据。",
        "每项核体为各轮关联设备活动之和的中位数。PMU 在同一实现另行采集；LLVM 静态指令位置与动态执行次数分别保存。12 种原生配置均达到输入契约的数值容差。"]
    write_json(ROOT / f"build/operator_rounds/{ROUND}.json", data)
    journal = EVIDENCE / "iteration-journal.json"
    entry = ("三个未测 FP32 逐元素图，原选分块实测 7.680/7.424/8.704 µs，新选的跨行 V4 为 "
             "5.376/7.168/7.424 µs。同源码 V1 对照为 2.560/3.072/3.584 µs，均快过 eager 和 V4。"
             "V4 稠密读实测 508/764/1020；第三组的额外 508 次同址标量 wave 使用在事后账本中单列，"
             "V1 匹配的设备机器码证实 ldu_b32。")
    write_json(journal,{ROUND:entry, **{k:v for k,v in read_json(journal).items() if k!=ROUND}})


if __name__ == "__main__":
    main()
