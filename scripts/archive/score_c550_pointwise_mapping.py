"""Compare source-declared mappings with the profiler activities for those exact launches."""
import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path
import re
from statistics import median
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perf_modeler.c550_harness.operator_trace import extract_invocations
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.stage_graph import pointwise_issue
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.extractor import InputSpec, extract_kernel_spec
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import DType, ExecutionMode


def historical(path):
    source = json.loads(path.read_text())
    profile = HardwareProfile.load_json(str(ROOT / "profiles/c550_measured_profile.json"))
    cases = []
    for c in source["cases"]:
        spec = extract_kernel_spec(lambda x, scale, bias: x * scale + bias,
                                   [InputSpec(tuple(s), DType.FP32) for s in c["shapes"]],
                                   execution_mode=ExecutionMode.STREAM_AMORTIZED)
        dag = next(d for d in spec.candidate_dags if d.dag_id == "fused_kernel")
        points = generate_candidate_strategies(replace(spec, candidate_dags=[dag]))
        # Match the actual before/after control binaries: equal width and threads,
        # one vector per lane, Cartesian 1x64 vs consecutive groups in a 1-D grid.
        pair = [("planned_maca", next(p for p in points if p.axis_vector_elements == 4
                                    and p.block_threads == 128 and tuple(p.tile_dict().values()) == (1, 64))),
                ("flat_maca", next(p for p in points if p.row_vector_elements == 4 and p.block_threads == 128))]
        results = []
        for name, point in pair:
            _, _, _, occ = check_constraints_and_occupancy(spec, dag, point, profile)
            _, _, stages = evaluate_strategy_cost(spec, dag, point, occ, profile, force_unfused_stages=True)
            stage, = stages
            issue = pointwise_issue(dag.axes, point, profile.quota.wave_size)
            body = round(stage.stage_total_us - stage.launch_sync_us, 3)
            actual = c["comparisons"][name]
            results.append((name, body, actual["median_us"]))
            detail = {"向量分组总数": issue.groups, "执行一条向量组指令时覆盖的 lane 槽位":
                      issue.issued_lane_slots, "每块最多工作线程": issue.max_working_lanes_per_cta,
                      "网格块数": occ.grid_blocks, "每块线程数": point.block_threads,
                      "内存服务 µs": stage.mem_net_us, "计算服务 µs": stage.comp_net_us}
            cases.append({"case_id": f"{c['case_id']}-{name}", "op": name, "dtype": "fp32",
                          "shapes": c["shapes"], "actual": actual, "prediction": {
                              "predicted_us": body, "policy": detail,
                              "events": [{"name": "mul + add", "start_us": 0, "duration_us": body, "details": detail}]}})
        _, axis_body, axis_measured = results[0]
        _, flat_body, flat_measured = results[1]
        note = (f"相同源表达式、128 线程和 16B 向量宽度。二维实现模型 {axis_body:.3f} µs、"
                f"实测 {axis_measured:.3f} µs。平铺实现模型 {flat_body:.3f} µs、实测 {flat_measured:.3f} µs。")
        for row in cases[-2:]:
            row["analysis"] = note
    return {"round_id": "pointwise-mapping-history", "device": source["device"],
            "description": "使用已归档的同后端、同精度对照重算两个实际实现。每个布局各自显示实测和预测。",
            "source": str(path), "cases": cases}


def compiler_index(path):
    """Record what this device LLVM IR proves about the address/control path."""
    with tarfile.open(path) as archive:
        ir = archive.extractfile("pointwise_static.ll").read().decode()
    kernels = {}
    for name, body in re.findall(r"^define [^\n]*metaxgpu_kernel void @([^ (]+)[^\n]*\{\n(.*?)^\}",
                                 ir, flags=re.MULTILINE | re.DOTALL):
        kernels[name] = {
            "dynamic_integer_divides": len(re.findall(r"\b[su]div i\d+ [^,\n]+, %", body)),
            "constant_integer_divides": len(re.findall(r"\b[su]div i\d+ [^,\n]+, \d+", body)),
            "dispatch_descriptor_load": "@llvm.mxc.dispatch.ptr(" in body,
            "loop_metadata_backedges": body.count("!llvm.loop "),
        }
    return {"artifact": str(path), "representation": "device LLVM IR",
            "provenance": "静态核的 IR 由同一份静态模板源码生成。动态对照的 IR 来自该源码的运行时参数分支，实际运行的动态共享库使用此前编译的二进制。",
            "kernels": kernels}


def measured(path):
    with gzip.open(path, "rt") as f:
        raw = json.load(f)
    cases = []
    for c in raw["cases"]:
        start = len(cases)
        invocations = extract_invocations(c["trace_events"], c["markers"])
        for name in list(c["implementations"]) + ["eager"]:
            spans = [es for key, es in invocations.items() if key.partition("/")[0] == name]
            if not all(spans):
                raise ValueError(f"Missing device launch for {c['case_id']} {name}")
            samples = [sum(e["duration_us"] for e in es) for es in spans]
            middle = median(samples)
            index = min(range(len(spans)), key=lambda i: abs(samples[i] - middle))
            geometric_plan = name.removesuffix("_static")
            expected = c.get({"old": "prior_prediction_us", "selected": "candidate_prediction_us"}.get(geometric_plan))
            strategy = c["implementations"].get(name, {}).get("strategy")
            details = {"设备活动时长中位数 (µs)": middle,
                       "与 eager 的 FP32 最大绝对误差": c["max_abs_error_vs_eager"].get(name)}
            if name.endswith("_static"):
                details["模型时间口径"] = "相同分块策略的事前时间，预测字段未区分静态编译与运行时参数。"
            if strategy:
                m, n = c["shapes"][0]
                width = strategy["vector_width_bytes"] // 4
                threads = strategy["block_threads"]
                if strategy.get("row_vector_elements"):
                    groups = m * ((n + width - 1) // width)
                    grid = [(groups + threads - 1) // threads, 1, 1]
                else:
                    tr, tc = (length for _, length in strategy["tile_sizes"])
                    grid = [(n + tc - 1) // tc, (m + tr - 1) // tr, 1]
                for es in spans:
                    if len(es) != 1 or es[0]["details"]["grid"] != grid or es[0]["details"]["block"] != [threads, 1, 1]:
                        raise ValueError(f"Unexpected physical launch for {c['case_id']}/{name}")
                    if c["implementations"][name].get("shared_edge"):
                        if es[0]["details"]["shared memory"] < tr * tc * 4:
                            raise ValueError(f"Missing shared intermediate for {c['case_id']}/{name}")
                details["计划网格"] = grid
                details["计划每块线程数"] = threads
            cases.append({"case_id": f"{c['case_id']}-{name}", "op": c["expression"] + " / " + name,
                          "shapes": c["shapes"], "dtype": "fp32",
                          "actual": {"events": spans[index], "samples_us": samples, "details": details},
                          "prediction": {"policy": strategy, "predicted_us": expected, "events": [
                              {"name": c["expression"], "start_us": 0, "duration_us": expected}
                          ] if expected is not None else []}})
        group = cases[start:]
        times = {row["op"].split(" / ")[-1]: median(row["actual"]["samples_us"]) for row in group}
        for row in group:
            row["actual"]["details"]["同输入各实现中位数 (µs)"] = times
            if raw.get("static_control") and raw.get("includes_packed_control"):
                gap = times['selected_static'] - times['packed_control']
                row["analysis"] = (
                    f"采集前选定的新布局使用运行时分块参数实测 {times['selected']:.3f} µs，"
                    f"将相同 tile 和线程数绑定在编译期后实测 {times['selected_static']:.3f} µs。"
                    f"相同输入、线程数和向量宽度下，平铺对照实测 {times['packed_control']:.3f} µs，"
                    f"静态新布局减去平铺的中位数差为 {gap:+.3f} µs。")
    static = raw.get("static_control", False)
    round_id = "pointwise-mapping-static" if static else "pointwise-mapping-device"
    if static and raw.get("includes_packed_control"):
        round_id = "pointwise-mapping-final"
    description = ("同场测量动态与静态编译的相同布局。仅将 tile 与线程参数编译为常量。"
                   if static else "各布局复用输入和输出地址。old、selected 对应采集前保存的两次选型。"
                                  "packed_control 固定新选型线程数和访存宽度，单独改变向量组的遍历方式。")
    return {"round_id": round_id,
            "device": raw["device"], "uuid": raw["uuid"], "description": description,
            "captured_at": raw["captured_at"], "cases": cases, "source": str(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--historical", action="store_true")
    parser.add_argument("--compiler", type=Path, help="Attach the dynamic/static C550 device LLVM comparison")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    r = historical(args.capture) if args.historical else measured(args.capture)
    if args.compiler:
        r["compiler"] = compiler_index(args.compiler)
    args.out.write_text(json.dumps(r, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
