"""Replay historical projection choices with an independently measured BSM handoff profile."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import median

from source_operator_round import ROOT, forecast, read_json, write_json
from c550_native_panel import instantiation
from forecast_row_tile_control import saved_strategy
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.stage_graph import compute_stage_grid_blocks
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import _apply_precision
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import ExecutionMode
from score_operator_choices import timeline


def price(spec, profile, strategy_dict):
    """All compared configurations are one fused device kernel; retain their internal barriers."""
    strategy = saved_strategy(strategy_dict)
    dag = next(node for node in spec.candidate_dags if node.dag_id == strategy.dag_id)
    ok, _, cause, occupancy = check_constraints_and_occupancy(spec, dag, strategy, profile)
    if not ok:
        raise ValueError(cause)
    total, bound, stages = evaluate_strategy_cost(spec, dag, strategy, occupancy, profile)
    assert [s.device_kernel_launches for s in stages] == [1, 0]
    return {"predicted_us": total, "device_body_us": round(total-profile.quota.launch_overhead_device_us, 3),
            "ideal_resource_us": bound, "body_scope": "融合主核，含内部同步，扣除单次同流派发",
            "strategy": strategy_dict, "stage_ctas": [compute_stage_grid_blocks(dag, stage, strategy) for stage in dag.stages],
            "occupancy": asdict(occupancy), "stages": [asdict(s) for s in stages]}


def native_signature(contract, strategy):
    base = instantiation(strategy)[:8]
    m, k = contract["inputs"]["x"]["shape"]
    n = contract["inputs"]["weight"]["shape"][0]
    op_id = {"channel_projection": 3, "scaled_projection": 2}[contract["op"]]
    shared = any(res == "smem_tile" for _, res in strategy["edge_residences"])
    return [*base, op_id, m, n, k, int(shared), int(strategy["wave_role_mode"] == "pingpong_wave_group")]


def score(evidence, rounds, refresh):
    manifest_path = evidence / "epilogue-81947-manifest.json"
    replay_path = evidence / "bsm-handoff-replay-81947-forecast.json"
    if refresh:
        write_json(replay_path, forecast(manifest_path))
    replay = read_json(replay_path)
    contracts = {c["case_id"]: c for c in read_json(manifest_path)["cases"]}
    original = read_json(evidence / "epilogue-81947-after.json")
    old_reports = {c["case_id"]: c["report"] for c in original["cases"]}
    plans_path = evidence / "epilogue-lsu-81947-plans.json"
    plans = {c["case_id"]: c["implementations"] for c in read_json(plans_path)["cases"]}
    raw_path = evidence / "epilogue-lsu-81947-raw.json.gz"
    raw = read_json(raw_path)
    measured = {c["case_id"]: c["implementations"] for c in raw["cases"]}
    measured_round = read_json(rounds / "epilogue-lsu-81947.json")
    actual_rows = {row["case_id"]: row["actual"] for row in measured_round["cases"]}
    profile_data = read_json(ROOT / "profiles/c550_operator_profile.json")
    profile = HardwareProfile.from_dict(profile_data)
    # Remove only the independent calibration, retaining the same code and all other profile values.
    counterprofile = json.loads(json.dumps(profile_data))
    del counterprofile["compute"]["matrix_load_issue"]["bsm_dependent_handoff"]
    uncalibrated = HardwareProfile.from_dict(counterprofile)
    cases, summaries = [], []
    for item in replay["cases"]:
        key, report = item["case_id"], item["report"]
        contract = contracts[key]
        spec = extract_kernel_spec(read_tensor_function(contract["code"]), contract["inputs"],
                                   execution_mode=ExecutionMode.STREAM_AMORTIZED)
        _apply_precision(spec.numerical_contract, contract["precision"])
        old = old_reports[key]
        records = {}
        for version, selection in (("original", old), ("replayed", report)):
            strategy = selection["selected"]["strategy"]
            # Require the full analytic strategy, kernel template and physical launch to match.
            matches = [name for name, prior in plans[key].items() if prior["strategy"] == strategy]
            name, = matches
            record = measured[key][name]
            cfg = native_signature(contract, strategy)
            assert cfg == record["configuration"] and record["plan"]["strategy"] == strategy
            saved = plans[key][name]
            updated = price(spec, profile, strategy)
            baseline = price(spec, uncalibrated, strategy)
            actual = actual_rows[f"{key}-{name}"]
            events = [event for invocation in record["invocations"] for event in invocation]
            tm, tn, tk, threads = cfg[:4]
            m, n, k = cfg[9:12]
            grid = [math.ceil(m / tm) * math.ceil(n / tn), 1, 1]
            assert all(e["details"]["grid"] == grid and e["details"]["block"] == [threads, 1, 1] for e in events)
            assert len(events) == len(record["invocations"]) == len(actual["samples_us"])
            is_new = version == "replayed"
            if is_new:
                assert report["device_body_us"] == updated["device_body_us"]
            for key_ref, check in (("vs_eager", "eager"), ("vs_fp64_with_intermediate_rounding", "rounded_fp64")):
                assert record[key_ref]["matches_contract"] and record[key_ref]["allclose"], check
            plan_to_show = updated if is_new else saved
            predicted = timeline(plan_to_show)
            predicted["policy"].update({"轮次性质": "历史源码批次回放", "真实采集来自": "epilogue-lsu-81947 / "+name,
                                        "预测版本": "独立微基准加入后" if is_new else "原事前模型",
                                        "选中策略理想资源下界 µs": selection["search"]["selected_ideal_resource_us"]})
            logs = updated["stages"][0]["matrix_loop"]
            body = median(actual["samples_us"])
            archived_same = saved["device_body_us"]
            model_body = updated["device_body_us"]
            fields = {k: {"public": v, "measured_plan": record["plan"]["strategy"][k]}
                      for k, v in strategy.items()}
            record_summary = {"strategy": strategy, "native": cfg, "same_session_path": name,
                              "measured_device_us": body, "old_candidate_body_us": archived_same,
                              "old_search_ideal_resource_us": old["search"]["selected_ideal_resource_us"],
                              "current_candidate_body_us": model_body, "current_ideal_resource_us": updated["ideal_resource_us"],
                              "current_without_handoff_body_us": baseline["device_body_us"],
                              "panel_window_service_us": logs["panel_window_service_us"],
                              "global_load_issue_service_us": logs["global_load_issue_service_us"],
                              "calibrated_hot_panel_increment": logs.get("bsm_dependent_handoff")}
            record_summary["kineto_samples_us"] = actual["samples_us"]
            record_summary["registers_per_thread"] = events[0]["details"]["registers per thread"]
            record_summary["shared_bytes_per_cta"] = events[0]["details"]["shared memory"]
            record_summary["global_load_requests"] = actual["details"]["counters"]["global_load_requests"]
            records[version] = record_summary
            details = {**actual["details"], "策略逐字段对应": fields, "发射模板": cfg, "单次采样窗口": len(events),
                       "同场记录": record_summary, "当前模型与原策略的定价": updated["device_body_us"],
                       "资源下界计算规则": "max(graph launch floor, 各阶段理想计算/访存服务的较大值之和)"}
            cases.append({"case_id": f"{key}-{version}", "op": f"{contract['op']} · " + ("回放新选" if is_new else "原先选择"),
                          "dtype": "bf16", "shapes": [v["shape"] for v in contract["inputs"].values()],
                          "contract": contract, "actual": {**actual, "details": details}, "prediction": predicted,
                          "analysis": (f"使用同场 {name} 的一个 {tm}×{tn}×{tk} 核，grid {grid[0]}、block {threads}，"
                                       f"11 次中位 {body:.3f} µs。此策略原事前核体 {archived_same:.3f} µs，"
                                       f"当前同策略核体 {model_body:.3f} µs，资源下界 {updated['ideal_resource_us']:.3f} µs。")})
        paired = [round(b-a, 3) for b, a in zip(records["original"]["kineto_samples_us"],
                                               records["replayed"]["kineto_samples_us"])]
        summaries.append({"case_id": key, "paired_old_minus_new_us": paired,
                          "paired_median_old_minus_new_us": median(paired), "old": records["original"], "new": records["replayed"],
                          "same_compiled_implementation": records["original"]["native"] == records["replayed"]["native"],
                          "faster_by_us": round(records["original"]["measured_device_us"]-records["replayed"]["measured_device_us"], 3)})
    return {"round_id": "bsm-handoff-replay-81947", "device": raw["device"], "uuid": raw["uuid"],
            "captured_at": raw["captured_at"], "replayed_at": replay["completed_at"], "source": str(raw_path),
            "original_forecast": str(evidence / "epilogue-81947-after.json"), "matched_plans": str(plans_path),
            "replay_forecast": str(replay_path), "compiler": str(evidence / "epilogue-lsu-81947-compiler.tgz"),
            "independent_calibration": str(evidence / "panel-primitives-93617-raw.json.gz"),
            "description": "独立 BSM 标定后的 81947 历史回放。逐通道投影从 K32 改选 K64，同场整核中位数从 11.776 降至 9.216 µs，预测 3.502 µs。缩放投影仍选 K64，实测 7.680 µs，预测 3.367 µs。",
            "notes": ["源码、输入形状及 dtype、输出签名和精度经公共入口重新搜索。真实 11 次交错 Kineto 发射和 PMU 来自同一既有采集。每项保留原先结果，并用同一实现复算当前价格。",
                      "profile 唯一剔除独立 BSM 热依赖链校准后，仅对相同候选复算，用于显示小项对排名的影响。资源下界受 graph launch floor 下限约束，实际核体时间单独列示。",
                      "逐通道原选与新选使用相同寄存器输出、内存引擎、波组和线程数，完整模型策略仅 K 分块不同。缩放前后指向同一个真实核，在 WebUI 中展示两种估计。",
                      "逐通道逐次配对的 K64 均快于 K32。原 K32 模板使用 28 个寄存器和 10,240 B 共享内存，K64 模板使用 44 个寄存器和 20,480 B。全局读请求由 6,500 增至 6,700。这个对照验证排序，尚未补齐核体绝对时长。",
                      "逐通道 K32 的面板窗口下界达到 2.549 µs。K64 的窗口下界为 1.273 µs，低于其全局加载发射下界 1.542 µs，因此加上交接成本后其核体估计仍是 3.502 µs。",
                      "既有 epilogue-tail-81947 的逐通道共享线性写回、裁去空 MMA 分片均固定 K32。这些收益在 K64 的交叉组合需要同场另测。",
                      "整条旧输入路径已经参与开发。这是事后机制回放。独立微基准未读取投影时长。新源码 93617 的事前预测与真实试验另存。"],
            "comparisons": summaries, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-forecast", action="store_true")
    parser.add_argument("--evidence", type=Path, default=Path("build/operator_evidence"))
    parser.add_argument("--rounds", type=Path, default=Path("build/operator_rounds"))
    args = parser.parse_args()
    result = score(args.evidence, args.rounds, args.refresh_forecast)
    write_json(args.rounds / (result["round_id"] + ".json"), result)
