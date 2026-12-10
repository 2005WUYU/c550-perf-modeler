"""Publish signed pointwise plans, compiler data and comparisons among lane mappings."""
import argparse
from score_diverse_operator_round import score
from source_operator_round import ROOT, read_json, write_json

RECIPES = {
    "inference-98734": ("before", "after", "检查同一输出位置汇合的多个分支能否在本 lane 保留中间值。"),
    "pointwise-98736": ("forecast", "current", "同一套规则另测 Huber 距离、逐通道 PReLU 和 Softsign。"),
}


def publish(round_id, old, new, scope):
    directory = ROOT / "build/operator_evidence"
    def artifact(suffix):
        return directory / f"{round_id}-{suffix}"
    report = score(artifact("manifest.json"), artifact("plans.json"), artifact(old+".json"), artifact(new+".json"),
                   artifact("raw.json.gz"), round_id, pool=artifact("pool.json.gz"),
                   compiler_archive=artifact("compiler.tgz"))
    rankings = report["rank_results"]
    selected = sum(r["new_selection"]["rank"] == 1 for r in rankings)
    mape = report["selection_body_errors"]["new_selection"]["mape_pct"]
    note = (f"{scope} {len(rankings)} 个契约的事前所选核体 MAPE 为 {mape:.2f}%，"
            f"其中 {selected} 个在本轮实作的候选中最快或并列最快。")
    report["description"] = note
    report["notes"] = [report["notes"], "FP32 原生算术由同一生成器从 PyTorch 表达式生成；每个实现与"
                       " CPU、设备 eager 和 FP64 参考逐元素核对，精度见契约。候选排序仅覆盖实际编译的几种几何。"]
    journal_path = directory / "iteration-journal.json"
    journal = read_json(journal_path)
    journal[round_id] = note
    write_json(ROOT / "build/operator_rounds" / (round_id + ".json"), report)
    write_json(journal_path, journal)
    print(note)


def publish_pack_pair(round_id):
    directory = ROOT / "build/operator_evidence"
    replay = round_id == "pointwise-replay-98741"
    parent = "pointwise-linear-98739" if replay else round_id
    def artifact(prefix, suffix):
        return directory / f"{prefix}-{suffix}"
    report = score(artifact(parent, "manifest.json"), artifact(round_id, "plans.json"),
                   artifact(parent, "before.json"), artifact(parent, "after.json"), artifact(round_id, "raw.json.gz"),
                   round_id, pool=artifact(parent, "pool.json.gz"), compiler_archive=artifact(round_id, "compiler.tgz"))
    fixed, runtime = ("selected", "runtime_loop") if replay else ("fixed_full_pack", "selected")
    captured = read_json(artifact(round_id, "raw.json.gz"))
    plans = read_json(artifact(round_id, "plans.json"))
    pairs = []
    for row, ranking, case in zip(captured["cases"], report["rank_results"], plans["cases"]):
        timings = ranking["candidate_medians_us"]
        pair = {"case_id": row["case_id"], "signed_body_us": case["implementations"][fixed]["device_body_us"]}
        for label, name in (("runtime_loop", runtime), ("fixed_full_pack", fixed), ("scalar", "linear_scalar")):
            counts = row["implementations"][name]["pmu"]["sdk_counts"]
            pair[label] = {"us": timings[name], "executed_instructions": counts["inst_executed"],
                           "global_load_requests": counts["global_load_requests"],
                           "global_store_requests": counts["global_store_requests"]}
        pair["numerically_valid"] = all(name in ranking["within_tolerance"] for name in (fixed, runtime, "linear_scalar"))
        pairs.append(pair)
    def times(name):
        return "/".join(f'{p[name]["us"]:.3f}' for p in pairs)
    label = "原三组契约同场复测" if replay else "两个此前未测的算子"
    note = (f'{label}。固定几何与 V4 宽度，通用长度循环实测 {times("runtime_loop")} µs，'
            f'完整包定长展开实测 {times("fixed_full_pack")} µs，V1 对照 {times("scalar")} µs。')
    report.update(description=note, paired_lowerings=pairs, forecast_scope=(
        "两个 V4 发射器共用同一份事前几何与核体预测。此轮对比编译实现，时长均为同场 Kineto 活动中位数。"))
    by_case = {p["case_id"]:p for p in pairs}
    for sample in report["cases"]:
        for name in (fixed, runtime):
            suffix = "-"+name
            if sample["case_id"].endswith(suffix):
                pair = by_case[sample["case_id"][:-len(suffix)]]
                sample["actual"]["details"]["paired_full_pack_lowerings"] = pair
                sample["analysis"] += (f' 同一网格下，编译时固定完整包长度后，执行指令从 '
                    f'{pair["runtime_loop"]["executed_instructions"]} 变为 {pair["fixed_full_pack"]["executed_instructions"]}。')
                break
    if replay:
        session = directory / "c550-98731-98741-session.json"
        if session.exists():
            report["session"] = read_json(session)
    write_json(ROOT/"build/operator_rounds"/(round_id+".json"), report)
    journal_path = directory/"iteration-journal.json"
    journal = read_json(journal_path)
    journal[round_id] = note
    write_json(journal_path,journal)
    print(note)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", choices=(*RECIPES, "pointwise-unroll-98740", "pointwise-replay-98741"))
    key = parser.parse_args().round
    if key in RECIPES:
        publish(key, *RECIPES[key])
    else:
        publish_pack_pair(key)
