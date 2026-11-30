"""Compare the source-only choice of paged MMA and SIMT with their own winning schedules."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from source_operator_round import ROOT, DEFAULT_PROFILE, evaluate_source, predictor_fingerprint, read_json, timestamp, write_json
from vllm_decode_holdout import contract

ROUND = "paged-residency-98942"
EVIDENCE = ROOT / "build/operator_evidence"
FRESH = ((167, 6, 2, 64), (293, 12, 3, 128), (333, 8, 1, 64))


def forecast(item):
    n, req = item
    priced = evaluate_source(**req, include_kernel_spec=True)
    keys = ("selected", "kernel_spec", "search", "paged_kv", "device_body_us", "optimal_us", "body_scope", "candidate_graphs")
    return n, {"contract": req, **{k: priced[k] for k in keys}}


def predict(phase, round_id=ROUND, fresh=FRESH, revisit=227, archive="attention-probability-98925-plans"):
    previous = read_json(EVIDENCE / f"{archive}.json.gz")["forecasts"]
    cases = [(n, contract(n, h, hk, d)) for n, h, hk, d in fresh]
    cases.append((revisit, previous[str(revisit)]["contract"]))
    begin = timestamp()
    revision = predictor_fingerprint()
    with ProcessPoolExecutor(max_workers=4) as pool:
        forecasts = dict(pool.map(forecast, cases))
    report = dict(started=begin, completed=timestamp(), model_sha256=revision, forecasts=forecasts,
                  unseen_lengths=[n for n, *_ in fresh])
    with gzip.open(EVIDENCE / f"{round_id}-{phase}.json.gz", "wt") as stream:
        json.dump(report, stream, separators=(",", ":"))
    for n, f in forecasts.items():
        print(n, f["selected"]["dag"], f["device_body_us"], f["candidate_graphs"], flush=True)


def export():
    forecasts = read_json(EVIDENCE / f"{ROUND}-after.json.gz")["forecasts"]
    cases = []
    for length, f in forecasts.items():
        selected = f["selected"]
        routes = {k: row["strategy"] for k, row in f["paged_kv"]["routes"].items()}
        cases.append({"contract": f["contract"], "seq_lens": [int(length)], "offsets": [0,1],
                      "strategy": selected["strategy"], "selected_dag": selected["dag"],
                      "routes": routes, "P_us": f["device_body_us"],
                      "atom_mnk": f["paged_kv"]["routes"]["packed_paged_online"]["issued"]["atom_mnk"],
                      "probability_terms": f["kernel_spec"]["tags"]["paged_kv"]["pv_probability_components"]})
    write_json(EVIDENCE / f"{ROUND}-tiles.json", cases)


def publish():
    from vllm_decode_attention import add_measurements
    from vllm_campaign_report import predicted_timeline

    phases = {p: read_json(EVIDENCE / f"{ROUND}-{p}.json.gz") for p in ("before", "after")}
    raw = read_json(EVIDENCE / f"{ROUND}-physical.json.gz")
    descriptions = (("native","同卡原生"), ("simt_selected","选中 SIMT"),
                    ("simt_half_panel","SIMT · K 面板减半"), ("simt_one_panel","SIMT · 整行单面板"),
                    ("mma_triton","MMA · Triton 降低到指令"), ("mma_register","MMA · 寄存器直接供数"),
                    ("mma_register_half_panel","MMA · K 面板减半"), ("mma_stream_components","MMA · 分量依次重读 V"))
    cases = []
    for row in raw:
        n = row["tiles"][0][2]
        before, after = (phases[p]["forecasts"][str(n)] for p in ("before","after"))
        selected = after["selected"]
        chosen = "simt_selected" if selected["dag"] == "paged_online_simt" else "mma_register"
        details = {"输入 SHA256": row["input_sha256"], "输出元素": row["output_elements"], "设备 UUID": row["uuid"],
                   "是否新契约": n in phases["after"]["unseen_lengths"],
                   "事前两路选参": after["paged_kv"]["routes"],
                   "原预测": {"设备 µs": before["device_body_us"], "所选 DAG": before["selected"]["dag"]},
                   "现预测": {"设备 µs": after["device_body_us"], "所选 DAG": selected["dag"]}}
        events = add_measurements(row, descriptions, details)
        ranking = []
        for method, label in descriptions:
            measured = row[method]
            gpu = measured["activities"][0][0]["details"]
            details[label]["编译资源"] = measured.get("compiled") or {
                "寄存器每线程": gpu.get("registers per thread"), "shared 字节": gpu.get("shared memory"),
                "grid": gpu.get("grid"), "block": gpu.get("block")}
            if (method == "simt_one_panel" and measured["compiled"]["llir_sha256"] ==
                    row["simt_selected"]["compiled"]["llir_sha256"]):
                details[label]["重复测量"] = "与所选 SIMT 生成相同的 LLVM IR"
            else:
                entry = {"name": method, "median_us": measured["us"], "correct": measured["within_default"]}
                if method != "native":
                    entry["family"] = "SIMT" if method.startswith("simt_") else "MMA"
                ranking.append(entry)
        p = after["device_body_us"]
        abs_error = abs(row[chosen]["us"] - p)
        detail = ("同池同一份 BF16 K/V、query、页表与输出，独立 CPU FP32 参考舍入 BF16。"
                  "每种实现运行七次，比较关联设备活动之和的中位数。SIMT 按选中策略的分块、线程数和流水级生成，"
                  "实际寄存器及 shared 由编译器分配。MMA 直接寄存器供数复现原生分片布局。")
        contract_data = after["contract"]
        cases.append({"case_id":f"kv_{n}","op":"paged_gqa_decode","dtype":"bf16",
                      "shapes":{k:t["shape"] for k,t in contract_data["inputs"].items()},
                      "contract":contract_data,"kernel_spec":after["kernel_spec"],
                      "search_settings":{"profile":"c550_operator_profile.json","max_candidates":2500,
                                         "price_independent_launches":True},
                      "prediction":{"predicted_us":p,"policy":selected["strategy"],
                                    "events":predicted_timeline(after,p,"分页注意力")},
                      "actual":{"events":[e for e in events if e["lane_name"]=="同卡原生"],
                                "comparison_events":[e for e in events if e["lane_name"]!="同卡原生"],
                                "details":details},
                      "strategy_evaluation":{"selected":chosen,"implemented_as_selected":True,
                                             "candidates":ranking,"scope":detail},
                      "analysis":f"所选实现 {row[chosen]['us']:.3f} µs，设备体绝对误差 {abs_error:.3f} µs。"
                                 f"整行单面板 SIMT {row['simt_one_panel']['us']:.3f} µs。"
                                 "两路 MMA 使用相同的分块及三个 BF16 概率分量。"})
    write_json(ROOT / "build/operator_rounds" / f"{ROUND}.json", {
        "round_id":ROUND,"device":"MetaX C550 · .110 GPU2","cases":cases,
        "description":"核验直接向 MMA 喂 K/V 的请求与独立累加器数量，分别对照实现路线、分块和绝对耗时。",
        "service_evidence":{label:str((EVIDENCE/f"{ROUND}-{name}.json.gz").relative_to(ROOT))
                            for label,name in (("原始事前预测","before"),("修正后事前预测","after"),("Kineto 与 MCPTI","physical"))}})


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("phase", choices=("before", "after", "export", "publish"))
    action = arg.parse_args().phase
    if action == "export":
        export()
    elif action == "publish":
        publish()
    else:
        predict(action)
