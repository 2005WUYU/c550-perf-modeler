"""Test whether normalized panel wait transfers by CTA width or by grid size."""
import argparse
from statistics import mean
from score_panel_steps import EVIDENCE
from score_panel_residency import wave_waits
from score_diverse_operator_round import measured
from source_operator_round import ROOT, fingerprint, read_json, timestamp, write_json

ROUND = "panel-factor-98737"
PLAN = EVIDENCE / (ROUND + "-forecast.json")
RAW = EVIDENCE / (ROUND + "-raw.json.gz")
MODES = ("stride_1q", "stride_2q", "stride_3q")


def excess_fraction(wait, same, disjoint):
    return (wait - same) / (disjoint - same)


def predict():
    calibration = EVIDENCE / "panel-step-98735-raw.json.gz"
    source = read_json(calibration)
    hypotheses = {}
    for sample in source["cases"]:
        key = f'{sample["threads"]}t-{sample["blocks"]}cta'
        wait = {name: wave_waits(v["clock_runs"])["later_round_wait_cycles"]["median"]
                for name, v in sample["variants"].items()}
        hypotheses[key] = {name: excess_fraction(wait[name], wait["same_panel"], wait["disjoint_panels"])
                           for name in MODES}
    archive = {"created_at": timestamp(), "calibration": calibration.name,
               "calibration_sha256": fingerprint(calibration.read_bytes()), "cases": []}
    geometries = [(s["threads"], s["blocks"]) for s in source["cases"]]
    for (t, g), (t_other, g_other) in (geometries, geometries[::-1]):
        archive["cases"].append({"threads":t, "grid":g_other, "by_threads":hypotheses[f"{t}t-{g}cta"],
                                 "by_grid":hypotheses[f"{t_other}t-{g_other}cta"]})
    write_json(PLAN, archive)


def score():
    raw, plan = read_json(RAW), read_json(PLAN)
    expected = {(c["threads"], c["grid"]): c for c in plan["cases"]}
    cases = []
    errors = {"by_threads": [], "by_grid": []}
    for sample in raw["cases"]:
        t, g = sample["threads"], sample["blocks"]
        variants = sample["variants"]
        clocks = {name: wave_waits(v["clock_runs"]) for name, v in variants.items()}
        waits = {name: c["later_round_wait_cycles"]["median"] for name,c in clocks.items()}
        row = expected.get((t, g))
        for name in MODES:
            actual = measured(variants[name])
            ratio = excess_fraction(waits[name], waits["same_panel"], waits["disjoint_panels"])
            note = (f'首 wave 后七步等待 {waits[name]:g} 周期，同址与互异地址为 '
                    f'{waits["same_panel"]:g}/{waits["disjoint_panels"]:g} 周期，归一化增量 {ratio:.3f}。')
            policy = {"新地址占比": variants[name]["stride_vectors"]/t}
            if row:
                for method in errors:
                    errors[method].append(abs(row[method][name] - ratio))
                policy.update({k:row[k][name] for k in errors})
                note += f'按每 CTA 线程数迁移预测 {policy["by_threads"]:.3f}，按网格大小迁移预测 {policy["by_grid"]:.3f}。'
            else:
                note += " 此几何为复测对照。"
            actual["details"].update({"waits":waits, "clocks":clocks[name],
                                      "counters":variants[name]["pmu"]["sdk_counts"],
                                      "counterpart_body_samples_us":{k:measured(variants[k])["samples_us"]
                                                                    for k in ("same_panel","disjoint_panels")},
                                      "all_words_correct":variants[name]["checksum_matches_all_words"]})
            cases.append({"case_id":f"{t}t-{g}cta-{name}","op":"步进与 CTA 并发","shapes":[g,8,t,4],
                          "dtype":"uint32","actual":actual,
                          "prediction":{"predicted_us":None,"events":[],"policy":policy},"analysis":note})
    message = (f'在六种未测交叉条件上，后七步等待的归一化增量，按每 CTA 线程数迁移的平均绝对误差 '
               f'{mean(errors["by_threads"]):.3f}，按网格大小迁移为 {mean(errors["by_grid"]):.3f}。')
    report = {"round_id":ROUND,"device":raw["device"],"description":message,"cases":cases,
              "raw":str(RAW),"forecast":str(PLAN),"compiler":str(EVIDENCE/(ROUND+"-compiler.tgz")),
              "notes":["同一编译件扫遍四种组合，归一化使用同场同几何的同址、互异地址两个端点。"
                       "两种预测使用上一轮端点与部分重叠实验，数值在本轮启动前保存。"
                       "归一化预测单位为比例，Kineto 展示独立采样的未插桩核体。"]}
    write_json(ROOT/"build/operator_rounds"/(ROUND+".json"),report)
    path = EVIDENCE/"iteration-journal.json"
    entries = read_json(path)
    entries[ROUND] = message
    write_json(path,entries)
    print(message)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("predict","score"))
    (predict if parser.parse_args().action == "predict" else score)()
