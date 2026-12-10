"""Match exact K128 launches, precision checks and shared address patterns to the archived device program."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import median

from c550_k128_correctness import PATHS
from score_k64_attribution import target_functions
from score_operator_choices import timeline


def address_errors(check):
    answer = {}
    for engine, words in check["actual"].items():
        pages = []
        for start in range(0, len(words), 1024):
            bad = [(i, value) for i, value in enumerate(words[start:start + 1024], start)
                   if value != i + 1]
            if bad:
                displacements = Counter(value - 1 - i for i, value in bad if value)
                pages.append({"start_byte": start * 4, "end_byte": min(start + 1024, len(words)) * 4,
                              "mismatches": len(bad), "zeros": sum(value == 0 for _, value in bad),
                              "common_source_minus_destination_words": displacements.most_common(3)})
        answer[engine] = {"mismatched_words": sum(p["mismatches"] for p in pages),
                          "total_words": len(words), "affected_pages": pages}
    return {"capacity_bytes": check["nbytes"], "engines": answer}


def score(evidence):
    raw = evidence / "k128-correctness-98213-raw.json.gz"
    compiler = evidence / "k128-correctness-98213-compiler.tgz"
    with gzip.open(raw) as f:
        capture = json.load(f)
    targets = target_functions(compiler, "k128-correct.ll", "k128-correct.so", capture["binary_sha"])
    isa_file = evidence / "k128-correctness-98213-isa.json.gz"
    isa = None
    if isa_file.exists():
        with gzip.open(isa_file) as f:
            isa = json.load(f)
        assert isa["library_sha256"] == capture["binary_sha"]
    rows, comparisons = [], []
    for case in capture["cases"]:
        measurements = {}
        contract = case["contract"]
        for name, impl in case["implementations"].items():
            obs = impl["invocations"]
            times = [sum(e["duration_us"] for e in launch) for launch in obs]
            central = median(times)
            events = min(obs, key=lambda launch: abs(sum(e["duration_us"] for e in launch) - central))
            details = {"counters": impl["pmu"]["sdk_counts"]}
            prediction = {"predicted_us": None, "events": [], "policy": {"范围": "本轮匹配对照独立测量"}}
            if name == "eager":
                precision = {"vs_cpu": impl["vs_cpu"]}
            else:
                cfg = tuple(impl["configuration"])
                target = targets[cfg]
                if isa and target["symbol"] in isa["functions"]:
                    machine = isa["functions"][target["symbol"]]
                    if machine["matching_bytes"]:
                        target["matching_isa_sites"] = machine["mnemonics"]
                assert all(len(launch) == 1 and launch[0]["details"]["block"][0] == cfg[3]
                           and launch[0]["details"]["shared memory"] == 40960
                           and launch[0]["details"]["grid"][0] == impl["plan"]["stage_ctas"][0] for launch in obs)
                details.update(compiler=target, configuration=cfg)
                precision = {k: impl[k] for k in ("vs_cpu", "vs_eager", "vs_fp64_with_intermediate_rounding")}
                if name == "bsm_two":
                    prediction = timeline(impl["plan"])
                if name == "reg_two":
                    assert not target["llvm_sites"]["bsm"]
            valid = all(x["allclose"] and x["matches_contract"] for x in precision.values())
            details["precision"] = precision
            details["meets_precision"] = valid
            measurements[name] = {"median_us": central, "samples_us": times, "precision": precision,
                                  "within_tolerance": valid}
            if name != "eager":
                measurements[name]["fp64_max_abs"] = precision["vs_fp64_with_intermediate_rounding"]["max_abs_error"]
                measurements[name]["registers"] = events[0]["details"]["registers per thread"]
            text = f"{len(times)} 次交错测量的核体中位数 {central:.3f} µs。"
            if name != "eager":
                p = precision["vs_fp64_with_intermediate_rounding"]
                text += (f"分步舍入 FP64 最大绝对误差 {p['max_abs_error']:.7g}，逐位不同 {p['differing_elements']} 个。"
                         + ("满足声明精度。" if valid else "超出容差，计时仅供诊断。"))
            rows.append({"case_id": case["case_id"] + "-" + name, "op": contract["op"] + " / " + name,
                         "contract": contract, "dtype": "bf16",
                         "shapes": [x["shape"] for x in contract["inputs"].values()],
                         "actual": {"events": events, "samples_us": times, "details": details},
                         "prediction": prediction, "analysis": text})
        successful = [name for name, *_ in PATHS if measurements[name]["within_tolerance"]]
        comparisons.append({"case_id": case["case_id"], "implementations": measurements,
                            "correct_native": successful,
                            "fastest_correct_native": min(successful, key=lambda n: measurements[n]["median_us"])
                            if successful else None})
    patterns = [address_errors(c) for c in capture["address_checks"]]
    fastest = []
    for comp in comparisons:
        name = comp["fastest_correct_native"]
        text = f"{name} {comp['implementations'][name]['median_us']:.3f} µs" if name else "所有原生版本超出容差"
        fastest.append(f"{comp['case_id'][3:]} 为 {text}")
    return {"round_id": "k128-correctness-98213", "captured_at": capture["captured_at"],
            "device": capture["device"], "uuid": capture["uuid"], "source": str(raw),
            "compiler": str(compiler), "isa": str(isa_file) if isa else None,
            "description": "两组 64×16×128 投影，所有变体固定 512 线程和 40 KiB 动态共享内存。正确原生实现中，"
                           + "；".join(fastest) + "。",
            "notes": ["BSM 与显式全局读入寄存器再写共享内存独立编译。双槽比较相同流水调度。"
                      "单槽低地址与高地址使用相同同步和工作量，只有槽位的 20480 字节基址不同。",
                      "地址探针用一个 512 线程 CTA，将每个 16 字节向量内的四个 32 位全局序号复制到相同共享位置再读回。"
                      "每个容量的完整结果存于原始文件，可按 4 KiB 页复核。该探针的直线载入和投影的谓词载入不同。",
                      "同批 eager 与所有 MACA 实现使用同一输入，原生实现共用同一输出地址。三组精度检查包括 GPU eager、CPU 和按源码中间舍入的 FP64。"
                      "仅原计划匹配的双槽 BSM 有事前模型核体估计。"],
            "address_checks": patterns, "comparisons": comparisons, "cases": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", type=Path, default=Path("build/operator_evidence"))
    p.add_argument("--out", type=Path, default=Path("build/operator_rounds/k128-correctness-98213.json"))
    args = p.parse_args()
    result = score(args.evidence)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
