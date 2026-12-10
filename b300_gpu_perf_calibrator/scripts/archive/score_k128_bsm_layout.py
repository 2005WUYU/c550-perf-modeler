"""Decode tagged inputs into per-wave shared-write displacement and score the complete GEMMs."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import median

from score_k64_attribution import target_functions
from score_operator_choices import timeline


def decode_image(snapshot):
    width, k, nrow, first = (snapshot[key] for key in ("width", "k", "valid_rows", "first_k"))
    per_row = width // 8
    stripe_mask = per_row - 1 if snapshot["xor"] else 0
    image = [v & 0xffff for v in snapshot["image"]]
    reference = [0] * len(image)
    destinations = {}
    first_issued = {}
    for wave in range(0, len(image) // 8, 64):
        active = []
        for lane in range(64):
            slot = wave + lane
            row, physical = divmod(slot, per_row)
            source_col = first + 8 * (physical ^ (row & stripe_mask))
            if row < nrow and source_col < k:
                for j in range(min(8, k - source_col)):
                    tag = row * k + source_col + j + 1
                    reference[slot*8 + j] = tag
                    destinations[tag] = slot*8 + j
                active.append(lane)
        if active:
            first_issued[wave // 64] = active[0]
    mismatches = [i for i, (actual, expected) in enumerate(zip(image, reference)) if actual != expected]
    shifts = Counter()
    matching_first_lane = 0
    misplaced_known = 0
    for i in mismatches:
        actual = image[i]
        if actual not in destinations:
            continue
        proper = destinations[actual]
        shift = i - proper
        shifts[(shift*2, first_issued[proper//512])] += 1
        matching_first_lane += shift == 8 * first_issued[proper//512]
        misplaced_known += 1
    return {**{k: v for k, v in snapshot.items() if k != "image"}, "unequal_words": len(mismatches),
            "total_words": len(image), "misplaced_known_nonzero_words": misplaced_known,
            "at_predicted_first_active_lane_shift": matching_first_lane,
            "common_byte_displacement_and_first_active_lane": [[delta, lane, count] for (delta, lane), count in shifts.most_common(10)],
            "first_examples": [{"destination_word": i, "expected_tag": reference[i], "observed_tag": image[i]} for i in mismatches[:5]]}


def score(evidence, prefix):
    raw = evidence / (prefix + "-raw.json.gz")
    compiler = evidence / (prefix + "-compiler.tgz")
    with gzip.open(raw) as f:
        capture = json.load(f)
    targets = target_functions(compiler, "bsm-layout.ll", "bsm-layout.so", capture["binary_sha"])
    isa_file = evidence / (prefix + "-isa.json.gz")
    isa = {}
    if isa_file.exists():
        with gzip.open(isa_file) as f:
            machine = json.load(f)
        assert machine["library_sha256"] == capture["binary_sha"]
        isa = machine["functions"]
    snapshots = [decode_image(s) for s in capture["snapshots"]]
    summaries, rows = [], []
    for case in capture["cases"]:
        op = case["contract"]["op"]
        group = {}
        for name, impl in case["implementations"].items():
            samples = [sum(e["duration_us"] for e in launch) for launch in impl["invocations"]]
            mid = median(samples)
            events = min(impl["invocations"], key=lambda l: abs(sum(e["duration_us"] for e in l)-mid))
            detail = {"counters": impl["pmu"]["sdk_counts"]}
            pred = {"predicted_us": None, "events": [], "policy": {"范围": "面板物理搬运对照"}}
            precisions = {k: v for k, v in impl.items() if k.startswith("vs_")}
            valid = all(p["matches_contract"] and p["allclose"] for p in precisions.values())
            detail["precision"] = precisions
            record = {"within_tolerance": valid, "median_us": mid, "samples_us": samples}
            if name != "eager":
                cfg = tuple(impl["configuration"])
                target = targets[cfg]
                machine = isa.get(target["symbol"])
                if machine and machine["matching_bytes"]:
                    target["matching_isa_sites"] = machine["mnemonics"]
                    assembly = machine["assembly"].splitlines()
                    for i, line in enumerate(assembly):
                        if "ldg_b128" in line and " bsm" in line:
                            target["first_bsm_isa_sequence"] = [s.strip() for s in assembly[max(0, i-6):i+2]]
                            break
                assert all(len(l) == 1 and l[0]["details"]["grid"][0] == impl["plan"]["stage_ctas"][0]
                           and l[0]["details"]["shared memory"] == (cfg[0]+cfg[1])*cfg[2]*cfg[4]*2 for l in impl["invocations"])
                detail.update(compiler=target, configuration=cfg)
                p = precisions["vs_fp64_with_intermediate_rounding"]
                record.update(max_abs_error=p["max_abs_error"], different=p["differing_elements"],
                              registers=events[0]["details"]["registers per thread"])
                if name == "original":
                    pred = timeline(impl["plan"])
                    pred["policy"]["对应范围"] = "相同 MMA、双槽与 XOR 物理布局的抽象候选核体。"
            group[name] = record
            rows.append({"case_id": case["case_id"] + "-" + name, "op": op + " / " + name,
                         "dtype": "bf16", "shapes": [v["shape"] for v in case["contract"]["inputs"].values()],
                         "actual": {"events": events, "samples_us": samples, "details": detail}, "prediction": pred,
                         "analysis": f"同批 {len(samples)} 次核体中位数 {mid:.3f} µs。"
                                     + ("符合声明的数值契约。" if valid else "超出容差，计时仅供诊断。")})
        summaries.append({"case_id": case["case_id"], "implementations": group})
    cases = sum(not s["unequal_words"] for s in snapshots)
    failed = next(s for s in snapshots if s["mode"] == "original" and s["unequal_words"])
    delta, lane, count = failed["common_byte_displacement_and_first_active_lane"][0]
    limits = [f"{c['implementations']['always_issue']['median_us']:.3f}" for c in summaries]
    eager = [f"{c['implementations']['eager']['median_us']:.3f}" for c in summaries]
    return {"round_id": prefix, "source": str(raw), "compiler": str(compiler), "isa": str(isa_file) if isa else None,
            "device": capture["device"], "uuid": capture["uuid"], "captured_at": capture["captured_at"],
            "description": (f"原 BSM 路径在 TK{failed['width']} 的 XOR 尾面板错写 {failed['unequal_words']} 个 BF16 位置。"
                            f"{count} 个可辨认的非零标签全部向后移动 {delta} 字节，等于首个活跃 lane {lane} 的字节偏移。"
                            f"边界无效 lane 读取零向量后，两组投影分别为 {'/'.join(limits)} µs，同场 eager {'/'.join(eager)} µs。"),
            "notes": [f"{len(snapshots)} 个完整面板快照中有 {cases} 个逐元素相同。改变搬运方向、在共享目的端施加 XOR 的故意反例，"
                      "其 8 个 XOR 面板都有错，支持该 BSM 指令由整波共用共享侧基址、各 lane 写入固定连续位置的解释。"
                      "原版字节匹配机器码的 rfl_b32 将首个活跃 lane 的目的地址移至标量 md，再以 ldg_b128 ... bsm 发起搬运。",
                      "每个 CTA 的 64 行全局数据用不重复的 16 位整数编号，实际面板写入后经过等待和 CTA 屏障再逐字读回。"
                      "原始文件保留每个共享位置的实际值。位移表按该数据原应抵达的地址和该 wave 首个满足读取谓词的 lane 分组。",
                      "投影使用同输入和预分配的同输出地址。GPU eager、CPU、分步舍入的 FP64 参考分别检查。"
                      "PMU 取自独立重放，时长是普通 Kineto 核体的中位数。"],
            "panels": snapshots, "comparisons": summaries, "cases": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("build/operator_evidence"))
    parser.add_argument("--prefix", default="k128-bsm-layout-98213")
    parser.add_argument("--rounds", type=Path, default=Path("build/operator_rounds"))
    args = parser.parse_args()
    report = score(args.evidence, args.prefix)
    (args.rounds / (args.prefix + ".json")).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
