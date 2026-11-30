"""Join signed forecasts, executed geometry, relocated ISA, and hot/cold PMU for the C550 panel study."""

from collections import Counter
import gzip
from math import ceil
import re
import struct
from statistics import median
import tarfile

from c550_pipeline_98731 import EVIDENCE, ROUND
from source_operator_round import ROOT, fingerprint, read_json, write_json
from verify_projection_relocations import verify

TITLES = {
    "initial_selection": "原模型选中实现",
    "large_two": "大块 · 两槽",
    "large_four": "大块 · 四槽",
    "four_one_ahead": "四槽 · 每次只预取一块",
    "four_wait_after_copy": "四槽 · 预取后追加等待",
    "four_rolling": "四槽 · 每次计算一块",
    "four_grouped": "四槽 · 每次计算两块",
    "reselected": "重新选择的实现",
    "mcblas": "mcBLAS",
}


def compiler_evidence(stem, raw):
    tar_path = EVIDENCE / f"{stem}-compiler.tgz"
    isa_path = EVIDENCE / f"{stem}-isa.json.gz"
    obj_path = EVIDENCE / f"{stem}-object.gz"
    disassembly = read_json(isa_path)
    with tarfile.open(tar_path) as archive:
        lib = archive.extractfile("native-panel.so").read()
        ir = archive.extractfile("native-panel.ll").read()
        bindings = archive.extractfile("native_panel_bindings.inc").read().decode()
    if (
        fingerprint(lib) != raw["compiler"]["binary_sha256"]
        or fingerprint(ir) != raw["compiler"]["ir_sha256"]
    ):
        raise ValueError("Compiler bundle differs from the executed program")
    verified = verify(lib, gzip.decompress(obj_path.read_bytes()), disassembly)
    link_path = EVIDENCE / f"{stem}-linked.json"
    write_json(link_path, verified)
    functions = {}
    for symbol, row in disassembly["functions"].items():
        config = tuple(map(int, re.findall(r"L[ib]([0-9]+)E", symbol)))
        certificate = verified["functions"][symbol]
        assert certificate["matches_after_linking"]
        assembly = row["assembly"].splitlines()
        waits = Counter(line.strip() for line in assembly if line.strip().startswith("arrive "))
        ops = row["mnemonics"]
        assert "native_panel<" + ",".join(map(str, config)) + ">" in bindings
        functions[config] = {
            "symbol": symbol,
            "verified": certificate,
            "static_instruction_sites": sum(ops.values()),
            "mma": ops.get("mma_16x16x16bf16", 0),
            "shared_ld_b64": ops.get("lds_b64", 0),
            "bsm_ld_b128": sum(bool(re.search(r"\bldg_b128\b.*\bbsm\b", x)) for x in assembly),
            "barrier": ops.get("barrier", 0),
            "arrive_operands": dict(waits),
        }
    return functions, {
        "binary_sha256": fingerprint(lib),
        "executed_functions": len(functions),
        "archive": str(tar_path),
        "isa": str(isa_path),
        "relocations": str(link_path),
        "object": str(obj_path),
    }


def vendor_functions():
    """Join each stripped function, its descriptor, and the named kernel in the vendor ELF note."""
    functions = {}
    for tag in ("four", "heldout"):
        source = EVIDENCE / f"{ROUND}-vendor-{tag}.json.gz"
        record = read_json(source)
        note, = record["notes"]
        md = note["metadata"]
        symbol = record["symbol"]
        assert md[".name"] == symbol and md[".kd_symbol"] == symbol + ".kd"
        sections = {}
        for obj in record["objects"]:
            data = bytes.fromhex(obj["hex"])
            assert len(data) == obj["symbol_size"] and fingerprint(data) == obj["sha256"]
            sections[obj["section"]] = {k:v for k,v in obj.items() if k != "hex"}
        text, descriptor = sections[".text"], sections[".rodata"]
        raw_descriptor = next(bytes.fromhex(o["hex"]) for o in record["objects"] if o["section"] == ".rodata")
        relative, = struct.unpack_from("<q", raw_descriptor, 16)
        assert descriptor["object_file_offset"] + relative == text["object_file_offset"]
        functions[symbol] = {
            "archive": str(source), "archive_sha256": fingerprint(source.read_bytes()),
            "library":record["library"], "elf_sections":sections,
            "descriptor_entry_relative_offset":relative, "metadata_namespace":note["namespace"],
            "note_type":note["note_type"], "mtreg_count":md[".mtreg_count"], "streg_count":md[".streg_count"],
            "shared_bytes":md[".share_memory_size"], "private_bytes":md[".private_memory_size"],
            "max_block_size":md[".max_block_size"], "kernel_argument_count":len(md[".args"]),
            "kernel_argument_bytes":md[".kernarg_size_bytes"], "kernel_argument_alignment":md[".kernarg_align_bytes"],
            "scope":"库内 ELF 函数原始机器码、描述符和核资源元数据。每次 Kineto 对齐符号、shared 和寄存器字段。"
                    "缓存分级、各阶段操作数所在位置、实际在途拷贝数以及等待指令顺序仍需可验证的机器码解码。",
        }
    return functions


def pmu_counts(observation):
    return {
        name: {"median": v["median_total"], "samples": [s["total"] for s in v["samples"]]}
        for name, v in observation["events"].items()
    }


def score_batch(stem, batch, public, control, peak, vendor):
    raw_path = EVIDENCE / f"{stem}-raw.json.gz"
    raw = read_json(raw_path)
    plan_path = EVIDENCE / f"{stem}-plans.json"
    plan = read_json(plan_path)
    assert raw["plan_sha256"] == fingerprint(plan_path.read_bytes())
    functions, files = compiler_evidence(stem, raw)
    summaries, rows = {}, []
    for item, observed in zip(plan["cases"], raw["cases"], strict=True):
        cid = item["case_id"]
        assert cid == observed["case_id"]
        m, n, k = item["dims"]
        totals = {}
        for name, data in observed["measurements"].items():
            runs = data["invocations"]
            samples = [sum(e["duration_us"] for e in events) for events in runs]
            middle = median(samples)
            representative = min(range(len(runs)), key=lambda i: abs(samples[i] - middle))
            rendered = runs[representative]
            timing_scope = (
                "首次运行前已记录原模型预测与真实发射配置。逐程序的等待分组计价在该批采集后完成，作为回放。"
                if batch == "ring"
                else "成组批开始前已记录所选实现、公开模型及按实际等待分组的逐程序计价。"
            )
            policy = {
                "时间顺序": timing_scope,
                "公开入口预测": public[cid],
                "完整先验候选文件": str(EVIDENCE / f"{ROUND}-implemented-candidates.json.gz"),
                "数学工作": 2 * m * n * k,
                "BF16 突发峰值计算参考 (µs)": 2 * m * n * k / (peak * 1e6),
            }
            details = {
                "全元素核对": data["checks"],
                "热态 PMU": pmu_counts(data["hot_pmu"]),
                "驱逐后 PMU": pmu_counts(data["cold_pmu"]),
                "PMU 计数范围": "完整单次前向，计数器分组独立采样，各三次。",
                "轨迹采样数": len(runs),
            }
            if name == "mcblas":
                symbol = rendered[0]["name"]
                binary = vendor[symbol]
                for run in runs:
                    event, = run
                    assert event["name"] == symbol
                    assert event["details"]["registers per thread"] == binary["mtreg_count"]
                    assert event["details"]["shared memory"] == binary["shared_bytes"]
                details["实际调用的库函数、描述符与对象元数据"] = binary
                estimate = public[cid]["implemented"]
                note = "模型策略与实际库派发遵循同一输入契约。库的符号、发射几何和片上资源来自设备轨迹。"
                policy["比较范围"] = note
            else:
                cfg = tuple(item["programs"][name])
                sites = functions[cfg]
                for events in runs:
                    (event,) = events
                    args = re.search(r"native_panel<([^>]+)>", event["name"]).group(1)
                    actual = tuple(
                        int(x.strip().replace("true", "1").replace("false", "0")) for x in args.split(",")
                    )
                    assert cfg == actual and event["details"]["grid"] == [
                        ceil(m / cfg[0]) * ceil(n / cfg[1]),
                        1,
                        1,
                    ]
                    assert event["details"]["block"] == [cfg[3], 1, 1]
                quote = control[batch + "/" + cid][name]
                estimate = quote.get("body_us")
                policy["同一排布的模型估计"] = quote
                trips = ceil(k / cfg[2])
                grp = cfg[20] if len(cfg) > 20 else 1
                details.update(
                    {
                        "实际代码参数": cfg,
                        "编译证据": sites,
                        "物理 shared 槽数": cfg[4],
                        "K 面板数": trips,
                        "每次等待的稳态提交面板数": grp,
                        "核源码 CTA 汇合次数": ceil(trips / grp) * (1 + int(bool(cfg[19]))),
                        "最初发出的面板数": min(trips, grp if grp > 1 else cfg[18]),
                        "指令计数范围": "ISA 给出重定位后与真机字节一致的函数静态位点，含循环、尾块与分支；动态整次指令由 PMU 单列。",
                    }
                )
                schedule = "成组双缓冲" if grp > 1 else "逐面板环形缓冲"
                note = (
                    f"{schedule}使用 {cfg[4]} 个物理 shared 槽，稳态每组 {grp} 个面板。"
                    f"单 CTA 共 {trips} 个 K 面板，源码 CTA 汇合 {details['核源码 CTA 汇合次数']} 次。"
                )
            body_events = (
                [{"name": "模型核体", "start_us": 0, "duration_us": estimate}] if estimate is not None else []
            )
            rows.append(
                {
                    "case_id": f"{batch}-{cid}-{name}",
                    "op": f"{cid} · {TITLES[name]}",
                    "shapes": {"M": m, "N": n, "K": k},
                    "dtype": "BF16",
                    "prediction": {"events": body_events, "predicted_us": estimate, "policy": policy},
                    "actual": {"events": rendered, "samples_us": samples, "details": details},
                    "analysis": f"{note} 9 次设备活动累计中位数 {middle:.3f} µs。",
                }
            )
            totals[name] = {
                "us": middle,
                "samples": samples,
                "predicted_us": estimate,
                "symbols": [e["name"] for e in rendered],
                "grid": [e["details"]["grid"] for e in rendered],
                "resources": [
                    [e["details"]["registers per thread"], e["details"]["shared memory"]] for e in rendered
                ],
                "out_of_tolerance": {k: v["outside_tolerance"] for k, v in data["checks"].items()},
                "hot_ex_inst": data["hot_pmu"]["events"]["ex_inst_executed"]["median_total"],
                "hot_global_load": data["hot_pmu"]["events"]["global_load"]["median_total"],
            }
        summaries[cid] = totals
    files.update(
        raw=str(raw_path),
        raw_sha256=fingerprint(raw_path.read_bytes()),
        plan=str(plan_path),
        plan_sha256=raw["plan_sha256"],
        device=raw["device"],
        uuid=raw["uuid"],
        plan_created_at=plan["created_at"],
        capture_started_at=raw["captured_at"],
    )
    return rows, summaries, files


def main():
    stages = ("initial", "expanded", "grouped", "implemented")
    data = {s: read_json(EVIDENCE / f"{ROUND}-{s}.json") for s in stages}
    public = {}
    for ver, report in data.items():
        for c in report["cases"]:
            r = c["report"]
            public.setdefault(c["case_id"], {})[ver] = r["device_body_us"]
    controls = read_json(EVIDENCE / f"{ROUND}-concrete.json")["cases"]
    peak = read_json(ROOT / "profiles/c550_operator_profile.json")["compute"]["units"]["mma_bf16"][
        "peak_rate_tops_burst"
    ]
    cases, summaries, archives = [], {}, {}
    vendor = vendor_functions()
    for suffix, batch in (("", "ring"), ("-grouped", "grouped")):
        rows, summaries[batch], archives[batch] = score_batch(ROUND + suffix, batch, public, controls, peak, vendor)
        cases.extend(rows)
    base = summaries["ring"]
    extra = summaries["grouped"]
    changes = {
        cid: {
            "two_to_four_us": r["large_four"]["us"] - r["large_two"]["us"],
            "same_slots_change_lead_us": r["large_four"]["us"] - r["four_one_ahead"]["us"],
            "extra_wait_us": r["four_wait_after_copy"]["us"] - r["large_four"]["us"],
            "grouped_minus_rolling_us": extra[cid]["four_grouped"]["us"] - extra[cid]["four_rolling"]["us"],
        }
        for cid, r in base.items()
    }
    old = extra["heldout"]["initial_selection"]["us"]
    new = extra["heldout"]["reselected"]["us"]
    summary = (
        f"128×128×32 的双操作数完整面板占 16 KiB。84、162、110 个 CTA 时，两槽换四槽的设备时间分别改变 "
        + "、".join(f"{changes[k]['two_to_four_us']:+.3f}" for k in base)
        + " µs。"
        "后两种网格超过本卡104个计算单元，64 KiB单块占用使最忙单元需要第二批驻留。"
        f"留出形状的原选和重新选择的原生实现同场为 {old:.3f}/{new:.3f} µs。"
        "库的前两项使用同一个 128×128×128 四级符号。已从实际设备 ELF 提取该函数 10,896 B 机器码、"
        "64 B 描述符及资源元数据，224 个线程寄存器和 65,536 B shared 与 Kineto 一致；"
        "留出库核体 7,104 B，154 个线程寄存器和 49,152 B shared。机器码内部的每级操作数位置及等待顺序仍未解码。"
    )
    heldout = extra["heldout"]
    first, last = heldout["initial_selection"], heldout["reselected"]
    summary += (
        f"留出旧/新核每 CTA 的 shared 分配为 {first['resources'][0][1]:,}/{last['resources'][0][1]:,} B，"
        f"整次动态指令 {first['hot_ex_inst']:,}/{last['hot_ex_inst']:,}，"
        f"动态全局读 {first['hot_global_load']:,}/{last['hot_global_load']:,}。"
    )
    metadata = {
        k: {
            "forecast": str(EVIDENCE / f"{ROUND}-{k}.json"),
            "candidates": str(EVIDENCE / f"{ROUND}-{k}-candidates.json.gz"),
            "sha256": fingerprint((EVIDENCE / f"{ROUND}-{k}.json").read_bytes()),
            "completed_at": v["completed_at"],
        }
        for k, v in data.items()
    }
    model_archive = EVIDENCE / f"{ROUND}-implemented-model.tgz"
    metadata["implemented"]["model_archive"] = str(model_archive)
    metadata["implemented"]["model_archive_sha256"] = fingerprint(model_archive.read_bytes())
    for version, recorded in metadata.items():
        recorded["model_sha256"] = data[version]["model_sha256"]
        recorded["before_capture_by_batch"] = {
            label: recorded["completed_at"] < archive["capture_started_at"]
            for label, archive in archives.items()
        }
    timing_errors = {
        version: {
            "signed_us": {cid: public[cid][version] - v["mcblas"]["us"] for cid, v in base.items()},
            "wape_pct": 100
            * sum(abs(public[cid][version] - v["mcblas"]["us"]) for cid, v in base.items())
            / sum(v["mcblas"]["us"] for v in base.values()),
        }
        for version in ("initial", "implemented")
    }
    grouped_error = {cid: public[cid]["implemented"] - v["mcblas"]["us"] for cid, v in extra.items()}
    timing_errors["implemented_vs_grouped_capture"] = {
        "signed_us": grouped_error,
        "wape_pct": 100
        * sum(abs(v) for v in grouped_error.values())
        / sum(v["mcblas"]["us"] for v in extra.values()),
    }
    summary += (
        f" 新模型对第二批同场库的三项 WAPE 为 {timing_errors['implemented_vs_grouped_capture']['wape_pct']:.2f}%。"
        "单例重选在留出输入上更慢，已保留原始计划、实作和输出容差差额。"
    )
    write_json(
        ROOT / "build/operator_rounds" / f"{ROUND}.json",
        {
            "round_id": ROUND,
            "device": archives["ring"]["device"],
            "uuid": archives["ring"]["uuid"],
            "description": "C550 大块四级流水 · 物理缓冲、成组预取与跨面板等待",
            "notes": summary,
            "raw": archives["ring"]["raw"],
            "archives": archives,
            "vendor_functions": vendor,
            "signed_forecasts": metadata,
            "concrete_forecast": str(EVIDENCE / f"{ROUND}-concrete.json"),
            "summary_by_case": summaries,
            "controlled_differences": changes,
            "model_vs_library": timing_errors,
            "cases": cases,
        },
    )
    journal = EVIDENCE / "iteration-journal.json"
    records = read_json(journal)
    records[ROUND] = summary
    write_json(journal, records)


if __name__ == "__main__":
    main()
