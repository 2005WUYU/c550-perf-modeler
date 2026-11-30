"""Calibrate paired K-fragment reads and capture fresh source-only GEMM forecasts."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
from math import ceil, prod
import re

from source_operator_round import DEFAULT_PROFILE, ROOT, predictor_fingerprint, timestamp
from c550_grouped_pipeline_98731 import panel_variant
from score_gemm_k_panels import compiled_sites, mid_invocation
from vllm_gemm_replay import lower_panels
from vllm_predict_contracts import predict

ROUND = "gemm-native-feed-98931"
EVIDENCE = ROOT / "build/operator_evidence"


def load(name):
    with gzip.open(EVIDENCE / f"{ROUND}-{name}.json.gz", "rt") as f:
        return json.load(f)


def save(name, data):
    with gzip.open(EVIDENCE / f"{ROUND}-{name}.json.gz", "wt") as f:
        json.dump(data, f, separators=(",", ":"))


def calibrate():
    raw = load("packed-cadence")
    points = {}
    for row in raw["cases"]:
        medians = {key: median(sum(e["duration_us"] for e in call) for call in repeats)
                   for key, repeats in row["invocations"].items()}
        slopes = {name: round((medians[f"{mode}/113"] - medians[f"{mode}/17"]) * 1000 / (96 * row["waves"]), 5)
                  for mode, name in enumerate(("lds64", "lds128", "register"))}
        layout = "xor" if row["xor"] else "linear"
        points.setdefault(str(row["width"]), {}).setdefault(layout, {})[str(row["waves"])] = slopes
    path = EVIDENCE / f"{ROUND}-packed-cadence.json.gz"
    data = json.loads(DEFAULT_PROFILE.read_text())
    data["compute"]["matrix_load_issue"]["packed_k_pair"] = dict(
        source=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        scope="C550 MACA 3.9 wave64 BF16 K32, equal MMA recurrence. One CTA per CU. "
              "Nanoseconds per wave per two MMA, median Kineto slopes at 17 and 113 K pairs. "
              "Probe also records 65 pairs. Register-only control isolates exposed operand service.",
        ns_per_k_pair_by_tile_k=points)
    DEFAULT_PROFILE.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def prepare():
    rows = []
    for m, n, k in ((166, 2048, 2048), (147, 2304, 1808), (173, 2176, 1536), (221, 2432, 1760)):
        contract = dict(code="def operator(x, weight):\n    return torch.nn.functional.linear(x, weight)",
                        inputs=dict(x=dict(shape=[m,k], dtype="bf16"),
                                    weight=dict(shape=[n,k], dtype="bf16", role="weight")),
                        outputs=dict(shape=[m,n], dtype="bf16"),
                        precision=dict(min_acc_dtype="fp32", atol=1e-5, rtol=0.016))
        _, report = predict(("GEMM", contract, DEFAULT_PROFILE))
        scalar, _, _ = lower_panels(report, (m,n,k))
        scalar = panel_variant(scalar, packed_k=False)
        issue = report["selected"]["stages"][0]["matrix_loop"]["shared_operand_issue"]
        rows.append(dict(dims=[m,n,k], contract=contract, report=report,
                         programs={"lds64":scalar, "lds128":panel_variant(scalar, packed_k=True)},
                         selected=issue.get("selected_feed", "lds64"),
                         new_shape=[m,n,k] not in ([166,2048,2048],[147,2304,1808])))
    save("plans", dict(finished_utc=timestamp(), profile_sha256=hashlib.sha256(DEFAULT_PROFILE.read_bytes()).hexdigest(),
                       model_sha256=predictor_fingerprint(), cases=rows))


def summarize():
    plan = load("plans")
    replay = load("replay")
    controls = load("numerical")
    calibration = load("shared")
    native_isa = load("native-isa")["bundles"]
    ours = load("selected-isa")
    decoded = {row["symbol"]: row for row in native_isa[0]["kernels"]}
    previous = json.load(gzip.open(EVIDENCE / "gemm-shared-tail-98922-raw.json.gz"))
    old = {tuple(row["dims"]): row["profiles"] for row in previous["cases"]}
    measured = {tuple(r["dims"]): r for r in replay["cases"]}
    carries = {tuple(r["dims"]): r for r in controls["cases"]}
    rows = []
    for p in plan["cases"]:
        dims = tuple(p["dims"])
        r, control = measured[dims], carries[dims]
        selected = p["selected"]
        report = p["report"]
        pred = report["device_body_us"]
        profiles = r["profiles"]
        actual = profiles[selected]["us"]
        native = profiles["native"]["us"]
        contract = p["contract"]
        gaussian = r["gaussian_fp64"][selected]
        native_activity, = mid_invocation(profiles["native"])
        isa = decoded[native_activity["name"]]
        phases = isa["phases"]
        repeats = ceil(dims[2] / int(re.search(r"_tn_\d+x\d+x(\d+)", isa["symbol"])[1]))
        def wave_shared(phase):
            counts = phases[phase]["op_counts"]
            return sum(counts.get(op, 0) for op in ("lds_b32", "lds_b64", "lds_b128"))
        reads_per_wave = wave_shared("entry") + (repeats - 1) * wave_shared("loop") + wave_shared("drain_and_epilogue")
        grid = prod(native_activity["details"]["grid"])
        block = prod(native_activity["details"]["block"])
        expected = reads_per_wave * grid * block // 64
        tile_n, tile_m = map(int,re.search(r"_tn_(\d+)x(\d+)x",isa["symbol"]).groups())
        output_ctas = ceil(dims[0]/tile_m) * ceil(dims[1]/tile_n)
        output_reads = reads_per_wave * output_ctas * block // 64
        observed = profiles["native"]["pmu"]["sdk_counts"]["shared_load_transactions"]
        model = report["selected"]
        stage = model["stages"][0]
        loop = stage["matrix_loop"]
        timing = {}
        for name, observation in profiles.items():
            timing[name] = {key: observation[key] for key in ("us","samples_us")}
            timing[name]["mcpti"] = observation["pmu"]["sdk_counts"]
        reference = old.get(dims)
        details = dict(original_contract=contract, kernel_spec=report["kernel_spec"],
                       prediction_timestamp=plan["finished_utc"], selected_strategy=model["strategy"],
                       stage_cost=stage, search=report["search"], predicted_us=pred, native_us=native,
                       selected_implementation_us=actual, signed_vs_native_us=round(pred-native,3),
                       signed_vs_selected_us=round(pred-actual,3), selected_minus_native_us=round(actual-native,3),
                       original_98922_sample_us=({n:reference[n]["us"] for n in ("native","live_k")}
                                               if reference else None),
                       matched_tile_comparison=timing, gaussian_vs_fp64=r["gaussian_fp64"],
                       integer_bitwise_diagnostic=r["integer_fp64"],
                       numerical_controls={name:dict(us=prof["us"],gaussian_fp64=control["gaussian_fp64"][name],
                                                      integer_bitwise=control["integer_fp64"][name])
                                           for name,prof in control["profiles"].items()},
                       selected_isa={k:compiled_sites(ours, cfg) for k,cfg in p["programs"].items()},
                       native_isa=dict(symbol=isa["symbol"], function_sha256=isa["sha256"], proof=isa["verified"],
                                       phases=phases, launched_ctas=grid, threads=block, k_panels=repeats,
                                       predicted_whole_wave_reads=expected, observed_shared_ld_transactions=observed,
                                       difference=observed-expected, difference_pct=round(100*(observed/expected-1),3),
                                       logical_nonempty_output_ctas=output_ctas, reads_for_logical_ctas=output_reads,
                                       difference_pct_vs_logical=round(100*(observed/output_reads-1),3),
                                       scope="静态计数单列整个启动网格与非空输出分块。跨 wave 谓词及硬件计数器观测范围会改变动态计数。"),
                       classification="所选实现未满足声明精度，预测耗时未得到验证",
                       ordinal_within_timing_replay="21 次交错 Kineto 采样，每个闭包一个设备核")
        events = [{**e,"lane_name":"原生 mcBLAS"} for e in mid_invocation(profiles["native"])]
        comparisons = []
        for name, label, result in (("lds64","同分块 LDS64",profiles), ("lds128","所选 LDS128",profiles),
                                    ("vector_carry","独立 K16 + 向量 FP32",control["profiles"])):
            comparisons += [{**e, "lane_name":label} for e in mid_invocation(result[name])]
        rows.append(dict(case_id="gemm-"+"x".join(map(str,dims)),op="BF16 线性投影",shapes=list(dims),dtype="bf16",
                         prediction=dict(predicted_us=pred,events=[dict(name="选择的 GEMM",start_us=0,duration_us=pred)]),
                         actual=dict(events=events,comparison_events=comparisons,
                                     samples_us=profiles["native"]["samples_us"],details=details),
                         analysis=(f"{'新形状' if p['new_shape'] else '历史形状复测'}。预测 {pred:.3f} µs，"
                                   f"原生 {native:.3f} µs，按所选策略实现 {actual:.3f} µs。"
                                   f"同分块 LDS64 实现 {profiles['lds64']['us']:.3f} µs。"
                                   f"所选实现有 {gaussian['outside_tolerance']}/{gaussian['elements']} 个高斯输入输出元素"
                                   f"超出与 FP64 参考比较的容差。向量 FP32 累加的对照有 "
                                   f"{control['gaussian_fp64']['vector_carry']['outside_tolerance']} 个超差，"
                                   f"耗时 {control['profiles']['vector_carry']['us']:.3f} µs。")))
    summary = dict(round_id=ROUND,device=replay["device"],
                   description="C550 BF16 GEMM 取数、MMA 寄存器复用与累加精度",
                   summary="C550 真机测了四个 BF16 GEMM，包含两个新形状。"
                           "所选实现以 128 位 shared 读成对供给 MMA，在四组同分块对照中均加速，仍慢于原生。"
                           "改用向量 FP32 累加后，四组高斯输入的输出均在声明容差内，时间增加。",

                   notes=["时间统一使用单个设备核的 Kineto P50。每个原生符号在同镜像两份 mcBLAS 设备档案均找到了逐字节相同的函数。",
                          "64×64 原生核的热循环每个 wave 发出 16 条 LDS128 和 64 条 BF16 MMA。"
                          "16 组输出寄存器各执行 4 次 MMA，四个 wave 合计覆盖 K256。"
                          "输出阶段另有 shared 跨 wave 交换。当前所选实现沿输出维分配 wave。",
                          "104 个单 wave CTA 的微探针在广播、连续与步长 32 下，LDS32/64/128 每种均在 7 轮读到 721、"
                          "31 轮读到 3193。多个 grid 的少计量随调度变化，保留原始 PMU 读数。",
                          "原生与自写的每条 ISA 对照、计数明细以及未解码范围均可在案例详情中查看。"],
                   probe_grid_counts={x["grid_ctas"]:x["pmu"]["sdk_counts"]["shared_load_transactions"]
                                      for x in calibration["grid_sweep"]},
                   evidence=[str(p.relative_to(ROOT)) for p in sorted(EVIDENCE.glob(ROUND+"-*"))],cases=rows)
    path = ROOT / "build/operator_rounds" / (ROUND+".json")
    path.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("calibrate", "prepare", "summarize"))
    args = p.parse_args()
    {"calibrate": calibrate, "prepare": prepare, "summarize": summarize}[args.mode]()
