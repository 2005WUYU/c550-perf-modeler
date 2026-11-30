"""Normalize two profiled vLLM projections to the same amount of reduction work."""

import argparse
from collections import Counter
import gzip
import json
from itertools import zip_longest
from math import ceil, prod
from pathlib import Path
import re
from statistics import median

from c550_grouped_pipeline_98731 import panel_variant
from gemm_shared_operand_audit import reconcile
from source_operator_round import (
    DEFAULT_PROFILE,
    ROOT,
    fingerprint,
    predictor_fingerprint,
    read_json,
    timestamp,
    write_json,
)

EVIDENCE = ROOT / "build/operator_evidence"
ROUND = "gemm-k-panel-98911"
CASES = {
    "e623f4296f6413cece6aa4ada4f7a7832a66713f549afcca3127231b8b81719e": "QKV 投影",
    "ed9be0f4ed74e5158795c40a5301c8b6f4cf8b1dcad61f0a263bc0379ba75649": "输出投影",
}


def plan_control():
    from vllm_gemm_replay import lower_panels
    from vllm_predict_contracts import predict

    initial = "vllm-moe-98901-initial-forecasts.json.gz"
    real_id = next(key for key, value in CASES.items() if value == "输出投影")
    real = read_json(EVIDENCE / initial)["forecasts"][real_id]
    # The second contract has a partial row tile and a partial final K panel.
    # Model input contains only PyTorch source, both physical layouts and dtype.
    m, n, k = 147, 2304, 1808

    def bf16(rows, columns, strides):
        return dict(shape=[rows, columns], strides=strides, dtype="bf16", offset_elements=0)

    out = bf16(m, n, [n, 1])
    contract = dict(
        code=real["contract"]["code"],
        inputs={"a": bf16(m, k, [k, 1]), "b": bf16(k, n, [1, k]), "out": out},
        outputs=out,
        precision={},
    )
    holdout_id = "holdout_row_tail_and_odd_k_panels"
    _, holdout = predict((holdout_id, contract, DEFAULT_PROFILE))
    cases = []
    for key, report in ((real_id, real), (holdout_id, holdout)):
        inputs = report["contract"]["inputs"]
        m, k = inputs["a"]["shape"]
        n = inputs["b"]["shape"][1]
        grouped, _, _ = lower_panels(report, (m, n, k))
        rolling = grouped.copy()
        rolling[20] = 1
        cases.append(
            dict(
                id=key,
                dims=[m, n, k],
                contract=report["contract"],
                model_us=report["device_body_us"],
                policy=report["selected"]["strategy"],
                matrix_loop=report["selected"]["stages"][0]["matrix_loop"],
                paired=grouped,
                rolling=rolling,
                # Keep MatrixCarry and the same bank-release barriers. Drain
                # a pending copy before submitting the second one in a group.
                serialize_copies=panel_variant(grouped, wait_between=True),
            )
        )
    result = dict(
        created_at=timestamp(),
        model_sha256=predictor_fingerprint(),
        profile_sha256=fingerprint(DEFAULT_PROFILE.read_bytes()),
        old_plan=initial,
        cases=cases,
        experiments="Compare rolling, grouped, and grouped with a producer-only wait inserted between copies. "
        "The latter two use identical CTA barriers. All share the same tile, block, accumulation and buffers.",
    )
    with gzip.open(EVIDENCE / f"{ROUND}-plan.json.gz", "wt") as stream:
        json.dump(result, stream, separators=(",", ":"))


def mid_invocation(profile):
    calls = profile["invocations"]
    costs = [sum(event["duration_us"] for event in call) for call in calls]
    mid = median(costs)
    return calls[min(range(len(costs)), key=lambda i: abs(costs[i] - mid))]


def timing_lane(profile, name):
    return [{**event, "lane_name": name} for event in mid_invocation(profile)]


def measured_side(profile, k):
    (launch,) = mid_invocation(profile)
    details = launch["details"]
    counts = dict(profile["pmu"]["sdk_counts"])
    # MCPTI returned zero retired instructions for a kernel that produced the
    # reference output. Retain the raw value but exclude it from comparisons.
    comparable = {name: value for name, value in counts.items() if name != "inst_executed"}
    return {
        "symbol": launch["name"],
        "grid": details["grid"],
        "threads_per_cta": prod(details["block"]),
        "wave64_per_cta": prod(details["block"]) / 64,
        "registers_per_thread": details["registers per thread"],
        "shared_bytes_per_cta": details["shared memory"],
        "device_median_us": profile["us"],
        "mcpti_whole_kernel": counts,
        "issues": profile["pmu"]["issues"],
        "mcpti_per_equivalent_k64": {name: value / (k / 64) for name, value in comparable.items()},
    }


def previous_measurements():
    rows = []
    f = read_json(EVIDENCE / "vllm-moe-98901-initial-forecasts.json.gz")["forecasts"]
    raw = read_json(EVIDENCE / "vllm-moe-gemm-98901-raw.json.gz")
    packed = read_json(EVIDENCE / "vllm-moe-gemm-98901-vector-store-raw.json.gz")
    plan = {r["case_id"]: r for r in read_json(EVIDENCE / "vllm-moe-gemm-98901-plans.json")["cases"]}
    for key, op in CASES.items():
        r = next(r for r in raw["cases"] if r["id"] == key)
        pack = next(r for r in packed["cases"] if r["id"] == key)
        cfg = plan[key]["programs"]["selected"]
        m, n, k = r["dims"]
        loop = f[key]["selected"]["stages"][0]["matrix_loop"]
        native = measured_side(r["profiles"]["native"], k)
        selected = measured_side(r["profiles"]["selected"], k)
        native_k = int(re.search(r"_tn_\d+x\d+x(\d+)_", native["symbol"])[1])
        native_cta_windows = prod(native["grid"]) * ceil(k / native_k)
        native["symbol_k_panel_elements"] = native_k
        native["measured_global_load_requests_per_named_cta_k_panel"] = (
            native["mcpti_whole_kernel"]["global_load_requests"] / native_cta_windows
        )
        reads = loop["shared_operand_issue"]
        # Reproduce the source mapping by enumerating each 16x16 output fragment,
        # its wave owner and distinct A/B operand per K16 step. Tail fragments
        # remain native-width fragments even when only some of their rows are live.
        tm, tn, tk, threads, slots = cfg[:5]
        waves, owner_rows = threads // 64, cfg[21]
        a_reads = b_reads = tensor = staged_bsm = 0
        source_staging_bytes = {"a": 0, "b": 0}
        for m0 in range(0, m, tm):
            for n0 in range(0, n, tn):
                owned = [set() for _ in range(waves)]
                # Both sampled kernels issue a whole wave of 16 B direct
                # copies for each live 16-row fragment. Padded rows point at
                # a shared device-global zero vector. They still issue BSM.
                for operand, live in (("a", min(m - m0, tm)), ("b", min(n - n0, tn))):
                    padded_rows = ceil(live / 16) * 16
                    staged_bsm += ceil(padded_rows * (tk // 8) / 64) * ceil(k / tk)
                    source_staging_bytes[operand] += padded_rows * tk * ceil(k / tk) * 2
                for i in range(ceil(min(m - m0, tm) / 16)):
                    for j in range(ceil(min(n - n0, tn) / 16)):
                        if owner_rows:
                            cols = waves // owner_rows
                            wave = (i % owner_rows) * cols + j % cols
                        else:
                            wave = (i * ceil(tn / 16) + j) % waves
                        owned[wave].add((i, j))
                for fragments in owned:
                    a_reads += len({i for i, j in fragments}) * ceil(k / 16)
                    b_reads += len({j for i, j in fragments}) * ceil(k / 16)
                    tensor += len(fragments) * ceil(k / 16)
        assert (tensor, a_reads, b_reads) == (
            loop["mma_wave_instructions"],
            reads["a_fragment_wave_loads"],
            reads["b_fragment_wave_loads"],
        )
        expected_group = (loop.get("producer_schedule") or {}).get("panels_per_wait", loop["buffered_panels"])
        group = cfg[20]
        trips = ceil(k / tk)
        ctas = prod(selected["grid"])
        lowered = dict(
            shared_slots=slots,
            panels_per_cta=trips,
            k_elements_per_panel=tk,
            full_panels=k // tk,
            partial_panel_elements=k % tk,
            wave64_owners_on_full_tile=loop["mma_waves_per_cta"],
            wave64_launched=waves,
            producer_window_panels_scored=expected_group,
            producer_window_panels_emitted=group,
            producer_complete_waits_per_cta=ceil(trips / group),
            cta_ready_barriers_per_cta=ceil(trips / group),
            scored_complete_windows_per_cta=ceil(trips / expected_group),
            counted_mma16x16x16_source=tensor,
            counted_shared_a_pair_loads_source=a_reads,
            counted_shared_b_pair_loads_source=b_reads,
            counted_global_bsm_wave_loads_source=staged_bsm,
            counted_staged_bytes_source=source_staging_bytes,
            global_wave_load_requests_model=loop["global_wave_loads_by_lane_bytes"],
            per_mean_cta_k_panel=dict(
                mma16=tensor / (ctas * trips), shared_reads=(a_reads + b_reads) / (ctas * trips)
            ),
        )
        mc = selected["mcpti_whole_kernel"]
        lib = native["mcpti_whole_kernel"]
        delta = mc["dram_read_transactions"] / lib["dram_read_transactions"] - 1
        pack_us = pack["profiles"]["selected"]["us"]
        packed_store = pack["profiles"]["selected"]["pmu"]["sdk_counts"]["global_store_requests"]
        ratio = selected["device_median_us"] / native["device_median_us"]
        explanation = (
            f"原生与自写核按完整输出的等价 K64 归一。自写核的 DRAM 读事务较原生 {delta:+.1%}，"
            f"设备时间为原生的 {ratio:.2f} 倍。每个 CTA 的预测完成窗口为 {ceil(trips/expected_group)} 个，"
            f"实际发出的源码等待为 {ceil(trips/group)} 个。改为向量写回后 store 请求由"
            f" {mc['global_store_requests']} 降至 {packed_store}，同一实现的耗时由 {selected['device_median_us']:.3f}"
            f" 变为 {pack_us:.3f} µs。"
        )
        if ceil(m / tm) == 1 and native["grid"][0] == 1:
            native_tiles_n = native["grid"][1]
            extra_a = (ceil(n / tn) - native_tiles_n) * m * k * 2
            explanation += (
                f"两个网格都只有一个 M 块，自写核沿 N 使用 {ceil(n/tn)} 个块，原生为 {native_tiles_n} 个。"
                f"按每个 CTA 读取一次 A 计算，同一输入面板多提交 {extra_a / 2**20:g} MiB；B 的逻辑工作量相同。"
                f"原生实测 {lib['global_load_requests']} 次全局读请求，自写源码枚举为 {staged_bsm} 次。"
            )
        rows.append(
            dict(
                case_id=key,
                op=op,
                dtype="bf16",
                shapes=r["dims"],
                prediction=dict(
                    predicted_us=r["predicted_us"],
                    events=[dict(name="原事前设备预测", start_us=0, duration_us=r["predicted_us"])],
                ),
                actual=dict(
                    events=timing_lane(r["profiles"]["selected"], "原自写核"),
                    comparison_events=(
                        timing_lane(r["profiles"]["native"], "同卡 mcBLAS")
                        + timing_lane(pack["profiles"]["selected"], "同分块向量写回")
                    ),
                    details=dict(
                        native=native,
                        selected=selected,
                        source_schedule=lowered,
                        kernels_compiler=raw["compiler"],
                        candidate_store_control_us=pack_us,
                        native_tensor_or_shared_or_barrier_counts=None,
                    ),
                ),
                analysis=explanation,
            )
        )
    return rows


def compiled_sites(isa, config):
    """Map template arguments to the byte-matched function inside the timed binary."""
    for symbol, info in isa["functions"].items():
        arguments = map(int, re.findall(r"L[ib](-?\d+)E", symbol))
        if any(a != b for a, b in zip_longest(arguments, config, fillvalue=0)):
            continue
        row = {
            "symbol_bytes": info["symbol_bytes"],
            "matching_bytes": info["matching_bytes"],
            "executable_sha256": info["executable_sha256"],
        }
        if info["matching_bytes"]:
            opcodes = Counter(line.strip().split()[0] for line in info["assembly"].splitlines() if line.strip())
            # Count bare barrier mnemonics as well as opcodes taking operands.
            row["static_instruction_sites"] = {
                name: opcodes[name] for name in ("barrier", "lds_b64", "lds_b128", "mma_16x16x16bf16")
            }
            row["static_wait_sites"] = dict(
                Counter(
                    line.strip() for line in info["assembly"].splitlines() if line.strip().startswith("arrive ")
                )
            )
        return row


def attach_tail_run(row, capture, shared, case, isa):
    """Keep measurements of the live-tail change separate from the producer control."""
    new = capture["profiles"]["live_k"]
    old = capture["profiles"]["padded_k"]
    native = capture["profiles"]["native"]
    row["actual"]["comparison_events"] += (
        timing_lane(old, "K 尾对照 · 填充整面板")
        + timing_lane(new, "K 尾对照 · 跳过空 K16")
        + timing_lane(native, "K 尾对照 · 同轮 mcBLAS")
    )
    profiles = {}
    for name, result in capture["profiles"].items():
        cfg = case["paired"]
        binary_config = panel_variant(cfg, padded_k=(name == "padded_k"))
        profiles[name] = dict(median_us=result["us"], samples_us=result["samples_us"],
                              shared_ld_transactions=result["pmu"]["events"]["shared_ld_transactions"],
                              sdk_counts=result["pmu"]["sdk_counts"], issues=result["pmu"]["issues"],
                              compiled_function=compiled_sites(isa, binary_config) if isa and name != "native" else None)
    differences = [round(a - b, 3) for a, b in zip(old["samples_us"], new["samples_us"], strict=True)]
    row["actual"]["details"]["shared_k_tail_control"] = dict(
        profiles=profiles, gaussian_fp64=capture["gaussian_fp64"], integer_fp64=capture["integer_fp64"],
        live_vs_padded=capture["live_k_vs_padded_k"], inputs_seed="98911 + case index",
        median_paired_difference_us=median(differences), individual_paired_differences_us=differences,
        live_faster=sum(d > 0 for d in differences), equal=differences.count(0),
        live_slower=sum(d < 0 for d in differences),
    )
    shared["active_k_pruning_status"] = "新旧实现同次配对数据存于 shared_k_tail_control，首次测量独立保留。"
    old_tx = old["pmu"]["sdk_counts"]["shared_load_transactions"]
    new_tx = new["pmu"]["sdk_counts"]["shared_load_transactions"]
    row["analysis"] += (f" 同次复测按整面板、跳过空 K16、原生的顺序，中位耗时分别为 "
                        f"{old['us']:.3f}、{new['us']:.3f}、{native['us']:.3f} µs。"
                        f"前两者的 shared 读事务中位数为 {old_tx:,}、{new_tx:,}；"
                        f"21 对交错计时中修正核快 {sum(d > 0 for d in differences)} 对、相等 "
                        f"{differences.count(0)} 对、慢 {sum(d < 0 for d in differences)} 对。"
                        f"高斯输入的新旧输出逐元素差异 {capture['live_k_vs_padded_k']['differing']} 个。")


def publish():
    path = EVIDENCE / f"{ROUND}-raw.json.gz"
    control = read_json(path) if path.exists() else None
    isa_path = EVIDENCE / f"{ROUND}-isa.json.gz"
    isa = read_json(isa_path) if isa_path.exists() else None
    if control and isa and isa["library_sha256"] != control["compiler"]["binary_sha256"]:
        raise ValueError("Assembly belongs to a different library than the timed kernel.")
    plan = read_json(EVIDENCE / f"{ROUND}-plan.json.gz")
    operand_probe = read_json(DEFAULT_PROFILE)["compute"]["matrix_load_issue"]["mma_shared_operand_issue"]
    tail_path = EVIDENCE / "gemm-shared-tail-98922-raw.json.gz"
    tail_isa_path = EVIDENCE / "gemm-shared-tail-98922-isa.json.gz"
    tail_receipt = EVIDENCE / "gemm-shared-tail-98922-cleanup.json"
    capture = read_json(tail_path) if tail_path.exists() else {}
    tail = {c["id"]: c for c in capture.get("cases", [])}
    tail_isa = read_json(tail_isa_path) if tail_isa_path.exists() else None
    if tail_isa and tail_isa["library_sha256"] != capture["compiler"]["binary_sha256"]:
        raise ValueError("The K-tail assembly belongs to another timed binary.")
    rows = previous_measurements()
    for i, case in enumerate(plan["cases"]):
        m, n, k = case["dims"]
        base, pair = case["rolling"], case["paired"]
        trips = ceil(k / base[2])
        group = pair[20]
        groups = ceil(trips / group)
        release = groups - 1 if pair[4] == group and group > 1 else 0
        counters = dict(
            k_panels=trips,
            last_panel_valid_k=k - (trips - 1) * base[2],
            rolling_arrive=trips,
            rolling_ready_cta_barriers=trips,
            paired_arrive=groups,
            paired_ready_cta_barriers=groups,
            paired_release_cta_barriers=release,
            serialized_arrive=trips,
            serialized_cta_barriers=groups + release,
        )
        row = dict(
            case_id="producer_control_" + case["id"],
            op="逐面板等待 / 成组发出",
            dtype="bf16",
            shapes=[m, n, k],
            prediction=dict(
                predicted_us=case["model_us"],
                events=[dict(name="源码选优", start_us=0, duration_us=case["model_us"])],
            ),
            analysis=f"在同一分块、shared 容量、累加次序和输出映射下，仅改变 {group} 个相邻 K 面板如何发出。",
        )
        if control:
            r = control["cases"][i]
            profiles = r["profiles"]
            paired = profiles["paired"]
            improvements = {}
            for name in ("rolling", "serialize_copies"):
                deltas = [
                    a - b for a, b in zip(profiles[name]["samples_us"], paired["samples_us"], strict=True)
                ]
                improvements[name] = {
                    "median_control_minus_paired_us": round(median(deltas), 3),
                    "faster": sum(d > 0 for d in deltas),
                    "equal": sum(d == 0 for d in deltas),
                    "slower": sum(d < 0 for d in deltas),
                }
            shared_native = profiles["native"]["pmu"]["sdk_counts"]["shared_load_transactions"]
            shared_ours = paired["pmu"]["sdk_counts"]["shared_load_transactions"]
            shared = reconcile(case, profiles, operand_probe)
            before = shared["legacy_source"]["wave_loads"]
            after = shared["corrected_source"]["wave_loads"]
            matched = improvements["serialize_copies"]
            gaussian_close = sum(x["torch_default"] for x in r["gaussian_fp64"].values())
            integer_close = sum(x["torch_default"] for x in r["integer_fp64"].values())
            row["analysis"] += (
                f" 相同 CTA 屏障下，成组核比串行发出快 {matched['faster']} 次、相等 {matched['equal']} 次、"
                f"慢 {matched['slower']} 次，逐对差中位数 {matched['median_control_minus_paired_us']:.3f} µs。"
                f"MCPTI 的 shared 读事务为自写 {shared_ours:,}、原生 {shared_native:,}。"
                f"滚动与成组输出逐元素差异 {r['paired_vs_rolling']['differing']} 个。"
                f"对照独立 FP64 参考，原生和三种自写核在高斯输入上有 {gaussian_close}/4 个满足 PyTorch 的"
                f" BF16 默认容差，在整型输入上有 {integer_close}/4 个满足。"
                f" 源码枚举得到修正前 {before:,} 次 shared 操作数读取，跳过空 K16 子片后为 {after:,} 次。"
                f" 此处的生产者对照样本来自修正前的实现；原生的逐条指令宽度和每个 bank 的冲突仍未知。"
            )
            native_layout = shared["native_grid_with_our_lds64_assumptions"]
            if native_layout:
                minimum = native_layout["min_lds64_wave_loads"]
                row["analysis"] += (f" 在原生 CTA 几何上，沿用自写 LDS64 和双操作数全走 shared 的假设，"
                                    f"即使允许整 CTA 任意复用，至少仍需 {minimum:,} 次读取；"
                                    f"原生计数为该条件下界的 {shared_native / minimum:.1%}。")
            row["actual"] = dict(
                events=timing_lane(r["profiles"]["paired"], "按预测成组发出"),
                samples_us=r["profiles"]["paired"]["samples_us"],
                comparison_events=(
                    timing_lane(r["profiles"]["native"], "同卡 mcBLAS")
                    + timing_lane(r["profiles"]["rolling"], "逐面板等待")
                    + timing_lane(r["profiles"]["serialize_copies"], "相同 CTA 屏障，串行搬运")
                ),
                details=dict(
                    device=dict(
                        host="c550-node-0",
                        physical_gpu=3,
                        pci="0000:5c:00.0",
                        uuid=control["uuid"],
                        torch=control["torch"],
                    ),
                    source_waits_per_cta=counters,
                    shared_operand_reconciliation=shared,
                    control_minus_paired=improvements,
                    counter_scope=(
                        "shared_load_transactions 是 MCPTI 的整核 shared 读取事务；"
                        "global_load_requests 记录全局读请求。BSM 搬入 shared 与 MMA 从 shared "
                        "取操作数为两个方向，事务数也与动态 ISA 指令数具有不同口径。"
                    ),
                    profiles={
                        name: dict(
                            us=p["us"],
                            samples_us=p["samples_us"],
                            mcpti=p["pmu"]["sdk_counts"],
                            issues=p["pmu"]["issues"],
                            runtime_status_cleared_before_launch=p["runtime_status_cleared_before_launch"],
                            compiled_function=compiled_sites(isa, case[name]) if isa and name in case else None,
                        )
                        for name, p in r["profiles"].items()
                    },
                    gaussian_fp64=r["gaussian_fp64"],
                    integer_fp64=r["integer_fp64"],
                    paired_vs_rolling=r["paired_vs_rolling"],
                ),
            )
            if case["id"] in tail:
                attach_tail_run(row, tail[case["id"]], shared, case, tail_isa)
                if tail_receipt.exists():
                    row["actual"]["details"]["shared_k_tail_control"]["driver_console"] = read_json(tail_receipt)["driver_console"]
        else:
            row["actual"] = dict(events=[], details=dict(status="待上机", source_waits_per_cta=counters))
        rows.append(row)
    write_json(
        ROOT / "build/operator_rounds" / f"{ROUND}.json",
        dict(
            round_id=ROUND,
            device="MetaX C550",
            profiled_image="sha256:e3eb1ca401c643f708611501222bb4f4f2b4f500a0f9f68c20dfeb54d10fa45d",
            native_symbol_source=dict(
                path="/opt/maca/lib/mcblas_xcore1000.mcfb",
                target="maca-mxc-metax-macahca--xcore1000",
                payload_elf_bytes=155383456,
                llvm_bitcode_payload_bytes=0,
                note="核名与运行时 grid、寄存器、shared 来自 Kineto。镜像内闭源核只携带设备 ELF；本轮未获得已校验的原生反汇编。",
            ),
            description="MACA 3.9 的两类 vLLM 投影按同量 K 归约对齐。Kineto 提供核级时间和寄存器/shared 资源，"
            "MCPTI 提供整核请求数，MMA、shared 操作数与等待次数来自自写源码映射。原生闭源核缺少逐条动态指令记录。"
            "事后对照保留原性能预测及所有数值差异。",
            cases=rows,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "publish"), default="publish", nargs="?")
    if parser.parse_args().action == "plan":
        plan_control()
    else:
        publish()
