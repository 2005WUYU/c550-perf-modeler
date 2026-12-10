"""Reconcile reusable MMA operand loads with complete and partial output tiles."""

from collections import Counter, defaultdict
from math import ceil, prod
import re


def operand_bank_phases(width, swizzle, row, start_k, base, probe):
    """Distinct words at the busiest bank in each wave phase of a packed LDS64."""
    banks = probe["bank_count"]
    word_bytes = probe["bank_word_bytes"]
    phase_lanes = probe["row_phase_lanes"]
    vectors = width // 8
    stripe = (vectors & -vectors) - 1 if swizzle else 0
    phases = []
    for first in range(0, 64, phase_lanes):
        touched = defaultdict(set)
        for lane in range(first, first + phase_lanes):
            r = row + lane % 16
            k = start_k + 4 * (lane // 16)
            physical_k = 8 * ((k // 8) ^ (r & stripe)) + k % 8
            byte = base + 2 * (r * width + physical_k)
            for w in range(byte // word_bytes, (byte + 7) // word_bytes + 1):
                touched[w % banks].add(w)
        phases.append(max(map(len, touched.values())))
    return tuple(phases)


def tile_loads(m, n, column_pitch, waves, owner_rows):
    """Visit wave-owned 16x16 fragments and count distinct A/B register loads per K16."""
    owners = defaultdict(list)
    for row in range(ceil(m / 16)):
        for col in range(ceil(n / 16)):
            if owner_rows:
                owner_cols = waves // owner_rows
                wave = (row % owner_rows) * owner_cols + col % owner_cols
            else:
                wave = (row * column_pitch + col) % waves
            owners[wave].append((row, col))
    return (sum(len({r for r, _ in items}) for items in owners.values()),
            sum(len({c for _, c in items}) for items in owners.values()))


def reconcile(plan, profiles, probe):
    m, n, k = plan["dims"]
    config = plan["paired"]
    tm, tn, tk, threads, slots = config[:5]
    waves, owner_rows = threads // 64, config[21]
    live_steps = ceil(k / 16)
    padded_steps = ceil(k / tk) * (tk // 16)
    classes = Counter((min(tm, m - i), min(tn, n - j))
                      for i in range(0, m, tm) for j in range(0, n, tn))
    ledger = plan["matrix_loop"]["shared_operand_issue"]
    totals = [0, 0]
    cta = []
    for (height, width), count in sorted(classes.items(), reverse=True):
        a, b = tile_loads(height, width, ceil(tn / 16), waves, owner_rows)
        totals[0] += a * count
        totals[1] += b * count
        cta.append(dict(live_m=height, live_n=width, count=count, a_wave_loads_per_k16=a,
                        b_wave_loads_per_k16=b, legacy_wave_loads=(a + b) * padded_steps,
                        corrected_wave_loads=(a + b) * live_steps,
                        corrected_nominal_lane_bytes=(a + b) * live_steps * 64 * 8))
    phase_patterns = set()
    operand_height = ceil(tm / 16) * 16
    operand_width = ceil(tn / 16) * 16
    for slot in range(slots):
        base = slot * (operand_height + operand_width) * tk * 2
        for extent, offset in [(tm, base), (tn, base + operand_height * tk * 2)]:
            for r in range(0, extent, 16):
                for subk in range(0, tk, 16):
                    phase_patterns.add(operand_bank_phases(tk, config[6], r, subk, offset, probe))
    def workload(steps):
        return dict(k16=steps, a_wave_loads=totals[0] * steps, b_wave_loads=totals[1] * steps,
                    wave_loads=sum(totals) * steps, nominal_lane_bytes=sum(totals) * steps * 64 * 8)
    legacy = workload(padded_steps)
    after = workload(live_steps)
    observed = {}
    for key, profile in profiles.items():
        kernel = profile["invocations"][0][0]
        blocks = prod(kernel["details"]["grid"])
        event = profile["pmu"]["events"]["shared_ld_transactions"]
        samples = [s["total"] for s in event["samples"]]
        observed[key] = dict(grid=kernel["details"]["grid"], total_ctas=blocks, samples=samples,
                             instances=event["instances"], median_transactions_per_cta_per_logical_k16=
                             event["median_total"] / (blocks * live_steps))
        if key != "native":
            observed[key]["legacy_source_minus_each_counter"] = [legacy["wave_loads"] - s for s in samples]
    matched_count = profiles["paired"]["pmu"]["sdk_counts"]["shared_load_transactions"]
    native_count = profiles["native"]["pmu"]["sdk_counts"]["shared_load_transactions"]
    native_launch = profiles["native"]["invocations"][0][0]
    named_tile = re.search(r"bf16gemm_tn_(\d+)x(\d+)x(\d+)", native_launch["name"])
    native_comparison = None
    if named_tile:
        tile_n, tile_m, tile_k = map(int, named_tile.groups())
        if ceil(m / tile_m) * ceil(n / tile_n) == prod(native_launch["details"]["grid"]):
            # Even if all waves in a CTA could share registers, each distinct
            # 16x16 BF16 operand still needs one 64-lane LDS64 in our mapping.
            min_loads = sum(ceil(min(tile_m, m - i) / 16) + ceil(min(tile_n, n - j) / 16)
                            for i in range(0, m, tile_m) for j in range(0, n, tile_n)) * live_steps
            native_comparison = dict(
                symbol_tile_mnk=[tile_m, tile_n, tile_k], min_lds64_wave_loads=min_loads,
                measured_mcpti_transactions=native_count, ratio_to_conditional_minimum=native_count / min_loads,
                scope="条件计数：在原生核名对应的 CTA 几何上，若仍采用自写的 16×16×16 MMA、"
                      "两个操作数全部来自 shared、每个独立片段经一次全 wave LDS64，"
                      "并允许整个 CTA 任意跨 wave 复用，得到这一下界。原生实际指令和计数映射未知。",
            )
    return dict(model_a_b_loads=[ledger["a_fragment_wave_loads"], ledger["b_fragment_wave_loads"]],
                model_component_us=ledger["service_us"], cta_classes=cta, legacy_source=legacy,
                corrected_source=after, mcpti=observed, measured_legacy_paired_to_native_ratio=matched_count / native_count,
                native_grid_with_our_lds64_assumptions=native_comparison,
                active_k_pruning_status="新代码静态计数，原始 Kineto 与 MCPTI 样本来自修正前的实现。",
                bank=dict(profile=probe["source"], banks=probe["bank_count"], word_bytes=probe["bank_word_bytes"],
                          issue_phase_lanes=probe["row_phase_lanes"], wave_lds_lane_bytes=8,
                          worst_bank_distinct_words_per_issue_phase=sorted(phase_patterns),
                          paired_model_rounds=ledger["bank_rounds_per_mma_wave"],
                          scope="自写核由 lane 地址枚举。无原生 ISA 和分 bank 事件；不据此归因原生实际冲突。"),
                counter_scope="MCPTI 的 13 组计数器给出整核事务，无 CTA 归属；名义 lane 字节统计所有执行的 lane，含输出行尾，不代表 DRAM 流量。")
