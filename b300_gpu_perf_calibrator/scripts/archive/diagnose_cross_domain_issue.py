"""Reconcile archived gather/sum and pointwise candidates against their native issue geometry."""

import gzip
import json
from math import ceil, log2
from pathlib import Path

from cross_domain_strategies import EVIDENCE, ROOT
from forecast_row_tile_control import saved_strategy
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import _empty_grid_floor, evaluate_strategy_cost
from perf_modeler.schemas.kernel_schema import KernelSpec
from perf_modeler.schemas.profile_schema import HardwareProfile


HISTORY = "cross-domain-strategies-98943"
CURRENT = "cross-domain-issue-98946"


def read(name):
    with gzip.open(EVIDENCE / name, "rt") as stream:
        return json.load(stream)


def gather_request_geometry(shape, mapping, wave_size):
    """Count wave instructions for the source schedule, before compiler vectorization and cache effects."""
    rows, indices, cols, _ = shape
    tb, _, td = mapping["tile"]
    threads = mapping["threads"]
    vector = mapping["vector_bytes"] // 4
    packs = ceil(td / vector)
    lanes = min(wave_size, 1 << (packs - 1).bit_length())
    parts = wave_size // lanes
    rounds = ceil(indices / parts)
    groups_per_row = ceil(packs / lanes)
    per_cta = []
    for row_start in range(0, rows, tb):
        active_rows = min(tb, rows - row_start)
        for col_start in range(0, cols, td):
            active_cols = min(td, cols - col_start)
            tasks = active_rows * ceil(ceil(active_cols / vector) / lanes)
            reads = tasks * rounds
            per_cta.append(
                {
                    "rows": active_rows,
                    "columns": active_cols,
                    "active_wave_tasks": tasks,
                    "index_load_wave_instructions": reads,
                    "value_load_wave_instructions_if_aligned": reads,
                    "output_store_wave_instructions_if_aligned": tasks,
                    "shuffle_per_live_wave_task": int(log2(parts)) * vector,
                    "max_live_row_tasks_per_physical_wave": ceil(
                        active_rows * groups_per_row / (threads // wave_size)
                    ),
                }
            )
    return {
        "lanes_per_feature_stripe": lanes,
        "bag_positions_in_parallel_per_wave": parts,
        "dependent_index_then_table_rounds_per_live_wave_task": rounds,
        "ctas": per_cta,
        "global_load_requests_if_each_source_operation_issues_once": 2
        * sum(cta["index_load_wave_instructions"] for cta in per_cta),
        "scope": "源级 wave 调度。匹配完整向量且地址对齐时每活跃分组需要一次索引读和一次依赖表读。"
        "编译器可改变实际指令数；cache sector 与 wave 读请求分别记录。",
    }


def reconcile_bag(case, profile, measurements, requests=None):
    spec = KernelSpec.from_dict(case["kernel_spec"])
    result = {}
    for name, plan in case["strategies"].items():
        st = saved_strategy(plan["strategy"])
        dag = next(g for g in spec.candidate_dags if g.dag_id == st.dag_id)
        ok, _, reason, occ = check_constraints_and_occupancy(spec, dag, st, profile)
        if not ok:
            raise ValueError(reason)
        total, _, stages = evaluate_strategy_cost(spec, dag, st, occ, profile)
        charge = next(stage.launch_sync_us for stage in stages if stage.device_kernel_launches)
        row = {
            "old_body_us": plan["P_us"],
            "current_body_us": round(total - charge, 3),
            "old_spill_bytes": sum(stage["spill_bytes"] for stage in plan["stages"]),
            "current_spill_bytes": sum(stage.spill_bytes for stage in stages),
            "current_registers_per_thread": occ.live_registers_per_thread,
            "original_stages": [
                {
                    k: s[k]
                    for k in (
                        "stage_id",
                        "hbm_bytes",
                        "mem_net_us",
                        "comp_net_us",
                        "spill_penalty_us",
                        "launch_sync_us",
                        "row_lookup",
                        "wave_reduction",
                    )
                }
                for s in plan["stages"]
            ],
        }
        # 98943 has a pre-measurement proof of an identical physical realization.
        alias = measurements["lowering_aliases"].get(case["case_id"])
        physical_name = "selected" if alias and name == alias["selected"] else name
        raw = measurements["cases"][case["case_id"]][physical_name]
        row.update(
            measured_median_us=raw["median_us"],
            counter_values=raw["pmu"]["sdk_counts"],
            profiled_grid=raw["geometry"],
            physical_realization=physical_name,
            source_issue=gather_request_geometry(
                case["shape"], raw["geometry"], profile.quota.wave_size
            ),
        )
        if requests:
            direct = requests["cases"][case["case_id"]][physical_name]
            counts = direct["sdk_counts"]
            geometry = row["source_issue"]
            expected_loads = geometry["global_load_requests_if_each_source_operation_issues_once"]
            expected_stores = sum(
                cta["output_store_wave_instructions_if_aligned"] for cta in geometry["ctas"]
            )
            row["isolated_lsu_replay"] = {
                "measured": counts,
                "issues": direct["issues"],
                "source_wave_loads": expected_loads,
                "source_wave_stores": expected_stores,
                "loads_match": counts.get("global_load_requests") == expected_loads,
                "stores_match": counts.get("global_store_requests") == expected_stores,
            }
        result[name] = row
    return result


def reconcile_audio(case, profile, raw):
    rows = {}
    for name, plan in case["strategies"].items():
        stage = plan["stages"][0]
        geometry = plan["lowering"]
        active = stage["pointwise_memory_issue"]
        launched_waves = geometry["grid"] * geometry["threads"] // profile.quota.wave_size
        floor, observations = _empty_grid_floor(profile, geometry["threads"], geometry["grid"])
        rows[name] = {
            "P_us": plan["P_us"],
            "C_us": raw[name]["median_us"],
            "geometry": geometry,
            "source_useful_load_waves": active["wave_load_requests"],
            "source_useful_store_waves": active["wave_store_requests"],
            "total_launched_waves": launched_waves,
            "productive_waves": active["wave_store_requests"],
            "empty_grid_floor_us": floor,
            "empty_grid_probe_observations": observations,
            "width_weighted_transfer_us": active["width_weighted_transfer_us"],
            "load_issue_us": active["load_issue_service_us"],
            "compute_us": stage["comp_net_us"],
            "activity_baseline_us": active["empty_activity_observation"]["estimate_us"],
            "counts": raw[name]["pmu"]["sdk_counts"],
            "paired_times_us": raw[name]["samples_us"],
        }
    return rows


def main():
    profile = HardwareProfile.load_json(str(ROOT / "profiles/c550_operator_profile.json"))
    plans = read(f"{HISTORY}-plans.json.gz")
    primary = read(f"{HISTORY}-physical.json.gz")
    audio = read(f"{HISTORY}-audio-physical.json.gz")
    report = {
        "prior_round": HISTORY,
        "profile": str(Path("profiles/c550_operator_profile.json")),
        "audio_evidence": "相同宽度的有效波数与字节项决定历史耗时。4 倍发射波数的候选比其余 2 倍的候选慢，"
        "独立空网格下界按几何也更高。两组慢核的 L2 查询更少；该现象不能用额外读取解释。空网格下界小于总预算；"
        "已有资料未分离短内核执行与网格发射之间的重叠，保留同分，不加入时间罚项。",
        "gather_evidence": "索引与表值的依赖链、每波多轮读取与分块尾部的负载差均是可执行实现的属性。"
        "旧两阶段账本只给逻辑流量和聚合的带宽、计算时间。单用且立即归约的向量可用一个读包和一个累加包完成；"
        "同一二进制上的 register_retain 和 reread_source 不应因整块 spill 获得不同时间。"
        "合并此生存期后选中的 gather 仍低估。旧记录没有 global_load_requests 或逐阶段计时，不能用L2读数替代。",
        "audio": {},
        "gather": {},
    }
    for c in plans["cases"]:
        cid = c["case_id"]
        if c["family"] == "bag":
            report["gather"][cid] = reconcile_bag(c, profile, primary)
        elif c["family"] == "audio":
            report["audio"][cid] = reconcile_audio(c, profile, audio["cases"][cid])
    report["new_contracts"] = {}
    for batch in (CURRENT, CURRENT + "-final"):
        current_plans = read(f"{batch}-plans.json.gz")
        data = read(f"{batch}-physical.json.gz")
        requests = read(f"{batch}-requests.json.gz")
        if (
            requests["plans_sha256"] != data["plans_sha256"]
            or requests["library_sha256"] != data["compiler"]["kernels.so"]
        ):
            raise ValueError("The independent LSU replay must use the same schedule and device library")
        report["new_contracts"].update(
            {c["case_id"]: reconcile_bag(c, profile, data, requests) for c in current_plans["cases"]}
        )
    (EVIDENCE / f"{CURRENT}-diagnosis.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
