"""Price each concrete ring on the same extracted operator graph. Device measurements are not inputs."""

from datetime import datetime, timezone
from dataclasses import asdict, replace

from c550_pipeline_98731 import ROUND, EVIDENCE
from forecast_row_tile_control import saved_strategy
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import ExecutionMode, MovementEngine, SwizzleMode, WaitPolicy, WaveRoleMode
from source_operator_round import fingerprint, read_json, write_json


def main():
    profile = HardwareProfile.load_json("profiles/c550_operator_profile.json")
    signed = read_json(EVIDENCE / f"{ROUND}-grouped.json")
    manifest = read_json(EVIDENCE / f"{ROUND}-manifest.json")
    records = {}
    paths = [EVIDENCE / f"{ROUND}{suffix}-plans.json" for suffix in ("", "-grouped")]
    for batch, path in zip(("ring", "grouped"), paths, strict=True):
        plans = read_json(path)
        for case, public, program in zip(manifest["cases"], signed["cases"], plans["cases"], strict=True):
            spec = extract_kernel_spec(
                read_tensor_function(case["code"]),
                case["inputs"],
                execution_mode=ExecutionMode.STREAM_AMORTIZED,
            )
            strategy = saved_strategy(public["report"]["selected"]["strategy"])
            dag = next(d for d in spec.candidate_dags if d.dag_id == strategy.dag_id)
            results = {}
            for label, cfg in program["programs"].items():
                if cfg[19]:
                    results[label] = {"scope": "额外的串行等待仅作诊断；没有该位置等待的独立标定。"}
                    continue
                tm, tn, tk, threads, depth, gm, xor, move = cfg[:8]
                trip_group = cfg[20] if len(cfg) > 20 else 1
                m, n, k = program["dims"]
                updated = {**strategy.tile_dict(), f"M0_{m}": tm, f"N1_{n}": tn, f"K2_{k}": tk}
                point = replace(
                    strategy,
                    tile_sizes=tuple(updated.items()),
                    block_threads=threads,
                    pipeline_stages=depth,
                    group_m=gm,
                    swizzle_mode=SwizzleMode.GLOBAL_SRC_XOR if xor else SwizzleMode.NONE,
                    movement_engine=(
                        MovementEngine.LDG_STS,
                        MovementEngine.BSM_DIRECT,
                        MovementEngine.LSU_SCALAR_VEC,
                    )[move],
                    wave_role_mode=WaveRoleMode.PINGPONG_WAVE_GROUP if cfg[13] else WaveRoleMode.SAME_WAVE,
                    wait_policy=WaitPolicy.DEFERRED,
                    panel_group_size=trip_group,
                )
                ok, code, detail, occ = check_constraints_and_occupancy(spec, dag, point, profile)
                if not ok:
                    results[label] = {"feasible": False, "why": detail, "code": code}
                    continue
                total, lb, stages = evaluate_strategy_cost(
                    spec, dag, point, occ, profile, force_unfused_stages=True
                )
                (stage,) = stages
                results[label] = {
                    "feasible": True,
                    "body_us": round(total - stage.launch_sync_us, 3),
                    "floor_us": lb,
                    "resources": asdict(occ),
                    "stage": asdict(stage),
                    "strategy": asdict(point),
                }
            records[batch + "/" + case["case_id"]] = results
    write_json(
        EVIDENCE / f"{ROUND}-concrete.json",
        {
            "built": datetime.now(timezone.utc).isoformat(),
            "plans_sha256": [fingerprint(p.read_bytes()) for p in paths],
            "cases": records,
        },
    )


if __name__ == "__main__":
    main()
