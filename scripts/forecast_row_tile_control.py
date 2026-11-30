"""Reprice one matrix strategy with a single physical row tile before hardware comparison."""
import argparse
import json
import sys
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.kernel_schema import StrategyPoint
from perf_modeler.schemas.types import (CommOrderPolicy, DType, ExecutionMode, MovementEngine,
                                       ReductionPolicy, ResidencePolicy, StorageSpace, SwizzleMode,
                                       WaitPolicy, WaveRoleMode)


def saved_strategy(values):
    fields = dict(values)
    for name, enum in (("wave_role_mode", WaveRoleMode), ("wait_policy", WaitPolicy),
                       ("comm_order_policy", CommOrderPolicy), ("movement_engine", MovementEngine),
                       ("swizzle_mode", SwizzleMode), ("mul_dtype", DType), ("acc_dtype", DType),
                       ("reduction_policy", ReductionPolicy), ("alloc_storage_override", StorageSpace)):
        if fields.get(name) is not None:
            fields[name] = enum(fields[name])
    fields["tile_sizes"] = tuple((axis, size) for axis, size in fields["tile_sizes"])
    fields["edge_residences"] = tuple((edge, ResidencePolicy(location))
                                     for edge,location in fields["edge_residences"])
    fields["stage_tile_sizes"] = tuple((stage,tuple(map(tuple,tiles))) for stage,tiles in fields.get("stage_tile_sizes",()))
    fields["launch_strategies"] = tuple((tuple(owners),saved_strategy(local))
                                        for owners,local in fields.get("launch_strategies",()))
    return StrategyPoint(**fields)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--index", type=int, nargs="+", required=True)
    a = p.parse_args()
    saved = json.loads(a.prior.read_text())
    fn = read_tensor_function(saved["source"])
    profile = HardwareProfile.load_json("profiles/c550_operator_profile.json")
    rows = []
    for index in a.index:
        case = saved["cases"][index]
        inputs = {name: {"shape": shape, "dtype": case["dtype"]}
                  for name,shape in zip(("x","weight"),case["shapes"])}
        spec = extract_kernel_spec(fn, inputs, execution_mode=ExecutionMode.STREAM_AMORTIZED)
        strategy = saved_strategy(case["estimate"]["selected"]["strategy"])
        dag = next(d for d in spec.candidate_dags if d.dag_id == strategy.dag_id)
        ((m_name,_),nt,kt) = strategy.tile_sizes
        m = case["shapes"][0][0]
        # The physical MMA extent is the next power of two (the Triton implementation masks extra rows).
        row_cover = replace(strategy,tile_sizes=((m_name,1 << (m-1).bit_length()),nt,kt))
        ok,_,reason,occ = check_constraints_and_occupancy(spec,dag,row_cover,profile)
        if not ok:
            raise ValueError(reason)
        _,_,stages = evaluate_strategy_cost(spec,dag,row_cover,occ,profile,force_unfused_stages=True)
        stage, = stages
        case["alternatives"] = {"triton_cover_rows":{
            "predicted_body_us":round(stage.stage_total_us-stage.launch_sync_us,3),
            "strategy":asdict(row_cover),"resources":asdict(stage),"occupancy":asdict(occ)}}
        rows.append(case)
    report={"source":saved["source"],"planned_at":datetime.now(timezone.utc).isoformat(),"cases":rows}
    a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")


if __name__ == "__main__":
    main()
