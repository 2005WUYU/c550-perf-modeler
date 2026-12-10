"""Replay exactly the full graph's projection geometry on explicit and materialized input layouts."""
from dataclasses import asdict, replace
import json

from replay_projection_98621 import EVIDENCE, ROOT, fixed, read_json
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import ExecutionMode
from replay_bsm_handoff import saved_strategy


def price_control(case, m, n, k, b, whole, profile):
    import math
    flat = case == "flat"
    batched_w = case == "distinct_batched_weight"
    inputs = {"x":{"shape":[b*m,k] if flat else [b,m,k],"dtype":"bf16"},
              "w":{"shape":[b,n,k] if batched_w else [n,k],"dtype":"bf16","role":"weight"}}
    spec = extract_kernel_spec(read_tensor_function("def f(x,w): return x @ w.transpose(-1,-2)"),inputs,
                               execution_mode=ExecutionMode.STREAM_AMORTIZED)
    dag = spec.candidate_dags[0]
    old = saved_strategy(whole)
    tiles = old.tile_dict()
    layout = tuple((a.name, tiles.get(a.name, tiles["M0_"+str(m)] if a.name.startswith("M") else a.extent))
                   for a in dag.axes)
    strategy = replace(old, dag_id=dag.dag_id, edge_residences=(), stage_tile_sizes=(), tile_sizes=layout)
    ok, why, detail, occ = check_constraints_and_occupancy(spec,dag,strategy,profile)
    if not ok: raise ValueError((why,detail))
    stage = evaluate_strategy_cost(spec,dag,strategy,occ,profile)[2][0]
    fields = ("grid_blocks","stage_total_us","launch_sync_us","mem_net_us","comp_net_us","hbm_bytes","l2_bytes",
              "effective_hbm_bw_gbs","logical_flops","active_compute_units","matrix_loop")
    return {"inputs":inputs,"tile_sizes":layout, "stage":{f:getattr(stage,f) for f in fields},
            "valid_output_rows":b*m,"weight_storage_elements":math.prod(inputs["w"]["shape"]),
            "batch_stride_weight_elements":n*k if batched_w else 0}


if __name__ == "__main__":
    output = {}
    profile = HardwareProfile.load_json(str(ROOT/"profiles/c550_operator_profile.json"))
    for tag,version in (("user","after"),("heldout","forecast")):
        c=read_json(EVIDENCE/f"mla-{tag}-manifest.json")["cases"][0]
        r=read_json(EVIDENCE/f"mla-{tag}-{version}.json")["cases"][0]["report"]
        b,m=c["inputs"]["x"]["shape"][:2]; n,k=c["inputs"]["w_o"]["shape"]
        output[tag]={name:price_control(name,m,n,k,b,r["selected"]["strategy"],profile)
                     for name in ("rank_three","flat","distinct_batched_weight")}
        print(tag, [(key,round(v["stage"]["stage_total_us"]-v["stage"]["launch_sync_us"],3)) for key,v in output[tag].items()])
    (EVIDENCE/"projection-98621-graphed-and-isolated.json").write_text(json.dumps(output,indent=2)+"\n")
