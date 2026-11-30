"""Compare a materialized projection in the full DAG, its rank-three input, and its flattened matrix."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path

from replay_bsm_handoff import saved_strategy
from source_operator_round import ROOT, read_json
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import _apply_precision, evaluate_function
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import ExecutionMode

EVIDENCE = ROOT / "build/operator_evidence"


def fixed(spec, previous, profile):
    strategy = saved_strategy(previous["selected"]["strategy"])
    dag = next(d for d in spec.candidate_dags if d.dag_id == strategy.dag_id)
    ok, why, detail, occ = check_constraints_and_occupancy(spec, dag, strategy, profile)
    if not ok:
        return {"feasible":False,"reason":why,"detail":detail}
    _, _, stages = evaluate_strategy_cost(spec,dag,strategy,occ,profile)
    return asdict(stages[-1])


def replay(phase, destination):
    profile = HardwareProfile.load_json(str(ROOT / "profiles/c550_operator_profile.json"))
    old_singles = read_json(EVIDENCE/"projection-98621-isolated-before.json") if phase == "after" else {}
    full, singles = {}, {}
    for tag,version in (("user","after"),("heldout","forecast")):
        c = read_json(EVIDENCE/f"mla-{tag}-manifest.json")["cases"][0]
        b,m = c["inputs"]["x"]["shape"][:2]
        n,k = c["inputs"]["w_o"]["shape"]
        historical = read_json(EVIDENCE/f"mla-{tag}-{version}.json")["cases"][0]["report"]
        for label, source, inputs in (
                ("full",c["code"],c["inputs"]),
                ("rank3","import torch.nn.functional as F\ndef projection(x,w):\n    return F.linear(x,w)",
                 {"x":{"shape":[b,m,k],"dtype":"bf16"},"w":{"shape":[n,k],"dtype":"bf16","role":"weight"}}),
                ("rank2","import torch.nn.functional as F\ndef projection(x,w):\n    return F.linear(x,w)",
                 {"x":{"shape":[b*m,k],"dtype":"bf16"},"w":{"shape":[n,k],"dtype":"bf16","role":"weight"}})):
            fn = read_tensor_function(source)
            if label == "full" and phase == "before":
                continue
            r = evaluate_function(fn,inputs,precision=c["precision"],profile=profile)
            if label != "full":
                singles[tag+"_"+label] = r
            if phase == "after":
                old = historical if label == "full" else old_singles[tag+"_"+label]
                spec = extract_kernel_spec(fn,inputs,execution_mode=ExecutionMode.STREAM_AMORTIZED)
                _apply_precision(spec.numerical_contract,c["precision"])
                full[tag+"_"+label]={"old":old["selected"]["stages"][-1],"fixed":fixed(spec,old,profile),
                                     "new":r["selected"]["stages"][-1],"strategy":r["selected"]["strategy"],
                                     "graph_total_us":r["predicted_us"],"inputs":r["inputs"]}
                print(tag,label,[(v["stage_total_us"]-v["launch_sync_us"]) if "stage_total_us" in v else v["reason"]
                                 for v in [full[tag+"_"+label][n] for n in ("old","fixed","new")]],flush=True)
                destination.write_text(json.dumps({"created_at":datetime.now(timezone.utc).isoformat(),
                                      "results":full},indent=2,ensure_ascii=False)+"\n")
    if phase == "after":
        destination.write_text(json.dumps({"created_at":datetime.now(timezone.utc).isoformat(),
                      "results":full},indent=2,ensure_ascii=False)+"\n")
    else:
        (EVIDENCE/"projection-98621-isolated-before.json").write_text(json.dumps(singles,indent=2,ensure_ascii=False)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("before","after"))
    p.add_argument("--out",type=Path,default=EVIDENCE/"projection-98621-matrix-input-replay.json")
    opts=p.parse_args()
    replay(opts.phase,opts.out)
