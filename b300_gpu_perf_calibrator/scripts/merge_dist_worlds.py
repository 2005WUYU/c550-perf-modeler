"""Join world-specific rank samples and score the matching event predictions."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from perf_modeler.c550_harness.distributed_benchmark_runner import _summarize_records_payload, _write_markdown_summary
from perf_modeler.catalog.registry import generate_full_1800_suite


def merge(root, blocked_file=None):
    worlds = sorted(root.glob("c550_shard_dist_w*.json"))
    rows = []
    layouts = []
    for filename in worlds:
        data=json.loads(filename.read_text())
        layouts.append(data["distributed"])
        for row in data["records"]:
            actual=row["actual_c550_event_us"]
            world=row["measurement"]["world_size"]
            row["world_size"]=world
            row["status"]="measured" if actual is not None else row["timing_observations"]["event"]["status"]
            if world==16:
                row["measurement"]["logs"]=[f"build/distributed/evidence/{host}/world16-bond1-rnr7-node{idx}.log"
                                            for idx,host in enumerate((110,111,112))]
            else:
                row["measurement"]["logs"]=[f"build/distributed/evidence/110/world{world}-node0.log"]
            event=row["mode_predictions"]["event"]
            row.update(event)
            row["actual_c550_us"]=actual
            row["primary_timing_backend"]="event" if actual is not None else None
            ratio=lambda prediction: round(100*abs(prediction-actual)/actual,2) if actual else None
            row["ape_pct"]=ratio(event["predicted_optimal_us"])
            row["unfused_ref_ape_pct"]=ratio(event["predicted_unfused_ref_us"])
            row["non_penetration_ok"]=actual+1.5>=event["naive_lower_bound_us"] if actual else None
            row["fusion_headroom_x"]=round(event["predicted_unfused_ref_us"]/max(event["predicted_optimal_us"],1e-6),2)
            rows.append(row)
    specs=[s for s in generate_full_1800_suite() if any(c.comm_primitive for c in s.candidate_dags[0].stages)]
    expected={(s.op_id,s.config_id) for s in specs}
    keys=[(r["op_id"],r["config_id"]) for r in rows]
    if len(keys)!=len(set(keys)):
        raise ValueError("duplicate distributed case")
    if blocked_file:
        from perf_modeler.core.engine import PerfModelingPlatform
        from perf_modeler.schemas.profile_schema import HardwareProfile
        from perf_modeler.c550_harness.comm_prediction import prediction
        failure=json.loads(blocked_file.read_text())
        platform=PerfModelingPlatform(HardwareProfile.load_json(failure["profile_path"]),max_candidates_per_dag=240)
        for spec in specs:
            w=next(c.comm_world_size for c in spec.candidate_dags[0].stages if c.comm_primitive)
            if (spec.op_id,spec.config_id) in keys or w!=failure["world_size"]: continue
            pr=prediction(platform,spec,"event")
            rows.append({"op_id":spec.op_id,"op_name":spec.name,"config_id":spec.config_id,
                         "difficulty":spec.difficulty.value,"domain":spec.domain.value,**pr,
                         "actual_c550_us":None,"actual_c550_graph_us":None,"actual_c550_event_us":None,
                         "reference_dispatch_tag":"compute_queue_unavailable","primary_timing_backend":None,
                         "mode_predictions":{"event":pr},"ape_pct":None,"unfused_ref_ape_pct":None,
                         "non_penetration_ok":None,"status":failure["status"],"world_size":w,
                         "timing_observations":{"event":{"status":failure["status"],"failure_stage":failure["stage"],
                                                        "evidence":failure["evidence"]}},
                         "measurement":{"world_size":w,"layout_requested":failure["layout_requested"]},
                         "fusion_headroom_x":round(pr["predicted_unfused_ref_us"]/max(pr["predicted_optimal_us"],1e-6),2)})
    out=_summarize_records_payload(rows,"c550-verify",data["profile_id"],0,1,0.0,"event")
    out["elapsed_seconds"]=sum(json.loads(f.read_text())["elapsed_seconds"] for f in worlds)
    out["distributed_worlds"]=layouts
    out["missing_cases"]=sorted(expected-{(r["op_id"],r["config_id"]) for r in rows})
    out["cases_without_event_timing"]=sorted(expected-{(r["op_id"],r["config_id"]) for r in rows if r["actual_c550_event_us"] is not None})
    target=root/"c550_shard_dist.json"
    target.write_text(json.dumps(out,ensure_ascii=False),encoding="utf8")
    _write_markdown_summary(out,str(target.with_suffix(".md")))
    print(f"{len(rows)} recorded, {len(out['missing_cases'])} pending, {out['measured_count']} event measured")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir",type=Path,default=Path("build/shards"))
    parser.add_argument("--blocked",type=Path,help="Measured hardware precondition failure for an entire requested world")
    args=parser.parse_args()
    merge(args.dir,args.blocked)
