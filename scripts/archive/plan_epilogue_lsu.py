"""Reuse the original 81947 pool to compare direct-register MMA and staged BSM."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path


def choose(pool, original):
    selected = {case["case_id"]:case["implementations"]["selected"] for case in original["cases"]}
    cases = []
    matching = ("dag_id","tile_sizes","block_threads","group_m","edge_residences","wave_role_mode",
                "split_k","vector_width_bytes","mul_dtype","acc_dtype")
    for case in pool:
        ranked = case["ranked"]
        lsu = min((r for r in ranked if r["strategy"]["movement_engine"]=="lsu_scalar_vec"),
                  key=lambda r:r["device_body_us"])
        staged = min((r for r in ranked if r["strategy"]["movement_engine"]=="bsm_direct"
                      and all(r["strategy"][k]==lsu["strategy"][k] for k in matching)),key=lambda r:r["device_body_us"])
        orig = selected[case["case_id"]]
        implementations = {"selected_bsm":orig,"fastest_lsu":lsu}
        same = "selected_bsm"
        if staged["strategy"] != orig["strategy"]:
            same = "same_tile_bsm"
            implementations[same] = staged
        cases.append(dict(case_id=case["case_id"],implementations=implementations,same_tile_bsm_key=same))
    return cases


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("pool","plans","output"):parser.add_argument(key,type=Path)
    args=parser.parse_args()
    packed=args.pool.read_bytes()
    plans=args.plans.read_bytes()
    report=dict(created_at=datetime.now(timezone.utc).isoformat(),pool_sha256=hashlib.sha256(packed).hexdigest(),
                selected_plan_sha256=hashlib.sha256(plans).hexdigest(),
                comparison="Original sorted source pool. Same tile/threads/grouping/precision/epilogue, "
                           "with each engine's declared buffering and wait policy.",
                cases=choose(json.loads(gzip.decompress(packed)),json.loads(plans)))
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
