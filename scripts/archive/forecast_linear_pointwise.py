"""Preserve signed old kernels and one matched vector-width/CTA row-boundary control."""
import argparse
import gzip
import json
from pathlib import Path

from forecast_operator_choices import DEFAULT_PROFILE, HardwareProfile, PerfModelingPlatform, ExecutionMode, _apply_precision, extract_kernel_spec, pack, read_tensor_function
from source_operator_round import ROOT, fingerprint, forecast, read_json, timestamp, write_json

PREFIX = "pointwise-linear-98739"
EVIDENCE = ROOT / "build/operator_evidence"


def main(prefix, compare_full_pack):
    file = lambda key: EVIDENCE / (prefix+"-"+key)
    manifest, before = read_json(file("manifest.json")), read_json(file("before.json"))
    after = forecast(file("manifest.json"))
    write_json(file("after.json"),after)
    profile = HardwareProfile.load_json(str(DEFAULT_PROFILE))
    results, pools = [], []
    for c, initial, new in zip(manifest["cases"],before["cases"],after["cases"]):
        spec = extract_kernel_spec(read_tensor_function(c["code"]),c["inputs"],execution_mode=ExecutionMode.STREAM_AMORTIZED)
        _apply_precision(spec.numerical_contract,c["precision"])
        engine = PerfModelingPlatform(profile,price_independent_launches=True,equivalence_band_pct=float("inf"),
                                      top_k_limit=2500*len(spec.candidate_dags))
        result = engine.evaluate_kernel(spec)
        dags = {dag.dag_id:dag for dag in spec.candidate_dags}
        candidates = [pack(dags[v.strategy.dag_id],v,profile) for v in result.top_k_equivalent_cluster]
        candidates = json.loads(json.dumps(candidates))
        best = candidates[0]
        assert best["strategy"]==json.loads(json.dumps(new["report"]["selected"]["strategy"]))
        old = {"linear_vector_elements":0, **initial["report"]["selected"]["strategy"]}
        previous = next(x for x in candidates if x["strategy"]==old)
        width = best["strategy"]["vector_width_bytes"]
        threads = best["strategy"]["block_threads"]
        row = next(x for x in candidates if x["strategy"]["row_vector_elements"] and
                   x["strategy"]["vector_width_bytes"]==width and x["strategy"]["block_threads"]==threads)
        scalar = next(x for x in candidates if x["strategy"]["linear_vector_elements"]==1 and
                      x["strategy"]["block_threads"]==threads)
        cases = {"selected":best, "previous":previous, "row_restart":row, "linear_scalar":scalar}
        if compare_full_pack:
            if best["strategy"]["linear_vector_elements"]:
                cases["selected"] = {**best, "fixed_full_pack": False}
                cases["fixed_full_pack"] = {**best, "fixed_full_pack": True}
            if previous["strategy"] == best["strategy"]:
                cases.pop("previous")
        results.append({"case_id":c["case_id"],"implementations":cases,"previous_physical_implementation":"previous",
                        "eager":new["report"]["eager_reference"]})
        pools.append({"case_id":c["case_id"],"generated":result.total_candidates_generated,
                      "ranked":[{k:x[k] for k in ("strategy","predicted_us","device_body_us")} for x in candidates]})
    pool = file("pool.json.gz")
    with gzip.open(pool,"wt") as dest: json.dump(pools,dest,separators=(",",":"))
    write_json(file("plans.json"),{"created_at":timestamp(),"manifest_sha256":after["manifest_sha256"],
        "profile_sha256":after["profile_sha256"],"model_sha256":after["model_sha256"],
        "before_sha256":fingerprint(file("before.json").read_bytes()),"after_sha256":fingerprint(file("after.json").read_bytes()),
        "pool_sha256":fingerprint(pool.read_bytes()),"cases":results})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", default=PREFIX)
    parser.add_argument("--compare-full-pack", action="store_true")
    args = parser.parse_args()
    main(args.prefix, args.compare_full_pack)
