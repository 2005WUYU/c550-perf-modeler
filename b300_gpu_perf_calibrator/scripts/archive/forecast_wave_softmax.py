"""Save public row-reduction predictions and a separately identified four-wave control."""
import argparse
from math import ceil, prod
from pathlib import Path

from source_operator_round import fingerprint, forecast, read_json, timestamp, write_json


def public_plan(report):
    choice = report["selected"]
    return {"predicted_us": report["predicted_us"], "device_body_us": report["device_body_us"],
            "body_scope": report["body_scope"], "strategy": choice["strategy"], "stages": choice["stages"],
            "stage_ctas": [choice["occupancy"]["grid_blocks"]], "occupancy": choice["occupancy"]}


def plan(manifest_path, forecast_path, before_path=None):
    manifest = read_json(manifest_path)
    prediction = forecast(manifest_path)
    write_json(forecast_path, prediction)
    earlier = read_json(before_path) if before_path else prediction
    rows = []
    waves_per_cta = 4
    for spec, item, old in zip(manifest["cases"], prediction["cases"], earlier["cases"]):
        shape = spec["inputs"]["x"]["shape"]
        m, n = prod(shape[:-1]), shape[-1]
        report = item["report"]
        chosen = {"selected": public_plan(report)}
        if before_path and chosen["selected"]["strategy"] != old["report"]["selected"]["strategy"]:
            chosen["previous"] = public_plan(old["report"])
        # Width follows row alignment. Odd row strides use a scalar lane load.
        width = 4 if n % 4 == 0 else 1
        chosen["wave_rows"] = {
            "predicted_us": None, "device_body_us": None, "body_scope": "独立实现，仅实测",
            "strategy": {}, "stages": [], "stage_ctas": [ceil(m / waves_per_cta)],
            "wave_rows_control": {"waves_per_cta": waves_per_cta, "vector_elements": width,
                                  "primitive": report["primitive_contracts"][0]["op"]}}
        rows.append({"case_id": spec["case_id"], "implementations": chosen})
    return {"created_at": timestamp(), "manifest_sha256": prediction["manifest_sha256"],
            "before_sha256": fingerprint((before_path or forecast_path).read_bytes()),
            "after_sha256": fingerprint(forecast_path.read_bytes()), "pool_sha256": None, "cases": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "forecast", "plans"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--before", type=Path)
    args = parser.parse_args()
    write_json(args.plans, plan(args.manifest, args.forecast, args.before))
