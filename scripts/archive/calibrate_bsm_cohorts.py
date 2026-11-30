"""Build the producer cadence table exclusively from independent C550 microprobes."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from perf_modeler.core.matrix_producer_cadence import _sample

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "build/operator_evidence/gemm-issue-cadence-98962-rings.json.gz"
WAVE_RING = EVIDENCE.with_name("gemm-issue-cadence-98962-wave-rings.json.gz")
PRIOR = EVIDENCE.with_name("gemm-issue-cadence-98962-cohorts.json.gz")
PROFILE = ROOT / "profiles/c550_operator_profile.json"


def slope(row):
    times = row["timings"]
    return 1000 * (times["80"]["median_us"] - times["8"]["median_us"]) / 72


def fit(raw, prior):
    tables = {}
    units = raw["units"]
    for row in raw["records"]:
        grid = row["grid"] / units
        if grid == 1.5:
            continue
        ring = tables.setdefault(f"{row['slots']}/{row['group']}", {})
        topology = ring.setdefault(str(row["a_groups"]), {})
        waves = topology.setdefault(str(row["threads"]//64), {})
        # Each operand contributes eight 16-byte vectors per row. One wave
        # issues 64 such requests together. There are two operand streams.
        requests = waves.setdefault(str(row["rows"]//4), {})
        periods = requests.setdefault(str(grid), {})
        periods[str(row["period"])] = slope(row)
    residuals = {"holdout_grid": [], "independent_program_and_period": []}
    for key, rows in (("holdout_grid",raw["records"]), ("independent_program_and_period",prior["records"])):
        for row in rows:
            grid = row["grid"] / units
            if key == "holdout_grid" and grid != 1.5:
                continue
            if key == "independent_program_and_period" and row["period"] != 64:
                continue
            ring = tables[f"{row.get('slots',2)}/{row['group']}"][str(row["a_groups"])]
            prediction = _sample(ring,(row["threads"]//64,row["rows"]//4,grid,row["period"]))
            setup = {k:row[k] for k in ("threads","group","rows","period","a_groups","grid")}
            residuals[key].append(dict(setup={**setup,"slots":row.get("slots",2)},
                                       predicted_ns_per_panel=prediction, measured_ns_per_panel=slope(row)))
    calibration = dict(source=str(EVIDENCE.relative_to(ROOT)), sha256=sha256(EVIDENCE.read_bytes()).hexdigest(),
                       additional_source=str(WAVE_RING.relative_to(ROOT)), additional_sha256=sha256(WAVE_RING.read_bytes()).hexdigest(),
                       wave_size=64, bytes_per_lane=16, min_source_period=2, max_source_period=128,
                       a_groups=[8,1], ring_cadence_ns=tables,
                       calibration="8 and 80 panel elapsed-grid slopes; queues of two/four slots, "
                                   "one, two or four panels before waiting. Separate A and B streams; "
                                   "periods 2, 8, 32, 128 model the address interval. Fit .5, 1, 2, 3 "
                                   "CTAs/CU. Grid 1.5 and a second independently compiled producer are held out.")
    return calibration, residuals


if __name__ == "__main__":
    raw = json.load(gzip.open(EVIDENCE))
    raw["records"].extend(json.load(gzip.open(WAVE_RING))["records"])
    prior = json.load(gzip.open(PRIOR))
    table, residuals = fit(raw,prior)
    profile = json.loads(PROFILE.read_bytes())
    profile["compute"]["matrix_load_issue"]["bsm_producer_cohorts"] = table
    PROFILE.write_text(json.dumps(profile, ensure_ascii=False, indent=2)+"\n")
    validation = EVIDENCE.with_name("gemm-issue-cadence-98962-probe-validation.json.gz")
    with gzip.open(validation,"wt") as dest:
        json.dump(residuals,dest,separators=(",",":"))
    for name, values in residuals.items():
        error = [v["predicted_ns_per_panel"]-v["measured_ns_per_panel"] for v in values]
        print(name,len(error),median(error),median(map(abs,error)))
