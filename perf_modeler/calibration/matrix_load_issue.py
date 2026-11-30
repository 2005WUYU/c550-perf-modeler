"""Derive lane-width-specific sustainable wave-load issue rates from hot independent reads."""
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def resident_waves(row, cu_count, wave_size, shared_per_cu):
    grid_slots = row["grid"] // cu_count
    launch = row["trials"]["112"]["invocations"][0][0]["details"]
    if launch["shared memory"]:
        grid_slots = min(grid_slots, shared_per_cu // launch["shared memory"])
    return grid_slots * row["block"] // wave_size


def matrix_load_issue_profile(path, quota):
    path = Path(path)
    packed = path.read_bytes()
    raw = json.loads(gzip.decompress(packed) if path.suffix == ".gz" else packed)
    points = defaultdict(list)
    for row in raw["cases"]:
        short, long = row["trials"]["16"], row["trials"]["112"]
        delta_requests = long["pmu"]["sdk_counts"]["global_load_requests"] - short["pmu"]["sdk_counts"]["global_load_requests"]
        delta_us = long["median_us"] - short["median_us"]
        wave_count = resident_waves(row, quota.cu_count, quota.wave_size, quota.shared_mem_per_cu_bytes)
        path_key = "bsm" if row["engine"] == "bsm_direct" else "ldg"
        points[path_key, row["lane_bytes"], wave_count].append(delta_requests / delta_us)
    rates = {}
    for (engine, width, waves), samples in sorted(points.items()):
        rates.setdefault(engine, {}).setdefault(str(width), {})[str(waves)] = median(samples)
    return dict(source=str(path), sha256=hashlib.sha256(packed).hexdigest(), requests_per_us=rates,
                unit="whole-chip wave global_load_requests per microsecond, keyed by engine, bytes/lane, resident waves/CU",
                scope="hot <=1 MiB, 8 independent loads, 256 threads/CTA; BSM also consumes shared output; sustainable observed rate")


def add_bsm_concurrency_points(issue, path, quota):
    """Extend the calibrated BSM curve at missing wave occupancies; keep overlapping points as controls."""
    probe = matrix_load_issue_profile(path, quota)
    original = issue["requests_per_us"]["bsm"]["16"]
    measured = probe["requests_per_us"]["bsm"]["16"]
    controls = {waves: {"original": original[waves], "one_cta": rate}
                for waves, rate in measured.items() if waves in original}
    issue["bsm_wave_concurrency"] = {
        "source": str(path), "sha256": probe["sha256"], "resident_waves": measured,
        "overlap_controls": controls, "scope": "One resident CTA per CU, eight independent BSM loads per wave",
    }
    for waves, rate in measured.items():
        original.setdefault(waves, rate)


def matrix_store_issue_profile(path):
    """Sustainable device-level write issue at the observed wave occupancies."""
    path = Path(path)
    packed = path.read_bytes()
    raw = json.loads(gzip.decompress(packed) if path.suffix == ".gz" else packed)
    rates = {}
    for row in raw["cases"]:
        short, long = row["trials"]["16"], row["trials"]["112"]
        counts = [r["pmu"]["sdk_counts"]["global_store_requests"] for r in (short, long)]
        if counts != [short["expected_requests"], long["expected_requests"]]:
            raise ValueError("The store probe did not issue the intended instruction count")
        elapsed = long["median_us"] - short["median_us"]
        rates.setdefault(str(row["lane_bytes"]), {})[str(row["resident_waves"])] = (counts[1] - counts[0]) / elapsed
    return {"source": str(path), "sha256": hashlib.sha256(packed).hexdigest(), "requests_per_us": rates,
            "mma_tile_mnk":[16,16,16], "wave_size":64, "element_bytes":2, "lane_rows":4, "packed_columns":4,
            "scope":"C550 BF16 accumulator owner mapping; whole-chip 2B/8B contiguous hot stores per microsecond"}
