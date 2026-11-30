"""Coverage and like-for-like group statistics for a merged C550 run."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from ..catalog.registry import generate_full_1800_suite


def merge_coverage(records, sources, duplicate_keys):
    catalog = {(sp.op_id, sp.config_id) for sp in generate_full_1800_suite()}
    present = {(r["op_id"], r["config_id"]) for r in records}
    counts = Counter()
    errors = defaultdict(list)
    unmeasured = []
    for row in records:
        event = row.get("actual_c550_event_us") is not None
        graph = row.get("actual_c550_graph_us") is not None
        counts["event"] += event
        counts["graph"] += graph
        counts["both"] += event and graph
        if row.get("actual_c550_us") is None:
            unmeasured.append([row["op_id"], row["config_id"], row.get("reference_dispatch_tag")])
            continue
        target = row.get("measurement_target", row.get("reference_dispatch_tag", "reference"))
        mode = row.get("primary_timing_backend") or ("graph" if graph else "event")
        ape = row.get("unfused_ref_ape_pct")
        if ape is not None:
            actual = float(row["actual_c550_us"])
            forecast = float(row.get("predicted_unfused_ref_us", row["predicted_optimal_us"]))
            errors[(target, mode)].append(100.0 * abs(forecast - actual) / actual)
    return {
        "expected_configs": len(catalog), "received_configs": len(present),
        "missing_configs": sorted(catalog - present), "extra_configs": sorted(present - catalog),
        "duplicate_keys": sorted(duplicate_keys), "records_without_measurements": unmeasured,
        "timed_by_backend": dict(counts), "input_shards": [Path(p).name for p in sources],
        "reference_error_breakdown": [
            dict(target=t, backend=b, n=len(v), mape_pct=round(mean(v), 2),
                 mdape_pct=round(median(v), 2)) for (t, b), v in sorted(errors.items())
        ],
    }
