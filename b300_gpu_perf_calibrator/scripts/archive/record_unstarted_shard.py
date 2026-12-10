"""Reconstruct the attempted shard inventory after the GPU context stalled before case 1."""
import argparse
import json
import sys
import re
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perf_modeler.c550_harness.distributed_benchmark_runner import _summarize_records_payload, _write_markdown_summary

p = argparse.ArgumentParser()
p.add_argument("shard", type=int)
p.add_argument("--reason", required=True)
options = p.parse_args()
i = options.shard
node = str(110 + i // 8)
gpu = str(i % 8)
baseline_path = Path(f"build/shards/c550_shard_{i}.json")
baseline = json.loads(baseline_path.read_text())
anchor_path = next(Path("build/physical").glob(f"*-{node}/{gpu}.json"))
anchor = json.loads(anchor_path.read_text())
target = Path(f"build/layout24/shards/c550_shard_{i}.json")
per_case = Path(str(target) + ".cases")
completed = {}
for path in per_case.glob("*.json"):
    row = json.loads(path.read_text())["record"]
    completed[(row["op_id"], row["config_id"])] = row
log = Path(f"build/layout24/logs/single_{i}.log")
stamps = re.findall(r"^\[(\d{2}:\d{2}:\d{2}\.\d+)\]", log.read_text(), re.M)
clock = lambda stamp: datetime.strptime(stamp, "%H:%M:%S.%f")
span = (clock(stamps[-1])-clock(stamps[0])).total_seconds() if len(stamps)>1 else 0
rows = []
forecasts = (
    "op_id", "op_name", "domain", "difficulty", "config_id", "predicted_optimal_us", "predicted_unfused_ref_us",
    "fusion_headroom_x", "naive_lower_bound_us", "primary_bottleneck", "secondary_bottleneck",
    "optimal_strategy", "cu_occupancy_pct", "live_regs", "spill_bytes", "smem_bytes", "limiting_resource",
    "best_per_dag_us", "measurement_target", "implementation_note", "tensor_contracts",
)
for base in baseline["records"]:
    saved = completed.get((base["op_id"], base["config_id"]))
    if saved is not None:
        rows.append(saved)
        continue
    row = {field: base[field] for field in forecasts}
    row.update(
        device=anchor["device"], device_identity_source=str(anchor_path), actual_c550_us=None,
        actual_c550_event_us=None, actual_c550_graph_us=None, primary_timing_backend=None,
        input_seed=None, ape_pct=None, unfused_ref_ape_pct=None, non_penetration_ok=None,
        reference_dispatch_tag="no_closure_dispatched", correctness_oracle="not_run",
        measurement_status="shard_context_init_stalled", predicted_execution_mode="graph_replay",
        timing_observations={"status":"not_started", "blocked_at":"shard_device_context_init", "error":options.reason},
    )
    timeout_marker = per_case / f"{i:02d}-{row['op_id']}-{row['config_id']}.graph-timeout.txt"
    if timeout_marker.is_file():
        row["measurement_status"] = "capture_stalled_before_samples_written"
        row["reference_dispatch_tag"] = "closure_entered_before_driver_stall"
        row["input_seed"] = base["input_seed"]
        row["timing_observations"] = {"status": "capture_timeout", "error": timeout_marker.read_text()}
    rows.append(row)
result = _summarize_records_payload(rows, "c550-verify", baseline["profile_id"], i, 24, span, timing_backend="both")
result["observed_shard_init_error"] = options.reason
result["forecast_provenance"] = "Graph mode software model, same profile hash as the alternate placement."
result["timing_note"] = "elapsed_seconds is the observed MXKW retry interval in the final worker log."
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(result, ensure_ascii=False, indent=2))
_write_markdown_summary(result, str(target.with_suffix(".md")))
