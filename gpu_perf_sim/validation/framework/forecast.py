"""Freeze CPU forecasts before running any target-device implementation."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from statistics import median

import torch

from gpu_perf_sim.validation.plan_check.freeze import PROFILE, digest, encode, write_new

# Keep predictions and the reference arithmetic independent of device measurements.
SHAPES = ((257, 515), (768, 1536), (1152, 3072))
PLACEMENTS = ("after", "before")
DESIGN = {
    "shapes": SHAPES, "placements": PLACEMENTS,
    "batch": 64, "rounds": 12, "warmup": 12, "seed": 45791,
    "numerics": "fp32_exact_integer_inputs", "iterations_per_call": 1,
    "selection": "local_stream_amortized", "cache": "cold_input_adjacent_outputs",
    "eager_estimator": "sum_of_chained_device_times",
    "graph_estimator": "single_capture",
    "scope": "per-call device event time, repeated resident input, no host transfer",
    "order": "alternate eager and graph first within each case",
    "score": "per-case median device event us, absolute percentage error vs measured, "
             "direction of mode and placement differences, kernel launch geometry multiset",
}
TRANSFER = dict(DESIGN, shapes=((193, 411), (640, 1280), (1024, 2304)), seed=82847,
                expression="quadratic", eager_estimator="simpy_with_prior_host_submission")


class Reduction(torch.nn.Module):
    """Two exported models compute identical outputs for the chosen inputs."""
    def __init__(self, placement, design=DESIGN):
        super().__init__()
        if placement not in PLACEMENTS:
            raise ValueError(placement)
        self.placement = placement
        self.quadratic = design.get("expression") == "quadratic"

    def forward(self, x):
        y = x * x + x if self.quadratic else torch.abs(x)
        if self.placement == "before":
            return torch.sum(torch.neg(y), dim=1)
        return torch.neg(torch.sum(y, dim=1))


def inputs(shape, version, design=DESIGN):
    gen = torch.Generator(device="cpu").manual_seed(design["seed"] + version)
    x = torch.randint(-31, 32, shape, generator=gen, dtype=torch.int32)
    y = x * (x + 1) if design.get("expression") == "quadratic" else x.abs()
    return x.float(), -y.sum(dim=1, dtype=torch.int64).float()


def source_hash():
    src = Path(__file__).resolve().parents[2] / "src/gpu_perf_sim"
    files = sorted(p for p in src.rglob("*.py") if "validation" not in p.relative_to(src).parts)
    return digest(encode({p.relative_to(src).as_posix(): digest(p.read_bytes()) for p in files}))


def predict(shape, placement, hw, design=DESIGN):
    from gpu_perf_sim.adapters.torch_export import import_exported
    from gpu_perf_sim.composition import simulate_serial

    module = Reduction(placement, design).eval()
    x, reference = inputs(shape, 0, design)
    assert torch.equal(module(x), reference)
    program = torch.export.export(module, (x,))
    specs = import_exported(program)
    result = simulate_serial(specs, hw)
    calls = []
    for node in result.results:
        selected = node.selected_evaluated_plan
        calls.append({
            "plan_sha256": digest(encode(selected.plan.to_dict())),
            "kernels": [{"grid": k.grid.grid_shape, "threads": k.grid.threads_per_cta}
                        for k in selected.plan.kernels],
            "evaluations": node.search_coverage.evaluated_unique_count,
            "search": node.search_coverage.search_completeness,
            "warm_bytes_applied": selected.composition.l2.total_input_l2_warm_bytes_applied,
            "coverage": node.operator_result.coverage_status,
            "witness": node.operator_result.witness_status,
            "chained_us": selected.composition.timing.T_stream_chained_us,
        })
    stream = [c["chained_us"] for c in calls]
    return {
        "shape": shape, "placement": placement,
        "targets": [str(n.target) for n in program.graph.nodes if n.op == "call_function"],
        "calls": calls, "kernel_us": result.kernel_pure_us,
        "pure_us": result.timing.T_kernel_pure_us,
        "eager_us": sum(stream) if all(t is not None for t in stream) else None,
        "graph_us": result.timing.T_graph_replay_us,
        "graph_coverage": result.timing.graph_coverage,
        "transient_bytes": result.peak_transient_bytes, "limitations": result.limitations,
    }


def prior_host_cost():
    """Use only submission durations from the earlier three-call experiment."""
    directory = Path(__file__).resolve().parent
    raw = (directory / "measurements.json").read_bytes()
    data = json.loads(raw)
    prior = (directory / "forecast.json").read_bytes()
    if data["forecast_sha256"] != digest(prior) or data["torch"] != str(torch.__version__):
        raise ValueError("host calibration source mismatch")
    samples = []
    sizes = { (tuple(r["shape"]), r["placement"]): len(r["calls"]) for r in json.loads(prior)["cases"] }
    for r in data["cases"]:
        n = sizes.pop((tuple(r["shape"]), r["placement"]))
        if not all(r["checks"]):
            raise ValueError("invalid calibration")
        samples.extend(m["submit_us"] / n for m in r["samples"]["eager"])
    if sizes or len(samples) != len(data["cases"]) * DESIGN["rounds"]:
        raise ValueError("incomplete host calibration")
    return dict(submit_per_call_us=median(samples), source_sha256=digest(raw), samples=len(samples))


def price_queue(row, batch, host):
    """Amortize a FIFO over the same number of forwards timed inside events."""
    from gpu_perf_sim.composition import schedule_stream, StreamCosts

    kernels = row["kernel_us"]
    if row["eager_us"] is None or any(len(c["kernels"]) != 1 for c in row["calls"]):
        raise ValueError("host transfer requires one kernel per call and chained timing")
    gap = (row["eager_us"] - row["pure_us"]) / len(kernels)
    costs = StreamCosts(submit_us=host["submit_per_call_us"], transit_us=0, queued_gap_us=gap, sync_us=0)
    timeline = schedule_stream(kernels * batch, costs)
    row.update(device_only_us=row["eager_us"], eager_us=timeline.wall_us / batch,
               gap_us=gap, starvation_us=timeline.exposed_host_starvation_us / batch)


def freeze(path, transfer=False):
    from gpu_perf_sim.op_sim.profile import HardwareProfile, compile_profile

    torch.set_num_threads(1)
    hw = compile_profile(HardwareProfile.from_json(PROFILE.read_text()))
    design = TRANSFER if transfer else DESIGN
    artifact = {"design": design, "source_sha256": source_hash(), "python": platform.python_version(),
                "forecast_script_sha256": digest(Path(__file__).read_bytes()),
                "torch": str(torch.__version__), "profile": hw.profile_id, "profile_sha256": hw.profile_digest}
    if transfer:
        artifact["host"] = prior_host_cost()
    rows = []
    for shape in design["shapes"]:
        for placement in design["placements"]:
            try:
                row = predict(shape, placement, hw, design)
                if transfer:
                    price_queue(row, design["batch"], artifact["host"])
            except (ValueError, NotImplementedError) as exc:
                row = dict(shape=shape, placement=placement, unsupported=str(exc))
            rows.append(row)
            print(shape, placement, row.get("eager_us"), row.get("graph_us"), row.get("unsupported"), flush=True)
    artifact["cases"] = rows
    data = encode(artifact)
    write_new(path, data)
    print("sha256", digest(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--transfer", action="store_true")
    args = parser.parse_args()
    freeze(args.path, args.transfer)
