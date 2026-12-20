"""Freeze CPU forecasts before running any target-device implementation."""
from __future__ import annotations

import argparse
import platform
from pathlib import Path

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


class Reduction(torch.nn.Module):
    """Two exported models compute identical outputs for the chosen inputs."""
    def __init__(self, placement):
        super().__init__()
        if placement not in PLACEMENTS:
            raise ValueError(placement)
        self.placement = placement

    def forward(self, x):
        y = torch.abs(x)
        if self.placement == "before":
            return torch.sum(torch.neg(y), dim=1)
        return torch.neg(torch.sum(y, dim=1))


def inputs(shape, version):
    gen = torch.Generator(device="cpu").manual_seed(DESIGN["seed"] + version)
    x = torch.randint(-31, 32, shape, generator=gen, dtype=torch.int32)
    return x.float(), -x.abs().sum(dim=1, dtype=torch.int64).float()


def source_hash():
    src = Path(__file__).resolve().parents[2] / "src/gpu_perf_sim"
    files = sorted(p for p in src.rglob("*.py") if "validation" not in p.relative_to(src).parts)
    return digest(encode({p.relative_to(src).as_posix(): digest(p.read_bytes()) for p in files}))


def predict(shape, placement, hw):
    from gpu_perf_sim.adapters.torch_export import import_exported
    from gpu_perf_sim.composition import simulate_serial

    module = Reduction(placement).eval()
    x, reference = inputs(shape, 0)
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


def freeze(path):
    from gpu_perf_sim.op_sim.profile import HardwareProfile, compile_profile

    torch.set_num_threads(1)
    hw = compile_profile(HardwareProfile.from_json(PROFILE.read_text()))
    artifact = {"design": DESIGN, "source_sha256": source_hash(), "python": platform.python_version(),
                "forecast_script_sha256": digest(Path(__file__).read_bytes()),
                "torch": str(torch.__version__), "profile": hw.profile_id, "profile_sha256": hw.profile_digest}
    rows = []
    for shape in SHAPES:
        for placement in PLACEMENTS:
            try:
                row = predict(shape, placement, hw)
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
    freeze(parser.parse_args().path)
