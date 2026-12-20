"""Offline composition check. Run python3 -m validation.serial_experiment with PYTHONPATH=src."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from examples.offline import row_sum
from gpu_perf_sim.composition import StreamCosts, schedule_stream, simulate_serial
from gpu_perf_sim.op_sim.profile import HardwareProfile, compile_profile
from gpu_perf_sim.spec import (
    Axis, Domain, DType, Load, NumericalContract, StoreOutput, TensorView, Unary,
    WorkloadSpec, ax,
)

from .serial_reference import compare_joined


def consume(rows: int, source: str, dest: str) -> WorkloadSpec:
    i = ax("row")
    return WorkloadSpec(
        name="consumer",
        axes=(Axis("row", rows),),
        tensors=(TensorView(source, (rows,), DType.FP32, "input"),
                 TensorView(dest, (rows,), DType.FP32, "output")),
        body=(StoreOutput(dest, (i,), Unary("neg", Load(source, (i,))), Domain(("row",))),),
        numerics=NumericalContract.standard(DType.FP32, DType.FP32, allow_split_reduction=False),
    )


def experiment(hw, rows: int, width: int, with_stream: bool) -> dict:
    specs = (row_sum(rows, width), consume(rows, "Y", "Z"))
    run = simulate_serial(specs, hw)
    cold = simulate_serial(specs, hw, carry_outputs=False)
    joined = compare_joined(run.results, hw)
    missing_link = compare_joined(cold.results, hw)
    result = {
        "kind": "cpu_model_consistency_only",
        "plan_selection": "local_stream_amortized",
        "profile": hw.profile_id,
        "profile_digest": hw.profile_digest,
        "shape": [rows, width],
        "calls": [
            {"plan_id": item.selected_evaluated_plan.plan.plan_id,
             "evaluations": item.search_coverage.evaluated_unique_count,
             "search_completeness": item.search_coverage.search_completeness,
             "witness_status": item.operator_result.witness_status,
             "coverage_status": item.operator_result.coverage_status,
             "pure_us": item.operator_result.T_hw_attainable_us,
             "warm_bytes_used": item.operator_result.composition.l2.input_l2_warm_bytes_applied,
             "graph_if_separate_us": item.operator_result.composition.timing.T_graph_replay_us,
             "graph_scope": item.operator_result.composition.timing.graph_coverage}
            for item in run.results
        ],
        "serial_capture": run.timing.to_dict(),
        "peak_workspace_bytes": run.peak_workspace_bytes,
        "peak_intermediate_bytes": run.peak_intermediate_bytes,
        "peak_transient_bytes": run.peak_transient_bytes,
        "limitations": run.limitations,
        "same_kernels_joined": joined,
        "omitted_cache_transfer_control": missing_link,
        "transfer_control_plan_ids": [r.selected_evaluated_plan.plan.plan_id for r in cold.results],
        "phase_vectors_pure_device_clock": [phase.to_dict() for phase in run.phases],
    }
    if with_stream:
        # Explicit counterfactual scenarios. No host calibration is inferred from device time.
        result["assumed_eager_streams"] = [
            schedule_stream(run.kernel_pure_us, StreamCosts(
                submit_us=cost, transit_us=1.0, queued_gap_us=0.5, sync_us=2.0,
            )).to_dict() for cost in (1.0, 20.0)
        ]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=Path(__file__).resolve().parents[1]
                        / "profiles/metax/c550_hw_profile_v1_3.json")
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--stream", action="store_true", help="also run two assumed SimPy host scenarios")
    args = parser.parse_args()
    hw = compile_profile(HardwareProfile.from_json(args.profile.read_text()))
    print(json.dumps(experiment(hw, args.rows, args.width, args.stream), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
