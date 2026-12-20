"""Predict Y[i] = sum_j abs(X[i,j]) from a saved profile, without a GPU."""

import argparse
import json
from pathlib import Path

from gpu_perf_sim.op_sim.profile import HardwareProfile
from gpu_perf_sim.op_sim.specs import ExecutionContext
from gpu_perf_sim.search import simulate_workload
from gpu_perf_sim.spec import (
    Axis, DType, Domain, Load, NumericalContract, Reduce, StoreOutput,
    TensorView, Unary, WorkloadSpec, ax,
)


def row_sum(rows: int, width: int) -> WorkloadSpec:
    i, j = ax("i"), ax("j")
    value = Reduce("j", "sum", Unary("abs", Load("X", (i, j))))
    return WorkloadSpec(
        name="row_sum_example",
        axes=(Axis("i", rows), Axis("j", width)),
        tensors=(
            TensorView("X", (rows, width), DType.FP32, "input"),
            TensorView("Y", (rows,), DType.FP32, "output"),
        ),
        body=(StoreOutput("Y", (i,), value, Domain(("i",))),),
        numerics=NumericalContract.standard(DType.FP32, DType.FP32, allow_split_reduction=False),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--profile", type=Path, default=Path(__file__).resolve().parents[1]
                        / "profiles/metax/c550_hw_profile_v1_3.json")
    parser.add_argument("--json", action="store_true", help="print the selected plan and coverage")
    args = parser.parse_args()
    if min(args.rows, args.width) <= 0:
        parser.error("rows and width must be positive")
    if not args.profile.is_file():
        parser.error("missing profile, run python3 profiles/restore.py or pass --profile")

    hw = HardwareProfile.from_json(args.profile.read_text(encoding="utf-8"))
    context = ExecutionContext("cold", timing_mode="stream_amortized", cache_protocol="rotate_all")
    result = simulate_workload(row_sum(args.rows, args.width), hw, context)
    chosen = result.selected_evaluated_plan
    coverage = result.search_coverage
    if chosen is None:
        raise SystemExit(f"No supported plan. Search coverage: {coverage.to_dict()}")
    if args.json:
        print(json.dumps({"profile": hw.profile_id, "coverage": coverage.to_dict(),
                          "selected": chosen.to_dict()}, indent=2, allow_nan=False))
        return
    timing = chosen.composition.timing
    print(f"{hw.profile_id} | {args.rows} x {args.width} FP32 | {context.cache_protocol}")
    print(f"Evaluated {coverage.evaluated_unique_count} | {coverage.search_completeness}")
    for kernel in chosen.plan.kernels:
        print(f"Grid {kernel.grid.grid_shape} | {kernel.grid.threads_per_cta} threads/block")
    for label, value in (("Pure kernel", timing.T_kernel_pure_us),
                         ("Chained stream", timing.T_stream_chained_us),
                         ("Graph replay", timing.T_graph_replay_us)):
        predicted = "unavailable" if value is None else f"{value:.3f} us"
        print(f"{label} estimate: {predicted}")
    print(f"Peak workspace: {chosen.composition.peak_workspace_bytes} bytes")


if __name__ == "__main__":
    main()
