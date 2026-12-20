"""CPU-only comparison of workspace liveness and a concrete, non-moving pool."""
from hashlib import sha256
from pathlib import Path

from gpu_perf_sim.analysis import analyze_workload
from gpu_perf_sim.op_sim.predict import compute_peak_workspace_liveness
from gpu_perf_sim.op_sim.profile import HardwareProfile
from gpu_perf_sim.op_sim.specs import ExecutionContext, TemporaryAllocation
from gpu_perf_sim.spec import (
    Axis, DType, Domain, Load, NumericalContract, Reduce, StoreOutput,
    TensorView, WorkloadSpec, ax,
)
from gpu_perf_sim.strategy import compute_peak_workspace_bytes, lower_workload_to_plans

HERE = Path(__file__).resolve().parent


def verify_sources():
    records = (HERE / "SHA256SUMS").read_text().splitlines()
    if [line.split()[1] for line in records] != ["bestfit.py", "LICENSE"]:
        raise ValueError("incomplete upstream manifest")
    for line in records:
        expected, name = line.split()
        if sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"upstream checksum mismatch for {name}")


def replay(temps, align):
    """Replay positive, integer, non-aliasing half-open intervals on one device."""
    if __package__:
        from .bestfit import BestFit
    else:
        from bestfit import BestFit

    if type(align) is not int or align < 1:
        raise ValueError("invalid pool alignment")
    if len({t.device_id for t in temps}) > 1 or len({t.storage_region for t in temps}) != len(temps):
        raise ValueError("requires one device and distinct storage regions")
    events = []
    for i, t in enumerate(temps):
        a, b = t.acquire_event, t.release_event
        if type(a) is not int or type(b) is not int or a >= b or t.aligned_bytes == 0:
            raise ValueError("requires positive requests and nonempty integer intervals")
        events.extend([(a, 1, i), (b, 0, i)])  # Release before acquire, then declaration order.
    pool = BestFit(align=align)
    active = {}
    offsets = {}
    for _, acquire, i in sorted(events):
        if not acquire:
            pool.free(active.pop(i))
            continue
        block = pool.malloc(temps[i].aligned_bytes)
        if (block.start % align or block.size() < temps[i].aligned_bytes or block.end > pool.limit
                or any(b.start < block.end and block.start < b.end for b in active.values())):
            raise ValueError("invalid allocation")
        active[i] = block
        offsets[i] = block.start
    return pool.limit, [offsets[i] for i in range(len(temps))]


def lowered_plan():
    # Pick a real materialized partial sum, independent of latency ranking.
    path = HERE.parents[2] / "profiles/metax/c550_hw_profile_v1_3.json"
    hw = HardwareProfile.from_json(path.read_text())
    i, j = ax("i"), ax("j")
    spec = WorkloadSpec(
        "workspace_example", (Axis("i", 9), Axis("j", 256)),
        (TensorView("X", (9, 256), DType.FP32, "input"), TensorView("Y", (9,), DType.FP32, "output")),
        (StoreOutput("Y", (i,), Reduce("j", "sum", Load("X", (i, j))), Domain(("i",))),),
        NumericalContract.standard(DType.FP32, DType.FP32),
    )
    result = lower_workload_to_plans(analyze_workload(spec), hw, ExecutionContext("audit"))
    return next(c.plan for c in result.candidates if c.legality.is_legal
                and c.strategy_params["region_0"].get("split_factor") == 2
                and c.plan.temporary_allocations)


def main():
    verify_sources()
    plan = lowered_plan()
    real = plan.temporary_allocations
    if compute_peak_workspace_liveness(plan) != compute_peak_workspace_bytes(real, plan):
        raise ValueError("simulator workspace estimates disagree")
    a = TemporaryAllocation("A", 0, 128, "a", 0, 1)
    b = TemporaryAllocation("B", 0, 128, "b", 0, 2)
    c = TemporaryAllocation("C", 0, 256, "c", 1, 2)
    print("trace / live bytes / pool bytes (128 B, 256 B) / offsets at 128 B")
    for label, temps, expected in (
        ("lowered split=2", real, (128, 128, 256)),
        ("reuse", (a, c), (256, 256, 256)),
        ("hole", (a, b, c), (384, 512, 512)),
        ("reordered", (b, a, c), (384, 384, 512)),
    ):
        live, _ = compute_peak_workspace_bytes(temps)
        pool, offsets = replay(temps, 128)
        larger, _ = replay(temps, 256)
        if (live, pool, larger) != expected:
            raise ValueError(f"unexpected {label} results {(live, pool, larger)}")
        print(label, live, pool, larger, offsets)


if __name__ == "__main__":
    main()
