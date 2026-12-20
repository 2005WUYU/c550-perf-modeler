"""Reprice the selected kernels as one plan, independently of byte hand-off.

Inputs are fresh, serial, single-device predictions with the same profile.
Adjacent calls bind a full dense output to a read-only input of the same
allocation name. All other allocations must be distinct. This checks how
splitting calls affects the solver, without using a measured latency.
"""

from __future__ import annotations

from dataclasses import replace
import math

from gpu_perf_sim.composition.timing import compose_serial_timing
from gpu_perf_sim.op_sim.plans import ProgramPlan
from gpu_perf_sim.op_sim.predict import predict_program_plan, resolve_temporary_allocation_intervals
from gpu_perf_sim.op_sim.profile import CompiledProfile
from gpu_perf_sim.op_sim.specs import ExecutionContext, OperatorSpec
from gpu_perf_sim.search import SearchResult
from gpu_perf_sim.strategy.lowering import workload_to_operator_spec


def _bind_kernel(plan, op, index, previous):
    """Clone a kernel with the preceding output's write version on every consuming read."""
    kernel, = plan.kernels
    output, = op.outputs
    tensors = {t.name: t for t in op.tensors}
    writes = []
    reads = set()

    def rebase(access, phase_id):
        if access.direction in ("shared_read", "shared_write"):
            return access
        name = access.allocation_id
        rel = access.access_relation
        tensor = tensors.get(name)
        if (tensor is None or rel is None or rel.origin_bits or rel.storage_base != name
                or rel.allocation_id != name or rel.tensor_shape != tensor.shape
                or rel.element_bits != tensor.element_bits
                or rel.tensor_strides_bits != tuple(s * rel.element_bits for s in tensor.effective_strides)
                or access.unique_bytes != tensor.logical_bytes
                or access.allocated_bytes != tensor.logical_bytes):
            raise ValueError(f"Unproven dense access to {name}")
        if tensor.is_output:
            if access.direction != "write" or rel.allocation_version <= 0:
                raise ValueError(f"Missing unique write version for {name}")
            writes.append((phase_id, rel))
            return access
        if access.direction not in ("read", "staged_global_to_shared") or rel.allocation_version != 0:
            raise ValueError(f"Expected read-only local input {name}")
        reads.add(name)
        if previous is None or name != previous.allocation_id:
            return access
        if rel.cache_domain_id != previous.cache_domain_id:
            raise ValueError(f"Cache domain mismatch for {name}")
        return replace(access, access_relation=replace(
            rel, allocation_version=previous.allocation_version,
        ))

    def phases(sequence):
        return tuple(replace(p, memory_accesses=tuple(
            rebase(a, p.phase_id) for a in p.memory_accesses
        )) for p in sequence)

    bound = replace(
        kernel, kernel_id=f"step_{index}",
        prologue_phases=phases(kernel.prologue_phases),
        loop_phases=phases(kernel.loop_phases),
        epilogue_phases=phases(kernel.epilogue_phases),
    )
    if len(writes) != 1 or reads != {t.name for t in op.inputs}:
        raise ValueError(f"Ambiguous dataflow at step {index}")
    phase, written = writes[0]
    if plan.output_producer_events != ((output.name, kernel.kernel_id, phase),):
        raise ValueError(f"Missing or inconsistent output event for {output.name}")
    return bound, written, (output.name, bound.kernel_id, phase)


def _join(results, hw):
    if len(results) < 2:
        raise ValueError("Expected at least two calls")
    tensors = {}
    kernels, events, temps = [], [], []
    intermediate = {}
    devices = set()
    previous = None
    cursor = 0
    for i, result in enumerate(results):
        chosen = result.selected_evaluated_plan
        analyzed = result.analyzed_workload
        if (chosen is None or analyzed is None or result.operator_result.support_status != "supported"
                or chosen.profile_digest != hw.profile_digest):
            raise ValueError(f"Missing supported selection or mismatched profile at step {i}")
        devices.update(p.device_id for p in chosen.composition.phases)
        plan = chosen.plan
        op = workload_to_operator_spec(analyzed)
        if (plan.num_kernels != 1 or analyzed.spec.mesh.world_size != 1
                or not op.inputs or len(op.outputs) != 1
                or (plan.metadata or {}).get("allocation_aliases")
                or any(v.role not in ("input", "output") or v.base != v.name or v.origin_bits
                       or v.required_space != "device" or v.storage_encoding is not None
                       for v in analyzed.spec.tensors)
                or any(t.layout != "contiguous" for t in op.tensors)):
            raise ValueError(f"Expected a dense unaliased single-kernel step at {i}")
        if previous is not None and previous.allocation_id not in {t.name for t in op.inputs}:
            raise ValueError(f"Missing adjacent dependency at step {i}")
        for t in op.tensors:
            if t.name not in tensors:
                tensors[t.name] = t
                continue
            upstream = tensors[t.name]
            if (previous is None or previous.allocation_id != t.name or not t.is_input
                    or t.num_elements != upstream.num_elements or t.dtype != upstream.dtype
                    or t.alignment_bytes > upstream.alignment_bytes):
                raise ValueError(f"Unproven storage binding for {t.name}")
            intermediate[t.name] = t.logical_bytes
        kernel, previous, event = _bind_kernel(plan, op, i, previous)
        if any(r.version != previous.allocation_version
               for r in chosen.composition.l2.surviving_regions if r.allocation_id == previous.allocation_id):
            raise ValueError(f"Inconsistent output cache version at step {i}")
        kernels.append(kernel)
        events.append(event)
        # Rebase local temporary lifetimes before renaming changes event lookup.
        for temp, start, end in resolve_temporary_allocation_intervals(plan.temporary_allocations, plan):
            devices.add(temp.device_id)
            if end > len(kernel.all_phases):
                raise ValueError("Temporary lifetime extends beyond its step")
            temps.append(replace(temp, acquire_event=cursor + start, release_event=cursor + end))
        # Keep instantaneous events on opposite sides of the call boundary separate.
        cursor += len(kernel.all_phases) + 1
    if len(devices) != 1:
        raise ValueError("Expected one device")
    # Export intermediate writes for residency tracking. Their storage is
    # dataflow output, separate from temporary workspace.
    combined = OperatorSpec("serial_reference", tensors=tuple(tensors.values()))
    plan = ProgramPlan(
        "serial_reference", combined.operator_id, "serial", tuple(kernels),
        temporary_allocations=tuple(temps), output_producer_events=tuple(events),
    )
    return combined, plan, intermediate


def _metrics(timing, resources, peak):
    return {
        "T_kernel_pure_us": timing.T_kernel_pure_us,
        "T_graph_replay_us": timing.T_graph_replay_us,
        "peak_workspace_bytes": peak,
        **{k: sum(getattr(r, k) for r in resources)
           for k in ("hbm_read_bytes", "hbm_write_bytes", "l2_service_bytes", "kernel_launches")},
    }


def compare_joined(results: tuple[SearchResult, ...], hw: CompiledProfile) -> dict:
    """Compare a split evaluation to one cold-entry evaluation of the same serial chain."""
    try:
        op, plan, intermediate = _join(results, hw)
        records = tuple(r.selected_evaluated_plan.composition for r in results)
        counts = [r.selected_evaluated_plan.plan.num_kernels for r in results]
        timing = compose_serial_timing(records, counts, hw)
        context = ExecutionContext("serial_reference", cache_protocol="stage2_carried")
        report = predict_program_plan(plan, op, hw, context)
        if report["support_status"] != "supported":
            raise ValueError("Combined prediction unsupported")
    except ValueError as exc:
        return {"supported": False, "reason": str(exc), "matched": False}

    split = _metrics(
        timing, [r.operator_result.resource_usage for r in results],
        max(r.peak_workspace_bytes for r in records),
    )
    comp = report["composition"]
    joined = _metrics(comp.timing, [report["resource_summary"]], comp.peak_workspace_bytes)
    missing = [k for k in split if split[k] is None or joined[k] is None]
    delta = {k: None if k in missing else joined[k] - split[k] for k in split}
    matched = not missing and all(
        math.isclose(split[k], joined[k], rel_tol=1e-12, abs_tol=1e-12)
        if k.endswith("_us") else split[k] == joined[k] for k in split
    )
    return {
        "supported": not missing, "reason": f"Unavailable {', '.join(missing)}" if missing else None,
        "matched": matched, "split": split, "joined": joined, "delta": delta,
        "intermediate_bytes": intermediate,
    }
