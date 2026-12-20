"""CPU-only forecast experiment with exact relabeling of cold P34 read sectors.

Only candidate scoring uses compact coordinates. Reprice the pick and both
controls with the original evaluator, then compare their complete records.
Run as a module, or call save_forecast() to launch a separate interpreter.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
from types import FunctionType
from typing import Callable

from gpu_perf_sim.op_sim import memory, predict
from gpu_perf_sim.op_sim.plans import GridPlan, MemoryAccess
from gpu_perf_sim.op_sim.profile import ProfileMemoStore
from gpu_perf_sim.search import optimizer
from . import freeze


class _UseOriginal(Exception):
    """A precondition for sector permutation was not established."""


def _require(condition: bool) -> None:
    if not condition:
        raise _UseOriginal


@dataclass(frozen=True)
class _Projection:
    inner_loop: bool
    step: int
    elements_per_sector: int
    pitch: int
    rows: int

    def translate(self, seed: memory.SectorUnionResult, sector_bytes: int) -> Callable:
        """Represent a cohort by runs of spatial sectors and an iteration offset.

        Inner loop: transpose sector groups and rows. For sub-sector windows,
        successive steps in a group touch the same sector. Outer loop:
        transpose the row within the window and the sector within the row.
        Both permutations are fixed across cohorts of an allocation. They
        preserve every intersection, event order and previous-touch distance.
        """
        _require(seed.union_proof == "exact" and seed.B_distinct > 0)
        intervals = seed.sector_intervals
        if self.inner_loop:
            width = max(1, self.step // self.elements_per_sector)
            repeat = max(1, self.elements_per_sector // self.step)
            _require(all(lo % self.pitch == 0 and hi - lo == width for lo, hi in intervals))
            runs = memory._merge_sector_intervals([
                (lo // self.pitch * width, (lo // self.pitch + 1) * width) for lo, _ in intervals
            ])
            stride = self.rows * width
        else:
            # Each row of this complete window has the same spatial projection.
            runs = tuple((lo * self.step, min(self.pitch, hi) * self.step)
                         for lo, hi in intervals if lo < self.pitch)
            repeat = 1
            stride = self.pitch * self.step
        _require(sum(hi - lo for lo, hi in runs) * sector_bytes == seed.B_distinct)
        template = replace(seed, sector_intervals=())

        @lru_cache(maxsize=1)
        def shifted(group: int) -> memory.SectorUnionResult:
            offset = group * stride
            return replace(template, sector_intervals=tuple((a + offset, b + offset) for a, b in runs))

        return lambda iteration: shifted(iteration // repeat)


def _projection(acc: MemoryAccess, grid: GridPlan, steps: int, sector: int) -> _Projection:
    task, ar = grid.task_mapping, acc.access_relation
    if task is None or ar is None:
        raise _UseOriginal
    _require(task.split_factor == 1 and not task.segment_lengths and task.segment_binding_ref is None)
    _require(not acc.is_indirect and ar.access_class == "affine" and not ar.segment_lengths)
    _require(ar.origin_bits == 0 and ar.element_bits > 0 and ar.element_bits % 8 == 0)
    _require(len(ar.tensor_shape) == len(ar.tensor_strides_bits) == len(ar.dim_loop_step)
             == len(ar.dim_window_extents) == 2)
    taps = memory._synthesize_canonical_taps(ar)
    if taps is None or len(taps) != 1:
        raise _UseOriginal
    dims, strides = taps[0]
    _require(tuple(strides) == ar.tensor_strides_bits)
    axes = []
    for d in dims:
        terms = d.get("terms", ())
        _require(d.get("kind") == "affine" and d.get("offset", 0) == 0 and len(terms) == 1
                 and len(terms[0]) == 2 and terms[0][1] == 1)
        axes.append(terms[0][0])
    loop = int(ar.dim_loop_step[1] > 0)
    _require(axes[loop] not in task.task_axes and axes[1 - loop] in task.task_axes)
    step = ar.dim_loop_step[loop]
    _require(step > 0 and ar.dim_loop_step[1 - loop] == 0 and step == ar.dim_window_extents[loop]
             and step * steps == ar.tensor_shape[loop])
    rows, cols = ar.tensor_shape
    pitch_bits, elem = strides
    bits = sector * 8
    _require(0 < rows and 0 < cols and elem == ar.element_bits and bits % elem == 0)
    _require(pitch_bits >= cols * elem and pitch_bits % bits == 0)
    per_sector = bits // elem
    _require(not loop or per_sector % step == 0 or step % per_sector == 0)
    return _Projection(bool(loop), step, per_sector, pitch_bits // bits, rows)


def _bind(fn: Callable, **dependencies) -> Callable:
    """Construct a private function with the original bytecode and local dependencies."""
    scope = dict(fn.__globals__, **dependencies)
    private = FunctionType(fn.__code__, scope, fn.__name__, fn.__defaults__, fn.__closure__)
    private.__kwdefaults__ = fn.__kwdefaults__
    return private


def _compact_ledger(state, accesses, grid, residency, profile, context, **options):
    original = memory._execute_r3_cohort_spatial_plan
    args = (state, accesses, grid, residency, profile, context)
    try:
        _require(context == freeze.COLD and not state.entries and not state.initial_entry_warm_by_phys)
        _require(options["recomputation_multiplier"] == 1 and options["alignment_offset_bytes"] in (None, 0))
        sector = profile.read_sector_bytes
        _require(bool(sector) and profile.p34_survival is not None)
        projections = {}
        seen = set()
        for acc in accesses:
            if acc.direction in ("shared_read", "shared_write"):
                continue
            ar = acc.access_relation
            if ar is None or acc.direction not in ("read", "staged_global_to_shared"):
                raise _UseOriginal
            physical = memory._physical_allocation_id(acc, state.alias_to_phys)
            _require(physical == (ar.storage_base or ar.allocation_id) == acc.allocation_id
                     and physical not in seen)
            seen.add(physical)
            projections[id(acc)] = _projection(acc, grid, options["iterations"], sector)
        _require(bool(projections))
        translations = {}

        def union(acc, current_grid, start, count, iteration, sector_bytes):
            _require(current_grid is grid and sector_bytes == sector and id(acc) in projections)
            key = id(acc), start, count
            if key not in translations:
                seed = memory.compute_cohort_sector_union(acc, grid, start, count, 0, sector)
                translations[key] = projections[id(acc)].translate(seed, sector)
            return translations[key](iteration)

        # Only the temporary intersection ledger sees permuted intervals.
        # The original transition_l2_cache_state still uses physical addresses.
        ledger = _bind(original, compute_cohort_sector_union=union)
        return ledger(*args, **options)
    except _UseOriginal:
        # No partial ledger survives a failed proof, including a later cohort.
        return original(*args, **options)


def _private_save() -> Callable:
    """Wire the temporary evaluator into the search only. No module assignment."""
    prepare = _bind(memory.prepare_phase_memory_service, _execute_r3_cohort_spatial_plan=_compact_ledger)
    kernel = _bind(predict._evaluate_single_kernel_fast, prepare_phase_memory_service=prepare)
    numeric = _bind(predict.evaluate_numeric, _evaluate_single_kernel_fast=kernel)
    evaluate = _bind(predict.evaluate_program_plan, evaluate_numeric=numeric)
    multi = _bind(optimizer._run_multistart_full_physics_search, evaluate_numeric=numeric)
    search = _bind(optimizer.search_candidates, evaluate_numeric=numeric,
                   _run_multistart_full_physics_search=multi)
    simulate = _bind(optimizer.simulate_workload, search_candidates=search)

    def checked(plan, op, profile, context):
        # Both runs start with fresh caches independent of the search.
        raw = predict.evaluate_program_plan(plan, op, replace(profile, memo=ProfileMemoStore()), context)
        compact = evaluate(plan, op, replace(profile, memo=ProfileMemoStore()), context)
        if freeze.encode(raw.to_dict()) != freeze.encode(compact.to_dict()):
            raise ValueError("compact and original evaluation records differ")
        return raw

    def private_profile(hw):
        return replace(freeze.compile_profile(hw), memo=ProfileMemoStore())

    case = _bind(freeze.freeze_case, simulate_workload=simulate, evaluate_program_plan=checked,
                 compile_profile=private_profile)
    return _bind(freeze.save_forecast, freeze_case=case)


def save_forecast(case: str, directory: Path, profile: Path = freeze.PROFILE, budget: int = 512) -> str:
    """Run a fresh CPU process and return the SHA-256 of the ordinary forecast JSON."""
    if case not in freeze.CASES or type(budget) is not int or budget < 1:
        raise ValueError("expected a validation case and positive integer budget")
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[3]))
    result = subprocess.run(
        [sys.executable, "-m", "gpu_perf_sim.validation.plan_check.compact", case,
         str(directory.resolve()), "--profile", str(profile.resolve()), "--budget", str(budget)],
        check=True, stdout=subprocess.PIPE, text=True, env=env,
    )
    digest = freeze.digest((directory / (case + ".json")).read_bytes())
    if digest != result.stdout.strip():
        raise ValueError("forecast digest differs from child process")
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=freeze.CASES)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--profile", type=Path, default=freeze.PROFILE)
    parser.add_argument("--budget", type=int, default=512)
    args = parser.parse_args()
    print(_private_save()(args.case, args.directory, args.profile, args.budget))
