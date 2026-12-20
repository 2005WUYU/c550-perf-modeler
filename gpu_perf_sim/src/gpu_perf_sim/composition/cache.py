"""Transfer proven byte overlap between adjacent serial invocations.

The upstream model reports a byte count per allocation, without the locations
of surviving sectors. Only a fully resident output identifies every byte.
The downstream context accepts a budget, so the downstream solver remains
responsible for crediting hits and accounting for intervening evictions.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Iterable, Mapping

from ..op_sim.specs import ExecutionContext, L2CacheInterface, L2ResidentRegion


@dataclass(frozen=True)
class CacheEdge:
    """A storage binding derived from graph dataflow and the two plans.

    IDs are canonical physical allocation keys local to each invocation.
    Both half-open byte intervals use the producer allocation's coordinates.
    Use separate edges for disjoint runs, or None for an unknown footprint.
    The version is the producer version required by the consuming read.
    """

    producer_id: str
    consumer_id: str
    version: int | str
    produced: tuple[int, int] | None
    consumed: tuple[int, int] | None

    def __post_init__(self) -> None:
        for name in (self.producer_id, self.consumer_id):
            if not isinstance(name, str) or not name:
                raise ValueError("Cache edges require physical allocation IDs")
        if not (type(self.version) is int and self.version >= 0
                or isinstance(self.version, str) and self.version):
            raise ValueError("Invalid producer version")
        for span in (self.produced, self.consumed):
            if span is None:
                continue
            if (not isinstance(span, tuple) or len(span) != 2
                    or any(type(x) is not int for x in span)
                    or not 0 <= span[0] <= span[1]):
                raise ValueError("Expected a nonnegative half-open byte interval")


@dataclass(frozen=True)
class CacheTransfer:
    context: ExecutionContext
    limitations: tuple[str, ...]

    def to_dict(self) -> dict:
        return {"context": self.context.to_dict(), "limitations": list(self.limitations)}


def _union_bytes(spans: list[tuple[int, int]]) -> int:
    total = end = 0
    for lo, hi in sorted(spans):
        total += max(0, hi - max(lo, end))
        end = max(end, hi)
    return total


def _check_output(region: L2ResidentRegion, output_bytes: int | None) -> str | None:
    desc = region.region_desc
    if (not isinstance(desc, Mapping) or desc.get("role") != "output"
            or region.survival_status != "newly_resident_output"):
        return "unconfirmed_output"
    size = desc.get("allocated_bytes")
    fraction = desc.get("resident_fraction")
    if (type(size) is not int or size <= 0 or size != region.resident_bytes
            or type(fraction) not in (float, int) or fraction != 1):
        return "unknown_resident_locations"
    if output_bytes != size:
        return "inconsistent_output_budget"
    return None


def carry_l2(
    previous: L2CacheInterface,
    context: ExecutionContext,
    edges: Iterable[CacheEdge],
    *,
    producer_device: str | int = "gpu:0",
    consumer_device: str | int = "gpu:0",
    cache_domain_id: str | None = None,
) -> CacheTransfer:
    """Construct a fresh stage2_carried context for the immediately following call.

    No transfers through copies, intervening work, or across cache domains.
    Use the domain of the consuming read if the solver has a custom domain.
    Dirty state and LRU order cannot be represented by ExecutionContext.
    """
    if context.cache_protocol != "stage2_carried" or context.input_l2_warm_bytes:
        raise ValueError("Expected a fresh stage2_carried context with no input heat")
    for device in (producer_device, consumer_device):
        if not (type(device) is int and device >= 0 or isinstance(device, str) and device):
            raise ValueError("Invalid device ID")
    if producer_device != consumer_device:
        return CacheTransfer(context, ("different_devices",))
    if previous.coverage_status not in ("inferred", "measured", "exact"):
        return CacheTransfer(context, ("uncovered_cache_state",))
    budgets = previous.output_l2_warm_bytes
    if not isinstance(budgets, Mapping):
        return CacheTransfer(context, ("unattributed_output_budget",))
    domain = f"{consumer_device}:l2" if cache_domain_id is None else cache_domain_id
    regions: dict[str, list[L2ResidentRegion]] = defaultdict(list)
    for region in previous.surviving_regions:
        regions[region.allocation_id].append(region)

    # One physical allocation must map to one physical allocation. Multiple
    # tensor views can still describe overlapping spans of this same pair.
    bindings: dict[str, list[CacheEdge]] = defaultdict(list)
    consumers: dict[str, set[str]] = defaultdict(set)
    for edge in edges:
        bindings[edge.consumer_id].append(edge)
        consumers[edge.producer_id].add(edge.consumer_id)

    gaps: set[str] = set()
    warm: dict[str, int] = {}
    for dest, group in bindings.items():
        src = group[0].producer_id
        matches = regions[src]
        if len(consumers[src]) != 1 or any(edge.producer_id != src for edge in group):
            gaps.add(f"{dest}:ambiguous_storage_binding")
            continue
        if len(matches) != 1:
            gaps.add(f"{dest}:missing_or_ambiguous_residency")
            continue
        region = matches[0]
        if region.cache_domain_id != domain:
            gaps.add(f"{dest}:different_cache_domain")
            continue
        if any(edge.version != region.version for edge in group):
            gaps.add(f"{dest}:version_mismatch")
            continue
        reason = _check_output(region, budgets.get(src))
        if reason:
            gaps.add(f"{dest}:{reason}")
            continue

        overlaps = []
        for edge in group:
            if edge.produced is None or edge.consumed is None:
                gaps.add(f"{dest}:unknown_footprint")
                break
            a, b = edge.produced
            c, d = edge.consumed
            if max(b, d) > region.resident_bytes:
                gaps.add(f"{dest}:outside_allocation")
                break
            if max(a, c) < min(b, d):
                overlaps.append((max(a, c), min(b, d)))
        else:
            if overlaps:
                warm[dest] = _union_bytes(overlaps)
                if region.region_desc.get("dirty_bytes"):
                    gaps.add(f"{dest}:dirty_state_not_transferred")
    return CacheTransfer(replace(context, input_l2_warm_bytes=warm), tuple(sorted(gaps)))
