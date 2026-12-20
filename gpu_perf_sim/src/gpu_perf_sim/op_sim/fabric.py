"""Distributed operator communication physics, collective plans, and compute-comm overlap."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from types import MappingProxyType
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from gpu_perf_sim.op_sim.predict import simulate
from gpu_perf_sim.op_sim.profile import (
    ContentionDomain,
    CurvePayload,
    DirectedLink,
    EvidenceValue,
    FabricProfile,
    HardwareProfile,
)
from gpu_perf_sim.op_sim.specs import (
    BoundCertificate,
    BoundTerm,
    ExecutionContext,
    OperatorSpec,
    TensorSpec,
    dtype_bitwidth,
)


SUPPORTED_COLLECTIVE_KINDS: Tuple[str, ...] = (
    "p2p",
    "allreduce",
    "allgather",
    "reducescatter",
    "broadcast",
    "reduce",
    "alltoall",
    "moe_dispatch",
    "moe_combine",
)

SUPPORTED_ALGORITHM_FAMILIES: Tuple[str, ...] = (
    "ring",
    "binomial_tree",
    "double_binary_tree",
    "scatter_allgather",
    "direct_mesh",
    "hierarchical",
)

SUPPORTED_OVERLAP_PATTERNS: Tuple[str, ...] = (
    "row_parallel_gemm_ar",
    "ag_col_parallel_gemm",
)

_COVERAGE_SEVERITY: Dict[str, int] = {
    "covered": 0,
    "interpolated": 1,
    "analytical_fallback": 2,
    "extrapolated": 3,
    "quarantined_fallback": 4,
    "insufficient_evidence": 5,
    "unsupported": 6,
}


@dataclass(frozen=True)
class FabricTransferEstimate:
    """Analytical fabric collective or point-to-point latency estimate."""

    bottleneck_link: str
    transfer_time_us: float


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _is_pos_finite(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
        and float(val) > 0.0
    )


def _is_nonneg_finite(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
        and float(val) >= 0.0
    )


def _dedup_strings(items: Iterable[str]) -> Tuple[str, ...]:
    seen: Set[str] = set()
    out: List[str] = []
    for raw in items:
        s = str(raw).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return tuple(out)


def _worst_coverage(statuses: Sequence[str]) -> str:
    if not statuses:
        return "covered"
    best = "covered"
    best_rank = -1
    for st in statuses:
        rk = _COVERAGE_SEVERITY.get(st, 3)
        if rk > best_rank:
            best_rank = rk
            best = st
    return best


def _coverage_to_evidence_status(coverage_status: str) -> str:
    if coverage_status == "unsupported":
        return "unsupported"
    if coverage_status in ("covered", "interpolated"):
        return "interpolated"
    return "extrapolated"


def _partition_bytes(total_bytes: int, parts: int) -> Tuple[int, ...]:
    if parts <= 0:
        raise ValueError(f"parts must be >= 1, got {parts}")
    if total_bytes < 0:
        raise ValueError(f"total_bytes must be >= 0, got {total_bytes}")
    q, r = divmod(total_bytes, parts)
    return tuple(q + (1 if idx < r else 0) for idx in range(parts))


def _classify_transport_family(transport_mode: str) -> str:
    low = transport_mode.strip().lower()
    if not low:
        raise ValueError("transport_mode must be a non-empty string")
    if low in ("dma", "dma_peer_async", "ce", "copy_engine") or "dma" in low:
        return "dma"
    if (
        low in ("cu", "cu_direct", "cu_push", "cu_pull", "cu_remote_store", "sm", "kernel")
        or low.startswith("cu_")
        or "_cu" in low
    ):
        return "cu"
    raise ValueError(
        f"Unrecognized transport_mode {transport_mode!r}; expected DMA ('dma') or compute-unit ('cu' / 'cu_direct' / 'cu_push' / 'cu_pull')"
    )


# ============================================================================
# 1. Three-Layer Typed Traffic Conservation (Section 7.1)
# ============================================================================


@dataclass(frozen=True)
class SemanticTraffic:
    """Layer A: logical collective or point-to-point communication specification."""

    collective_kind: str
    ranks: Tuple[int, ...]
    payload_bytes_per_rank: int = 0
    dtype: str = "bf16"
    root_rank: Optional[int] = None
    total_payload_bytes: Optional[int] = None
    p2p_matrix_bytes: Optional[Mapping[Tuple[int, int], int]] = None
    raw_assignment_matrix_R: Optional[Mapping[Tuple[int, int], int]] = None
    dedup_routing_matrix_U: Optional[Mapping[Tuple[int, int], int]] = None
    tokens_per_expert_ne: Optional[Tuple[int, ...]] = None
    token_bytes: int = 0
    use_dedup_routing: bool = True

    def __post_init__(self) -> None:
        kind = str(self.collective_kind).strip().lower()
        if kind not in SUPPORTED_COLLECTIVE_KINDS:
            raise ValueError(
                f"Unsupported collective_kind {self.collective_kind!r}; expected one of {SUPPORTED_COLLECTIVE_KINDS}"
            )
        object.__setattr__(self, "collective_kind", kind)

        norm_ranks = tuple(self.ranks)
        if len(norm_ranks) < 2:
            raise ValueError(f"SemanticTraffic.ranks must have len >= 2, got {norm_ranks!r}")
        if not all(_is_nonneg_int(r) for r in norm_ranks):
            raise ValueError(f"SemanticTraffic.ranks must be non-negative ints, got {norm_ranks!r}")
        if len(set(norm_ranks)) != len(norm_ranks):
            raise ValueError(f"SemanticTraffic.ranks must not contain duplicates: {norm_ranks!r}")
        object.__setattr__(self, "ranks", norm_ranks)
        rank_set = set(norm_ranks)

        if not _is_nonneg_int(self.payload_bytes_per_rank):
            raise ValueError(
                f"payload_bytes_per_rank must be a non-negative int, got {self.payload_bytes_per_rank!r}"
            )
        if self.total_payload_bytes is not None and not _is_nonneg_int(self.total_payload_bytes):
            raise ValueError(
                f"total_payload_bytes must be None or a non-negative int, got {self.total_payload_bytes!r}"
            )
        if self.payload_bytes_per_rank == 0 and self.total_payload_bytes is not None:
            object.__setattr__(self, "payload_bytes_per_rank", int(self.total_payload_bytes))

        norm_dtype = str(self.dtype).strip().lower()
        _ = dtype_bitwidth(norm_dtype)
        object.__setattr__(self, "dtype", norm_dtype)

        if kind in ("broadcast", "reduce"):
            if self.root_rank is None:
                raise ValueError(f"root_rank is required for collective_kind={kind!r}")
            if not _is_nonneg_int(self.root_rank) or self.root_rank not in rank_set:
                raise ValueError(
                    f"root_rank {self.root_rank!r} must belong to participating ranks {norm_ranks!r}"
                )
        elif self.root_rank is not None:
            if not _is_nonneg_int(self.root_rank) or self.root_rank not in rank_set:
                raise ValueError(
                    f"root_rank {self.root_rank!r} must belong to participating ranks {norm_ranks!r}"
                )

        if not _is_nonneg_int(self.token_bytes):
            raise ValueError(f"token_bytes must be a non-negative int, got {self.token_bytes!r}")
        if not isinstance(self.use_dedup_routing, bool):
            raise TypeError("use_dedup_routing must be a bool")

        if self.p2p_matrix_bytes is not None:
            if not isinstance(self.p2p_matrix_bytes, Mapping):
                raise TypeError("p2p_matrix_bytes must be a mapping of (src, dst) -> int")
            frozen_p2p: Dict[Tuple[int, int], int] = {}
            for pair, bval in self.p2p_matrix_bytes.items():
                if not (isinstance(pair, tuple) and len(pair) == 2):
                    raise ValueError(f"p2p_matrix_bytes key must be a 2-tuple (src, dst), got {pair!r}")
                s_rk, d_rk = pair
                if not (_is_nonneg_int(s_rk) and _is_nonneg_int(d_rk)):
                    raise ValueError(f"p2p_matrix_bytes endpoints must be non-negative ints: {pair!r}")
                if s_rk not in rank_set or d_rk not in rank_set:
                    raise ValueError(
                        f"p2p_matrix_bytes key {pair!r} references endpoint outside ranks {norm_ranks!r}"
                    )
                if not _is_nonneg_int(bval):
                    raise ValueError(f"p2p_matrix_bytes[{pair!r}] must be a non-negative int, got {bval!r}")
                frozen_p2p[(s_rk, d_rk)] = int(bval)
            object.__setattr__(self, "p2p_matrix_bytes", MappingProxyType(frozen_p2p))

        frozen_r: Optional[Mapping[Tuple[int, int], int]] = None
        if self.raw_assignment_matrix_R is not None:
            if not isinstance(self.raw_assignment_matrix_R, Mapping):
                raise TypeError("raw_assignment_matrix_R must be a mapping of (src, dst) -> int")
            tmp_r: Dict[Tuple[int, int], int] = {}
            for pair, r_cnt in self.raw_assignment_matrix_R.items():
                if not (isinstance(pair, tuple) and len(pair) == 2):
                    raise ValueError(f"raw_assignment_matrix_R key must be (src, dst), got {pair!r}")
                s_rk, d_rk = pair
                if not (_is_nonneg_int(s_rk) and _is_nonneg_int(d_rk)):
                    raise ValueError(f"raw_assignment_matrix_R endpoints must be ints: {pair!r}")
                if s_rk not in rank_set or d_rk not in rank_set:
                    raise ValueError(
                        f"raw_assignment_matrix_R key {pair!r} outside ranks {norm_ranks!r}"
                    )
                if not _is_nonneg_int(r_cnt):
                    raise ValueError(
                        f"raw_assignment_matrix_R[{pair!r}] must be >= 0 int, got {r_cnt!r}"
                    )
                tmp_r[(s_rk, d_rk)] = int(r_cnt)
            frozen_r = MappingProxyType(tmp_r)
            object.__setattr__(self, "raw_assignment_matrix_R", frozen_r)

        frozen_u: Optional[Mapping[Tuple[int, int], int]] = None
        if self.dedup_routing_matrix_U is not None:
            if not isinstance(self.dedup_routing_matrix_U, Mapping):
                raise TypeError("dedup_routing_matrix_U must be a mapping of (src, dst) -> int")
            tmp_u: Dict[Tuple[int, int], int] = {}
            for pair, u_cnt in self.dedup_routing_matrix_U.items():
                if not (isinstance(pair, tuple) and len(pair) == 2):
                    raise ValueError(f"dedup_routing_matrix_U key must be (src, dst), got {pair!r}")
                s_rk, d_rk = pair
                if not (_is_nonneg_int(s_rk) and _is_nonneg_int(d_rk)):
                    raise ValueError(f"dedup_routing_matrix_U endpoints must be ints: {pair!r}")
                if s_rk not in rank_set or d_rk not in rank_set:
                    raise ValueError(
                        f"dedup_routing_matrix_U key {pair!r} outside ranks {norm_ranks!r}"
                    )
                if not _is_nonneg_int(u_cnt):
                    raise ValueError(
                        f"dedup_routing_matrix_U[{pair!r}] must be >= 0 int, got {u_cnt!r}"
                    )
                tmp_u[(s_rk, d_rk)] = int(u_cnt)
            frozen_u = MappingProxyType(tmp_u)
            object.__setattr__(self, "dedup_routing_matrix_U", frozen_u)

        if frozen_r is not None and frozen_u is not None:
            all_pairs = set(frozen_r.keys()) | set(frozen_u.keys())
            for pair in sorted(all_pairs):
                r_val = frozen_r.get(pair, 0)
                u_val = frozen_u.get(pair, 0)
                if not (0 <= u_val <= r_val):
                    raise ValueError(
                        f"MoE routing invariant 0 <= U_ij <= R_ij violated at {pair!r}: U={u_val}, R={r_val}"
                    )

        if self.tokens_per_expert_ne is not None:
            norm_ne = tuple(self.tokens_per_expert_ne)
            if not all(_is_nonneg_int(x) for x in norm_ne):
                raise ValueError(
                    f"tokens_per_expert_ne must contain non-negative ints, got {norm_ne!r}"
                )
            object.__setattr__(self, "tokens_per_expert_ne", norm_ne)

        if kind in ("moe_dispatch", "moe_combine"):
            has_moe_matrix = (
                frozen_r is not None or frozen_u is not None or self.p2p_matrix_bytes is not None
            )
            if (frozen_r is not None or frozen_u is not None) and self.token_bytes <= 0:
                any_pos = any(v > 0 for v in (frozen_r or {}).values()) or any(
                    v > 0 for v in (frozen_u or {}).values()
                )
                if any_pos:
                    raise ValueError(
                        f"{kind} with positive routing counts requires token_bytes > 0, got {self.token_bytes}"
                    )
            if not has_moe_matrix and self.payload_bytes_per_rank == 0:
                raise ValueError(
                    f"{kind} requires raw_assignment_matrix_R, dedup_routing_matrix_U, p2p_matrix_bytes, or payload_bytes_per_rank"
                )

    @property
    def num_ranks(self) -> int:
        return len(self.ranks)

    @property
    def effective_payload_bytes(self) -> int:
        """Return canonical collective buffer size `P` in bytes."""
        if self.collective_kind == "allgather" and self.total_payload_bytes is not None:
            if self.payload_bytes_per_rank in (0, self.total_payload_bytes):
                return int(self.total_payload_bytes)
            if self.total_payload_bytes == self.num_ranks * self.payload_bytes_per_rank:
                return int(self.total_payload_bytes)
        if self.total_payload_bytes is not None and self.payload_bytes_per_rank == 0:
            return int(self.total_payload_bytes)
        return int(self.payload_bytes_per_rank)

    def resolve_point_to_point_matrix(
        self,
        *,
        dedup: Optional[bool] = None,
    ) -> Tuple[Dict[Tuple[int, int], int], Dict[int, int], bool]:
        """Resolve `(remote_matrix_bytes, local_bytes_by_rank, dedup_applied)` for P2P/AllToAll/MoE."""
        local_by_rank: Dict[int, int] = {r: 0 for r in self.ranks}
        remote_mat: Dict[Tuple[int, int], int] = {}
        dedup_applied = False

        if self.collective_kind in ("moe_dispatch", "moe_combine"):
            want_dedup = self.use_dedup_routing if dedup is None else bool(dedup)
            if want_dedup and self.dedup_routing_matrix_U is not None:
                active_counts = self.dedup_routing_matrix_U
                dedup_applied = True
            elif self.raw_assignment_matrix_R is not None:
                active_counts = self.raw_assignment_matrix_R
                dedup_applied = False
            elif self.dedup_routing_matrix_U is not None:
                active_counts = self.dedup_routing_matrix_U
                dedup_applied = True
            else:
                active_counts = None

            if self.raw_assignment_matrix_R is not None:
                for r in self.ranks:
                    local_by_rank[r] = int(self.raw_assignment_matrix_R.get((r, r), 0)) * self.token_bytes
            elif active_counts is not None:
                for r in self.ranks:
                    local_by_rank[r] = int(active_counts.get((r, r), 0)) * self.token_bytes

            if active_counts is not None:
                for (s_rk, d_rk), cnt in active_counts.items():
                    if s_rk != d_rk and cnt > 0:
                        remote_mat[(s_rk, d_rk)] = int(cnt) * self.token_bytes
                return remote_mat, local_by_rank, dedup_applied

            if self.p2p_matrix_bytes is not None:
                for (s_rk, d_rk), bval in self.p2p_matrix_bytes.items():
                    if s_rk == d_rk:
                        local_by_rank[s_rk] += int(bval)
                    elif bval > 0:
                        remote_mat[(s_rk, d_rk)] = int(bval)
                return remote_mat, local_by_rank, False

            # Uniform fallback when only payload_bytes_per_rank is specified
            slices = _partition_bytes(self.effective_payload_bytes, self.num_ranks)
            for s_rk in self.ranks:
                for d_idx, d_rk in enumerate(self.ranks):
                    if s_rk == d_rk:
                        local_by_rank[s_rk] = slices[d_idx]
                    elif slices[d_idx] > 0:
                        remote_mat[(s_rk, d_rk)] = slices[d_idx]
            return remote_mat, local_by_rank, False

        if self.p2p_matrix_bytes is not None:
            for (s_rk, d_rk), bval in self.p2p_matrix_bytes.items():
                if s_rk == d_rk:
                    local_by_rank[s_rk] += int(bval)
                elif bval > 0:
                    remote_mat[(s_rk, d_rk)] = int(bval)
            return remote_mat, local_by_rank, False

        if self.collective_kind == "p2p":
            p_bytes = self.effective_payload_bytes
            if p_bytes > 0:
                remote_mat[(self.ranks[0], self.ranks[1])] = p_bytes
            return remote_mat, local_by_rank, False

        if self.collective_kind == "alltoall":
            slices = _partition_bytes(self.effective_payload_bytes, self.num_ranks)
            for s_rk in self.ranks:
                for d_idx, d_rk in enumerate(self.ranks):
                    if s_rk == d_rk:
                        local_by_rank[s_rk] = slices[d_idx]
                    elif slices[d_idx] > 0:
                        remote_mat[(s_rk, d_rk)] = slices[d_idx]
            return remote_mat, local_by_rank, False

        raise ValueError(f"resolve_point_to_point_matrix not applicable to {self.collective_kind!r}")

    def as_moe_combine(self, *, token_bytes: Optional[int] = None) -> "SemanticTraffic":
        """Construct paired `moe_combine` traffic by transposing `(origin -> expert)` matrices."""
        if self.collective_kind != "moe_dispatch":
            raise ValueError("as_moe_combine() requires a 'moe_dispatch' SemanticTraffic instance")
        rev_r = (
            {(dst, src): cnt for (src, dst), cnt in self.raw_assignment_matrix_R.items()}
            if self.raw_assignment_matrix_R is not None
            else None
        )
        rev_u = (
            {(dst, src): cnt for (src, dst), cnt in self.dedup_routing_matrix_U.items()}
            if self.dedup_routing_matrix_U is not None
            else None
        )
        rev_p2p = (
            {(dst, src): bval for (src, dst), bval in self.p2p_matrix_bytes.items()}
            if self.p2p_matrix_bytes is not None
            else None
        )
        return SemanticTraffic(
            collective_kind="moe_combine",
            ranks=self.ranks,
            payload_bytes_per_rank=self.payload_bytes_per_rank,
            dtype=self.dtype,
            p2p_matrix_bytes=rev_p2p,
            raw_assignment_matrix_R=rev_r,
            dedup_routing_matrix_U=rev_u,
            tokens_per_expert_ne=self.tokens_per_expert_ne,
            token_bytes=self.token_bytes if token_bytes is None else int(token_bytes),
            use_dedup_routing=self.use_dedup_routing,
        )


@dataclass(frozen=True)
class DirectedTransfer:
    """Single directed remote transfer inside a synchronous communication round (`src != dst`)."""

    src: int
    dst: int
    bytes_sent: int
    tag: str = ""

    def __post_init__(self) -> None:
        if not _is_nonneg_int(self.src):
            raise ValueError(f"DirectedTransfer.src must be a non-negative int, got {self.src!r}")
        if not _is_nonneg_int(self.dst):
            raise ValueError(f"DirectedTransfer.dst must be a non-negative int, got {self.dst!r}")
        if self.src == self.dst:
            raise ValueError(
                f"Layer B self-transfer forbidden (M_ii^(s) == 0 invariant violated): src == dst == {self.src}"
            )
        if not _is_nonneg_int(self.bytes_sent):
            raise ValueError(
                f"DirectedTransfer.bytes_sent must be a non-negative int, got {self.bytes_sent!r}"
            )


@dataclass(frozen=True)
class CommunicationRound:
    """Concurrent set of directed remote transfers executing within one collective step."""

    messages: Tuple[DirectedTransfer, ...]
    round_index: int = 0
    stage_label: str = ""

    def __post_init__(self) -> None:
        msgs = tuple(self.messages)
        if not all(isinstance(m, DirectedTransfer) for m in msgs):
            raise TypeError("CommunicationRound.messages must contain DirectedTransfer instances")
        if not _is_nonneg_int(self.round_index):
            raise ValueError(f"CommunicationRound.round_index must be >= 0, got {self.round_index!r}")
        # Coalesce duplicate (src, dst) pairs within the same round if present so M_ij^(s) is well-defined
        object.__setattr__(self, "messages", msgs)

    @property
    def active_messages(self) -> Tuple[DirectedTransfer, ...]:
        return tuple(m for m in self.messages if m.bytes_sent > 0)

    @property
    def total_bytes(self) -> int:
        return sum(m.bytes_sent for m in self.messages)

    def aggregated_pair_bytes(self) -> Dict[Tuple[int, int], int]:
        agg: Dict[Tuple[int, int], int] = {}
        for m in self.messages:
            if m.bytes_sent > 0:
                key = (m.src, m.dst)
                agg[key] = agg.get(key, 0) + m.bytes_sent
        return agg

    def tx_bytes_by_rank(self, ranks: Optional[Sequence[int]] = None) -> Dict[int, int]:
        out: Dict[int, int] = {int(r): 0 for r in (ranks or ())}
        for m in self.messages:
            out[m.src] = out.get(m.src, 0) + m.bytes_sent
        return out

    def rx_bytes_by_rank(self, ranks: Optional[Sequence[int]] = None) -> Dict[int, int]:
        out: Dict[int, int] = {int(r): 0 for r in (ranks or ())}
        for m in self.messages:
            out[m.dst] = out.get(m.dst, 0) + m.bytes_sent
        return out

    def fanout_by_rank(self) -> Dict[int, int]:
        peers: Dict[int, Set[int]] = {}
        for m in self.messages:
            if m.bytes_sent > 0:
                peers.setdefault(m.src, set()).add(m.dst)
        return {rk: len(dsts) for rk, dsts in peers.items()}

    def fanin_by_rank(self) -> Dict[int, int]:
        peers: Dict[int, Set[int]] = {}
        for m in self.messages:
            if m.bytes_sent > 0:
                peers.setdefault(m.dst, set()).add(m.src)
        return {rk: len(srcs) for rk, srcs in peers.items()}


@dataclass(frozen=True)
class AlgorithmicTransferPlan:
    """Layer B: explicit multi-round directed message schedule for a distributed collective."""

    plan_id: str
    algorithm_family: str
    collective_kind: str
    ranks: Tuple[int, ...]
    rounds: Tuple[CommunicationRound, ...]
    transport_mode: str = "dma"
    semantic: Optional[SemanticTraffic] = None
    local_semantic_bytes_by_rank: Mapping[int, int] = field(default_factory=dict)
    dedup_applied: bool = False
    pipeline_chunks: int = 1
    hierarchy_groups: Tuple[Tuple[int, ...], ...] = ()
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.plan_id or not isinstance(self.plan_id, str):
            raise ValueError("AlgorithmicTransferPlan.plan_id must be a non-empty string")
        if self.algorithm_family not in SUPPORTED_ALGORITHM_FAMILIES:
            raise ValueError(
                f"Unsupported algorithm_family {self.algorithm_family!r}; expected one of {SUPPORTED_ALGORITHM_FAMILIES}"
            )
        kind = str(self.collective_kind).strip().lower()
        if kind not in SUPPORTED_COLLECTIVE_KINDS:
            raise ValueError(f"Unsupported collective_kind {self.collective_kind!r}")
        object.__setattr__(self, "collective_kind", kind)

        norm_ranks = tuple(int(r) for r in self.ranks)
        if len(norm_ranks) < 2 or len(set(norm_ranks)) != len(norm_ranks):
            raise ValueError(f"Invalid plan ranks: {norm_ranks!r}")
        object.__setattr__(self, "ranks", norm_ranks)
        rank_set = set(norm_ranks)

        norm_rounds = tuple(self.rounds)
        if not all(isinstance(rd, CommunicationRound) for rd in norm_rounds):
            raise TypeError("AlgorithmicTransferPlan.rounds must contain CommunicationRound instances")
        for rd in norm_rounds:
            for m in rd.messages:
                if m.src not in rank_set or m.dst not in rank_set:
                    raise ValueError(
                        f"Transfer ({m.src} -> {m.dst}) in plan {self.plan_id!r} references rank outside {norm_ranks!r}"
                    )
        object.__setattr__(self, "rounds", norm_rounds)

        _ = _classify_transport_family(self.transport_mode)
        loc_map = {int(r): int(self.local_semantic_bytes_by_rank.get(r, 0)) for r in norm_ranks}
        if any(v < 0 for v in loc_map.values()):
            raise ValueError("local_semantic_bytes_by_rank values must be >= 0")
        object.__setattr__(self, "local_semantic_bytes_by_rank", MappingProxyType(loc_map))
        if not _is_nonneg_int(self.pipeline_chunks) or self.pipeline_chunks < 1:
            raise ValueError(f"pipeline_chunks must be >= 1, got {self.pipeline_chunks!r}")
        norm_groups = tuple(tuple(int(x) for x in g) for g in self.hierarchy_groups)
        object.__setattr__(self, "hierarchy_groups", norm_groups)

    @property
    def num_rounds(self) -> int:
        return len(self.rounds)

    @property
    def transport_family(self) -> str:
        return _classify_transport_family(self.transport_mode)

    @property
    def tx_bytes_by_rank(self) -> Dict[int, int]:
        totals: Dict[int, int] = {r: 0 for r in self.ranks}
        for rd in self.rounds:
            for m in rd.messages:
                totals[m.src] += m.bytes_sent
        return totals

    @property
    def rx_bytes_by_rank(self) -> Dict[int, int]:
        totals: Dict[int, int] = {r: 0 for r in self.ranks}
        for rd in self.rounds:
            for m in rd.messages:
                totals[m.dst] += m.bytes_sent
        return totals

    @property
    def total_tx_bytes(self) -> int:
        return sum(self.tx_bytes_by_rank.values())

    @property
    def total_rx_bytes(self) -> int:
        return sum(self.rx_bytes_by_rank.values())

    @property
    def total_local_semantic_bytes(self) -> int:
        return sum(self.local_semantic_bytes_by_rank.values())

    def verify_layer_b_conservation(
        self,
        semantic: Optional[SemanticTraffic] = None,
    ) -> Dict[str, Any]:
        """Audit global and collective-specific Layer A <-> Layer B byte conservation invariants."""
        return verify_layer_b_conservation(self, semantic=semantic)


def verify_layer_b_conservation(
    plan: AlgorithmicTransferPlan,
    semantic: Optional[SemanticTraffic] = None,
) -> Dict[str, Any]:
    """Strictly verify `M_ii == 0`, `sum B_TX == sum B_RX`, and semantic collective conservation."""
    if not isinstance(plan, AlgorithmicTransferPlan):
        raise TypeError("plan must be an AlgorithmicTransferPlan")
    sem = semantic if semantic is not None else plan.semantic

    rank_set = set(plan.ranks)
    for s_idx, rd in enumerate(plan.rounds):
        rd_tx = 0
        rd_rx = 0
        for m in rd.messages:
            if m.src == m.dst:
                raise AssertionError(f"Round {s_idx} violates M_ii == 0 at rank {m.src}")
            if m.bytes_sent < 0:
                raise AssertionError(f"Round {s_idx} has negative bytes_sent={m.bytes_sent}")
            if m.src not in rank_set or m.dst not in rank_set:
                raise AssertionError(f"Round {s_idx} message ({m.src}->{m.dst}) outside plan ranks")
            rd_tx += m.bytes_sent
            rd_rx += m.bytes_sent
        if rd_tx != rd_rx:
            raise AssertionError(f"Round {s_idx} TX ({rd_tx}) != RX ({rd_rx})")

    tx_by_rank = plan.tx_bytes_by_rank
    rx_by_rank = plan.rx_bytes_by_rank
    tot_tx = sum(tx_by_rank.values())
    tot_rx = sum(rx_by_rank.values())
    if tot_tx != tot_rx:
        raise AssertionError(f"Global conservation violated: sum(B_TX)={tot_tx} != sum(B_RX)={tot_rx}")

    checks_passed: List[str] = ["no_self_transfers_M_ii_zero", "global_tx_equals_rx"]

    if sem is not None:
        if tuple(sem.ranks) != tuple(plan.ranks):
            raise AssertionError(f"Plan ranks {plan.ranks} != semantic ranks {sem.ranks}")
        if sem.collective_kind != plan.collective_kind:
            raise AssertionError(
                f"Plan collective_kind {plan.collective_kind!r} != semantic {sem.collective_kind!r}"
            )
        n_ranks = sem.num_ranks
        p_bytes = sem.effective_payload_bytes
        shards = _partition_bytes(p_bytes, n_ranks)

        if sem.collective_kind in ("p2p", "alltoall"):
            req_mat, exp_local, _ = sem.resolve_point_to_point_matrix()
            for r in sem.ranks:
                exp_tx = sum(b for (s_rk, d_rk), b in req_mat.items() if s_rk == r and d_rk != r)
                exp_rx = sum(b for (s_rk, d_rk), b in req_mat.items() if d_rk == r and s_rk != r)
                if tx_by_rank[r] != exp_tx:
                    raise AssertionError(
                        f"{sem.collective_kind} rank {r} B_TX={tx_by_rank[r]} != requested {exp_tx}"
                    )
                if rx_by_rank[r] != exp_rx:
                    raise AssertionError(
                        f"{sem.collective_kind} rank {r} B_RX={rx_by_rank[r]} != requested {exp_rx}"
                    )
            checks_passed.append(f"{sem.collective_kind}_exact_tx_rx_conservation")
            _ = exp_local

        elif sem.collective_kind in ("moe_dispatch", "moe_combine"):
            req_mat, exp_local, _ = sem.resolve_point_to_point_matrix(dedup=plan.dedup_applied)
            for r in sem.ranks:
                exp_tx = sum(b for (s_rk, d_rk), b in req_mat.items() if s_rk == r and d_rk != r)
                exp_rx = sum(b for (s_rk, d_rk), b in req_mat.items() if d_rk == r and s_rk != r)
                if tx_by_rank[r] != exp_tx:
                    raise AssertionError(
                        f"{sem.collective_kind} rank {r} B_TX={tx_by_rank[r]} != expected {exp_tx}"
                    )
                if rx_by_rank[r] != exp_rx:
                    raise AssertionError(
                        f"{sem.collective_kind} rank {r} B_RX={rx_by_rank[r]} != expected {exp_rx}"
                    )
                actual_local = int(plan.local_semantic_bytes_by_rank.get(r, 0))
                if actual_local != exp_local[r]:
                    raise AssertionError(
                        f"{sem.collective_kind} rank {r} local_bytes={actual_local} != R_ii*token_bytes ({exp_local[r]})"
                    )
            checks_passed.append(f"{sem.collective_kind}_remote_and_local_conservation")

        elif sem.collective_kind == "broadcast":
            assert sem.root_rank is not None
            min_net_bytes = (n_ranks - 1) * p_bytes
            if tot_tx < min_net_bytes:
                raise AssertionError(
                    f"broadcast total network bytes {tot_tx} < (N-1)*P ({min_net_bytes})"
                )
            if tx_by_rank[sem.root_rank] < p_bytes:
                raise AssertionError(
                    f"broadcast root {sem.root_rank} B_TX={tx_by_rank[sem.root_rank]} < P ({p_bytes})"
                )
            for r in sem.ranks:
                if r != sem.root_rank and rx_by_rank[r] < p_bytes:
                    raise AssertionError(
                        f"broadcast non-root rank {r} B_RX={rx_by_rank[r]} < P ({p_bytes})"
                    )
            checks_passed.append("broadcast_payload_conservation")

        elif sem.collective_kind == "reduce":
            assert sem.root_rank is not None
            min_net_bytes = (n_ranks - 1) * p_bytes
            if tot_tx < min_net_bytes:
                raise AssertionError(
                    f"reduce total network bytes {tot_tx} < (N-1)*P ({min_net_bytes})"
                )
            if rx_by_rank[sem.root_rank] < p_bytes:
                raise AssertionError(
                    f"reduce root {sem.root_rank} B_RX={rx_by_rank[sem.root_rank]} < P ({p_bytes})"
                )
            for r in sem.ranks:
                if r != sem.root_rank and tx_by_rank[r] < p_bytes:
                    raise AssertionError(
                        f"reduce non-root rank {r} B_TX={tx_by_rank[r]} < P ({p_bytes})"
                    )
            checks_passed.append("reduce_payload_conservation")

        elif sem.collective_kind == "allgather":
            for idx, r in enumerate(sem.ranks):
                expected_rx = p_bytes - shards[idx]
                if plan.algorithm_family in ("ring", "direct_mesh"):
                    if rx_by_rank[r] != expected_rx:
                        raise AssertionError(
                            f"allgather ({plan.algorithm_family}) rank {r} B_RX={rx_by_rank[r]} != {expected_rx}"
                        )
                else:
                    if rx_by_rank[r] < expected_rx:
                        raise AssertionError(
                            f"allgather rank {r} B_RX={rx_by_rank[r]} < {expected_rx}"
                        )
            checks_passed.append("allgather_chunk_conservation")

        elif sem.collective_kind == "reducescatter":
            for idx, r in enumerate(sem.ranks):
                expected_tx = p_bytes - shards[idx]
                if plan.algorithm_family in ("ring", "direct_mesh"):
                    if tx_by_rank[r] != expected_tx:
                        raise AssertionError(
                            f"reducescatter ({plan.algorithm_family}) rank {r} B_TX={tx_by_rank[r]} != {expected_tx}"
                        )
                else:
                    if tx_by_rank[r] < expected_tx:
                        raise AssertionError(
                            f"reducescatter rank {r} B_TX={tx_by_rank[r]} < {expected_tx}"
                        )
            checks_passed.append("reducescatter_chunk_conservation")

        elif sem.collective_kind == "allreduce":
            if plan.algorithm_family in ("ring", "scatter_allgather", "direct_mesh"):
                expected_cluster = 2 * (n_ranks - 1) * p_bytes
                if tot_tx != expected_cluster or tot_rx != expected_cluster:
                    raise AssertionError(
                        f"allreduce ({plan.algorithm_family}) cluster TX/RX=({tot_tx}, {tot_rx}) != {expected_cluster}"
                    )
                rem_tol = 0 if (p_bytes % n_ranks == 0) else n_ranks
                for idx, r in enumerate(sem.ranks):
                    expected_vol = 2 * (p_bytes - shards[idx])
                    if abs(tx_by_rank[r] - expected_vol) > rem_tol or abs(rx_by_rank[r] - expected_vol) > rem_tol:
                        raise AssertionError(
                            f"allreduce ({plan.algorithm_family}) rank {r} TX/RX=({tx_by_rank[r]}, {rx_by_rank[r]}) != {expected_vol} (tol={rem_tol})"
                        )
            else:
                min_cluster = 2 * (n_ranks - 1) * p_bytes
                if tot_tx < min_cluster:
                    raise AssertionError(
                        f"allreduce ({plan.algorithm_family}) cluster bytes {tot_tx} < 2*(N-1)*P ({min_cluster})"
                    )
                for r in sem.ranks:
                    if p_bytes > 0 and (tx_by_rank[r] < p_bytes or rx_by_rank[r] < p_bytes):
                        raise AssertionError(
                            f"allreduce ({plan.algorithm_family}) rank {r} TX/RX=({tx_by_rank[r]}, {rx_by_rank[r]}) < P ({p_bytes})"
                        )
            checks_passed.append("allreduce_payload_conservation")

    return {
        "valid": True,
        "total_tx_bytes": tot_tx,
        "total_rx_bytes": tot_rx,
        "total_local_semantic_bytes": plan.total_local_semantic_bytes,
        "tx_bytes_by_rank": tx_by_rank,
        "rx_bytes_by_rank": rx_by_rank,
        "checks_passed": tuple(checks_passed),
    }


# ============================================================================
# 2. Constructive Collective Algorithm Families (Section 7.2)
# ============================================================================


def _build_supported_link_map(fabric: FabricProfile) -> Dict[Tuple[str, str], DirectedLink]:
    out: Dict[Tuple[str, str], DirectedLink] = {}
    for dl in fabric.directed_links:
        if dl.support == "supported" and dl.status not in ("unknown", "invalid"):
            out[(dl.source, dl.destination)] = dl
    return out


def _domain_link_membership(
    fabric: FabricProfile,
) -> Dict[str, Dict[str, float]]:
    """Return `domain_id -> {link_id: incidence_weight}` combining `cd.member_links` and `dl.domain_ids`."""
    by_dom: Dict[str, Dict[str, float]] = {cd.domain_id: {} for cd in fabric.contention_domains}
    cd_map = {cd.domain_id: cd for cd in fabric.contention_domains}
    for cd in fabric.contention_domains:
        for lid in cd.member_links:
            w = float(cd.incidence_weights.get(lid, 1.0))
            by_dom[cd.domain_id][lid] = w
    for dl in fabric.directed_links:
        for dom_id in dl.domain_ids:
            cd_obj = cd_map.get(dom_id)
            w = float(cd_obj.incidence_weights.get(dl.link_id, 1.0)) if cd_obj is not None else 1.0
            by_dom.setdefault(dom_id, {}).setdefault(dl.link_id, w)
    return by_dom


def _connected_components(
    nodes: Sequence[int],
    undirected_edges: Iterable[Tuple[int, int]],
) -> Tuple[Tuple[int, ...], ...]:
    node_set = set(nodes)
    adj: Dict[int, Set[int]] = {n: set() for n in nodes}
    for u, v in undirected_edges:
        if u in node_set and v in node_set and u != v:
            adj[u].add(v)
            adj[v].add(u)
    visited: Set[int] = set()
    comps: List[Tuple[int, ...]] = []
    for start in nodes:
        if start in visited:
            continue
        stack = [start]
        comp: Set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp.add(cur)
            stack.extend(adj[cur] - visited)
        comps.append(tuple(r for r in nodes if r in comp))
    return tuple(comps)


def discover_locality_groups(
    ranks: Sequence[int],
    fabric: FabricProfile,
) -> Tuple[Tuple[int, ...], ...]:
    """Automatically partition `ranks` into physical locality groups purely from `FabricProfile` topology."""
    norm_ranks = tuple(int(r) for r in ranks)
    if len(norm_ranks) <= 2:
        return (norm_ranks,)

    n_ep = len(fabric.endpoints)
    for r in norm_ranks:
        if r < 0 or r >= n_ep:
            raise ValueError(f"Rank {r} out of range for FabricProfile with {n_ep} endpoints")

    ep_to_rank = {fabric.endpoints[r]: r for r in norm_ranks}
    link_map = _build_supported_link_map(fabric)
    dom_members = _domain_link_membership(fabric)

    active_links: List[DirectedLink] = [
        dl
        for (s_ep, d_ep), dl in link_map.items()
        if s_ep in ep_to_rank and d_ep in ep_to_rank and s_ep != d_ep
    ]
    all_active_lids = {dl.link_id for dl in active_links}

    # 1. Cut-bridge or local-island ContentionDomain detection
    for cd in fabric.contention_domains:
        if cd.kind in ("endpoint_egress", "endpoint_ingress"):
            continue
        member_lids = set(dom_members.get(cd.domain_id, {}).keys()) & all_active_lids
        if not member_lids or member_lids == all_active_lids:
            continue

        # 1a. Check if `cd` is an inter-group cut/bridge domain (complement splits ranks into 2..N-1 islands)
        non_cut_edges = [
            (ep_to_rank[dl.source], ep_to_rank[dl.destination])
            for dl in active_links
            if dl.link_id not in member_lids
        ]
        comps_complement = _connected_components(norm_ranks, non_cut_edges)
        if 2 <= len(comps_complement) < len(norm_ranks) and all(len(c) >= 1 for c in comps_complement):
            if any(len(c) >= 2 for c in comps_complement):
                return comps_complement

        # 1b. Check if `cd` is an intra-group local switch/island domain
        in_dom_edges = [
            (ep_to_rank[dl.source], ep_to_rank[dl.destination])
            for dl in active_links
            if dl.link_id in member_lids
        ]
        comps_inside = _connected_components(norm_ranks, in_dom_edges)
        if 2 <= len(comps_inside) < len(norm_ranks) and any(len(c) >= 2 for c in comps_inside):
            return comps_inside

    # 2. Link sustained bandwidth / latency tier clustering
    bws = [float(dl.sustained_GBps) for dl in active_links if _is_pos_finite(dl.sustained_GBps)]
    if bws and max(bws) > min(bws) * 1.10:
        thresh_bw = 0.5 * (max(bws) + min(bws))
        fast_edges = [
            (ep_to_rank[dl.source], ep_to_rank[dl.destination])
            for dl in active_links
            if _is_pos_finite(dl.sustained_GBps) and float(dl.sustained_GBps) >= thresh_bw
        ]
        comps_bw = _connected_components(norm_ranks, fast_edges)
        if 2 <= len(comps_bw) < len(norm_ranks) and any(len(c) >= 2 for c in comps_bw):
            return comps_bw

    alphas = [float(dl.alpha_us) for dl in active_links if _is_pos_finite(dl.alpha_us)]
    if alphas and max(alphas) > min(alphas) * 1.25:
        thresh_alpha = 0.5 * (max(alphas) + min(alphas))
        low_lat_edges = [
            (ep_to_rank[dl.source], ep_to_rank[dl.destination])
            for dl in active_links
            if _is_pos_finite(dl.alpha_us) and float(dl.alpha_us) <= thresh_alpha
        ]
        comps_lat = _connected_components(norm_ranks, low_lat_edges)
        if 2 <= len(comps_lat) < len(norm_ranks) and any(len(c) >= 2 for c in comps_lat):
            return comps_lat

    # 3. Homogeneous mesh fallback: balanced 2-way split when N >= 4
    if len(norm_ranks) >= 4:
        mid = len(norm_ranks) // 2
        return (norm_ranks[:mid], norm_ranks[mid:])
    return (norm_ranks,)


def build_ring_plan(
    semantic: SemanticTraffic,
    *,
    transport_mode: str = "dma",
    pipeline_chunks: int = 1,
    ring_order: Optional[Sequence[int]] = None,
) -> AlgorithmicTransferPlan:
    """Build constructive Ring transfer plan for AllReduce, ReduceScatter, AllGather, Broadcast, or Reduce."""
    if not isinstance(semantic, SemanticTraffic):
        raise TypeError("semantic must be a SemanticTraffic")
    if pipeline_chunks < 1:
        raise ValueError(f"pipeline_chunks must be >= 1, got {pipeline_chunks}")
    _ = _classify_transport_family(transport_mode)

    kind = semantic.collective_kind
    if kind not in ("allreduce", "reducescatter", "allgather", "broadcast", "reduce"):
        raise ValueError(f"build_ring_plan does not support collective_kind={kind!r}")

    if ring_order is not None:
        order = tuple(int(r) for r in ring_order)
        if set(order) != set(semantic.ranks) or len(order) != semantic.num_ranks:
            raise ValueError(f"ring_order {order!r} must be a permutation of {semantic.ranks!r}")
    else:
        order = semantic.ranks

    n = len(order)
    p_bytes = semantic.effective_payload_bytes
    rank_pos = {r: idx for idx, r in enumerate(semantic.ranks)}
    shards_by_sem_pos = _partition_bytes(p_bytes, n)
    # Map shard index k in `order` to exact shard size of `order[k]`
    order_shards = tuple(shards_by_sem_pos[rank_pos[r]] for r in order)

    rounds: List[CommunicationRound] = []

    if kind == "reducescatter":
        for step in range(n - 1):
            msgs: List[DirectedTransfer] = []
            for i in range(n):
                shard_idx = (i - 1 - step) % n
                b = order_shards[shard_idx]
                if b > 0:
                    msgs.append(
                        DirectedTransfer(order[i], order[(i + 1) % n], b, tag=f"rs_step{step}_s{shard_idx}")
                    )
            rounds.append(CommunicationRound(tuple(msgs), round_index=len(rounds), stage_label=f"rs_{step}"))

    elif kind == "allgather":
        for step in range(n - 1):
            msgs = []
            for i in range(n):
                shard_idx = (i - step) % n
                b = order_shards[shard_idx]
                if b > 0:
                    msgs.append(
                        DirectedTransfer(order[i], order[(i + 1) % n], b, tag=f"ag_step{step}_s{shard_idx}")
                    )
            rounds.append(CommunicationRound(tuple(msgs), round_index=len(rounds), stage_label=f"ag_{step}"))

    elif kind == "allreduce":
        # Phase 1: ReduceScatter (N - 1 steps), where `order[i]` ends holding reduced shard `i`
        for step in range(n - 1):
            msgs = []
            for i in range(n):
                shard_idx = (i - 1 - step) % n
                b = order_shards[shard_idx]
                if b > 0:
                    msgs.append(
                        DirectedTransfer(order[i], order[(i + 1) % n], b, tag=f"ar_rs_step{step}_s{shard_idx}")
                    )
            rounds.append(CommunicationRound(tuple(msgs), round_index=len(rounds), stage_label=f"rs_{step}"))
        # Phase 2: AllGather (N - 1 steps)
        for step in range(n - 1):
            msgs = []
            for i in range(n):
                shard_idx = (i - step) % n
                b = order_shards[shard_idx]
                if b > 0:
                    msgs.append(
                        DirectedTransfer(order[i], order[(i + 1) % n], b, tag=f"ar_ag_step{step}_s{shard_idx}")
                    )
            rounds.append(CommunicationRound(tuple(msgs), round_index=len(rounds), stage_label=f"ag_{step}"))

    elif kind == "broadcast":
        assert semantic.root_rank is not None
        root_idx = order.index(semantic.root_rank)
        chain = order[root_idx:] + order[:root_idx]
        pipe_slices = _partition_bytes(p_bytes, pipeline_chunks)
        active_slices = [b for b in pipe_slices if b > 0]
        if not active_slices:
            rounds.append(CommunicationRound((), round_index=0, stage_label="bcast_empty"))
        else:
            k_ch = len(active_slices)
            total_steps = (n - 1) + (k_ch - 1)
            for t in range(total_steps):
                msgs = []
                for hop in range(n - 1):
                    c_idx = t - hop
                    if 0 <= c_idx < k_ch:
                        msgs.append(
                            DirectedTransfer(
                                chain[hop],
                                chain[hop + 1],
                                active_slices[c_idx],
                                tag=f"bcast_chunk{c_idx}_hop{hop}",
                            )
                        )
                rounds.append(
                    CommunicationRound(tuple(msgs), round_index=len(rounds), stage_label=f"bcast_pipe_{t}")
                )

    elif kind == "reduce":
        assert semantic.root_rank is not None
        root_idx = order.index(semantic.root_rank)
        # Reverse chain ending at `root_rank`
        chain_fwd = order[root_idx:] + order[:root_idx]
        rev_chain = tuple(reversed(chain_fwd))
        pipe_slices = _partition_bytes(p_bytes, pipeline_chunks)
        active_slices = [b for b in pipe_slices if b > 0]
        if not active_slices:
            rounds.append(CommunicationRound((), round_index=0, stage_label="reduce_empty"))
        else:
            k_ch = len(active_slices)
            total_steps = (n - 1) + (k_ch - 1)
            for t in range(total_steps):
                msgs = []
                for hop in range(n - 1):
                    c_idx = t - hop
                    if 0 <= c_idx < k_ch:
                        msgs.append(
                            DirectedTransfer(
                                rev_chain[hop],
                                rev_chain[hop + 1],
                                active_slices[c_idx],
                                tag=f"reduce_chunk{c_idx}_hop{hop}",
                            )
                        )
                rounds.append(
                    CommunicationRound(tuple(msgs), round_index=len(rounds), stage_label=f"reduce_pipe_{t}")
                )

    pid = f"ring_{kind}_n{n}_p{pipeline_chunks}_{transport_mode}"
    plan = AlgorithmicTransferPlan(
        plan_id=pid,
        algorithm_family="ring",
        collective_kind=kind,
        ranks=semantic.ranks,
        rounds=tuple(rounds),
        transport_mode=transport_mode,
        semantic=semantic,
        pipeline_chunks=pipeline_chunks,
    )
    plan.verify_layer_b_conservation(semantic)
    return plan


def build_binomial_tree_plan(
    semantic: SemanticTraffic,
    *,
    transport_mode: str = "dma",
) -> AlgorithmicTransferPlan:
    """Build `ceil(log2 N)`-round Binomial Tree plan for Broadcast, Reduce, or small-message AllReduce."""
    if not isinstance(semantic, SemanticTraffic):
        raise TypeError("semantic must be a SemanticTraffic")
    _ = _classify_transport_family(transport_mode)

    kind = semantic.collective_kind
    if kind not in ("broadcast", "reduce", "allreduce"):
        raise ValueError(f"build_binomial_tree_plan does not support collective_kind={kind!r}")

    root = semantic.root_rank if semantic.root_rank is not None else semantic.ranks[0]
    ordered = (root,) + tuple(r for r in semantic.ranks if r != root)
    n = len(ordered)
    p_bytes = semantic.effective_payload_bytes
    depth = max(1, math.ceil(math.log2(n)))

    def _bcast_rounds(start_idx: int, prefix: str) -> List[CommunicationRound]:
        out: List[CommunicationRound] = []
        for s in range(depth):
            stride = 1 << s
            msgs: List[DirectedTransfer] = []
            if p_bytes > 0:
                for idx in range(stride):
                    dst_idx = idx + stride
                    if dst_idx < n:
                        msgs.append(
                            DirectedTransfer(
                                ordered[idx],
                                ordered[dst_idx],
                                p_bytes,
                                tag=f"{prefix}_s{s}",
                            )
                        )
            out.append(
                CommunicationRound(tuple(msgs), round_index=start_idx + len(out), stage_label=f"{prefix}_{s}")
            )
        return out

    def _reduce_rounds(start_idx: int, prefix: str) -> List[CommunicationRound]:
        out: List[CommunicationRound] = []
        for step_num, s in enumerate(range(depth - 1, -1, -1)):
            stride = 1 << s
            msgs: List[DirectedTransfer] = []
            if p_bytes > 0:
                for idx in range(stride):
                    src_idx = idx + stride
                    if src_idx < n:
                        msgs.append(
                            DirectedTransfer(
                                ordered[src_idx],
                                ordered[idx],
                                p_bytes,
                                tag=f"{prefix}_s{s}",
                            )
                        )
            out.append(
                CommunicationRound(
                    tuple(msgs), round_index=start_idx + len(out), stage_label=f"{prefix}_{step_num}"
                )
            )
        return out

    if kind == "broadcast":
        rounds = _bcast_rounds(0, "binom_bcast")
    elif kind == "reduce":
        rounds = _reduce_rounds(0, "binom_reduce")
    else:
        r_red = _reduce_rounds(0, "binom_ar_reduce")
        r_bc = _bcast_rounds(len(r_red), "binom_ar_bcast")
        rounds = r_red + r_bc

    plan = AlgorithmicTransferPlan(
        plan_id=f"binomial_tree_{kind}_n{n}_{transport_mode}",
        algorithm_family="binomial_tree",
        collective_kind=kind,
        ranks=semantic.ranks,
        rounds=tuple(rounds),
        transport_mode=transport_mode,
        semantic=semantic,
    )
    plan.verify_layer_b_conservation(semantic)
    return plan


def _build_balanced_bst_template(num_nodes: int) -> Tuple[int, Dict[int, List[int]], Dict[int, int]]:
    """Build balanced midpoint binary tree on slot indices `0 .. num_nodes-1`.

    Returns `(root_slot, children_by_slot, depth_by_slot)`.
    """
    children: Dict[int, List[int]] = {i: [] for i in range(num_nodes)}
    depths: Dict[int, int] = {}

    def _rec(lo: int, hi: int, d: int) -> Optional[int]:
        if lo > hi:
            return None
        mid = (lo + hi) // 2
        depths[mid] = d
        left = _rec(lo, mid - 1, d + 1)
        right = _rec(mid + 1, hi, d + 1)
        if left is not None:
            children[mid].append(left)
        if right is not None:
            children[mid].append(right)
        return mid

    root_slot = _rec(0, num_nodes - 1, 0)
    assert root_slot is not None
    return root_slot, children, depths


def _complementary_slot_permutation(
    num_nodes: int,
    children_by_slot: Mapping[int, Sequence[int]],
) -> Tuple[int, ...]:
    """Construct slot permutation for `tree_B` so every 2-child node of `tree_A` is a leaf of `tree_B`.

    In any binary tree on `M >= 1` vertices, `n_leaves == n_two_child + 1 > n_two_child`,
    guaranteeing a disjoint assignment of 2-child interior roles between `tree_A` and `tree_B`.
    """
    if num_nodes <= 1:
        return tuple(range(num_nodes))

    two_child_slots = [s for s in range(num_nodes) if len(children_by_slot[s]) == 2]
    one_child_slots = [s for s in range(num_nodes) if len(children_by_slot[s]) == 1]
    leaf_slots = [s for s in range(num_nodes) if len(children_by_slot[s]) == 0]

    # `slot_to_node_B[slot]` assigns which logical node index (0..num_nodes-1, matching tree_A's identity map)
    # occupies `slot` in tree_B:
    # - Put tree_A's leaves into tree_B's 2-child interior slots first!
    # - Put tree_A's 2-child interior nodes strictly into tree_B's leaf slots!
    slot_to_node_b: Dict[int, int] = {}
    avail_a_leaves = list(leaf_slots)
    avail_b_leaves = list(leaf_slots)

    for b_int_slot in two_child_slots:
        chosen_node = avail_a_leaves.pop(0)
        slot_to_node_b[b_int_slot] = chosen_node

    for a_int_node in two_child_slots:
        b_leaf_slot = avail_b_leaves.pop(0)
        slot_to_node_b[b_leaf_slot] = a_int_node

    remaining_nodes = avail_a_leaves + list(one_child_slots)
    remaining_slots = list(one_child_slots) + avail_b_leaves
    # Rotate remaining_nodes by 1 when len >= 2 so 1-child nodes also swap roles where possible
    if len(remaining_nodes) >= 2:
        remaining_nodes = remaining_nodes[1:] + remaining_nodes[:1]
    for sl, nd in zip(remaining_slots, remaining_nodes):
        slot_to_node_b[sl] = nd

    return tuple(slot_to_node_b[s] for s in range(num_nodes))


def build_double_binary_tree_plan(
    semantic: SemanticTraffic,
    *,
    transport_mode: str = "dma",
    pipeline_chunks: int = 1,
) -> AlgorithmicTransferPlan:
    """Build dual complementary Double Binary Tree (`tree_A` + `tree_B`) for Broadcast, Reduce, or AllReduce."""
    if not isinstance(semantic, SemanticTraffic):
        raise TypeError("semantic must be a SemanticTraffic")
    if pipeline_chunks < 1:
        raise ValueError(f"pipeline_chunks must be >= 1, got {pipeline_chunks}")
    _ = _classify_transport_family(transport_mode)

    kind = semantic.collective_kind
    if kind not in ("broadcast", "reduce", "allreduce"):
        raise ValueError(f"build_double_binary_tree_plan does not support collective_kind={kind!r}")

    n = semantic.num_ranks
    p_bytes = semantic.effective_payload_bytes
    half_a, half_b = _partition_bytes(p_bytes, 2)

    if n == 2:
        r0 = semantic.root_rank if semantic.root_rank is not None else semantic.ranks[0]
        r1 = semantic.ranks[1] if semantic.ranks[0] == r0 else semantic.ranks[0]
        rounds_2: List[CommunicationRound] = []
        if kind == "broadcast":
            msgs = (DirectedTransfer(r0, r1, p_bytes, tag="dbt_n2_bcast"),) if p_bytes > 0 else ()
            rounds_2.append(CommunicationRound(msgs, round_index=0, stage_label="dbt_bcast_0"))
        elif kind == "reduce":
            msgs = (DirectedTransfer(r1, r0, p_bytes, tag="dbt_n2_reduce"),) if p_bytes > 0 else ()
            rounds_2.append(CommunicationRound(msgs, round_index=0, stage_label="dbt_reduce_0"))
        else:
            msgs_r: List[DirectedTransfer] = []
            if half_a > 0:
                msgs_r.append(DirectedTransfer(r1, r0, half_a, tag="dbt_ar_red_A"))
            if half_b > 0:
                msgs_r.append(DirectedTransfer(r0, r1, half_b, tag="dbt_ar_red_B"))
            rounds_2.append(CommunicationRound(tuple(msgs_r), round_index=0, stage_label="dbt_ar_reduce_0"))
            msgs_b: List[DirectedTransfer] = []
            if half_a > 0:
                msgs_b.append(DirectedTransfer(r0, r1, half_a, tag="dbt_ar_bc_A"))
            if half_b > 0:
                msgs_b.append(DirectedTransfer(r1, r0, half_b, tag="dbt_ar_bc_B"))
            rounds_2.append(CommunicationRound(tuple(msgs_b), round_index=1, stage_label="dbt_ar_bcast_0"))
        plan_2 = AlgorithmicTransferPlan(
            plan_id=f"double_binary_tree_{kind}_n2_p{pipeline_chunks}_{transport_mode}",
            algorithm_family="double_binary_tree",
            collective_kind=kind,
            ranks=semantic.ranks,
            rounds=tuple(rounds_2),
            transport_mode=transport_mode,
            semantic=semantic,
            pipeline_chunks=pipeline_chunks,
        )
        plan_2.verify_layer_b_conservation(semantic)
        return plan_2

    # Build directed tree edge lists by level `(level_0_edges, level_1_edges, ...)` downward from root
    if kind in ("broadcast", "reduce"):
        assert semantic.root_rank is not None
        root_rk = semantic.root_rank
        peers = tuple(r for r in semantic.ranks if r != root_rk)
        m_sub = len(peers)
        sub_root_slot, sub_children, sub_depths = _build_balanced_bst_template(m_sub)
        perm_b = _complementary_slot_permutation(m_sub, sub_children)

        max_sub_depth = max(sub_depths.values())
        tree_a_levels: List[List[Tuple[int, int]]] = [[] for _ in range(max_sub_depth + 1)]
        tree_b_levels: List[List[Tuple[int, int]]] = [[] for _ in range(max_sub_depth + 1)]

        # Level 0: fixed `root_rk` feeds subtree root of tree_A and subtree root of tree_B
        tree_a_levels[0].append((root_rk, peers[sub_root_slot]))
        tree_b_levels[0].append((root_rk, peers[perm_b[sub_root_slot]]))

        for sl in range(m_sub):
            lvl = sub_depths[sl] + 1
            for ch_sl in sub_children[sl]:
                tree_a_levels[lvl].append((peers[sl], peers[ch_sl]))
                tree_b_levels[lvl].append((peers[perm_b[sl]], peers[perm_b[ch_sl]]))
    else:
        # `allreduce`: use N-1 template with rank[N-1] as root of tree_A and complementary permutation across all N ranks
        m_sub = n - 1
        sub_root_slot, sub_children, sub_depths = _build_balanced_bst_template(m_sub)
        # Full tree_A on slots 0..n-1: slot n-1 is root with 1 child `sub_root_slot`
        full_children: Dict[int, List[int]] = {i: list(sub_children[i]) for i in range(m_sub)}
        full_children[m_sub] = [sub_root_slot]
        full_depths: Dict[int, int] = {i: sub_depths[i] + 1 for i in range(m_sub)}
        full_depths[m_sub] = 0

        perm_b_all = _complementary_slot_permutation(n, full_children)
        ranks_a = semantic.ranks
        ranks_b = tuple(semantic.ranks[idx] for idx in perm_b_all)

        max_d = max(full_depths.values())
        tree_a_levels = [[] for _ in range(max_d)]
        tree_b_levels = [[] for _ in range(max_d)]
        for sl in range(n):
            lvl = full_depths[sl]
            for ch_sl in full_children[sl]:
                tree_a_levels[lvl].append((ranks_a[sl], ranks_a[ch_sl]))
                tree_b_levels[lvl].append((ranks_b[sl], ranks_b[ch_sl]))

    num_levels = len(tree_a_levels)
    chunks_a = _partition_bytes(half_a, pipeline_chunks)
    chunks_b = _partition_bytes(half_b, pipeline_chunks)

    def _emit_downward_rounds(start_round: int, label_prefix: str) -> List[CommunicationRound]:
        out: List[CommunicationRound] = []
        total_steps = num_levels + pipeline_chunks - 1
        for t in range(total_steps):
            pair_agg: Dict[Tuple[int, int], int] = {}
            for lvl in range(num_levels):
                c_idx = t - lvl
                if 0 <= c_idx < pipeline_chunks:
                    ba = chunks_a[c_idx]
                    bb = chunks_b[c_idx]
                    if ba > 0:
                        for u, v in tree_a_levels[lvl]:
                            pair_agg[(u, v)] = pair_agg.get((u, v), 0) + ba
                    if bb > 0:
                        for u, v in tree_b_levels[lvl]:
                            pair_agg[(u, v)] = pair_agg.get((u, v), 0) + bb
            msgs = tuple(
                DirectedTransfer(u, v, bval, tag=f"{label_prefix}_t{t}")
                for (u, v), bval in pair_agg.items()
                if bval > 0
            )
            out.append(
                CommunicationRound(msgs, round_index=start_round + len(out), stage_label=f"{label_prefix}_{t}")
            )
        return out

    def _emit_upward_rounds(start_round: int, label_prefix: str) -> List[CommunicationRound]:
        out: List[CommunicationRound] = []
        rev_a = list(reversed(tree_a_levels))
        rev_b = list(reversed(tree_b_levels))
        total_steps = num_levels + pipeline_chunks - 1
        for t in range(total_steps):
            pair_agg: Dict[Tuple[int, int], int] = {}
            for step_lvl in range(num_levels):
                c_idx = t - step_lvl
                if 0 <= c_idx < pipeline_chunks:
                    ba = chunks_a[c_idx]
                    bb = chunks_b[c_idx]
                    if ba > 0:
                        for parent_u, child_v in rev_a[step_lvl]:
                            pair_agg[(child_v, parent_u)] = pair_agg.get((child_v, parent_u), 0) + ba
                    if bb > 0:
                        for parent_u, child_v in rev_b[step_lvl]:
                            pair_agg[(child_v, parent_u)] = pair_agg.get((child_v, parent_u), 0) + bb
            msgs = tuple(
                DirectedTransfer(u, v, bval, tag=f"{label_prefix}_t{t}")
                for (u, v), bval in pair_agg.items()
                if bval > 0
            )
            out.append(
                CommunicationRound(msgs, round_index=start_round + len(out), stage_label=f"{label_prefix}_{t}")
            )
        return out

    if kind == "broadcast":
        rounds = _emit_downward_rounds(0, "dbt_bcast")
    elif kind == "reduce":
        rounds = _emit_upward_rounds(0, "dbt_reduce")
    else:
        r_up = _emit_upward_rounds(0, "dbt_ar_reduce")
        r_dn = _emit_downward_rounds(len(r_up), "dbt_ar_bcast")
        rounds = r_up + r_dn

    plan = AlgorithmicTransferPlan(
        plan_id=f"double_binary_tree_{kind}_n{n}_p{pipeline_chunks}_{transport_mode}",
        algorithm_family="double_binary_tree",
        collective_kind=kind,
        ranks=semantic.ranks,
        rounds=tuple(rounds),
        transport_mode=transport_mode,
        semantic=semantic,
        pipeline_chunks=pipeline_chunks,
    )
    plan.verify_layer_b_conservation(semantic)
    return plan


def build_scatter_allgather_plan(
    semantic: SemanticTraffic,
    *,
    transport_mode: str = "dma",
    gather_style: str = "ring",
) -> AlgorithmicTransferPlan:
    """Build Scatter + AllGather plan for large-message Broadcast or ReduceScatter + AllGather AllReduce."""
    if not isinstance(semantic, SemanticTraffic):
        raise TypeError("semantic must be a SemanticTraffic")
    if gather_style not in ("ring", "mesh"):
        raise ValueError(f"gather_style must be 'ring' or 'mesh', got {gather_style!r}")
    _ = _classify_transport_family(transport_mode)

    kind = semantic.collective_kind
    if kind not in ("broadcast", "allreduce"):
        raise ValueError(f"build_scatter_allgather_plan supports 'broadcast' and 'allreduce', got {kind!r}")

    n = semantic.num_ranks
    p_bytes = semantic.effective_payload_bytes
    rounds: List[CommunicationRound] = []

    if kind == "broadcast":
        assert semantic.root_rank is not None
        root = semantic.root_rank
        order = (root,) + tuple(r for r in semantic.ranks if r != root)
        chunks = _partition_bytes(p_bytes, n)

        # Phase 1: 1-to-(N-1) concurrent scatter from root (`order[0] -> order[m]` for m=1..N-1)
        scatter_msgs = tuple(
            DirectedTransfer(root, order[m], chunks[m], tag=f"scatter_c{m}")
            for m in range(1, n)
            if chunks[m] > 0
        )
        rounds.append(CommunicationRound(scatter_msgs, round_index=0, stage_label="root_scatter"))

        # Phase 2: AllGather across peers (omitting redundant sends to `root`, which already holds full `P`)
        if gather_style == "ring":
            for step in range(n - 1):
                msgs: List[DirectedTransfer] = []
                for i in range(n - 1):  # skip i == n - 1 (`order[n-1] -> order[0] == root`)
                    shard_idx = (i - step) % n
                    b = chunks[shard_idx]
                    if b > 0:
                        msgs.append(
                            DirectedTransfer(
                                order[i],
                                order[i + 1],
                                b,
                                tag=f"sag_ring_step{step}_c{shard_idx}",
                            )
                        )
                rounds.append(
                    CommunicationRound(tuple(msgs), round_index=len(rounds), stage_label=f"ag_ring_{step}")
                )
        else:
            mesh_msgs: List[DirectedTransfer] = []
            for i in range(n):
                b = chunks[i]
                if b <= 0:
                    continue
                for j in range(1, n):  # only non-root destinations need missing chunks
                    if i != j:
                        mesh_msgs.append(
                            DirectedTransfer(order[i], order[j], b, tag=f"sag_mesh_c{i}_to_{j}")
                        )
            if n > 2 or mesh_msgs:
                rounds.append(
                    CommunicationRound(tuple(mesh_msgs), round_index=len(rounds), stage_label="ag_mesh")
                )

    else:
        # `allreduce`: ReduceScatter + AllGather
        order = semantic.ranks
        chunks = _partition_bytes(p_bytes, n)
        if gather_style == "ring":
            for step in range(n - 1):
                msgs = [
                    DirectedTransfer(order[i], order[(i + 1) % n], chunks[(i - 1 - step) % n], tag=f"rs_{step}")
                    for i in range(n)
                    if chunks[(i - 1 - step) % n] > 0
                ]
                rounds.append(CommunicationRound(tuple(msgs), round_index=len(rounds), stage_label=f"rs_{step}"))
            for step in range(n - 1):
                msgs = [
                    DirectedTransfer(
                        order[i], order[(i + 1) % n], chunks[(i - step) % n], tag=f"ag_{step}"
                    )
                    for i in range(n)
                    if chunks[(i - step) % n] > 0
                ]
                rounds.append(CommunicationRound(tuple(msgs), round_index=len(rounds), stage_label=f"ag_{step}"))
        else:
            rs_msgs = [
                DirectedTransfer(order[i], order[j], chunks[j], tag=f"rs_mesh_{i}_{j}")
                for i in range(n)
                for j in range(n)
                if i != j and chunks[j] > 0
            ]
            ag_msgs = [
                DirectedTransfer(order[i], order[j], chunks[i], tag=f"ag_mesh_{i}_{j}")
                for i in range(n)
                for j in range(n)
                if i != j and chunks[i] > 0
            ]
            rounds.append(CommunicationRound(tuple(rs_msgs), round_index=0, stage_label="rs_mesh"))
            rounds.append(CommunicationRound(tuple(ag_msgs), round_index=1, stage_label="ag_mesh"))

    plan = AlgorithmicTransferPlan(
        plan_id=f"scatter_allgather_{kind}_{gather_style}_n{n}_{transport_mode}",
        algorithm_family="scatter_allgather",
        collective_kind=kind,
        ranks=semantic.ranks,
        rounds=tuple(rounds),
        transport_mode=transport_mode,
        semantic=semantic,
    )
    plan.verify_layer_b_conservation(semantic)
    return plan


def build_direct_mesh_plan(
    semantic: SemanticTraffic,
    *,
    transport_mode: str = "dma",
    dedup: Optional[bool] = None,
    broadcast_mode: str = "striped",
) -> AlgorithmicTransferPlan:
    """Build Direct Full-Mesh / Multi-Rail plan (including `(N-1)`-way striped Broadcast and MoE routing)."""
    if not isinstance(semantic, SemanticTraffic):
        raise TypeError("semantic must be a SemanticTraffic")
    if broadcast_mode not in ("striped", "naive_fanout"):
        raise ValueError(f"broadcast_mode must be 'striped' or 'naive_fanout', got {broadcast_mode!r}")
    _ = _classify_transport_family(transport_mode)

    kind = semantic.collective_kind
    n = semantic.num_ranks
    p_bytes = semantic.effective_payload_bytes
    rounds: List[CommunicationRound] = []
    local_bytes: Dict[int, int] = {r: 0 for r in semantic.ranks}
    dedup_applied = False

    if kind in ("p2p", "alltoall", "moe_dispatch", "moe_combine"):
        req_mat, local_bytes, dedup_applied = semantic.resolve_point_to_point_matrix(dedup=dedup)
        msgs = tuple(
            DirectedTransfer(s_rk, d_rk, bval, tag=f"{kind}_{s_rk}_{d_rk}")
            for (s_rk, d_rk), bval in req_mat.items()
            if s_rk != d_rk and bval > 0
        )
        rounds.append(CommunicationRound(msgs, round_index=0, stage_label=f"direct_{kind}"))

    elif kind == "allgather":
        shards = _partition_bytes(p_bytes, n)
        msgs = tuple(
            DirectedTransfer(semantic.ranks[i], semantic.ranks[j], shards[i], tag=f"direct_ag_{i}_{j}")
            for i in range(n)
            for j in range(n)
            if i != j and shards[i] > 0
        )
        rounds.append(CommunicationRound(msgs, round_index=0, stage_label="direct_allgather"))

    elif kind == "reducescatter":
        shards = _partition_bytes(p_bytes, n)
        msgs = tuple(
            DirectedTransfer(semantic.ranks[i], semantic.ranks[j], shards[j], tag=f"direct_rs_{i}_{j}")
            for i in range(n)
            for j in range(n)
            if i != j and shards[j] > 0
        )
        rounds.append(CommunicationRound(msgs, round_index=0, stage_label="direct_reducescatter"))

    elif kind == "allreduce":
        shards = _partition_bytes(p_bytes, n)
        rs_msgs = tuple(
            DirectedTransfer(semantic.ranks[i], semantic.ranks[j], shards[j], tag=f"direct_ar_rs_{i}_{j}")
            for i in range(n)
            for j in range(n)
            if i != j and shards[j] > 0
        )
        ag_msgs = tuple(
            DirectedTransfer(semantic.ranks[i], semantic.ranks[j], shards[i], tag=f"direct_ar_ag_{i}_{j}")
            for i in range(n)
            for j in range(n)
            if i != j and shards[i] > 0
        )
        rounds.append(CommunicationRound(rs_msgs, round_index=0, stage_label="direct_ar_rs"))
        rounds.append(CommunicationRound(ag_msgs, round_index=1, stage_label="direct_ar_ag"))

    elif kind == "reduce":
        assert semantic.root_rank is not None
        root = semantic.root_rank
        msgs = tuple(
            DirectedTransfer(r, root, p_bytes, tag=f"direct_reduce_{r}_to_{root}")
            for r in semantic.ranks
            if r != root and p_bytes > 0
        )
        rounds.append(CommunicationRound(msgs, round_index=0, stage_label="direct_reduce_fanin"))

    elif kind == "broadcast":
        assert semantic.root_rank is not None
        root = semantic.root_rank
        peers = tuple(r for r in semantic.ranks if r != root)
        if broadcast_mode == "naive_fanout" or len(peers) == 1:
            msgs = tuple(
                DirectedTransfer(root, pr, p_bytes, tag=f"direct_bcast_fanout_{pr}")
                for pr in peers
                if p_bytes > 0
            )
            rounds.append(CommunicationRound(msgs, round_index=0, stage_label="direct_bcast_fanout"))
        else:
            # Striped (N-1)-way direct broadcast:
            # Round 0: root simultaneously sends stripe s_m (size ~ P/(N-1)) to each peer p_m (k_out = N-1)
            # Round 1: each non-root peer p_m simultaneously forwards stripe s_m to the other N-2 peers
            stripes = _partition_bytes(p_bytes, len(peers))
            r0_msgs = tuple(
                DirectedTransfer(root, peers[m], stripes[m], tag=f"striped_bcast_scatter_{m}")
                for m in range(len(peers))
                if stripes[m] > 0
            )
            rounds.append(CommunicationRound(r0_msgs, round_index=0, stage_label="striped_root_fanout"))
            r1_msgs = tuple(
                DirectedTransfer(peers[m], peers[q], stripes[m], tag=f"striped_bcast_forward_{m}_{q}")
                for m in range(len(peers))
                for q in range(len(peers))
                if m != q and stripes[m] > 0
            )
            if r1_msgs:
                rounds.append(CommunicationRound(r1_msgs, round_index=1, stage_label="striped_peer_gather"))

    mode_suffix = f"_{broadcast_mode}" if kind == "broadcast" else ("_dedup" if dedup_applied else "")
    plan = AlgorithmicTransferPlan(
        plan_id=f"direct_mesh_{kind}{mode_suffix}_n{n}_{transport_mode}",
        algorithm_family="direct_mesh",
        collective_kind=kind,
        ranks=semantic.ranks,
        rounds=tuple(rounds),
        transport_mode=transport_mode,
        semantic=semantic,
        local_semantic_bytes_by_rank=local_bytes,
        dedup_applied=dedup_applied,
    )
    plan.verify_layer_b_conservation(semantic)
    return plan


def build_hierarchical_plan(
    semantic: SemanticTraffic,
    fabric: FabricProfile,
    *,
    transport_mode: str = "dma",
    dedup: Optional[bool] = None,
) -> AlgorithmicTransferPlan:
    """Build topology-aware 2-level Hierarchical collective plan from `FabricProfile` locality groups."""
    if not isinstance(semantic, SemanticTraffic):
        raise TypeError("semantic must be a SemanticTraffic")
    if not isinstance(fabric, FabricProfile):
        raise TypeError("fabric must be a FabricProfile")
    _ = _classify_transport_family(transport_mode)

    groups = discover_locality_groups(semantic.ranks, fabric)
    kind = semantic.collective_kind
    n = semantic.num_ranks
    p_bytes = semantic.effective_payload_bytes

    # Degenerate single-group topology falls back to locality-ordered multi-stage mesh/ring schedule
    if len(groups) <= 1:
        base = (
            build_direct_mesh_plan(semantic, transport_mode=transport_mode, dedup=dedup)
            if kind in ("p2p", "alltoall", "moe_dispatch", "moe_combine", "broadcast", "reduce")
            else build_ring_plan(semantic, transport_mode=transport_mode)
        )
        hier_single = AlgorithmicTransferPlan(
            plan_id=f"hierarchical_{kind}_g1_n{n}_{transport_mode}",
            algorithm_family="hierarchical",
            collective_kind=kind,
            ranks=semantic.ranks,
            rounds=base.rounds,
            transport_mode=transport_mode,
            semantic=semantic,
            local_semantic_bytes_by_rank=base.local_semantic_bytes_by_rank,
            dedup_applied=base.dedup_applied,
            hierarchy_groups=groups,
            notes="single_locality_group",
        )
        hier_single.verify_layer_b_conservation(semantic)
        return hier_single

    rank_to_group: Dict[int, int] = {}
    for g_idx, grp in enumerate(groups):
        for r in grp:
            rank_to_group[r] = g_idx

    rounds: List[CommunicationRound] = []
    local_bytes: Dict[int, int] = {r: 0 for r in semantic.ranks}
    dedup_applied = False

    if kind in ("p2p", "alltoall", "moe_dispatch", "moe_combine"):
        req_mat, local_bytes, dedup_applied = semantic.resolve_point_to_point_matrix(dedup=dedup)
        intra_msgs: List[DirectedTransfer] = []
        inter_msgs: List[DirectedTransfer] = []
        for (s_rk, d_rk), bval in req_mat.items():
            if s_rk == d_rk or bval <= 0:
                continue
            if rank_to_group[s_rk] == rank_to_group[d_rk]:
                intra_msgs.append(DirectedTransfer(s_rk, d_rk, bval, tag="hier_intra"))
            else:
                inter_msgs.append(DirectedTransfer(s_rk, d_rk, bval, tag="hier_inter"))
        if intra_msgs:
            rounds.append(CommunicationRound(tuple(intra_msgs), round_index=len(rounds), stage_label="intra_group"))
        if inter_msgs or not rounds:
            rounds.append(CommunicationRound(tuple(inter_msgs), round_index=len(rounds), stage_label="inter_group"))

    elif kind == "broadcast":
        assert semantic.root_rank is not None
        root = semantic.root_rank
        root_g = rank_to_group[root]
        # Choose group leaders (`root` for `root_g`, `grp[0]` for every other group)
        leaders: List[int] = [
            (root if g_idx == root_g else grp[0]) for g_idx, grp in enumerate(groups)
        ]
        # Stage 1: Inter-group broadcast among leaders (only 1 message of size P per remote group!)
        other_leaders = [ld for ld in leaders if ld != root]
        inter_msgs = [
            DirectedTransfer(root, ld, p_bytes, tag=f"hier_bcast_inter_{ld}")
            for ld in other_leaders
            if p_bytes > 0
        ]
        rounds.append(CommunicationRound(tuple(inter_msgs), round_index=0, stage_label="inter_group_leader_bcast"))

        # Stage 2: Simultaneous intra-group striped broadcast inside each locality group
        intra_r0: List[DirectedTransfer] = []
        intra_r1: List[DirectedTransfer] = []
        for g_idx, grp in enumerate(groups):
            ld = leaders[g_idx]
            members = [r for r in grp if r != ld]
            if not members or p_bytes <= 0:
                continue
            if len(members) == 1:
                intra_r0.append(DirectedTransfer(ld, members[0], p_bytes, tag=f"hier_bcast_g{g_idx}_direct"))
            else:
                stripes = _partition_bytes(p_bytes, len(members))
                for m_idx, mbr in enumerate(members):
                    if stripes[m_idx] > 0:
                        intra_r0.append(
                            DirectedTransfer(ld, mbr, stripes[m_idx], tag=f"hier_bcast_g{g_idx}_s{m_idx}")
                        )
                for m_idx, src_m in enumerate(members):
                    if stripes[m_idx] <= 0:
                        continue
                    for q_idx, dst_m in enumerate(members):
                        if m_idx != q_idx:
                            intra_r1.append(
                                DirectedTransfer(
                                    src_m, dst_m, stripes[m_idx], tag=f"hier_bcast_g{g_idx}_fwd_{m_idx}_{q_idx}"
                                )
                            )
        if intra_r0:
            rounds.append(
                CommunicationRound(tuple(intra_r0), round_index=len(rounds), stage_label="intra_group_scatter")
            )
        if intra_r1:
            rounds.append(
                CommunicationRound(tuple(intra_r1), round_index=len(rounds), stage_label="intra_group_gather")
            )

    elif kind == "reduce":
        assert semantic.root_rank is not None
        root = semantic.root_rank
        root_g = rank_to_group[root]
        leaders = [(root if g_idx == root_g else grp[0]) for g_idx, grp in enumerate(groups)]

        # Stage 1: Simultaneous intra-group reduce onto each group leader
        intra_msgs = []
        for g_idx, grp in enumerate(groups):
            ld = leaders[g_idx]
            for r in grp:
                if r != ld and p_bytes > 0:
                    intra_msgs.append(DirectedTransfer(r, ld, p_bytes, tag=f"hier_red_intra_g{g_idx}"))
        if intra_msgs:
            rounds.append(
                CommunicationRound(tuple(intra_msgs), round_index=len(rounds), stage_label="intra_group_reduce")
            )
        # Stage 2: Inter-group reduce from remote leaders onto `root`
        inter_msgs = [
            DirectedTransfer(ld, root, p_bytes, tag=f"hier_red_inter_{ld}")
            for ld in leaders
            if ld != root and p_bytes > 0
        ]
        rounds.append(
            CommunicationRound(tuple(inter_msgs), round_index=len(rounds), stage_label="inter_group_leader_reduce")
        )

    else:
        # `allreduce`, `allgather`, `reducescatter`
        equal_groups = len({len(g) for g in groups}) == 1 and len(groups[0]) >= 2
        rank_pos = {r: idx for idx, r in enumerate(semantic.ranks)}
        shards_sem = _partition_bytes(p_bytes, n)

        if equal_groups and kind == "allreduce":
            # 3-Stage Rail-Optimized Hierarchical AllReduce:
            # 1) Intra-group ReduceScatter (full P -> M slices per group, ZERO inter-group traffic)
            # 2) Inter-group Rail AllReduce (each rail k reduces & gathers its P/M slice across G groups!)
            # 3) Intra-group AllGather (each group gathers its M slices back to full P, ZERO inter-group traffic)
            m_grp = len(groups[0])
            num_g = len(groups)
            rail_slices = _partition_bytes(p_bytes, m_grp)

            # Stage 1: Parallel intra-group ring RS
            for step in range(m_grp - 1):
                msgs_s1: List[DirectedTransfer] = []
                for grp in groups:
                    for i in range(m_grp):
                        sl_idx = (i - step) % m_grp
                        b = rail_slices[sl_idx]
                        if b > 0:
                            msgs_s1.append(
                                DirectedTransfer(grp[i], grp[(i + 1) % m_grp], b, tag=f"hier_intra_rs_{step}")
                            )
                rounds.append(
                    CommunicationRound(tuple(msgs_s1), round_index=len(rounds), stage_label=f"intra_rs_{step}")
                )

            # After Stage 1, `grp[i]` holds local-group sum of `rail_slices[(i + 1) % m_grp]`
            # Stage 2: Parallel inter-group rail AllReduce across `[groups[0][i], ..., groups[G-1][i]]`
            if num_g == 2:
                msgs_s2: List[DirectedTransfer] = []
                for i in range(m_grp):
                    sl_idx = (i + 1) % m_grp
                    b = rail_slices[sl_idx]
                    if b > 0:
                        msgs_s2.append(DirectedTransfer(groups[0][i], groups[1][i], b, tag=f"hier_inter_ar_{i}_01"))
                        msgs_s2.append(DirectedTransfer(groups[1][i], groups[0][i], b, tag=f"hier_inter_ar_{i}_10"))
                rounds.append(
                    CommunicationRound(tuple(msgs_s2), round_index=len(rounds), stage_label="inter_rail_exchange")
                )
            else:
                # Ring RS + Ring AG across the G groups on each rail `i` in parallel
                for step in range(num_g - 1):
                    msgs_r: List[DirectedTransfer] = []
                    for i in range(m_grp):
                        sub_shards = _partition_bytes(rail_slices[(i + 1) % m_grp], num_g)
                        for g_i in range(num_g):
                            b = sub_shards[(g_i - step) % num_g]
                            if b > 0:
                                msgs_r.append(
                                    DirectedTransfer(
                                        groups[g_i][i],
                                        groups[(g_i + 1) % num_g][i],
                                        b,
                                        tag=f"hier_inter_rs_{step}",
                                    )
                                )
                    rounds.append(
                        CommunicationRound(tuple(msgs_r), round_index=len(rounds), stage_label=f"inter_rs_{step}")
                    )
                for step in range(num_g - 1):
                    msgs_g: List[DirectedTransfer] = []
                    for i in range(m_grp):
                        sub_shards = _partition_bytes(rail_slices[(i + 1) % m_grp], num_g)
                        for g_i in range(num_g):
                            b = sub_shards[(g_i + 1 - step) % num_g]
                            if b > 0:
                                msgs_g.append(
                                    DirectedTransfer(
                                        groups[g_i][i],
                                        groups[(g_i + 1) % num_g][i],
                                        b,
                                        tag=f"hier_inter_ag_{step}",
                                    )
                                )
                    rounds.append(
                        CommunicationRound(tuple(msgs_g), round_index=len(rounds), stage_label=f"inter_ag_{step}")
                    )

            # Stage 3: Parallel intra-group ring AG
            for step in range(m_grp - 1):
                msgs_s3: List[DirectedTransfer] = []
                for grp in groups:
                    for i in range(m_grp):
                        sl_idx = (i + 1 - step) % m_grp
                        b = rail_slices[sl_idx]
                        if b > 0:
                            msgs_s3.append(
                                DirectedTransfer(grp[i], grp[(i + 1) % m_grp], b, tag=f"hier_intra_ag_{step}")
                            )
                rounds.append(
                    CommunicationRound(tuple(msgs_s3), round_index=len(rounds), stage_label=f"intra_ag_{step}")
                )

        elif equal_groups and kind == "allgather":
            m_grp = len(groups[0])
            # Stage 1: Parallel intra-group mesh AG (each rank gathers its own group's M shards)
            intra_ag: List[DirectedTransfer] = []
            for grp in groups:
                for u in grp:
                    bu = shards_sem[rank_pos[u]]
                    if bu <= 0:
                        continue
                    for v in grp:
                        if u != v:
                            intra_ag.append(DirectedTransfer(u, v, bu, tag="hier_intra_ag"))
            rounds.append(CommunicationRound(tuple(intra_ag), round_index=0, stage_label="intra_group_ag"))

            # Stage 2: Parallel rail-paired inter-group exchange (each rank sends its group's aggregated buffer to rail peers)
            group_totals = [sum(shards_sem[rank_pos[r]] for r in grp) for grp in groups]
            inter_ag: List[DirectedTransfer] = []
            for g_src_idx, grp_src in enumerate(groups):
                b_grp = group_totals[g_src_idx]
                if b_grp <= 0:
                    continue
                for g_dst_idx, grp_dst in enumerate(groups):
                    if g_src_idx == g_dst_idx:
                        continue
                    for rail_i in range(m_grp):
                        inter_ag.append(
                            DirectedTransfer(
                                grp_src[rail_i], grp_dst[rail_i], b_grp, tag="hier_inter_rail_ag"
                            )
                        )
            rounds.append(CommunicationRound(tuple(inter_ag), round_index=1, stage_label="inter_rail_ag"))

        elif equal_groups and kind == "reducescatter":
            m_grp = len(groups[0])
            group_totals = [sum(shards_sem[rank_pos[r]] for r in grp) for grp in groups]
            # Stage 1: Parallel rail-paired inter-group RS (reduce foreign group buffers onto target group's rail peer)
            inter_rs: List[DirectedTransfer] = []
            for g_src_idx, grp_src in enumerate(groups):
                for g_dst_idx, grp_dst in enumerate(groups):
                    if g_src_idx == g_dst_idx:
                        continue
                    b_dst_grp = group_totals[g_dst_idx]
                    if b_dst_grp <= 0:
                        continue
                    for rail_i in range(m_grp):
                        inter_rs.append(
                            DirectedTransfer(
                                grp_src[rail_i], grp_dst[rail_i], b_dst_grp, tag="hier_inter_rail_rs"
                            )
                        )
            rounds.append(CommunicationRound(tuple(inter_rs), round_index=0, stage_label="inter_rail_rs"))

            # Stage 2: Parallel intra-group mesh RS within each group
            intra_rs: List[DirectedTransfer] = []
            for grp in groups:
                for u in grp:
                    for v in grp:
                        if u != v:
                            bv = shards_sem[rank_pos[v]]
                            if bv > 0:
                                intra_rs.append(DirectedTransfer(u, v, bv, tag="hier_intra_rs"))
            rounds.append(CommunicationRound(tuple(intra_rs), round_index=1, stage_label="intra_group_rs"))

        else:
            # General unequal-group fallback: locality-ordered Ring plan minimizing inter-group cut crossings
            ordered_ranks = tuple(r for grp in groups for r in grp)
            ring_fallback = build_ring_plan(
                semantic, transport_mode=transport_mode, ring_order=ordered_ranks
            )
            rounds.extend(ring_fallback.rounds)

    plan = AlgorithmicTransferPlan(
        plan_id=f"hierarchical_{kind}_g{len(groups)}_n{n}_{transport_mode}",
        algorithm_family="hierarchical",
        collective_kind=kind,
        ranks=semantic.ranks,
        rounds=tuple(rounds),
        transport_mode=transport_mode,
        semantic=semantic,
        local_semantic_bytes_by_rank=local_bytes,
        dedup_applied=dedup_applied,
        hierarchy_groups=groups,
    )
    plan.verify_layer_b_conservation(semantic)
    return plan


def enumerate_collective_plans(
    semantic: SemanticTraffic,
    fabric: FabricProfile,
    *,
    transport_modes: Sequence[str] = ("dma", "cu"),
    pipeline_chunks: int = 4,
) -> Tuple[AlgorithmicTransferPlan, ...]:
    """Enumerate constructive `AlgorithmicTransferPlan` candidates across algorithm families and transports."""
    if not isinstance(semantic, SemanticTraffic):
        raise TypeError("semantic must be a SemanticTraffic")
    if not isinstance(fabric, FabricProfile):
        raise TypeError("fabric must be a FabricProfile")

    groups = discover_locality_groups(semantic.ranks, fabric)
    locality_ring_order = tuple(r for grp in groups for r in grp)
    kind = semantic.collective_kind
    plans: List[AlgorithmicTransferPlan] = []

    for mode in transport_modes:
        _ = _classify_transport_family(mode)
        if kind == "allreduce":
            plans.append(build_ring_plan(semantic, transport_mode=mode, ring_order=locality_ring_order))
            plans.append(build_double_binary_tree_plan(semantic, transport_mode=mode, pipeline_chunks=1))
            if pipeline_chunks > 1 and semantic.effective_payload_bytes >= pipeline_chunks * 2:
                plans.append(
                    build_double_binary_tree_plan(
                        semantic, transport_mode=mode, pipeline_chunks=pipeline_chunks
                    )
                )
            plans.append(build_binomial_tree_plan(semantic, transport_mode=mode))
            plans.append(build_scatter_allgather_plan(semantic, transport_mode=mode, gather_style="mesh"))
            plans.append(build_direct_mesh_plan(semantic, transport_mode=mode))
            plans.append(build_hierarchical_plan(semantic, fabric, transport_mode=mode))

        elif kind == "broadcast":
            plans.append(
                build_ring_plan(
                    semantic, transport_mode=mode, pipeline_chunks=1, ring_order=locality_ring_order
                )
            )
            if pipeline_chunks > 1 and semantic.effective_payload_bytes >= pipeline_chunks:
                plans.append(
                    build_ring_plan(
                        semantic,
                        transport_mode=mode,
                        pipeline_chunks=pipeline_chunks,
                        ring_order=locality_ring_order,
                    )
                )
            plans.append(build_binomial_tree_plan(semantic, transport_mode=mode))
            plans.append(build_double_binary_tree_plan(semantic, transport_mode=mode, pipeline_chunks=1))
            plans.append(build_scatter_allgather_plan(semantic, transport_mode=mode, gather_style="ring"))
            plans.append(build_direct_mesh_plan(semantic, transport_mode=mode, broadcast_mode="striped"))
            plans.append(build_direct_mesh_plan(semantic, transport_mode=mode, broadcast_mode="naive_fanout"))
            plans.append(build_hierarchical_plan(semantic, fabric, transport_mode=mode))

        elif kind == "reduce":
            plans.append(
                build_ring_plan(
                    semantic,
                    transport_mode=mode,
                    pipeline_chunks=max(1, pipeline_chunks),
                    ring_order=locality_ring_order,
                )
            )
            plans.append(build_binomial_tree_plan(semantic, transport_mode=mode))
            plans.append(build_double_binary_tree_plan(semantic, transport_mode=mode, pipeline_chunks=1))
            plans.append(build_direct_mesh_plan(semantic, transport_mode=mode))
            plans.append(build_hierarchical_plan(semantic, fabric, transport_mode=mode))

        elif kind in ("allgather", "reducescatter"):
            plans.append(build_ring_plan(semantic, transport_mode=mode, ring_order=locality_ring_order))
            plans.append(build_direct_mesh_plan(semantic, transport_mode=mode))
            plans.append(build_hierarchical_plan(semantic, fabric, transport_mode=mode))

        elif kind in ("p2p", "alltoall", "moe_dispatch", "moe_combine"):
            plans.append(build_direct_mesh_plan(semantic, transport_mode=mode))
            plans.append(build_hierarchical_plan(semantic, fabric, transport_mode=mode))

    return tuple(plans)


# ============================================================================
# 3. Layer C Routing, Strict Cut Bounds, and Empirical Service Evaluation
# ============================================================================


@dataclass(frozen=True)
class RoutedTransfer:
    """Layer C directed message mapped onto physical `DirectedLink` hops."""

    round_index: int
    src_rank: int
    dst_rank: int
    src_endpoint: str
    dst_endpoint: str
    bytes_sent: int
    link_ids: Tuple[str, ...]


@dataclass(frozen=True)
class PhysicalRouteTraffic:
    """Layer C per-link (`X_e`) and per-contention-domain (`V_d`) routed byte accounting."""

    plan_id: str
    transport_mode: str
    transport_family: str
    routed_rounds: Tuple[Tuple[RoutedTransfer, ...], ...]
    link_volumes_bytes: Mapping[str, int]
    round_link_volumes_bytes: Tuple[Mapping[str, int], ...]
    domain_volumes_bytes: Mapping[str, float]
    round_domain_volumes_bytes: Tuple[Mapping[str, float], ...]
    egress_domain_volumes_bytes: Mapping[str, float]
    ingress_domain_volumes_bytes: Mapping[str, float]
    duplex_or_link_domain_volumes_bytes: Mapping[str, float]
    shared_cut_domain_volumes_bytes: Mapping[str, float]
    total_routed_link_bytes: int
    support_status: str = "supported"
    unsupported_reason: Optional[str] = None


@dataclass(frozen=True)
class RoundServiceBreakdown:
    """Detailed empirical service timing and bottleneck attribution for a single round."""

    round_index: int
    stage_label: str
    active_transfers: int
    round_bytes: int
    max_fanout_k: int
    max_fanin_k: int
    is_duplex: bool
    alpha_round_us: float
    round_time_us: float
    bottleneck_resource: str
    coverage_status: str
    evidence_ids: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CollectiveEvaluation:
    """Complete strict lower-bound certificate and empirical service prediction for a collective plan."""

    plan: AlgorithmicTransferPlan
    route_traffic: PhysicalRouteTraffic
    T_comm_us: Optional[float]
    L_plan_strict_us: Optional[float]
    L_op_strict_us: Optional[float]
    L_plan_empirical_cut_us: Optional[float]
    certificate_status: str
    bound_certificate: BoundCertificate
    round_breakdowns: Tuple[RoundServiceBreakdown, ...]
    bottleneck_resource: str
    effective_egress_gbps: Optional[float]
    effective_bus_bandwidth_gbps: Optional[float]
    cluster_aggregate_gbps: Optional[float]
    support_status: str
    coverage_status: str
    evidence_status: str
    evidence_ids: Tuple[str, ...] = ()
    assumptions: Tuple[str, ...] = ()
    limitations: Tuple[str, ...] = ()

    def to_transfer_estimate(self) -> FabricTransferEstimate:
        return FabricTransferEstimate(
            bottleneck_link=self.bottleneck_resource,
            transfer_time_us=float(self.T_comm_us or 0.0),
        )


def _find_shortest_supported_path(
    src_ep: str,
    dst_ep: str,
    direct_map: Mapping[Tuple[str, str], DirectedLink],
    adj: Mapping[str, Sequence[DirectedLink]],
) -> Optional[Tuple[DirectedLink, ...]]:
    direct = direct_map.get((src_ep, dst_ep))
    if direct is not None:
        return (direct,)
    # BFS shortest hop count, breaking ties by highest bottleneck sustained_GBps then link_id
    frontier: List[Tuple[str, Tuple[DirectedLink, ...], float]] = [(src_ep, (), float("inf"))]
    best_hops: Dict[str, int] = {src_ep: 0}
    solutions: List[Tuple[float, Tuple[str, ...], Tuple[DirectedLink, ...]]] = []
    target_len: Optional[int] = None

    while frontier:
        cur_ep, path_so_far, min_bw = frontier.pop(0)
        if target_len is not None and len(path_so_far) >= target_len:
            continue
        for dl in adj.get(cur_ep, ()):
            nxt = dl.destination
            new_path = path_so_far + (dl,)
            dl_bw = float(dl.sustained_GBps) if _is_pos_finite(dl.sustained_GBps) else 1.0
            new_bw = min(min_bw, dl_bw)
            if nxt == dst_ep:
                target_len = len(new_path)
                solutions.append((-new_bw, tuple(x.link_id for x in new_path), new_path))
            else:
                prev_h = best_hops.get(nxt)
                if prev_h is None or len(new_path) <= prev_h:
                    best_hops[nxt] = len(new_path)
                    frontier.append((nxt, new_path, new_bw))

    if not solutions:
        return None
    solutions.sort(key=lambda item: (len(item[2]), item[0], item[1]))
    return solutions[0][2]


def _check_transport_supported(transport_family: str, fabric: FabricProfile) -> Tuple[bool, Optional[str]]:
    if not fabric.transport_modes:
        return True, None
    matching: List[ Any ] = []
    for tm in fabric.transport_modes:
        try:
            fam = _classify_transport_family(tm.mode_id)
        except ValueError:
            continue
        if fam == transport_family:
            matching.append(tm)
    if not matching:
        return True, None
    if any(tm.support == "supported" and tm.status not in ("unknown", "invalid") for tm in matching):
        return True, None
    return False, f"Transport family {transport_family!r} is marked unsupported in FabricProfile.transport_modes"


def route_transfer_plan(
    plan: AlgorithmicTransferPlan,
    fabric: FabricProfile,
) -> PhysicalRouteTraffic:
    """Map Layer B `AlgorithmicTransferPlan` onto `FabricProfile.directed_links` and `contention_domains`."""
    if not isinstance(plan, AlgorithmicTransferPlan):
        raise TypeError("plan must be an AlgorithmicTransferPlan")
    if not isinstance(fabric, FabricProfile):
        raise TypeError("fabric must be a FabricProfile")

    plan.verify_layer_b_conservation()
    t_fam = plan.transport_family

    n_ep = len(fabric.endpoints)
    for r in plan.ranks:
        if r < 0 or r >= n_ep:
            raise ValueError(f"Plan rank {r} exceeds FabricProfile.endpoints count ({n_ep})")

    tm_ok, tm_reason = _check_transport_supported(t_fam, fabric)
    direct_map = _build_supported_link_map(fabric)
    adj: Dict[str, List[DirectedLink]] = {ep: [] for ep in fabric.endpoints}
    for dl in direct_map.values():
        adj.setdefault(dl.source, []).append(dl)

    dom_members = _domain_link_membership(fabric)
    cd_by_id = {cd.domain_id: cd for cd in fabric.contention_domains}

    total_link_vols: Dict[str, int] = {dl.link_id: 0 for dl in fabric.directed_links}
    total_dom_vols: Dict[str, float] = {cd.domain_id: 0.0 for cd in fabric.contention_domains}
    round_link_vols: List[Mapping[str, int]] = []
    round_dom_vols: List[Mapping[str, float]] = []
    routed_rounds: List[Tuple[RoutedTransfer, ...]] = []

    path_cache: Dict[Tuple[str, str], Optional[Tuple[DirectedLink, ...]]] = {}
    unsup_reason: Optional[str] = None if tm_ok else tm_reason

    for s_idx, rd in enumerate(plan.rounds):
        r_lvol: Dict[str, int] = {}
        r_dvol: Dict[str, float] = {}
        r_transfers: List[RoutedTransfer] = []

        for pair, b_sent in rd.aggregated_pair_bytes().items():
            s_rk, d_rk = pair
            s_ep = fabric.endpoints[s_rk]
            d_ep = fabric.endpoints[d_rk]
            ep_pair = (s_ep, d_ep)
            if ep_pair not in path_cache:
                path_cache[ep_pair] = _find_shortest_supported_path(s_ep, d_ep, direct_map, adj)
            path = path_cache[ep_pair]
            if path is None:
                if unsup_reason is None:
                    unsup_reason = f"No supported directed route from {s_ep!r} to {d_ep!r}"
                r_transfers.append(
                    RoutedTransfer(s_idx, s_rk, d_rk, s_ep, d_ep, b_sent, ())
                )
                continue

            lids = tuple(dl.link_id for dl in path)
            r_transfers.append(RoutedTransfer(s_idx, s_rk, d_rk, s_ep, d_ep, b_sent, lids))
            for lid in lids:
                r_lvol[lid] = r_lvol.get(lid, 0) + b_sent
                total_link_vols[lid] = total_link_vols.get(lid, 0) + b_sent
                for dom_id, lid_weights in dom_members.items():
                    if lid in lid_weights:
                        contrib = float(b_sent) * lid_weights[lid]
                        r_dvol[dom_id] = r_dvol.get(dom_id, 0.0) + contrib
                        total_dom_vols[dom_id] = total_dom_vols.get(dom_id, 0.0) + contrib

        routed_rounds.append(tuple(r_transfers))
        round_link_vols.append(MappingProxyType(r_lvol))
        round_dom_vols.append(MappingProxyType(r_dvol))

    egress_vols: Dict[str, float] = {}
    ingress_vols: Dict[str, float] = {}
    duplex_link_vols: Dict[str, float] = {}
    shared_cut_vols: Dict[str, float] = {}

    for dom_id, vol in total_dom_vols.items():
        cd = cd_by_id.get(dom_id)
        kind_low = (cd.kind.lower() if cd is not None else "")
        if "egress" in kind_low:
            egress_vols[dom_id] = vol
        elif "ingress" in kind_low:
            ingress_vols[dom_id] = vol
        elif any(tok in kind_low for tok in ("link", "duplex", "pair")):
            duplex_link_vols[dom_id] = vol
        else:
            shared_cut_vols[dom_id] = vol

    return PhysicalRouteTraffic(
        plan_id=plan.plan_id,
        transport_mode=plan.transport_mode,
        transport_family=t_fam,
        routed_rounds=tuple(routed_rounds),
        link_volumes_bytes=MappingProxyType(total_link_vols),
        round_link_volumes_bytes=tuple(round_link_vols),
        domain_volumes_bytes=MappingProxyType(total_dom_vols),
        round_domain_volumes_bytes=tuple(round_dom_vols),
        egress_domain_volumes_bytes=MappingProxyType(egress_vols),
        ingress_domain_volumes_bytes=MappingProxyType(ingress_vols),
        duplex_or_link_domain_volumes_bytes=MappingProxyType(duplex_link_vols),
        shared_cut_domain_volumes_bytes=MappingProxyType(shared_cut_vols),
        total_routed_link_bytes=sum(total_link_vols.values()),
        support_status="supported" if unsup_reason is None else "unsupported",
        unsupported_reason=unsup_reason,
    )


def _extract_certified_capacities(
    fabric: FabricProfile,
) -> Tuple[Dict[str, Tuple[float, Tuple[str, ...]]], Dict[str, Tuple[float, Tuple[str, ...]]]]:
    """Extract strictly certified `(capacity_gbps, evidence_ids)` for contention domains and directed links.

    Never promotes `sustained_capacity_GBps`, `sustained_GBps`, or `measured_service_curves` to strict bounds.
    """
    cert_domains: Dict[str, Tuple[float, Tuple[str, ...]]] = {}
    cert_links: Dict[str, Tuple[float, Tuple[str, ...]]] = {}

    for cd in fabric.contention_domains:
        if cd.status not in ("unknown", "invalid") and _is_pos_finite(cd.certified_capacity_GBps):
            cert_domains[cd.domain_id] = (float(cd.certified_capacity_GBps), cd.evidence_ids)

    for dl in fabric.directed_links:
        if (
            dl.support == "supported"
            and dl.status not in ("unknown", "invalid")
            and _is_pos_finite(dl.certified_max_GBps)
        ):
            cert_links[dl.link_id] = (float(dl.certified_max_GBps), dl.evidence_ids)

    dom_ids = {cd.domain_id for cd in fabric.contention_domains}
    link_ids = {dl.link_id for dl in fabric.directed_links}

    for key, ev in fabric.certified_capacity_limits.items():
        if not isinstance(ev, EvidenceValue):
            continue
        if ev.support != "supported" or ev.status in ("unknown", "invalid"):
            continue
        eids = ev.evidence_ids
        val = ev.value
        if _is_pos_finite(val):
            cap = float(val)
            if key in dom_ids:
                prev = cert_domains.get(key)
                if prev is None or cap < prev[0]:
                    cert_domains[key] = (cap, eids)
            elif key in link_ids:
                prev = cert_links.get(key)
                if prev is None or cap < prev[0]:
                    cert_links[key] = (cap, eids)
        elif isinstance(val, Mapping):
            target_dom = str(val.get("domain_id", key))
            target_link = str(val.get("link_id", key))
            raw_cap = val.get(
                "certified_capacity_GBps",
                val.get("certified_max_GBps", val.get("capacity_gbps", val.get("value"))),
            )
            if _is_pos_finite(raw_cap):
                cap = float(raw_cap)
                if target_dom in dom_ids:
                    prev = cert_domains.get(target_dom)
                    if prev is None or cap < prev[0]:
                        cert_domains[target_dom] = (cap, eids)
                elif target_link in link_ids:
                    prev = cert_links.get(target_link)
                    if prev is None or cap < prev[0]:
                        cert_links[target_link] = (cap, eids)
            else:
                for sub_k, sub_v in val.items():
                    if _is_pos_finite(sub_v):
                        if sub_k in dom_ids:
                            cert_domains[sub_k] = (float(sub_v), eids)
                        elif sub_k in link_ids:
                            cert_links[sub_k] = (float(sub_v), eids)

    return cert_domains, cert_links


def _compute_operator_compulsory_cuts(
    semantic: SemanticTraffic,
) -> Dict[str, Any]:
    """Derive algorithm-independent compulsory egress, ingress, pairwise, and global byte lower bounds."""
    ranks = semantic.ranks
    n = len(ranks)
    p = semantic.effective_payload_bytes
    shards = _partition_bytes(p, n)

    comp_egress: Dict[int, int] = {r: 0 for r in ranks}
    comp_ingress: Dict[int, int] = {r: 0 for r in ranks}
    comp_pair_matrix: Optional[Dict[Tuple[int, int], int]] = None
    comp_global_bytes = 0

    kind = semantic.collective_kind
    if kind in ("p2p", "alltoall"):
        req_mat, _, _ = semantic.resolve_point_to_point_matrix()
        comp_pair_matrix = req_mat
        for (s_rk, d_rk), bval in req_mat.items():
            if s_rk != d_rk:
                comp_egress[s_rk] += bval
                comp_ingress[d_rk] += bval
                comp_global_bytes += bval

    elif kind in ("moe_dispatch", "moe_combine"):
        # Deduplicated matrix U_ij <= R_ij is a valid lower bound across both dedup and non-dedup algorithms
        req_mat, _, _ = semantic.resolve_point_to_point_matrix(
            dedup=(semantic.dedup_routing_matrix_U is not None)
        )
        comp_pair_matrix = req_mat
        for (s_rk, d_rk), bval in req_mat.items():
            if s_rk != d_rk:
                comp_egress[s_rk] += bval
                comp_ingress[d_rk] += bval
                comp_global_bytes += bval

    elif kind == "broadcast":
        assert semantic.root_rank is not None
        comp_egress[semantic.root_rank] = p
        for r in ranks:
            if r != semantic.root_rank:
                comp_ingress[r] = p
        comp_global_bytes = (n - 1) * p

    elif kind == "reduce":
        assert semantic.root_rank is not None
        comp_ingress[semantic.root_rank] = p
        for r in ranks:
            if r != semantic.root_rank:
                comp_egress[r] = p
        comp_global_bytes = (n - 1) * p

    elif kind == "allgather":
        for idx, r in enumerate(ranks):
            comp_egress[r] = shards[idx]
            comp_ingress[r] = p - shards[idx]
        comp_global_bytes = (n - 1) * p

    elif kind == "reducescatter":
        for idx, r in enumerate(ranks):
            comp_egress[r] = p - shards[idx]
            comp_ingress[r] = shards[idx]
        comp_global_bytes = (n - 1) * p

    elif kind == "allreduce":
        for r in ranks:
            comp_egress[r] = p
            comp_ingress[r] = p
        comp_global_bytes = 2 * (n - 1) * p

    return {
        "egress": comp_egress,
        "ingress": comp_ingress,
        "pair_matrix": comp_pair_matrix,
        "global_bytes": comp_global_bytes,
    }


def _evaluate_strict_and_empirical_cuts(
    plan: AlgorithmicTransferPlan,
    route: PhysicalRouteTraffic,
    fabric: FabricProfile,
) -> Tuple[Optional[float], Optional[float], Optional[float], str, BoundCertificate]:
    """Compute `(L_plan_strict_us, L_op_strict_us, L_plan_empirical_cut_us, certificate_status, BoundCertificate)`."""
    cert_domains, cert_links = _extract_certified_capacities(fabric)
    dom_members = _domain_link_membership(fabric)

    terms: List[BoundTerm] = []
    all_eids: List[str] = []

    active_dom_ids = [d for d, v in route.domain_volumes_bytes.items() if v > 0.0]
    active_link_ids = [l for l, x in route.link_volumes_bytes.items() if x > 0]

    strict_plan_terms: List[BoundTerm] = []
    certified_active_count = 0
    total_active_constraints = len(active_dom_ids) + len(active_link_ids)

    for dom_id in active_dom_ids:
        vol = float(route.domain_volumes_bytes[dom_id])
        if dom_id in cert_domains:
            cap_gbps, eids = cert_domains[dom_id]
            val_us = vol / (cap_gbps * 1.0e3)
            certified_active_count += 1
            all_eids.extend(eids)
            bt = BoundTerm(
                term_id=f"strict_plan_domain.{dom_id}",
                resource=f"domain:{dom_id}",
                value_us=val_us,
                is_strict_certified=True,
                numerator_work=vol,
                numerator_unit="bytes",
                capacity_rate=cap_gbps,
                capacity_unit="GB/s",
                evidence_ids=eids,
                notes="Certified contention-domain plan volume lower bound V_d / C_d^cert.",
            )
            terms.append(bt)
            strict_plan_terms.append(bt)

    for lid in active_link_ids:
        x_bytes = float(route.link_volumes_bytes[lid])
        if lid in cert_links:
            cap_gbps, eids = cert_links[lid]
            val_us = x_bytes / (cap_gbps * 1.0e3)
            certified_active_count += 1
            all_eids.extend(eids)
            bt = BoundTerm(
                term_id=f"strict_plan_link.{lid}",
                resource=f"link:{lid}",
                value_us=val_us,
                is_strict_certified=True,
                numerator_work=x_bytes,
                numerator_unit="bytes",
                capacity_rate=cap_gbps,
                capacity_unit="GB/s",
                evidence_ids=eids,
                notes="Certified directed-link plan volume lower bound X_e / C_e^cert.",
            )
            terms.append(bt)
            strict_plan_terms.append(bt)

    # Empirical reference cut (strictly separated from certified bounds!)
    emp_terms: List[BoundTerm] = []
    for cd in fabric.contention_domains:
        vol = float(route.domain_volumes_bytes.get(cd.domain_id, 0.0))
        if vol > 0.0 and _is_pos_finite(cd.sustained_capacity_GBps):
            # Skip un-swept inferred endpoint proxies when dedicated f2 curves exist, or include as empirical ref?
            # Wait: for empirical reference cut, only use measured domain capacities (`cd.status == "measured"`)
            # or shared non-endpoint cut domains so inferred lower observations are never misread as tight cuts.
            if cd.status == "measured" or cd.kind not in ("endpoint_egress", "endpoint_ingress"):
                cap = float(cd.sustained_capacity_GBps)
                val_us = vol / (cap * 1.0e3)
                all_eids.extend(cd.evidence_ids)
                et = BoundTerm(
                    term_id=f"empirical_plan_domain.{cd.domain_id}",
                    resource=f"domain:{cd.domain_id}",
                    value_us=val_us,
                    is_strict_certified=False,
                    numerator_work=vol,
                    numerator_unit="bytes",
                    capacity_rate=cap,
                    capacity_unit="GB/s",
                    evidence_ids=cd.evidence_ids,
                    notes="Empirical sustained contention-domain reference (not a strict physical bound).",
                )
                terms.append(et)
                emp_terms.append(et)

    for dl in fabric.directed_links:
        x_b = float(route.link_volumes_bytes.get(dl.link_id, 0))
        if x_b > 0.0 and _is_pos_finite(dl.sustained_GBps):
            cap = float(dl.sustained_GBps)
            val_us = x_b / (cap * 1.0e3)
            all_eids.extend(dl.evidence_ids)
            et = BoundTerm(
                term_id=f"empirical_plan_link.{dl.link_id}",
                resource=f"link:{dl.link_id}",
                value_us=val_us,
                is_strict_certified=False,
                numerator_work=x_b,
                numerator_unit="bytes",
                capacity_rate=cap,
                capacity_unit="GB/s",
                evidence_ids=dl.evidence_ids,
                notes="Empirical sustained directed-link reference (not a strict physical bound).",
            )
            terms.append(et)
            emp_terms.append(et)

    if strict_plan_terms:
        dom_strict = max(strict_plan_terms, key=lambda t: t.value_us)
        l_plan_strict: Optional[float] = dom_strict.value_us
        dom_strict_id: Optional[str] = dom_strict.term_id
        cert_status = (
            "certified"
            if (total_active_constraints > 0 and certified_active_count >= total_active_constraints)
            else "partial"
        )
    elif total_active_constraints == 0 and (cert_domains or cert_links):
        l_plan_strict = 0.0
        dom_strict_id = None
        cert_status = "certified"
    else:
        l_plan_strict = None
        dom_strict_id = None
        cert_status = "unavailable"

    if emp_terms:
        dom_emp = max(emp_terms, key=lambda t: t.value_us)
        l_emp_cut: Optional[float] = dom_emp.value_us
        dom_emp_id: Optional[str] = dom_emp.term_id
    else:
        l_emp_cut = None
        dom_emp_id = None

    # Algorithm-independent compulsory operator cut lower bound `L_op_strict_us`
    l_op_strict: Optional[float] = None
    if plan.semantic is not None and (cert_domains or cert_links):
        sem = plan.semantic
        cuts = _compute_operator_compulsory_cuts(sem)
        supported_links = [
            dl for dl in fabric.directed_links if dl.support == "supported" and dl.status not in ("unknown", "invalid")
        ]
        all_sup_lids = {dl.link_id for dl in supported_links}
        ep_to_idx = {ep: i for i, ep in enumerate(fabric.endpoints)}

        op_strict_candidates: List[float] = []

        for r in sem.ranks:
            ep_r = fabric.endpoints[r]
            out_links = [dl for dl in supported_links if dl.source == ep_r]
            in_links = [dl for dl in supported_links if dl.destination == ep_r]
            out_lids = {dl.link_id for dl in out_links}
            in_lids = {dl.link_id for dl in in_links}

            req_eg = int(cuts["egress"][r])
            if req_eg > 0 and out_lids:
                # 1. Domain covering complete egress cut of endpoint `ep_r`
                for dom_id, (cap_gbps, _) in cert_domains.items():
                    d_weights = dom_members.get(dom_id, {})
                    if out_lids.issubset(d_weights.keys()):
                        w_min = min(d_weights[lid] for lid in out_lids)
                        if w_min > 0.0:
                            op_strict_candidates.append((w_min * float(req_eg)) / (cap_gbps * 1.0e3))
                # 2. Sum of certified capacities of all outgoing links from `ep_r`
                if all(lid in cert_links for lid in out_lids):
                    sum_out_cap = sum(cert_links[lid][0] for lid in out_lids)
                    if sum_out_cap > 0.0:
                        op_strict_candidates.append(float(req_eg) / (sum_out_cap * 1.0e3))

            req_in = int(cuts["ingress"][r])
            if req_in > 0 and in_lids:
                for dom_id, (cap_gbps, _) in cert_domains.items():
                    d_weights = dom_members.get(dom_id, {})
                    if in_lids.issubset(d_weights.keys()):
                        w_min = min(d_weights[lid] for lid in in_lids)
                        if w_min > 0.0:
                            op_strict_candidates.append((w_min * float(req_in)) / (cap_gbps * 1.0e3))
                if all(lid in cert_links for lid in in_lids):
                    sum_in_cap = sum(cert_links[lid][0] for lid in in_lids)
                    if sum_in_cap > 0.0:
                        op_strict_candidates.append(float(req_in) / (sum_in_cap * 1.0e3))

        # Global fabric cut and general topological partition cuts
        comp_global = int(cuts["global_bytes"])
        pair_mat: Optional[Dict[Tuple[int, int], int]] = cuts["pair_matrix"]
        all_ep_indices = tuple(range(len(fabric.endpoints)))

        for dom_id, (cap_gbps, _) in cert_domains.items():
            d_weights = dom_members.get(dom_id, {})
            d_lids = set(d_weights.keys()) & all_sup_lids
            if not d_lids:
                continue
            w_min = min(d_weights[lid] for lid in d_lids)
            if w_min <= 0.0:
                continue
            if all_sup_lids and all_sup_lids.issubset(d_lids) and comp_global > 0:
                op_strict_candidates.append((w_min * float(comp_global)) / (cap_gbps * 1.0e3))
                continue

            # Partition cut proof: remove `d_lids` from directed graph; any flow between distinct
            # connected components of the remaining graph MUST cross `dom_id` at least once!
            rem_edges = [
                (ep_to_idx[dl.source], ep_to_idx[dl.destination])
                for dl in supported_links
                if dl.link_id not in d_lids
            ]
            comps = _connected_components(all_ep_indices, rem_edges)
            if len(comps) >= 2:
                comp_of: Dict[int, int] = {}
                for c_idx, c_nodes in enumerate(comps):
                    for nd in c_nodes:
                        comp_of[nd] = c_idx
                if pair_mat is not None:
                    cross_bytes = sum(
                        bval
                        for (s_rk, d_rk), bval in pair_mat.items()
                        if comp_of[s_rk] != comp_of[d_rk]
                    )
                    if cross_bytes > 0:
                        op_strict_candidates.append((w_min * float(cross_bytes)) / (cap_gbps * 1.0e3))
                elif sem.collective_kind == "broadcast" and sem.root_rank is not None:
                    root_c = comp_of[sem.root_rank]
                    if any(comp_of[r] != root_c for r in sem.ranks):
                        op_strict_candidates.append(
                            (w_min * float(sem.effective_payload_bytes)) / (cap_gbps * 1.0e3)
                        )
                elif sem.collective_kind == "reduce" and sem.root_rank is not None:
                    root_c = comp_of[sem.root_rank]
                    if any(comp_of[r] != root_c for r in sem.ranks):
                        op_strict_candidates.append(
                            (w_min * float(sem.effective_payload_bytes)) / (cap_gbps * 1.0e3)
                        )

        if op_strict_candidates:
            l_op_strict = max(op_strict_candidates)
            if l_plan_strict is not None:
                l_op_strict = min(l_op_strict, l_plan_strict)
        elif comp_global == 0:
            l_op_strict = 0.0

    assumptions: List[str] = [f"transport_mode={plan.transport_mode}"]
    if l_plan_strict is None:
        assumptions.append(
            "Strict lower bound is None because FabricProfile declares no certified capacity limits on active resources."
        )

    cert = BoundCertificate(
        strict_bound_us=l_plan_strict,
        empirical_ref_us=l_emp_cut,
        dominant_strict_term_id=dom_strict_id,
        dominant_empirical_term_id=dom_emp_id,
        terms=tuple(terms),
        certificate_status=cert_status,
        assumptions=tuple(assumptions),
        evidence_ids=_dedup_strings(all_eids),
    )
    return l_plan_strict, l_op_strict, l_emp_cut, cert_status, cert


def _extract_curve_rows_from_profile(
    fabric: FabricProfile,
    curve_key: str,
) -> Tuple[Tuple[Mapping[str, Any], ...], Tuple[str, ...]]:
    ev = fabric.measured_service_curves.get(curve_key)
    if ev is None or ev.support != "supported" or ev.status in ("unknown", "invalid"):
        return (), ()
    val = ev.value
    if isinstance(val, CurvePayload):
        rows = tuple(r for r in val.rows if isinstance(r, Mapping))
        return rows, ev.evidence_ids
    if isinstance(val, Mapping) and isinstance(val.get("rows"), (list, tuple)):
        rows = tuple(r for r in val["rows"] if isinstance(r, Mapping))
        return rows, ev.evidence_ids
    return (), ev.evidence_ids


def _interp_time_vs_bytes(
    points: Sequence[Tuple[float, float]],
    query_bytes: float,
    *,
    alpha_floor_us: float,
    asymptotic_gbps: Optional[float] = None,
) -> Tuple[float, str]:
    """Piecewise-linear interpolation of `median_us` vs `bytes` (`T(M) = alpha + M / B`).

    Returns `(predicted_us, coverage_status)` flagging `'extrapolated'` outside `[B_min, B_max]`.
    """
    sorted_pts = sorted((float(b), float(t)) for b, t in points if b > 0.0 and t > 0.0)
    if not sorted_pts:
        bw = asymptotic_gbps if (asymptotic_gbps is not None and asymptotic_gbps > 0.0) else 10.0
        return alpha_floor_us + query_bytes / (bw * 1.0e3), "analytical_fallback"

    merged: List[Tuple[float, float]] = []
    idx = 0
    while idx < len(sorted_pts):
        b0 = sorted_pts[idx][0]
        ts = [sorted_pts[idx][1]]
        idx += 1
        while idx < len(sorted_pts) and math.isclose(sorted_pts[idx][0], b0, rel_tol=1e-9, abs_tol=1.0):
            ts.append(sorted_pts[idx][1])
            idx += 1
        merged.append((b0, sum(ts) / float(len(ts))))

    b_min, t_min = merged[0]
    b_max, t_max = merged[-1]

    for bp, tp in merged:
        if math.isclose(query_bytes, bp, rel_tol=1e-9, abs_tol=0.5):
            return tp, "covered"

    if query_bytes < b_min:
        a0 = min(t_min, max(0.0, alpha_floor_us))
        slope = max(0.0, (t_min - a0) / b_min)
        return a0 + query_bytes * slope, "extrapolated"

    if query_bytes > b_max:
        max_obs_gbps = b_max / (t_max * 1.0e3)
        tail_gbps = (
            asymptotic_gbps
            if (asymptotic_gbps is not None and asymptotic_gbps > 0.0)
            else max_obs_gbps
        )
        return t_max + (query_bytes - b_max) / (tail_gbps * 1.0e3), "extrapolated"

    for i in range(len(merged) - 1):
        ba, ta = merged[i]
        bb, tb = merged[i + 1]
        if ba <= query_bytes <= bb:
            span = bb - ba
            if span <= 0.0:
                return ta, "interpolated"
            frac = (query_bytes - ba) / span
            return ta + frac * (tb - ta), "interpolated"

    return t_max, "interpolated"


def _mechanism_matches(row_mech: str, transport_family: str) -> bool:
    low = row_mech.strip().lower()
    if transport_family == "dma":
        return "dma" in low or low in ("ce", "copy_engine")
    return "cu" in low or "remote_store" in low or "kernel" in low or "sm" in low


def _lookup_mode_alpha_and_bw(
    fabric: FabricProfile,
    transport_family: str,
    *,
    bidirectional: bool = False,
    striped: bool = False,
) -> Tuple[Optional[float], Optional[float], Tuple[str, ...]]:
    for tm in fabric.transport_modes:
        if tm.support != "supported" or tm.status in ("unknown", "invalid"):
            continue
        low = tm.mode_id.lower()
        try:
            fam = _classify_transport_family(tm.mode_id)
        except ValueError:
            continue
        if fam != transport_family:
            continue
        is_tm_striped = "striped" in low
        is_tm_bidir = "bidirectional" in low or "tx_rx" in low
        if striped and is_tm_striped:
            return tm.alpha_us, tm.sustained_GBps, tm.evidence_ids
        if not striped and not is_tm_striped and (is_tm_bidir == bidirectional):
            return tm.alpha_us, tm.sustained_GBps, tm.evidence_ids
    return None, None, ()


def _evaluate_f1_pair_time_us(
    src_ep: str,
    dst_ep: str,
    msg_bytes: float,
    reverse_bytes: float,
    endpoint_is_duplex: bool,
    transport_family: str,
    fabric: FabricProfile,
    direct_map: Mapping[Tuple[str, str], DirectedLink],
    f1_uni_index: Mapping[Tuple[str, str], List[Tuple[float, float]]],
    f1_uni_eids: Tuple[str, ...],
    f1_bi_index: Mapping[Tuple[str, str], List[Tuple[float, float]]],
    f1_bi_eids: Tuple[str, ...],
) -> Tuple[float, float, str, Tuple[str, ...]]:
    """Evaluate single directed link `(src_ep -> dst_ep)` latency `(time_us, alpha_us, coverage, eids)`."""
    dl = direct_map.get((src_ep, dst_ep))
    tm_uni_alpha, tm_uni_bw, tm_uni_eids = _lookup_mode_alpha_and_bw(
        fabric, transport_family, bidirectional=False, striped=False
    )
    tm_bi_alpha, tm_bi_bw, tm_bi_eids = _lookup_mode_alpha_and_bw(
        fabric, transport_family, bidirectional=True, striped=False
    )

    dl_alpha = float(dl.alpha_us) if (dl is not None and _is_pos_finite(dl.alpha_us)) else None
    dl_bw = float(dl.sustained_GBps) if (dl is not None and _is_pos_finite(dl.sustained_GBps)) else None

    uni_alpha = (
        float(tm_uni_alpha)
        if _is_pos_finite(tm_uni_alpha)
        else (dl_alpha if dl_alpha is not None else 10.0)
    )
    if transport_family == "dma" and dl_alpha is not None:
        uni_alpha = dl_alpha

    uni_asym_bw = (
        dl_bw
        if (transport_family == "dma" and dl_bw is not None)
        else (float(tm_uni_bw) if _is_pos_finite(tm_uni_bw) else dl_bw)
    )
    bi_alpha = float(tm_bi_alpha) if _is_pos_finite(tm_bi_alpha) else uni_alpha
    bi_asym_bw = float(tm_bi_bw) if _is_pos_finite(tm_bi_bw) else uni_asym_bw

    uni_pts = f1_uni_index.get((src_ep, dst_ep), [])
    bi_pts = f1_bi_index.get((src_ep, dst_ep), [])

    eids: List[str] = []
    if dl is not None:
        eids.extend(dl.evidence_ids)

    if reverse_bytes > 0.0 and bi_pts:
        eids.extend(f1_bi_eids or tm_bi_eids)
        m_small = min(msg_bytes, reverse_bytes)
        t_bi, cov_bi = _interp_time_vs_bytes(
            bi_pts, m_small, alpha_floor_us=bi_alpha, asymptotic_gbps=bi_asym_bw
        )
        if msg_bytes > m_small:
            if uni_pts:
                eids.extend(f1_uni_eids)
                t_u_hi, cov_hi = _interp_time_vs_bytes(
                    uni_pts, msg_bytes, alpha_floor_us=uni_alpha, asymptotic_gbps=uni_asym_bw
                )
                t_u_lo, _ = _interp_time_vs_bytes(
                    uni_pts, m_small, alpha_floor_us=uni_alpha, asymptotic_gbps=uni_asym_bw
                )
                t_total = t_bi + max(0.0, t_u_hi - t_u_lo)
                return t_total, bi_alpha, _worst_coverage([cov_bi, cov_hi]), _dedup_strings(eids)
            bw_u = uni_asym_bw if (uni_asym_bw is not None and uni_asym_bw > 0.0) else 10.0
            return t_bi + (msg_bytes - m_small) / (bw_u * 1.0e3), bi_alpha, cov_bi, _dedup_strings(eids)
        return t_bi, bi_alpha, cov_bi, _dedup_strings(eids)

    if uni_pts:
        eids.extend(f1_uni_eids or tm_uni_eids)
        t_uni, cov_uni = _interp_time_vs_bytes(
            uni_pts, msg_bytes, alpha_floor_us=uni_alpha, asymptotic_gbps=uni_asym_bw
        )
        # If endpoint is simultaneously transmitting to one peer and receiving from another (e.g. Ring step),
        # apply measured duplex bandwidth ratio without adding artificial host benchmark setup latency.
        if endpoint_is_duplex and reverse_bytes <= 0.0:
            uni_max_bw = uni_pts[-1][0] / (uni_pts[-1][1] * 1.0e3)
            if bi_pts:
                bi_max_bw = bi_pts[-1][0] / (bi_pts[-1][1] * 1.0e3)
                eids.extend(f1_bi_eids)
            elif bi_asym_bw is not None and uni_asym_bw is not None and uni_asym_bw > 0.0:
                bi_max_bw = bi_asym_bw
            else:
                bi_max_bw = uni_max_bw
            duplex_ratio = min(1.0, max(0.5, bi_max_bw / max(1e-9, uni_max_bw)))
            data_part = max(0.0, t_uni - uni_alpha)
            t_adj = uni_alpha + data_part / duplex_ratio
            return t_adj, uni_alpha, cov_uni, _dedup_strings(eids)
        return t_uni, uni_alpha, cov_uni, _dedup_strings(eids)

    # Analytical fallback from TransportMode / DirectedLink when F1 curves are absent
    use_bi = reverse_bytes > 0.0
    alpha_fb = bi_alpha if use_bi else uni_alpha
    bw_fb = bi_asym_bw if (use_bi and bi_asym_bw is not None) else uni_asym_bw
    if endpoint_is_duplex and not use_bi and bi_asym_bw is not None:
        bw_fb = bi_asym_bw
    eids.extend(tm_bi_eids if use_bi else tm_uni_eids)
    eff_bw = bw_fb if (bw_fb is not None and bw_fb > 0.0) else 10.0
    return alpha_fb + msg_bytes / (eff_bw * 1.0e3), alpha_fb, "analytical_fallback", _dedup_strings(eids)


def _resolve_f2_representative_root(
    endpoint: str,
    available_roots: Set[str],
    locality_groups_ep: Sequence[Sequence[str]],
) -> Optional[str]:
    if not available_roots:
        return None
    if endpoint in available_roots:
        return endpoint
    for grp in locality_groups_ep:
        if endpoint in grp:
            for cand in grp:
                if cand in available_roots:
                    return cand
    return sorted(available_roots)[0]


def _evaluate_f2_degree_time_us(
    endpoint: str,
    total_bytes: float,
    degree_k: int,
    transport_family: str,
    is_fanout: bool,
    f2_rows: Sequence[Mapping[str, Any]],
    f2_eids: Tuple[str, ...],
    locality_groups_ep: Sequence[Sequence[str]],
    base_single_alpha_us: float,
    min_f1_bytes: Optional[float],
) -> Optional[Tuple[float, float, str, Tuple[str, ...]]]:
    """Evaluate `f2_multi_peer_fanout` (`k_out >= 2`) or `f2_multi_peer_fanin` (`k_in >= 2`) service time."""
    if not f2_rows or degree_k < 2:
        return None

    bw_key = "aggregate_bout_gbps" if is_fanout else "aggregate_bin_gbps"
    mech_rows = [
        r
        for r in f2_rows
        if _mechanism_matches(str(r.get("mechanism", "")), transport_family)
        and isinstance(r.get("peer_count_k"), int)
        and _is_pos_finite(r.get("median_us"))
        and _is_pos_finite(r.get(bw_key))
    ]
    if not mech_rows:
        return None

    avail_roots = {str(r["root"]) for r in mech_rows if "root" in r}
    rep_root = _resolve_f2_representative_root(endpoint, avail_roots, locality_groups_ep)
    root_rows = [r for r in mech_rows if str(r.get("root", rep_root)) == rep_root]
    if not root_rows:
        root_rows = mech_rows

    avail_ks = sorted({int(r["peer_count_k"]) for r in root_rows})
    max_k = avail_ks[-1]
    k_extrap = degree_k > max_k
    k_eff = min(degree_k, max_k)
    if k_eff not in avail_ks:
        k_eff = min(avail_ks, key=lambda cand: abs(cand - k_eff))

    k_rows = [r for r in root_rows if int(r["peer_count_k"]) == k_eff]
    pts: List[Tuple[float, float]] = []
    max_agg_bw = 0.0
    for r in k_rows:
        med_us = float(r["median_us"])
        agg_bw = float(r[bw_key])
        b_tot = (
            float(r["total_bytes"])
            if _is_pos_finite(r.get("total_bytes"))
            else agg_bw * med_us * 1.0e3
        )
        pts.append((b_tot, med_us))
        max_agg_bw = max(max_agg_bw, agg_bw)

    pts.sort(key=lambda item: item[0])
    # Anchor small-message multi-peer startup: DMA enqueues `k` async peer copies while CU kernel launches once
    alpha_multi = (
        base_single_alpha_us * min(float(degree_k), 6.0)
        if (is_fanout and transport_family == "dma")
        else base_single_alpha_us * (1.0 + 0.15 * float(degree_k - 1))
    )

    b_min_f2, t_min_f2 = pts[0]
    b_max_f2, t_max_f2 = pts[-1]

    for bp, tp in pts:
        if math.isclose(total_bytes, bp, rel_tol=1e-6, abs_tol=64.0):
            cov = "extrapolated" if k_extrap else ("covered" if rep_root == endpoint else "interpolated")
            return tp, min(tp, alpha_multi), cov, f2_eids

    if total_bytes > b_max_f2:
        t_pred = t_max_f2 + (total_bytes - b_max_f2) / (max_agg_bw * 1.0e3)
        return t_pred, alpha_multi, "extrapolated", f2_eids

    if total_bytes < b_min_f2:
        a0 = min(t_min_f2 * 0.85, alpha_multi)
        slope = max(0.0, (t_min_f2 - a0) / b_min_f2)
        t_pred = a0 + total_bytes * slope
        per_peer_b = total_bytes / float(max(1, degree_k))
        is_below_f1 = min_f1_bytes is not None and per_peer_b < min_f1_bytes
        cov = "extrapolated" if (k_extrap or is_below_f1) else "interpolated"
        return t_pred, a0, cov, f2_eids

    t_interp, cov_i = _interp_time_vs_bytes(
        pts, total_bytes, alpha_floor_us=alpha_multi, asymptotic_gbps=max_agg_bw
    )
    cov_final = "extrapolated" if k_extrap else cov_i
    return t_interp, min(t_interp, alpha_multi), cov_final, f2_eids


def _evaluate_f2_striped_duplex_us(
    egress_bytes: float,
    ingress_bytes: float,
    k_out: int,
    k_in: int,
    transport_family: str,
    f2_striped_rows: Sequence[Mapping[str, Any]],
    f2_striped_eids: Tuple[str, ...],
    max_measured_k: int,
    unidir_fanout_us: Optional[float] = None,
) -> Optional[Tuple[float, float, str, Tuple[str, ...]]]:
    """Evaluate simultaneous multi-peer TX + RX contention from `f2_striped_bidirectional_tx_rx`."""
    if not f2_striped_rows or k_out < 2 or k_in < 2 or egress_bytes <= 0.0 or ingress_bytes <= 0.0:
        return None
    mech_rows = [
        r
        for r in f2_striped_rows
        if _mechanism_matches(str(r.get("mechanism", "")), transport_family)
        and _is_pos_finite(r.get("per_gpu_tx_bytes"))
        and _is_pos_finite(r.get("median_us"))
    ]
    if not mech_rows:
        return None

    pts: List[Tuple[float, float]] = []
    max_egress_bw = 0.0
    for r in mech_rows:
        tx_b = float(r["per_gpu_tx_bytes"])
        med_us = float(r["median_us"])
        eg_bw = (
            float(r["per_gpu_egress_gbps"])
            if _is_pos_finite(r.get("per_gpu_egress_gbps"))
            else tx_b / (med_us * 1.0e3)
        )
        pts.append((tx_b, med_us))
        max_egress_bw = max(max_egress_bw, eg_bw)

    pts.sort(key=lambda item: item[0])
    min_alpha = pts[0][1] * 0.85

    b_min_s, t_min_s = pts[0]
    b_max_s, t_max_s = pts[-1]
    k_extrap = k_out > max_measured_k or k_in > max_measured_k

    if egress_bytes < b_min_s:
        a0 = min_alpha * max(0.15, egress_bytes / b_min_s)
        t_striped_eg = a0 + egress_bytes * max(0.0, (t_min_s - min_alpha) / b_min_s)
        cov = (
            "extrapolated"
            if (k_extrap or (egress_bytes / float(max(k_out, k_in))) < 4096.0)
            else "interpolated"
        )
    elif egress_bytes > b_max_s:
        t_striped_eg = t_max_s + (egress_bytes - b_max_s) / (max_egress_bw * 1.0e3)
        a0 = min_alpha
        cov = "extrapolated"
    else:
        t_striped_eg, cov_i = _interp_time_vs_bytes(
            pts, egress_bytes, alpha_floor_us=min_alpha, asymptotic_gbps=max_egress_bw
        )
        a0 = min(t_striped_eg, min_alpha)
        cov = "extrapolated" if k_extrap else cov_i

    rx_overlap_frac = min(1.0, ingress_bytes / max(1.0, egress_bytes))
    if unidir_fanout_us is not None and unidir_fanout_us > 0.0:
        duplex_penalty = max(0.0, t_striped_eg - unidir_fanout_us)
        t_eff = unidir_fanout_us + rx_overlap_frac * duplex_penalty
    else:
        t_eff = rx_overlap_frac * t_striped_eg
    return t_eff, rx_overlap_frac * a0, cov, f2_striped_eids


def evaluate_collective_plan(
    plan: AlgorithmicTransferPlan,
    fabric: FabricProfile,
    *,
    round_sync_overhead_us: float = 0.0,
) -> CollectiveEvaluation:
    """Evaluate Layer C physical routing, strict lower bounds, and empirical `T_comm_us` for `plan`."""
    if not isinstance(plan, AlgorithmicTransferPlan):
        raise TypeError("plan must be an AlgorithmicTransferPlan")
    if not isinstance(fabric, FabricProfile):
        raise TypeError("fabric must be a FabricProfile")
    if not _is_nonneg_finite(round_sync_overhead_us):
        raise ValueError(f"round_sync_overhead_us must be finite and >= 0, got {round_sync_overhead_us!r}")

    route = route_transfer_plan(plan, fabric)
    l_plan_strict, l_op_strict, l_emp_cut, cert_status, bound_cert = _evaluate_strict_and_empirical_cuts(
        plan, route, fabric
    )

    if route.support_status != "supported":
        return CollectiveEvaluation(
            plan=plan,
            route_traffic=route,
            T_comm_us=None,
            L_plan_strict_us=l_plan_strict,
            L_op_strict_us=l_op_strict,
            L_plan_empirical_cut_us=l_emp_cut,
            certificate_status=cert_status,
            bound_certificate=bound_cert,
            round_breakdowns=(),
            bottleneck_resource="unsupported_route_or_transport",
            effective_egress_gbps=None,
            effective_bus_bandwidth_gbps=None,
            cluster_aggregate_gbps=None,
            support_status="unsupported",
            coverage_status="unsupported",
            evidence_status="unsupported",
            evidence_ids=bound_cert.evidence_ids,
            assumptions=bound_cert.assumptions,
            limitations=(route.unsupported_reason or "Unsupported route or transport mode.",),
        )

    t_fam = plan.transport_family
    direct_map = _build_supported_link_map(fabric)

    # Index empirical curves from FabricProfile
    f1_uni_key = "f1_unidirectional_dma" if t_fam == "dma" else "f1_unidirectional_cu"
    f1_bi_key = "f1_bidirectional_dma" if t_fam == "dma" else "f1_bidirectional_cu"
    f1_uni_rows, f1_uni_eids = _extract_curve_rows_from_profile(fabric, f1_uni_key)
    f1_bi_rows, f1_bi_eids = _extract_curve_rows_from_profile(fabric, f1_bi_key)
    f2_out_rows, f2_out_eids = _extract_curve_rows_from_profile(fabric, "f2_multi_peer_fanout")
    f2_in_rows, f2_in_eids = _extract_curve_rows_from_profile(fabric, "f2_multi_peer_fanin")
    f2_str_rows, f2_str_eids = _extract_curve_rows_from_profile(fabric, "f2_striped_bidirectional_tx_rx")

    # Optional F3 collective round-sync curve support when present
    extra_f3_sync_us = 0.0
    f3_eids: List[str] = []
    for c_key, ev_c in fabric.measured_service_curves.items():
        if c_key.startswith("f3") and ev_c.support == "supported" and isinstance(ev_c.value, Mapping):
            raw_sync = ev_c.value.get("round_sync_us", ev_c.value.get("barrier_us"))
            if _is_pos_finite(raw_sync):
                extra_f3_sync_us = max(extra_f3_sync_us, float(raw_sync))
                f3_eids.extend(ev_c.evidence_ids)

    f1_uni_index: Dict[Tuple[str, str], List[Tuple[float, float]]] = {}
    all_f1_sizes: List[float] = []
    for r in f1_uni_rows:
        if "src" in r and "dst" in r and _is_pos_finite(r.get("message_bytes")) and _is_pos_finite(r.get("median_us")):
            mb = float(r["message_bytes"])
            f1_uni_index.setdefault((str(r["src"]), str(r["dst"])), []).append((mb, float(r["median_us"])))
            all_f1_sizes.append(mb)

    f1_bi_index: Dict[Tuple[str, str], List[Tuple[float, float]]] = {}
    for r in f1_bi_rows:
        if "src" in r and "dst" in r and _is_pos_finite(r.get("message_bytes")) and _is_pos_finite(r.get("median_us")):
            f1_bi_index.setdefault((str(r["src"]), str(r["dst"])), []).append(
                (float(r["message_bytes"]), float(r["median_us"]))
            )

    min_f1_bytes = min(all_f1_sizes) if all_f1_sizes else None
    max_measured_k = max(
        [int(r["peer_count_k"]) for r in (f2_out_rows + f2_in_rows) if isinstance(r.get("peer_count_k"), int)]
        or [max(1, len(fabric.endpoints) - 1)]
    )

    all_ep_ranks = tuple(range(len(fabric.endpoints)))
    loc_groups_idx = discover_locality_groups(all_ep_ranks, fabric)
    loc_groups_ep = tuple(tuple(fabric.endpoints[i] for i in grp) for grp in loc_groups_idx)

    tm_alpha, _, _ = _lookup_mode_alpha_and_bw(fabric, t_fam, bidirectional=False, striped=False)
    default_single_alpha = float(tm_alpha) if _is_pos_finite(tm_alpha) else 10.0

    cd_by_id = {cd.domain_id: cd for cd in fabric.contention_domains}
    has_f2_fanout = bool(f2_out_rows)
    has_f2_fanin = bool(f2_in_rows)

    round_breakdowns: List[RoundServiceBreakdown] = []
    round_covs: List[str] = []
    all_eids: List[str] = list(bound_cert.evidence_ids) + f3_eids
    total_comm_us = 0.0
    dominant_resource = "none"
    dominant_round_us = -1.0

    for s_idx, rd in enumerate(plan.rounds):
        routed_s = route.routed_rounds[s_idx]
        if not routed_s:
            rb_empty = RoundServiceBreakdown(
                round_index=s_idx,
                stage_label=rd.stage_label or f"round_{s_idx}",
                active_transfers=0,
                round_bytes=0,
                max_fanout_k=0,
                max_fanin_k=0,
                is_duplex=False,
                alpha_round_us=0.0,
                round_time_us=0.0,
                bottleneck_resource="idle",
                coverage_status="covered",
                evidence_ids=(),
            )
            round_breakdowns.append(rb_empty)
            continue

        r_lvol = route.round_link_volumes_bytes[s_idx]
        r_dvol = route.round_domain_volumes_bytes[s_idx]

        out_peers_ep: Dict[str, Set[str]] = {}
        in_peers_ep: Dict[str, Set[str]] = {}
        b_out_ep: Dict[str, float] = {}
        b_in_ep: Dict[str, float] = {}
        pair_vol_ep: Dict[Tuple[str, str], float] = {}

        for lid, x_val in r_lvol.items():
            if x_val <= 0:
                continue
            dl_obj = next((d for d in fabric.directed_links if d.link_id == lid), None)
            if dl_obj is None:
                continue
            s_ep, d_ep = dl_obj.source, dl_obj.destination
            out_peers_ep.setdefault(s_ep, set()).add(d_ep)
            in_peers_ep.setdefault(d_ep, set()).add(s_ep)
            b_out_ep[s_ep] = b_out_ep.get(s_ep, 0.0) + float(x_val)
            b_in_ep[d_ep] = b_in_ep.get(d_ep, 0.0) + float(x_val)
            pair_vol_ep[(s_ep, d_ep)] = pair_vol_ep.get((s_ep, d_ep), 0.0) + float(x_val)

        max_k_out = max((len(v) for v in out_peers_ep.values()), default=0)
        max_k_in = max((len(v) for v in in_peers_ep.values()), default=0)
        any_duplex = any(
            (ep in out_peers_ep and ep in in_peers_ep)
            for ep in set(out_peers_ep.keys()) | set(in_peers_ep.keys())
        )

        candidates: List[Tuple[float, float, str, str, Tuple[str, ...]]] = []

        # 1. Per-link pairwise service times `T_link(u -> v)`
        for (s_ep, d_ep), m_bytes in pair_vol_ep.items():
            rev_bytes = pair_vol_ep.get((d_ep, s_ep), 0.0)
            ep_dup = (s_ep in in_peers_ep) or (d_ep in out_peers_ep)
            t_l, a_l, cov_l, eids_l = _evaluate_f1_pair_time_us(
                s_ep,
                d_ep,
                m_bytes,
                rev_bytes,
                ep_dup,
                t_fam,
                fabric,
                direct_map,
                f1_uni_index,
                f1_uni_eids,
                f1_bi_index,
                f1_bi_eids,
            )
            dl_hit = direct_map.get((s_ep, d_ep))
            lid_label = dl_hit.link_id if dl_hit is not None else f"{s_ep}->{d_ep}"
            candidates.append((t_l, a_l, f"link:{lid_label}", cov_l, eids_l))

        # 2. Multi-peer sender egress fan-out `T_egress(u)` (`k_out >= 2`)
        fanout_us_by_ep: Dict[str, float] = {}
        for s_ep, dst_set in out_peers_ep.items():
            k_out = len(dst_set)
            if k_out >= 2:
                f2_out_res = _evaluate_f2_degree_time_us(
                    s_ep,
                    b_out_ep[s_ep],
                    k_out,
                    t_fam,
                    True,
                    f2_out_rows,
                    f2_out_eids,
                    loc_groups_ep,
                    default_single_alpha,
                    min_f1_bytes,
                )
                if f2_out_res is not None:
                    t_eg, a_eg, cov_eg, eids_eg = f2_out_res
                    fanout_us_by_ep[s_ep] = t_eg
                    candidates.append((t_eg, a_eg, f"egress_fanout:{s_ep}(k={k_out})", cov_eg, eids_eg))

        # 3. Multi-peer receiver ingress fan-in `T_ingress(v)` (`k_in >= 2`)
        for d_ep, src_set in in_peers_ep.items():
            k_in = len(src_set)
            if k_in >= 2:
                f2_in_res = _evaluate_f2_degree_time_us(
                    d_ep,
                    b_in_ep[d_ep],
                    k_in,
                    t_fam,
                    False,
                    f2_in_rows,
                    f2_in_eids,
                    loc_groups_ep,
                    default_single_alpha,
                    min_f1_bytes,
                )
                if f2_in_res is not None:
                    t_in, a_in, cov_in, eids_in = f2_in_res
                    candidates.append((t_in, a_in, f"ingress_fanin:{d_ep}(k={k_in})", cov_in, eids_in))

        # 4. Simultaneous multi-peer duplex TX+RX contention (`f2_striped_bidirectional_tx_rx`)
        for ep in sorted(set(out_peers_ep.keys()) & set(in_peers_ep.keys())):
            ko = len(out_peers_ep[ep])
            ki = len(in_peers_ep[ep])
            if ko >= 2 and ki >= 2:
                str_res = _evaluate_f2_striped_duplex_us(
                    b_out_ep[ep],
                    b_in_ep[ep],
                    ko,
                    ki,
                    t_fam,
                    f2_str_rows,
                    f2_str_eids,
                    max_measured_k,
                    unidir_fanout_us=fanout_us_by_ep.get(ep),
                )
                if str_res is not None:
                    t_st, a_st, cov_st, eids_st = str_res
                    candidates.append((t_st, a_st, f"striped_duplex:{ep}(ko={ko},ki={ki})", cov_st, eids_st))

        # 5. Contention-domain sustained/certified capacity floors (inter-group bridges, bisection, measured domains)
        for dom_id, vol in r_dvol.items():
            if vol <= 0.0:
                continue
            cd = cd_by_id.get(dom_id)
            if cd is None:
                continue
            # Do not clamp un-swept inferred endpoint proxies when dedicated F2 curves model fan-out/fan-in
            if cd.kind == "endpoint_egress" and cd.status == "inferred" and has_f2_fanout:
                continue
            if cd.kind == "endpoint_ingress" and cd.status == "inferred" and has_f2_fanin:
                continue
            eff_cap = (
                float(cd.sustained_capacity_GBps)
                if _is_pos_finite(cd.sustained_capacity_GBps)
                else (float(cd.certified_capacity_GBps) if _is_pos_finite(cd.certified_capacity_GBps) else None)
            )
            if eff_cap is not None and eff_cap > 0.0:
                t_dom = default_single_alpha + float(vol) / (eff_cap * 1.0e3)
                cov_dom = "interpolated" if (f1_uni_rows or f2_out_rows or f2_str_rows) else "analytical_fallback"
                candidates.append((t_dom, default_single_alpha, f"domain:{dom_id}", cov_dom, cd.evidence_ids))

        # Ensure per-round strict bound is never violated when certified capacities exist
        for dom_id, vol in r_dvol.items():
            if vol <= 0.0:
                continue
            cd = cd_by_id.get(dom_id)
            if cd is not None and _is_pos_finite(cd.certified_capacity_GBps):
                t_cert_d = float(vol) / (float(cd.certified_capacity_GBps) * 1.0e3)
                candidates.append((t_cert_d, 0.0, f"certified_domain:{dom_id}", "covered", cd.evidence_ids))
        for lid, x_val in r_lvol.items():
            if x_val <= 0:
                continue
            dl_c = next((d for d in fabric.directed_links if d.link_id == lid), None)
            if dl_c is not None and _is_pos_finite(dl_c.certified_max_GBps):
                t_cert_l = float(x_val) / (float(dl_c.certified_max_GBps) * 1.0e3)
                candidates.append((t_cert_l, 0.0, f"certified_link:{lid}", "covered", dl_c.evidence_ids))

        win_t, win_alpha, win_res, _, _ = max(candidates, key=lambda item: item[0])
        merged_round_cov = _worst_coverage([c[3] for c in candidates])
        r_eids: List[str] = []
        for c in candidates:
            r_eids.extend(c[4])
        all_eids.extend(r_eids)

        sync_add = float(round_sync_overhead_us) + extra_f3_sync_us
        final_round_t = win_t + sync_add
        final_alpha = win_alpha + sync_add
        total_comm_us += final_round_t
        round_covs.append(merged_round_cov)

        if final_round_t > dominant_round_us:
            dominant_round_us = final_round_t
            dominant_resource = win_res

        round_breakdowns.append(
            RoundServiceBreakdown(
                round_index=s_idx,
                stage_label=rd.stage_label or f"round_{s_idx}",
                active_transfers=len(routed_s),
                round_bytes=sum(rt.bytes_sent for rt in routed_s),
                max_fanout_k=max_k_out,
                max_fanin_k=max_k_in,
                is_duplex=any_duplex,
                alpha_round_us=final_alpha,
                round_time_us=final_round_t,
                bottleneck_resource=win_res,
                coverage_status=merged_round_cov,
                evidence_ids=_dedup_strings(r_eids),
            )
        )

    # Guarantee T_comm_us >= L_plan_strict_us across multi-round aggregation
    if l_plan_strict is not None and total_comm_us < l_plan_strict:
        total_comm_us = l_plan_strict
        if bound_cert.dominant_strict_term_id is not None:
            dominant_resource = bound_cert.dominant_strict_term_id

    overall_cov = _worst_coverage(round_covs)
    ev_status = _coverage_to_evidence_status(overall_cov)

    max_rank_tx = max(plan.tx_bytes_by_rank.values()) if plan.tx_bytes_by_rank else 0
    if total_comm_us > 0.0:
        eff_egress_gbps: Optional[float] = float(max_rank_tx) / (total_comm_us * 1.0e3)
        cluster_agg_gbps: Optional[float] = float(plan.total_tx_bytes) / (total_comm_us * 1.0e3)
        if plan.semantic is not None:
            p_b = float(plan.semantic.effective_payload_bytes)
            n_rk = float(plan.semantic.num_ranks)
            kind = plan.collective_kind
            if kind == "allreduce":
                bus_bytes = 2.0 * (n_rk - 1.0) / n_rk * p_b
            elif kind in ("allgather", "reducescatter", "alltoall"):
                bus_bytes = (n_rk - 1.0) / n_rk * p_b if p_b > 0 else float(max_rank_tx)
            elif kind in ("broadcast", "reduce"):
                bus_bytes = p_b
            else:
                bus_bytes = float(max_rank_tx)
            eff_bus_gbps: Optional[float] = bus_bytes / (total_comm_us * 1.0e3)
        else:
            eff_bus_gbps = eff_egress_gbps
    else:
        eff_egress_gbps = 0.0
        eff_bus_gbps = 0.0
        cluster_agg_gbps = 0.0

    limitations: List[str] = []
    if l_plan_strict is None:
        limitations.append(
            "L_plan_strict_us and L_op_strict_us are None because FabricProfile provides empirical measurements without certified upper-bound capacities."
        )
    if overall_cov in ("extrapolated", "analytical_fallback"):
        limitations.append(
            f"Communication prediction required {overall_cov} outside directly measured F1/F2 service curve coordinates."
        )

    return CollectiveEvaluation(
        plan=plan,
        route_traffic=route,
        T_comm_us=total_comm_us,
        L_plan_strict_us=l_plan_strict,
        L_op_strict_us=l_op_strict,
        L_plan_empirical_cut_us=l_emp_cut,
        certificate_status=cert_status,
        bound_certificate=bound_cert,
        round_breakdowns=tuple(round_breakdowns),
        bottleneck_resource=dominant_resource,
        effective_egress_gbps=eff_egress_gbps,
        effective_bus_bandwidth_gbps=eff_bus_gbps,
        cluster_aggregate_gbps=cluster_agg_gbps,
        support_status="supported",
        coverage_status=overall_cov,
        evidence_status=ev_status,
        evidence_ids=_dedup_strings(all_eids),
        assumptions=bound_cert.assumptions,
        limitations=tuple(limitations),
    )


def simulate_collective(
    semantic: SemanticTraffic,
    fabric: FabricProfile,
    *,
    candidate_plans: Optional[Sequence[AlgorithmicTransferPlan]] = None,
    transport_modes: Sequence[str] = ("dma", "cu"),
    round_sync_overhead_us: float = 0.0,
) -> Tuple[CollectiveEvaluation, Tuple[CollectiveEvaluation, ...]]:
    """Evaluate all candidate collective plans and deterministically select the fastest supported plan."""
    plans = (
        tuple(candidate_plans)
        if candidate_plans is not None
        else enumerate_collective_plans(semantic, fabric, transport_modes=transport_modes)
    )
    if not plans:
        raise ValueError("No candidate plans available for simulate_collective")

    evals = [
        evaluate_collective_plan(p, fabric, round_sync_overhead_us=round_sync_overhead_us)
        for p in plans
    ]
    ranked = sorted(
        evals,
        key=lambda ev: (
            0 if ev.support_status == "supported" else 1,
            float(ev.T_comm_us) if ev.T_comm_us is not None else float("inf"),
            ev.plan.num_rounds,
            ev.plan.total_tx_bytes,
            ev.plan.plan_id,
        ),
    )
    return ranked[0], tuple(ranked)


# ============================================================================
# 4. Compute-Comm Overlap & Chunked Pipeline Model (Sections 7.3 - 7.4)
# ============================================================================


@dataclass(frozen=True)
class ContentionModel:
    """Concurrent local compute + fabric communication contention model parameterized by F4 5-timings."""

    comm_cu_fraction: float = 0.0
    hbm_interference_factor: float = 0.0
    launch_serialization_us: float = 0.0
    comm_under_compute_slowdown: float = 0.0
    dma_hbm_interference_factor: Optional[float] = None
    evidence_ids: Tuple[str, ...] = ()
    notes: str = ""

    def __post_init__(self) -> None:
        if not _is_nonneg_finite(self.comm_cu_fraction) or self.comm_cu_fraction >= 1.0:
            raise ValueError(
                f"comm_cu_fraction must satisfy 0.0 <= comm_cu_fraction < 1.0, got {self.comm_cu_fraction!r}"
            )
        if not _is_nonneg_finite(self.hbm_interference_factor):
            raise ValueError(
                f"hbm_interference_factor must be finite and >= 0.0, got {self.hbm_interference_factor!r}"
            )
        if not _is_nonneg_finite(self.launch_serialization_us):
            raise ValueError(
                f"launch_serialization_us must be finite and >= 0.0, got {self.launch_serialization_us!r}"
            )
        if not _is_nonneg_finite(self.comm_under_compute_slowdown):
            raise ValueError(
                f"comm_under_compute_slowdown must be finite and >= 0.0, got {self.comm_under_compute_slowdown!r}"
            )
        if self.dma_hbm_interference_factor is not None and not _is_nonneg_finite(
            self.dma_hbm_interference_factor
        ):
            raise ValueError(
                f"dma_hbm_interference_factor must be None or >= 0.0, got {self.dma_hbm_interference_factor!r}"
            )
        object.__setattr__(self, "evidence_ids", _dedup_strings(self.evidence_ids))

    @classmethod
    def from_f4_measurements(
        cls,
        records: Sequence[Mapping[str, Any]],
        *,
        evidence_ids: Sequence[str] = (),
    ) -> "ContentionModel":
        """Fit conservative contention parameters from F4 5-timing tuples `(T_G_solo, T_C_solo, T_G_conc, T_C_conc, T_joint)`."""
        if not records:
            raise ValueError("from_f4_measurements requires at least one F4 measurement record")

        fitted_cu_fracs: List[float] = [0.0]
        fitted_cu_hbm_ifs: List[float] = []
        fitted_dma_hbm_ifs: List[float] = []
        fitted_comm_slows: List[float] = [0.0]
        fitted_launch_sers: List[float] = [0.0]
        eids: List[str] = list(evidence_ids)

        def _get_timing(rec: Mapping[str, Any], keys: Tuple[str, ...]) -> float:
            for k in keys:
                if k in rec and _is_pos_finite(rec[k]):
                    return float(rec[k])
            raise ValueError(f"F4 record missing positive timing among {keys}: {rec!r}")

        parsed: List[Tuple[float, float, float, float, float, bool, bool]] = []
        for rec in records:
            t_g_solo = _get_timing(rec, ("T_G_solo", "T_G_solo_us", "compute_solo_us"))
            t_c_solo = _get_timing(rec, ("T_C_solo", "T_C_solo_us", "comm_solo_us"))
            t_g_conc = _get_timing(rec, ("T_G_conc", "T_G_conc_us", "compute_conc_us"))
            t_c_conc = _get_timing(rec, ("T_C_conc", "T_C_conc_us", "comm_conc_us"))
            t_joint = _get_timing(rec, ("T_joint", "T_joint_us", "joint_us"))

            raw_mode = str(rec.get("transport_mode", rec.get("mechanism", "cu")))
            is_cu = _classify_transport_family(raw_mode) == "cu"
            raw_regime = str(
                rec.get("compute_regime", rec.get("control_kind", rec.get("regime", "compute_heavy")))
            ).lower()
            is_hbm_control = any(tok in raw_regime for tok in ("hbm", "mem", "stream", "bw", "bandwidth"))
            if isinstance(rec.get("evidence_ids"), Iterable) and not isinstance(
                rec.get("evidence_ids"), (str, bytes)
            ):
                eids.extend(str(x) for x in rec["evidence_ids"])

            parsed.append((t_g_solo, t_c_solo, t_g_conc, t_c_conc, t_joint, is_cu, is_hbm_control))

        # Pass 1: Extract CU fraction strictly from compute-heavy CU records
        for t_g_solo, t_c_solo, t_g_conc, t_c_conc, t_joint, is_cu, is_hbm in parsed:
            t_ov = max(1e-9, min(t_g_conc, t_c_conc))
            if is_cu and not is_hbm:
                # Work conservation during overlap window: (1 - f_cu) * t_ov + (t_g_conc - t_ov) = t_g_solo
                f_cu = max(0.0, (t_g_conc - t_g_solo) / t_ov)
                fitted_cu_fracs.append(min(0.95, f_cu))
            if not is_hbm:
                c_slow = max(0.0, (t_c_conc - t_c_solo) / t_ov)
                fitted_comm_slows.append(c_slow)
            ser_us = max(0.0, t_joint - max(t_g_conc, t_c_conc))
            # Bound launch serialization by serial excess if record has measurement noise
            fitted_launch_sers.append(ser_us)

        comm_cu_frac = max(fitted_cu_fracs)

        # Pass 2: Extract HBM interference factor from HBM-heavy control records after discounting CU share
        for t_g_solo, t_c_solo, t_g_conc, t_c_conc, _, is_cu, is_hbm in parsed:
            if not is_hbm:
                continue
            t_ov = max(1e-9, min(t_g_conc, t_c_conc))
            eff_cu_f = comm_cu_frac if is_cu else 0.0
            # Effective progress rate r_G during t_ov: r_G * t_ov + (t_g_conc - t_ov) = t_g_solo
            r_g_obs = max(0.05, min(1.0, 1.0 - max(0.0, t_g_conc - t_g_solo) / t_ov))
            # r_G = (1 - eff_cu_f) / (1 + hbm_if) => hbm_if = (1 - eff_cu_f) / r_G - 1
            hbm_if_g = max(0.0, (1.0 - eff_cu_f) / r_g_obs - 1.0)
            r_c_obs = max(0.05, min(1.0, 1.0 - max(0.0, t_c_conc - t_c_solo) / t_ov))
            hbm_if_c = max(0.0, 1.0 / r_c_obs - 1.0 - max(fitted_comm_slows))
            if is_cu:
                fitted_cu_hbm_ifs.append(max(hbm_if_g, hbm_if_c))
            else:
                fitted_dma_hbm_ifs.append(max(hbm_if_g, hbm_if_c))

        all_hbm_ifs = fitted_cu_hbm_ifs + fitted_dma_hbm_ifs
        hbm_if = max(all_hbm_ifs) if all_hbm_ifs else 0.0
        dma_hbm_if = max(fitted_dma_hbm_ifs) if fitted_dma_hbm_ifs else None

        return cls(
            comm_cu_fraction=comm_cu_frac,
            hbm_interference_factor=hbm_if,
            launch_serialization_us=max(fitted_launch_sers),
            comm_under_compute_slowdown=max(fitted_comm_slows),
            dma_hbm_interference_factor=dma_hbm_if,
            evidence_ids=_dedup_strings(eids),
            notes=f"fitted_from_{len(records)}_f4_records",
        )

    @classmethod
    def from_fabric_profile(cls, fabric: FabricProfile) -> "ContentionModel":
        """Extract `ContentionModel` from optional `f4_*` curves in `FabricProfile`, or conservative defaults."""
        f4_records: List[Mapping[str, Any]] = []
        eids: List[str] = []
        for c_key, ev in fabric.measured_service_curves.items():
            if not c_key.lower().startswith("f4") or ev.support != "supported":
                continue
            eids.extend(ev.evidence_ids)
            if isinstance(ev.value, CurvePayload):
                f4_records.extend(r for r in ev.value.rows if isinstance(r, Mapping))
            elif isinstance(ev.value, Mapping):
                if isinstance(ev.value.get("rows"), (list, tuple)):
                    f4_records.extend(r for r in ev.value["rows"] if isinstance(r, Mapping))
                elif all(k in ev.value for k in ("comm_cu_fraction", "hbm_interference_factor")):
                    return cls(
                        comm_cu_fraction=float(ev.value["comm_cu_fraction"]),
                        hbm_interference_factor=float(ev.value["hbm_interference_factor"]),
                        launch_serialization_us=float(ev.value.get("launch_serialization_us", 0.0)),
                        comm_under_compute_slowdown=float(ev.value.get("comm_under_compute_slowdown", 0.0)),
                        evidence_ids=_dedup_strings(eids),
                        notes=f"loaded_from_{c_key}",
                    )
        if f4_records:
            return cls.from_f4_measurements(f4_records, evidence_ids=eids)
        return cls(
            comm_cu_fraction=0.125,
            hbm_interference_factor=0.20,
            launch_serialization_us=2.0,
            comm_under_compute_slowdown=0.05,
            notes="portable_default_uncalibrated_f4",
        )


@dataclass(frozen=True)
class ConcurrentPairResult:
    """Concurrent `(compute, communication)` pair evaluation supporting both attribute access and 3-tuple unpacking."""

    T_G_solo_us: float
    T_C_solo_us: float
    T_G_conc_us: float
    T_C_conc_us: float
    T_joint_us: float
    overlap_window_us: float
    compute_progress_rate: float
    comm_progress_rate: float

    @property
    def T_G_conc(self) -> float:
        return self.T_G_conc_us

    @property
    def T_C_conc(self) -> float:
        return self.T_C_conc_us

    @property
    def T_joint(self) -> float:
        return self.T_joint_us

    def __iter__(self) -> Iterator[float]:
        yield self.T_G_conc_us
        yield self.T_C_conc_us
        yield self.T_joint_us

    def __len__(self) -> int:
        return 3

    def __getitem__(self, index: int) -> float:
        return (self.T_G_conc_us, self.T_C_conc_us, self.T_joint_us)[index]


def _regime_hbm_weight(compute_regime: str) -> float:
    low = compute_regime.strip().lower()
    if any(tok in low for tok in ("hbm", "memory", "mem", "stream", "bandwidth", "bw")):
        return 1.0
    if any(tok in low for tok in ("mixed", "balanced")):
        return 0.5
    if any(tok in low for tok in ("compute", "math", "alu", "matrix", "gemm", "latency")):
        return 0.0
    raise ValueError(
        f"Unsupported compute_regime {compute_regime!r}; expected 'compute_bound'/'compute_heavy', 'mixed', or 'memory_bound'/'hbm_heavy'"
    )


def evaluate_concurrent_pair(
    compute_time_us: float,
    comm_time_us: float,
    compute_regime: str = "compute_bound",
    transport_mode: str = "dma",
    contention: ContentionModel = ContentionModel(),
) -> ConcurrentPairResult:
    """Evaluate concurrent execution of one compute stage and one communication stage.

    Strictly satisfies:
      `max(T_G_solo, T_C_solo) <= T_joint <= T_G_solo + T_C_solo + launch_serialization_us`.
    """
    if not _is_nonneg_finite(compute_time_us):
        raise ValueError(f"compute_time_us must be finite and >= 0, got {compute_time_us!r}")
    if not _is_nonneg_finite(comm_time_us):
        raise ValueError(f"comm_time_us must be finite and >= 0, got {comm_time_us!r}")
    if not isinstance(contention, ContentionModel):
        raise TypeError("contention must be a ContentionModel")

    t_g = float(compute_time_us)
    t_c = float(comm_time_us)
    w_hbm = _regime_hbm_weight(compute_regime)
    is_cu = _classify_transport_family(transport_mode) == "cu"

    if t_g <= 0.0:
        return ConcurrentPairResult(0.0, t_c, 0.0, t_c, t_c, 0.0, 1.0, 1.0)
    if t_c <= 0.0:
        return ConcurrentPairResult(t_g, 0.0, t_g, 0.0, t_g, 0.0, 1.0, 1.0)

    alpha_cu = contention.comm_cu_fraction if is_cu else 0.0
    eff_hbm_if = (
        contention.dma_hbm_interference_factor
        if (not is_cu and contention.dma_hbm_interference_factor is not None)
        else contention.hbm_interference_factor
    )

    r_g_raw = max(0.05, (1.0 - alpha_cu) / (1.0 + w_hbm * eff_hbm_if))
    r_c_raw = max(0.05, 1.0 / (1.0 + contention.comm_under_compute_slowdown + w_hbm * eff_hbm_if))

    # Non-thrashing processor/bandwidth sharing guarantee: combined progress rate >= 1.0 (serial rate)
    if r_g_raw + r_c_raw < 1.0:
        norm = 1.0 / (r_g_raw + r_c_raw)
        r_g = min(1.0, r_g_raw * norm)
        r_c = min(1.0, r_c_raw * norm)
    else:
        r_g = min(1.0, r_g_raw)
        r_c = min(1.0, r_c_raw)

    t_finish_g_if_both = t_g / r_g
    t_finish_c_if_both = t_c / r_c

    if t_finish_g_if_both <= t_finish_c_if_both:
        t_ov = t_finish_g_if_both
        t_g_conc = t_ov
        rem_c = max(0.0, t_c - r_c * t_ov)
        t_c_conc = t_ov + rem_c
    else:
        t_ov = t_finish_c_if_both
        t_c_conc = t_ov
        rem_g = max(0.0, t_g - r_g * t_ov)
        t_g_conc = t_ov + rem_g

    # Guard numerical precision so T_conc <= T_G_solo + T_C_solo strictly holds
    serial_sum = t_g + t_c
    t_g_conc = min(serial_sum, max(t_g, t_g_conc))
    t_c_conc = min(serial_sum, max(t_c, t_c_conc))
    t_joint = min(
        serial_sum + contention.launch_serialization_us,
        max(t_g_conc, t_c_conc) + contention.launch_serialization_us,
    )
    t_joint = max(max(t_g, t_c), t_joint)

    return ConcurrentPairResult(
        T_G_solo_us=t_g,
        T_C_solo_us=t_c,
        T_G_conc_us=t_g_conc,
        T_C_conc_us=t_c_conc,
        T_joint_us=t_joint,
        overlap_window_us=min(t_g_conc, t_c_conc),
        compute_progress_rate=r_g,
        comm_progress_rate=r_c,
    )


@dataclass(frozen=True)
class ChunkedOverlapResult:
    """Apples-to-apples comparison of unchunked serial, chunked serial, and overlapped pipeline schedules."""

    pattern: str
    chunk_count_H: int
    compute_regime: str
    transport_mode: str
    T_serial_unchunked_us: float
    T_serial_chunked_us: float
    T_overlapped_us: float
    chunking_tax_us: float
    overlap_gain_vs_chunked_us: float
    net_speedup_vs_unchunked: float
    net_speedup_vs_serial_chunked: float
    stage_breakdowns: Tuple[Mapping[str, Any], ...]


def evaluate_chunked_overlap(
    pattern: str,
    chunk_count_H: int,
    chunk_compute_times_us: Sequence[float],
    chunk_comm_times_us: Sequence[float],
    compute_regime: str = "compute_bound",
    transport_mode: str = "dma",
    contention: ContentionModel = ContentionModel(),
    *,
    unchunked_compute_us: Optional[float] = None,
    unchunked_comm_us: Optional[float] = None,
    chunk_launch_overhead_us: float = 0.0,
) -> ChunkedOverlapResult:
    """Evaluate `T_serial_unchunked_us`, `T_serial_chunked_us`, and `T_overlapped_us` for `H`-chunk pipelining."""
    if pattern not in SUPPORTED_OVERLAP_PATTERNS:
        raise ValueError(
            f"Unsupported pattern {pattern!r}; expected one of {SUPPORTED_OVERLAP_PATTERNS}"
        )
    if not _is_nonneg_int(chunk_count_H) or chunk_count_H < 1:
        raise ValueError(f"chunk_count_H must be an int >= 1, got {chunk_count_H!r}")
    if len(chunk_compute_times_us) != chunk_count_H or len(chunk_comm_times_us) != chunk_count_H:
        raise ValueError(
            f"chunk_compute_times_us ({len(chunk_compute_times_us)}) and chunk_comm_times_us "
            f"({len(chunk_comm_times_us)}) must both have length chunk_count_H={chunk_count_H}"
        )
    if not _is_nonneg_finite(chunk_launch_overhead_us):
        raise ValueError(f"chunk_launch_overhead_us must be >= 0, got {chunk_launch_overhead_us!r}")

    comp_chunks = [float(x) for x in chunk_compute_times_us]
    comm_chunks = [float(x) for x in chunk_comm_times_us]
    if any(not _is_nonneg_finite(x) for x in comp_chunks + comm_chunks):
        raise ValueError("All chunk compute and comm times must be finite and >= 0")

    _ = _regime_hbm_weight(compute_regime)
    _ = _classify_transport_family(transport_mode)

    base_unchunked_comp = float(unchunked_compute_us) if unchunked_compute_us is not None else sum(comp_chunks)
    base_unchunked_comm = float(unchunked_comm_us) if unchunked_comm_us is not None else sum(comm_chunks)
    if not (_is_nonneg_finite(base_unchunked_comp) and _is_nonneg_finite(base_unchunked_comm)):
        raise ValueError("unchunked_compute_us and unchunked_comm_us must be finite and >= 0")

    t_serial_unchunked = base_unchunked_comp + base_unchunked_comm
    extra_chunk_launches_us = float(chunk_count_H - 1) * float(chunk_launch_overhead_us)
    t_serial_chunked = sum(comp_chunks) + sum(comm_chunks) + extra_chunk_launches_us

    stages: List[Mapping[str, Any]] = []
    if chunk_count_H == 1:
        if pattern == "row_parallel_gemm_ar":
            stages.append(
                MappingProxyType(
                    {
                        "stage_index": 0,
                        "kind": "prologue_compute",
                        "compute_chunk": 0,
                        "comm_chunk": None,
                        "time_us": comp_chunks[0],
                    }
                )
            )
            stages.append(
                MappingProxyType(
                    {
                        "stage_index": 1,
                        "kind": "epilogue_comm",
                        "compute_chunk": None,
                        "comm_chunk": 0,
                        "time_us": comm_chunks[0],
                    }
                )
            )
        else:
            stages.append(
                MappingProxyType(
                    {
                        "stage_index": 0,
                        "kind": "prologue_comm",
                        "compute_chunk": None,
                        "comm_chunk": 0,
                        "time_us": comm_chunks[0],
                    }
                )
            )
            stages.append(
                MappingProxyType(
                    {
                        "stage_index": 1,
                        "kind": "epilogue_compute",
                        "compute_chunk": 0,
                        "comm_chunk": None,
                        "time_us": comp_chunks[0],
                    }
                )
            )
        t_overlapped = comp_chunks[0] + comm_chunks[0]
    elif pattern == "row_parallel_gemm_ar":
        # Stage 0: compute[0]
        # Stages h = 1..H-1: concurrent(compute[h], comm[h-1]) + chunk_launch_overhead_us
        # Stage H: comm[H-1]
        t_overlapped = comp_chunks[0]
        stages.append(
            MappingProxyType(
                {
                    "stage_index": 0,
                    "kind": "prologue_compute",
                    "compute_chunk": 0,
                    "comm_chunk": None,
                    "time_us": comp_chunks[0],
                }
            )
        )
        for h in range(1, chunk_count_H):
            pair = evaluate_concurrent_pair(
                comp_chunks[h], comm_chunks[h - 1], compute_regime, transport_mode, contention
            )
            st_us = pair.T_joint_us + float(chunk_launch_overhead_us)
            t_overlapped += st_us
            stages.append(
                MappingProxyType(
                    {
                        "stage_index": h,
                        "kind": "overlapped_compute_comm",
                        "compute_chunk": h,
                        "comm_chunk": h - 1,
                        "T_G_solo_us": pair.T_G_solo_us,
                        "T_C_solo_us": pair.T_C_solo_us,
                        "T_G_conc_us": pair.T_G_conc_us,
                        "T_C_conc_us": pair.T_C_conc_us,
                        "time_us": st_us,
                    }
                )
            )
        t_overlapped += comm_chunks[chunk_count_H - 1]
        stages.append(
            MappingProxyType(
                {
                    "stage_index": chunk_count_H,
                    "kind": "epilogue_comm",
                    "compute_chunk": None,
                    "comm_chunk": chunk_count_H - 1,
                    "time_us": comm_chunks[chunk_count_H - 1],
                }
            )
        )
    else:
        # `ag_col_parallel_gemm`:
        # Stage 0: comm[0]
        # Stages h = 1..H-1: concurrent(compute[h-1], comm[h]) + chunk_launch_overhead_us
        # Stage H: compute[H-1]
        t_overlapped = comm_chunks[0]
        stages.append(
            MappingProxyType(
                {
                    "stage_index": 0,
                    "kind": "prologue_comm",
                    "compute_chunk": None,
                    "comm_chunk": 0,
                    "time_us": comm_chunks[0],
                }
            )
        )
        for h in range(1, chunk_count_H):
            pair = evaluate_concurrent_pair(
                comp_chunks[h - 1], comm_chunks[h], compute_regime, transport_mode, contention
            )
            st_us = pair.T_joint_us + float(chunk_launch_overhead_us)
            t_overlapped += st_us
            stages.append(
                MappingProxyType(
                    {
                        "stage_index": h,
                        "kind": "overlapped_compute_comm",
                        "compute_chunk": h - 1,
                        "comm_chunk": h,
                        "T_G_solo_us": pair.T_G_solo_us,
                        "T_C_solo_us": pair.T_C_solo_us,
                        "T_G_conc_us": pair.T_G_conc_us,
                        "T_C_conc_us": pair.T_C_conc_us,
                        "time_us": st_us,
                    }
                )
            )
        t_overlapped += comp_chunks[chunk_count_H - 1]
        stages.append(
            MappingProxyType(
                {
                    "stage_index": chunk_count_H,
                    "kind": "epilogue_compute",
                    "compute_chunk": chunk_count_H - 1,
                    "comm_chunk": None,
                    "time_us": comp_chunks[chunk_count_H - 1],
                }
            )
        )

    speedup_unchunked = (t_serial_unchunked / t_overlapped) if t_overlapped > 0.0 else 1.0
    speedup_chunked = (t_serial_chunked / t_overlapped) if t_overlapped > 0.0 else 1.0

    return ChunkedOverlapResult(
        pattern=pattern,
        chunk_count_H=chunk_count_H,
        compute_regime=compute_regime,
        transport_mode=transport_mode,
        T_serial_unchunked_us=t_serial_unchunked,
        T_serial_chunked_us=t_serial_chunked,
        T_overlapped_us=t_overlapped,
        chunking_tax_us=t_serial_chunked - t_serial_unchunked,
        overlap_gain_vs_chunked_us=t_serial_chunked - t_overlapped,
        net_speedup_vs_unchunked=speedup_unchunked,
        net_speedup_vs_serial_chunked=speedup_chunked,
        stage_breakdowns=tuple(stages),
    )


@dataclass(frozen=True)
class TPChunkedSweepResult:
    """End-to-end TP GEMM + collective `H`-chunk sweep selecting optimal `H*`."""

    pattern: str
    split_axis: str
    optimal_H: int
    best_result: ChunkedOverlapResult
    results_by_H: Mapping[int, ChunkedOverlapResult]
    unchunked_compute_us: float
    unchunked_comm_us: float


def _slice_contraction_operator_spec(
    op: OperatorSpec,
    split_axis: str,
    chunk_dim: int,
    chunk_index: int,
) -> OperatorSpec:
    """Construct a real smaller `OperatorSpec` chunk along `'M'` or `'N'`."""
    if op.family not in ("contraction", "grouped_gemm", "quantized_gemm"):
        raise ValueError(f"Expected contraction-like OperatorSpec, got family={op.family!r}")
    if split_axis not in ("M", "N"):
        raise ValueError(f"split_axis must be 'M' or 'N', got {split_axis!r}")
    if chunk_dim < 1:
        raise ValueError(f"chunk_dim must be >= 1, got {chunk_dim}")

    orig_m = int(op.params.get("M", op.inputs[0].shape[0] if op.inputs[0].shape else 16))
    orig_k = int(op.params.get("K", op.inputs[0].shape[-1] if op.inputs[0].shape else 256))
    orig_n = int(op.params.get("N", op.outputs[0].shape[-1] if op.outputs[0].shape else 256))

    new_m = chunk_dim if split_axis == "M" else orig_m
    new_n = chunk_dim if split_axis == "N" else orig_n

    new_tensors: List[TensorSpec] = []
    in_idx = 0
    out_idx = 0
    for t in op.tensors:
        sh = list(t.shape)
        if t.is_input and not t.is_output:
            if in_idx == 0 and split_axis == "M" and len(sh) >= 1:
                sh[0] = new_m
            elif in_idx == 1 and split_axis == "N" and len(sh) >= 2:
                if sh[-1] == orig_n:
                    sh[-1] = new_n
                elif sh[0] == orig_n:
                    sh[0] = new_n
                else:
                    sh[-1] = new_n
            in_idx += 1
        elif t.is_output:
            if out_idx == 0 and len(sh) >= 2:
                if split_axis == "M":
                    sh[0] = new_m
                else:
                    sh[-1] = new_n
            out_idx += 1

        new_tensors.append(
            TensorSpec(
                name=t.name,
                shape=tuple(sh),
                dtype=t.dtype,
                strides=None,
                layout=t.layout,
                alignment_bytes=t.alignment_bytes,
                is_input=t.is_input,
                is_output=t.is_output,
                is_persistent_state=t.is_persistent_state,
            )
        )

    new_params = dict(op.params)
    new_params["M"] = new_m
    new_params["N"] = new_n
    new_params["K"] = orig_k
    new_comp_flops = (2 * new_m * new_n * orig_k) if op.compulsory_flops is not None else None

    return OperatorSpec(
        operator_id=f"{op.operator_id}_chunkH_{split_axis}{chunk_dim}_idx{chunk_index}",
        family=op.family,
        tensors=tuple(new_tensors),
        params=new_params,
        numerical_contract=op.numerical_contract,
        compulsory_flops=new_comp_flops,
        compulsory_read_bytes=None,
        compulsory_write_bytes=None,
    )


def _infer_regime_from_operator_result(comp_us: Optional[float], mem_us: Optional[float]) -> str:
    c_val = float(comp_us or 0.0)
    m_val = float(mem_us or 0.0)
    if m_val <= 0.0 and c_val <= 0.0:
        return "compute_bound"
    if m_val > c_val * 1.25:
        return "memory_bound"
    if c_val > m_val * 1.25:
        return "compute_bound"
    return "mixed"


def simulate_tp_chunked_overlap(
    op: OperatorSpec,
    hw: HardwareProfile,
    ctx: ExecutionContext,
    fabric: FabricProfile,
    ranks: Sequence[int],
    *,
    pattern: str = "row_parallel_gemm_ar",
    candidate_H_values: Sequence[int] = (1, 2, 3, 4, 8),
    split_axis: Optional[str] = None,
    collective_kind: Optional[str] = None,
    collective_builder: Optional[Callable[[SemanticTraffic], AlgorithmicTransferPlan]] = None,
    transport_mode: str = "dma",
    contention: Optional[ContentionModel] = None,
    compute_regime: Optional[str] = None,
    chunk_compute_evaluator: Optional[Callable[[OperatorSpec], float]] = None,
    chunk_launch_overhead_us: float = 0.0,
) -> TPChunkedSweepResult:
    """Split a TP contraction `OperatorSpec` and its paired collective into `H` real chunks and select optimal `H*`."""
    if pattern not in SUPPORTED_OVERLAP_PATTERNS:
        raise ValueError(f"Unsupported pattern {pattern!r}")
    if not candidate_H_values:
        raise ValueError("candidate_H_values must be non-empty")

    axis = split_axis if split_axis is not None else "M"
    if axis not in ("M", "N"):
        raise ValueError(f"split_axis must be 'M' or 'N', got {axis!r}")

    eff_coll_kind = (
        collective_kind
        if collective_kind is not None
        else ("allreduce" if pattern == "row_parallel_gemm_ar" else "allgather")
    )
    eff_contention = contention if contention is not None else ContentionModel.from_fabric_profile(fabric)

    orig_m = int(op.params.get("M", op.inputs[0].shape[0] if op.inputs[0].shape else 16))
    orig_k = int(op.params.get("K", op.inputs[0].shape[-1] if op.inputs[0].shape else 256))
    orig_n = int(op.params.get("N", op.outputs[0].shape[-1] if op.outputs[0].shape else 256))
    full_dim = orig_m if axis == "M" else orig_n

    # 1. Evaluate unchunked GEMM via `op_sim.predict.simulate` (or caller evaluator)
    if chunk_compute_evaluator is not None:
        unchunked_comp_us = float(chunk_compute_evaluator(op))
        inferred_regime = compute_regime or "compute_bound"
    else:
        full_op_res = simulate(op, hw, ctx)
        if full_op_res.T_hw_attainable_us is None:
            raise ValueError(f"Unchunked OperatorSpec {op.operator_id!r} unsupported on target HardwareProfile")
        unchunked_comp_us = float(full_op_res.T_hw_attainable_us)
        inferred_regime = compute_regime or _infer_regime_from_operator_result(
            full_op_res.resource_usage.compute_time_us,
            full_op_res.resource_usage.memory_time_us,
        )

    # 2. Determine full collective payload bytes matching tensor dimensions & dtype
    comm_dtype = (
        op.numerical_contract.output_dtype
        if pattern == "row_parallel_gemm_ar"
        else op.numerical_contract.compute_dtype
    )
    elem_bytes = max(1, dtype_bitwidth(comm_dtype) // 8)
    full_comm_bytes = (
        orig_m * orig_n * elem_bytes
        if pattern == "row_parallel_gemm_ar"
        else orig_m * orig_k * elem_bytes
    )

    norm_ranks = tuple(int(r) for r in ranks)

    def _eval_comm_bytes(payload_b: int) -> float:
        sem = SemanticTraffic(
            collective_kind=eff_coll_kind,
            ranks=norm_ranks,
            payload_bytes_per_rank=payload_b,
            dtype=comm_dtype,
        )
        if collective_builder is not None:
            c_plan = collective_builder(sem)
        elif eff_coll_kind in ("allreduce", "allgather", "reducescatter"):
            c_plan = build_ring_plan(sem, transport_mode=transport_mode)
        else:
            c_plan = build_direct_mesh_plan(sem, transport_mode=transport_mode)
        ev = evaluate_collective_plan(c_plan, fabric)
        if ev.T_comm_us is None:
            raise ValueError(f"Collective plan {c_plan.plan_id!r} unsupported on FabricProfile")
        return float(ev.T_comm_us)

    unchunked_comm_us = _eval_comm_bytes(full_comm_bytes)
    comp_dim_cache: Dict[int, float] = {full_dim: unchunked_comp_us}
    comm_byte_cache: Dict[int, float] = {full_comm_bytes: unchunked_comm_us}

    results_by_h: Dict[int, ChunkedOverlapResult] = {}
    for h_val in candidate_H_values:
        if h_val < 1 or h_val > full_dim:
            continue
        dim_slices = _partition_bytes(full_dim, h_val)
        c_comp_times: List[float] = []
        c_comm_times: List[float] = []

        for idx_c, d_slice in enumerate(dim_slices):
            if d_slice not in comp_dim_cache:
                sub_op = _slice_contraction_operator_spec(op, axis, d_slice, idx_c)
                if chunk_compute_evaluator is not None:
                    comp_dim_cache[d_slice] = float(chunk_compute_evaluator(sub_op))
                else:
                    sub_res = simulate(sub_op, hw, ctx)
                    if sub_res.T_hw_attainable_us is None:
                        raise ValueError(f"Chunk OperatorSpec {sub_op.operator_id!r} unsupported")
                    comp_dim_cache[d_slice] = float(sub_res.T_hw_attainable_us)
            c_comp_times.append(comp_dim_cache[d_slice])

            if pattern == "row_parallel_gemm_ar":
                m_c = d_slice if axis == "M" else orig_m
                n_c = d_slice if axis == "N" else orig_n
                b_c = m_c * n_c * elem_bytes
            else:
                m_c = d_slice if axis == "M" else orig_m
                b_c = m_c * orig_k * elem_bytes

            if b_c not in comm_byte_cache:
                comm_byte_cache[b_c] = _eval_comm_bytes(b_c)
            c_comm_times.append(comm_byte_cache[b_c])

        results_by_h[h_val] = evaluate_chunked_overlap(
            pattern=pattern,
            chunk_count_H=h_val,
            chunk_compute_times_us=c_comp_times,
            chunk_comm_times_us=c_comm_times,
            compute_regime=inferred_regime,
            transport_mode=transport_mode,
            contention=eff_contention,
            unchunked_compute_us=unchunked_comp_us,
            unchunked_comm_us=unchunked_comm_us,
            chunk_launch_overhead_us=chunk_launch_overhead_us,
        )

    if not results_by_h:
        raise ValueError(f"No valid candidate H <= {full_dim} in {candidate_H_values!r}")

    opt_h = min(results_by_h.keys(), key=lambda h: (results_by_h[h].T_overlapped_us, h))
    return TPChunkedSweepResult(
        pattern=pattern,
        split_axis=axis,
        optimal_H=opt_h,
        best_result=results_by_h[opt_h],
        results_by_H=MappingProxyType(results_by_h),
        unchunked_compute_us=unchunked_comp_us,
        unchunked_comm_us=unchunked_comm_us,
    )


__all__ = [
    "SUPPORTED_ALGORITHM_FAMILIES",
    "SUPPORTED_COLLECTIVE_KINDS",
    "SUPPORTED_OVERLAP_PATTERNS",
    "AlgorithmicTransferPlan",
    "ChunkedOverlapResult",
    "CollectiveEvaluation",
    "CommunicationRound",
    "ConcurrentPairResult",
    "ContentionModel",
    "DirectedTransfer",
    "FabricTransferEstimate",
    "PhysicalRouteTraffic",
    "RoundServiceBreakdown",
    "RoutedTransfer",
    "SemanticTraffic",
    "TPChunkedSweepResult",
    "build_binomial_tree_plan",
    "build_direct_mesh_plan",
    "build_double_binary_tree_plan",
    "build_hierarchical_plan",
    "build_ring_plan",
    "build_scatter_allgather_plan",
    "discover_locality_groups",
    "enumerate_collective_plans",
    "evaluate_chunked_overlap",
    "evaluate_collective_plan",
    "evaluate_concurrent_pair",
    "route_transfer_plan",
    "simulate_collective",
    "simulate_tp_chunked_overlap",
    "verify_layer_b_conservation",
]
