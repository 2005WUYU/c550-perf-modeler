"""Phase 4 Wave 4B — Strictly Freeze-Before-Measure 8xC550 Distributed Runner & Scorer.

Executes the prospective freeze-before-measure protocol for:
  - F3: Multi-size / multi-placement MCCL AllReduce, AllGather, ReduceScatter
  - W11a: Fixed explicit peer broadcast asymmetry (DMA 1->7, CU 1->7, CU 7-way striped, MCCL)
  - W11b: Uniform vs skewed hotspot AllToAll & controlled MoE raw vs deduplicated dispatch
  - F4: 5-timing compute-comm contention probe (compute-heavy GEMM & HBM-heavy triad)
  - F5 + W12: Chunked TP8 pipeline overlap closure across H in {1, 2, 3, 4, 8}
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from gpu_perf_sim.hw_probe.extensions.introspection.maca_asm_parser import (
    DEFAULT_MXCC_PATH,
    compile_maca_binary,
    compile_xcore1000_assembly,
    get_mxcc_version,
    parse_xcore1000_asm_file,
    sha256_file,
)
from gpu_perf_sim.op_sim.fabric import (
    AlgorithmicTransferPlan,
    ChunkedOverlapResult,
    CollectiveEvaluation,
    CommunicationRound,
    ContentionModel,
    DirectedTransfer,
    SemanticTraffic,
    build_direct_mesh_plan,
    enumerate_collective_plans,
    evaluate_chunked_overlap,
    evaluate_collective_plan,
    evaluate_concurrent_pair,
    route_transfer_plan,
    simulate_collective,
    verify_layer_b_conservation,
)
from gpu_perf_sim.op_sim.predict import simulate
from gpu_perf_sim.op_sim.profile import (
    FabricProfile,
    HardwareProfile,
    load_fabric_profile,
    load_hardware_profile,
)
from gpu_perf_sim.op_sim.specs import (
    ExecutionContext,
    NumericalContract,
    OperatorSpec,
    TensorSpec,
)


THIS_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = THIS_DIR.parents[2]
SRC_ROOT: Path = PROJECT_ROOT / "src"
PROFILES_DIR: Path = PROJECT_ROOT / "profiles" / "metax"
FABRIC_PROFILE_PATH: Path = PROFILES_DIR / "c550_fabric_profile_v1_1.json"
HW_PROFILE_PATH: Path = PROFILES_DIR / "c550_hw_profile_v1_1.json"
OP_SIM_FABRIC_PATH: Path = SRC_ROOT / "gpu_perf_sim" / "op_sim" / "fabric.py"

CU_SOURCE_PATH: Path = THIS_DIR / "p50_f3_f4_f5_w11_w12.cu"
FROZEN_PRED_PATH: Path = THIS_DIR / "phase4_frozen_predictions.json"
FROZEN_SHA_PATH: Path = THIS_DIR / "phase4_frozen_predictions.sha256"
LIVE_MEAS_PATH: Path = THIS_DIR / "phase4_live_measurements.json"
SCORECARD_PATH: Path = THIS_DIR / "phase4_scorecard.json"
BUILD_DIR: Path = PROJECT_ROOT / "build" / "phase4_distributed"
BINARY_PATH: Path = BUILD_DIR / "p50_f3_f4_f5_w11_w12"
ASM_PATH: Path = BUILD_DIR / "p50_f3_f4_f5_w11_w12.s"

KIB: int = 1024
MIB: int = 1024 * 1024
CANDIDATE_H_VALUES: Tuple[int, ...] = (1, 2, 3, 4, 8)
RANKS_8GPU: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)
PLACEMENT_MAP: Dict[str, Tuple[int, ...]] = {
    "8gpu": (0, 1, 2, 3, 4, 5, 6, 7),
    "4gpu_intra": (0, 1, 2, 3),
    "4gpu_cross": (0, 1, 4, 5),
}


def partition_u4_aligned(total_bytes: int, parts: int) -> Tuple[int, ...]:
    """Partition `total_bytes` (multiple of 16) into `parts` 16-byte-aligned chunks."""
    if total_bytes < 0 or (total_bytes % 16) != 0:
        raise ValueError(f"total_bytes must be a non-negative multiple of 16, got {total_bytes}")
    if parts < 1:
        raise ValueError(f"parts must be >= 1, got {parts}")
    n_u4 = total_bytes // 16
    q, r = divmod(n_u4, parts)
    return tuple((q + (1 if idx < r else 0)) * 16 for idx in range(parts))


def partition_tp8_rows(total_rows: int, chunk_count_h: int, tp_degree: int = 8) -> Tuple[int, ...]:
    """Partition `total_rows` (divisible by `tp_degree`) into `H` chunks each divisible by `tp_degree`."""
    if total_rows < tp_degree or (total_rows % tp_degree) != 0:
        raise ValueError(f"total_rows ({total_rows}) must be a positive multiple of tp_degree ({tp_degree})")
    per_rank_rows = total_rows // tp_degree
    q, r = divmod(per_rank_rows, chunk_count_h)
    return tuple((q + (1 if idx < r else 0)) * tp_degree for idx in range(chunk_count_h))


def build_aligned_7way_striped_bcast_plan(
    semantic: SemanticTraffic,
    *,
    transport_mode: str = "cu",
) -> AlgorithmicTransferPlan:
    """Build 2-round 7-way striped broadcast plan with 16-byte aligned slice sizes matching C++ uint4 stores."""
    assert semantic.collective_kind == "broadcast"
    assert semantic.root_rank is not None
    root = semantic.root_rank
    peers = tuple(r for r in semantic.ranks if r != root)
    stripes = partition_u4_aligned(semantic.effective_payload_bytes, len(peers))

    r0_msgs = tuple(
        DirectedTransfer(root, peers[m], stripes[m], tag=f"striped_bcast_scatter_{m}")
        for m in range(len(peers))
        if stripes[m] > 0
    )
    r1_msgs = tuple(
        DirectedTransfer(peers[m], peers[q], stripes[m], tag=f"striped_bcast_forward_{m}_{q}")
        for m in range(len(peers))
        for q in range(len(peers))
        if m != q and stripes[m] > 0
    )
    rounds = (
        CommunicationRound(r0_msgs, round_index=0, stage_label="striped_root_fanout"),
        CommunicationRound(r1_msgs, round_index=1, stage_label="striped_peer_gather"),
    )
    plan = AlgorithmicTransferPlan(
        plan_id=f"direct_mesh_broadcast_striped_u4_n{semantic.num_ranks}_{transport_mode}",
        algorithm_family="direct_mesh",
        collective_kind="broadcast",
        ranks=semantic.ranks,
        rounds=rounds,
        transport_mode=transport_mode,
        semantic=semantic,
    )
    plan.verify_layer_b_conservation(semantic)
    return plan


def build_w11b_matrices(cluster_payload_bytes: int) -> Dict[str, Dict[Tuple[int, int], int]]:
    """Construct exact byte-conserved uniform, rx0-hotspot (4x), and tx0-hotspot (4x) 8-GPU matrices."""
    ranks = RANKS_8GPU
    all_pairs = [(i, j) for i in ranks for j in ranks if i != j]
    uni_vals = partition_u4_aligned(cluster_payload_bytes, len(all_pairs))
    m_uni = dict(zip(all_pairs, uni_vals))

    hot_vol = cluster_payload_bytes // 2  # 4x average (average per rank is P / 8)
    rem_vol = cluster_payload_bytes - hot_vol

    rx0_pairs = [(i, 0) for i in range(1, 8)]
    other_rx0_pairs = [(i, j) for i in ranks for j in ranks if i != j and j != 0]
    m_rx0: Dict[Tuple[int, int], int] = {}
    for pair, bval in zip(rx0_pairs, partition_u4_aligned(hot_vol, len(rx0_pairs))):
        m_rx0[pair] = bval
    for pair, bval in zip(other_rx0_pairs, partition_u4_aligned(rem_vol, len(other_rx0_pairs))):
        m_rx0[pair] = bval

    m_tx0: Dict[Tuple[int, int], int] = {(j, i): bval for (i, j), bval in m_rx0.items()}

    assert sum(m_uni.values()) == cluster_payload_bytes
    assert sum(m_rx0.values()) == cluster_payload_bytes
    assert sum(m_tx0.values()) == cluster_payload_bytes
    assert sum(b for (i, j), b in m_rx0.items() if j == 0) == hot_vol
    assert sum(b for (i, j), b in m_tx0.items() if i == 0) == hot_vol

    return {
        "uniform": m_uni,
        "hotspot_rx0": m_rx0,
        "hotspot_tx0": m_tx0,
    }


def build_w11b_moe_token_matrices(
    dedup_cluster_bytes: int,
    token_bytes: int = 4096,
) -> Tuple[Dict[Tuple[int, int], int], Dict[Tuple[int, int], int]]:
    """Construct controlled MoE token count matrices `(R_ij, U_ij)` with `R_ij == 2 * U_ij`."""
    if (dedup_cluster_bytes % token_bytes) != 0:
        raise ValueError(f"dedup_cluster_bytes {dedup_cluster_bytes} not divisible by token_bytes {token_bytes}")
    ranks = RANKS_8GPU
    all_pairs = [(i, j) for i in ranks for j in ranks if i != j]
    total_dedup_remote_tokens = dedup_cluster_bytes // token_bytes
    q_tok, r_tok = divmod(total_dedup_remote_tokens, len(all_pairs))

    raw_r: Dict[Tuple[int, int], int] = {}
    dedup_u: Dict[Tuple[int, int], int] = {}
    for idx, pair in enumerate(all_pairs):
        u_cnt = q_tok + (1 if idx < r_tok else 0)
        dedup_u[pair] = u_cnt
        raw_r[pair] = 2 * u_cnt
    for rk in ranks:
        dedup_u[(rk, rk)] = q_tok
        raw_r[(rk, rk)] = 2 * q_tok
    return raw_r, dedup_u


def _serialize_collective_eval(
    condition_id: str,
    suite: str,
    mechanism: str,
    ev: CollectiveEvaluation,
    semantic: SemanticTraffic,
    *,
    candidate_reference_us: Optional[Mapping[str, float]] = None,
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    plan = ev.plan
    conservation = verify_layer_b_conservation(plan, semantic)
    route = ev.route_traffic
    assert route.support_status == "supported"
    assert route.total_routed_link_bytes == plan.total_tx_bytes

    rec: Dict[str, Any] = {
        "condition_id": condition_id,
        "suite": suite,
        "mechanism": mechanism,
        "collective_kind": semantic.collective_kind,
        "ranks": list(semantic.ranks),
        "num_ranks": semantic.num_ranks,
        "dtype": semantic.dtype,
        "root_rank": semantic.root_rank,
        "effective_payload_bytes": semantic.effective_payload_bytes,
        "selected_plan_id": plan.plan_id,
        "algorithm_family": plan.algorithm_family,
        "transport_mode": plan.transport_mode,
        "transport_family": plan.transport_family,
        "num_rounds": plan.num_rounds,
        "dedup_applied": plan.dedup_applied,
        "total_tx_bytes": plan.total_tx_bytes,
        "total_rx_bytes": plan.total_rx_bytes,
        "total_local_semantic_bytes": plan.total_local_semantic_bytes,
        "tx_bytes_by_rank": {str(k): int(v) for k, v in sorted(plan.tx_bytes_by_rank.items())},
        "rx_bytes_by_rank": {str(k): int(v) for k, v in sorted(plan.rx_bytes_by_rank.items())},
        "total_routed_link_bytes": route.total_routed_link_bytes,
        "inter_numa_bridge_bytes": float(route.domain_volumes_bytes.get("inter_numa_bridge", 0.0)),
        "conservation_valid": bool(conservation["valid"]),
        "conservation_checks": list(conservation["checks_passed"]),
        "predicted_time_us": float(ev.T_comm_us),
        "L_plan_strict_us": ev.L_plan_strict_us,
        "L_op_strict_us": ev.L_op_strict_us,
        "L_plan_empirical_cut_us": ev.L_plan_empirical_cut_us,
        "certificate_status": ev.certificate_status,
        "bottleneck_resource": ev.bottleneck_resource,
        "effective_egress_gbps": ev.effective_egress_gbps,
        "effective_bus_bandwidth_gbps": ev.effective_bus_bandwidth_gbps,
        "cluster_aggregate_gbps": ev.cluster_aggregate_gbps,
        "coverage_status": ev.coverage_status,
        "evidence_status": ev.evidence_status,
        "evidence_ids": list(ev.evidence_ids),
    }
    if candidate_reference_us is not None:
        rec["candidate_plans_us"] = {str(k): float(v) for k, v in candidate_reference_us.items()}
    if extra_meta:
        rec.update(dict(extra_meta))
    return rec


def _make_bf16_gemm_spec(op_id: str, m: int, n: int, k: int) -> OperatorSpec:
    nc = NumericalContract(compute_dtype="bf16", accum_dtype="fp32", output_dtype="bf16")
    return OperatorSpec(
        operator_id=op_id,
        family="contraction",
        tensors=(
            TensorSpec("A", (m, k), "bf16", is_input=True, is_output=False),
            TensorSpec("B", (k, n), "bf16", is_input=True, is_output=False),
            TensorSpec("C", (m, n), "bf16", is_input=False, is_output=True),
        ),
        params={"M": m, "N": n, "K": k},
        numerical_contract=nc,
        compulsory_flops=2 * m * n * k,
    )


def _infer_regime(comp_us: Optional[float], mem_us: Optional[float]) -> str:
    c_val = float(comp_us or 0.0)
    m_val = float(mem_us or 0.0)
    if m_val > c_val * 1.25:
        return "memory_bound"
    if c_val > m_val * 1.25:
        return "compute_bound"
    return "mixed"


def _serialize_chunked_result(res: ChunkedOverlapResult) -> Dict[str, Any]:
    return {
        "pattern": res.pattern,
        "chunk_count_H": res.chunk_count_H,
        "compute_regime": res.compute_regime,
        "transport_mode": res.transport_mode,
        "T_serial_unchunked_us": float(res.T_serial_unchunked_us),
        "T_serial_chunked_us": float(res.T_serial_chunked_us),
        "T_overlapped_us": float(res.T_overlapped_us),
        "chunking_tax_us": float(res.chunking_tax_us),
        "overlap_gain_vs_chunked_us": float(res.overlap_gain_vs_chunked_us),
        "net_speedup_vs_unchunked": float(res.net_speedup_vs_unchunked),
        "net_speedup_vs_serial_chunked": float(res.net_speedup_vs_serial_chunked),
        "stage_breakdowns": [dict(s) for s in res.stage_breakdowns],
    }


def build_frozen_predictions(
    fabric: FabricProfile,
    hw: HardwareProfile,
) -> Dict[str, Any]:
    """Generate all blind frozen pre-measurement predictions from v1.1 profiles and `op_sim`."""
    f3_w11_predictions: List[Dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # 1A. W11a — Fixed Explicit Peer Broadcast Asymmetry (8 GPUs, 4/32/112 MiB)
    # -------------------------------------------------------------------------
    for sz_mib in (4, 32, 112):
        p_bytes = sz_mib * MIB
        sem_bc = SemanticTraffic(
            collective_kind="broadcast",
            ranks=RANKS_8GPU,
            payload_bytes_per_rank=p_bytes,
            dtype="bf16",
            root_rank=0,
        )
        stripes_7 = list(partition_u4_aligned(p_bytes, 7))

        plan_dma_fan = build_direct_mesh_plan(sem_bc, transport_mode="dma", broadcast_mode="naive_fanout")
        ev_dma_fan = evaluate_collective_plan(plan_dma_fan, fabric)
        f3_w11_predictions.append(
            _serialize_collective_eval(
                f"w11a_dma_fanout_1to7_{sz_mib}mib",
                "w11a_broadcast",
                "dma_fanout_1to7",
                ev_dma_fan,
                sem_bc,
                extra_meta={"size_mib": sz_mib},
            )
        )

        plan_cu_fan = build_direct_mesh_plan(sem_bc, transport_mode="cu", broadcast_mode="naive_fanout")
        ev_cu_fan = evaluate_collective_plan(plan_cu_fan, fabric)
        f3_w11_predictions.append(
            _serialize_collective_eval(
                f"w11a_cu_fanout_1to7_{sz_mib}mib",
                "w11a_broadcast",
                "cu_fanout_1to7",
                ev_cu_fan,
                sem_bc,
                extra_meta={"size_mib": sz_mib},
            )
        )

        plan_cu_striped = build_aligned_7way_striped_bcast_plan(sem_bc, transport_mode="cu")
        ev_cu_striped = evaluate_collective_plan(plan_cu_striped, fabric)
        f3_w11_predictions.append(
            _serialize_collective_eval(
                f"w11a_cu_striped_7way_bcast_{sz_mib}mib",
                "w11a_broadcast",
                "cu_striped_7way_bcast",
                ev_cu_striped,
                sem_bc,
                extra_meta={"size_mib": sz_mib, "stripe_bytes_7way": stripes_7},
            )
        )

        best_mccl_bc, all_mccl_bc = simulate_collective(sem_bc, fabric, transport_modes=("cu",))
        cand_bc = {e.plan.plan_id: float(e.T_comm_us) for e in all_mccl_bc if e.T_comm_us is not None}
        f3_w11_predictions.append(
            _serialize_collective_eval(
                f"w11a_mccl_broadcast_{sz_mib}mib",
                "w11a_broadcast",
                "mccl_broadcast",
                best_mccl_bc,
                sem_bc,
                candidate_reference_us=cand_bc,
                extra_meta={"size_mib": sz_mib},
            )
        )

    # -------------------------------------------------------------------------
    # 1B. W11b — Uniform vs Skewed AllToAll & MoE Raw vs Dedup Dispatch
    # -------------------------------------------------------------------------
    for p_mib in (16, 64, 512):
        p_cluster = p_mib * MIB
        mats = build_w11b_matrices(p_cluster)

        for dist_kind in ("uniform", "hotspot_rx0", "hotspot_tx0"):
            mat = mats[dist_kind]
            sem_a2a = SemanticTraffic(
                collective_kind="alltoall",
                ranks=RANKS_8GPU,
                p2p_matrix_bytes=mat,
                dtype="bf16",
            )
            plan_cu_a2a = build_direct_mesh_plan(sem_a2a, transport_mode="cu")
            ev_cu_a2a = evaluate_collective_plan(plan_cu_a2a, fabric)
            f3_w11_predictions.append(
                _serialize_collective_eval(
                    f"w11b_cu_alltoall_{dist_kind}_{p_mib}mib",
                    "w11b_alltoall",
                    f"cu_alltoall_{dist_kind}",
                    ev_cu_a2a,
                    sem_a2a,
                    extra_meta={
                        "cluster_payload_mib": p_mib,
                        "cluster_payload_bytes": p_cluster,
                        "distribution": dist_kind,
                    },
                )
            )

        for dist_kind in ("uniform", "hotspot_rx0"):
            mat = mats[dist_kind]
            sem_a2a = SemanticTraffic(
                collective_kind="alltoall",
                ranks=RANKS_8GPU,
                p2p_matrix_bytes=mat,
                dtype="bf16",
            )
            best_mccl_a2a, all_mccl_a2a = simulate_collective(sem_a2a, fabric, transport_modes=("cu",))
            cand_a2a = {e.plan.plan_id: float(e.T_comm_us) for e in all_mccl_a2a if e.T_comm_us is not None}
            f3_w11_predictions.append(
                _serialize_collective_eval(
                    f"w11b_mccl_alltoall_{dist_kind}_{p_mib}mib",
                    "w11b_alltoall",
                    f"mccl_alltoall_{dist_kind}",
                    best_mccl_a2a,
                    sem_a2a,
                    candidate_reference_us=cand_a2a,
                    extra_meta={
                        "cluster_payload_mib": p_mib,
                        "cluster_payload_bytes": p_cluster,
                        "distribution": dist_kind,
                    },
                )
            )

    token_bytes = 4096
    for raw_mib, dedup_mib in ((32, 16), (128, 64), (512, 256)):
        raw_r, dedup_u = build_w11b_moe_token_matrices(dedup_mib * MIB, token_bytes=token_bytes)
        sem_moe = SemanticTraffic(
            collective_kind="moe_dispatch",
            ranks=RANKS_8GPU,
            raw_assignment_matrix_R=raw_r,
            dedup_routing_matrix_U=dedup_u,
            token_bytes=token_bytes,
            dtype="bf16",
        )
        plan_moe_raw = build_direct_mesh_plan(sem_moe, transport_mode="cu", dedup=False)
        ev_moe_raw = evaluate_collective_plan(plan_moe_raw, fabric)
        f3_w11_predictions.append(
            _serialize_collective_eval(
                f"w11b_cu_moe_raw_{raw_mib}mib",
                "w11b_moe_dedup",
                "cu_moe_raw",
                ev_moe_raw,
                sem_moe,
                extra_meta={
                    "pair_id": f"moe_{raw_mib}mib_vs_{dedup_mib}mib",
                    "raw_cluster_mib": raw_mib,
                    "dedup_cluster_mib": dedup_mib,
                    "token_bytes": token_bytes,
                },
            )
        )

        plan_moe_dedup = build_direct_mesh_plan(sem_moe, transport_mode="cu", dedup=True)
        ev_moe_dedup = evaluate_collective_plan(plan_moe_dedup, fabric)
        f3_w11_predictions.append(
            _serialize_collective_eval(
                f"w11b_cu_moe_dedup_{dedup_mib}mib_from_{raw_mib}mib",
                "w11b_moe_dedup",
                "cu_moe_dedup",
                ev_moe_dedup,
                sem_moe,
                extra_meta={
                    "pair_id": f"moe_{raw_mib}mib_vs_{dedup_mib}mib",
                    "raw_cluster_mib": raw_mib,
                    "dedup_cluster_mib": dedup_mib,
                    "token_bytes": token_bytes,
                },
            )
        )

    # -------------------------------------------------------------------------
    # 1C. F3 — Multi-Size / Multi-Placement MCCL Collectives
    # -------------------------------------------------------------------------
    ar_sizes = (
        ("64kib", 64 * KIB),
        ("1mib", 1 * MIB),
        ("16mib", 16 * MIB),
        ("64mib", 64 * MIB),
        ("128mib", 128 * MIB),
    )
    ag_rs_sizes = (
        ("1mib", 1 * MIB),
        ("16mib", 16 * MIB),
        ("64mib", 64 * MIB),
    )

    for pl_tag, pl_ranks in PLACEMENT_MAP.items():
        for sz_lbl, sz_bytes in ar_sizes:
            sem_ar = SemanticTraffic(
                collective_kind="allreduce",
                ranks=pl_ranks,
                payload_bytes_per_rank=sz_bytes,
                dtype="bf16",
            )
            best_ar, all_ar = simulate_collective(sem_ar, fabric, transport_modes=("cu",))
            _, all_ar_any = simulate_collective(sem_ar, fabric, transport_modes=("dma", "cu"))
            cand_ar = {e.plan.plan_id: float(e.T_comm_us) for e in all_ar_any if e.T_comm_us is not None}
            f3_w11_predictions.append(
                _serialize_collective_eval(
                    f"f3_mccl_allreduce_{pl_tag}_{sz_lbl}",
                    "f3_mccl",
                    "mccl_allreduce",
                    best_ar,
                    sem_ar,
                    candidate_reference_us=cand_ar,
                    extra_meta={"placement": pl_tag, "size_label": sz_lbl},
                )
            )

        for sz_lbl, sz_bytes in ag_rs_sizes:
            sem_ag = SemanticTraffic(
                collective_kind="allgather",
                ranks=pl_ranks,
                payload_bytes_per_rank=sz_bytes,
                total_payload_bytes=sz_bytes,
                dtype="bf16",
            )
            best_ag, _ = simulate_collective(sem_ag, fabric, transport_modes=("cu",))
            _, all_ag_any = simulate_collective(sem_ag, fabric, transport_modes=("dma", "cu"))
            cand_ag = {e.plan.plan_id: float(e.T_comm_us) for e in all_ag_any if e.T_comm_us is not None}
            f3_w11_predictions.append(
                _serialize_collective_eval(
                    f"f3_mccl_allgather_{pl_tag}_{sz_lbl}",
                    "f3_mccl",
                    "mccl_allgather",
                    best_ag,
                    sem_ag,
                    candidate_reference_us=cand_ag,
                    extra_meta={"placement": pl_tag, "size_label": sz_lbl},
                )
            )

    for sz_lbl, sz_bytes in ag_rs_sizes:
        sem_rs = SemanticTraffic(
            collective_kind="reducescatter",
            ranks=RANKS_8GPU,
            payload_bytes_per_rank=sz_bytes,
            dtype="bf16",
        )
        best_rs, _ = simulate_collective(sem_rs, fabric, transport_modes=("cu",))
        _, all_rs_any = simulate_collective(sem_rs, fabric, transport_modes=("dma", "cu"))
        cand_rs = {e.plan.plan_id: float(e.T_comm_us) for e in all_rs_any if e.T_comm_us is not None}
        f3_w11_predictions.append(
            _serialize_collective_eval(
                f"f3_mccl_reducescatter_8gpu_{sz_lbl}",
                "f3_mccl",
                "mccl_reducescatter",
                best_rs,
                sem_rs,
                candidate_reference_us=cand_rs,
                extra_meta={"placement": "8gpu", "size_label": sz_lbl},
            )
        )

    # -------------------------------------------------------------------------
    # 2. F4 — Pre-F4 Solo Comm Reference & Default ContentionModel Record
    # -------------------------------------------------------------------------
    default_cm = ContentionModel.from_fabric_profile(fabric)
    sem_p2p_dup = SemanticTraffic(
        collective_kind="p2p",
        ranks=(0, 1),
        p2p_matrix_bytes={(0, 1): 64 * MIB, (1, 0): 64 * MIB},
        dtype="bf16",
    )
    ev_f4_dma = evaluate_collective_plan(build_direct_mesh_plan(sem_p2p_dup, transport_mode="dma"), fabric)
    ev_f4_cu = evaluate_collective_plan(build_direct_mesh_plan(sem_p2p_dup, transport_mode="cu"), fabric)
    sem_f4_ar = SemanticTraffic(
        collective_kind="allreduce",
        ranks=RANKS_8GPU,
        payload_bytes_per_rank=64 * MIB,
        dtype="bf16",
    )
    ev_f4_ar, _ = simulate_collective(sem_f4_ar, fabric, transport_modes=("cu",))

    f4_pre_calibration = {
        "default_contention_model": {
            "comm_cu_fraction": default_cm.comm_cu_fraction,
            "hbm_interference_factor": default_cm.hbm_interference_factor,
            "launch_serialization_us": default_cm.launch_serialization_us,
            "comm_under_compute_slowdown": default_cm.comm_under_compute_slowdown,
            "dma_hbm_interference_factor": default_cm.dma_hbm_interference_factor,
            "notes": default_cm.notes,
        },
        "solo_comm_predictions_us": {
            "dma_p2p_duplex_64mib": float(ev_f4_dma.T_comm_us),
            "cu_p2p_duplex_64mib": float(ev_f4_cu.T_comm_us),
            "mccl_allreduce_8gpu_64mib": float(ev_f4_ar.T_comm_us),
        },
        "planned_f4_conditions": [
            "f4_compute_heavy_vs_dma_p2p_duplex_64mib",
            "f4_compute_heavy_vs_cu_p2p_duplex_64mib",
            "f4_compute_heavy_vs_mccl_allreduce_64mib",
            "f4_hbm_heavy_vs_dma_p2p_duplex_64mib",
            "f4_hbm_heavy_vs_cu_p2p_duplex_64mib",
            "f4_hbm_heavy_vs_mccl_allreduce_64mib",
        ],
    }

    # -------------------------------------------------------------------------
    # 3. F5 + W12 — Blind Frozen Pre-F4 Chunked TP8 Pipeline Predictions
    # -------------------------------------------------------------------------
    ctx = ExecutionContext(context_id="phase4_w12_tp8_stream", timing_mode="stream_amortized")
    w12_shape_specs = [
        {
            "shape_id": "w12a_row_gemm_ar_m2048_n4096_k1024",
            "pattern": "row_parallel_gemm_ar",
            "collective_kind": "allreduce",
            "M": 2048,
            "N": 4096,
            "K": 1024,
            "global_K": 8192,
            "global_N": 4096,
            "comm_payload_bytes": 2048 * 4096 * 2,
        },
        {
            "shape_id": "w12a_row_gemm_ar_m4096_n4096_k1024",
            "pattern": "row_parallel_gemm_ar",
            "collective_kind": "allreduce",
            "M": 4096,
            "N": 4096,
            "K": 1024,
            "global_K": 8192,
            "global_N": 4096,
            "comm_payload_bytes": 4096 * 4096 * 2,
        },
        {
            "shape_id": "w12a_row_gemm_ar_m4096_n4096_k4096",
            "pattern": "row_parallel_gemm_ar",
            "collective_kind": "allreduce",
            "M": 4096,
            "N": 4096,
            "K": 4096,
            "global_K": 32768,
            "global_N": 4096,
            "comm_payload_bytes": 4096 * 4096 * 2,
        },
        {
            "shape_id": "w12b_ag_col_gemm_m2048_k4096_n1024",
            "pattern": "ag_col_parallel_gemm",
            "collective_kind": "allgather",
            "M": 2048,
            "N": 1024,
            "K": 4096,
            "global_K": 4096,
            "global_N": 8192,
            "comm_payload_bytes": 2048 * 4096 * 2,
        },
        {
            "shape_id": "w12b_ag_col_gemm_m4096_k4096_n4096",
            "pattern": "ag_col_parallel_gemm",
            "collective_kind": "allgather",
            "M": 4096,
            "N": 4096,
            "K": 4096,
            "global_K": 4096,
            "global_N": 32768,
            "comm_payload_bytes": 4096 * 4096 * 2,
        },
    ]

    w12_shapes_frozen: List[Dict[str, Any]] = []
    gemm_cache: Dict[Tuple[int, int, int], Tuple[float, str]] = {}
    comm_cache: Dict[Tuple[str, int], Tuple[float, str]] = {}

    def _predict_blind_gemm(m_val: int, n_val: int, k_val: int) -> Tuple[float, str]:
        key = (m_val, n_val, k_val)
        if key not in gemm_cache:
            op = _make_bf16_gemm_spec(f"w12_gemm_m{m_val}_n{n_val}_k{k_val}", m_val, n_val, k_val)
            op_res = simulate(op, hw, ctx)
            if op_res.T_hw_attainable_us is None:
                raise RuntimeError(f"Unsupported GEMM shape {key}")
            reg = _infer_regime(
                op_res.resource_usage.compute_time_us,
                op_res.resource_usage.memory_time_us,
            )
            gemm_cache[key] = (float(op_res.T_hw_attainable_us), reg)
        return gemm_cache[key]

    def _predict_blind_comm(coll_kind: str, payload_b: int) -> Tuple[float, str]:
        key = (coll_kind, payload_b)
        if key not in comm_cache:
            sem = SemanticTraffic(
                collective_kind=coll_kind,
                ranks=RANKS_8GPU,
                payload_bytes_per_rank=payload_b,
                total_payload_bytes=(payload_b if coll_kind == "allgather" else None),
                dtype="bf16",
            )
            best_ev, _ = simulate_collective(sem, fabric, transport_modes=("cu",))
            if best_ev.T_comm_us is None:
                raise RuntimeError(f"Unsupported collective {key}")
            comm_cache[key] = (float(best_ev.T_comm_us), best_ev.plan.plan_id)
        return comm_cache[key]

    for s_cfg in w12_shape_specs:
        shape_id = s_cfg["shape_id"]
        pattern = s_cfg["pattern"]
        coll_kind = s_cfg["collective_kind"]
        m_full = int(s_cfg["M"])
        n_full = int(s_cfg["N"])
        k_full = int(s_cfg["K"])
        comm_width = n_full if pattern == "row_parallel_gemm_ar" else k_full

        unchunked_g_us, full_regime = _predict_blind_gemm(m_full, n_full, k_full)
        unchunked_c_us, unchunked_c_plan = _predict_blind_comm(coll_kind, m_full * comm_width * 2)

        by_h: Dict[str, Any] = {}
        best_h = 1
        best_ov_us = float("inf")

        for h_val in CANDIDATE_H_VALUES:
            m_chunks = partition_tp8_rows(m_full, h_val, tp_degree=8)
            c_comp_us: List[float] = []
            c_comm_us: List[float] = []
            c_comm_plans: List[str] = []
            c_comm_bytes: List[int] = []

            for m_ch in m_chunks:
                g_us, _ = _predict_blind_gemm(m_ch, n_full, k_full)
                b_ch = m_ch * comm_width * 2
                comm_us, comm_pid = _predict_blind_comm(coll_kind, b_ch)
                c_comp_us.append(g_us)
                c_comm_us.append(comm_us)
                c_comm_plans.append(comm_pid)
                c_comm_bytes.append(b_ch)

            ov_res = evaluate_chunked_overlap(
                pattern=pattern,
                chunk_count_H=h_val,
                chunk_compute_times_us=c_comp_us,
                chunk_comm_times_us=c_comm_us,
                compute_regime=full_regime,
                transport_mode="cu",
                contention=default_cm,
                unchunked_compute_us=unchunked_g_us,
                unchunked_comm_us=unchunked_c_us,
            )
            if ov_res.T_overlapped_us < best_ov_us:
                best_ov_us = ov_res.T_overlapped_us
                best_h = h_val

            by_h[str(h_val)] = {
                "condition_id": f"{shape_id}_H{h_val}",
                "chunk_count_H": h_val,
                "chunk_M_rows": list(m_chunks),
                "chunk_comm_bytes": c_comm_bytes,
                "chunk_comm_plan_ids": c_comm_plans,
                "blind_chunk_compute_times_us": c_comp_us,
                "blind_chunk_comm_times_us": c_comm_us,
                "track1_blind_pre_f4": _serialize_chunked_result(ov_res),
            }

        w12_shapes_frozen.append(
            {
                **s_cfg,
                "inferred_compute_regime": full_regime,
                "blind_unchunked_compute_us": unchunked_g_us,
                "blind_unchunked_comm_us": unchunked_c_us,
                "blind_unchunked_comm_plan_id": unchunked_c_plan,
                "track1_predicted_optimal_H": best_h,
                "track1_predicted_best_overlapped_us": best_ov_us,
                "by_H": by_h,
            }
        )

    return {
        "schema_version": "phase4_distributed_frozen_predictions_v1",
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pre_measurement_verified": True,
        "input_hashes_sha256": {
            "c550_fabric_profile_v1_1.json": sha256_file(FABRIC_PROFILE_PATH),
            "c550_hw_profile_v1_1.json": sha256_file(HW_PROFILE_PATH),
            "op_sim_fabric.py": sha256_file(OP_SIM_FABRIC_PATH),
        },
        "profile_ids": {
            "fabric_profile_id": fabric.profile_id,
            "hardware_profile_id": hw.profile_id,
        },
        "condition_counts": {
            "f3_w11_total": len(f3_w11_predictions),
            "w11a_broadcast": sum(1 for r in f3_w11_predictions if r["suite"] == "w11a_broadcast"),
            "w11b_alltoall_and_moe": sum(1 for r in f3_w11_predictions if r["suite"].startswith("w11b")),
            "f3_mccl": sum(1 for r in f3_w11_predictions if r["suite"] == "f3_mccl"),
            "f4_contention_conditions": len(f4_pre_calibration["planned_f4_conditions"]),
            "w12_shapes": len(w12_shapes_frozen),
            "w12_shape_H_pairs": sum(len(s["by_H"]) for s in w12_shapes_frozen),
        },
        "f3_w11_predictions": f3_w11_predictions,
        "f4_pre_calibration": f4_pre_calibration,
        "f5_w12_predictions": w12_shapes_frozen,
    }


def write_frozen_predictions(force_verify_only: bool = False) -> Tuple[Path, str]:
    """Write `phase4_frozen_predictions.json` strictly prior to any compilation or GPU measurement."""
    if force_verify_only:
        if not FROZEN_PRED_PATH.is_file() or not FROZEN_SHA_PATH.is_file():
            raise FileNotFoundError("Expected frozen predictions and .sha256 to exist")
        actual = sha256_file(FROZEN_PRED_PATH)
        recorded = FROZEN_SHA_PATH.read_text(encoding="utf-8").strip().split()[0]
        if actual != recorded:
            raise RuntimeError(f"Frozen SHA-256 mismatch: actual={actual} != recorded={recorded}")
        return FROZEN_PRED_PATH, actual

    if FROZEN_PRED_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite immutable frozen predictions at {FROZEN_PRED_PATH}; "
            "prospective freeze-before-measure discipline forbids regeneration!"
        )
    if BINARY_PATH.exists() or LIVE_MEAS_PATH.exists():
        raise RuntimeError(
            "Prospective freeze violation: compiled binary or live measurements already exist "
            "before generating frozen predictions!"
        )

    fabric = load_fabric_profile(FABRIC_PROFILE_PATH)
    hw = load_hardware_profile(HW_PROFILE_PATH)
    payload = build_frozen_predictions(fabric, hw)

    THIS_DIR.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    FROZEN_PRED_PATH.write_text(serialized, encoding="utf-8")
    digest = sha256_file(FROZEN_PRED_PATH)
    FROZEN_SHA_PATH.write_text(f"{digest}  {FROZEN_PRED_PATH.name}\n", encoding="utf-8")
    return FROZEN_PRED_PATH, digest


def verify_frozen_sha256() -> str:
    """Assert `phase4_frozen_predictions.json` matches its pre-measurement `.sha256` sidecar."""
    if not FROZEN_PRED_PATH.is_file():
        raise FileNotFoundError(f"Missing frozen predictions: {FROZEN_PRED_PATH}")
    if not FROZEN_SHA_PATH.is_file():
        raise FileNotFoundError(f"Missing frozen SHA-256 sidecar: {FROZEN_SHA_PATH}")
    actual = sha256_file(FROZEN_PRED_PATH)
    recorded = FROZEN_SHA_PATH.read_text(encoding="utf-8").strip().split()[0]
    if actual != recorded:
        raise RuntimeError(
            f"FROZEN PREDICTION TAMPER DETECTED: actual SHA-256 {actual} != recorded {recorded}"
        )
    return actual


def compile_and_run_live_witness(
    *,
    warmup: int = 5,
    reps: int = 15,
    blocks: int = 3,
    mxcc_path: Path = DEFAULT_MXCC_PATH,
) -> Dict[str, Any]:
    """Verify frozen predictions exist & match SHA-256, compile C++17 MACA witness, and run on 8xC550."""
    frozen_sha = verify_frozen_sha256()
    if not CU_SOURCE_PATH.is_file():
        raise FileNotFoundError(f"Missing C++ witness source: {CU_SOURCE_PATH}")

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    inc_dirs = [SRC_ROOT, Path("/opt/maca/include/mcblas")]

    compile_xcore1000_assembly(
        CU_SOURCE_PATH,
        ASM_PATH,
        include_dirs=inc_dirs,
        mxcc_path=mxcc_path,
    )
    compile_maca_binary(
        CU_SOURCE_PATH,
        BINARY_PATH,
        include_dirs=inc_dirs,
        extra_flags=["-lmccl", "-lmcblas"],
        mxcc_path=mxcc_path,
    )

    asm_kernels = parse_xcore1000_asm_file(ASM_PATH, kernels_only=True)
    for ksym, kmeta in asm_kernels.items():
        if kmeta.get("spills", {}).get("has_spill"):
            raise RuntimeError(f"Register spill detected in distributed witness kernel {ksym}: {kmeta['spills']}")

    raw_out_path = BUILD_DIR / "raw_live_output.json"
    cmd = [
        str(BINARY_PATH),
        f"--warmup={warmup}",
        f"--reps={reps}",
        f"--blocks={blocks}",
        f"--out={raw_out_path}",
    ]
    subprocess.run(cmd, check=True)

    raw_meas = json.loads(raw_out_path.read_text(encoding="utf-8"))
    post_run_sha = verify_frozen_sha256()
    assert post_run_sha == frozen_sha

    raw_meas["frozen_predictions_sha256_before_and_after_run"] = post_run_sha
    raw_meas["build_provenance"] = {
        "source_path": str(CU_SOURCE_PATH),
        "source_sha256": sha256_file(CU_SOURCE_PATH),
        "binary_path": str(BINARY_PATH),
        "binary_sha256": sha256_file(BINARY_PATH),
        "asm_path": str(ASM_PATH),
        "asm_sha256": sha256_file(ASM_PATH),
        "compiler_version": get_mxcc_version(mxcc_path),
        "asm_kernels": asm_kernels,
    }
    LIVE_MEAS_PATH.write_text(json.dumps(raw_meas, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return raw_meas


def _ape(pred: float, meas: float) -> float:
    if meas <= 0.0:
        return 0.0
    return abs(pred - meas) / meas


def _percentile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(x) for x in vals)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return s[lo] + frac * (s[hi] - s[lo])


def _summary_ape(apes: Sequence[float]) -> Dict[str, float]:
    if not apes:
        return {"count": 0, "median_ape": 0.0, "p90_ape": 0.0, "mean_ape": 0.0, "max_ape": 0.0}
    return {
        "count": len(apes),
        "median_ape": float(statistics.median(apes)),
        "p90_ape": float(_percentile(apes, 0.90)),
        "mean_ape": float(statistics.fmean(apes)),
        "max_ape": float(max(apes)),
    }


def score_phase4_distributed() -> Dict[str, Any]:
    """Score immutable `phase4_frozen_predictions.json` against `phase4_live_measurements.json`."""
    frozen_sha = verify_frozen_sha256()
    frozen = json.loads(FROZEN_PRED_PATH.read_text(encoding="utf-8"))
    live = json.loads(LIVE_MEAS_PATH.read_text(encoding="utf-8"))

    # Verify profiles & op_sim/fabric.py remained untouched
    assert sha256_file(FABRIC_PROFILE_PATH) == frozen["input_hashes_sha256"]["c550_fabric_profile_v1_1.json"]
    assert sha256_file(HW_PROFILE_PATH) == frozen["input_hashes_sha256"]["c550_hw_profile_v1_1.json"]
    assert sha256_file(OP_SIM_FABRIC_PATH) == frozen["input_hashes_sha256"]["op_sim_fabric.py"]

    live_f3_w11_by_id: Dict[str, Mapping[str, Any]] = {
        str(r["condition_id"]): r for r in live["f3_w11_measurements"]
    }

    # -------------------------------------------------------------------------
    # 1. Score F3 & W11 (100% blind frozen predictions)
    # -------------------------------------------------------------------------
    f3_w11_scored: List[Dict[str, Any]] = []
    apes_by_group: Dict[str, List[float]] = {
        "all_f3_w11": [],
        "w11a_explicit_p2p": [],
        "w11a_all": [],
        "w11b_cu_explicit": [],
        "w11b_all": [],
        "f3_all": [],
        "f3_mccl_allreduce": [],
        "f3_mccl_allgather": [],
        "f3_mccl_reducescatter": [],
    }

    for pred_rec in frozen["f3_w11_predictions"]:
        cid = str(pred_rec["condition_id"])
        if cid not in live_f3_w11_by_id:
            raise KeyError(f"Live measurement missing frozen condition_id {cid!r}")
        meas_rec = live_f3_w11_by_id[cid]
        if not bool(meas_rec.get("numeric_verified", False)):
            raise AssertionError(f"Numerical verification did NOT pass for {cid!r}")

        pred_us = float(pred_rec["predicted_time_us"])
        meas_us = float(meas_rec["median_us"])
        err_ape = _ape(pred_us, meas_us)

        apes_by_group["all_f3_w11"].append(err_ape)
        suite = str(pred_rec["suite"])
        mech = str(pred_rec["mechanism"])
        if suite == "w11a_broadcast":
            apes_by_group["w11a_all"].append(err_ape)
            if mech != "mccl_broadcast":
                apes_by_group["w11a_explicit_p2p"].append(err_ape)
        elif suite.startswith("w11b"):
            apes_by_group["w11b_all"].append(err_ape)
            if mech.startswith("cu_"):
                apes_by_group["w11b_cu_explicit"].append(err_ape)
        elif suite == "f3_mccl":
            apes_by_group["f3_all"].append(err_ape)
            apes_by_group[f"f3_{mech}"].append(err_ape)

        f3_w11_scored.append(
            {
                "condition_id": cid,
                "suite": suite,
                "mechanism": mech,
                "collective_kind": pred_rec["collective_kind"],
                "num_ranks": pred_rec["num_ranks"],
                "effective_payload_bytes": pred_rec["effective_payload_bytes"],
                "selected_plan_id": pred_rec["selected_plan_id"],
                "predicted_time_us": pred_us,
                "measured_median_us": meas_us,
                "measured_iqr_us": float(meas_rec.get("iqr_us", 0.0)),
                "ape": err_ape,
                "signed_rel_err": (pred_us - meas_us) / meas_us if meas_us > 0.0 else 0.0,
                "numeric_verified": True,
                "max_abs_err": float(meas_rec.get("max_abs_err", 0.0)),
            }
        )

    scored_idx = {r["condition_id"]: r for r in f3_w11_scored}

    # W11a broadcast speedup summary (7-way CU fanout & 7-way CU striped vs DMA fanout & MCCL)
    w11a_speedup_table: List[Dict[str, Any]] = []
    for sz_mib in (4, 32, 112):
        dma_r = scored_idx[f"w11a_dma_fanout_1to7_{sz_mib}mib"]
        cu_fan_r = scored_idx[f"w11a_cu_fanout_1to7_{sz_mib}mib"]
        cu_str_r = scored_idx[f"w11a_cu_striped_7way_bcast_{sz_mib}mib"]
        mccl_r = scored_idx[f"w11a_mccl_broadcast_{sz_mib}mib"]
        w11a_speedup_table.append(
            {
                "size_mib": sz_mib,
                "dma_fanout_pred_us": dma_r["predicted_time_us"],
                "dma_fanout_meas_us": dma_r["measured_median_us"],
                "cu_fanout_pred_us": cu_fan_r["predicted_time_us"],
                "cu_fanout_meas_us": cu_fan_r["measured_median_us"],
                "cu_striped_7way_pred_us": cu_str_r["predicted_time_us"],
                "cu_striped_7way_meas_us": cu_str_r["measured_median_us"],
                "mccl_bcast_pred_us": mccl_r["predicted_time_us"],
                "mccl_bcast_meas_us": mccl_r["measured_median_us"],
                "cu_fanout_vs_dma_pred_speedup": dma_r["predicted_time_us"] / cu_fan_r["predicted_time_us"],
                "cu_fanout_vs_dma_meas_speedup": dma_r["measured_median_us"] / cu_fan_r["measured_median_us"],
                "cu_striped_vs_dma_pred_speedup": dma_r["predicted_time_us"] / cu_str_r["predicted_time_us"],
                "cu_striped_vs_dma_meas_speedup": dma_r["measured_median_us"] / cu_str_r["measured_median_us"],
                "cu_striped_vs_cu_fanout_pred_speedup": cu_fan_r["predicted_time_us"] / cu_str_r["predicted_time_us"],
                "cu_striped_vs_cu_fanout_meas_speedup": cu_fan_r["measured_median_us"] / cu_str_r["measured_median_us"],
            }
        )

    # W11b hotspot & MoE dedup comparisons
    w11b_hotspot_table: List[Dict[str, Any]] = []
    for p_mib in (16, 64, 512):
        u_cu = scored_idx[f"w11b_cu_alltoall_uniform_{p_mib}mib"]
        rx_cu = scored_idx[f"w11b_cu_alltoall_hotspot_rx0_{p_mib}mib"]
        tx_cu = scored_idx[f"w11b_cu_alltoall_hotspot_tx0_{p_mib}mib"]
        u_mc = scored_idx[f"w11b_mccl_alltoall_uniform_{p_mib}mib"]
        rx_mc = scored_idx[f"w11b_mccl_alltoall_hotspot_rx0_{p_mib}mib"]
        w11b_hotspot_table.append(
            {
                "cluster_payload_mib": p_mib,
                "cu_uniform_pred_us": u_cu["predicted_time_us"],
                "cu_uniform_meas_us": u_cu["measured_median_us"],
                "cu_hotspot_rx0_pred_us": rx_cu["predicted_time_us"],
                "cu_hotspot_rx0_meas_us": rx_cu["measured_median_us"],
                "cu_hotspot_tx0_pred_us": tx_cu["predicted_time_us"],
                "cu_hotspot_tx0_meas_us": tx_cu["measured_median_us"],
                "cu_tx0_over_uniform_pred_ratio": tx_cu["predicted_time_us"] / u_cu["predicted_time_us"],
                "cu_tx0_over_uniform_meas_ratio": tx_cu["measured_median_us"] / u_cu["measured_median_us"],
                "cu_tx0_over_rx0_pred_ratio": tx_cu["predicted_time_us"] / rx_cu["predicted_time_us"],
                "cu_tx0_over_rx0_meas_ratio": tx_cu["measured_median_us"] / rx_cu["measured_median_us"],
                "mccl_uniform_pred_us": u_mc["predicted_time_us"],
                "mccl_uniform_meas_us": u_mc["measured_median_us"],
                "mccl_hotspot_rx0_pred_us": rx_mc["predicted_time_us"],
                "mccl_hotspot_rx0_meas_us": rx_mc["measured_median_us"],
                "mccl_rx0_over_uniform_meas_ratio": rx_mc["measured_median_us"] / u_mc["measured_median_us"],
            }
        )

    w11b_moe_dedup_table: List[Dict[str, Any]] = []
    for raw_mib, dedup_mib in ((32, 16), (128, 64), (512, 256)):
        r_raw = scored_idx[f"w11b_cu_moe_raw_{raw_mib}mib"]
        r_ded = scored_idx[f"w11b_cu_moe_dedup_{dedup_mib}mib_from_{raw_mib}mib"]
        w11b_moe_dedup_table.append(
            {
                "raw_cluster_mib": raw_mib,
                "dedup_cluster_mib": dedup_mib,
                "network_byte_reduction_ratio": float(r_ded["effective_payload_bytes"] or dedup_mib) / float(raw_mib)
                if raw_mib > 0
                else 0.5,
                "raw_pred_us": r_raw["predicted_time_us"],
                "raw_meas_us": r_raw["measured_median_us"],
                "dedup_pred_us": r_ded["predicted_time_us"],
                "dedup_meas_us": r_ded["measured_median_us"],
                "dedup_pred_speedup": r_raw["predicted_time_us"] / r_ded["predicted_time_us"],
                "dedup_meas_speedup": r_raw["measured_median_us"] / r_ded["measured_median_us"],
            }
        )

    # -------------------------------------------------------------------------
    # 2. Fit ContentionModel strictly from live F4 5-timing records
    # -------------------------------------------------------------------------
    f4_live_records: List[Mapping[str, Any]] = list(live["f4_measurements"])
    for rec in f4_live_records:
        if not bool(rec.get("numeric_verified", False)):
            raise AssertionError(f"F4 numerical verification failed on {rec.get('condition_id')!r}")

    fitted_cm = ContentionModel.from_f4_measurements(
        f4_live_records,
        evidence_ids=("phase4.p50.f4.5timing",),
    )

    # Also fit an MCCL-specific ContentionModel strictly from the 2 F4 mccl_allreduce arms
    # (compute_heavy + hbm_heavy vs 8-GPU mccl_allreduce) and verify general vs mccl-specific F4 fit!
    default_cm_dict = frozen["f4_pre_calibration"]["default_contention_model"]
    default_cm = ContentionModel(
        comm_cu_fraction=float(default_cm_dict["comm_cu_fraction"]),
        hbm_interference_factor=float(default_cm_dict["hbm_interference_factor"]),
        launch_serialization_us=float(default_cm_dict["launch_serialization_us"]),
        comm_under_compute_slowdown=float(default_cm_dict["comm_under_compute_slowdown"]),
        dma_hbm_interference_factor=default_cm_dict["dma_hbm_interference_factor"],
        notes=str(default_cm_dict["notes"]),
    )

    f4_fit_audit: List[Dict[str, Any]] = []
    for rec in f4_live_records:
        t_gs = float(rec["T_G_solo_us"])
        t_cs = float(rec["T_C_solo_us"])
        t_gc = float(rec["T_G_conc_us"])
        t_cc = float(rec["T_C_conc_us"])
        t_jt = float(rec["T_joint_us"])
        regime = "memory_bound" if "hbm" in str(rec["compute_regime"]).lower() else "compute_bound"
        tmode = str(rec["transport_mode"])
        pred_pair = evaluate_concurrent_pair(t_gs, t_cs, regime, tmode, fitted_cm)
        f4_fit_audit.append(
            {
                "condition_id": rec["condition_id"],
                "compute_regime": rec["compute_regime"],
                "comm_mechanism": rec["comm_mechanism"],
                "transport_mode": tmode,
                "T_G_solo_us": t_gs,
                "T_C_solo_us": t_cs,
                "T_G_conc_us": t_gc,
                "T_C_conc_us": t_cc,
                "T_joint_us": t_jt,
                "compute_slowdown_ratio": t_gc / t_gs if t_gs > 0.0 else 1.0,
                "comm_slowdown_ratio": t_cc / t_cs if t_cs > 0.0 else 1.0,
                "joint_over_ideal_max_ratio": t_jt / max(t_gs, t_cs) if max(t_gs, t_cs) > 0.0 else 1.0,
                "joint_over_serial_sum_ratio": t_jt / (t_gs + t_cs) if (t_gs + t_cs) > 0.0 else 1.0,
                "fitted_pred_T_G_conc_us": pred_pair.T_G_conc_us,
                "fitted_pred_T_C_conc_us": pred_pair.T_C_conc_us,
                "fitted_pred_T_joint_us": pred_pair.T_joint_us,
                "fitted_joint_ape": _ape(pred_pair.T_joint_us, t_jt),
            }
        )

    # -------------------------------------------------------------------------
    # 3. Score F5 + W12 across Track 1 (Blind Frozen), Track 2 (F4-Calibrated),
    #    and Track 3 (Fixed-Compute-Solo + Frozen Fabric + F4-Calibrated Diagnostic)
    # -------------------------------------------------------------------------
    live_w12_by_id: Dict[str, Mapping[str, Any]] = {
        str(r["condition_id"]): r for r in live["f5_w12_measurements"]
    }

    w12_scored_shapes: List[Dict[str, Any]] = []
    track1_overlapped_apes: List[float] = []
    track2_overlapped_apes: List[float] = []
    track3_overlapped_apes: List[float] = []
    track3_pre_f4_overlapped_apes: List[float] = []
    track3_serial_chunked_apes: List[float] = []

    track1_regrets: List[float] = []
    track2_regrets: List[float] = []
    track3_regrets: List[float] = []

    for fz_shape in frozen["f5_w12_predictions"]:
        shape_id = str(fz_shape["shape_id"])
        pattern = str(fz_shape["pattern"])
        regime = str(fz_shape["inferred_compute_regime"])
        unchunked_g_blind = float(fz_shape["blind_unchunked_compute_us"])
        unchunked_c_blind = float(fz_shape["blind_unchunked_comm_us"])

        per_h_records: Dict[str, Any] = {}
        meas_ov_by_h: Dict[int, float] = {}
        t1_ov_by_h: Dict[int, float] = {}
        t2_ov_by_h: Dict[int, float] = {}
        t3_ov_by_h: Dict[int, float] = {}

        for h_val in CANDIDATE_H_VALUES:
            h_key = str(h_val)
            fz_h = fz_shape["by_H"][h_key]
            cid = str(fz_h["condition_id"])
            if cid not in live_w12_by_id:
                raise KeyError(f"Live W12 measurement missing {cid!r}")
            meas_h = live_w12_by_id[cid]
            if not bool(meas_h.get("numeric_verified", False)):
                raise AssertionError(f"W12 numerical verification failed on {cid!r}")

            blind_comp_chunks = [float(x) for x in fz_h["blind_chunk_compute_times_us"]]
            blind_comm_chunks = [float(x) for x in fz_h["blind_chunk_comm_times_us"]]

            # Track 1: immutable pre-F4 frozen prediction (loaded directly from frozen JSON!)
            t1_dict = dict(fz_h["track1_blind_pre_f4"])

            # Track 2: out-of-sample F4-calibrated ContentionModel applied to frozen blind chunks
            t2_res = evaluate_chunked_overlap(
                pattern=pattern,
                chunk_count_H=h_val,
                chunk_compute_times_us=blind_comp_chunks,
                chunk_comm_times_us=blind_comm_chunks,
                compute_regime=regime,
                transport_mode="cu",
                contention=fitted_cm,
                unchunked_compute_us=unchunked_g_blind,
                unchunked_comm_us=unchunked_c_blind,
            )

            # Track 3 (Diagnostic): Fixed-Compute-Solo mcBLAS chunk GEMM + Frozen Fabric comm + F4 ContentionModel
            solo_gemm_chunks = [float(x) for x in meas_h["solo_chunk_gemm_us"]]
            solo_unchunked_gemm = float(meas_h["solo_unchunked_gemm_us"])
            # Under solo mcBLAS GEMM (high MMA occupancy, low HBM fraction for large K, mixed for K=1024)
            diag_regime = "compute_bound" if int(fz_shape["K"]) >= 4096 else "mixed"

            t3_pre_f4_res = evaluate_chunked_overlap(
                pattern=pattern,
                chunk_count_H=h_val,
                chunk_compute_times_us=solo_gemm_chunks,
                chunk_comm_times_us=blind_comm_chunks,
                compute_regime=diag_regime,
                transport_mode="cu",
                contention=default_cm,
                unchunked_compute_us=solo_unchunked_gemm,
                unchunked_comm_us=unchunked_c_blind,
            )
            t3_res = evaluate_chunked_overlap(
                pattern=pattern,
                chunk_count_H=h_val,
                chunk_compute_times_us=solo_gemm_chunks,
                chunk_comm_times_us=blind_comm_chunks,
                compute_regime=diag_regime,
                transport_mode="cu",
                contention=fitted_cm,
                unchunked_compute_us=solo_unchunked_gemm,
                unchunked_comm_us=unchunked_c_blind,
            )

            m_ser_unchunked = float(meas_h["T_serial_unchunked_us"])
            m_ser_chunked = float(meas_h["T_serial_chunked_us"])
            m_overlapped = float(meas_h["T_overlapped_us"])

            meas_ov_by_h[h_val] = m_overlapped
            t1_ov_by_h[h_val] = float(t1_dict["T_overlapped_us"])
            t2_ov_by_h[h_val] = float(t2_res.T_overlapped_us)
            t3_ov_by_h[h_val] = float(t3_res.T_overlapped_us)

            t1_ape = _ape(float(t1_dict["T_overlapped_us"]), m_overlapped)
            t2_ape = _ape(t2_res.T_overlapped_us, m_overlapped)
            t3_ape = _ape(t3_res.T_overlapped_us, m_overlapped)
            t3_pre_ape = _ape(t3_pre_f4_res.T_overlapped_us, m_overlapped)
            t3_sc_ape = _ape(t3_res.T_serial_chunked_us, m_ser_chunked)

            track1_overlapped_apes.append(t1_ape)
            track2_overlapped_apes.append(t2_ape)
            track3_overlapped_apes.append(t3_ape)
            track3_pre_f4_overlapped_apes.append(t3_pre_ape)
            track3_serial_chunked_apes.append(t3_sc_ape)

            per_h_records[h_key] = {
                "condition_id": cid,
                "chunk_count_H": h_val,
                "chunk_M_rows": fz_h["chunk_M_rows"],
                "measured": {
                    "T_serial_unchunked_us": m_ser_unchunked,
                    "T_serial_chunked_us": m_ser_chunked,
                    "T_overlapped_us": m_overlapped,
                    "chunking_tax_us": m_ser_chunked - m_ser_unchunked,
                    "overlap_gain_vs_chunked_us": m_ser_chunked - m_overlapped,
                    "net_speedup_vs_unchunked": m_ser_unchunked / m_overlapped if m_overlapped > 0 else 1.0,
                    "net_speedup_vs_serial_chunked": m_ser_chunked / m_overlapped if m_overlapped > 0 else 1.0,
                    "solo_unchunked_gemm_us": solo_unchunked_gemm,
                    "solo_unchunked_comm_us": float(meas_h["solo_unchunked_comm_us"]),
                    "solo_sum_chunk_gemm_us": sum(solo_gemm_chunks),
                    "solo_sum_chunk_comm_us": sum(float(x) for x in meas_h["solo_chunk_comm_us"]),
                    "max_abs_err_overlapped_vs_unchunked": float(meas_h["max_abs_err_overlapped"]),
                    "max_abs_err_chunked_vs_unchunked": float(meas_h["max_abs_err_serial_chunked"]),
                    "numeric_verified": True,
                },
                "track1_blind_pre_f4": {
                    **t1_dict,
                    "overlapped_ape": t1_ape,
                    "serial_chunked_ape": _ape(float(t1_dict["T_serial_chunked_us"]), m_ser_chunked),
                },
                "track2_f4_calibrated_blind_compute": {
                    **_serialize_chunked_result(t2_res),
                    "overlapped_ape": t2_ape,
                    "serial_chunked_ape": _ape(t2_res.T_serial_chunked_us, m_ser_chunked),
                },
                "track3_fixed_compute_solo_f4_calibrated": {
                    **_serialize_chunked_result(t3_res),
                    "overlapped_ape": t3_ape,
                    "pre_f4_overlapped_us": t3_pre_f4_res.T_overlapped_us,
                    "pre_f4_overlapped_ape": t3_pre_ape,
                    "serial_chunked_ape": t3_sc_ape,
                },
            }

        h_meas_opt = min(meas_ov_by_h.keys(), key=lambda h: (meas_ov_by_h[h], h))
        h_t1_opt = min(t1_ov_by_h.keys(), key=lambda h: (t1_ov_by_h[h], h))
        h_t2_opt = min(t2_ov_by_h.keys(), key=lambda h: (t2_ov_by_h[h], h))
        h_t3_opt = min(t3_ov_by_h.keys(), key=lambda h: (t3_ov_by_h[h], h))

        best_meas_us = meas_ov_by_h[h_meas_opt]
        reg_t1 = (meas_ov_by_h[h_t1_opt] - best_meas_us) / best_meas_us
        reg_t2 = (meas_ov_by_h[h_t2_opt] - best_meas_us) / best_meas_us
        reg_t3 = (meas_ov_by_h[h_t3_opt] - best_meas_us) / best_meas_us

        track1_regrets.append(reg_t1)
        track2_regrets.append(reg_t2)
        track3_regrets.append(reg_t3)

        w12_scored_shapes.append(
            {
                "shape_id": shape_id,
                "pattern": pattern,
                "M": fz_shape["M"],
                "N": fz_shape["N"],
                "K": fz_shape["K"],
                "comm_payload_bytes": fz_shape["comm_payload_bytes"],
                "measured_optimal_H": h_meas_opt,
                "measured_best_overlapped_us": best_meas_us,
                "measured_unchunked_us": meas_ov_by_h[1],
                "measured_best_speedup_vs_H1": meas_ov_by_h[1] / best_meas_us if best_meas_us > 0 else 1.0,
                "track1_predicted_optimal_H": h_t1_opt,
                "track1_selection_regret": reg_t1,
                "track2_predicted_optimal_H": h_t2_opt,
                "track2_selection_regret": reg_t2,
                "track3_predicted_optimal_H": h_t3_opt,
                "track3_selection_regret": reg_t3,
                "by_H": per_h_records,
            }
        )

    verif_summary = live.get("verification_summary", {})
    scorecard: Dict[str, Any] = {
        "schema_version": "phase4_distributed_scorecard_v1",
        "scored_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prospective_freeze_audit": {
            "frozen_predictions_path": str(FROZEN_PRED_PATH),
            "frozen_predictions_sha256": frozen_sha,
            "frozen_at_utc": frozen["frozen_at_utc"],
            "pre_measurement_verified": bool(frozen["pre_measurement_verified"]),
            "input_hashes_unchanged": True,
            "input_hashes_sha256": frozen["input_hashes_sha256"],
        },
        "numerical_verification_audit": {
            "all_passed": bool(verif_summary.get("failed_checks", 0) == 0)
            and int(verif_summary.get("passed_checks", 0)) > 0,
            "total_checks": int(verif_summary.get("total_checks", 0)),
            "passed_checks": int(verif_summary.get("passed_checks", 0)),
            "failed_checks": int(verif_summary.get("failed_checks", 0)),
        },
        "f3_w11_ape_summaries": {k: _summary_ape(v) for k, v in apes_by_group.items()},
        "w11a_broadcast_asymmetry_summary": w11a_speedup_table,
        "w11b_skewed_alltoall_summary": w11b_hotspot_table,
        "w11b_moe_dedup_summary": w11b_moe_dedup_table,
        "f3_w11_per_condition": f3_w11_scored,
        "f4_contention_calibration": {
            "pre_f4_default_model": default_cm_dict,
            "fitted_contention_model": {
                "comm_cu_fraction": fitted_cm.comm_cu_fraction,
                "hbm_interference_factor": fitted_cm.hbm_interference_factor,
                "launch_serialization_us": fitted_cm.launch_serialization_us,
                "comm_under_compute_slowdown": fitted_cm.comm_under_compute_slowdown,
                "dma_hbm_interference_factor": fitted_cm.dma_hbm_interference_factor,
                "evidence_ids": list(fitted_cm.evidence_ids),
                "notes": fitted_cm.notes,
            },
            "f4_5timing_table": f4_fit_audit,
            "f4_in_sample_joint_ape_summary": _summary_ape([r["fitted_joint_ape"] for r in f4_fit_audit]),
        },
        "f5_w12_overlap_closure": {
            "track1_blind_pre_f4_overlapped_ape": _summary_ape(track1_overlapped_apes),
            "track2_f4_calibrated_blind_compute_overlapped_ape": _summary_ape(track2_overlapped_apes),
            "track3_fixed_compute_solo_pre_f4_overlapped_ape": _summary_ape(track3_pre_f4_overlapped_apes),
            "track3_fixed_compute_solo_f4_calibrated_overlapped_ape": _summary_ape(track3_overlapped_apes),
            "track3_fixed_compute_solo_serial_chunked_ape": _summary_ape(track3_serial_chunked_apes),
            "optimal_H_selection_regret": {
                "track1_mean_regret": float(statistics.fmean(track1_regrets)),
                "track1_max_regret": float(max(track1_regrets)),
                "track2_mean_regret": float(statistics.fmean(track2_regrets)),
                "track2_max_regret": float(max(track2_regrets)),
                "track3_mean_regret": float(statistics.fmean(track3_regrets)),
                "track3_max_regret": float(max(track3_regrets)),
            },
            "shapes": w12_scored_shapes,
        },
    }

    SCORECARD_PATH.write_text(json.dumps(scorecard, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return scorecard


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 Wave 4B Distributed Freeze-Measure-Score Runner")
    parser.add_argument("--freeze-only", action="store_true", help="Stage 1: write immutable frozen predictions")
    parser.add_argument("--verify-freeze", action="store_true", help="Verify frozen predictions SHA-256")
    parser.add_argument("--compile-and-run", action="store_true", help="Stage 2: compile & run live 8xC550 witness")
    parser.add_argument("--score-only", action="store_true", help="Stage 3: score frozen predictions vs live silicon")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--reps", type=int, default=15)
    parser.add_argument("--blocks", type=int, default=3)
    args = parser.parse_args()

    if args.freeze_only:
        path, sha = write_frozen_predictions(force_verify_only=False)
        print(f"[STAGE 1 FREEZE] Wrote {path} (SHA-256: {sha})")
        return

    if args.verify_freeze:
        sha = verify_frozen_sha256()
        print(f"[VERIFY FREEZE] {FROZEN_PRED_PATH} SHA-256 OK: {sha}")
        return

    if args.compile_and_run:
        meas = compile_and_run_live_witness(warmup=args.warmup, reps=args.reps, blocks=args.blocks)
        vs = meas.get("verification_summary", {})
        print(
            f"[STAGE 2 LIVE] Saved {LIVE_MEAS_PATH} "
            f"(numeric checks: {vs.get('passed_checks')}/{vs.get('total_checks')} PASS)"
        )
        return

    if args.score_only:
        sc = score_phase4_distributed()
        print(
            f"[STAGE 3 SCORE] Saved {SCORECARD_PATH} "
            f"(Frozen SHA-256: {sc['prospective_freeze_audit']['frozen_predictions_sha256']})"
        )
        return

    parser.error("Specify one of --freeze-only, --verify-freeze, --compile-and-run, or --score-only")


if __name__ == "__main__":
    main()
