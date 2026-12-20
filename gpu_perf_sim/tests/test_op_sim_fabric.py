"""Unit tests for distributed operator communication physics, collective plans, and overlap models."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple

import pytest

from gpu_perf_sim.op_sim.fabric import (
    SUPPORTED_ALGORITHM_FAMILIES,
    SUPPORTED_COLLECTIVE_KINDS,
    AlgorithmicTransferPlan,
    CommunicationRound,
    ContentionModel,
    DirectedTransfer,
    FabricTransferEstimate,
    SemanticTraffic,
    build_binomial_tree_plan,
    build_direct_mesh_plan,
    build_double_binary_tree_plan,
    build_hierarchical_plan,
    build_ring_plan,
    build_scatter_allgather_plan,
    discover_locality_groups,
    enumerate_collective_plans,
    evaluate_chunked_overlap,
    evaluate_collective_plan,
    evaluate_concurrent_pair,
    route_transfer_plan,
    simulate_collective,
    simulate_tp_chunked_overlap,
    verify_layer_b_conservation,
)
from gpu_perf_sim.op_sim.profile import (
    ArchiveReference,
    ContentionDomain,
    DirectedLink,
    EvidenceValue,
    FabricProfile,
    HardwareProfile,
    TransportMode,
    load_fabric_profile,
    load_hardware_profile,
)
from gpu_perf_sim.op_sim.specs import (
    ExecutionContext,
    NumericalContract,
    OperatorSpec,
    TensorSpec,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROFILES_DIR = PROJECT_ROOT / "profiles" / "metax"
C550_FABRIC_PATH = PROFILES_DIR / "c550_fabric_profile_v1_1.json"
C550_HW_PATH = PROFILES_DIR / "c550_hw_profile_v1_1.json"


@pytest.fixture(scope="module")
def c550_fabric() -> FabricProfile:
    return load_fabric_profile(C550_FABRIC_PATH)


@pytest.fixture(scope="module")
def c550_hw() -> HardwareProfile:
    return load_hardware_profile(C550_HW_PATH)


def _make_synthetic_certified_fabric(num_gpus: int = 4) -> FabricProfile:
    """Build a synthetic 4-GPU 2-island FabricProfile with strictly certified domain & link capacities."""
    endpoints = tuple(f"gpu{i}" for i in range(num_gpus))
    links = []
    egress_members: Dict[str, list[str]] = {ep: [] for ep in endpoints}
    ingress_members: Dict[str, list[str]] = {ep: [] for ep in endpoints}
    bridge_members: list[str] = []
    all_lids: list[str] = []

    for i, src in enumerate(endpoints):
        for j, dst in enumerate(endpoints):
            if i == j:
                continue
            lid = f"{src}->{dst}"
            cross_island = (i < num_gpus // 2) != (j < num_gpus // 2)
            doms = [f"egress_{src}", f"ingress_{dst}", "global_bisection"]
            if cross_island:
                doms.append("inter_island_bridge")
                bridge_members.append(lid)
            egress_members[src].append(lid)
            ingress_members[dst].append(lid)
            all_lids.append(lid)
            links.append(
                DirectedLink(
                    source=src,
                    destination=dst,
                    alpha_us=5.0 if not cross_island else 8.0,
                    sustained_GBps=50.0 if not cross_island else 40.0,
                    certified_max_GBps=64.0,
                    domain_ids=tuple(doms),
                    link_id=lid,
                    support="supported",
                    status="documented",
                    evidence_ids=("synth.doc.link",),
                )
            )

    domains = []
    for ep in endpoints:
        domains.append(
            ContentionDomain(
                domain_id=f"egress_{ep}",
                kind="endpoint_egress",
                certified_capacity_GBps=128.0,
                sustained_capacity_GBps=100.0,
                member_links=tuple(egress_members[ep]),
                status="documented",
                evidence_ids=("synth.doc.egress",),
            )
        )
        domains.append(
            ContentionDomain(
                domain_id=f"ingress_{ep}",
                kind="endpoint_ingress",
                certified_capacity_GBps=128.0,
                sustained_capacity_GBps=110.0,
                member_links=tuple(ingress_members[ep]),
                status="documented",
                evidence_ids=("synth.doc.ingress",),
            )
        )
    domains.append(
        ContentionDomain(
            domain_id="inter_island_bridge",
            kind="inter_domain_switch",
            certified_capacity_GBps=120.0,
            sustained_capacity_GBps=90.0,
            member_links=tuple(bridge_members),
            status="documented",
            evidence_ids=("synth.doc.bridge",),
        )
    )
    domains.append(
        ContentionDomain(
            domain_id="global_bisection",
            kind="fabric_bisection",
            certified_capacity_GBps=400.0,
            sustained_capacity_GBps=320.0,
            member_links=tuple(all_lids),
            status="documented",
            evidence_ids=("synth.doc.bisection",),
        )
    )

    modes = (
        TransportMode(
            mode_id="p2p_dma_unidirectional",
            support="supported",
            status="measured",
            alpha_us=5.0,
            sustained_GBps=50.0,
            evidence_ids=("synth.tm.dma",),
        ),
        TransportMode(
            mode_id="p2p_cu_remote_store_unidirectional",
            support="supported",
            status="measured",
            alpha_us=7.0,
            sustained_GBps=48.0,
            evidence_ids=("synth.tm.cu",),
        ),
    )

    cert_limits = {
        "inter_island_bridge": EvidenceValue(
            status="documented",
            support="supported",
            unit="GB/s",
            scope="fabric",
            value=120.0,
            evidence_ids=("synth.doc.bridge",),
        )
    }

    return FabricProfile(
        profile_id="synthetic-certified-fabric-v1",
        endpoints=endpoints,
        directed_links=tuple(links),
        contention_domains=tuple(domains),
        routing_options=({"route_id": "direct_p2p", "hops": 1},),
        transport_modes=modes,
        measured_service_curves={},
        certified_capacity_limits=cert_limits,
        evidence_archive=ArchiveReference(uri="synthetic/manifest.json", sha256="a" * 64),
    )


# ============================================================================
# 1. Three-Layer Conservation & Validation Tests
# ============================================================================


def test_layer_a_and_b_invariants_and_backward_compat() -> None:
    est = FabricTransferEstimate(bottleneck_link="gpu0->gpu1", transfer_time_us=42.5)
    assert est.bottleneck_link == "gpu0->gpu1"
    assert est.transfer_time_us == 42.5

    # Layer B self-transfer M_ii^(s) == 0 is strictly enforced
    with pytest.raises(ValueError, match="self-transfer forbidden"):
        DirectedTransfer(src=2, dst=2, bytes_sent=1024)

    # Layer A root_rank required for broadcast/reduce
    with pytest.raises(ValueError, match="root_rank is required"):
        SemanticTraffic(collective_kind="broadcast", ranks=(0, 1, 2, 3), payload_bytes_per_rank=4096)

    # Layer A MoE invariant 0 <= U_ij <= R_ij enforced
    with pytest.raises(ValueError, match="0 <= U_ij <= R_ij"):
        SemanticTraffic(
            collective_kind="moe_dispatch",
            ranks=(0, 1),
            raw_assignment_matrix_R={(0, 1): 10},
            dedup_routing_matrix_U={(0, 1): 12},
            token_bytes=4096,
        )


def test_automatic_locality_discovery_on_c550_fabric(c550_fabric: FabricProfile) -> None:
    groups = discover_locality_groups(tuple(range(8)), c550_fabric)
    assert groups == ((0, 1, 2, 3), (4, 5, 6, 7))


@pytest.mark.parametrize("ranks", [(0, 1, 2, 3, 4, 5, 6, 7), (0, 1, 2, 4, 5)])
@pytest.mark.parametrize("payload_bytes", [67_108_864, 1_000_003])
def test_three_layer_conservation_across_all_six_families(
    c550_fabric: FabricProfile,
    ranks: Tuple[int, ...],
    payload_bytes: int,
) -> None:
    semantics = [
        SemanticTraffic("allreduce", ranks, payload_bytes_per_rank=payload_bytes, dtype="bf16"),
        SemanticTraffic("allgather", ranks, payload_bytes_per_rank=payload_bytes, dtype="bf16"),
        SemanticTraffic("reducescatter", ranks, payload_bytes_per_rank=payload_bytes, dtype="bf16"),
        SemanticTraffic(
            "broadcast", ranks, payload_bytes_per_rank=payload_bytes, dtype="bf16", root_rank=ranks[0]
        ),
        SemanticTraffic(
            "reduce", ranks, payload_bytes_per_rank=payload_bytes, dtype="bf16", root_rank=ranks[-1]
        ),
        SemanticTraffic("alltoall", ranks, payload_bytes_per_rank=payload_bytes, dtype="bf16"),
        SemanticTraffic(
            "p2p",
            ranks,
            p2p_matrix_bytes={(ranks[0], ranks[-1]): payload_bytes, (ranks[1], ranks[0]): payload_bytes // 2},
            dtype="bf16",
        ),
    ]

    families_seen: set[str] = set()
    for sem in semantics:
        plans = enumerate_collective_plans(sem, c550_fabric, transport_modes=("dma", "cu"))
        assert plans, f"Expected non-empty plans for {sem.collective_kind}"
        for plan in plans:
            families_seen.add(plan.algorithm_family)
            audit = verify_layer_b_conservation(plan, sem)
            assert audit["valid"] is True
            assert plan.total_tx_bytes == plan.total_rx_bytes

            # Check Layer C routing conservation: sum(X_e) == total_tx_bytes (1-hop mesh)
            # and domain volumes match exact sum of member link traffic!
            route = route_transfer_plan(plan, c550_fabric)
            assert route.support_status == "supported"
            assert route.total_routed_link_bytes == plan.total_tx_bytes
            assert math.isclose(
                route.domain_volumes_bytes["fabric_all_to_all"],
                float(plan.total_tx_bytes),
                rel_tol=1e-12,
                abs_tol=1e-9,
            )
            for r in ranks:
                ep = c550_fabric.endpoints[r]
                assert math.isclose(
                    route.egress_domain_volumes_bytes[f"egress_{ep}"],
                    float(plan.tx_bytes_by_rank[r]),
                    rel_tol=1e-12,
                    abs_tol=1e-9,
                )
                assert math.isclose(
                    route.ingress_domain_volumes_bytes[f"ingress_{ep}"],
                    float(plan.rx_bytes_by_rank[r]),
                    rel_tol=1e-12,
                    abs_tol=1e-9,
                )

    assert families_seen == set(SUPPORTED_ALGORITHM_FAMILIES)


def test_double_binary_tree_complementary_node_utilization() -> None:
    """Verify no interior node is a 2-child sender in both dual trees (`tree_A` and `tree_B`)."""
    ranks = tuple(range(8))
    p = 16 * 1024 * 1024
    sem_ar = SemanticTraffic("allreduce", ranks, payload_bytes_per_rank=p, dtype="bf16")
    dbt_ar = build_double_binary_tree_plan(sem_ar, transport_mode="cu", pipeline_chunks=1)
    assert dbt_ar.total_tx_bytes == 2 * (len(ranks) - 1) * p
    # In naive single binary tree allreduce, 2-child interior nodes transmit 3*P (P reduce + 2*P bcast);
    # in complementary double binary tree, EVERY interior node transmits at most 2*P!
    for r, tx_b in dbt_ar.tx_bytes_by_rank.items():
        assert tx_b <= 2 * p, f"Rank {r} over-utilized in double binary tree: TX={tx_b} > 2*P={2*p}"

    sem_bc = SemanticTraffic("broadcast", ranks, payload_bytes_per_rank=p, dtype="bf16", root_rank=0)
    dbt_bc = build_double_binary_tree_plan(sem_bc, transport_mode="cu", pipeline_chunks=2)
    assert dbt_bc.total_tx_bytes == (len(ranks) - 1) * p
    for r in ranks[1:]:
        assert dbt_bc.rx_bytes_by_rank[r] == p
        # Non-root ranks never transmit 2*P (naive single binary tree interior node would send 2*P!)
        assert dbt_bc.tx_bytes_by_rank[r] <= p


def test_hierarchical_allreduce_reduces_inter_numa_bridge_volume(c550_fabric: FabricProfile) -> None:
    """Hierarchical 2-level AllReduce slashes cross-NUMA bridge traffic vs direct full-mesh AllReduce."""
    sem = SemanticTraffic(
        collective_kind="allreduce",
        ranks=tuple(range(8)),
        payload_bytes_per_rank=64 * 1024 * 1024,
        dtype="bf16",
    )
    mesh_plan = build_direct_mesh_plan(sem, transport_mode="cu")
    hier_plan = build_hierarchical_plan(sem, c550_fabric, transport_mode="cu")

    # Both achieve exact 2*(N-1)/N * P bytes per rank!
    assert hier_plan.tx_bytes_by_rank == mesh_plan.tx_bytes_by_rank

    mesh_route = route_transfer_plan(mesh_plan, c550_fabric)
    hier_route = route_transfer_plan(hier_plan, c550_fabric)
    assert (
        hier_route.domain_volumes_bytes["inter_numa_bridge"]
        < 0.30 * mesh_route.domain_volumes_bytes["inter_numa_bridge"]
    )


# ============================================================================
# 2. Strict vs Empirical Fabric Certificate Tests
# ============================================================================


def test_strict_bounds_none_on_empirical_c550_profile(c550_fabric: FabricProfile) -> None:
    sem = SemanticTraffic(
        collective_kind="allreduce",
        ranks=tuple(range(8)),
        payload_bytes_per_rank=67_108_864,
        dtype="bf16",
    )
    plan = build_ring_plan(sem, transport_mode="dma")
    ev = evaluate_collective_plan(plan, c550_fabric)

    assert ev.support_status == "supported"
    assert ev.L_plan_strict_us is None
    assert ev.L_op_strict_us is None
    assert ev.certificate_status == "unavailable"
    assert ev.bound_certificate.strict_bound_us is None
    assert ev.bound_certificate.certificate_status == "unavailable"
    # Empirical cut reference is populated and strictly <= predicted T_comm_us
    assert ev.L_plan_empirical_cut_us is not None and ev.L_plan_empirical_cut_us > 0.0
    assert ev.T_comm_us is not None and ev.L_plan_empirical_cut_us <= ev.T_comm_us
    # Never silently claim "validated"
    assert ev.evidence_status in ("interpolated", "extrapolated")


def test_strict_bounds_certified_on_synthetic_fabric() -> None:
    synth_fabric = _make_synthetic_certified_fabric(num_gpus=4)
    p_bytes = 64_000_000  # 64 MB decimal for exact math check

    # 1. Broadcast: every non-root rank must receive 64 MB across ingress domain certified at 128 GB/s -> >= 500 us
    sem_bc = SemanticTraffic(
        collective_kind="broadcast",
        ranks=(0, 1, 2, 3),
        payload_bytes_per_rank=p_bytes,
        dtype="fp16",
        root_rank=0,
    )
    for bc_plan in enumerate_collective_plans(sem_bc, synth_fabric, transport_modes=("dma", "cu")):
        ev = evaluate_collective_plan(bc_plan, synth_fabric)
        assert ev.certificate_status == "certified"
        assert ev.L_plan_strict_us is not None and ev.L_plan_strict_us > 0.0
        assert ev.L_op_strict_us is not None and ev.L_op_strict_us > 0.0
        # Crossing inter_island_bridge (certified 120 GB/s) requires >= 64 MB / 120 GB/s = 533.333 us!
        assert ev.L_op_strict_us == pytest.approx(64_000_000.0 / (120.0 * 1.0e3), rel=1e-6)
        assert ev.L_op_strict_us <= ev.L_plan_strict_us + 1e-9
        assert ev.T_comm_us is not None and ev.L_plan_strict_us <= ev.T_comm_us + 1e-9

    # 2. AllToAll crossing inter-island bridge
    sem_a2a = SemanticTraffic(
        collective_kind="alltoall",
        ranks=(0, 1, 2, 3),
        payload_bytes_per_rank=p_bytes,
        dtype="fp16",
    )
    a2a_plan = build_direct_mesh_plan(sem_a2a, transport_mode="dma")
    ev_a2a = evaluate_collective_plan(a2a_plan, synth_fabric)
    assert ev_a2a.certificate_status == "certified"
    assert ev_a2a.L_plan_strict_us is not None and ev_a2a.L_plan_strict_us > 0.0
    assert ev_a2a.L_op_strict_us == pytest.approx(ev_a2a.L_plan_strict_us, rel=1e-6)
    assert ev_a2a.T_comm_us is not None and ev_a2a.L_plan_strict_us <= ev_a2a.T_comm_us + 1e-9


# ============================================================================
# 3. C550 DMA vs CU Fan-Out & Fan-In Asymmetry + Extrapolation Flagging
# ============================================================================


def test_c550_cu_vs_dma_fanout_broadcast_speedup(c550_fabric: FabricProfile) -> None:
    """7-way Broadcast / ScatterAllGather with CU transport achieves ~2x higher bandwidth than DMA on C550."""
    # 112 MiB payload => 16 MiB per peer across 7 non-root peers
    payload_bytes = 7 * 16 * 1024 * 1024
    sem_bcast = SemanticTraffic(
        collective_kind="broadcast",
        ranks=tuple(range(8)),
        payload_bytes_per_rank=payload_bytes,
        dtype="bf16",
        root_rank=0,
    )

    # 1. Direct 1-to-7 fan-out: root fans out to all 7 peers simultaneously
    naive_dma = build_direct_mesh_plan(sem_bcast, transport_mode="dma", broadcast_mode="naive_fanout")
    naive_cu = build_direct_mesh_plan(sem_bcast, transport_mode="cu_direct", broadcast_mode="naive_fanout")
    ev_naive_dma = evaluate_collective_plan(naive_dma, c550_fabric)
    ev_naive_cu = evaluate_collective_plan(naive_cu, c550_fabric)
    assert ev_naive_dma.T_comm_us is not None and ev_naive_cu.T_comm_us is not None
    # Measured C550 k=7 fanout: ~52.7 GB/s DMA vs ~119.5 GB/s CU (> 2.0x faster!)
    assert ev_naive_dma.T_comm_us / ev_naive_cu.T_comm_us >= 1.95
    assert ev_naive_cu.effective_egress_gbps is not None
    assert ev_naive_dma.effective_egress_gbps is not None
    assert ev_naive_cu.effective_egress_gbps >= 100.0
    assert 48.0 <= ev_naive_dma.effective_egress_gbps <= 56.0

    # 2. Striped 7-way direct broadcast (Round 0: 7-way root scatter + Round 1: 6-way striped duplex peer gather)
    striped_dma = build_direct_mesh_plan(sem_bcast, transport_mode="dma", broadcast_mode="striped")
    striped_cu = build_direct_mesh_plan(sem_bcast, transport_mode="cu", broadcast_mode="striped")
    ev_striped_dma = evaluate_collective_plan(striped_dma, c550_fabric)
    ev_striped_cu = evaluate_collective_plan(striped_cu, c550_fabric)
    assert ev_striped_dma.T_comm_us is not None and ev_striped_cu.T_comm_us is not None
    assert ev_striped_dma.T_comm_us / ev_striped_cu.T_comm_us >= 1.85

    # 3. Scatter + Mesh AllGather broadcast
    sag_dma = build_scatter_allgather_plan(sem_bcast, transport_mode="dma", gather_style="mesh")
    sag_cu = build_scatter_allgather_plan(sem_bcast, transport_mode="cu", gather_style="mesh")
    ev_sag_dma = evaluate_collective_plan(sag_dma, c550_fabric)
    ev_sag_cu = evaluate_collective_plan(sag_cu, c550_fabric)
    assert ev_sag_dma.T_comm_us is not None and ev_sag_cu.T_comm_us is not None
    assert ev_sag_dma.T_comm_us / ev_sag_cu.T_comm_us >= 1.85

    # Best enumerated Broadcast plan automatically selects CU over DMA for large payload
    best_ev, _ = simulate_collective(sem_bcast, c550_fabric, transport_modes=("dma", "cu"))
    assert best_ev.plan.transport_family == "cu"


def test_c550_fanin_vs_fanout_ingress_egress_asymmetry(c550_fabric: FabricProfile) -> None:
    """7-to-1 fan-in (~270-286 GB/s) is >2x faster than 1-to-7 fan-out (~52-120 GB/s) for identical total volume."""
    per_peer_bytes = 16 * 1024 * 1024
    # 7-to-1 fan-in onto gpu0 (112 MiB total ingress)
    fanin_sem = SemanticTraffic(
        collective_kind="p2p",
        ranks=tuple(range(8)),
        p2p_matrix_bytes={(r, 0): per_peer_bytes for r in range(1, 8)},
        dtype="bf16",
    )
    # 1-to-7 fan-out from gpu0 (112 MiB total egress)
    fanout_sem = SemanticTraffic(
        collective_kind="p2p",
        ranks=tuple(range(8)),
        p2p_matrix_bytes={(0, r): per_peer_bytes for r in range(1, 8)},
        dtype="bf16",
    )
    for mode in ("dma", "cu"):
        ev_in = evaluate_collective_plan(build_direct_mesh_plan(fanin_sem, transport_mode=mode), c550_fabric)
        ev_out = evaluate_collective_plan(build_direct_mesh_plan(fanout_sem, transport_mode=mode), c550_fabric)
        assert ev_in.T_comm_us is not None and ev_out.T_comm_us is not None
        assert ev_in.cluster_aggregate_gbps is not None and ev_out.cluster_aggregate_gbps is not None
        assert ev_in.cluster_aggregate_gbps >= 250.0
        assert ev_in.T_comm_us < 0.5 * ev_out.T_comm_us


def test_extrapolation_flagged_beyond_measured_curves(c550_fabric: FabricProfile) -> None:
    """Message sizes outside measured [4 KiB, 64 MiB / 112 MiB] flag 'extrapolated' (never 'validated')."""
    # Huge 512 MiB P2P transfer exceeds F1 max 64 MiB
    sem_large = SemanticTraffic(
        collective_kind="p2p",
        ranks=(0, 1),
        payload_bytes_per_rank=512 * 1024 * 1024,
        dtype="bf16",
    )
    ev_large = evaluate_collective_plan(build_direct_mesh_plan(sem_large, transport_mode="dma"), c550_fabric)
    assert ev_large.coverage_status == "extrapolated"
    assert ev_large.evidence_status == "extrapolated"

    # Tiny 256-byte P2P transfer is below F1 min 4096 B
    sem_tiny = SemanticTraffic(
        collective_kind="p2p",
        ranks=(0, 1),
        payload_bytes_per_rank=256,
        dtype="bf16",
    )
    ev_tiny = evaluate_collective_plan(build_direct_mesh_plan(sem_tiny, transport_mode="dma"), c550_fabric)
    assert ev_tiny.coverage_status == "extrapolated"
    assert ev_tiny.evidence_status == "extrapolated"


# ============================================================================
# 4. Skewed AllToAll & MoE Deduplication / Hotspot Physics Tests
# ============================================================================


def test_skewed_alltoall_hotspot_exceeds_uniform_latency(c550_fabric: FabricProfile) -> None:
    """Skewed AllToAll with identical total network bytes has strictly higher latency than uniform AllToAll."""
    ranks = tuple(range(8))
    per_pair_uniform = 16 * 1024 * 1024  # 56 * 16 MiB = 896 MiB total remote network bytes
    uniform_matrix = {(i, j): per_pair_uniform for i in ranks for j in ranks if i != j}
    total_remote_bytes = sum(uniform_matrix.values())

    # Receiver hotspot AllToAll (all 56 pairs active, exact same 896 MiB total!):
    # Each of the 7 peers sends 120 MiB to hot Rank 0 (7 * 120 = 840 MiB ingress on Rank 0)
    # and the remaining 56 MiB is spread evenly across the other 49 directed pairs.
    other_pairs = [(i, j) for i in ranks for j in ranks if i != j and j != 0]
    rem_bytes = total_remote_bytes - 7 * (120 * 1024 * 1024)
    q_rem, r_rem = divmod(rem_bytes, len(other_pairs))
    rx_hotspot_matrix: Dict[Tuple[int, int], int] = {
        (i, 0): 120 * 1024 * 1024 for i in range(1, 8)
    }
    for idx, pair in enumerate(other_pairs):
        rx_hotspot_matrix[pair] = q_rem + (1 if idx < r_rem else 0)
    assert sum(rx_hotspot_matrix.values()) == total_remote_bytes

    # Sender hotspot AllToAll (all 56 pairs active, exact same 896 MiB total!):
    # Hot Rank 0 sends 64 MiB to each of the 7 peers (448 MiB egress on Rank 0 vs 112 MiB uniform)
    tx_other_pairs = [(i, j) for i in ranks for j in ranks if i != j and i != 0]
    tx_rem_bytes = total_remote_bytes - 7 * (64 * 1024 * 1024)
    qt, rt = divmod(tx_rem_bytes, len(tx_other_pairs))
    tx_hotspot_matrix: Dict[Tuple[int, int], int] = {
        (0, j): 64 * 1024 * 1024 for j in range(1, 8)
    }
    for idx, pair in enumerate(tx_other_pairs):
        tx_hotspot_matrix[pair] = qt + (1 if idx < rt else 0)
    assert sum(tx_hotspot_matrix.values()) == total_remote_bytes

    sem_uni = SemanticTraffic("alltoall", ranks, p2p_matrix_bytes=uniform_matrix, dtype="bf16")
    sem_rx_hot = SemanticTraffic("alltoall", ranks, p2p_matrix_bytes=rx_hotspot_matrix, dtype="bf16")
    sem_tx_hot = SemanticTraffic("alltoall", ranks, p2p_matrix_bytes=tx_hotspot_matrix, dtype="bf16")

    for mode in ("dma", "cu"):
        ev_uni = evaluate_collective_plan(build_direct_mesh_plan(sem_uni, transport_mode=mode), c550_fabric)
        ev_rx_hot = evaluate_collective_plan(build_direct_mesh_plan(sem_rx_hot, transport_mode=mode), c550_fabric)
        ev_tx_hot = evaluate_collective_plan(build_direct_mesh_plan(sem_tx_hot, transport_mode=mode), c550_fabric)

        assert ev_uni.plan.total_tx_bytes == total_remote_bytes
        assert ev_rx_hot.plan.total_tx_bytes == total_remote_bytes
        assert ev_tx_hot.plan.total_tx_bytes == total_remote_bytes

        assert ev_uni.T_comm_us is not None
        assert ev_rx_hot.T_comm_us is not None
        assert ev_tx_hot.T_comm_us is not None
        assert ev_rx_hot.T_comm_us > ev_uni.T_comm_us
        assert ev_tx_hot.T_comm_us > ev_uni.T_comm_us


def test_moe_dispatch_and_combine_dedup_vs_raw_and_local_work(c550_fabric: FabricProfile) -> None:
    """MoE deduplicated routing `U_ij < R_ij` reduces network bytes & latency while preserving local `R_ii` work."""
    ranks = tuple(range(8))
    token_bytes = 8192  # e.g., 4096 hidden dim * bf16

    raw_r: Dict[Tuple[int, int], int] = {}
    dedup_u: Dict[Tuple[int, int], int] = {}
    for i in ranks:
        for j in ranks:
            if i == j:
                # Local expert assignments R_ii = 512 tokens, U_ii = 320 unique tokens
                raw_r[(i, j)] = 512
                dedup_u[(i, j)] = 320
            elif j == 4:
                # Hot expert group on Rank 4: top-2 routing hits 2 local experts on Rank 4
                raw_r[(i, j)] = 1024
                dedup_u[(i, j)] = 560
            else:
                raw_r[(i, j)] = 256
                dedup_u[(i, j)] = 180

    sem_disp = SemanticTraffic(
        collective_kind="moe_dispatch",
        ranks=ranks,
        raw_assignment_matrix_R=raw_r,
        dedup_routing_matrix_U=dedup_u,
        tokens_per_expert_ne=tuple([2048] * 16),
        token_bytes=token_bytes,
        dtype="bf16",
    )

    plan_dedup = build_direct_mesh_plan(sem_disp, transport_mode="cu", dedup=True)
    plan_raw = build_direct_mesh_plan(sem_disp, transport_mode="cu", dedup=False)

    assert plan_dedup.dedup_applied is True
    assert plan_raw.dedup_applied is False
    assert plan_dedup.total_tx_bytes < plan_raw.total_tx_bytes

    # Both retain identical local semantic work `sum_i R_ii * token_bytes` (with M_ii == 0 on network!)
    expected_local = len(ranks) * 512 * token_bytes
    assert plan_dedup.total_local_semantic_bytes == expected_local
    assert plan_raw.total_local_semantic_bytes == expected_local

    ev_dedup = evaluate_collective_plan(plan_dedup, c550_fabric)
    ev_raw = evaluate_collective_plan(plan_raw, c550_fabric)
    assert ev_dedup.T_comm_us is not None and ev_raw.T_comm_us is not None
    assert ev_dedup.T_comm_us < ev_raw.T_comm_us

    # Paired moe_combine transposes sender <-> receiver cleanly
    sem_comb = sem_disp.as_moe_combine()
    plan_comb = build_direct_mesh_plan(sem_comb, transport_mode="cu", dedup=True)
    assert plan_comb.tx_bytes_by_rank == plan_dedup.rx_bytes_by_rank
    assert plan_comb.rx_bytes_by_rank == plan_dedup.tx_bytes_by_rank


# ============================================================================
# 5. Contention Fitting & Chunked Compute-Comm Overlap Pipeline (`H=1,2,3,4,8`)
# ============================================================================


def test_f4_contention_fitting_and_concurrent_pair_bounds() -> None:
    f4_records = [
        # Compute-heavy control under DMA: 0 CU drain
        {
            "compute_regime": "compute_heavy",
            "transport_mode": "dma",
            "T_G_solo": 200.0,
            "T_C_solo": 150.0,
            "T_G_conc": 200.0,
            "T_C_conc": 150.0,
            "T_joint": 203.0,
        },
        # Compute-heavy control under CU: 20% CU drain during 153 us overlap -> T_G_conc = 230.6 us
        {
            "compute_regime": "compute_heavy",
            "transport_mode": "cu_remote_store",
            "T_G_solo": 200.0,
            "T_C_solo": 150.0,
            "T_G_conc": 230.6,
            "T_C_conc": 153.0,
            "T_joint": 234.6,
        },
        # HBM-heavy control under CU: additional HBM contention stretches both G and C
        {
            "compute_regime": "hbm_heavy",
            "transport_mode": "cu_remote_store",
            "T_G_solo": 200.0,
            "T_C_solo": 200.0,
            "T_G_conc": 300.0,
            "T_C_conc": 260.0,
            "T_joint": 304.0,
        },
    ]
    cm = ContentionModel.from_f4_measurements(f4_records, evidence_ids=("p50.f4.overlap",))
    assert cm.comm_cu_fraction == pytest.approx(0.20, rel=1e-3)
    assert cm.hbm_interference_factor > 0.25
    assert cm.launch_serialization_us == pytest.approx(4.0, rel=1e-3)

    # Verify strict sandwich bounds for all regimes, transports, and tuple unpacking
    for regime in ("compute_bound", "mixed", "memory_bound"):
        for mode in ("dma", "cu"):
            res = evaluate_concurrent_pair(180.0, 140.0, regime, mode, cm)
            tg, tc, tj = res
            assert tg >= 180.0
            assert tc >= 140.0
            assert tj >= max(180.0, 140.0)
            assert tj <= 180.0 + 140.0 + cm.launch_serialization_us + 1e-9

    # CU transport degrades compute-bound kernel more than DMA transport
    pair_dma = evaluate_concurrent_pair(200.0, 160.0, "compute_bound", "dma", cm)
    pair_cu = evaluate_concurrent_pair(200.0, 160.0, "compute_bound", "cu", cm)
    assert pair_cu.T_G_conc_us > pair_dma.T_G_conc_us
    assert pair_cu.T_joint_us > pair_dma.T_joint_us


@pytest.mark.parametrize("pattern", ["row_parallel_gemm_ar", "ag_col_parallel_gemm"])
def test_chunked_overlap_h_1_2_3_4_8_schedules_and_contention_monotonicity(pattern: str) -> None:
    unchunked_g = 400.0
    unchunked_c = 320.0
    cm_low = ContentionModel(comm_cu_fraction=0.05, hbm_interference_factor=0.05, launch_serialization_us=1.0)
    cm_high = ContentionModel(comm_cu_fraction=0.35, hbm_interference_factor=0.60, launch_serialization_us=3.0)

    for h in (1, 2, 3, 4, 8):
        # Realistic per-chunk startup tax: 6 us per GEMM chunk + 12 us per comm chunk
        chunk_g = [unchunked_g / h + (6.0 if h > 1 else 0.0) for _ in range(h)]
        chunk_c = [unchunked_c / h + (12.0 if h > 1 else 0.0) for _ in range(h)]

        res_low = evaluate_chunked_overlap(
            pattern=pattern,
            chunk_count_H=h,
            chunk_compute_times_us=chunk_g,
            chunk_comm_times_us=chunk_c,
            compute_regime="mixed",
            transport_mode="cu",
            contention=cm_low,
            unchunked_compute_us=unchunked_g,
            unchunked_comm_us=unchunked_c,
        )
        res_high = evaluate_chunked_overlap(
            pattern=pattern,
            chunk_count_H=h,
            chunk_compute_times_us=chunk_g,
            chunk_comm_times_us=chunk_c,
            compute_regime="mixed",
            transport_mode="cu",
            contention=cm_high,
            unchunked_compute_us=unchunked_g,
            unchunked_comm_us=unchunked_c,
        )

        if h == 1:
            assert res_low.T_serial_unchunked_us == pytest.approx(720.0)
            assert res_low.T_serial_chunked_us == pytest.approx(720.0)
            assert res_low.T_overlapped_us == pytest.approx(720.0)
        else:
            # 1. Real chunking tax: T_serial_chunked > T_serial_unchunked
            assert res_low.T_serial_chunked_us > res_low.T_serial_unchunked_us
            assert res_low.chunking_tax_us > 0.0
            # 2. Genuine pipeline overlap speedup: T_overlapped < T_serial_chunked
            assert res_low.T_overlapped_us < res_low.T_serial_chunked_us
            # 3. For moderate H (2, 3, 4), overlapped beats unchunked serial!
            if h in (2, 3, 4):
                assert res_low.T_overlapped_us < res_low.T_serial_unchunked_us
            # 4. Higher HBM/CU contention strictly increases overlapped latency
            assert res_high.T_overlapped_us > res_low.T_overlapped_us


def test_simulate_tp_chunked_overlap_with_real_gemm_and_fabric(
    c550_hw: HardwareProfile,
    c550_fabric: FabricProfile,
) -> None:
    """End-to-end TP GEMM + collective chunk sweep using `op_sim.predict.simulate` and `c550_fabric`."""
    from gpu_perf_sim.op_sim.plans import (
        DependencyEdge,
        GridPlan,
        InstructionGroup,
        KernelPlan,
        LiveValueEstimate,
        LoopPhase,
        MemoryAccess,
        ProgramPlan,
    )
    from gpu_perf_sim.op_sim.predict import simulate

    ctx = ExecutionContext(context_id="tp_overlap_test", timing_mode="stream_amortized")
    num_contract = NumericalContract(compute_dtype="bf16", accum_dtype="fp32", output_dtype="bf16")

    def _eval_explicit_contraction_plan(chunk_op: OperatorSpec) -> float:
        m_c = int(chunk_op.params["M"])
        n_c = int(chunk_op.params["N"])
        k_c = int(chunk_op.params["K"])
        tm, tn, tk = 128, 128, 64
        ctas_m = max(1, (m_c + tm - 1) // tm)
        ctas_n = max(1, (n_c + tn - 1) // tn)
        ctas = ctas_m * ctas_n
        k_iters = max(1, (k_c + tk - 1) // tk)
        a_bytes = m_c * k_c * 2
        b_bytes = k_c * n_c * 2
        c_bytes = m_c * n_c * 2
        grid = GridPlan((ctas, 1, 1), 256, (ctas_m, ctas_n), productive_ctas=ctas)
        rd_a = MemoryAccess(
            access_id="rd_a",
            allocation_id="A",
            direction="read",
            element_bytes=2,
            vector_bytes_per_lane=16,
            lane_address_pattern="contiguous",
            active_lanes_per_wave=64,
            row_pitch_bytes=max(16, k_c * 2),
            cta_contiguous_span_bytes=min(a_bytes, tm * tk * 2),
            unique_bytes=a_bytes,
            allocated_bytes=a_bytes,
            issued_bytes_per_cta=min(a_bytes, tm * k_c * 2),
            issued_byte_scope="per_cta_per_phase",
        )
        rd_b = MemoryAccess(
            access_id="rd_b",
            allocation_id="B",
            direction="read",
            element_bytes=2,
            vector_bytes_per_lane=16,
            lane_address_pattern="contiguous",
            active_lanes_per_wave=64,
            row_pitch_bytes=max(16, n_c * 2),
            cta_contiguous_span_bytes=min(b_bytes, tk * tn * 2),
            unique_bytes=b_bytes,
            allocated_bytes=b_bytes,
            issued_bytes_per_cta=min(b_bytes, k_c * tn * 2),
            issued_byte_scope="per_cta_per_phase",
        )
        wr_c = MemoryAccess(
            access_id="wr_c",
            allocation_id="C",
            direction="write",
            element_bytes=2,
            vector_bytes_per_lane=16,
            lane_address_pattern="contiguous",
            active_lanes_per_wave=64,
            row_pitch_bytes=max(16, n_c * 2),
            cta_contiguous_span_bytes=min(c_bytes, tm * tn * 2),
            unique_bytes=c_bytes,
            allocated_bytes=c_bytes,
            issued_bytes_per_cta=max(16, c_bytes // ctas),
            issued_byte_scope="per_cta_per_phase",
        )
        # 16x16x16_bf16 wave MMA = 2*16*16*16 = 8192 FLOPs per wave MMA instruction across 4 waves/CTA
        wave_mmas_per_iter = max(1.0, (min(m_c, tm) * min(n_c, tn) * min(k_c, tk)) / float(16 * 16 * 16 * 4))
        mma_inst = InstructionGroup(
            group_id="mma_bf16",
            op_class="16x16x16_bf16",
            count_per_wave=wave_mmas_per_iter,
            unit_kind="matrix_wave_inst",
            dtype="bf16",
            dependency_depth=2,
            active_waves_per_cta=4,
        )
        loop = LoopPhase(
            phase_id="k_loop",
            iterations=k_iters,
            instructions=(mma_inst,),
            memory_accesses=(rd_a, rd_b),
            edges=(DependencyEdge("rd_b", "mma_bf16", kind="memory_wait"),),
            staging_mode="async_global_to_shared",
            staging_depth=2,
        )
        ep = LoopPhase(phase_id="ep_store", iterations=1, instructions=(), memory_accesses=(wr_c,))
        kp = KernelPlan(
            "k_main",
            "main",
            grid,
            LiveValueEstimate(32, 16, 16, 4, 8, 4, shared_static_bytes=32768, pipeline_depth=2),
            loop_phases=(loop,),
            epilogue_phases=(ep,),
        )
        plan = ProgramPlan(f"plan_{chunk_op.operator_id}", chunk_op.operator_id, "tiled_mma", (kp,))
        res = simulate(chunk_op, c550_hw, ctx, candidate_plans=(plan,))
        assert res.T_hw_attainable_us is not None
        return float(res.T_hw_attainable_us)

    # 1. Large compute-rich TP GEMM (M=2048, N=4096, K=4096): chunking (H > 1) wins via real overlap!
    m_large, n_large, k_large = 2048, 4096, 4096
    op_large = OperatorSpec(
        operator_id="tp_row_gemm_large",
        family="contraction",
        tensors=(
            TensorSpec("A", (m_large, k_large), "bf16", is_input=True, is_output=False),
            TensorSpec("B", (k_large, n_large), "bf16", is_input=True, is_output=False),
            TensorSpec("C", (m_large, n_large), "bf16", is_input=False, is_output=True),
        ),
        params={"M": m_large, "N": n_large, "K": k_large},
        numerical_contract=num_contract,
        compulsory_flops=2 * m_large * n_large * k_large,
    )
    sweep_large = simulate_tp_chunked_overlap(
        op=op_large,
        hw=c550_hw,
        ctx=ctx,
        fabric=c550_fabric,
        ranks=tuple(range(8)),
        pattern="row_parallel_gemm_ar",
        candidate_H_values=(1, 2, 3, 4, 8),
        split_axis="N",
        transport_mode="dma",
        contention=ContentionModel(comm_cu_fraction=0.0, hbm_interference_factor=0.10, launch_serialization_us=1.0),
        compute_regime="compute_bound",
        chunk_compute_evaluator=_eval_explicit_contraction_plan,
    )
    assert set(sweep_large.results_by_H.keys()) == {1, 2, 3, 4, 8}
    assert sweep_large.optimal_H > 1
    assert sweep_large.best_result.T_overlapped_us < sweep_large.results_by_H[1].T_serial_unchunked_us

    # 2. Small latency-dominated TP GEMM (M=16, N=512, K=512): chunking tax is exposed in T_serial_chunked!
    m_small, n_small, k_small = 16, 512, 512
    op_small = OperatorSpec(
        operator_id="tp_ag_col_gemm_small",
        family="contraction",
        tensors=(
            TensorSpec("A", (m_small, k_small), "bf16", is_input=True, is_output=False),
            TensorSpec("B", (k_small, n_small), "bf16", is_input=True, is_output=False),
            TensorSpec("C", (m_small, n_small), "bf16", is_input=False, is_output=True),
        ),
        params={"M": m_small, "N": n_small, "K": k_small},
        numerical_contract=num_contract,
        compulsory_flops=2 * m_small * n_small * k_small,
    )
    sweep_small = simulate_tp_chunked_overlap(
        op=op_small,
        hw=c550_hw,
        ctx=ctx,
        fabric=c550_fabric,
        ranks=tuple(range(8)),
        pattern="ag_col_parallel_gemm",
        candidate_H_values=(1, 2, 4, 8),
        split_axis="M",
        transport_mode="dma",
        compute_regime="memory_bound",
        chunk_compute_evaluator=_eval_explicit_contraction_plan,
    )
    # Splitting M=16 into H=8 reloads full weights B 8 times + pays 8x ring AllGather startup!
    assert (
        sweep_small.results_by_H[8].T_serial_chunked_us
        > sweep_small.results_by_H[1].T_serial_unchunked_us
    )


def test_multihop_routing_and_unsupported_link_or_transport_handling() -> None:
    """Verify multi-hop shortest-path routing and graceful unsupported route/transport reporting."""
    endpoints = ("ep0", "ep1", "ep2", "ep3")
    # Unidirectional 4-node ring: ep0->ep1->ep2->ep3->ep0 (ep0->ep2 requires 2 hops!)
    ring_links = tuple(
        DirectedLink(
            source=endpoints[i],
            destination=endpoints[(i + 1) % 4],
            alpha_us=4.0,
            sustained_GBps=50.0,
            certified_max_GBps=60.0,
            domain_ids=("ring_domain",),
            link_id=f"{endpoints[i]}->{endpoints[(i + 1) % 4]}",
            support="supported",
            status="documented",
            evidence_ids=("synth.ring.link",),
        )
        for i in range(4)
    )
    dom = ContentionDomain(
        domain_id="ring_domain",
        kind="ring_switch",
        certified_capacity_GBps=200.0,
        sustained_capacity_GBps=160.0,
        member_links=tuple(dl.link_id for dl in ring_links),
        status="documented",
        evidence_ids=("synth.ring.dom",),
    )
    modes = (
        TransportMode(
            mode_id="p2p_dma_unidirectional",
            support="supported",
            status="measured",
            alpha_us=4.0,
            sustained_GBps=50.0,
            evidence_ids=("synth.ring.dma",),
        ),
        TransportMode(
            mode_id="p2p_cu_remote_store_unidirectional",
            support="unsupported",
            status="measured",
            alpha_us=None,
            sustained_GBps=None,
            evidence_ids=("synth.ring.cu_unsup",),
            reason="cu_remote_store_disabled_in_synthetic_test",
        ),
    )
    ring_fabric = FabricProfile(
        profile_id="synthetic-ring-fabric",
        endpoints=endpoints,
        directed_links=ring_links,
        contention_domains=(dom,),
        routing_options=({"route_id": "multihop_ring", "hops": 3},),
        transport_modes=modes,
        measured_service_curves={},
        certified_capacity_limits={},
        evidence_archive=ArchiveReference(uri="synthetic/manifest.json", sha256="b" * 64),
    )

    # 2-hop P2P transfer ep0 -> ep2 (10 MB traverses ep0->ep1 AND ep1->ep2 => 20 MB total routed link bytes)
    sem_p2p = SemanticTraffic("p2p", (0, 2), payload_bytes_per_rank=10_000_000, dtype="fp16")
    p_dma = build_direct_mesh_plan(sem_p2p, transport_mode="dma")
    ev_dma = evaluate_collective_plan(p_dma, ring_fabric)
    assert ev_dma.support_status == "supported"
    assert ev_dma.route_traffic.link_volumes_bytes["ep0->ep1"] == 10_000_000
    assert ev_dma.route_traffic.link_volumes_bytes["ep1->ep2"] == 10_000_000
    assert ev_dma.route_traffic.total_routed_link_bytes == 20_000_000
    assert ev_dma.route_traffic.domain_volumes_bytes["ring_domain"] == pytest.approx(20_000_000.0)
    assert ev_dma.L_plan_strict_us is not None and ev_dma.T_comm_us is not None
    assert ev_dma.L_plan_strict_us <= ev_dma.T_comm_us

    # Unsupported CU transport cleanly returns support_status == "unsupported"
    p_cu = build_direct_mesh_plan(sem_p2p, transport_mode="cu")
    ev_cu = evaluate_collective_plan(p_cu, ring_fabric)
    assert ev_cu.support_status == "unsupported"
    assert ev_cu.T_comm_us is None


def test_fabric_module_zero_vendor_or_framework_tokens_even_in_comments() -> None:
    fabric_src = (PROJECT_ROOT / "src" / "gpu_perf_sim" / "op_sim" / "fabric.py").read_text(encoding="utf-8").lower()
    forbidden = (
        "c550",
        "c600",
        "h100",
        "mi300",
        "metax",
        "nvidia",
        "maca",
        "cuda",
        "nccl",
        "mccl",
        "rccl",
        "torch",
        "vllm",
        "triton",
        "flash_attn",
        "c550_machine_opt",
        "bsm_direct",
    )
    hits = [tok for tok in forbidden if tok in fabric_src]
    assert not hits, f"Forbidden vendor/chip/framework tokens found in op_sim/fabric.py: {hits}"

