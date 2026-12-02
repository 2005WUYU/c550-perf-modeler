"""片间互联、跨机 GPUDirect RDMA 与计算-通信多流重叠拉伸白盒物理模型。

对应校准数据源（严格限定第 0~5 模块与纯显存硬件微探针）：
- 模块 3.1：PCIe H2D/D2H 与设备内拷贝带宽；
- 模块 4.1 / 4.2 及原生 8 卡环微探针：机内 MetaXLink 单向/双向/四路/八卡环 P2P 带宽与 MCCL 集合通信算法带宽查找表；
- 模块 4A(3)：计算流与通信流并发相互拉伸因子 (gamma_comp, gamma_comm) 及 comm-first 队列延迟；
- 模块 4B 及纯显存 24 卡 RoCE 微探针：单对跨机 RoCE 线速与多卡共享单节点网卡出口带宽守恒/多 QP 仲裁开销。
"""

from functools import lru_cache
import json
import math
from pathlib import Path
import re
from typing import Dict, List, Tuple

from ..schemas.kernel_schema import StageBreakdown, StageNode, StrategyPoint
from ..schemas.profile_schema import HardwareProfile
from ..schemas.types import CommOrderPolicy


def _interpolate_log_lut(lut: Dict[str, float], size_bytes: float) -> float:
    pts = sorted((float(k), float(v)) for k, v in lut.items())
    if not pts:
        return 1.0
    if size_bytes <= pts[0][0]:
        return pts[0][1]
    if size_bytes >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if x0 <= size_bytes <= x1:
            t = (math.log2(size_bytes) - math.log2(x0)) / max(1e-9, math.log2(x1) - math.log2(x0))
            return y0 * (1.0 - t) + y1 * t
    return pts[-1][1]


def _build_net_bw_lut(raw_algbw_lut: Dict[str, float], base_lat_us: float) -> Dict[str, float]:
    """将模块 4.2 含固定启动延迟的总算法带宽 B_alg(S)=S/T_total(S) 还原为纯传输净带宽 B_net(S)=S/(T_total(S)-T_base)。"""
    net_lut: Dict[str, float] = {}
    for k_str, alg_bw in raw_algbw_lut.items():
        sz = float(k_str)
        tot_us = (sz / (max(alg_bw, 0.05) * 1e9)) * 1e6
        xfer_us = max(1e-3, tot_us - base_lat_us)
        net_lut[k_str] = (sz / (xfer_us * 1e-6)) / 1e9
    return net_lut


def _resolve_collective_base_and_net_bw(
    ic,
    prim: str,
    intra_w: int,
    payload_bytes: float,
) -> Tuple[float, float]:
    """基于模块 4.2 实测表解析集合通信固定延迟 T_base 与消息规模相关的净传输算法带宽 B_net(S)。"""
    ar_key = f"allreduce_{intra_w}gpu"
    lut_key = f"{prim}_{intra_w}gpu" if f"{prim}_{intra_w}gpu" in ic.collective_algbw_lut_gbs else ar_key
    ar_base = ic.collective_base_latency_us.get(ar_key, 36.86)
    base_lat = ic.collective_base_latency_us.get(lut_key, ar_base)

    target_net_lut = _build_net_bw_lut(ic.collective_algbw_lut_gbs[lut_key], base_lat)
    pts = sorted((float(k), float(v)) for k, v in target_net_lut.items())
    if not pts:
        return base_lat, 1.0

    min_x, min_bw = pts[0]
    if payload_bytes < min_x and min_x > 262144.0 and ar_key in ic.collective_algbw_lut_gbs:
        # AG / RS / A2A 在模块 4.2 仅记录 >=16 MiB 档位；<16 MiB 区间按同卡数 AllReduce 实测净带宽饱和比缩放
        ar_net_lut = _build_net_bw_lut(ic.collective_algbw_lut_gbs[ar_key], ar_base)
        ar_bw_at_s = _interpolate_log_lut(ar_net_lut, payload_bytes)
        ar_bw_at_ref = max(0.1, _interpolate_log_lut(ar_net_lut, min_x))
        return base_lat, max(0.5, min_bw * (ar_bw_at_s / ar_bw_at_ref))

    return base_lat, max(0.5, _interpolate_log_lut(target_net_lut, payload_bytes))


def _interpolate_roce_lat_us(lut: Dict[str, Tuple[float, float]], payload_bytes: float) -> float:
    pts = sorted((float(k), float(v[0]), float(v[1])) for k, v in lut.items())
    if not pts:
        return 0.0
    if payload_bytes <= pts[0][0]:
        return pts[0][1]
    if payload_bytes >= pts[-1][0]:
        line_bw = max(0.05, pts[-1][2])
        return pts[0][1] + (payload_bytes / (line_bw * 1e9)) * 1e6
    for i in range(len(pts) - 1):
        b0, lat0, _ = pts[i]
        b1, lat1, _ = pts[i + 1]
        if b0 <= payload_bytes <= b1:
            alpha = (payload_bytes - b0) / max(1.0, b1 - b0)
            return lat0 * (1.0 - alpha) + lat1 * alpha
    return pts[-1][1]


def _intra_node_ring_per_rank_bw_gbs(ic) -> float:
    rpn = float(max(1, ic.ranks_per_node))
    if ic.intra_node_8gpu_ring_agg_bw_gbs is not None and ic.intra_node_8gpu_ring_agg_bw_gbs > 0:
        return ic.intra_node_8gpu_ring_agg_bw_gbs / rpn
    return ic.p2p_4way_bw_gbs / 4.0


def mccl_protocol_from_symbol(symbol: str, requested: str = "auto") -> str:
    """Keep FC and ring distinct when MCCL or a caller specifies the dispatch."""
    requested = requested.lower()
    if requested not in {"ll", "auto"}:
        return requested
    tokens = re.findall(r"[a-z0-9]+", symbol.lower())
    if requested == "ll" or "ll" in tokens:
        if any(re.fullmatch(r"fc\d*", token) for token in tokens):
            return "fc_ll"
        return "ring_ll" if "ring" in tokens else "ll"
    if len(tokens) > 1 and any(re.fullmatch(r"fc\d*", token) for token in tokens):
        return "fc_simple"
    return "simple" if "simple" in tokens else "auto"


@lru_cache(maxsize=1)
def _c550_dispatch_measurements():
    path = Path(__file__).resolve().parents[2] / "profiles" / "c550_mccl_dispatch.json"
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def _aligned_dispatch_probes(operation: str, world: int = 4):
    inventory = _c550_dispatch_measurements()
    world_obs = inventory.get("world_observations", {}).get(str(world))
    if world_obs is None:
        world_obs = inventory["observations"] if world == inventory["world"] else []
    rows = [(row["bytes_per_rank"], {mccl_protocol_from_symbol(s) for s in row["symbols"]})
            for row in world_obs if row["op"] == operation]
    fc_sizes = [size for size, protocols in rows if protocols in ({"fc_ll"}, {"fc_simple"})]
    alignment = math.gcd(*fc_sizes) if fc_sizes else 0
    aligned = sorted(row for row in rows if alignment and row[0] % alignment == 0)
    return alignment, aligned


def calibrated_mccl_protocol(profile: HardwareProfile, operation: str, world: int,
                             per_rank_bytes: float, dtype: str, *, link: str = "metaxlink",
                             physical_topology: str = "fully_connected",
                             mccl_package_version: str | None = None, reduction: str = "sum") -> str:
    """Infer FC_LL or FC_Simple only between agreeing dispatch probes with compatible alignment.

    The inventory records kernel symbols, never operation times. Ambiguous
    size transitions and unobserved layouts retain the default policy.
    """
    inventory = _c550_dispatch_measurements()
    library = inventory.get("library")
    supported_worlds = {int(inventory["world"])} | {
        int(k) for k in inventory.get("world_observations", {})
    }
    scalar_type = dtype.lower().split("::")[-1].split(".")[-1].replace("bfloat16", "bf16")
    if (not library or profile.quota.arch_code != inventory["arch"] or world not in supported_worlds
            or scalar_type != inventory["dtype"] or link.lower() != inventory["link"]
            or physical_topology.lower() != library["physical_topology"]
            or (operation == "all_reduce" and reduction.lower() != "sum")
            or library["toolkit"] not in profile.quota.driver_and_toolchain.split(" / ")
            or (mccl_package_version is not None and mccl_package_version != library["package_version"])):
        return "auto"
    alignment, aligned = _aligned_dispatch_probes(operation, world)
    if not alignment or per_rank_bytes % alignment:
        return "auto"
    lower = next((protocols for size, protocols in reversed(aligned) if size <= per_rank_bytes), set())
    upper = next((protocols for size, protocols in aligned if size >= per_rank_bytes), set())
    if lower == upper == {"fc_ll"}:
        return "fc_ll"
    if lower == upper == {"fc_simple"}:
        return "fc_simple"
    return "auto"


def _ll_link_startup_us(profile: HardwareProfile) -> float:
    return max(0.5, profile.interconnect.p2p_min_latency_us
               - profile.quota.standalone_event_envelope_us
               + 0.5 * profile.quota.launch_overhead_graph_us)


def _fully_connected_ll_us(primitive: str, size: float, ranks: int, profile: HardwareProfile) -> float:
    """One direct peer exchange, with LL flags occupying half the wire bytes."""
    ic = profile.interconnect
    peers = ranks - 1
    peer_payload = size if primitive == "allreduce" else size / ranks
    egress = peers * ic.p2p_uni_bw_gbs
    # A multi-peer sender shares its injection bandwidth. Estimate sustained rank
    # egress from the largest same-world AllGather probe, counted as total output.
    # The 4-way P2P probe uses disjoint pairs and does not measure this quantity.
    gather_lut = ic.collective_algbw_lut_gbs.get(f"allgather_{ranks}gpu")
    if peers > 1 and gather_lut:
        largest = max(gather_lut, key=int)
        egress = min(egress, gather_lut[largest] * peers / ranks)
    wire_bytes = 2.0 * peers * peer_payload
    return _ll_link_startup_us(profile) + wire_bytes / (1000.0 * egress)


def estimate_comm_stage_us(
    stage: StageNode,
    payload_bytes: float,
    profile: HardwareProfile,
    *,
    active_gpu_context: bool = False,
    execution_scope: str = "standalone_event",
    protocol: str = "auto",
) -> float:
    """评估单次集合通信、P2P、跨机 RoCE RDMA 或 PCIe/DMA 拷贝阶段的执行耗时 (us)。

    execution_scope:
    - "standalone_event"（默认）：独立双进程 macaEvent 包络计时口径，与模块 4.2 微探针标定表 100% 对齐；
    - "device_kernel"：活跃流背靠背下发或 CUDAGraph 重放内的设备端纯通信核口径（扣除双进程主机事件包络开销，
      并支持自动或显式区分 MCCL LL 内联小包协议与 Simple 共享显存协议）。
    """
    if execution_scope not in {"standalone_event", "device_kernel"}:
        raise ValueError(f"Unsupported communication execution_scope: {execution_scope!r}")
    proto_norm = (protocol or "auto").lower()
    if proto_norm not in {"auto", "simple", "ll", "fc_ll", "fc_simple", "ring_ll"}:
        raise ValueError(f"Unsupported communication protocol: {protocol!r}")

    ic = profile.interconnect
    mv = profile.movement
    prim = (stage.comm_primitive or "allreduce").lower()
    w = max(1, stage.comm_world_size)
    rpn = max(1, ic.ranks_per_node)
    dma_prims = {"h2d", "d2h", "d2d", "d2d_sm", "h2d_pageable", "d2h_pageable", "roce_write", "roce_read"}
    if payload_bytes <= 0 or (w <= 1 and prim not in dma_prims):
        return 0.0
    if (execution_scope == "device_kernel" and proto_norm == "fc_ll" and w <= rpn
            and prim in {"allreduce", "allgather"}):
        return _fully_connected_ll_us(prim, payload_bytes, w, profile)

    launch_dev_us = 0.0 if execution_scope == "device_kernel" else profile.quota.launch_overhead_device_us
    if prim in ("h2d", "d2h"):
        if prim == "d2h":
            from .host_scalar import pinned_d2h_activity_us
            activity = pinned_d2h_activity_us(profile, payload_bytes)
            bandwidth = mv.pcie_d2h_numa0_bw_gbs
        else:
            activity = profile.transient_activity_us("pinned_h2d", {"payload_bytes":payload_bytes}, "pinned_host_to_device")
            bandwidth = mv.pcie_h2d_numa0_bw_gbs
        if activity is None and execution_scope == "device_kernel":
            from .host_dma import host_activity_us
            activity = host_activity_us(profile, prim, False, payload_bytes)
        if activity is not None:
            return launch_dev_us + activity
        payload_us = payload_bytes / (bandwidth * 1000)
        if execution_scope == "device_kernel":
            return max(profile.quota.launch_overhead_device_us, payload_us)
        return launch_dev_us + payload_us
    if execution_scope == "device_kernel" and prim in ("h2d_pageable", "d2h_pageable"):
        from .host_dma import host_activity_us
        observed = host_activity_us(profile, prim[:3], True, payload_bytes)
        if observed is not None:
            return observed
    if prim == "h2d_pageable":
        return 32.0 + (payload_bytes / (max(1.0, mv.pcie_h2d_numa0_bw_gbs * 0.35) * 1e9)) * 1e6
    if prim == "d2h_pageable":
        return 32.0 + (payload_bytes / (max(1.0, mv.pcie_d2h_numa0_bw_gbs * 0.35) * 1e9)) * 1e6
    if prim == "d2d_sm":
        return launch_dev_us + (
            (2.0 * payload_bytes) / (max(1.0, mv.sm_copy_bw_gbs) * 1e9)
        ) * 1e6
    if prim == "d2d":
        if execution_scope == "device_kernel":
            from .host_dma import direct_copy_activity_us
            observed_d2d = direct_copy_activity_us(profile, "d2d", payload_bytes)
            if observed_d2d is not None:
                return observed_d2d
        # 模块 3.1 中 sm_copy_bw_gbs 与 d2d_runtime_bw_gbs 均按 2*payload_bytes (一读一写双边 HBM 流量) 标定；
        # Runtime SDMA 拷贝含固定描述符/引擎底噪，小包受在途窗口饱和度调制，大块收敛至实测双边带宽
        sdma_base_us = max(
            profile.quota.launch_overhead_device_us,
            profile.quota.standalone_event_envelope_us - profile.quota.launch_overhead_graph_us,
        )
        bilateral_b = 2.0 * payload_bytes
        ref_bilateral = 134217728.0
        ref_tot_us = (ref_bilateral / (max(1.0, mv.d2d_runtime_bw_gbs) * 1e9)) * 1e6
        sdma_asym_bw = min(
            max(1.0, mv.sm_copy_bw_gbs),
            (ref_bilateral / (max(1.0, ref_tot_us - sdma_base_us) * 1e-6)) / 1e9,
        )
        l2_win = 0.5 * float(profile.quota.l2_cache_total_bytes)
        v_sdma = min(bilateral_b * 0.5 + 4096.0, l2_win)
        v_half = profile.memory.littles_law_half_sat_bytes
        conc_ratio = (v_sdma / (v_sdma + v_half)) / max(1e-6, l2_win / (l2_win + v_half))
        eff_bw = max(1.0, sdma_asym_bw * conc_ratio)
        # A queued copy activity excludes the standalone Event envelope. Both
        # scopes transfer the same read + write payload through the same engine.
        if execution_scope == "device_kernel":
            startup = mv.d2d_active_startup_us
            if startup is None:
                # Older profiles only measured the queued device dispatch interval.
                startup = profile.quota.launch_overhead_device_us
        else:
            startup = sdma_base_us
        return startup + bilateral_b / (eff_bw * 1000.0)

    if prim == "p2p_uni":
        return ic.p2p_min_latency_us + (payload_bytes / (ic.p2p_uni_bw_gbs * 1e9)) * 1e6
    if prim == "p2p_bidir":
        if w <= 2:
            return ic.p2p_min_latency_us + (payload_bytes * 2.0 / (ic.p2p_bidir_bw_gbs * 1e9)) * 1e6
        ring_bw = _intra_node_ring_per_rank_bw_gbs(ic)
        return ic.p2p_min_latency_us * 1.25 + (payload_bytes / (max(1.0, ring_bw) * 1e9)) * 1e6

    numa_ratio = min(1.0, mv.pcie_h2d_numa1_bw_gbs / max(1.0, mv.pcie_h2d_numa0_bw_gbs))
    qp_pacing = 0.915
    if ic.roce_24gpu_ring_lut and "67108864" in ic.roce_24gpu_ring_lut and "8388608" in ic.roce_24gpu_ring_lut:
        bw_8m = max(0.05, float(ic.roce_24gpu_ring_lut["8388608"][1]))
        bw_64m = max(0.05, float(ic.roce_24gpu_ring_lut["67108864"][1]))
        qp_pacing = min(1.0, max(0.75, bw_64m / bw_8m))

    if prim in {"roce_write", "roce_read"}:
        # 单节点内 (2 <= w <= ranks_per_node) 无跨节点网卡跳数，实际走机内 MetaXLink 并发点对点交换
        if 1 < w <= rpn:
            ring_bw = _intra_node_ring_per_rank_bw_gbs(ic)
            base_intra = ic.p2p_min_latency_us * (1.50 if w > 4 else 1.25)
            return base_intra + (payload_bytes / (max(1.0, ring_bw) * 1e9)) * 1e6

        lut = ic.roce_write_lut if prim == "roce_write" else ic.roce_read_lut
        if w <= 1:
            return _interpolate_roce_lat_us(lut, payload_bytes)

        # 多节点并发 (w > ranks_per_node)：最忙节点内 busiest_ranks 张卡共享节点级 RoCE 出口
        busiest_ranks = (
            min(rpn, max(1, stage.comm_max_ranks_per_node))
            if (stage.comm_max_ranks_per_node is not None and stage.comm_max_ranks_per_node > 0)
            else min(rpn, w)
        )
        line_bw = max((v[1] for v in lut.values()), default=22.226)
        if not active_gpu_context:
            if prim == "roce_write" and ic.roce_24gpu_ring_lut:
                lat_8r = _interpolate_roce_lat_us(ic.roce_24gpu_ring_lut, payload_bytes)
                return lat_8r * (float(busiest_ranks) / float(rpn))
            pts = sorted((float(k), float(v[0]), float(v[1])) for k, v in lut.items())
            shared_rank_bw = max(0.2, line_bw / float(busiest_ranks))
            qp_arb_lat_us = pts[0][1] * float(busiest_ranks) * 2.5
            return qp_arb_lat_us + (payload_bytes / (shared_rank_bw * 1e9)) * 1e6

        # 活跃 GPU 计算上下文并发下的跨机 RoCE：双口 LACP 单从口五元组哈希绑定 + 双路跨 NUMA 根复合体折损
        single_slave_bw = 0.5 * line_bw
        sustained_rank_bw = max(0.2, (single_slave_bw / float(busiest_ranks)) * numa_ratio * qp_pacing)
        burst_rank_bw = max(sustained_rank_bw, (line_bw / float(busiest_ranks)) * numa_ratio)
        if ic.roce_24gpu_ring_lut:
            min_ring_lat = min(float(v[0]) for v in ic.roce_24gpu_ring_lut.values())
            qp_arb_us = min_ring_lat * (float(busiest_ranks) / float(rpn))
        else:
            single_base_us = min((float(v[0]) for v in lut.values()), default=11.05)
            qp_arb_us = single_base_us * float(busiest_ranks) * 3.8
        if payload_bytes <= 524288.0:
            eff_rank_bw = burst_rank_bw
        elif payload_bytes < 1572864.0:
            alpha = (payload_bytes - 524288.0) / (1572864.0 - 524288.0)
            eff_rank_bw = burst_rank_bw * (1.0 - alpha) + sustained_rank_bw * alpha
        else:
            eff_rank_bw = sustained_rank_bw
        return qp_arb_us + (payload_bytes / (eff_rank_bw * 1e9)) * 1e6

    # 2/4 卡直接查实测 MCCL 净带宽表；8/16/24 卡按机内环形拓扑 + 跨机 RoCE 两级分层拓扑物理公式计算
    intra_w = min(w, 4)
    base_lat, net_bw = _resolve_collective_base_and_net_bw(ic, prim, intra_w, payload_bytes)
    nodes = math.ceil(w / float(rpn))

    if execution_scope == "standalone_event":
        if w <= 4:
            return base_lat + (payload_bytes / (max(net_bw, 0.1) * 1e9)) * 1e6

        intra_factor = (2.0 * (min(w, rpn) - 1) / min(w, rpn)) / (2.0 * 3.0 / 4.0)
        intra_us = base_lat * 1.35 + (payload_bytes * intra_factor / (max(net_bw, 0.1) * 1e9)) * 1e6
        if nodes <= 1:
            return intra_us
    else:
        # 设备端纯通信核口径：
        # 1) Simple 协议核基线 = 独立双卡事件基线扣除主机双进程事件包络 (standalone_event_envelope_us - launch_overhead_graph_us)；
        # 2) LL (Low-Latency) 内联协议跳过共享显存 FIFO 双步握手，直接经 MetaXLink 单跳写 8B 数据 + 8B 标志位（双倍线速开销）。
        host_event_gap = max(0.0, profile.quota.standalone_event_envelope_us - profile.quota.launch_overhead_graph_us)
        if w <= 4:
            simple_dev_us = max(profile.quota.launch_overhead_graph_us, base_lat - host_event_gap) + (
                payload_bytes / (max(net_bw, 0.1) * 1e9)
            ) * 1e6
        else:
            intra_factor = (2.0 * (min(w, rpn) - 1) / min(w, rpn)) / (2.0 * 3.0 / 4.0)
            simple_dev_us = max(profile.quota.launch_overhead_graph_us, base_lat * 1.35 - host_event_gap) + (
                payload_bytes * intra_factor / (max(net_bw, 0.1) * 1e9)
            ) * 1e6

        if nodes <= 1:
            if proto_norm == "fc_simple" and w == 2 and prim in {"allreduce", "allgather"}:
                peer_payload = payload_bytes if prim == "allreduce" else payload_bytes / w
                ag_base, ag_net_bw = _resolve_collective_base_and_net_bw(
                    ic, "allgather", w, peer_payload * w
                )
                return max(profile.quota.launch_overhead_graph_us, ag_base - host_event_gap) + (
                    (peer_payload * w) / (max(ag_net_bw, 0.1) * 1e9)
                ) * 1e6
            if proto_norm in {"simple", "fc_simple"}:
                return simple_dev_us
            intra_n = float(max(2, min(w, rpn)))
            ring_hops = max(1.0, intra_n - 1.0)
            ring_vol_factor = 2.0 * (intra_n - 1.0) / intra_n
            ring_link_bw = (
                min(ic.p2p_uni_bw_gbs, _intra_node_ring_per_rank_bw_gbs(ic))
                if intra_n > 4.0
                else ic.p2p_uni_bw_gbs
            )
            ll_hop_lat_us = _ll_link_startup_us(profile)
            ll_bw_gbs = max(0.5, (0.5 * ring_link_bw) / max(1.0, ring_vol_factor))
            ll_dev_us = ll_hop_lat_us * ring_hops + (payload_bytes / (ll_bw_gbs * 1e9)) * 1e6
            if proto_norm in {"ll", "ring_ll"}:
                return ll_dev_us
            ll_auto_us = min(simple_dev_us, ll_dev_us)
            if prim == "allreduce" and payload_bytes <= 65536.0:
                return ll_auto_us
            if prim == "allreduce" and payload_bytes < 262144.0:
                alpha = (math.log2(payload_bytes) - 16.0) / 2.0
                return ll_auto_us * (1.0 - alpha) + simple_dev_us * alpha
            return simple_dev_us

        intra_us = simple_dev_us

    roce_node_bw = max((v[1] for v in ic.roce_write_lut.values()), default=22.23)
    if active_gpu_context:
        eff_node_roce_bw = (0.5 * roce_node_bw) * numa_ratio * qp_pacing
    else:
        eff_node_roce_bw = roce_node_bw
    if prim == "alltoall":
        busiest_ranks = min(rpn, w)
        eff_roce_bw = max(0.2, eff_node_roce_bw / float(busiest_ranks))
        inter_vol = payload_bytes * ((nodes - 1.0) / nodes)
        arb_mult = 45.0 if active_gpu_context else 25.0
        inter_us = arb_mult * busiest_ranks + (inter_vol / (eff_roce_bw * 1e9)) * 1e6
    else:
        inter_vol = payload_bytes * ((nodes - 1.0) / nodes) * (2.0 if prim == "allreduce" else 1.0)
        hop_lat = 140.0 if active_gpu_context else 12.0
        inter_us = hop_lat * (nodes - 1) + (inter_vol / (max(0.5, eff_node_roce_bw) * 1e9)) * 1e6
    return intra_us + inter_us


def estimate_comm_device_kernel_us(
    stage: StageNode,
    payload_bytes: float,
    profile: HardwareProfile,
    *,
    active_gpu_context: bool = False,
    protocol: str = "auto",
) -> float:
    """评估集合通信核在设备端（CUDAGraph 重放或活跃流背靠背执行）剔除主机事件包络后的纯设备核耗时 (us)。"""
    return estimate_comm_stage_us(
        stage,
        payload_bytes,
        profile,
        active_gpu_context=active_gpu_context,
        execution_scope="device_kernel",
        protocol=protocol,
    )


def estimate_comm_ideal_lb_us(
    stage: StageNode,
    payload_bytes: float,
    profile: HardwareProfile,
) -> float:
    """计算通信原语的零延迟纸面物理带宽下界（恒 <= 真实通信耗时）。"""
    ic = profile.interconnect
    mv = profile.movement
    prim = (stage.comm_primitive or "allreduce").lower()
    w = max(1, stage.comm_world_size)
    rpn = max(1, ic.ranks_per_node)
    if payload_bytes <= 0 or (w <= 1 and prim not in {"h2d", "d2h", "d2d", "d2d_sm", "h2d_pageable", "d2h_pageable", "roce_write", "roce_read"}):
        return 0.0
    if prim in {"h2d", "h2d_pageable"}:
        return (payload_bytes / (mv.pcie_h2d_numa0_bw_gbs * 1e9)) * 1e6
    if prim in {"d2h", "d2h_pageable"}:
        return (payload_bytes / (mv.pcie_d2h_numa0_bw_gbs * 1e9)) * 1e6
    if prim in {"d2d", "d2d_sm"}:
        max_d2d_bw = max(1.0, mv.sm_copy_bw_gbs, mv.d2d_runtime_bw_gbs)
        return ((2.0 * payload_bytes) / (max_d2d_bw * 1e9)) * 1e6
    if prim == "p2p_uni":
        return (payload_bytes / (ic.p2p_uni_bw_gbs * 1e9)) * 1e6
    if prim == "p2p_bidir":
        if w <= 2:
            return (payload_bytes * 2.0 / (ic.p2p_bidir_bw_gbs * 1e9)) * 1e6
        return (payload_bytes / (max(1.0, _intra_node_ring_per_rank_bw_gbs(ic)) * 1e9)) * 1e6
    if prim in {"roce_write", "roce_read"}:
        if 1 < w <= rpn:
            return (payload_bytes / (max(1.0, _intra_node_ring_per_rank_bw_gbs(ic)) * 1e9)) * 1e6
        lut = ic.roce_write_lut if prim == "roce_write" else ic.roce_read_lut
        max_bw = max(v[1] for v in lut.values())
        if w > rpn:
            busiest_ranks = (
                min(rpn, max(1, stage.comm_max_ranks_per_node))
                if (stage.comm_max_ranks_per_node is not None and stage.comm_max_ranks_per_node > 0)
                else min(rpn, w)
            )
            if prim == "roce_write" and ic.roce_24gpu_ring_lut:
                max_ring_bw = max(
                    max_bw / float(busiest_ranks),
                    max(v[1] for v in ic.roce_24gpu_ring_lut.values()) * (float(rpn) / float(busiest_ranks)),
                )
                return (payload_bytes / (max_ring_bw * 1e9)) * 1e6
            return (payload_bytes / ((max_bw / float(busiest_ranks)) * 1e9)) * 1e6
        return (payload_bytes / (max_bw * 1e9)) * 1e6

    intra_w = min(w, 4)
    ar_key = f"allreduce_{intra_w}gpu"
    lut_key = f"{prim}_{intra_w}gpu" if f"{prim}_{intra_w}gpu" in ic.collective_algbw_lut_gbs else ar_key
    base_lat = ic.collective_base_latency_us.get(lut_key, ic.collective_base_latency_us.get(ar_key, 36.86))
    max_net_bw = max(_build_net_bw_lut(ic.collective_algbw_lut_gbs[lut_key], base_lat).values())
    if w <= 4:
        return (payload_bytes / (max_net_bw * 1e9)) * 1e6
    nodes = math.ceil(w / float(rpn))
    intra_factor = (2.0 * (min(w, rpn) - 1) / min(w, rpn)) / (2.0 * 3.0 / 4.0)
    intra_lb = (payload_bytes * intra_factor / (max_net_bw * 1e9)) * 1e6
    if nodes <= 1:
        return intra_lb
    roce_node_bw = max((v[1] for v in ic.roce_write_lut.values()), default=22.23)
    eff_bw = (roce_node_bw / float(min(rpn, w))) if prim == "alltoall" else roce_node_bw
    inter_vol = payload_bytes * ((nodes - 1.0) / nodes) * (2.0 if prim == "allreduce" else 1.0)
    return intra_lb + (inter_vol / (eff_bw * 1e9)) * 1e6


def lookup_comp_comm_stretch(
    profile: HardwareProfile,
    comm_bytes: float,
) -> Tuple[float, float]:
    """根据并发通信字节数对数插值查询计算拉伸系数 gamma_comp 与通信拉伸系数 gamma_comm。"""
    lut = profile.interconnect.comp_comm_stretch_lut
    pts = sorted((float(k), v[0], v[1]) for k, v in lut.items())
    if not pts:
        return 1.05, 1.20
    if comm_bytes <= pts[0][0]:
        scale = min(1.0, comm_bytes / max(pts[0][0], 1.0))
        return 1.0 + (pts[0][1] - 1.0) * scale, 1.0 + (pts[0][2] - 1.0) * scale
    if comm_bytes >= pts[-1][0]:
        return pts[-1][1], pts[-1][2]
    for i in range(len(pts) - 1):
        b0, gc0, gm0 = pts[i]
        b1, gc1, gm1 = pts[i + 1]
        if b0 <= comm_bytes <= b1:
            t = (math.log2(comm_bytes) - math.log2(b0)) / max(1e-9, math.log2(b1) - math.log2(b0))
            return gc0 * (1.0 - t) + gc1 * t, gm0 * (1.0 - t) + gm1 * t
    return pts[-1][1], pts[-1][2]


def synthesize_overlapped_comm(
    *,
    overlapped_comm_pairs: List[Tuple[StageNode, str, float, float]],
    stage_times_map: Dict[str, float],
    stage_breakdowns: List[StageBreakdown],
    strategy: StrategyPoint,
    profile: HardwareProfile,
) -> float:
    """合成多流并发重叠通信对总耗时的暴露增量 delta_us 并按比例回填对应通信阶段 StageBreakdown。"""
    if not overlapped_comm_pairs:
        return 0.0

    grouped_comm: Dict[str, Tuple[float, float]] = {}
    for _comm_st, target_id, comm_us, comm_b in overlapped_comm_pairs:
        prev_us, prev_b = grouped_comm.get(target_id, (0.0, 0.0))
        grouped_comm[target_id] = (prev_us + comm_us, prev_b + comm_b)

    total_delta_us = 0.0
    for target_id, (comm_solo_us, comm_total_b) in grouped_comm.items():
        comp_solo_us = stage_times_map.get(target_id, 0.0)
        gamma_comp, gamma_comm = lookup_comp_comm_stretch(profile, comm_total_b)

        chunks = max(1, strategy.comm_pipeline_chunks)
        if strategy.comm_order_policy in {
            CommOrderPolicy.EXPERT_CHUNK_PIPELINE,
            CommOrderPolicy.TOKEN_CHUNK_PIPELINE,
        } and chunks > 1:
            first_expose = comm_solo_us / chunks
            mid_comp = comp_solo_us * ((chunks - 1.0) / chunks) * gamma_comp
            mid_comm = comm_solo_us * ((chunks - 1.0) / chunks) * gamma_comm
            overlapped_span = first_expose + max(mid_comp, mid_comm) + (comp_solo_us / chunks)
            delta_us = max(0.0, overlapped_span - comp_solo_us)
        elif strategy.comm_order_policy == CommOrderPolicy.COMM_FIRST:
            if comm_solo_us >= comp_solo_us:
                overlapped_span = max(comm_solo_us * 1.01, comp_solo_us * gamma_comp + 35.0)
            else:
                overlapped_span = comp_solo_us + profile.interconnect.comm_first_launch_delay_us
            delta_us = max(0.0, overlapped_span - comp_solo_us)
        else:
            overlapped_span = max(comp_solo_us * gamma_comp, comm_solo_us * gamma_comm)
            delta_us = max(0.0, overlapped_span - comp_solo_us)

        total_delta_us += delta_us
        for comm_st, tgt, c_us, _ in overlapped_comm_pairs:
            if tgt == target_id:
                share = (c_us / comm_solo_us) if comm_solo_us > 1e-9 else 1.0
                for sb in stage_breakdowns:
                    if sb.stage_id == comm_st.stage_id:
                        sb.stage_total_us = round(delta_us * share, 3)
                        break

    return total_delta_us
