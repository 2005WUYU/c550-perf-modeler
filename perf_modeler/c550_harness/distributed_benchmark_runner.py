"""沐曦 C550 三机 24 卡分布式实测核验与双口径闭环诊断执行器 (C550 24-GPU Verification Harness)。

核心能力：
1. 本机离线模式 (--mode offline-predict): 无需 GPU 或第三方依赖，一键跑完 90 算子 × 20 配置 = 1800 个用例，
   同步输出“S0+S1 最优融合极限预测耗时”与“未融合逐阶段参考路径预测耗时”及融合提速空间倍率。
2. C550 真机评测模式 (--mode c550-verify): 部署至 3×8=24 卡 C550 集群，按全部 90 个算子的完整多阶段语义构造真实执行闭包
   （覆盖 2D/3D/逐通道卷积、上下采样、在线反量化 GEMM、带融合 Epilogue 的 GEMM、MoE 门控与分组 GEMM、
   Mamba-2 三阶段扫描、大词表分块 LSE/熵归约、AUGRU 串行门控扫描、Cuckoo 哈希、Sparse Adam、3DGS 光栅化、
   热点偏斜原子散射、以及真实 torch.distributed 集合通信与点对点通信），杜绝漏实现掉入错误逐元素兜底分支。
3. 双计时后端支持 (--timing-backend {event,graph,both}):
   - event: 每次迭代前冲刷 64 MiB 缓冲区清空 8 MiB L2 Cache，使用 Event 测量冷态中位耗时；
   - graph: 使用 CUDAGraph 静态捕获并重放多阶段参考闭包，剥离 Python 框架逐算子下发开销。
"""

import dataclasses
import glob
import gc
import json
import hashlib
import statistics
from pathlib import Path
import math
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .coverage import merge_coverage
from .maca_capture import capture_single_stream, worker_stream
from .single_observations import (
    case_seed, checkpoint_file, compare_samples, device_identity, read_checkpoint,
    reference_evidence, sample_outputs, save_checkpoint,
)
from ..catalog.registry import generate_full_1800_suite
from ..core.engine import PerfModelingPlatform
from ..schemas.kernel_schema import DynamicStats, KernelSpec, ModelingReport, StageNode
from ..schemas.profile_schema import HardwareProfile
from ..schemas.types import (
    Difficulty,
    Domain,
    DType,
    ExecutionMode,
    MemoryLayout,
    StageKind,
)
from ..validation.module6_blind_validator import _spearman_corr


def _try_import_torch() -> Any:
    try:
        import torch  # type: ignore
        return torch
    except ImportError:
        return None


def _map_torch_dtype(torch_mod: Any, dt: DType) -> Any:
    mapping = {
        DType.FP16: torch_mod.float16,
        DType.BF16: torch_mod.bfloat16,
        DType.FP32: torch_mod.float32,
        DType.FP64: torch_mod.float64,
        DType.INT8: torch_mod.int8,
        DType.UINT8: torch_mod.uint8,
        DType.INT32: torch_mod.int32,
        DType.UINT32: torch_mod.int32,
        DType.INT64: torch_mod.int64,
        DType.UINT64: torch_mod.int64,
    }
    return mapping.get(dt, torch_mod.float16)


def _compute_float_dtype(torch_mod: Any, dt: DType) -> Any:
    if dt == DType.FP32:
        return torch_mod.float32
    if dt == DType.FP64:
        return torch_mod.float64
    if dt == DType.BF16:
        return torch_mod.bfloat16
    return torch_mod.float16


def _factor_spatial_2d(area: int) -> Tuple[int, int]:
    """将二维空间总点数精确分解为整数 (H, W) 且满足 H * W == area。"""
    area = max(1, int(area))
    root = int(math.isqrt(area))
    for h in range(root, 0, -1):
        if area % h == 0:
            return h, area // h
    return 1, area


def _factor_spatial_3d(volume: int) -> Tuple[int, int, int]:
    """将三维时空总点数精确分解为整数 (D_t, H, W) 且满足 D_t * H * W == volume。"""
    volume = max(1, int(volume))
    cube = int(round(volume ** (1.0 / 3.0)))
    if cube > 0 and cube * cube * cube == volume:
        return cube, cube, cube
    for d_cand in (8, 4, 16, 2, 1):
        if volume % d_cand == 0:
            h, w = _factor_spatial_2d(volume // d_cand)
            return d_cand, h, w
    return 1, 1, volume


def _run_rms_norm(
    torch_mod: Any,
    F: Any,
    x: Any,
    norm_shape: Tuple[int, ...],
    weight: Optional[Any] = None,
) -> Any:
    """优先调用底层融合 F.rms_norm，若运行环境或测试桩未提供则回退至显式 rsqrt 归约。"""
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, norm_shape, weight=weight, eps=1e-6)
    out = x * torch_mod.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return (out * weight) if weight is not None else out


def _build_skewed_indices(
    torch_mod: Any,
    count: int,
    num_rows: int,
    dynamic_stats: DynamicStats,
    device: Any,
    row_bytes: float = 64.0,
) -> Any:
    """严格按照 DynamicStats 中的热点冲突比例、热桶数与热工作集构造真实偏斜索引分布。"""
    count = max(1, int(count))
    num_rows = max(1, int(num_rows))
    c_hot = min(1.0, max(0.0, float(dynamic_stats.atomic_hot_collision_ratio)))

    if c_hot > 0.0 and num_rows > 1:
        hot_buckets = max(1, min(num_rows, int(dynamic_stats.atomic_hot_buckets)))
        n_hot = min(count, max(1, int(round(count * c_hot))))
        n_cold = count - n_hot
        hot_idx = torch_mod.randint(0, hot_buckets, (n_hot,), device=device, dtype=torch_mod.long)
        if n_cold <= 0:
            return hot_idx
        cold_low = hot_buckets if hot_buckets < num_rows else 0
        cold_idx = torch_mod.randint(cold_low, num_rows, (n_cold,), device=device, dtype=torch_mod.long)
        merged = torch_mod.cat([hot_idx, cold_idx], dim=0)
        perm = torch_mod.randperm(count, device=device)
        return merged.index_select(0, perm)

    if dynamic_stats.working_set_hot_bytes is not None and num_rows > 1:
        hot_rows = max(1, min(num_rows, int(dynamic_stats.working_set_hot_bytes / max(1.0, row_bytes))))
        if hot_rows < num_rows:
            n_hot = min(count, int(round(count * 0.90)))
            n_cold = count - n_hot
            hot_idx = torch_mod.randint(0, hot_rows, (n_hot,), device=device, dtype=torch_mod.long)
            if n_cold <= 0:
                return hot_idx
            cold_idx = torch_mod.randint(hot_rows, num_rows, (n_cold,), device=device, dtype=torch_mod.long)
            merged = torch_mod.cat([hot_idx, cold_idx], dim=0)
            perm = torch_mod.randperm(count, device=device)
            return merged.index_select(0, perm)

    return torch_mod.randint(0, num_rows, (count,), device=device, dtype=torch_mod.long)


_SUBGROUP_CACHE: Dict[Tuple[int, int], Any] = {}


def _ensure_distributed_initialized(torch_mod: Any, default_backend: str = "nccl") -> bool:
    """当通过 torchrun / 多卡环境变量启动且尚未初始化进程组时，自动完成 MCCL/NCCL 进程组初始化。"""
    if not hasattr(torch_mod, "distributed"):
        return False
    dist = torch_mod.distributed
    if not dist.is_available() or dist.is_initialized():
        return False
    world_env = int(os.environ.get("WORLD_SIZE", "1"))
    if world_env <= 1:
        return False
    backend = os.environ.get("C550_DIST_BACKEND", default_backend)
    _SUBGROUP_CACHE.clear()
    dist.init_process_group(backend=backend)
    return True


def _get_prefix_comm_group(dist: Any, eff_ws: int, global_ws: int) -> Optional[Any]:
    """按通信子阶段声明的 comm_world_size 创建并复用连续前缀子通信组 [0, eff_ws)，保证 TP=2/4/8 测机内 MetaXLink。"""
    if eff_ws >= global_ws or not hasattr(dist, "new_group"):
        return None
    key = (id(dist), global_ws, eff_ws)
    if key not in _SUBGROUP_CACHE:
        _SUBGROUP_CACHE[key] = dist.new_group(ranks=list(range(eff_ws)))
    return _SUBGROUP_CACHE[key]


def _build_single_comm_op(
    torch_mod: Any,
    comm_stage: StageNode,
    device: Any,
) -> Callable[[], Any]:
    """根据通信子阶段原语与 comm_world_size 构造真实 torch.distributed 集合通信或 P2P 异步收发闭包。"""
    dist = torch_mod.distributed
    global_ws = max(2, int(dist.get_world_size()))
    req_ws = max(2, int(comm_stage.comm_world_size))
    eff_ws = min(global_ws, req_ws)
    rank = int(dist.get_rank())
    sub_group = _get_prefix_comm_group(dist, eff_ws, global_ws)

    if rank >= eff_ws:
        return lambda: None

    prim = (comm_stage.comm_primitive or "allreduce").lower()
    raw_elems = max(eff_ws, int(max(2.0, comm_stage.comm_Payload_bytes) // 2))
    aligned_elems = max(eff_ws, (raw_elems // eff_ws) * eff_ws)
    comm_in = torch_mod.randn((aligned_elems,), device=device, dtype=torch_mod.float16)

    if prim == "allreduce":
        if sub_group is not None:
            return lambda: dist.all_reduce(comm_in, group=sub_group)
        return lambda: dist.all_reduce(comm_in)
    if prim == "reducescatter":
        comm_out = torch_mod.empty((aligned_elems // eff_ws,), device=device, dtype=comm_in.dtype)
        if sub_group is not None:
            return lambda: dist.reduce_scatter_tensor(comm_out, comm_in, group=sub_group)
        return lambda: dist.reduce_scatter_tensor(comm_out, comm_in)
    if prim == "allgather":
        comm_sub = torch_mod.randn((aligned_elems // eff_ws,), device=device, dtype=comm_in.dtype)
        if sub_group is not None:
            return lambda: dist.all_gather_into_tensor(comm_in, comm_sub, group=sub_group)
        return lambda: dist.all_gather_into_tensor(comm_in, comm_sub)
    if prim == "alltoall":
        comm_out = torch_mod.empty_like(comm_in)
        if sub_group is not None:
            return lambda: dist.all_to_all_single(comm_out, comm_in, group=sub_group)
        return lambda: dist.all_to_all_single(comm_out, comm_in)

    # 点对点环形全双工通信与跨机 RoCE 单边映射 (每卡同时 1 路发送 + 1 路接收，双向总流量严格等于 2 * payload_bytes)
    peer_next = (rank + 1) % eff_ws
    peer_prev = (rank - 1 + eff_ws) % eff_ws
    recv_prev = torch_mod.empty_like(comm_in)

    def _ring_p2p_fn() -> Any:
        ops = [
            dist.P2POp(dist.isend, comm_in, peer_next),
            dist.P2POp(dist.irecv, recv_prev, peer_prev),
        ]
        reqs = dist.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()
        return recv_prev

    return _ring_p2p_fn


def build_reference_closure(
    torch_mod: Any,
    spec: KernelSpec,
    device: Any,
    *,
    overlap_comm_streams: bool = False,
    single_case_mem_cap_bytes: Optional[int] = None,
) -> Tuple[Optional[Callable[[], Any]], str]:
    """根据 KernelSpec 的完整多阶段 P-HTDG 语义构造真实 GPU 执行闭包，返回 (fn, dispatch_tag)。

    保证全部 90 个算子均匹配各自真实计算、访存、热点偏斜与通信语义，绝不静默退化至无关逐元素激活。
    """
    F = torch_mod.nn.functional
    dag = spec.candidate_dags[0]
    tmap = spec.tensor_map()

    est_alloc_bytes = sum(t.logical_bytes for t in spec.tensors)
    if single_case_mem_cap_bytes is not None and est_alloc_bytes > single_case_mem_cap_bytes:
        return None, "skipped_exceeds_mem_cap"

    # ==================== 1. 分布式通信与计算耦合算子族 ====================
    comm_stages = [s for s in dag.stages if s.kind in {StageKind.COLLECTIVE_COMM, StageKind.P2P_RDMA}]
    if comm_stages:
        if not (torch_mod.distributed.is_available() and torch_mod.distributed.is_initialized()):
            return None, "skipped_dist_uninitialized"
        if int(torch_mod.distributed.get_world_size()) < 2:
            return None, "skipped_dist_world_lt_2"

        comm_fn_map: Dict[str, Callable[[], Any]] = {
            cs.stage_id: _build_single_comm_op(torch_mod, cs, device) for cs in comm_stages
        }
        comp_fn_map: Dict[str, Callable[[], Any]] = {}

        if dag.dag_id == "tp_allreduce_fused_rmsnorm":
            m_r, n_c = tmap["PartialHidden"].shape
            fdt = _compute_float_dtype(torch_mod, tmap["PartialHidden"].dtype)
            hidden = torch_mod.randn((m_r, n_c), device=device, dtype=fdt)
            residual = torch_mod.randn((m_r, n_c), device=device, dtype=fdt)
            gamma = torch_mod.ones((n_c,), device=device, dtype=fdt)

            def _comp_rmsnorm() -> Any:
                h = hidden + residual
                return h, _run_rms_norm(torch_mod, F, h, (n_c,), weight=gamma)

            comp_fn_map["reduce_stats"] = _comp_rmsnorm
            tag = "dist_allreduce_plus_residual_rmsnorm"
        elif dag.dag_id == "dist_overlapped_attn_dag":
            q_c = tmap["Q_local"]
            k_c = tmap["K_ring"]
            fdt = _compute_float_dtype(torch_mod, q_c.dtype)
            b_sz, sq, h_loc, d_h = q_c.shape
            _, skv, _, _ = k_c.shape
            q = torch_mod.randn((b_sz, h_loc, sq, d_h), device=device, dtype=fdt)
            k = torch_mod.randn((b_sz, h_loc, min(skv, 32768), d_h), device=device, dtype=fdt)
            v = torch_mod.randn_like(k)
            comp_fn_map["main_comp"] = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=False)
            tag = f"dist_{comm_stages[0].comm_primitive}_plus_flash_attn"
        else:
            act_t = tmap["Act"]
            w_t = tmap["Weight"]
            fdt = _compute_float_dtype(torch_mod, act_t.dtype)
            act = torch_mod.randn(act_t.shape, device=device, dtype=fdt)
            weight = torch_mod.randn(w_t.shape, device=device, dtype=fdt)
            is_batched = len(act_t.shape) == 3

            if "EmbIndices" in tmap and "ShardedTable" in tmap:
                sh_tab_t = tmap["ShardedTable"]
                idx_t = tmap["EmbIndices"]
                sh_tab = torch_mod.randn(sh_tab_t.shape, device=device, dtype=fdt)
                emb_idx = _build_skewed_indices(
                    torch_mod, idx_t.num_elements, sh_tab_t.shape[0], spec.dynamic_stats, device
                )
                comp_fn_map["local_tbe_lookup"] = lambda: sh_tab.index_select(0, emb_idx)

            comp_fn_map["main_comp"] = (
                (lambda: torch_mod.bmm(act, weight))
                if is_batched
                else (lambda: torch_mod.matmul(act, weight))
            )

            if "RecvTokens" in tmap:
                rt_t = tmap["RecvTokens"]
                fo_t = tmap["FinalOut"]
                recv_tok = torch_mod.randn((rt_t.shape[0], rt_t.shape[2]), device=device, dtype=fdt)
                final_out = torch_mod.zeros(fo_t.shape, device=device, dtype=fdt)
                comb_idx = torch_mod.arange(fo_t.shape[0], device=device, dtype=torch_mod.long)
                comp_fn_map["combine_reduce"] = lambda: final_out.index_add_(0, comb_idx, recv_tok)

            tag = f"dist_{comm_stages[0].comm_primitive}_plus_gemm_ep"

        ordered_steps: List[Tuple[bool, Callable[[], Any]]] = []
        for st in dag.stages:
            if st.stage_id in comm_fn_map:
                ordered_steps.append((True, comm_fn_map[st.stage_id]))
            elif st.stage_id in comp_fn_map:
                ordered_steps.append((False, comp_fn_map[st.stage_id]))

        if overlap_comm_streams and hasattr(torch_mod.cuda, "Stream"):
            comm_stream = torch_mod.cuda.Stream(device=device)

            def _run_dist_overlapped() -> Any:
                cur_s = torch_mod.cuda.current_stream(device)
                comm_stream.wait_stream(cur_s)
                res = None
                for is_comm_step, sfn in ordered_steps:
                    if is_comm_step:
                        with torch_mod.cuda.stream(comm_stream):
                            sfn()
                    else:
                        res = sfn()
                cur_s.wait_stream(comm_stream)
                return res

            return _run_dist_overlapped, tag + "_overlapped"

        def _run_dist_serial() -> Any:
            res = None
            for _, sfn in ordered_steps:
                out_v = sfn()
                if out_v is not None:
                    res = out_v
            return res

        return _run_dist_serial, tag

    # ==================== 2. 卷积、上下采样与分块视频 VAE 空间算子族 ====================
    if dag.dag_id in {"implicit_gemm_conv", "spatial_halo_simt", "halo_tiled_vae_pipeline"}:
        in_t = tmap["In"]
        out_t = tmap["Out"]
        fdt = _compute_float_dtype(torch_mod, in_t.dtype)
        b_sz, in_sp, c_in = in_t.shape
        _, out_sp, c_out = out_t.shape
        is_nhwc = (in_t.layout == MemoryLayout.NHWC)

        if dag.dag_id == "halo_tiled_vae_pipeline":
            d_t, h_s, w_s = _factor_spatial_3d(in_sp)
            x5d = torch_mod.randn((b_sz, c_in, d_t, h_s, w_s), device=device, dtype=fdt)
            pre_gn_w = torch_mod.ones((c_in,), device=device, dtype=fdt)
            pre_gn_b = torch_mod.zeros((c_in,), device=device, dtype=fdt)
            pre_groups = min(32, c_in) if c_in % min(32, c_in) == 0 else 1
            w5d = torch_mod.randn((c_out, c_in, 3, 3, 3), device=device, dtype=fdt)
            gn_w = torch_mod.ones((c_out,), device=device, dtype=fdt)
            gn_b = torch_mod.zeros((c_out,), device=device, dtype=fdt)
            groups = min(32, c_out) if c_out % min(32, c_out) == 0 else 1

            def _vae_decode_fn() -> Any:
                h0 = F.silu(F.group_norm(x5d, pre_groups, weight=pre_gn_w, bias=pre_gn_b))
                y = F.conv3d(h0, w5d, padding=1)
                y = F.silu(F.group_norm(y, groups, weight=gn_w, bias=gn_b))
                return F.interpolate(y, scale_factor=(2, 1, 1), mode="nearest")

            return _vae_decode_fn, "tiled_vae_pregn_conv3d_gn_silu_upsample"

        if dag.dag_id == "spatial_halo_simt" and "Filter" not in tmap:
            h_in, w_in = _factor_spatial_2d(in_sp)
            h_out, w_out = _factor_spatial_2d(out_sp)
            x4d = torch_mod.randn((b_sz, c_in, h_in, w_in), device=device, dtype=fdt)
            if is_nhwc and hasattr(torch_mod, "channels_last"):
                x4d = x4d.contiguous(memory_format=torch_mod.channels_last)
            if out_sp >= in_sp:
                return (
                    lambda: F.interpolate(x4d, size=(h_out, w_out), mode="bilinear", align_corners=False),
                    "spatial_upsample2d_bilinear",
                )
            return (
                lambda: F.avg_pool2d(x4d, kernel_size=2, stride=2),
                "spatial_downsample2d_avgpool",
            )

        flt_t = tmap["Filter"]
        kw = flt_t.shape[1]
        is_dw = (flt_t.shape[2] == 1 and dag.dag_id == "spatial_halo_simt")
        if kw == 27:
            d_t, h_s, w_s = _factor_spatial_3d(in_sp)
            x5d = torch_mod.randn((b_sz, c_in, d_t, h_s, w_s), device=device, dtype=fdt)
            w5d = torch_mod.randn((c_out, c_in, 3, 3, 3), device=device, dtype=fdt)
            return (lambda: F.conv3d(x5d, w5d, padding=1)), "conv3d_3x3x3"

        k_side = max(1, int(round(math.sqrt(kw))))
        stride = max(1, int(round(math.sqrt(max(1, in_sp // max(1, out_sp))))))
        h_in, w_in = _factor_spatial_2d(in_sp)
        x4d = torch_mod.randn((b_sz, c_in, h_in, w_in), device=device, dtype=fdt)
        if is_nhwc and hasattr(torch_mod, "channels_last"):
            x4d = x4d.contiguous(memory_format=torch_mod.channels_last)
        groups = c_in if is_dw else 1
        w4d = torch_mod.randn((c_out, c_in // groups, k_side, k_side), device=device, dtype=fdt)
        if is_nhwc and hasattr(torch_mod, "channels_last"):
            w4d = w4d.contiguous(memory_format=torch_mod.channels_last)
        return (
            lambda: F.conv2d(x4d, w4d, stride=stride, padding=k_side // 2, groups=groups),
            "depthwise_conv2d" if is_dw else f"conv2d_{k_side}x{k_side}",
        )

    # ==================== 3. 三维稀疏子流形卷积 Gather-GEMM-Scatter ====================
    if dag.dag_id == "gather_grouped_gemm_scatter":
        vin_t = tmap["VoxelInFeat"]
        rbi_t = tmap["RulebookInIdx"]
        kw_t = tmap["KernelWeights"]
        fdt = _compute_float_dtype(torch_mod, vin_t.dtype)
        n_vox, ch = vin_t.shape
        n_off, m_vox = rbi_t.shape

        vox_in = torch_mod.randn((n_vox, ch), device=device, dtype=fdt)
        vox_out = torch_mod.zeros((n_vox, ch), device=device, dtype=fdt)
        rb_in = _build_skewed_indices(torch_mod, n_off * m_vox, n_vox, spec.dynamic_stats, device)
        rb_out = _build_skewed_indices(torch_mod, n_off * m_vox, n_vox, spec.dynamic_stats, device)
        k_weights = torch_mod.randn(kw_t.shape, device=device, dtype=fdt)

        def _subm_conv_fn() -> Any:
            vox_out.zero_()
            gathered = vox_in.index_select(0, rb_in).reshape(n_off, m_vox, ch)
            mm_out = torch_mod.bmm(gathered, k_weights).reshape(n_off * m_vox, ch)
            return vox_out.index_add_(0, rb_out, mm_out)

        return _subm_conv_fn, "sparse_submanifold_gather_gemm_scatter"

    # ==================== 4. Mamba-2 SSD 三阶段块内 MMA + 跨块状态扫描 ====================
    if dag.dag_id == "mamba2_ssd_three_stage":
        x_t = tmap["X"]
        b_t = tmap["B_ssm"]
        fdt = _compute_float_dtype(torch_mod, x_t.dtype)
        n_h, n_chk, l_chk, p_dim = x_t.shape
        n_state = b_t.shape[-1]

        x = torch_mod.randn((n_h, n_chk, l_chk, p_dim), device=device, dtype=fdt)
        b_ssm = torch_mod.randn((n_h, n_chk, l_chk, n_state), device=device, dtype=fdt)
        c_ssm = torch_mod.randn((n_h, n_chk, l_chk, n_state), device=device, dtype=fdt)
        decay_chunk = torch_mod.sigmoid(torch_mod.randn((n_h, n_chk, 1, 1), device=device, dtype=fdt))

        def _mamba2_ssd_fn() -> Any:
            cb = torch_mod.matmul(c_ssm, b_ssm.transpose(-1, -2))
            y_diag = torch_mod.matmul(cb, x)
            local_states = torch_mod.matmul(b_ssm.transpose(-1, -2), x)
            h_prev = torch_mod.zeros((n_h, n_state, p_dim), device=device, dtype=fdt)
            carried = []
            for c_i in range(n_chk):
                carried.append(h_prev)
                h_prev = h_prev * decay_chunk[:, c_i] + local_states[:, c_i]
            state_seq = torch_mod.stack(carried, dim=1)
            y_off = torch_mod.matmul(c_ssm, state_seq)
            return y_diag + y_off, h_prev

        return _mamba2_ssd_fn, "mamba2_ssd_three_stage_scan"

    # ==================== 5. 串行循环门控扫描 (AUGRU) 与 3DGS 透射率积分渲染 ====================
    if dag.dag_id == "augru_sequential_gate_scan":
        sg_t = tmap["SeqGatesProj"]
        init_t = tmap["InitState"]
        fdt = _compute_float_dtype(torch_mod, init_t.dtype)
        b_sz, steps, d_dim = init_t.shape[0], sg_t.shape[1], init_t.shape[1]

        seq_proj = torch_mod.randn((b_sz, steps, 3 * d_dim), device=device, dtype=fdt)
        attn_sc = torch_mod.sigmoid(torch_mod.randn((b_sz, steps, 1), device=device, dtype=fdt))
        h0 = torch_mod.randn((b_sz, d_dim), device=device, dtype=fdt)
        w_hh = torch_mod.randn((d_dim, 3 * d_dim), device=device, dtype=fdt)

        def _augru_scan_fn() -> Any:
            h = h0
            outs = []
            for t_i in range(steps):
                hh = torch_mod.matmul(h, w_hh)
                gx_r, gx_u, gx_n = seq_proj[:, t_i].chunk(3, dim=-1)
                gh_r, gh_u, gh_n = hh.chunk(3, dim=-1)
                r_gate = torch_mod.sigmoid(gx_r + gh_r)
                u_tilde = attn_sc[:, t_i] * torch_mod.sigmoid(gx_u + gh_u)
                n_cand = torch_mod.tanh(gx_n + r_gate * gh_n)
                h = (1.0 - u_tilde) * h + u_tilde * n_cand
                outs.append(h)
            return torch_mod.stack(outs, dim=1), h

        return _augru_scan_fn, "augru_sequential_gate_scan"

    if dag.dag_id == "tile_smem_alpha_raster":
        tgi_t = tmap["TileGaussianIds"]
        gp_t = tmap["GaussianParams"]
        ri_t = tmap["RenderedImage"]
        fdt = _compute_float_dtype(torch_mod, gp_t.dtype)
        n_tiles, n_splats = tgi_t.shape
        n_pix = ri_t.shape[1]

        tile_ids = _build_skewed_indices(
            torch_mod, n_tiles * n_splats, gp_t.shape[0], spec.dynamic_stats, device
        )
        gauss_params = torch_mod.randn(gp_t.shape, device=device, dtype=fdt)
        pix_coords = torch_mod.randn((n_tiles, n_pix, 3), device=device, dtype=fdt)

        def _raster_fwd_fn() -> Any:
            fetched = gauss_params.index_select(0, tile_ids).reshape(n_tiles, n_splats, 16)
            trans = torch_mod.ones((n_tiles, n_pix, 1), device=device, dtype=fdt)
            color_acc = torch_mod.zeros((n_tiles, n_pix, 3), device=device, dtype=fdt)
            # 按批次步进前向透射率积分
            step_chunk = 8
            for s0 in range(0, n_splats, step_chunk):
                sub = fetched[:, s0 : s0 + step_chunk]
                conic = sub[:, :, :3].transpose(-1, -2)
                rgb = sub[:, :, 3:6]
                power = -0.5 * torch_mod.matmul(pix_coords, conic).abs()
                alpha = torch_mod.exp(power).clamp(max=0.99)
                for k_i in range(alpha.shape[-1]):
                    a_k = alpha[:, :, k_i : k_i + 1]
                    c_k = rgb[:, k_i : k_i + 1, :]
                    color_acc = color_acc + trans * a_k * c_k
                    trans = trans * (1.0 - a_k)
            return torch_mod.cat([color_acc, trans], dim=-1)

        return _raster_fwd_fn, "3dgs_tile_alpha_rasterize_fwd"

    # ==================== 6. 大词表分块投影融合在线 LSE 与交叉熵/香农熵 ====================
    if dag.dag_id == "chunked_vocab_online_lse_entropy":
        hid_t = tmap["Hidden"]
        vw_t = tmap["VocabWeight"]
        fdt = _compute_float_dtype(torch_mod, hid_t.dtype)
        m_tok, k_hid = hid_t.shape
        n_vchk, _, v_sub = vw_t.shape
        v_full = n_vchk * v_sub

        hidden = torch_mod.randn((m_tok, k_hid), device=device, dtype=fdt)
        target_ids = torch_mod.randint(0, v_full, (m_tok,), device=device, dtype=torch_mod.long)

        # PyTorch 标准未融合基线：物化完整 [M, Vocab] Logits 矩阵执行 GEMM + LogSoftmax + 交叉熵与香农熵归约
        if (m_tok * v_full * 8) <= (single_case_mem_cap_bytes or 24 * 1024 ** 3):
            v_weight_full = torch_mod.randn((k_hid, v_full), device=device, dtype=fdt)

            def _materialized_vocab_lse_fn() -> Any:
                logits_f = torch_mod.matmul(hidden, v_weight_full).to(torch_mod.float32)
                log_probs_all = F.log_softmax(logits_f, dim=-1)
                probs_all = torch_mod.exp(log_probs_all)
                target_lp = log_probs_all.gather(1, target_ids.unsqueeze(-1)).squeeze(-1)
                entropy = (0.0 - probs_all * log_probs_all).sum(dim=-1)
                return target_lp, entropy

            return _materialized_vocab_lse_fn, "materialized_vocab_logits_lse_entropy"

        v_weights = torch_mod.randn((n_vchk, k_hid, v_sub), device=device, dtype=fdt)

        def _chunked_vocab_lse_fn() -> Any:
            chunk_maxes = []
            chunk_sum_exps = []
            chunk_weighted_exps = []
            target_logits = torch_mod.zeros((m_tok,), device=device, dtype=torch_mod.float32)
            for c_i in range(n_vchk):
                logits_c = torch_mod.matmul(hidden, v_weights[c_i]).to(torch_mod.float32)
                m_c = logits_c.amax(dim=-1)
                exp_c = torch_mod.exp(logits_c - m_c.unsqueeze(-1))
                se_c = exp_c.sum(dim=-1)
                we_c = (exp_c * logits_c).sum(dim=-1)
                chunk_maxes.append(m_c)
                chunk_sum_exps.append(se_c)
                chunk_weighted_exps.append(we_c)

                lo = c_i * v_sub
                hi = lo + v_sub
                in_c = (target_ids >= lo) & (target_ids < hi)
                safe_col = (target_ids - lo).clamp(0, v_sub - 1).unsqueeze(-1)
                picked = logits_c.gather(1, safe_col).squeeze(-1)
                target_logits = torch_mod.where(in_c, picked, target_logits)

            m_stack = torch_mod.stack(chunk_maxes, dim=-1)
            se_stack = torch_mod.stack(chunk_sum_exps, dim=-1)
            we_stack = torch_mod.stack(chunk_weighted_exps, dim=-1)
            g_max = m_stack.amax(dim=-1, keepdim=True)
            rescale = torch_mod.exp(m_stack - g_max)
            total_se = (se_stack * rescale).sum(dim=-1)
            total_we = (we_stack * rescale).sum(dim=-1)
            lse = g_max.squeeze(-1) + torch_mod.log(total_se)
            log_probs = target_logits - lse
            entropy = lse - (total_we / total_se)
            return log_probs, entropy

        return _chunked_vocab_lse_fn, "chunked_vocab_lse_entropy_2stage"

    # ==================== 7. 两阶段低秩矩阵链 (DCN-v2 / 多适配器 Batched LoRA) ====================
    if dag.dag_id == "two_stage_lowrank_chain":
        xin_t = tmap["X_in"]
        wd_t = tmap["W_down"]
        wu_t = tmap["W_up"]
        res_t = tmap["Residual"]
        fdt = _compute_float_dtype(torch_mod, xin_t.dtype)

        x_in = torch_mod.randn(xin_t.shape, device=device, dtype=fdt)
        w_down = torch_mod.randn(wd_t.shape, device=device, dtype=fdt)
        w_up = torch_mod.randn(wu_t.shape, device=device, dtype=fdt)
        res = torch_mod.randn(res_t.shape, device=device, dtype=fdt)
        is_batched = len(xin_t.shape) == 3

        if "X0_base" in tmap:
            x0 = torch_mod.randn(tmap["X0_base"].shape, device=device, dtype=fdt)
            bias = torch_mod.randn(tmap["Bias"].shape, device=device, dtype=fdt)

            def _dcnv2_fn() -> Any:
                z = torch_mod.matmul(x_in, w_down)
                up = torch_mod.matmul(z, w_up) + bias
                return x0 * up + res

            return _dcnv2_fn, "dcnv2_lowrank_two_stage_cross"

        def _lora_fn() -> Any:
            if is_batched:
                z = torch_mod.bmm(x_in, w_down)
                return torch_mod.bmm(z, w_up) + res
            z = torch_mod.matmul(x_in, w_down)
            return torch_mod.matmul(z, w_up) + res

        return _lora_fn, "batched_lora_two_stage_chain"

    # ==================== 8. FiBiNET SENet 三阶段挤压-门控激励-重加权 ====================
    if dag.dag_id == "senet_three_stage_fused":
        fe_t = tmap["FieldEmb"]
        w1_t = tmap["SE_W1"]
        w2_t = tmap["SE_W2"]
        fdt = _compute_float_dtype(torch_mod, fe_t.dtype)

        field_emb = torch_mod.randn(fe_t.shape, device=device, dtype=fdt)
        se_w1 = torch_mod.randn(w1_t.shape, device=device, dtype=fdt)
        se_w2 = torch_mod.randn(w2_t.shape, device=device, dtype=fdt)

        def _senet_fn() -> Any:
            squeezed = field_emb.mean(dim=-1)
            gates = torch_mod.sigmoid( torch_mod.matmul(F.relu(torch_mod.matmul(squeezed, se_w1)), se_w2) )
            return field_emb * gates.unsqueeze(-1)

        return _senet_fn, "senet_squeeze_excitation_reweight"

    # ==================== 8.5 多任务多专家网络 (MMoE / PLE CGC) 三阶段门控专家融合 ====================
    if dag.dag_id == "mmoe_ple_gated_experts":
        sa_t = tmap["SharedAct"]
        ew_t = tmap["ExpertWeights"]
        gw_t = tmap["GateWeights"]
        fdt = _compute_float_dtype(torch_mod, sa_t.dtype)
        b_sz, d_in = sa_t.shape
        n_exp, _, d_out = ew_t.shape
        n_tasks, _, exp_per_task = gw_t.shape

        shared_act = torch_mod.randn((b_sz, d_in), device=device, dtype=fdt)
        exp_w = torch_mod.randn((n_exp, d_in, d_out), device=device, dtype=fdt)
        gate_w = torch_mod.randn((n_tasks, d_in, exp_per_task), device=device, dtype=fdt)
        exp_bias = (
            torch_mod.randn(tmap["ExpertBias"].shape, device=device, dtype=fdt)
            if "ExpertBias" in tmap
            else None
        )

        def _mmoe_ple_fn() -> Any:
            exp_in = shared_act.unsqueeze(0).expand(n_exp, b_sz, d_in)
            exp_out = torch_mod.bmm(exp_in, exp_w)
            if exp_bias is not None:
                exp_out = F.silu(exp_out + exp_bias.unsqueeze(1))
            gate_in = shared_act.unsqueeze(0).expand(n_tasks, b_sz, d_in)
            gate_logits = torch_mod.bmm(gate_in, gate_w)
            gate_probs = torch_mod.softmax(gate_logits.to(torch_mod.float32), dim=-1).to(fdt)
            exp_sub = exp_out[:exp_per_task].transpose(0, 1)
            return torch_mod.bmm(gate_probs.transpose(0, 1), exp_sub)

        return _mmoe_ple_fn, "ple_cgc_gated_experts" if exp_bias is not None else "mmoe_multi_gate_experts"

    # ==================== 9. MoE 路由门控 + 槽位计数与大词表核采样 ====================
    if dag.dag_id == "moe_router_topk_hist":
        rl_t = tmap["RouterLogits"]
        tkw_t = tmap["TopKWeights"]
        fdt = _compute_float_dtype(torch_mod, rl_t.dtype)
        n_tok, n_exp = rl_t.shape
        k_top = tkw_t.shape[1]

        logits = torch_mod.randn((n_tok, n_exp), device=device, dtype=fdt)
        counts = torch_mod.zeros((n_exp,), device=device, dtype=torch_mod.int32)
        ones = torch_mod.ones((n_tok * k_top,), device=device, dtype=torch_mod.int32)

        def _moe_gate_fn() -> Any:
            counts.zero_()
            probs = torch_mod.softmax(logits.to(torch_mod.float32), dim=-1)
            vals, idx = torch_mod.topk(probs, k=k_top, dim=-1)
            vals = vals / vals.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            counts.scatter_add_(0, idx.reshape(-1), ones)
            return vals, idx, counts

        return _moe_gate_fn, "moe_router_softmax_topk_hist"

    if dag.dag_id == "radix_topk_topp_sample":
        lg_t = tmap["Logits"]
        fdt = _compute_float_dtype(torch_mod, lg_t.dtype)
        rows, vocab = lg_t.shape
        logits = torch_mod.randn((rows, vocab), device=device, dtype=fdt)

        def _topk_topp_fn() -> Any:
            probs = torch_mod.softmax(logits.to(torch_mod.float32) * 0.85, dim=-1)
            top_p, top_i = torch_mod.topk(probs, k=min(256, vocab), dim=-1)
            cdf = torch_mod.cumsum(top_p, dim=-1)
            keep = cdf <= 0.92
            keep[:, 0] = True
            filtered = torch_mod.where(keep, top_p, torch_mod.zeros_like(top_p))
            sampled_rel = torch_mod.multinomial(filtered, num_samples=1)
            sampled_ids = top_i.gather(1, sampled_rel).squeeze(-1)
            sampled_lp = torch_mod.log(top_p.gather(1, sampled_rel).squeeze(-1).clamp(min=1e-9))
            return sampled_ids, sampled_lp

        return _topk_topp_fn, "radix_topk_topp_nucleus_sampling"

    # ==================== 10. 注意力机制全算子族 (Prefill / Paged GQA / Radix / MLA / HSTU / Sage) ====================
    if dag.dag_id == "radix_prefix_folded_lse_merge":
        q_c = tmap["Q"]
        kp_c = tmap["K_Prefix"]
        ks_c = tmap["K_Suffix"]
        fdt = _compute_float_dtype(torch_mod, q_c.dtype)
        b_sz, sq, hq, d_h = q_c.shape
        _, s_pref, hkv, _ = kp_c.shape
        _, s_suff, _, _ = ks_c.shape

        q = torch_mod.randn((b_sz, hq, sq, d_h), device=device, dtype=fdt)
        k_pref = torch_mod.randn((1, hkv, s_pref, d_h), device=device, dtype=fdt)
        v_pref = torch_mod.randn_like(k_pref)
        k_suff = torch_mod.randn((b_sz, hkv, s_suff, d_h), device=device, dtype=fdt)
        v_suff = torch_mod.randn_like(k_suff)
        rep_g = max(1, hq // hkv)

        def _radix_attn_fn() -> Any:
            kp_exp = k_pref.expand(b_sz, hkv, s_pref, d_h)
            vp_exp = v_pref.expand(b_sz, hkv, s_pref, d_h)
            k_cat = torch_mod.cat([kp_exp, k_suff], dim=2)
            v_cat = torch_mod.cat([vp_exp, v_suff], dim=2)
            if rep_g > 1:
                k_cat = k_cat.repeat_interleave(rep_g, dim=1)
                v_cat = v_cat.repeat_interleave(rep_g, dim=1)
            return F.scaled_dot_product_attention(q, k_cat, v_cat, is_causal=False)

        return _radix_attn_fn, "radix_shared_prefix_unfolded_ref_attn"

    if dag.dag_id == "flash_gqa_folded":
        q_c = tmap["Q"]
        k_c = tmap["K"]
        v_c = tmap["V"]
        b_sz, sq, hq, d_h = q_c.shape
        _, skv, hkv, _ = k_c.shape

        adt = (
            torch_mod.bfloat16
            if q_c.dtype == DType.BF16
            else (torch_mod.float32 if q_c.dtype == DType.FP32 else torch_mod.float16)
        )
        is_sage_int8_qk = ("Q_Scale" in tmap and "K_Scale" in tmap)
        is_fp8_or_int8_kv = k_c.dtype in {DType.FP8_E4M3, DType.FP8_E5M2, DType.INT8}
        has_pre_gn = ("NormIn" in tmap)
        has_pre_gather = ("LifelongPool" in tmap and "TopKSubseqIdx" in tmap)

        q_quant = (
            torch_mod.randint(-127, 127, (b_sz, hq, sq, d_h), device=device, dtype=torch_mod.int8)
            if is_sage_int8_qk
            else None
        )
        q_sc = torch_mod.ones((b_sz, hq, 1, 1), device=device, dtype=adt) * 0.0625 if is_sage_int8_qk else None
        k_sc = torch_mod.ones((b_sz, hkv, 1, 1), device=device, dtype=adt) * 0.0625 if is_sage_int8_qk else None
        q_fp = (
            None
            if (is_sage_int8_qk or has_pre_gn)
            else torch_mod.randn((b_sz, hq, sq, d_h), device=device, dtype=adt)
        )

        if has_pre_gather:
            k_quant = None
            v_raw = None
            k_fp = None
            v_fp = None
        elif is_fp8_or_int8_kv:
            k_quant = torch_mod.randint(-127, 127, (b_sz, hkv, skv, d_h), device=device, dtype=torch_mod.int8)
            v_raw = (
                torch_mod.randint(-127, 127, (b_sz, hkv, skv, d_h), device=device, dtype=torch_mod.int8)
                if v_c.dtype in {DType.FP8_E4M3, DType.FP8_E5M2, DType.INT8}
                else torch_mod.randn((b_sz, hkv, skv, d_h), device=device, dtype=adt)
            )
            k_fp = None
            v_fp = None
        else:
            k_quant = None
            v_raw = None
            k_fp = torch_mod.randn((b_sz, hkv, skv, d_h), device=device, dtype=adt)
            v_fp = torch_mod.randn_like(k_fp)

        extra_qr = None
        extra_kr = None
        if "Q_Rope" in tmap and "K_Rope" in tmap:
            r_dim = tmap["Q_Rope"].shape[-1]
            extra_qr = torch_mod.randn((b_sz, hq, sq, r_dim), device=device, dtype=adt)
            extra_kr = torch_mod.randn((b_sz, hkv, skv, r_dim), device=device, dtype=adt)

        norm_in = None
        gn_w = None
        gn_b = None
        if has_pre_gn:
            c_tot = hq * d_h
            norm_in = torch_mod.randn((b_sz, c_tot, sq), device=device, dtype=adt)
            gn_w = torch_mod.ones((c_tot,), device=device, dtype=adt)
            gn_b = torch_mod.zeros((c_tot,), device=device, dtype=adt)

        l_pool = None
        sub_idx = None
        if has_pre_gather:
            lp_t = tmap["LifelongPool"]
            l_pool = torch_mod.randn(lp_t.shape, device=device, dtype=adt)
            sub_idx = _build_skewed_indices(torch_mod, b_sz * skv, lp_t.shape[0], spec.dynamic_stats, device)

        attn_stage = dag.stages[-1]
        has_rope_ops = "vfma_f32" in attn_stage.op_counts.per_iter_ops and "RAB_Bias" not in tmap
        cos_q = torch_mod.ones((1, 1, sq, d_h), device=device, dtype=adt) if has_rope_ops else None
        sin_q = torch_mod.zeros((1, 1, sq, d_h), device=device, dtype=adt) if has_rope_ops else None

        is_hstu_silu = ("RAB_Bias" in tmap)
        rab_bias = (
            torch_mod.randn(tmap["RelPosBias"].shape if "RelPosBias" in tmap else (1, hq, sq, skv), device=device, dtype=adt)
            if (is_hstu_silu or "RelPosBias" in tmap)
            else None
        )
        rep_g = max(1, hq // hkv)
        is_causal = ("causal" in spec.op_id or "chunked_prefill" in spec.op_id) and (sq == skv)

        def _attn_family_fn() -> Any:
            if norm_in is not None and gn_w is not None:
                gn_y = F.group_norm(norm_in, min(32, hq * d_h), weight=gn_w, bias=gn_b)
                q_base = gn_y.reshape(b_sz, hq, d_h, sq).transpose(-1, -2)
            elif q_quant is not None and q_sc is not None:
                q_base = q_quant.to(adt) * q_sc
            else:
                q_base = q_fp

            q_cur = (q_base * cos_q + q_base.flip(-1) * sin_q) if (cos_q is not None and sin_q is not None) else q_base

            if l_pool is not None and sub_idx is not None:
                k_flat, v_flat = l_pool.index_select(0, sub_idx).chunk(2, dim=-1)
                k_cur = k_flat.reshape(b_sz, skv, hkv, d_h).transpose(1, 2)
                v_cur = v_flat.reshape(b_sz, skv, hkv, d_h).transpose(1, 2)
            elif k_quant is not None and v_raw is not None:
                if is_sage_int8_qk and k_sc is not None:
                    k_deq = k_quant.to(adt) * k_sc
                    k_cur = k_deq - k_deq.mean(dim=-2, keepdim=True)
                else:
                    k_cur = k_quant.to(adt) * 0.0625
                v_cur = (v_raw.to(adt) * 0.0625) if v_raw.dtype == torch_mod.int8 else v_raw
            else:
                k_cur = k_base_or_fp = k_fp
                v_cur = v_fp
                _ = k_base_or_fp

            if extra_qr is not None and extra_kr is not None:
                q_qk = torch_mod.cat([q_cur, extra_qr], dim=-1)
                k_qk = torch_mod.cat([k_cur, extra_kr], dim=-1)
                v_pv = F.pad(v_cur, (0, extra_qr.shape[-1]))
            else:
                q_qk, k_qk, v_pv = q_cur, k_cur, v_cur

            if rep_g > 1:
                k_qk = k_qk.repeat_interleave(rep_g, dim=1)
                v_pv = v_pv.repeat_interleave(rep_g, dim=1)

            if is_hstu_silu and rab_bias is not None:
                scores = torch_mod.matmul(q_qk, k_qk.transpose(-1, -2)) * (1.0 / math.sqrt(d_h)) + rab_bias
                out = torch_mod.matmul(F.silu(scores), v_pv) * (1.0 / max(1, skv))
            else:
                out = F.scaled_dot_product_attention(
                    q_qk, k_qk, v_pv, attn_mask=rab_bias, is_causal=is_causal
                )
            return out[..., :d_h] if extra_qr is not None else out

        return _attn_family_fn, "hstu_pointwise_silu_attn" if is_hstu_silu else (
            "sage_int8_qk_fp16_pv_attn" if is_sage_int8_qk else "flash_or_paged_gqa_attn"
        )

    # ==================== 11. 稠密 / 分组 / 在线反量化 / 融合 Epilogue 矩阵乘族 ====================
    if dag.dag_id == "tiled_mma_gemm":
        c_t = tmap["C"]
        has_sinusoidal = ("Timesteps" in tmap)
        has_pre_adaln = ("AdaGamma" in tmap and "GateScale" in tmap)
        has_b = ("B" in tmap)

        ref_act_dt = tmap["A"].dtype if "A" in tmap else c_t.dtype
        fdt = _compute_float_dtype(torch_mod, ref_act_dt)
        a_shape = tmap["A"].shape if "A" in tmap else (tmap["Timesteps"].shape[0], tmap["B"].shape[-2])
        is_batched = len(a_shape) == 3

        a = None if has_sinusoidal else torch_mod.randn(a_shape, device=device, dtype=fdt)
        timesteps = (
            torch_mod.randn((tmap["Timesteps"].shape[0], 1), device=device, dtype=torch_mod.float32)
            if has_sinusoidal
            else None
        )
        half_k_sin = (a_shape[-1] + 1) // 2
        rem_k_sin = a_shape[-1] - half_k_sin
        log_freqs = (
            torch_mod.linspace(0.0, -9.21, half_k_sin, device=device, dtype=torch_mod.float32).unsqueeze(0)
            if has_sinusoidal
            else None
        )

        ada_gamma = torch_mod.ones(tmap["AdaGamma"].shape, device=device, dtype=fdt) if has_pre_adaln else None
        mod_scale = torch_mod.randn(tmap["ModScale"].shape, device=device, dtype=fdt) if has_pre_adaln else None
        mod_shift = torch_mod.randn(tmap["ModShift"].shape, device=device, dtype=fdt) if has_pre_adaln else None
        gate_scale = torch_mod.randn(tmap["GateScale"].shape, device=device, dtype=fdt) if has_pre_adaln else None

        b_t = tmap["B"] if has_b else None
        is_quant_w = (
            b_t is not None
            and b_t.dtype in {DType.INT4, DType.INT8, DType.FP8_E4M3, DType.FP8_E5M2}
            and b_t.dtype != ref_act_dt
        )
        if b_t is None:
            b_packed = None
            w_scale = None
            b_fp = None
        elif is_quant_w:
            if b_t.dtype == DType.INT4:
                packed_k = max(1, b_t.shape[-2] // 2)
                pack_shape = (b_t.shape[0], packed_k, b_t.shape[-1]) if is_batched else (packed_k, b_t.shape[-1])
                b_packed = torch_mod.randint(-128, 127, pack_shape, device=device, dtype=torch_mod.int8)
            else:
                b_packed = torch_mod.randint(-128, 127, b_t.shape, device=device, dtype=torch_mod.int8)
            sc_t = tmap["Scale"]
            w_scale = torch_mod.ones(sc_t.shape, device=device, dtype=fdt) * 0.015625
            b_fp = None
        else:
            b_packed = None
            w_scale = None
            b_fp = torch_mod.randn(b_t.shape, device=device, dtype=fdt)

        bias = torch_mod.randn(tmap["Bias"].shape, device=device, dtype=fdt) if "Bias" in tmap else None
        res = torch_mod.randn(tmap["Residual"].shape, device=device, dtype=fdt) if "Residual" in tmap else None
        trie_mask = (
            torch_mod.randint(0, 2, tmap["TrieMask"].shape, device=device, dtype=torch_mod.uint8)
            if "TrieMask" in tmap
            else None
        )
        parent_lp = (
            torch_mod.randn(tmap["ParentLogProbs"].shape, device=device, dtype=fdt)
            if "ParentLogProbs" in tmap
            else None
        )
        neg_inf_beam = torch_mod.ones((1, 1), device=device, dtype=fdt) * (-1e4) if trie_mask is not None else None

        has_epilogue = any(st.stage_id == "epilogue" for st in dag.stages)
        ep_ops = dag.stages[-1].op_counts.per_iter_ops if has_epilogue else {}
        n_gemm = b_t.shape[-1] if b_t is not None else a_shape[-2]
        is_swiglu_ep = (
            has_epilogue
            and len(c_t.shape) >= 2
            and c_t.shape[-1] == max(1, n_gemm // 2)
            and ("TopKIndices" not in tmap)
        )
        is_tril_ep = (not has_b) or (has_epilogue and (len(c_t.shape) == (2 if is_batched else 1)) and ("ialu_u32" in ep_ops))
        topk_k = tmap["TopKIndices"].shape[-1] if "TopKIndices" in tmap else 0
        tril_pair = (
            torch_mod.tril_indices(n_gemm, n_gemm, device=device)
            if is_tril_ep
            else None
        )
        is_hadamard = ("hadamard" in spec.op_id)

        def _gemm_family_fn() -> Any:
            if timesteps is not None and log_freqs is not None:
                ang = timesteps * torch_mod.exp(log_freqs)
                a_cur = torch_mod.cat([torch_mod.sin(ang), torch_mod.cos(ang)[:, :rem_k_sin]], dim=-1).to(fdt)
            elif has_pre_adaln and a is not None and ada_gamma is not None and mod_scale is not None and mod_shift is not None:
                a_cur = F.layer_norm(a, (a_shape[-1],), weight=ada_gamma) * (1.0 + mod_scale) + mod_shift
            else:
                a_cur = a

            if is_tril_ep and tril_pair is not None and a_cur is not None:
                inter = (
                    torch_mod.bmm(a_cur, a_cur.transpose(-1, -2))
                    if is_batched
                    else torch_mod.matmul(a_cur, a_cur.transpose(-1, -2))
                )
                return inter[..., tril_pair[0], tril_pair[1]]

            if b_packed is not None and w_scale is not None and b_t is not None:
                if b_t.dtype == DType.INT4:
                    lo = (b_packed & 0x0F).to(fdt) - 8.0
                    hi = ((b_packed >> 4) & 0x0F).to(fdt) - 8.0
                    w_unpacked = torch_mod.cat([lo, hi], dim=-2)
                else:
                    w_unpacked = b_packed.to(fdt)
                rep_k = max(1, w_unpacked.shape[-2] // max(1, w_scale.shape[-2]))
                b_eff = w_unpacked * w_scale.repeat_interleave(rep_k, dim=-2)[..., : w_unpacked.shape[-2], :]
            else:
                b_eff = b_fp

            out = torch_mod.bmm(a_cur, b_eff) if is_batched else torch_mod.matmul(a_cur, b_eff)
            if not has_epilogue:
                return out

            if bias is not None:
                out = out + (bias.unsqueeze(-2) if is_batched else bias)

            if is_swiglu_ep:
                g_part, u_part = out.chunk(2, dim=-1)
                out = F.silu(g_part) * u_part
            elif topk_k > 0:
                if "sfu_log2" in ep_ops:
                    out = F.log_softmax(out, dim=-1)
                if trie_mask is not None and parent_lp is not None and neg_inf_beam is not None:
                    out = torch_mod.where(trie_mask >= 1, out + parent_lp.unsqueeze(-1), neg_inf_beam)
                return torch_mod.topk(out, k=topk_k, dim=-1)
            elif "sfu_rsqrt" in ep_ops:
                w_out = out.shape[-1]
                hd = 128 if (w_out % 128 == 0) else (64 if (w_out % 64 == 0) else max(1, math.gcd(w_out, 128)))
                reshaped = out.reshape(*out.shape[:-1], w_out // hd, hd)
                out = _run_rms_norm(torch_mod, F, reshaped, (hd,)).reshape_as(out)
            elif "sfu_tanh" in ep_ops:
                out = F.gelu(out, approximate="tanh")
            elif "sfu_exp2" in ep_ops:
                out = F.silu(out)
            elif "valu_f32" in ep_ops:
                out = F.relu(out)

            if gate_scale is not None:
                out = out * gate_scale
            if res is not None:
                out = (out * res) if is_hadamard else (out + res)
            return out

        tag_suffix = "quant_dequant_gemm" if is_quant_w else (
            "gemm_with_epilogue" if (has_epilogue or has_sinusoidal or has_pre_adaln) else "dense_or_grouped_gemm"
        )
        return _gemm_family_fn, tag_suffix

    # ==================== 12. 归一化 / 在线 Softmax / 动态 INT8 量化 / 单遍余弦相似度 ====================
    if dag.dag_id == "single_pass_cosine_reduce":
        u_t = tmap["UserEmb"]
        fdt = _compute_float_dtype(torch_mod, u_t.dtype)
        u = torch_mod.randn(u_t.shape, device=device, dtype=fdt)
        v = torch_mod.randn(u_t.shape, device=device, dtype=fdt)
        return (lambda: F.cosine_similarity(u, v, dim=-1)), "batch_cosine_similarity"

    if dag.dag_id == "two_pass_absmax_quant":
        x_t = tmap["X"]
        fdt = _compute_float_dtype(torch_mod, x_t.dtype)
        x = torch_mod.randn(x_t.shape, device=device, dtype=fdt)

        def _absmax_int8_fn() -> Any:
            scale = x.abs().amax(dim=-1, keepdim=True).to(torch_mod.float32).clamp(min=1e-6) * (1.0 / 127.0)
            q_int8 = (x.to(torch_mod.float32) / scale).round().clamp(-128.0, 127.0).to(torch_mod.int8)
            return q_int8, scale.squeeze(-1)

        return _absmax_int8_fn, "per_token_absmax_quant_int8"

    if dag.dag_id == "two_pass_reduce_norm":
        x_t = tmap["X"]
        rows, cols = x_t.shape
        fdt = _compute_float_dtype(torch_mod, x_t.dtype)
        x = torch_mod.randn((rows, cols), device=device, dtype=fdt)

        if "Gamma" not in tmap:
            if "AlibiSlopes" in tmap:
                slopes = torch_mod.linspace(0.5, 0.004, rows, device=device, dtype=fdt).unsqueeze(-1)
                q_pos = torch_mod.arange(rows, device=device).unsqueeze(-1)
                k_pos = torch_mod.arange(cols, device=device).unsqueeze(0)
                pos_off = max(0, cols - rows)
                rel_dist = k_pos.to(fdt) - (q_pos.to(fdt) + float(pos_off))
                causal_cond = k_pos <= (q_pos + pos_off)
                neg_inf_row = torch_mod.ones((1, 1), device=device, dtype=fdt) * (-1e4)

                def _alibi_causal_softmax_fn() -> Any:
                    biased = x + slopes * rel_dist
                    masked = torch_mod.where(causal_cond, biased, neg_inf_row)
                    return torch_mod.softmax(masked, dim=-1)

                return _alibi_causal_softmax_fn, "alibi_causal_row_softmax"
            return (lambda: torch_mod.softmax(x, dim=-1)), "row_online_softmax"

        p2_ops = dag.stages[-1].op_counts.per_iter_ops
        if "sfu_exp2" in p2_ops:
            c_ch = tmap["Gamma"].shape[0]
            b_gn = max(1, rows // 32)
            g_cnt = min(32, c_ch) if (c_ch % min(32, c_ch) == 0) else 1
            hw_sp = max(1, (rows * cols) // (b_gn * c_ch))
            x_gn = x.reshape(b_gn, c_ch, hw_sp)
            w_gn = torch_mod.ones((c_ch,), device=device, dtype=fdt)
            b_gn_bias = torch_mod.zeros((c_ch,), device=device, dtype=fdt)
            return (
                lambda: F.silu(F.group_norm(x_gn, g_cnt, weight=w_gn, bias=b_gn_bias)),
                "groupnorm_silu",
            )

        gamma = torch_mod.ones((cols,), device=device, dtype=fdt)
        beta = torch_mod.zeros((cols,), device=device, dtype=fdt) if "Beta" in tmap else None

        if "Residual" in tmap:
            res = torch_mod.randn((rows, cols), device=device, dtype=fdt)

            def _fused_add_rmsnorm_fn() -> Any:
                h = x + res
                return h, _run_rms_norm(torch_mod, F, h, (cols,), weight=gamma)

            return _fused_add_rmsnorm_fn, "fused_residual_add_rmsnorm"

        if "ModScale" in tmap and "ModShift" in tmap:
            m_scale = torch_mod.randn((cols,), device=device, dtype=fdt)
            m_shift = torch_mod.randn((cols,), device=device, dtype=fdt)
            return (
                lambda: F.layer_norm(x, (cols,), weight=gamma) * (1.0 + m_scale) + m_shift,
                "adaln_zero_modulation",
            )

        if beta is not None:
            return (lambda: F.layer_norm(x, (cols,), weight=gamma, bias=beta)), "layernorm_affine"

        return (
            lambda: _run_rms_norm(torch_mod, F, x, (cols,), weight=gamma),
            "rmsnorm",
        )

    # ==================== 13. 间接聚集、分页追加、热点原子散射、Cuckoo 哈希与 Sparse Adam ====================
    if dag.dag_id == "paged_kv_slot_scatter":
        kn_t = tmap["K_new"]
        kc_t = tmap["K_Cache"]
        fdt = _compute_float_dtype(torch_mod, kn_t.dtype)
        n_tok, hkv, d_h = kn_t.shape
        total_slots = kc_t.shape[0] * kc_t.shape[1]

        k_new = torch_mod.randn((n_tok, hkv * d_h), device=device, dtype=fdt)
        v_new = torch_mod.randn((n_tok, hkv * d_h), device=device, dtype=fdt)
        k_cache = torch_mod.zeros((total_slots, hkv * d_h), device=device, dtype=fdt)
        v_cache = torch_mod.zeros((total_slots, hkv * d_h), device=device, dtype=fdt)
        slots = torch_mod.randperm(total_slots, device=device)[:n_tok]

        def _kv_append_fn() -> Any:
            k_cache.index_copy_(0, slots, k_new)
            v_cache.index_copy_(0, slots, v_new)
            return k_cache

        return _kv_append_fn, "paged_kv_slot_append"

    if dag.dag_id == "query_parallel_atomic_scatter":
        go_t = tmap["GradOut"]
        gt_t = tmap["GradTable"]
        q_total, d_dim = go_t.shape
        n_bins = gt_t.shape[0]

        val_dt = torch_mod.int32 if gt_t.dtype == DType.UINT32 else torch_mod.float32
        grad_out = (
            torch_mod.ones((q_total, d_dim), device=device, dtype=val_dt)
            if val_dt == torch_mod.int32
            else torch_mod.randn((q_total, d_dim), device=device, dtype=val_dt)
        )
        grad_table = torch_mod.zeros((n_bins, d_dim), device=device, dtype=val_dt)
        skew_idx = _build_skewed_indices(
            torch_mod, q_total, n_bins, spec.dynamic_stats, device, row_bytes=d_dim * 4.0
        )

        if "ParamTable" in tmap:
            param = torch_mod.randn((n_bins, d_dim), device=device, dtype=torch_mod.float32)
            exp_m = torch_mod.zeros_like(param)
            exp_v = torch_mod.ones_like(param) * 1e-4

            def _sparse_adam_fn() -> Any:
                grad_table.zero_()
                grad_table.index_add_(0, skew_idx, grad_out)
                exp_m.mul_(0.9).add_(grad_table, alpha=0.1)
                exp_v.mul_(0.999).addcmul_(grad_table, grad_table, value=0.001)
                return param.addcdiv_(exp_m, exp_v.sqrt().add_(1e-8), value=-1e-3)

            return _sparse_adam_fn, "sparse_adam_rowwise_scatter"

        if "GradGamma" in tmap:
            grad_gamma = torch_mod.ones((d_dim,), device=device, dtype=torch_mod.float32)

            def _scatter_plus_grad_rmsnorm_fn() -> Any:
                grad_table.zero_()
                grad_table.index_add_(0, skew_idx, grad_out)
                return _run_rms_norm(torch_mod, F, grad_table, (d_dim,), weight=grad_gamma)

            return _scatter_plus_grad_rmsnorm_fn, "deformable_bwd_scatter_grad_rmsnorm"

        if "sfu_rcp" in dag.stages[0].op_counts.per_iter_ops and val_dt != torch_mod.int32:
            alpha_bwd = torch_mod.rand((q_total, 1), device=device, dtype=torch_mod.float32) * 0.5 + 0.05
            trans_bwd = torch_mod.rand((q_total, 1), device=device, dtype=torch_mod.float32) * 0.8 + 0.1

            def _reverse_transmittance_bwd_fn() -> Any:
                grad_table.zero_()
                inv_remain = (1.0 - alpha_bwd).pow(-1.0)
                weighted_g = grad_out * (trans_bwd * alpha_bwd * inv_remain)
                return grad_table.index_add_(0, skew_idx, weighted_g)

            return _reverse_transmittance_bwd_fn, "3dgs_reverse_transmittance_scatter_bwd"

        def _atomic_scatter_fn() -> Any:
            grad_table.zero_()
            return grad_table.index_add_(0, skew_idx, grad_out)

        return _atomic_scatter_fn, "skewed_atomic_scatter_add"

    if dag.dag_id == "coalesced_gather_pool":
        idx_t = tmap["Indices"]
        tab_t = tmap["Table"]
        q_cnt, bag_l = idx_t.shape
        n_rows, d_dim = tab_t.shape
        is_quant_tab = tab_t.dtype in {DType.INT4, DType.INT8}
        fdt = torch_mod.float16 if is_quant_tab else _compute_float_dtype(torch_mod, tab_t.dtype)

        if "grid_sample" in spec.op_id:
            d_v, h_v, w_v = _factor_spatial_3d(n_rows)
            vol_5d = torch_mod.randn((1, d_dim, d_v, h_v, w_v), device=device, dtype=fdt)
            c_hot = min(1.0, max(0.0, float(spec.dynamic_stats.atomic_hot_collision_ratio)))
            spread = 0.25 if c_hot > 0.2 else 2.0
            grid_5d = (torch_mod.rand((1, q_cnt, 1, 1, 3), device=device, dtype=fdt) - 0.5) * spread
            return (
                lambda: F.grid_sample(vol_5d, grid_5d, mode="bilinear", padding_mode="border", align_corners=False),
                "grid_sample_3d_trilinear",
            )

        if "hashgrid" in spec.op_id:
            table = torch_mod.randn((n_rows, d_dim), device=device, dtype=fdt)
            pts_3d = torch_mod.rand((q_cnt, 1, 3), device=device, dtype=torch_mod.float32) * 0.25
            res_scales = torch_mod.linspace(16.0, 2048.0, bag_l, device=device, dtype=torch_mod.float32).reshape(1, bag_l, 1)
            mask_mod = max(1, n_rows - 1)

            def _hashgrid_encode_fn() -> Any:
                scaled = pts_3d * res_scales
                ix = scaled[..., 0].to(torch_mod.int64)
                iy = scaled[..., 1].to(torch_mod.int64)
                iz = scaled[..., 2].to(torch_mod.int64)
                h_idx = ((ix ^ (iy * 2654435761) ^ (iz * 805459861)) & mask_mod).reshape(-1)
                frac_w = (scaled - scaled.round()).abs().mean(dim=-1, keepdim=True).to(fdt)
                fetched = table.index_select(0, h_idx).reshape(q_cnt, bag_l, d_dim)
                return (fetched * frac_w).sum(dim=1)

            return _hashgrid_encode_fn, "spatial_hashgrid_trilinear_encode"

        if is_quant_tab:
            cols_raw = max(1, d_dim // 2) if tab_t.dtype == DType.INT4 else d_dim
            table = torch_mod.randint(-128, 127, (n_rows, cols_raw), device=device, dtype=torch_mod.int8)
        else:
            table = torch_mod.randn((n_rows, d_dim), device=device, dtype=fdt)

        flat_idx = _build_skewed_indices(
            torch_mod,
            q_cnt * bag_l,
            n_rows,
            spec.dynamic_stats,
            device,
            row_bytes=d_dim * tab_t.dtype.bytes_exact,
        )
        sample_w = (
            torch_mod.rand((q_cnt, bag_l, 1), device=device, dtype=fdt)
            if "SampleWeights" in tmap
            else None
        )
        edge_w = (
            torch_mod.rand((q_cnt, bag_l, 1), device=device, dtype=torch_mod.float32)
            if "EdgeWeights" in tmap
            else None
        )
        key_slots = (
            torch_mod.arange(n_rows, device=device, dtype=torch_mod.int64)
            if "KeySlots" in tmap
            else None
        )

        def _gather_pool_fn() -> Any:
            eff_idx = flat_idx
            if key_slots is not None:
                probed = key_slots.index_select(0, flat_idx)
                eff_idx = ((probed ^ (probed >> 17)) % n_rows).to(torch_mod.long)
            fetched = table.index_select(0, eff_idx)
            if is_quant_tab:
                if tab_t.dtype == DType.INT4:
                    lo = (fetched & 0x0F).to(fdt) * 0.125
                    hi = ((fetched >> 4) & 0x0F).to(fdt) * 0.125
                    fetched = torch_mod.cat([lo, hi], dim=-1)
                else:
                    fetched = fetched.to(fdt) * 0.0625
            if bag_l <= 1:
                return fetched
            bag_view = fetched.reshape(q_cnt, bag_l, fetched.shape[-1])
            if edge_w is not None:
                return (bag_view.to(torch_mod.float32) * edge_w).sum(dim=1).to(fdt)
            if sample_w is not None:
                bag_view = bag_view * sample_w
            return bag_view.sum(dim=1)

        return _gather_pool_fn, (
            "cuckoo_hash_gather"
            if key_slots is not None
            else ("csr_spmm_fp32_acc" if edge_w is not None else "skewed_gather_bag_pool")
        )

    # ==================== 14. 逐元素、RoPE、二分分桶、64 位哈希与亚像素重排 ====================
    if dag.dag_id == "stream_simt":
        in0_t = tmap["In0"]
        n_el = in0_t.num_elements
        ops = dag.stages[0].op_counts.per_iter_ops

        if "BucketBoundaries" in tmap:
            fdt = _compute_float_dtype(torch_mod, in0_t.dtype)
            x = torch_mod.randn((n_el,), device=device, dtype=fdt)
            bounds = torch_mod.linspace(-4.0, 4.0, tmap["BucketBoundaries"].shape[0], device=device, dtype=fdt)
            return (lambda: torch_mod.bucketize(x, bounds, out_int32=True)), "binary_search_bucketize"

        if in0_t.dtype in {DType.INT64, DType.UINT64}:
            x_i64 = torch_mod.randint(0, 1 << 40, (n_el,), device=device, dtype=torch_mod.int64)

            def _murmur64_fn() -> Any:
                h = x_i64 ^ (x_i64 >> 33)
                h = h * 0x51AFD7ED558CCD
                h = h ^ (h >> 33)
                return h.remainder(1000003)

            return _murmur64_fn, "murmurhash64_modulo_remap"

        fdt = _compute_float_dtype(torch_mod, in0_t.dtype)
        if "CosSinCache" in tmap or "AxialCosSin" in tmap:
            hd = 128 if n_el % 128 == 0 else 64
            rows_r = max(1, n_el // hd)
            q_in = torch_mod.randn((rows_r, hd), device=device, dtype=fdt)
            k_in = torch_mod.randn((rows_r, hd), device=device, dtype=fdt)
            cos = torch_mod.cos(torch_mod.randn((rows_r, hd // 2), device=device, dtype=fdt))
            sin = torch_mod.sin(torch_mod.randn((rows_r, hd // 2), device=device, dtype=fdt))

            def _rope_fn() -> Any:
                q1, q2 = q_in.chunk(2, dim=-1)
                k1, k2 = k_in.chunk(2, dim=-1)
                q_out = torch_mod.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
                k_out = torch_mod.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
                return q_out, k_out

            return _rope_fn, "rotary_position_embedding"

        if "pixel_shuffle" in spec.op_id:
            c_tot = 64 if (n_el % 64 == 0) else 4
            sp_area = max(1, n_el // c_tot)
            h_s, w_s = _factor_spatial_2d(sp_area)
            x4d = torch_mod.randn((1, c_tot, h_s, w_s), device=device, dtype=fdt)
            return (lambda: F.pixel_shuffle(x4d, upscale_factor=2)), "pixel_shuffle_depth2space"

        x = torch_mod.randn((n_el,), device=device, dtype=fdt)
        has_in1 = ("In1" in tmap)
        y = torch_mod.randn((n_el,), device=device, dtype=fdt) if has_in1 else None

        if "sfu_log2" in ops and "sfu_exp2" in ops and y is not None:
            y_lbl = torch_mod.sigmoid(y)
            return (
                lambda: F.binary_cross_entropy_with_logits(x, y_lbl, reduction="none"),
                "sigmoid_bce_loss",
            )
        if "sfu_log2" in ops:
            return (
                lambda: torch_mod.clamp(torch_mod.sign(x) * torch_mod.log1p(x.abs()), -10.0, 10.0) * 0.5,
                "dense_log1p_clip_norm",
            )
        if "sfu_tanh" in ops and y is not None:
            return (lambda: F.gelu(x, approximate="tanh") * y), "geglu_tanh_gate"
        if "sfu_exp2" in ops and y is not None:
            if "dice" in spec.op_id:
                return (lambda: torch_mod.sigmoid(x) * x + (1.0 - torch_mod.sigmoid(x)) * y), "dice_adaptive_gate"
            return (lambda: F.silu(x) * y), "swiglu_gate"
        if "vfma_f32" in ops and y is not None:
            return (lambda: y + 7.5 * (x - y)), "cfg_dual_guidance_blend"

        raise ValueError(f"未注册的 stream_simt 算子模式: {spec.op_id}")

    raise ValueError(f"未注册的 P-HTDG DAG 类型: {dag.dag_id} ({spec.op_id})")


def _measure_closure_latency_us(
    torch_mod: Any,
    fn: Callable[[], Any],
    device: Any,
    l2_flush_buf: Any,
    *,
    warmup: int = 5,
    iters: int = 20,
    use_cuda_graph: bool = False,
    observations: Optional[Dict[str, Any]] = None,
) -> Optional[float]:
    """执行预热、64 MiB L2 Cache 冲刷及 Event / CUDAGraph 重放多轮中位数计时 (us)。"""
    for _ in range(warmup):
        fn()
    torch_mod.cuda.synchronize(device)

    start_ev = torch_mod.cuda.Event(enable_timing=True)
    end_ev = torch_mod.cuda.Event(enable_timing=True)

    replay_fn = fn
    compare_replay = bool(observations and observations.get("compare_replay"))
    graph_obj = None
    if use_cuda_graph:
        if not hasattr(torch_mod.cuda, "CUDAGraph"):
            raise RuntimeError("torch.cuda.CUDAGraph is unavailable")
        stream_setting = os.environ.get("C550_SINGLE_CAPTURE_STREAM")
        native_stream = (stream_setting == "1" if stream_setting is not None else
                         hasattr(torch_mod.cuda, "get_device_name") and "C550" in torch_mod.cuda.get_device_name(device))
        if native_stream:
            cap_stream = worker_stream(torch_mod, device)
        else:
            cap_stream = torch_mod.cuda.Stream(device=device)
        cap_stream.wait_stream(torch_mod.cuda.current_stream(device))
        with torch_mod.cuda.stream(cap_stream):
            warm_output = fn()
            if compare_replay:
                expected = sample_outputs(torch_mod, warm_output)
            del warm_output
        torch_mod.cuda.current_stream(device).wait_stream(cap_stream)
        torch_mod.cuda.synchronize(device)

        graph_obj = torch_mod.cuda.CUDAGraph()
        capture = (capture_single_stream(torch_mod, cap_stream, graph_obj) if native_stream
                   else torch_mod.cuda.graph(graph_obj, stream=cap_stream))
        with capture:
            graph_output = fn()
        torch_mod.cuda.synchronize(device)
        replay_fn = graph_obj.replay

    times_ms: List[float] = []
    for _ in range(iters):
        l2_flush_buf.add_(1)
        torch_mod.cuda.synchronize(device)
        start_ev.record()
        replay_fn()
        end_ev.record()
        torch_mod.cuda.synchronize(device)
        times_ms.append(float(start_ev.elapsed_time(end_ev)))

    if use_cuda_graph and compare_replay:
        observations["eager_replay_sample_check"] = compare_samples(
            torch_mod, expected, sample_outputs(torch_mod, graph_output)
        )
    if observations is not None:
        observations["samples_us"] = [round(ms * 1000.0, 3) for ms in times_ms]
    if graph_obj is not None:
        del graph_output, replay_fn, graph_obj
    return round(statistics.median(times_ms) * 1000.0, 3)


def _execute_reference_on_c550_gpu(
    torch_mod: Any,
    spec: KernelSpec,
    device: Any,
    l2_flush_buf: Any,
    warmup: int = 5,
    iters: int = 20,
    timing_backend: str = "event",
    observations: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[float], Optional[float], str]:
    """在 C550 真机上构造算子完整参考闭包并测量冷态 Event 耗时与可选 CUDAGraph 重放耗时。

    返回：(event_median_us, graph_median_us, dispatch_tag)
    """
    details = observations if observations is not None else {}
    try:
        fn, dispatch_tag = build_reference_closure(torch_mod, spec, device)
    except (RuntimeError, ValueError, KeyError, TypeError, NotImplementedError, IndexError) as err:
        details["setup_error"] = f"{type(err).__name__}: {err}"
        return None, None, "reference_setup_error"

    if fn is None:
        return None, None, dispatch_tag
    values = {"event": None, "graph": None}
    for mode in values:
        if timing_backend not in (mode, "both"):
            continue
        record = {"warmup": warmup, "iterations": iters}
        if mode == "graph" and details.get("check_replay"):
            if spec.op_id.startswith(("rec_m10", "llm_m07")):
                record["sample_check_skipped"] = "stateful optimizer or random sampling"
            else:
                record["compare_replay"] = True
        details[mode] = record
        try:
            values[mode] = _measure_closure_latency_us(
                torch_mod, fn, device, l2_flush_buf, warmup=warmup, iters=iters,
                use_cuda_graph=(mode == "graph"), observations=record,
            )
        except (RuntimeError, ValueError, KeyError, TypeError, NotImplementedError, IndexError) as err:
            record["error"] = f"{type(err).__name__}: {err}"
            record["status"] = "oom" if "out of memory" in str(err).lower() else "execution_error"
        else:
            record["status"] = "measured"
    return values["event"], values["graph"], dispatch_tag


def _summarize_records_payload(
    records: List[Dict[str, Any]],
    mode: str,
    profile_id: str,
    shard_id: int,
    num_shards: int,
    elapsed_s: float,
    timing_backend: str = "event",
) -> Dict[str, Any]:
    """统一聚合分片或全量评估记录（计算 9 宫格统计、双口径 MAPE/MdAPE/Spearman 与不穿底诊断）。"""
    grid_summary: Dict[str, Dict[str, Any]] = {}
    measured_apes_opt: List[float] = []
    measured_apes_ref: List[float] = []
    pred_opt_vec: List[float] = []
    pred_ref_vec: List[float] = []
    act_vec: List[float] = []
    headrooms: List[float] = []
    non_penetration_pass = 0

    for r in records:
        cell = f"{r['domain']}__{r['difficulty']}"
        st = grid_summary.setdefault(
            cell,
            {
                "count": 0,
                "min_us": float("inf"),
                "max_us": 0.0,
                "avg_fusion_headroom_x": 0.0,
                "measured_count": 0,
                "apes_opt": [],
                "apes_ref": [],
                "headrooms": [],
                "bottlenecks": {},
            },
        )
        st["count"] += 1
        st["min_us"] = round(min(st["min_us"], r["predicted_optimal_us"]), 2)
        st["max_us"] = round(max(st["max_us"], r["predicted_optimal_us"]), 2)
        hr = float(r.get("fusion_headroom_x", 1.0))
        headrooms.append(hr)
        st["headrooms"].append(hr)
        bn = r["primary_bottleneck"]
        st["bottlenecks"][bn] = st["bottlenecks"].get(bn, 0) + 1

        if r.get("actual_c550_us") is not None and r.get("ape_pct") is not None:
            actual = float(r["actual_c550_us"])
            ape_opt = 100.0 * abs(float(r["predicted_optimal_us"]) - actual) / actual
            unfused = float(r.get("predicted_unfused_ref_us", r["predicted_optimal_us"]))
            ape_ref = 100.0 * abs(unfused - actual) / actual
            measured_apes_opt.append(ape_opt)
            measured_apes_ref.append(ape_ref)
            pred_opt_vec.append(float(r["predicted_optimal_us"]))
            pred_ref_vec.append(float(r.get("predicted_unfused_ref_us", r["predicted_optimal_us"])))
            act_vec.append(float(r["actual_c550_us"]))
            if r.get("non_penetration_ok", True):
                non_penetration_pass += 1
            st["measured_count"] += 1
            st["apes_opt"].append(ape_opt)
            st["apes_ref"].append(ape_ref)

    for st in grid_summary.values():
        apes_o = st.pop("apes_opt")
        apes_r = st.pop("apes_ref")
        hrs = st.pop("headrooms")
        st["avg_fusion_headroom_x"] = round(sum(hrs) / len(hrs), 2) if hrs else 1.0
        st["cell_mape_pct"] = round(sum(apes_o) / len(apes_o), 2) if apes_o else None
        st["cell_unfused_ref_mape_pct"] = round(sum(apes_r) / len(apes_r), 2) if apes_r else None

    worst_measured = sorted(
        [r for r in records if r.get("unfused_ref_ape_pct") is not None],
        key=lambda x: float(x["unfused_ref_ape_pct"]),
        reverse=True,
    )[:20]

    return {
        "mode": mode,
        "timing_backend": timing_backend,
        "profile_id": profile_id,
        "shard_id": shard_id,
        "num_shards": num_shards,
        "total_cases_evaluated": len(records),
        "elapsed_seconds": elapsed_s,
        "avg_fusion_headroom_x": round(sum(headrooms) / len(headrooms), 2) if headrooms else 1.0,
        "measured_count": len(measured_apes_opt),
        "measured_mape_pct": round(sum(measured_apes_opt) / len(measured_apes_opt), 2) if measured_apes_opt else None,
        "measured_mdape_pct": (
            round(statistics.median(measured_apes_opt), 2) if measured_apes_opt else None
        ),
        "measured_unfused_ref_mape_pct": (
            round(sum(measured_apes_ref) / len(measured_apes_ref), 2) if measured_apes_ref else None
        ),
        "measured_unfused_ref_mdape_pct": (
            round(statistics.median(measured_apes_ref), 2) if measured_apes_ref else None
        ),
        "measured_spearman_rho": (
            round(_spearman_corr(pred_opt_vec, act_vec), 4) if len(pred_opt_vec) >= 2 else None
        ),
        "measured_unfused_ref_spearman_rho": (
            round(_spearman_corr(pred_ref_vec, act_vec), 4) if len(pred_ref_vec) >= 2 else None
        ),
        "non_penetration_pass_rate_pct": (
            round(non_penetration_pass / len(measured_apes_opt) * 100.0, 2) if measured_apes_opt else None
        ),
        "worst_measured_cases": worst_measured,
        "cell_summary": grid_summary,
        "records": records,
    }


def _spec_has_comm_stage(spec: KernelSpec) -> bool:
    return any(
        st.kind in {StageKind.COLLECTIVE_COMM, StageKind.P2P_RDMA}
        for st in spec.candidate_dags[0].stages
    )


def run_benchmark_harness(
    profile_path: str,
    output_json_path: str,
    output_md_path: str,
    mode: str = "offline-predict",
    domain_filter: Optional[str] = None,
    difficulty_filter: Optional[str] = None,
    shard_id: int = 0,
    num_shards: int = 1,
    max_candidates_per_dag: int = 240,
    timing_backend: str = "event",
    dist_only: bool = False,
    injected_torch_mod: Any = None,
    resume: bool = False,
    retry_incomplete: bool = False,
    warmup: int = 5,
    iters: int = 20,
) -> Dict[str, Any]:
    """统一执行 1800 用例离线建模预测或 C550 24 卡分片/分布式真机双口径对照验证。"""
    profile = HardwareProfile.load_json(profile_path)
    platform = PerfModelingPlatform(profile=profile, max_candidates_per_dag=max_candidates_per_dag)

    dom_enum = Domain(domain_filter) if domain_filter else None
    diff_enum = Difficulty(difficulty_filter) if difficulty_filter else None
    all_specs = generate_full_1800_suite(domain=dom_enum, difficulty=diff_enum)
    if dist_only:
        all_specs = [sp for sp in all_specs if _spec_has_comm_stage(sp)]

    torch_mod = (injected_torch_mod or _try_import_torch()) if mode == "c550-verify" else None
    device = None
    l2_flush_buf = None
    auto_inited_dist = False
    dist_active = False
    dist_rank = 0

    if mode == "c550-verify":
        if torch_mod is None or not torch_mod.cuda.is_available():
            raise RuntimeError("c550-verify 模式需要在装有 PyTorch / MACA 驱动的 C550 节点上运行！")
        visible_cnt = max(1, int(torch_mod.cuda.device_count()))
        raw_local_rank = int(os.environ.get("LOCAL_RANK", shard_id % visible_cnt))
        local_rank = raw_local_rank % visible_cnt
        device = torch_mod.device(f"cuda:{local_rank}")
        torch_mod.cuda.set_device(device)
        control_backend = "gloo" if dist_only and injected_torch_mod is None else "nccl"
        auto_inited_dist = _ensure_distributed_initialized(torch_mod, control_backend)
        if (
            hasattr(torch_mod, "distributed")
            and torch_mod.distributed.is_available()
            and torch_mod.distributed.is_initialized()
            and int(torch_mod.distributed.get_world_size()) > 1
        ):
            dist_active = True
            dist_rank = int(torch_mod.distributed.get_rank())
        if dist_only and injected_torch_mod is None:
            if not dist_active:
                raise ValueError("Distributed verification requires torchrun at the requested world size")
            from .comm_campaign import run as run_comm_campaign
            try:
                return run_comm_campaign(all_specs, platform, profile, output_json_path, output_md_path,
                                         device, timing_backend, warmup, iters, resume)
            finally:
                if auto_inited_dist:
                    torch_mod.distributed.destroy_process_group()
        l2_flush_buf = torch_mod.zeros((16 * 1024 * 1024,), dtype=torch_mod.int32, device=device)

    single_verify = mode == "c550-verify" and not dist_active and not dist_only
    single_run = None
    if single_verify:
        all_specs = [spec for spec in all_specs if not _spec_has_comm_stage(spec)]
        if injected_torch_mod is None:
            single_run = {
                "profile_sha256": hashlib.sha256(Path(profile_path).read_bytes()).hexdigest(),
                "profile_id": profile.profile_id, "num_shards": num_shards, "shard_id": shard_id,
                "timing_backend": timing_backend, "warmup": warmup, "iterations": iters,
                "max_candidates_per_dag": max_candidates_per_dag,
                "device": device_identity(torch_mod, device),
            }

    # 在多卡进程组激活时，禁止把分布式通信算子按单卡分片切散以免集合通信死锁
    if dist_active and num_shards > 1:
        sharded_specs = list(all_specs)
    else:
        sharded_specs = [sp for idx, sp in enumerate(all_specs) if (idx % max(1, num_shards)) == shard_id]

    t0 = time.time()
    records: List[Dict[str, Any]] = []

    try:
        for sequence_no, sp in enumerate(sharded_specs, start=1):
            timing_details = {}
            measure_mode = timing_backend
            saved = None
            case_path = None
            if single_run:
                case_path = checkpoint_file(output_json_path, shard_id, sp)
                saved = read_checkpoint(case_path, single_run) if resume else None
                if saved is not None:
                    modes = ("event", "graph") if timing_backend == "both" else (timing_backend,)
                    missing = [m for m in modes if saved.get(f"actual_c550_{m}_us") is None]
                    if not retry_incomplete or not missing:
                        records.append(saved)
                        continue
                    measure_mode = "both" if len(missing) == 2 else missing[0]
                    timing_details.update(saved["timing_observations"])
                    previous = {m: timing_details.pop(m, {}) for m in missing}
                    if "setup_error" in timing_details:
                        previous["setup_error"] = timing_details.pop("setup_error")
                    timing_details.setdefault("previous_incomplete", []).append(previous)
                # A hard driver stall cannot raise back into Python. On resumption
                # preserve the observed failure for that backend and finish its peer.
                stalled_capture = case_path.with_suffix(".graph-timeout.txt")
                if measure_mode == "both" and stalled_capture.is_file():
                    measure_mode = "event"
                    timing_details["graph"] = {
                        "status": "capture_timeout", "error": stalled_capture.read_text().strip()
                    }
                if os.getenv("C550_SINGLE_CAPTURE_STREAM") == "1":
                    gc.collect()
                    torch_mod.cuda.empty_cache()
                    timing_details["free_before_case_bytes"] = torch_mod.cuda.mem_get_info(device)[0]
                    timing_details["capture_stream"] = "mcStreamCreateWithFlags"
                print(f"[{shard_id:02d} {sequence_no}/{len(sharded_specs)}] {sp.op_id} {sp.config_id}", flush=True)
                torch_mod.manual_seed(case_seed(sp))
                timing_details["check_replay"] = True
            actual_us: Optional[float] = None
            actual_event_us: Optional[float] = None
            actual_graph_us: Optional[float] = None
            ape_pct: Optional[float] = None
            unfused_ref_ape_pct: Optional[float] = None
            non_penetration_ok: Optional[bool] = None
            dispatch_tag = "offline_only"

            has_comm = _spec_has_comm_stage(sp)
            if mode == "c550-verify" and torch_mod is not None:
                if (not dist_active) or has_comm or (dist_rank == 0):
                    actual_event_us, actual_graph_us, dispatch_tag = _execute_reference_on_c550_gpu(
                        torch_mod, sp, device, l2_flush_buf, timing_backend=measure_mode,
                        warmup=warmup, iters=iters, observations=timing_details
                    )
                    if saved is not None:
                        actual_event_us = actual_event_us or saved.get("actual_c550_event_us")
                        actual_graph_us = actual_graph_us or saved.get("actual_c550_graph_us")
                else:
                    dispatch_tag = "skipped_non_rank0_single_gpu"
                if dist_active and has_comm and hasattr(torch_mod.distributed, "barrier"):
                    torch_mod.distributed.barrier()

                use_graph_primary = (timing_backend in {"graph", "both"}) and (actual_graph_us is not None)
                eval_mode = ExecutionMode.STANDALONE_GRAPH if use_graph_primary else ExecutionMode.STANDALONE_EVENT
                eval_sp = dataclasses.replace(sp, execution_mode=eval_mode)
                rep: ModelingReport = platform.evaluate_kernel(eval_sp)
                actual_us = actual_graph_us if use_graph_primary else actual_event_us
            else:
                eval_sp = (
                    dataclasses.replace(sp, execution_mode=ExecutionMode.STANDALONE_GRAPH)
                    if timing_backend == "graph"
                    else sp
                )
                rep = platform.evaluate_kernel(eval_sp)

            unfused_ref_us = rep.unfused_reference_latency_us or rep.optimal_latency_us
            headroom_x = round(unfused_ref_us / max(rep.optimal_latency_us, 1e-6), 2)

            if actual_us is not None and actual_us > 0:
                ape_pct = round(abs(rep.optimal_latency_us - actual_us) / actual_us * 100.0, 2)
                unfused_ref_ape_pct = round(abs(unfused_ref_us - actual_us) / actual_us * 100.0, 2)
                non_penetration_ok = (actual_us + 1.5) >= rep.optimal_strategy.naive_lower_bound_us

            records.append({
                "op_id": sp.op_id,
                "op_name": sp.name,
                "domain": sp.domain.value,
                "difficulty": sp.difficulty.value,
                "config_id": sp.config_id,
                "predicted_optimal_us": rep.optimal_latency_us,
                "predicted_unfused_ref_us": unfused_ref_us,
                "fusion_headroom_x": headroom_x,
                "naive_lower_bound_us": rep.optimal_strategy.naive_lower_bound_us,
                "actual_c550_us": actual_us,
                "actual_c550_event_us": actual_event_us,
                "actual_c550_graph_us": actual_graph_us,
                "reference_dispatch_tag": dispatch_tag,
                "ape_pct": ape_pct,
                "unfused_ref_ape_pct": unfused_ref_ape_pct,
                "non_penetration_ok": non_penetration_ok,
                "primary_bottleneck": rep.optimal_strategy.attribution.primary_bottleneck.value,
                "secondary_bottleneck": (
                    rep.optimal_strategy.attribution.secondary_bottleneck.value
                    if rep.optimal_strategy.attribution.secondary_bottleneck
                    else None
                ),
                "optimal_strategy": rep.optimal_strategy.strategy.short_summary(),
                "cu_occupancy_pct": rep.optimal_strategy.attribution.cu_occupancy_pct,
                "live_regs": rep.optimal_strategy.occupancy.live_registers_per_thread,
                "spill_bytes": rep.optimal_strategy.occupancy.spill_bytes_per_thread,
                "smem_bytes": rep.optimal_strategy.occupancy.shared_mem_bytes_per_block,
                "limiting_resource": rep.optimal_strategy.occupancy.limiting_resource,
                "best_per_dag_us": rep.best_per_dag_comparison,
            })
            if single_run:
                row = records[-1]
                row.update(reference_evidence(sp))
                row.update({
                    "device": single_run["device"], "input_seed": case_seed(sp),
                    "timing_observations": timing_details, "primary_timing_backend": (
                        "graph" if actual_graph_us is not None else ("event" if actual_event_us is not None else None)
                    ),
                })
                save_checkpoint(case_path, single_run, row)

        elapsed_s = round(time.time() - t0, 2)
        summary_payload = _summarize_records_payload(
            records=records,
            mode=mode,
            profile_id=profile.profile_id,
            shard_id=shard_id,
            num_shards=num_shards,
            elapsed_s=elapsed_s,
            timing_backend=timing_backend,
        )

        should_write_files = (not dist_active) or (dist_rank == 0)
        if should_write_files:
            os.makedirs(os.path.dirname(os.path.abspath(output_json_path)), exist_ok=True)
            with open(output_json_path, "w", encoding="utf-8") as f:
                json.dump(summary_payload, f, indent=2, ensure_ascii=False)
            _write_markdown_summary(summary_payload, output_md_path)
        return summary_payload
    finally:
        if auto_inited_dist and torch_mod is not None and hasattr(torch_mod, "distributed"):
            if hasattr(torch_mod.distributed, "barrier") and torch_mod.distributed.is_initialized():
                torch_mod.distributed.barrier()
            if hasattr(torch_mod.distributed, "destroy_process_group") and torch_mod.distributed.is_initialized():
                torch_mod.distributed.destroy_process_group()


def merge_shard_reports(
    shard_glob: str,
    output_json_path: str,
    output_md_path: str,
) -> Dict[str, Any]:
    """合并 3×8=24 卡分布式运行生成的分片与通信验证 JSON，输出全量 1800 用例精度与偏差归因汇总。"""
    raw_paths: List[str] = []
    for pat in shard_glob.split(","):
        pat_s = pat.strip()
        if pat_s:
            raw_paths.extend(glob.glob(pat_s))
    matched_paths = sorted(set(raw_paths))
    if not matched_paths:
        raise FileNotFoundError(f"未找到匹配分片报告文件: {shard_glob}")

    dedup_records: Dict[Tuple[str, str], Dict[str, Any]] = {}
    duplicate_keys = set()
    modes = set()
    backends = set()
    profile_id = "unknown"
    max_elapsed = 0.0

    for p in matched_paths:
        with open(p, "r", encoding="utf-8") as f:
            part = json.load(f)
        modes.add(part.get("mode", "unknown"))
        backends.add(part.get("timing_backend", "event"))
        profile_id = part.get("profile_id", profile_id)
        max_elapsed = max(max_elapsed, float(part.get("elapsed_seconds", 0.0)))
        for rec in part.get("records", []):
            key = (rec["op_id"], rec["config_id"])
            prev = dedup_records.get(key)
            if prev is not None:
                duplicate_keys.add(key)
            # Older shards may include placeholders for cases measured by another shard.
            def quality(row):
                return sum(row.get(k) is not None for k in (
                    "actual_c550_us", "actual_c550_event_us", "actual_c550_graph_us"
                ))
            if prev is None or quality(rec) > quality(prev):
                dedup_records[key] = rec

    merged_records = list(dedup_records.values())
    payload = _summarize_records_payload(
        records=merged_records,
        mode=f"{', '.join(sorted(modes))} (merged {len(matched_paths)} shards)",
        profile_id=profile_id,
        shard_id=0,
        num_shards=len(matched_paths),
        elapsed_s=round(max_elapsed, 2),
        timing_backend=", ".join(sorted(backends)),
    )

    payload["coverage"] = merge_coverage(merged_records, matched_paths, duplicate_keys)
    os.makedirs(os.path.dirname(os.path.abspath(output_json_path)), exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    _write_markdown_summary(payload, output_md_path)
    return payload


def _write_markdown_summary(payload: Dict[str, Any], md_path: str) -> None:
    lines = [
        "# 沐曦 C550 90算子 × 20配置 = 1800 用例建模寻优与双口径验证汇总报告",
        "",
        f"- **运行模式**: `{payload['mode']}` (计时后端: `{payload.get('timing_backend', 'event')}`)",
        f"- **校准档案**: `{payload['profile_id']}`",
        f"- **评估总用例数**: `{payload['total_cases_evaluated']}`" + (f" (耗时 `{payload['elapsed_seconds']}s`)" if payload.get("elapsed_seconds") is not None else ""),
        f"- **全集平均定制融合提速潜力**: `{payload.get('avg_fusion_headroom_x', 1.0)}x` (`未融合逐阶段预测 / S0+S1 最优融合预测`)",
    ]
    if "coverage" in payload:
        c = payload["coverage"]
        count = c["timed_by_backend"]
        lines.extend([
            "",
            f"目录覆盖 {c['received_configs']} / {c['expected_configs']}，缺失 {len(c['missing_configs'])}，"
            f"有记录但无计时 {len(c['records_without_measurements'])}。",
            f"Event 计时 {count.get('event', 0)} 项，Graph 计时 {count.get('graph', 0)} 项，两者均有 {count.get('both', 0)} 项。",
            "",
            "| 实际执行路径 | 主计时口径 | 配置数 | 未融合参考 MAPE | MdAPE |",
            "| --- | --- | ---: | ---: | ---: |",
        ])
        for g in c["reference_error_breakdown"]:
            lines.append(f"| {g['target']} | {g['backend']} | {g['n']} | {g['mape_pct']}% | {g['mdape_pct']}% |")
        lines.append("")
    if payload["measured_count"] > 0:
        lines.append(
            f"- **真机实测对齐数**: `{payload['measured_count']}` | "
            f"**未融合物理口径 MAPE**: `{payload['measured_unfused_ref_mape_pct']}%` "
            f"(MdAPE `{payload['measured_unfused_ref_mdape_pct']}%`, Spearman `{payload.get('measured_unfused_ref_spearman_rho')}`) | "
            f"**相对融合极值差值率**: `{payload['measured_mape_pct']}%` | "
            f"**物理下界不穿底通过率**: `{payload.get('non_penetration_pass_rate_pct')}%`"
        )
    lines.extend([
        "",
        "## 一、3大领域 × 3档难度 (9 宫格 × 200 用例) 预测分布矩阵",
        "",
        "| 领域与难度单元 | 用例数 | 最优融合耗时区间 (µs) | 平均融合空间 | 主导瓶颈分布 (Top-3) |",
        "| :--- | ---: | :---: | :---: | :--- |",
    ])
    for cell_key in sorted(payload["cell_summary"].keys()):
        st = payload["cell_summary"][cell_key]
        top_bn = sorted(st["bottlenecks"].items(), key=lambda x: x[1], reverse=True)[:3]
        bn_str = ", ".join(f"`{k}`:{v}" for k, v in top_bn)
        lines.append(
            f"| `{cell_key}` | {st['count']} | `{st['min_us']} ~ {st['max_us']}` | "
            f"`{st['avg_fusion_headroom_x']}x` | {bn_str} |"
        )

    if payload.get("worst_measured_cases"):
        lines.extend([
            "",
            "## 二、真机未融合物理口径偏差最大 Top-20 诊断表（供 mcprof 返工对齐）",
            "",
            "| 算子 ID | 配置 ID | 最优融合预测 (µs) | 未融合参考预测 (µs) | 真机实测 (µs) | 参考口径 APE (%) | 执行标签 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
        ])
        for w in payload["worst_measured_cases"]:
            lines.append(
                f"| `{w['op_id']}` | `{w['config_id']}` | {w['predicted_optimal_us']:.2f} | "
                f"{w['predicted_unfused_ref_us']:.2f} | {w['actual_c550_us']:.2f} | "
                f"**{w['unfused_ref_ape_pct']:.2f}%** | `{w.get('reference_dispatch_tag', '')}` |"
            )

    lines.extend([
        "",
        "## 三、90 算子代表配置双口径预测与锁定最优策略 $\\hat{\\sigma}$ 抽样明细"
        if payload.get("worst_measured_cases")
        else "## 二、90 算子代表配置双口径预测与锁定最优策略 $\\hat{\\sigma}$ 抽样明细",
        "",
        "| 算子 ID | 配置 ID | 最优融合 (µs) | 未融合参考 (µs) | 融合潜力 | 主导瓶颈 | 活跃 Regs / SMEM | 锁定最优策略 $\\hat{\\sigma}$ |",
        "| :--- | :--- | ---: | ---: | :---: | :--- | :---: | :--- |",
    ])
    step = max(1, len(payload["records"]) // 90) if len(payload["records"]) >= 90 else 1
    for idx in range(0, len(payload["records"]), step):
        r = payload["records"][idx]
        lines.append(
            f"| `{r['op_id']}` | `{r['config_id']}` | **{r['predicted_optimal_us']:.2f}** | "
            f"`{r['predicted_unfused_ref_us']:.2f}` | `{r['fusion_headroom_x']}x` | "
            f"`{r['primary_bottleneck']}` | `{r['live_regs']}R / {r['smem_bytes']}B` | `{r['optimal_strategy']}` |"
        )

    os.makedirs(os.path.dirname(os.path.abspath(md_path)), exist_ok=True)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
