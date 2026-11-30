"""非侵入式 Uni3Sim <-> perf_modeler 沐曦 C550 联合仿真桥接器。

设计边界与红线约束：
1. 顶层仅导入 Python 标准库与本仓库 `perf_modeler` 模块，对 `uni3sim` 采用按需延迟导入，
   保证系统原生无第三方依赖的 `python3` 可 100% 通过全部单元测试；
2. 对 `uni3sim/` 源码与配置目录保持严格只读、零字节改动、零 `.pyc` 写入；
3. 预测全过程严格零窥探（绝不读取任何实测耗时或数据集真值文件），完全依赖
   `profiles/c550_measured_profile.json` 的 C550 1371 MHz 计算/存储微架构参数与同机多卡 MCCL 标定表。
"""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
import hashlib
from math import ceil, prod
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..core.comm_overlap_model import calibrated_mccl_protocol, estimate_comm_stage_us, mccl_protocol_from_symbol
from ..schemas.kernel_schema import StageNode, StageOpCounts
from ..schemas.types import AxisRole, DType, StageKind, StorageSpace
from .qwen_inference_model import (
    QwenInferenceModel,
    _DTYPES,
    _access,
    _axis,
    _relax_single_stage_dag,
    _spec,
    _tensor,
)


DEFAULT_UNI3SIM_ROOT = Path(__file__).resolve().parents[2] / "uni3sim"
DEFAULT_PROFILE_PATH = (
    Path(__file__).resolve().parents[2] / "profiles/c550_measured_profile.json"
)
EXPECTED_C550_PROFILE_SHA256 = (
    "94d67b3324fbc2ffde0f4e75227f88d376294b42d95bd55b3760c8da3f430dc5"
)

# C550 实测核心频率 (1371 MHz) 与 Uni3Sim 原生 metax_c500 (1125 MHz) 核心频率折算系数
C500_SM_CLOCK_HZ = 1_125_000_000
C550_SM_CLOCK_HZ = 1_371_000_000
NAIVE_CLOCK_SCALE_C500_TO_C550 = float(C500_SM_CLOCK_HZ) / float(C550_SM_CLOCK_HZ)

# 面向 Qwen3-32B TP2 Kineto 逐算子核对的 11 个标准算子族标识
OPERATOR_FAMILY_ORDER: Tuple[str, ...] = (
    "00_embedding_and_tp2_ar",
    "01_input_rmsnorm",
    "02_qkv_gemm",
    "03_qk_rmsnorm_rope_kv_cache",
    "04_flash_attention",
    "05_o_proj_gemm",
    "06_tp2_allreduce_attn",
    "07_post_attn_residual_rmsnorm",
    "08_gate_up_gemm",
    "09_swiglu",
    "10_down_gemm",
    "11_tp2_allreduce_mlp",
    "12_final_norm_lm_head_allgather_sampler",
)

DEFAULT_QWEN3_32B_CAPTURE_SIZES: Tuple[int, ...] = (
    1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96,
    104, 112, 120, 128, 136, 144, 152, 160, 168, 176, 184, 192,
    200, 208, 216, 224, 232, 240, 248, 256, 272, 288, 304, 320,
    336, 352, 368, 384, 400, 416, 432, 448, 464, 480, 496, 512,
)


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_uni3sim_importable(uni3sim_root: Optional[Path] = None) -> bool:
    """检查当前 Python 解释器是否具备导入 uni3sim 及其运行依赖 (yaml/numpy/zstandard) 的条件。"""
    root = Path(uni3sim_root or DEFAULT_UNI3SIM_ROOT)
    if not (root / "src/serving/simulation.py").is_file():
        return False
    prev_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    inserted = False
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
        inserted = True
    try:
        import yaml  # noqa: F401
        import numpy  # noqa: F401
        import zstandard  # noqa: F401
        import src.serving.simulation  # noqa: F401
        return True
    except Exception:
        if inserted and str(root) in sys.path:
            sys.path.remove(str(root))
        sys.dont_write_bytecode = prev_dont_write
        return False


def _activate_uni3sim_path(uni3sim_root: Optional[Path] = None) -> Path:
    root = Path(uni3sim_root or DEFAULT_UNI3SIM_ROOT)
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


# ---------------------------------------------------------------------------
# 算子级预测遥测数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BridgedCallRecord:
    """单次 KernelPlan 调用在 perf_modeler C550 白盒模型下的耗时与次优诊断记录。"""

    call_id: str
    rank: Optional[int]
    kind: str
    variant: str
    family: str
    op_label: str
    shape_summary: str
    t_curr_us: float
    t_opt_us: float
    suboptimality_x: float
    optimal_strategy: str
    pathway: str
    absorbed_into_fused: bool = False


@dataclass
class StepBridgeTrace:
    """单个调度步下 KernelPlan 的全量桥接预测快照。"""

    execution_flavor: str
    total_calls: int
    rank0_and_comm_records: List[BridgedCallRecord] = field(default_factory=list)


# ---------------------------------------------------------------------------
# KernelCall 语义分类与张量签名构造
# ---------------------------------------------------------------------------

_LAYER_RE = re.compile(r":layer-(\d+):(.+)$")


def classify_uni3sim_call_family(call_id: str, kind_str: str, variant_str: str) -> Tuple[str, Optional[int], str]:
    """返回 (11类标准算子族名, 层号或None, 简短标签)。"""
    m_layer = _LAYER_RE.search(call_id)
    if m_layer:
        layer_idx = int(m_layer.group(1))
        tail = m_layer.group(2)
        if tail.startswith("input-norm"):
            return "01_input_rmsnorm", layer_idx, tail
        if tail.startswith("qkv"):
            return "02_qkv_gemm", layer_idx, tail
        if tail.startswith(("k-norm", "q-norm", "rotary", "attention:kv-update")):
            return "03_qk_rmsnorm_rope_kv_cache", layer_idx, tail
        if tail.startswith("attention"):
            return "04_flash_attention", layer_idx, tail
        if tail == "o-proj:all-reduce":
            return "06_tp2_allreduce_attn", layer_idx, tail
        if tail.startswith("o-proj"):
            return "05_o_proj_gemm", layer_idx, tail
        if tail.startswith("post-attn-norm"):
            return "07_post_attn_residual_rmsnorm", layer_idx, tail
        if tail.startswith("gate-up"):
            return "08_gate_up_gemm", layer_idx, tail
        if tail.startswith("silu-mul") or variant_str.lower() == "moe_act_and_mul":
            return "09_swiglu", layer_idx, tail
        if tail in ("down:all-reduce", "all-reduce") or tail.endswith(":all-reduce"):
            return "11_tp2_allreduce_mlp", layer_idx, tail
        if tail.startswith("down") or variant_str.lower() in ("w2", "moe_sum"):
            return "10_down_gemm", layer_idx, tail
        if tail.startswith(("router", "route", "experts", "moe")) or kind_str.upper() == "FUSED_MOE":
            return "08_gate_up_gemm", layer_idx, tail
    if "embedding" in call_id:
        tag = call_id.split("embedding")[-1].lstrip(":") or "embedding"
        return "00_embedding_and_tp2_ar", None, f"embedding:{tag}"
    for tail_key in ("final-norm", "logits-boundary-gather", "lm-head", "target-sampler"):
        if tail_key in call_id:
            idx = call_id.find(tail_key)
            return "12_final_norm_lm_head_allgather_sampler", None, call_id[idx:]
    return "12_final_norm_lm_head_allgather_sampler", None, f"{kind_str}/{variant_str}"


def _aten_dtype_str(uni_dtype: Optional[str]) -> str:
    mapping = {
        "bf16": "c10::BFloat16",
        "fp16": "c10::Half",
        "fp32": "float",
        "float32": "float",
        "fp64": "double",
        "int64": "long int",
        "int32": "int",
        "uint8": "unsigned char",
        "bool": "bool",
    }
    return mapping.get((uni_dtype or "bf16").lower(), "c10::BFloat16")


def _row_strides(shape: Sequence[int]) -> List[int]:
    if not shape:
        return []
    out = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        out[i] = acc
        acc *= max(1, int(shape[i]))
    return out


def _kind_str(ks: Any) -> str:
    k = getattr(ks, "kind", "")
    return str(k.value if hasattr(k, "value") else k).upper()


def _physical_shape(ks: Any) -> Dict[str, Any]:
    """解析 CUDAGraph (`FULL` / `PIECEWISE`) 下的真实物理派发形状 (`model_input_shape`)。"""
    attrs = getattr(ks, "attributes", None) or {}
    mode = str(attrs.get("graph_runtime_mode", "NONE") or "NONE").upper()
    m_shp = attrs.get("model_input_shape")
    if mode in ("FULL", "PIECEWISE") and isinstance(m_shp, dict) and m_shp:
        return dict(m_shp)
    return dict(getattr(ks, "shape", None) or {})


_GENERIC_ANALYTICAL_ALGOS = frozenset(
    {
        "",
        "rmsnorm",
        "add_rmsnorm",
        "rotary",
        "rope",
        "silu",
        "activation",
        "kv_cache",
        "kvcache",
        "elementwise",
        "gather",
    }
)


def _has_source_bound_launch(launch: Any) -> bool:
    """判别 `LaunchConfig` 是否绑定了真实 C500/C550 源码派发几何（而非通用 `analytical_launch` 占位网格）。"""
    if launch is None:
        return False
    alg = str(getattr(launch, "algorithm", "") or "").strip().lower()
    if alg in _GENERIC_ANALYTICAL_ALGOS or "analytical" in alg:
        return False
    return True


class Uni3SimC550Predictor:
    """将 Uni3Sim 生成的 KernelPlan 映射至 perf_modeler C550 白盒物理模型。

    支持三种执行形态：
    - `compiled_cudagraph`：`vLLM-metax` 默认态（TorchInductor Triton 算子融合 +
      `FULL_AND_PIECEWISE` CUDAGraph 桶对齐 + Decode Split-KV + `_compute_slot_mapping_kernel`）；
    - `eager_unfused`：严格对齐 `Uni3Sim` `--enforce-eager` 未融合 C++ 算子图；
    - `graph_unfused`：未融合 C++ 算子图 + `FULL_AND_PIECEWISE` CUDAGraph（用于解耦
      CUDAGraph 与 TorchInductor 融合各自的独立收益）。
    """

    def __init__(
        self,
        profile_path: Optional[Path] = None,
        *,
        qwen_model: Optional[QwenInferenceModel] = None,
        execution_flavor: str = "compiled_cudagraph",
        model_hidden_size: int = 5120,
        model_intermediate_size: int = 12800,
        model_num_q_heads_per_rank: int = 32,
        model_num_kv_heads_per_rank: int = 4,
        model_head_dim: int = 128,
        model_compute_dtype: Optional[str] = None,
        model_vocab_size: int = 151936,
        model_vocab_shard_size: Optional[int] = None,
        tp_size: int = 2,
        ep_size: int = 1,
        has_qk_norm: bool = True,
        max_position_embeddings: int = 40960,
        max_num_batched_tokens: int = 8192,
        capture_sizes: Tuple[int, ...] = DEFAULT_QWEN3_32B_CAPTURE_SIZES,
        simulate_cudagraph_padding_when_unannotated: bool = False,
        record_step_traces: bool = True,
    ) -> None:
        if execution_flavor not in ("compiled_cudagraph", "eager_unfused", "graph_unfused"):
            raise ValueError(f"Unsupported execution_flavor: {execution_flavor!r}")
        self.profile_path = Path(profile_path or DEFAULT_PROFILE_PATH)
        self.qwen_model = qwen_model if qwen_model is not None else QwenInferenceModel(str(self.profile_path))
        self.profile = self.qwen_model.profile
        self.execution_flavor = execution_flavor
        self.model_hidden_size = int(model_hidden_size)
        self.model_intermediate_size = int(model_intermediate_size)
        self.model_num_q_heads = int(model_num_q_heads_per_rank)
        self.model_num_kv_heads = int(model_num_kv_heads_per_rank)
        self.model_head_dim = int(model_head_dim)
        self.model_compute_dtype = model_compute_dtype
        self.tp_size = max(1, int(tp_size))
        self.ep_size = max(1, int(ep_size))
        self.model_vocab_size = max(1, int(model_vocab_size))
        self.model_vocab_shard_size = (
            max(1, int(model_vocab_shard_size))
            if model_vocab_shard_size is not None
            else max(1, self.model_vocab_size // self.tp_size)
        )
        self.has_qk_norm = bool(has_qk_norm)
        self.max_position_embeddings = max(2048, int(max_position_embeddings))
        self.max_num_batched_tokens = int(max_num_batched_tokens)
        self.capture_sizes = tuple(int(c) for c in capture_sizes)
        self.simulate_cudagraph_padding_when_unannotated = bool(simulate_cudagraph_padding_when_unannotated)
        self.record_step_traces = bool(record_step_traces)
        self.step_traces: List[StepBridgeTrace] = []
        self._single_call_cache: Dict[str, Tuple[float, float, str, str, str]] = {}

    def _base_ctx(self) -> Dict[str, Any]:
        return {
            "model_hidden_size": self.model_hidden_size,
            "model_intermediate_size": self.model_intermediate_size,
            "model_num_q_heads": self.model_num_q_heads,
            "model_num_kv_heads": self.model_num_kv_heads,
            "model_head_dim": self.model_head_dim,
            "max_num_tokens": self.max_num_batched_tokens,
        }

    def _predict_qwen_cached(
        self,
        sig: Dict[str, Any],
        activities: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        full_sig = {**self._base_ctx(), **sig}
        res = self.qwen_model.predict(full_sig, activities=activities)
        if res.get("status") != "modeled" or res.get("device_body_us") is None:
            raise RuntimeError(
                f"perf_modeler failed to map bridged signature {sig.get('op')!r}: {res.get('reason')}"
            )
        return res

    def _eval_direct_spec(
        self,
        sp: Any,
        *,
        opt_sp: Optional[Any] = None,
    ) -> Tuple[float, float, str]:
        """直接调用 QwenInferenceModel 的白盒物理代价引擎评估单阶段 KernelSpec 的核体耗时与硬件最优下界。"""
        dur_obs, _brks, launch_obs, desc_obs = self.qwen_model._eval_observed_single_spec(sp)
        body_curr = round(max(0.1, float(dur_obs - launch_obs)), 3)
        target_opt = _relax_single_stage_dag(opt_sp if opt_sp is not None else sp)
        cand_opt = self.qwen_model._eval_optimal_single_spec(target_opt)
        if cand_opt is not None:
            dur_opt, launch_opt, strat_opt = cand_opt
            body_opt = round(min(body_curr, max(0.1, float(dur_opt - launch_opt))), 3)
            opt_summary = strat_opt if body_opt < body_curr - 1e-6 else desc_obs
            return body_curr, body_opt, opt_summary
        return body_curr, body_curr, desc_obs

    # ------------------------------------------------------------------
    # 单类算子映射实现
    # ------------------------------------------------------------------

    def score_communication(
        self,
        ks: Any,
        *,
        execution_scope: Optional[str] = None,
        protocol: str = "auto",
    ) -> Tuple[float, float, str, str, str]:
        """评估 TP=2 同机双卡 MCCL AllReduce / AllGather（支持独立事件口径与设备端纯核口径双分离）。

        注意字节语义与计时口径对齐：
        - `c550_measured_profile.json` 的 `allgather_2gpu` 按 nccl-tests/mccl-tests 规范以
          聚合总输出字节 `S = W * per_rank_bytes` 建表；
        - `Uni3Sim` 的 `PhysicalTransferConfig` 将 `all_gather` 记为 `bytes_semantics='per_rank_input'`
          （如 B=1 LM Head 为 `75,968 * 2 = 151,936 B`），故需乘 `world_size=2` 转为 `303,872 B`；
        - `all_reduce` 的 `per_rank_input` 即完整归约缓冲区字节数（如 `[M, 5120]` BF16 为 `M * 10,240 B`），无需倍乘；
        - 当处于 `predict_plan` 活跃服务步或 CUDAGraph (`FULL`/`PIECEWISE`) 节点内时，`Uni3Sim` 上层
          `HostLaunchProfile` 已单独计入 `device_launch_gaps`，通信算子本身无独立双进程 `macaEvent`
          同步包络，按 `execution_scope="device_kernel"` 评估纯设备核耗时。
        """
        xfer = ks.transfer
        op_raw = str(getattr(xfer, "operation", "all_reduce") or "all_reduce").lower()
        prim = op_raw.replace("_", "")
        participants = tuple(getattr(xfer, "participants", ()) or (0, 1))
        world_size = max(2, len(participants))
        raw_bytes = int(getattr(xfer, "bytes", 0) or 0)
        semantics = str(getattr(xfer, "bytes_semantics", "per_rank_input") or "per_rank_input")
        if prim == "allgather" and semantics == "per_rank_input":
            payload_bytes = float(raw_bytes * world_size)
        else:
            payload_bytes = float(raw_bytes)

        attrs = dict(getattr(ks, "attributes", None) or {})
        if execution_scope is not None:
            eff_scope = execution_scope
        elif str(attrs.get("execution_scope", "")).lower() in ("device_kernel", "standalone_event"):
            eff_scope = str(attrs["execution_scope"]).lower()
        elif str(attrs.get("graph_runtime_mode", "")).upper() in ("FULL", "PIECEWISE"):
            eff_scope = "device_kernel"
        else:
            eff_scope = "standalone_event"

        alg_lo = str(getattr(xfer, "algorithm", "") or "").lower()
        eff_proto = mccl_protocol_from_symbol(alg_lo, protocol)
        analytical_ring = (eff_proto == "auto" and alg_lo == "ring"
                           and getattr(xfer, "backend", None) == "analytical_roofline_v1"
                           and getattr(xfer, "implementation", None) is None
                           and getattr(xfer, "link", None) == "metaxlink" and eff_scope == "device_kernel")
        if analytical_ring:
            per_rank_bytes = payload_bytes / world_size if prim == "allgather" else payload_bytes
            dtype = getattr(ks, "dtype", None) or self.model_compute_dtype or ""
            eff_proto = calibrated_mccl_protocol(
                self.profile, op_raw, world_size, per_rank_bytes, dtype,
                link=xfer.link, physical_topology=attrs.get("physical_topology", "fully_connected"),
                mccl_package_version=attrs.get("mccl_package_version"),
                reduction=getattr(xfer, "reduction", None) or "sum",
            )

        st_node = StageNode(
            stage_id="mccl_collective",
            name=f"mccl_{op_raw}_tp{world_size}",
            kind=StageKind.COLLECTIVE_COMM,
            active_axes=(),
            comm_primitive=prim,
            comm_world_size=world_size,
            comm_Payload_bytes=payload_bytes,
        )
        curr_us = max(
            0.5,
            float(
                estimate_comm_stage_us(
                    st_node,
                    payload_bytes,
                    self.profile,
                    execution_scope=eff_scope,
                    protocol=eff_proto,
                )
            ),
        )

        # 对 <=256 KiB 小包 AllReduce，在一致计时口径下评估 MetaXLink P2P 单跳直读规约下界
        ic = self.profile.interconnect
        current_strategy = f"mccl_{eff_proto}_{op_raw}"
        if prim == "allreduce" and world_size in (2, 4) and payload_bytes <= 262144.0:
            if eff_scope == "device_kernel":
                oneshot_base = (
                    (ic.p2p_min_latency_us - self.profile.quota.standalone_event_envelope_us)
                    + 0.5 * self.profile.quota.launch_overhead_graph_us
                )
            else:
                oneshot_base = ic.p2p_min_latency_us
            peer_reads = float(world_size - 1)
            lat_mult = 1.0 if world_size == 2 else 1.35
            oneshot_us = oneshot_base * lat_mult + (peer_reads * payload_bytes / (max(1.0, ic.p2p_uni_bw_gbs) * 1e9)) * 1e6
            opt_us = min(curr_us, max(1.0, oneshot_us))
            opt_strat = (
                "custom_p2p_oneshot_allreduce(MetaXLink_direct_read_reduce)"
                if opt_us < curr_us - 0.05
                else current_strategy
            )
        else:
            opt_us = curr_us
            opt_strat = current_strategy

        shape_desc = (f"{op_raw}(tp={world_size}, raw_B={raw_bytes}, eff_B={int(payload_bytes)}, "
                      f"scope={eff_scope}, protocol={eff_proto})")
        # The analytical planner supplies a logical ring for every MetaXLink group.
        # Keep that configured estimate and expose the direct implementation separately.
        if analytical_ring and eff_proto == "fc_ll":
            shape_desc += " · FC_LL inferred from independent aligned MCCL dispatch probes"
        elif analytical_ring and world_size <= ic.ranks_per_node and prim in {"allreduce", "allgather"}:
            direct_us = estimate_comm_stage_us(st_node, payload_bytes, self.profile,
                                               execution_scope=eff_scope, protocol="fc_ll")
            shape_desc += f" · unresolved MCCL dispatch · configured ring estimate {curr_us:.3f} us · if MCCL dispatches FC_LL {direct_us:.3f} us"
        return round(curr_us, 3), round(opt_us, 3), opt_strat, f"MCCL {op_raw} (MetaXLink)", shape_desc

    def score_memcpy(self, ks: Any) -> Tuple[float, float, str, str, str]:
        xfer = ks.transfer
        raw_dir = str(getattr(xfer, "direction", "d2d") or "d2d").lower()
        alg = str(getattr(xfer, "algorithm", "dma") or "dma").lower()
        n_bytes = max(4, int(getattr(xfer, "bytes", 4) or 4))
        if raw_dir in ("d2d", "dtod", "device_to_device"):
            tag = "DtoD"
        elif raw_dir in ("h2d", "htod", "host_to_device"):
            tag = "HtoD (Pageable)" if "pageable" in alg else "HtoD (Pinned)"
        else:
            tag = "DtoH (Pageable)" if "pageable" in alg else "DtoH (Pinned)"

        res = self._predict_qwen_cached(
            {"op": "[device memcpy]", "input_dims": [], "input_types": [], "input_strides": [], "concrete_inputs": []},
            [{"kind": "gpu_memcpy", "name": f"Memcpy {tag}", "bytes": n_bytes}],
        )
        curr_us = float(res["device_body_us"])
        # 对 native_d2d_flash_attention_copy，若 FlashAttention 直接写入预分配 out 张量即可省去整次 D2D 搬运，
        # 单算子纯拷贝本身最优为 HBM 1R1W 峰值底噪，整步优化建议在 pathway 中标注消除冗余拷贝
        opt_us = float(res["optimal_body_us"])
        strat = str(res["optimal_strategy"])
        if "flash_attention_copy" in alg:
            pathway = "FlashAttention redundant D2D output copy"
        else:
            pathway = str(res["pathway"])
        return curr_us, opt_us, strat, pathway, f"{raw_dir}({n_bytes} B)"

    def score_gemm_or_splitk_pair(
        self,
        gemm_ks: Any,
        reduce_ks: Optional[Any] = None,
    ) -> Tuple[Tuple[float, float, str, str, str], Optional[Tuple[float, float, str, str, str]]]:
        shp = _physical_shape(gemm_ks)
        log_shp = dict(getattr(gemm_ks, "shape", None) or shp)
        b = int(shp.get("b", 1))
        m = int(shp["m"])
        m_log = int(log_shp.get("m", m))
        n = int(shp["n"])
        k = int(shp["k"])
        dt_str = _aten_dtype_str(getattr(gemm_ks, "dtype", "bf16"))
        variant = str(getattr(gemm_ks, "variant", "gemm") or "gemm").lower()
        launch = getattr(gemm_ks, "launch", None)
        grid = list(getattr(launch, "grid", None) or [max(1, ceil(n / 64)), 1, 1])
        while len(grid) < 3:
            grid.append(1)
        block = list(getattr(launch, "block", None) or [256, 1, 1])
        tiling = getattr(launch, "tiling", None) if launch is not None else None
        tile_shape = dict(getattr(tiling, "tile_shape", None) or {}) if tiling is not None else {}
        split_k = int(getattr(tiling, "split_k", None) or (grid[2] if len(grid) >= 3 and int(grid[2]) > 1 and b == 1 else 1))

        if b > 1:
            op_name = "aten::bmm"
            in_dims = [[b, m, k], [b, k, n]]
            in_strides = [[m * k, k, 1], [n * k, 1, k]]
        else:
            op_name = "aten::mm"
            in_dims = [[m, k], [k, n]]
            in_strides = [[k, 1], [1, k]]
        sig = {
            "op": op_name,
            "input_dims": in_dims,
            "input_types": [dt_str, dt_str],
            "input_strides": in_strides,
            "concrete_inputs": ["", ""],
        }
        m_tag = f"{m}" if m == m_log else f"{m_log}->pad{m}"

        is_analytical_gemm = (launch is None) or ("analytical" in str(getattr(launch, "algorithm", "") or "").lower())
        exec_var = str(getattr(launch, "execution_variant", "") or "").lower()
        is_gemv = (variant == "gemv") or (exec_var == "gemv") or (b == 1 and m == 1 and not tile_shape and split_k == 1)
        if is_gemv:
            if is_analytical_gemm:
                cu_cnt = max(1, int(self.profile.quota.cu_count))
                block = [64, 1, 1]
                grid = [max(cu_cnt, ceil(n / 2)), 1, 1]
            tot_blks = max(1, prod(grid))
            n_per_blk = max(1, ceil(n / tot_blks))
            thr = max(64, prod(block))
            sym = f"gemvt_wave_kernel<{thr}, {n_per_blk}, 8>"
            routes = [{"kind": "kernel", "name": sym, "grid": grid, "block": block}]
            res = self._predict_qwen_cached(sig, routes)
            shape_desc = f"[{m_tag}, {k}] x [{k}, {n}] (GEMV)"
            return (
                float(res["device_body_us"]),
                float(res["optimal_body_us"]),
                str(res["optimal_strategy"]),
                str(res["pathway"]),
                shape_desc,
            ), None

        if is_analytical_gemm:
            cu_cnt = max(1, int(self.profile.quota.cu_count))
            if m >= 2048 and n >= 16384:
                tm, tn, tk = 256, 256, 64
                block = [512, 1, 1]
                split_k = 1
            elif m <= 16:
                tm, tn, tk = 16, min(max(32, n), 64), 128
                block = [256, 1, 1]
            elif m <= 64:
                tm, tn, tk = 64, min(max(32, n), 64), 128
                block = [256, 1, 1]
            elif m <= 256:
                tm, tn, tk = 128, min(max(64, n), 128), 64
                block = [256, 1, 1]
            else:
                tm, tn, tk = 128, min(max(64, n), 256), 64
                block = [512, 1, 1]
            gm = max(1, ceil(m / tm))
            gn = max(1, ceil(n / tn))
            base_tiles = b * gm * gn
            if b == 1 and m <= 64 and base_tiles < cu_cnt * 2 and k >= tk * 4:
                split_k = min(8, k // (tk * 2), max(1, int(round((cu_cnt * 2.0) / float(base_tiles)))))
            else:
                split_k = 1
            grid = [gm, gn, split_k]
        else:
            tm = int(tile_shape.get("m", min(max(16, m), 128)))
            tn = int(tile_shape.get("n", min(max(64, n), 128)))
            tk = int(tile_shape.get("k", 64))
        p_depth = getattr(tiling, "pipeline_depth", None) if tiling is not None else None
        stg_suffix = f"{int(p_depth)}stage_" if p_depth is not None else ""
        sym = f"Cijk_Alik_Bljk_BBS_BH_gemm_tn_{tn}x{tm}x{tk}_{stg_suffix}"

        if split_k > 1:
            grid_sk = [int(grid[0]), int(grid[1]), split_k]
            r_launch = getattr(reduce_ks, "launch", None) if reduce_ks is not None else None
            r_grid = list(getattr(r_launch, "grid", None) or [max(1, ceil((m * n) / 512)), 1, 1])
            r_block = list(getattr(r_launch, "block", None) or [512, 1, 1])
            routes = [
                {"kind": "kernel", "name": sym, "grid": grid_sk, "block": block},
                {"kind": "kernel", "name": "DevDstElementwiseAdd", "grid": r_grid, "block": r_block},
            ]
            res_pair = self._predict_qwen_cached(sig, routes)
            tot_curr = float(res_pair["device_body_us"])
            tot_opt = float(res_pair["optimal_body_us"])

            # 单独评估 :1 gemm_reduce 归约核，使 :0 + :1 总耗时严格守恒等于 tot_curr，绝不重复计费
            red_shp = _physical_shape(reduce_ks) if reduce_ks is not None else {}
            red_elems = int(red_shp.get("elements", red_shp.get("element_count", m * n)))
            red_sig = {
                "op": "aten::sum.dim_IntList",
                "input_dims": [[split_k, red_elems]],
                "input_types": [dt_str],
                "input_strides": [[red_elems, 1]],
                "concrete_inputs": ["", "[0]", "False", ""],
            }
            res_red = self._predict_qwen_cached(
                red_sig,
                [{"kind": "kernel", "name": "vectorized_elementwise_kernel", "grid": r_grid, "block": r_block}],
            )
            red_curr = min(max(0.5, float(res_red["device_body_us"])), max(0.5, tot_curr * 0.35))
            gemm0_curr = round(max(0.5, tot_curr - red_curr), 3)
            red_curr = round(tot_curr - gemm0_curr, 3)

            opt_ratio = tot_opt / max(0.1, tot_curr)
            gemm0_opt = round(max(0.5, gemm0_curr * opt_ratio), 3)
            red_opt = round(max(0.2, tot_opt - gemm0_opt), 3)

            shape_desc = f"[{m_tag}, {k}] x [{k}, {n}] (SplitK={split_k}, tile={tm}x{tn}x{tk})"
            if reduce_ks is None:
                if is_analytical_gemm:
                    return (
                        (round(tot_curr, 3), round(tot_opt, 3), str(res_pair["optimal_strategy"]), "mcBLAS Split-K GEMM + merge", shape_desc),
                        None,
                    )
                return (
                    (gemm0_curr, gemm0_opt, str(res_pair["optimal_strategy"]), "mcBLAS Split-K GEMM main", shape_desc),
                    None,
                )
            red_desc = f"gemm_reduce(split_k={split_k}, elems={red_elems})"
            return (
                (gemm0_curr, gemm0_opt, str(res_pair["optimal_strategy"]), "mcBLAS Split-K GEMM main", shape_desc),
                (red_curr, red_opt, str(res_pair["optimal_strategy"]), "mcBLAS Split-K partial-sum merge", red_desc),
            )

        routes_single = [{"kind": "kernel", "name": sym, "grid": [int(grid[0]), int(grid[1]), 1], "block": block}]
        res_s = self._predict_qwen_cached(sig, routes_single)
        shape_desc = f"[{m_tag}, {k}] x [{k}, {n}] (tile={tm}x{tn}x{tk})"
        return (
            float(res_s["device_body_us"]),
            float(res_s["optimal_body_us"]),
            str(res_s["optimal_strategy"]),
            str(res_s["pathway"]),
            shape_desc,
        ), None

    def score_flash_attn(
        self,
        main_ks: Any,
        combine_ks: Optional[Any] = None,
        *,
        force_decode_splitkv: bool = False,
    ) -> Tuple[Tuple[float, float, str, str, str], Optional[Tuple[float, float, str, str, str]]]:
        shp = _physical_shape(main_ks)
        attrs = dict(getattr(main_ks, "attributes", None) or {})
        h_q = int(shp["num_query_heads"])
        h_kv = int(shp["num_kv_heads"])
        d_head = int(shp["head_dim"])
        variant = str(getattr(main_ks, "variant", "prefill") or "prefill").lower()
        dt_str = _aten_dtype_str(getattr(main_ks, "dtype", "bf16"))

        # CUDAGraph FULL 模式下优先读取物理桶张量长度 (含尾部 kv_len=1 哑槽)，同时完整保留有效 KV 页数
        q_lens = [int(x) for x in (attrs.get("model_input_q_lens") or attrs.get("q_lens") or (shp.get("q_len", 1),))]
        kv_lens = [int(x) for x in (attrs.get("model_input_kv_lens") or attrs.get("kv_lens") or (shp.get("kv_len", 1),))]
        logical_q = [int(x) for x in (attrs.get("q_lens") or q_lens)]
        logical_kv = [int(x) for x in (attrs.get("kv_lens") or kv_lens)]

        launch = getattr(main_ks, "launch", None)
        alg = str(getattr(launch, "algorithm", "") or "").lower()
        is_analytical_fa = (launch is None) or ("analytical" in alg)
        grid = list(getattr(launch, "grid", None) or [h_q, 1, 1])
        while len(grid) < 3:
            grid.append(1)
        block = list(getattr(launch, "block", None) or [256, 1, 1])
        tiling = getattr(launch, "tiling", None) if launch is not None else None
        t_shp = dict(getattr(tiling, "tile_shape", None) or {}) if tiling is not None else {}

        if variant == "prefill":
            bm = int(t_shp.get("q", 128 if (len(q_lens) == 1 and max(q_lens) >= 1024) else 64))
            bn = int(t_shp.get("kv", 64))
            if is_analytical_fa:
                block = [256, 1, 1]
                grid = [max(1, ceil(max(q_lens) / max(1, bm))), h_q, max(1, len(q_lens))]
            n_warps = max(1, prod(block) // 64)
            tot_q = max(1, sum(q_lens))
            tot_kv = max(1, sum(kv_lens))
            sig = {
                "op": "FlashAttnVarlenFunc",
                "input_dims": [[tot_q, h_q, d_head], [tot_kv, h_kv, d_head], [tot_kv, h_kv, d_head]],
                "input_types": [dt_str, dt_str, dt_str],
                "input_strides": [[h_q * d_head, d_head, 1], [h_kv * d_head, d_head, 1], [h_kv * d_head, d_head, 1]],
                "concrete_inputs": [""] * 9 + ["True"],
                "vllm_q_lens": q_lens,
                "vllm_kv_lens": kv_lens,
            }
            sym = f"flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<{d_head}, {bm}, {bn}, {n_warps}>, false>"
            res = self._predict_qwen_cached(sig, [{"kind": "kernel", "name": sym, "grid": grid, "block": block}])
            desc = f"FA2_Prefill(B={len(logical_q)}, q={logical_q[0]}, kv={logical_kv[0]}, H={h_q}:{h_kv}, tile={bm}x{bn})"
            return (
                float(res["device_body_us"]),
                float(res["optimal_body_us"]),
                str(res["optimal_strategy"]),
                str(res["pathway"]),
                desc,
            ), None

        # Decode 分支：区分 Split-KV 双核 (splits > 1) 与 Eager 单核未切分 (splits == 1)
        bm_d = int(t_shp.get("q", 16))
        bn_d = int(t_shp.get("kv", 16))
        n_warps_d = max(1, prod(block) // 64)
        num_splits = int(getattr(tiling, "num_kv_splits", None) or grid[2] or 1)
        b_phys = max(1, len(q_lens))

        auto_splitkv = force_decode_splitkv or (
            is_analytical_fa and self.execution_flavor in ("compiled_cudagraph", "graph_unfused")
        )
        cu_cnt_fa = max(1, int(self.profile.quota.cu_count))
        if auto_splitkv and num_splits <= 1:
            # 当模拟 Eager 走 flash_attn_with_kvcache 或 analytical_launch 缺失源绑定分块时的自动 Split-KV 推导
            kv_panels = max(1, ceil(max(kv_lens) / max(1, bn_d)))
            work_items = b_phys * h_kv
            target_slots = cu_cnt_fa * 8
            num_splits = min(128, kv_panels, max(1, ceil((target_slots * 0.8) / max(1, work_items))))
            block = [64, 1, 1]
            n_warps_d = 1
        elif is_analytical_fa and num_splits <= 1:
            block = [64, 1, 1]
            n_warps_d = 1

        tot_q_d = max(1, sum(q_lens))
        tot_kv_d = max(1, sum(kv_lens))
        sig_d = {
            "op": "vllm::unified_attention_with_output",
            "input_dims": [[tot_q_d, h_q, d_head], [tot_kv_d, h_kv, d_head], [tot_kv_d, h_kv, d_head]],
            "input_types": [dt_str, dt_str, dt_str],
            "input_strides": [[h_q * d_head, d_head, 1], [h_kv * d_head, d_head, 1], [h_kv * d_head, d_head, 1]],
            "concrete_inputs": [""] * 9 + ["True"],
            "vllm_q_lens": q_lens,
            "vllm_kv_lens": kv_lens,
            "hw_cu_count": cu_cnt_fa,
        }
        sym_s1 = f"flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<{d_head}, {bm_d}, {bn_d}, {n_warps_d}>, false>"
        grid_s1 = [1, b_phys * h_kv, num_splits]

        if combine_ks is not None or (auto_splitkv and num_splits > 1):
            c_launch = getattr(combine_ks, "launch", None) if combine_ks is not None else None
            c_grid = list(getattr(c_launch, "grid", None) or [b_phys * max(1, h_q // 8), 1, 1])
            c_block = list(getattr(c_launch, "block", None) or [256, 1, 1])
            sym_s2 = f"flash_fwd_splitkv_combine_kernel<Flash_fwd_kernel_traits<{d_head}, {bm_d}, {bn_d}, 4>, 8>"
            routes_d = [
                {"kind": "kernel", "name": sym_s1, "grid": grid_s1, "block": block},
                {"kind": "kernel", "name": sym_s2, "grid": c_grid, "block": c_block},
            ]
            res_d = self._predict_qwen_cached(sig_d, routes_d)
            sub_b = list(res_d.get("sub_kernel_body_us") or [res_d["device_body_us"]])
            s1_curr = float(sub_b[0])
            s2_curr = float(sub_b[1]) if len(sub_b) > 1 else 0.5
            tot_curr = s1_curr + s2_curr
            tot_opt = float(res_d["optimal_body_us"])

            # 分别定位 Stage1 (SplitKV) 与 Stage2 (Combine 4-CU 瓶颈) 的各自最优下界
            c_opt_ctas = min(cu_cnt_fa, max(32, b_phys * h_q))
            res_c_opt = self._predict_qwen_cached(
                sig_d,
                [
                    {"kind": "kernel", "name": sym_s1, "grid": grid_s1, "block": block},
                    {"kind": "kernel", "name": sym_s2, "grid": [c_opt_ctas, 1, 1], "block": c_block},
                ],
            )
            sub_c_opt = list(res_c_opt.get("sub_kernel_body_us") or [s1_curr, s2_curr])
            s2_opt = min(s2_curr, float(sub_c_opt[1]) if len(sub_c_opt) > 1 else s2_curr)
            s1_opt = min(s1_curr, max(0.5, tot_opt - s2_opt))

            desc_s1 = (
                f"FA2_Decode_SplitKV(B_log={len(logical_q)}, B_pad={b_phys}, "
                f"kv={max(logical_kv)}, H={h_q}:{h_kv}, splits={num_splits})"
            )
            desc_s2 = f"FA2_Decode_Combine(ctas={c_grid[0]}, splits={num_splits}, rows={b_phys * h_q * d_head})"
            if combine_ks is None:
                return (
                    round(tot_curr, 3),
                    round(tot_opt, 3),
                    str(res_d["optimal_strategy"]),
                    "FlashAttention-2 split-KV + combine",
                    desc_s1,
                ), None
            return (
                (round(s1_curr, 3), round(s1_opt, 3), str(res_d["optimal_strategy"]), "FlashAttention-2 split-KV stage", desc_s1),
                (round(s2_curr, 3), round(s2_opt, 3), f"combine_ctas={c_opt_ctas}", "FlashAttention-2 split-KV combine", desc_s2),
            )

        # num_kv_splits == 1 且无 combine 核（Uni3Sim Eager 路径：仅 b*h_kv=4 个 CTA 串行扫全量 KV）
        res_u = self._predict_qwen_cached(
            sig_d,
            [{"kind": "kernel", "name": sym_s1, "grid": [1, b_phys * h_kv, 1], "block": block}],
        )
        desc_u = f"FA2_Decode_Unsplit(B={b_phys}, kv={max(logical_kv)}, H={h_q}:{h_kv}, splits=1, ctas={b_phys * h_kv})"
        return (
            float(res_u["device_body_us"]),
            float(res_u["optimal_body_us"]),
            str(res_u["optimal_strategy"]),
            "FlashAttention-2 unsplit 4-CTA decode",
            desc_u,
        ), None

    def score_kv_cache_write(self, ks: Any, *, is_prefill_or_mixed: bool) -> Tuple[float, float, str, str, str]:
        shp = _physical_shape(ks)
        t_tok = max(1, int(shp["seq_len"]))
        h_kv = max(1, int(shp["num_kv_heads"]))
        d_head = max(1, int(shp["head_dim"]))
        dt_str = _aten_dtype_str(getattr(ks, "dtype", "bf16"))
        qkv_st = (self.model_num_q_heads + 2 * h_kv) * d_head

        launch = getattr(ks, "launch", None)
        has_src = _has_source_bound_launch(launch)
        grid = list(launch.grid) if has_src and getattr(launch, "grid", None) else [t_tok, 1, 1]
        block = list(launch.block) if has_src and getattr(launch, "block", None) else [min(h_kv * d_head, 512), 1, 1]
        # 在 vLLM-metax 实卡栈上，Prefill 调 _C_cache_ops::reshape_and_cache_flash_kernel<uint16_t> (2B 标量模板)，
        # Decode PIECEWISE/FULL 路径调向量化 16B 拷贝；Eager 全程调 C++ reshape_and_cache_flash_kernel<uint16_t>
        use_scalar_tpl = (self.execution_flavor != "compiled_cudagraph") or is_prefill_or_mixed
        sym = (
            "vllm::reshape_and_cache_flash_kernel<uint16_t, uint16_t>"
            if use_scalar_tpl
            else "vllm::reshape_and_cache_flash_vec16"
        )
        sig = {
            "op": "vllm::reshape_and_cache_flash",
            "input_dims": [[t_tok, h_kv, d_head], [t_tok, h_kv, d_head]],
            "input_types": [dt_str, dt_str],
            "input_strides": [[qkv_st, d_head, 1], [qkv_st, d_head, 1]],
            "concrete_inputs": ["", ""],
        }
        res = self._predict_qwen_cached(sig, [{"kind": "kernel", "name": sym, "grid": grid, "block": block}])
        desc = f"paged_kv_write(tok={t_tok}, h_kv={h_kv}, d={d_head})"
        return (
            float(res["device_body_us"]),
            float(res["optimal_body_us"]),
            str(res["optimal_strategy"]),
            str(res["pathway"]),
            desc,
        )

    def _score_vllm_cpp_rmsnorm(self, ks: Any, call_id: str) -> Tuple[float, float, str, str, str]:
        """评估未融合 C++ `vllm::rms_norm_kernel`（2B 标量双趟：1R_HBM + CUB 归约屏障 + 1R_L2 重读 + 6 次 BF16 转换 + 1W_HBM）。"""
        shp = _physical_shape(ks)
        rows = max(1, int(shp["rows"]))
        hidden = max(1, int(shp["hidden"]))
        dt_str = _aten_dtype_str(getattr(ks, "dtype", "bf16"))
        dt = _DTYPES[dt_str]
        is_qk_norm = (hidden == self.model_head_dim) and (":q-norm" in call_id or ":k-norm" in call_id)
        h_cnt = (
            (self.model_num_q_heads if ":q-norm" in call_id else self.model_num_kv_heads)
            if is_qk_norm
            else 1
        )
        t_tok = max(1, rows // h_cnt)
        row_stride = (
            (self.model_num_q_heads + 2 * self.model_num_kv_heads) * self.model_head_dim
            if is_qk_norm
            else hidden
        )
        launch = getattr(ks, "launch", None)
        has_src = _has_source_bound_launch(launch)
        eff_grid = list(launch.grid) if has_src and getattr(launch, "grid", None) else [rows, 1, 1]
        eff_blk = (
            list(launch.block)
            if has_src and getattr(launch, "block", None)
            else [min(hidden, 1024 if rows < 256 else 256), 1, 1]
        )
        blocks = max(1, prod(eff_grid))

        if is_qk_norm:
            t_shape: Tuple[int, ...] = (t_tok, h_cnt, hidden)
            t_strides: Tuple[int, ...] = (row_stride, hidden, 1)
            rows_per_cta = max(1, ceil((t_tok * h_cnt) / blocks))
            t_tile = max(1, rows_per_cta // h_cnt) if rows_per_cta >= h_cnt else 1
            h_tile = h_cnt if rows_per_cta >= h_cnt else min(h_cnt, rows_per_cta)
            axes = [
                _axis("T", t_tok, t_tile),
                _axis("H", h_cnt, h_tile),
                _axis("C", hidden, hidden, AxisRole.REDUCTION),
            ]
            ax_names: Tuple[str, ...] = ("T", "H", "C")
        else:
            t_shape = (rows, hidden)
            t_strides = (hidden, 1)
            axes = [
                _axis("R", rows, max(1, ceil(rows / blocks))),
                _axis("C", hidden, min(hidden, 512), AxisRole.REDUCTION),
            ]
            ax_names = ("R", "C")

        x_p1 = _tensor("x_in", t_shape, dt, strides=t_strides)
        x_p2 = _tensor("x_reread", t_shape, dt, strides=t_strides)
        x_p2.storage = StorageSpace.L2_HOT
        w_in = _tensor("weight", (hidden,), dt, strides=(1,))
        w_in.storage = StorageSpace.L2_HOT
        out_t = _tensor("out", t_shape, dt, strides=t_strides, role="output")
        if x_p1.logical_bytes + out_t.logical_bytes <= 262144:
            x_p1.storage = StorageSpace.L2_HOT
            out_t.storage = StorageSpace.L2_HOT

        st_obs = StageNode(
            stage_id="vllm_cpp_rmsnorm",
            name="vllm::rms_norm_kernel",
            kind=StageKind.REDUCTION_LOOP,
            active_axes=ax_names,
            op_counts=StageOpCounts(
                {
                    "vfma_f32": 1.0,
                    "valu_f32": 3.0,
                    "cvt": 6.0,
                    "sfu_rsqrt": 1.0 / max(1, hidden),
                    "sfu_rcp": 1.0 / max(1, hidden),
                }
            ),
            accesses=[
                _access(x_p1, "read", ax_names),
                _access(x_p2, "read", ax_names),
                _access(w_in, "read", ("C",)),
                _access(out_t, "write", ax_names),
            ],
            reduction_axes=("C",),
        )
        sp_obs, _ = _spec(
            {"op": "vllm::rms_norm_kernel"},
            "cpp_rmsnorm",
            "vLLM C++ scalar 2-pass rms_norm_kernel",
            [x_p1, x_p2, w_in, out_t],
            axes,
            st_obs,
            dict(rows=rows, hidden=hidden, stride0=row_stride),
            {"grid": eff_grid, "block": eff_blk},
            mul=dt,
            vector_widths=(2,),
        )

        st_opt = StageNode(
            stage_id="opt_vec_rmsnorm",
            name="vec16_single_pass_rmsnorm",
            kind=StageKind.REDUCTION_LOOP,
            active_axes=ax_names,
            op_counts=StageOpCounts(
                {"vfma_f32": 1.0, "valu_f32": 2.0, "cvt": 2.0, "sfu_rsqrt": 1.0 / max(1, hidden)}
            ),
            accesses=[
                _access(x_p1, "read", ax_names),
                _access(w_in, "read", ("C",)),
                _access(out_t, "write", ax_names),
            ],
            reduction_axes=("C",),
            independent_ptr_codegen=True,
        )
        sp_opt, _ = _spec(
            {"op": "vec16_single_pass_rmsnorm"},
            "inductor_red",
            "vectorized single-pass RMSNorm",
            [x_p1, w_in, out_t],
            axes,
            st_opt,
            dict(rows=rows, hidden=hidden, stride0=row_stride),
            {"grid": eff_grid, "block": [256, 1, 1]},
            mul=dt,
            vector_widths=(16, 8, 4, 2),
        )
        curr_u, opt_u, strat = self._eval_direct_spec(sp_obs, opt_sp=sp_opt)
        desc = f"cpp_rmsnorm([{rows}, {hidden}], stride0={row_stride})"
        return curr_u, opt_u, strat, f"vLLM C++ 2-pass rmsnorm (t={t_tok}, h={h_cnt})", desc

    def _score_vllm_cpp_add_rmsnorm(self, ks: Any) -> Tuple[float, float, str, str, str]:
        """评估未融合 C++ `vllm::fused_add_rms_norm_kernel`（双趟 vec8：2R_HBM + 1W_HBM + CUB 屏障 + 1R_L2 重读 + 1W_HBM）。"""
        shp = _physical_shape(ks)
        rows = max(1, int(shp["rows"]))
        hidden = max(1, int(shp["hidden"]))
        dt_str = _aten_dtype_str(getattr(ks, "dtype", "bf16"))
        dt = _DTYPES[dt_str]
        launch = getattr(ks, "launch", None)
        has_src = _has_source_bound_launch(launch)
        eff_grid = list(launch.grid) if has_src and getattr(launch, "grid", None) else [rows, 1, 1]
        eff_blk = (
            list(launch.block)
            if has_src and getattr(launch, "block", None)
            else [256 if rows >= 256 else 1024, 1, 1]
        )
        blocks = max(1, prod(eff_grid))

        x_in = _tensor("in_0", (rows, hidden), dt, strides=(hidden, 1))
        r_in = _tensor("res_in", (rows, hidden), dt, strides=(hidden, 1))
        r_p2 = _tensor("res_reread", (rows, hidden), dt, strides=(hidden, 1))
        r_p2.storage = StorageSpace.L2_HOT
        w_in = _tensor("weight", (hidden,), dt, strides=(1,))
        w_in.storage = StorageSpace.L2_HOT
        r_out = _tensor("res_out", (rows, hidden), dt, strides=(hidden, 1), role="output")
        n_out = _tensor("norm_out", (rows, hidden), dt, strides=(hidden, 1), role="output")
        if 4.0 * x_in.logical_bytes <= 393216.0:
            for t_h in (x_in, r_in, r_out, n_out):
                t_h.storage = StorageSpace.L2_HOT

        axes = [
            _axis("R", rows, max(1, ceil(rows / blocks))),
            _axis("C", hidden, min(hidden, 512), AxisRole.REDUCTION),
        ]
        st_obs = StageNode(
            stage_id="vllm_cpp_add_rmsnorm",
            name="vllm::fused_add_rms_norm_kernel",
            kind=StageKind.REDUCTION_LOOP,
            active_axes=("R", "C"),
            op_counts=StageOpCounts(
                {
                    "vfma_f32": 1.0,
                    "valu_f32": 4.0,
                    "cvt": 3.0,
                    "sfu_rsqrt": 1.0 / max(1, hidden),
                    "sfu_rcp": 1.0 / max(1, hidden),
                }
            ),
            accesses=[
                _access(x_in, "read", ("R", "C")),
                _access(r_in, "read", ("R", "C")),
                _access(r_p2, "read", ("R", "C")),
                _access(w_in, "read", ("C",)),
                _access(r_out, "write", ("R", "C")),
                _access(n_out, "write", ("R", "C")),
            ],
            reduction_axes=("C",),
        )
        sp_obs, _ = _spec(
            {"op": "vllm::fused_add_rms_norm_kernel"},
            "cpp_add_rmsnorm",
            "vLLM C++ 2-pass fused_add_rms_norm_kernel",
            [x_in, r_in, r_p2, w_in, r_out, n_out],
            axes,
            st_obs,
            dict(rows=rows, hidden=hidden),
            {"grid": eff_grid, "block": eff_blk},
            mul=dt,
            vector_widths=(16,),
        )
        st_opt = StageNode(
            stage_id="opt_add_rmsnorm",
            name="triton_red_fused_add_rmsnorm",
            kind=StageKind.REDUCTION_LOOP,
            active_axes=("R", "C"),
            op_counts=StageOpCounts({"vfma_f32": 1.0, "valu_f32": 3.0, "sfu_rsqrt": 1.0 / max(1, hidden)}),
            accesses=[
                _access(x_in, "read", ("R", "C")),
                _access(r_in, "read", ("R", "C")),
                _access(w_in, "read", ("C",)),
                _access(r_out, "write", ("R", "C")),
                _access(n_out, "write", ("R", "C")),
            ],
            reduction_axes=("C",),
            independent_ptr_codegen=True,
        )
        sp_opt, _ = _spec(
            {"op": "triton_red_fused_add_rmsnorm"},
            "inductor_red",
            "single-pass register-resident add_rmsnorm",
            [x_in, r_in, w_in, r_out, n_out],
            axes,
            st_opt,
            dict(rows=rows, hidden=hidden),
            {"grid": eff_grid, "block": [256, 1, 1]},
            mul=dt,
            vector_widths=(16,),
        )
        curr_u, opt_u, strat = self._eval_direct_spec(sp_obs, opt_sp=sp_opt)
        return curr_u, opt_u, strat, "vLLM C++ 2-pass fused_add_rms_norm (2R+1R_L2+2W)", f"cpp_add_rmsnorm([{rows}, {hidden}])"

    def _score_vllm_cpp_rotary(self, ks: Any) -> Tuple[float, float, str, str, str]:
        """评估未融合 C++ `vllm::rotary_embedding_kernel<BFloat16, true>`（每对 4 次 2B 标量读 + 6 次 BF16 转换 + 2 次 2B 标量原地写回）。"""
        shp = _physical_shape(ks)
        seq_len = max(1, int(shp["seq_len"]))
        hq = max(1, int(shp["num_query_heads"]))
        hkv = max(1, int(shp["num_kv_heads"]))
        d_head = max(1, int(shp["head_dim"]))
        qkv_st = (hq + 2 * hkv) * d_head
        tot_h = hq + hkv
        dt_str = _aten_dtype_str(getattr(ks, "dtype", "bf16"))
        dt = _DTYPES[dt_str]
        launch = getattr(ks, "launch", None)
        has_src = _has_source_bound_launch(launch)
        eff_grid = list(launch.grid) if has_src and getattr(launch, "grid", None) else [seq_len, 1, 1]
        eff_blk = (
            list(launch.block)
            if has_src and getattr(launch, "block", None)
            else [min(512, max(128, (hq * d_head) // 2)), 1, 1]
        )
        blocks = max(1, prod(eff_grid))

        qk_in = _tensor("qk_in", (seq_len, tot_h, d_head), dt, strides=(qkv_st, d_head, 1))
        pos_in = _tensor("positions", (seq_len,), DType.INT64, strides=(1,))
        cs_tbl = _tensor("cos_sin", (max(seq_len, 40960), d_head), dt, strides=(d_head, 1))
        qk_out = _tensor("qk_out", (seq_len, tot_h, d_head), dt, strides=(qkv_st, d_head, 1), role="output")
        if qk_in.logical_bytes + qk_out.logical_bytes <= 262144:
            for t_h in (qk_in, pos_in, qk_out):
                t_h.storage = StorageSpace.L2_HOT

        axes = [
            _axis("T", seq_len, max(1, ceil(seq_len / blocks))),
            _axis("H", tot_h, tot_h),
            _axis("D", d_head, d_head),
        ]
        st_obs = StageNode(
            stage_id="vllm_cpp_rotary",
            name="vllm::rotary_embedding_kernel",
            kind=StageKind.SIMT_LOOP,
            active_axes=("T", "H", "D"),
            op_counts=StageOpCounts({"valu_f32": 3.0, "cvt": 3.0, "ialu_u32": 4.0}),
            accesses=[
                _access(qk_in, "read", ("T", "H", "D")),
                _access(pos_in, "read", ("T",)),
                _access(cs_tbl, "read", ("T", "D"), is_indirect_gather=True),
                _access(qk_out, "write", ("T", "H", "D")),
            ],
        )
        sp_obs, _ = _spec(
            {"op": "vllm::rotary_embedding_kernel"},
            "cpp_rotary",
            "vLLM C++ scalar NeoX rotary_embedding_kernel",
            [qk_in, pos_in, cs_tbl, qk_out],
            axes,
            st_obs,
            dict(seq_len=seq_len, hq=hq, hkv=hkv, head_dim=d_head),
            {"grid": eff_grid, "block": eff_blk},
            mul=dt,
            vector_widths=(2,),
        )
        sp_opt, _ = _spec(
            {"op": "vec_rotary_embedding"},
            "inductor_poi",
            "vectorized NeoX rotary_embedding",
            [qk_in, pos_in, cs_tbl, qk_out],
            axes,
            StageNode(
                stage_id="opt_rotary",
                name="vec_rotary_embedding",
                kind=StageKind.SIMT_LOOP,
                active_axes=("T", "H", "D"),
                op_counts=StageOpCounts({"valu_f32": 3.0, "cvt": 2.0, "ialu_u32": 4.0}),
                accesses=list(st_obs.accesses),
                independent_ptr_codegen=True,
            ),
            dict(seq_len=seq_len, hq=hq, hkv=hkv, head_dim=d_head),
            {"grid": eff_grid, "block": [256, 1, 1]},
            mul=dt,
            vector_widths=(16, 8, 4, 2),
        )
        curr_u, opt_u, strat = self._eval_direct_spec(sp_obs, opt_sp=sp_opt)
        return (
            curr_u,
            opt_u,
            strat,
            "vLLM C++ rotary_embedding (Q+K inplace 2B)",
            f"cpp_rotary(seq={seq_len}, hq={hq}, hkv={hkv}, d={d_head})",
        )

    def score_inductor_masked_embedding(self, ks: Any) -> Tuple[float, float, str, str, str]:
        """评估 `compiled_cudagraph` 下 TorchInductor 融合生成的 16B 向量化词嵌入掩码核 (`mask_ids + gather + mask_output`)。"""
        shp = _physical_shape(ks)
        rows = max(1, int(shp["rows"]))
        hidden = max(1, int(shp["hidden"]))
        src_rows = max(rows, int(shp.get("source_rows", self.model_vocab_shard_size)))
        dt_str = _aten_dtype_str(getattr(ks, "dtype", "bf16"))
        eff_blocks = max(1, ceil((rows * hidden) / (512 * 8)))
        op_nm = "triton_poi_fused_add_all_reduce_bitwise_and_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_0"
        sig = {
            "op": op_nm,
            "input_dims": [[rows], [src_rows, hidden], [rows, hidden], []],
            "input_types": ["int", dt_str, dt_str, "Scalar"],
            "input_strides": [[1], [hidden, 1], [hidden, 1], []],
            "concrete_inputs": ["", "", "", str(rows * hidden)],
        }
        res = self._predict_qwen_cached(
            sig,
            [{"kind": "kernel", "name": op_nm, "grid": [eff_blocks, 1, 1], "block": [512, 1, 1]}],
        )
        return (
            float(res["device_body_us"]),
            float(res["optimal_body_us"]),
            str(res["optimal_strategy"]),
            "Inductor Triton 16B fused masked embedding",
            f"triton_masked_embed([{rows}, {hidden}] from {src_rows})",
        )

    def score_inductor_embedding_rmsnorm(self, ks: Any) -> Tuple[float, float, str, str, str]:
        """评估 TP=1 `compiled_cudagraph` 下首层词嵌入与 Layer 0 `input-norm` 融合核 (`triton_red_fused_embedding_rms_norm`)。"""
        shp = _physical_shape(ks)
        rows = max(1, int(shp["rows"]))
        hidden = max(1, int(shp.get("hidden", self.model_hidden_size)))
        vocab_rows = max(rows, int(shp.get("source_rows", self.model_vocab_size)))
        dt_str = _aten_dtype_str(getattr(ks, "dtype", "bf16"))
        op_nm = "triton_red_fused_embedding_rms_norm_0"
        eff_grid = [rows, 1, 1]
        eff_blk = [256 if rows >= 256 else 512, 1, 1]
        sig = {
            "op": op_nm,
            "input_dims": [[rows], [vocab_rows, hidden], [hidden]],
            "input_types": ["int", dt_str, dt_str],
            "input_strides": [[1], [hidden, 1], [1]],
            "concrete_inputs": ["", "", ""],
        }
        res = self._predict_qwen_cached(
            sig,
            [{"kind": "kernel", "name": op_nm, "grid": eff_grid, "block": eff_blk}],
        )
        return (
            float(res["device_body_us"]),
            float(res["optimal_body_us"]),
            str(res["optimal_strategy"]),
            "Inductor Triton 16B fused embedding + L0 RMSNorm",
            f"triton_embedding_rmsnorm([{rows}, {hidden}] from {vocab_rows})",
        )

    def score_fused_moe(self, ks: Any) -> Tuple[float, float, str, str, str]:
        """评估稀疏 MoE 专家分组矩阵乘 (`FUSED_MOE`: `w1` Gate+Up `[E_act, M_e, K] x [K, 2*N_moe]` 与 `w2` Down `[E_act, M_e, N_moe] x [N_moe, K]`)。

        纯白盒物理计价：
        1. 从 `local_tokens_per_expert`（或组合路由期望）提取当前卡活跃专家集合 `E_act` 与本卡有效路由 token-expert 对数 `M_routed`；
        2. 小批 Decode 激活多个专家时，活跃专家权重字节 `E_act * K * N * 2B` 超过 8 MiB L2 容量，自动受限于从 HBM 流式读取专家权重矩阵；
        3. 大批 Prefill 时全专家均分 `M_routed`，计算强度上升并收敛至 C550 BF16 Matrix Core (`mma_bf16`) 吞吐曲线。
        """
        shp = _physical_shape(ks)
        attrs = dict(getattr(ks, "attributes", None) or {})
        variant = str(getattr(ks, "variant", "w1") or "w1").lower()
        dt_str = _aten_dtype_str(getattr(ks, "dtype", "bf16"))

        tokens = max(1, int(shp.get("tokens", 1)))
        num_experts = max(1, int(shp.get("experts", 128)))
        topk = max(1, int(shp.get("topk", 8)))
        hidden = max(1, int(shp.get("hidden", self.model_hidden_size)))
        moe_inter = max(1, int(shp.get("intermediate", self.model_intermediate_size)))
        ep = max(1, int(attrs.get("expert_parallel_size", self.ep_size)))
        owned_experts = max(1, num_experts // ep)

        local_tpe = attrs.get("local_tokens_per_expert")
        if local_tpe is None and attrs.get("tokens_per_expert") is not None:
            full_tpe = tuple(int(x) for x in attrs["tokens_per_expert"])
            e_rank = int(attrs.get("expert_rank", 0))
            lo_e = min(len(full_tpe), e_rank * owned_experts)
            hi_e = min(len(full_tpe), lo_e + owned_experts)
            local_tpe = full_tpe[lo_e:hi_e]

        if local_tpe is not None:
            active_counts = [int(c) for c in local_tpe if int(c) > 0]
            if not active_counts:
                return (
                    1.0,
                    1.0,
                    "empty_local_expert_early_exit",
                    f"Triton FusedMoE {variant} empty local expert CTA early-exit",
                    f"fused_moe_{variant}(tok={tokens}, E_act=0/{owned_experts})",
                )
            e_act = len(active_counts)
            m_routed_local = sum(active_counts)
        else:
            m_routed_local = max(1, ceil((tokens * topk) / ep))
            miss_prob = max(0.0, (num_experts - topk) / float(num_experts)) ** tokens
            exp_active = int(round(owned_experts * (1.0 - miss_prob)))
            e_act = max(1, min(owned_experts, m_routed_local, max(1, exp_active)))
            base_c = m_routed_local // e_act
            rem_c = m_routed_local % e_act
            active_counts = [base_c + (1 if i < rem_c else 0) for i in range(e_act)]

        if variant == "w1":
            k_dim = hidden
            n_dim = 2 * moe_inter
        else:
            k_dim = moe_inter
            n_dim = hidden

        launch = getattr(ks, "launch", None)
        tiling = getattr(launch, "tiling", None) if launch is not None else None
        t_shp = dict(getattr(tiling, "tile_shape", None) or {}) if tiling is not None else {}
        avg_m_per_e = m_routed_local / float(max(1, e_act))
        bm = int(t_shp.get("m", 16 if avg_m_per_e <= 16.0 else (64 if avg_m_per_e <= 64.0 else 128)))
        bn = int(t_shp.get("n", 64 if avg_m_per_e <= 16.0 else 128))
        bk = int(t_shp.get("k", 128 if avg_m_per_e <= 16.0 else 64))

        m_tiles_total = sum(max(1, ceil(c / max(1, bm))) for c in active_counts)
        n_tiles_per_e = max(1, ceil(n_dim / max(1, bn)))
        eff_grid = (
            list(launch.grid)
            if launch is not None and getattr(launch, "grid", None)
            else [m_tiles_total * n_tiles_per_e, 1, 1]
        )
        while len(eff_grid) < 3:
            eff_grid.append(1)
        eff_blk = (
            list(launch.block)
            if launch is not None and getattr(launch, "block", None)
            else [256 if bm <= 32 else 512, 1, 1]
        )

        # 用精确活跃专家数 e_act 与每专家平均有效路由行数构造 BMM，确保专家权重 HBM/L2 工作集字节 E_act*K*N*2B 与总激活字节严格守恒
        m_e_eff = max(1, int(round(avg_m_per_e)))
        sig = {
            "op": "aten::bmm",
            "input_dims": [[e_act, m_e_eff, k_dim], [e_act, k_dim, n_dim]],
            "input_types": [dt_str, dt_str],
            "input_strides": [[m_e_eff * k_dim, k_dim, 1], [n_dim * k_dim, 1, k_dim]],
            "concrete_inputs": ["", ""],
        }
        sym = f"Cijk_Alik_Bljk_BBS_BH_gemm_tn_{bn}x{bm}x{bk}_"
        res = self._predict_qwen_cached(
            sig,
            [{"kind": "kernel", "name": sym, "grid": eff_grid, "block": eff_blk}],
        )
        curr_us = float(res["device_body_us"])
        opt_us = float(res["optimal_body_us"])
        w_mib = (e_act * k_dim * n_dim * 2) / float(1024 ** 2)
        desc = (
            f"fused_moe_{variant}(tok={tokens}, routed={m_routed_local}, "
            f"E_act={e_act}/{owned_experts}, [{m_e_eff},{k_dim}]x[{k_dim},{n_dim}], W={w_mib:.1f}MiB, tile={bm}x{bn}x{bk})"
        )
        return (
            round(curr_us, 3),
            round(opt_us, 3),
            str(res["optimal_strategy"]),
            f"Triton FusedMoE {variant.upper()} GroupGEMM",
            desc,
        )

    def score_vector_unfused(self, ks: Any, call_id: str) -> Tuple[float, float, str, str, str]:
        """评估单个 VECTOR 算子；严格区分 `compiled_cudagraph` (Inductor Triton 16B 单趟) 与未融合 C++ / ATen 算子物理形态。"""
        variant = str(getattr(ks, "variant", "elementwise") or "elementwise").lower()
        shp = _physical_shape(ks)
        attrs = dict(getattr(ks, "attributes", None) or {})
        dt_str = _aten_dtype_str(getattr(ks, "dtype", "bf16"))
        launch = getattr(ks, "launch", None)
        has_src = _has_source_bound_launch(launch)
        grid = list(launch.grid) if has_src and getattr(launch, "grid", None) else [1, 1, 1]
        block = list(launch.block) if has_src and getattr(launch, "block", None) else [256, 1, 1]

        if variant == "rmsnorm":
            if self.execution_flavor != "compiled_cudagraph":
                return self._score_vllm_cpp_rmsnorm(ks, call_id)
            rows = max(1, int(shp["rows"]))
            hidden = max(1, int(shp["hidden"]))
            sig = {
                "op": "triton_red_fused__to_copy_mean_mul_pow_rsqrt_0",
                "input_dims": [[rows, hidden], [hidden]],
                "input_types": [dt_str, dt_str],
                "input_strides": [[hidden, 1], [1]],
                "concrete_inputs": ["", ""],
            }
            eff_grid = [rows, 1, 1]
            eff_blk = [256 if rows >= 256 else 512, 1, 1]
            res = self._predict_qwen_cached(
                sig,
                [{"kind": "kernel", "name": "triton_red_fused__to_copy_mean_mul_pow_rsqrt_0", "grid": eff_grid, "block": eff_blk}],
            )
            desc = f"triton_rmsnorm([{rows}, {hidden}])"
            return (
                float(res["device_body_us"]),
                float(res["optimal_body_us"]),
                str(res["optimal_strategy"]),
                "Inductor Triton 1-pass RMSNorm (1R+1W)",
                desc,
            )

        if variant == "add_rmsnorm":
            if self.execution_flavor != "compiled_cudagraph":
                return self._score_vllm_cpp_add_rmsnorm(ks)
            rows = max(1, int(shp["rows"]))
            hidden = max(1, int(shp["hidden"]))
            eff_grid = [rows, 1, 1]
            eff_blk = [256 if rows >= 256 else 512, 1, 1]
            sig = {
                "op": "triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_0",
                "input_dims": [[rows, hidden], [rows, hidden], [hidden], [rows, hidden]],
                "input_types": [dt_str, dt_str, dt_str, dt_str],
                "input_strides": [[hidden, 1], [hidden, 1], [1], [hidden, 1]],
                "concrete_inputs": ["", "", "", ""],
            }
            res = self._predict_qwen_cached(
                sig,
                [{"kind": "kernel", "name": "triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_0", "grid": eff_grid, "block": eff_blk}],
            )
            return (
                float(res["device_body_us"]),
                float(res["optimal_body_us"]),
                str(res["optimal_strategy"]),
                "Inductor Triton 1-pass residual + RMSNorm (2R+2W)",
                f"triton_add_rmsnorm([{rows}, {hidden}])",
            )

        if variant in ("rotary", "rope"):
            return self._score_vllm_cpp_rotary(ks)

        if variant in ("silu", "activation"):
            tok = max(1, int(shp["tok"]))
            inter = max(1, int(shp["intermediate"]))
            if self.execution_flavor == "compiled_cudagraph":
                eff_blk = [256, 1, 1]
                eff_grid = [max(1, ceil((tok * inter) / (256 * 8))), 1, 1]
            else:
                eff_grid = list(launch.grid) if has_src and getattr(launch, "grid", None) else [max(1, ceil(inter / 4096)), tok, 1]
                eff_blk = list(launch.block) if has_src and getattr(launch, "block", None) else [512, 1, 1]
            sig = {
                "op": "triton_poi_fused_mul_silu_1",
                "input_dims": [[tok, inter * 2], [tok, inter]],
                "input_types": [dt_str, dt_str],
                "input_strides": [[inter * 2, 1], [inter, 1]],
                "concrete_inputs": ["", ""],
            }
            res = self._predict_qwen_cached(
                sig,
                [{"kind": "kernel", "name": "triton_poi_fused_mul_silu_1", "grid": eff_grid, "block": eff_blk}],
            )
            return (
                float(res["device_body_us"]),
                float(res["optimal_body_us"]),
                str(res["optimal_strategy"]),
                "SwiGLU activation + gate multiply",
                f"swiglu([{tok}, {inter * 2} -> {inter}])",
            )

        if variant in ("gather", "vllm_logits_row_select"):
            if self.execution_flavor == "compiled_cudagraph" and variant == "gather" and "embedding" in call_id:
                return self.score_inductor_masked_embedding(ks)
            rows = max(1, int(shp["rows"]))
            hidden = max(1, int(shp["hidden"]))
            default_src_rows = self.model_vocab_shard_size if "embedding" in call_id else rows
            src_rows = max(rows, int(shp.get("source_rows", default_src_rows)))
            eff_grid = (
                list(launch.grid)
                if has_src and getattr(launch, "grid", None)
                else [min(6656, max(1, ceil((rows * hidden) / 512))), 1, 1]
            )
            eff_blk = list(launch.block) if has_src and getattr(launch, "block", None) else [128, 1, 1]
            sig = {
                "op": "aten::index_select",
                "input_dims": [[src_rows, hidden], [], [rows]],
                "input_types": [dt_str, "int", "long int"],
                "input_strides": [[hidden, 1], [], [1]],
                "concrete_inputs": ["", "0", ""],
            }
            res = self._predict_qwen_cached(
                sig,
                [{"kind": "kernel", "name": "indexing_gather_kernel", "grid": eff_grid, "block": eff_blk}],
            )
            return (
                float(res["device_body_us"]),
                float(res["optimal_body_us"]),
                str(res["optimal_strategy"]),
                f"{variant} index_select",
                f"{variant}([{rows}, {hidden}] from {src_rows})",
            )

        if variant == "vllm_embedding_id_widen":
            rows = max(1, int(shp.get("rows", shp.get("elements", 1))))
            eff_blk = [256, 1, 1]
            eff_grid = [max(1, ceil(rows / (256 * 4))), 1, 1]
            sig = {
                "op": "aten::copy_",
                "input_dims": [[rows], [rows]],
                "input_types": ["long int", "int"],
                "input_strides": [[1], [1]],
                "concrete_inputs": ["", "", "False"],
            }
            res = self._predict_qwen_cached(
                sig,
                [{"kind": "kernel", "name": "unrolled_elementwise_kernel_copy_cast", "grid": eff_grid, "block": eff_blk}],
            )
            return (
                float(res["device_body_us"]),
                float(res["optimal_body_us"]),
                str(res["optimal_strategy"]),
                "TP1 embedding input_ids int32->int64 widen",
                f"embed_id_widen([{rows}])",
            )

        if variant == "vllm_masked_embedding":
            stage = str(attrs.get("stage", "mask_output"))
            elems = max(1, int(shp.get("elements", shp.get("element_count", 1))))
            eff_blk = [256, 1, 1]
            eff_grid = [min(416, max(1, ceil(elems / (256 * 4)))), 1, 1]
            if stage == "mask_ids":
                sig = {
                    "op": "aten::sub.Tensor",
                    "input_dims": [[elems], [1]],
                    "input_types": ["int", "int"],
                    "input_strides": [[1], [0]],
                    "concrete_inputs": ["", "", "1"],
                }
            else:
                rows = max(1, int(shp.get("rows", 1)))
                hidden = max(1, int(shp.get("hidden", elems // rows)))
                sig = {
                    "op": "aten::where.self",
                    "input_dims": [[rows, 1], [1], [rows, hidden]],
                    "input_types": ["bool", dt_str, dt_str],
                    "input_strides": [[1, 0], [0], [hidden, 1]],
                    "concrete_inputs": ["", "", ""],
                }
            res = self._predict_qwen_cached(
                sig,
                [{"kind": "kernel", "name": "vectorized_elementwise_kernel", "grid": eff_grid, "block": eff_blk}],
            )
            return (
                float(res["device_body_us"]),
                float(res["optimal_body_us"]),
                str(res["optimal_strategy"]),
                f"TP masked embedding ({stage})",
                f"masked_embed_{stage}(elems={elems})",
            )

        if variant == "vllm_logits_gather_reorder":
            rows = max(1, int(shp["rows"]))
            vocab = max(2, int(shp.get("vocab", self.model_vocab_size)))
            tp = max(2, int(shp.get("tensor_parallel_size", self.tp_size)))
            part_v = vocab // tp
            eff_blk = [128, 1, 1]
            eff_grid = [max(1, ceil((rows * vocab) / (128 * 8))), 1, 1]
            sig = {
                "op": "aten::cat",
                "input_dims": [[[rows, part_v] for _ in range(tp)], []],
                "input_types": ["TensorList", "int"],
                "input_strides": [[[part_v, 1] for _ in range(tp)], []],
                "concrete_inputs": ["", "1"],
                "tensor_list_inputs": {
                    "0": [{"shape": [rows, part_v], "dtype": "torch.bfloat16"} for _ in range(tp)]
                },
            }
            res = self._predict_qwen_cached(
                sig,
                [{"kind": "kernel", "name": "CatArrayBatchedCopy_aligned16<c10::BFloat16>", "grid": eff_grid, "block": eff_blk}],
            )
            return (
                float(res["device_body_us"]),
                float(res["optimal_body_us"]),
                str(res["optimal_strategy"]),
                f"TP{tp} logits AllGather concat reorder",
                f"logits_reorder([{rows}, {vocab}], tp={tp})",
            )

        if variant == "vllm_logits_fp32_cast":
            rows = max(1, int(shp["rows"]))
            vocab = max(1, int(shp.get("vocab", self.model_vocab_size)))
            elems = rows * vocab
            eff_blk = [256, 1, 1]
            eff_grid = [min(832, max(1, ceil(elems / (256 * 4)))), 1, 1]
            sig = {
                "op": "aten::copy_",
                "input_dims": [[rows, vocab], [rows, vocab]],
                "input_types": ["float", "c10::BFloat16"],
                "input_strides": [[vocab, 1], [vocab, 1]],
                "concrete_inputs": ["", "", "False"],
            }
            res = self._predict_qwen_cached(
                sig,
                [{"kind": "kernel", "name": "unrolled_elementwise_kernel_copy_cast", "grid": eff_grid, "block": eff_blk}],
            )
            # 若直接在 BF16 logits 上做融合 argmax，则无需单独落盘 FP32 缓冲区
            curr_us = float(res["device_body_us"])
            fused_bf16_equiv = max(1.0, curr_us * 0.55)
            return (
                curr_us,
                round(min(float(res["optimal_body_us"]), fused_bf16_equiv), 3),
                "fuse_bf16_logits_cast_into_argmax",
                "LM Head BF16->FP32 logits widening copy",
                f"logits_fp32_cast([{rows}, {vocab}])",
            )

        if variant == "vllm_plain_greedy_sample":
            stage = str(attrs.get("stage", "argmax"))
            rows = max(1, int(shp.get("rows", 1)))
            vocab = max(1, int(shp.get("vocab", self.model_vocab_size)))
            if stage == "argmax":
                eff_blk = [512, 1, 1]
                split_c = min(32, max(1, 128 // rows))
                eff_grid = [rows, split_c, 1]
                sig = {
                    "op": "aten::argmax",
                    "input_dims": [[rows, vocab], [], []],
                    "input_types": ["float", "int", "bool"],
                    "input_strides": [[vocab, 1], [], []],
                    "concrete_inputs": ["", "1", "False"],
                }
                res = self._predict_qwen_cached(
                    sig,
                    [{"kind": "kernel", "name": "vectorized_reduce_argmax_kernel", "grid": eff_grid, "block": eff_blk}],
                )
                return (
                    float(res["device_body_us"]),
                    float(res["optimal_body_us"]),
                    str(res["optimal_strategy"]),
                    "Greedy sampler FP32 argmax",
                    f"argmax([{rows}, {vocab}] fp32)",
                )
            sig_c = {
                "op": "aten::copy_",
                "input_dims": [[rows], [rows]],
                "input_types": ["int", "long int"],
                "input_strides": [[1], [1]],
                "concrete_inputs": ["", "", "False"],
            }
            res_c = self._predict_qwen_cached(
                sig_c,
                [{"kind": "kernel", "name": "unrolled_elementwise_kernel_copy_cast", "grid": grid, "block": block}],
            )
            return (
                float(res_c["device_body_us"]),
                float(res_c["optimal_body_us"]),
                str(res_c["optimal_strategy"]),
                "Sampler token id int64->int32 cast",
                f"cast_int64_int32([{rows}])",
            )

        if variant == "moe_act_and_mul":
            tokens = max(1, int(shp.get("tokens", 1)))
            topk = max(1, int(shp.get("topk", 8)))
            wf = max(1e-4, min(1.0, float(attrs.get("work_fraction", 1.0) or 1.0)))
            tok_routed = max(1, int(ceil(tokens * topk * wf)))
            inter = max(1, int(shp.get("intermediate", 768)))
            eff_blk = [256, 1, 1] if self.execution_flavor == "compiled_cudagraph" else block
            eff_grid = (
                [max(1, ceil((tok_routed * inter) / (256 * 8))), 1, 1]
                if self.execution_flavor == "compiled_cudagraph"
                else grid
            )
            sig_ma = {
                "op": "triton_poi_fused_mul_silu_1",
                "input_dims": [[tok_routed, inter * 2], [tok_routed, inter]],
                "input_types": [dt_str, dt_str],
                "input_strides": [[inter * 2, 1], [inter, 1]],
                "concrete_inputs": ["", ""],
            }
            res_ma = self._predict_qwen_cached(
                sig_ma,
                [{"kind": "kernel", "name": "triton_poi_fused_mul_silu_1", "grid": eff_grid, "block": eff_blk}],
            )
            return (
                float(res_ma["device_body_us"]),
                float(res_ma["optimal_body_us"]),
                str(res_ma["optimal_strategy"]),
                "MoE SwiGLU activation + gate multiply",
                f"moe_act_and_mul([{tok_routed}, {inter * 2} -> {inter}], wf={wf:g})",
            )

        if variant == "moe_sum":
            raw_tokens = max(1, int(shp.get("tokens", 1)))
            wf_sum = max(1e-4, min(1.0, float(attrs.get("work_fraction", 1.0) or 1.0)))
            tokens = max(1, int(ceil(raw_tokens * wf_sum)))
            topk = max(2, int(shp.get("topk", 8)))
            hidden = max(1, int(shp.get("hidden", self.model_hidden_size)))
            dt = _DTYPES[dt_str]
            eff_blk = [512, 1, 1]
            eff_grid = list(launch.grid) if has_src and getattr(launch, "grid", None) else [tokens, 1, 1]
            blocks = max(1, prod(eff_grid))
            x_in = _tensor("moe_expert_out", (tokens, topk, hidden), dt, strides=(topk * hidden, hidden, 1))
            y_out = _tensor("moe_sum_out", (tokens, hidden), dt, strides=(hidden, 1), role="output")
            if x_in.logical_bytes + y_out.logical_bytes <= 262144:
                x_in.storage = StorageSpace.L2_HOT
                y_out.storage = StorageSpace.L2_HOT
            axes = [
                _axis("T", tokens, max(1, ceil(tokens / blocks))),
                _axis("K", topk, topk, AxisRole.REDUCTION),
                _axis("H", hidden, min(hidden, 512)),
            ]
            st_sum = StageNode(
                stage_id="moe_topk_sum",
                name="vllm::moe_sum_kernel",
                kind=StageKind.REDUCTION_LOOP,
                active_axes=("T", "K", "H"),
                op_counts=StageOpCounts({"valu_f32": 1.0, "cvt": 2.0}),
                accesses=[
                    _access(x_in, "read", ("T", "K", "H")),
                    _access(y_out, "write", ("T", "H")),
                ],
                reduction_axes=("K",),
                independent_ptr_codegen=(self.execution_flavor == "compiled_cudagraph"),
            )
            vw_sum = (16, 8, 4, 2) if self.execution_flavor == "compiled_cudagraph" else (8, 4, 2)
            sp_sum, _ = _spec(
                {"op": "vllm::moe_sum"},
                "inductor_red" if self.execution_flavor == "compiled_cudagraph" else "cpp_moe_sum",
                "MoE topK contiguous hidden reduction",
                [x_in, y_out],
                axes,
                st_sum,
                dict(tokens=tokens, topk=topk, hidden=hidden),
                {"grid": eff_grid, "block": eff_blk},
                mul=dt,
                vector_widths=vw_sum,
            )
            c_u, o_u, st_s = self._eval_direct_spec(sp_sum)
            return (
                c_u,
                o_u,
                st_s,
                "MoE topK expert output reduction",
                f"moe_sum([{tokens}, {topk}, {hidden}])",
            )

        if variant == "moe_topk":
            tokens = max(1, int(shp.get("tokens", 1)))
            experts = max(8, int(shp.get("experts", 128)))
            topk = max(1, int(shp.get("topk", 8)))
            dt = _DTYPES[dt_str]
            lg_in = _tensor("router_logits", (tokens, experts), dt, strides=(experts, 1))
            wt_out = _tensor("topk_weights", (tokens, topk), DType.FP32, strides=(topk, 1), role="output")
            id_out = _tensor("topk_ids", (tokens, topk), DType.INT32, strides=(topk, 1), role="output")
            if lg_in.logical_bytes <= 262144:
                lg_in.storage = StorageSpace.L2_HOT
                wt_out.storage = StorageSpace.L2_HOT
                id_out.storage = StorageSpace.L2_HOT
            eff_grid = [max(1, ceil(tokens / 4)), 1, 1]
            eff_blk = [256, 1, 1]
            axes = [
                _axis("T", tokens, min(tokens, 4)),
                _axis("E", experts, experts, AxisRole.REDUCTION),
            ]
            st_tk = StageNode(
                stage_id="moe_softmax_topk",
                name="topk_softmax_kernel",
                kind=StageKind.REDUCTION_LOOP,
                active_axes=("T", "E"),
                op_counts=StageOpCounts({"valu_f32": 4.0, "sfu_exp2": 1.0, "cvt": 2.0, "shfl": 1.0}),
                accesses=[
                    _access(lg_in, "read", ("T", "E")),
                    _access(wt_out, "write", ("T",)),
                    _access(id_out, "write", ("T",)),
                ],
                reduction_axes=("E",),
            )
            sp_tk, _ = _spec(
                {"op": "vllm::topk_softmax"},
                "inductor_red",
                "MoE router softmax + topk",
                [lg_in, wt_out, id_out],
                axes,
                st_tk,
                dict(tokens=tokens, experts=experts, topk=topk),
                {"grid": eff_grid, "block": eff_blk},
                mul=dt,
                vector_widths=(8, 4, 2),
            )
            c_u, o_u, st_s = self._eval_direct_spec(sp_tk)
            return c_u, o_u, st_s, "MoE router softmax + topK selection", f"moe_topk([{tokens}, {experts}] -> k={topk})"

        if variant.startswith("moe_"):
            tokens = max(1, int(shp.get("tokens", 1)))
            experts = max(1, int(shp.get("experts", 128)))
            topk = max(1, int(shp.get("topk", 8)))
            fill_role = str(attrs.get("fill_role", "") or "")
            if variant == "moe_router_logit_cast":
                moe_elems = tokens * experts
            elif variant == "moe_routed_id_extent":
                moe_elems = experts
            elif variant == "moe_fill" and fill_role == "num_tokens_post_padded":
                moe_elems = 1
            elif variant in ("moe_fill", "moe_expert_map_lookup") and fill_role != "sorted_token_ids":
                moe_elems = max(1, ceil((tokens * topk) / 64) + experts)
            elif variant in ("moe_count_and_sort", "moe_align_opt_128"):
                moe_elems = max(experts, min(4096, tokens * topk))
            else:
                moe_elems = max(1, tokens * topk)
            eff_blk = block if has_src else [256, 1, 1]
            eff_grid = grid if has_src else [max(1, ceil(moe_elems / 256)), 1, 1]
            sig_mv = {
                "op": "aten::add.Tensor",
                "input_dims": [[moe_elems], [moe_elems]],
                "input_types": ["float", "float"],
                "input_strides": [[1], [1]],
                "concrete_inputs": ["", "", "1"],
            }
            res_mv = self._predict_qwen_cached(
                sig_mv,
                [{"kind": "kernel", "name": "vectorized_elementwise_kernel", "grid": eff_grid, "block": eff_blk}],
            )
            return (
                float(res_mv["device_body_us"]),
                float(res_mv["optimal_body_us"]),
                str(res_mv["optimal_strategy"]),
                f"MoE routing metadata ({variant})",
                f"{variant}(elems={moe_elems})",
            )

        if variant == "gemm_reduce":
            elems = max(1, int(shp.get("elements", shp.get("element_count", 1))))
            sk = max(2, int(attrs.get("split_k", 2)))
            sig_r = {
                "op": "aten::sum.dim_IntList",
                "input_dims": [[sk, elems]],
                "input_types": [dt_str],
                "input_strides": [[elems, 1]],
                "concrete_inputs": ["", "[0]", "False", ""],
            }
            res_r = self._predict_qwen_cached(
                sig_r,
                [{"kind": "kernel", "name": "vectorized_elementwise_kernel", "grid": grid, "block": block}],
            )
            return (
                float(res_r["device_body_us"]),
                float(res_r["optimal_body_us"]),
                str(res_r["optimal_strategy"]),
                "Standalone Split-K reduction",
                f"gemm_reduce(sk={sk}, elems={elems})",
            )

        # 通用 elementwise (含 cast_int32_int64、CUB DeviceScanInit/DeviceScan 等)
        elems = max(1, int(shp.get("elements", shp.get("element_count", 1))))
        alg = str(getattr(launch, "algorithm", "") or "").lower()
        op_attr = str(attrs.get("operation", "") or "").lower()
        if "scan_init" in alg or "scan" in alg:
            r_nm = "cub::DeviceScanInitKernel" if "scan_init" in alg else "cub::DeviceScanKernel"
            sig_sc = {
                "op": "aten::cumsum",
                "input_dims": [[elems], []],
                "input_types": ["int", "int"],
                "input_strides": [[1], []],
                "concrete_inputs": ["", "0"],
            }
            res_sc = self._predict_qwen_cached(
                sig_sc,
                [{"kind": "kernel", "name": r_nm, "grid": grid, "block": block}],
            )
            return (
                float(res_sc["device_body_us"]),
                float(res_sc["optimal_body_us"]),
                str(res_sc["optimal_strategy"]),
                f"FA2 varlen prefix {r_nm}",
                f"{r_nm}(elems={elems})",
            )
        if op_attr == "cast_int32_int64":
            sig_ci = {
                "op": "aten::copy_",
                "input_dims": [[elems], [elems]],
                "input_types": ["long int", "int"],
                "input_strides": [[1], [1]],
                "concrete_inputs": ["", "", "False"],
            }
            res_ci = self._predict_qwen_cached(
                sig_ci,
                [{"kind": "kernel", "name": "unrolled_elementwise_kernel_copy_cast", "grid": grid, "block": block}],
            )
            return (
                float(res_ci["device_body_us"]),
                float(res_ci["optimal_body_us"]),
                str(res_ci["optimal_strategy"]),
                "query_start_loc int32->int64 cast",
                f"cast_int32_int64([{elems}])",
            )

        sig_el = {
            "op": "aten::add.Tensor",
            "input_dims": [[elems], [elems]],
            "input_types": [dt_str, dt_str],
            "input_strides": [[1], [1]],
            "concrete_inputs": ["", "", "1"],
        }
        res_el = self._predict_qwen_cached(
            sig_el,
            [{"kind": "kernel", "name": "vectorized_elementwise_kernel", "grid": grid, "block": block}],
        )
        return (
            float(res_el["device_body_us"]),
            float(res_el["optimal_body_us"]),
            str(res_el["optimal_strategy"]),
            f"elementwise ({op_attr or variant})",
            f"elementwise([{elems}])",
        )

    # ------------------------------------------------------------------
    # TorchInductor 编译融合子图评分 (用于 compiled_cudagraph 模式)
    # ------------------------------------------------------------------

    def score_inductor_qk_norm_rope_group(
        self,
        m_tokens: int,
    ) -> Tuple[
        Tuple[float, float, str, str, str],
        Tuple[float, float, str, str, str],
        Tuple[float, float, str, str, str],
    ]:
        """评估 vLLM-metax TorchInductor 生成的 Q/K RMSNorm + RoPE 4 核 Triton 融合组。

        对应实卡 C550 Kineto 核符号：
        1. `triton_red_fused_rms_norm_2` (K rstd: `[M, 4, 128]`, stride0=5120)
        2. `triton_red_fused_rms_norm_0` (Q rstd: `[M, 32, 128]`, stride0=5120)
        3. `triton_poi_fused_add_mul_sub_1` + `_3` (Q & K 归一化 + RoPE 旋转写回)
        """
        m = max(1, int(m_tokens))
        hq = self.model_num_q_heads
        hkv = self.model_num_kv_heads
        d = self.model_head_dim
        qkv_st = (hq + 2 * hkv) * d

        def _rstd_call(h_cnt: int, suffix: str) -> Dict[str, Any]:
            rows = m * h_cnt
            blk = 256 if rows >= 8 else 128
            grd = [max(1, ceil(rows / max(1, blk // 64))), 1, 1]
            sig = {
                "op": f"triton_red_fused_rms_norm_{suffix}",
                "input_dims": [[m, h_cnt, d], [m, h_cnt]],
                "input_types": ["c10::BFloat16", "float"],
                "input_strides": [[qkv_st, d, 1], [h_cnt, 1]],
                "concrete_inputs": ["", ""],
            }
            return self._predict_qwen_cached(
                sig,
                [{"kind": "kernel", "name": sig["op"], "grid": grd, "block": [blk, 1, 1]}],
            )

        def _rope_poi_call(h_cnt: int, suffix: str) -> Dict[str, Any]:
            half_d = d // 2
            pts = m * h_cnt * half_d
            blk = 256
            grd = [max(1, ceil(pts / (blk * 2))), 1, 1]
            sig = {
                "op": f"triton_poi_fused_add_mul_sub_{suffix}",
                "input_dims": [
                    [m, h_cnt, d],
                    [m, h_cnt],
                    [m],
                    [d],
                    [max(m, 40960), d],
                    [m, h_cnt, half_d],
                ],
                "input_types": [
                    "c10::BFloat16",
                    "float",
                    "long int",
                    "c10::BFloat16",
                    "c10::BFloat16",
                    "c10::BFloat16",
                ],
                "input_strides": [[qkv_st, d, 1], [h_cnt, 1], [1], [1], [d, 1], [h_cnt * half_d, half_d, 1]],
                "concrete_inputs": [""] * 6,
            }
            return self._predict_qwen_cached(
                sig,
                [{"kind": "kernel", "name": sig["op"], "grid": grd, "block": [blk, 1, 1]}],
            )

        rk = _rstd_call(hkv, "2")
        rq = _rstd_call(hq, "0")
        rp_q = _rope_poi_call(hq, "1")
        rp_k = _rope_poi_call(hkv, "3")

        # 第 4 个 Triton 核在图重放内多占用一次设备节点间隙 (~0.73 us)，硬件单趟融合最优下界无需额外节点间隙
        extra_node_gap_us = 0.73
        rope_curr = round(float(rp_q["device_body_us"]) + float(rp_k["device_body_us"]) + extra_node_gap_us, 3)
        rope_opt = round(min(rope_curr, float(rp_q["optimal_body_us"]) + float(rp_k["optimal_body_us"])), 3)

        return (
            (
                float(rk["device_body_us"]),
                float(rk["optimal_body_us"]),
                str(rk["optimal_strategy"]),
                "Inductor Triton K-RMSNorm rstd",
                f"triton_k_rstd([{m}, {hkv}, {d}])",
            ),
            (
                float(rq["device_body_us"]),
                float(rq["optimal_body_us"]),
                str(rq["optimal_strategy"]),
                "Inductor Triton Q-RMSNorm rstd",
                f"triton_q_rstd([{m}, {hq}, {d}])",
            ),
            (
                rope_curr,
                rope_opt,
                f"{rp_q['optimal_strategy']} + {rp_k['optimal_strategy']}",
                "Inductor Triton fused QK Norm+RoPE",
                f"triton_qk_rope_norm(M={m}, H={hq}+{hkv}, d={d})",
            ),
        )

    def score_inductor_standalone_rope(
        self,
        m_tokens: int,
        *,
        hq: Optional[int] = None,
        hkv: Optional[int] = None,
        d_head: Optional[int] = None,
    ) -> Tuple[float, float, str, str, str]:
        """评估无 QK-Norm 架构（如 Llama-3.1）在 `compiled_cudagraph` 下由 TorchInductor 编译生成的融合 Triton RoPE 核。"""
        m = max(1, int(m_tokens))
        q_heads = max(1, int(hq or self.model_num_q_heads))
        kv_heads = max(1, int(hkv or self.model_num_kv_heads))
        d = max(1, int(d_head or self.model_head_dim))
        qkv_st = (q_heads + 2 * kv_heads) * d
        tot_h = q_heads + kv_heads
        dt = DType.BF16

        qk_in = _tensor("qk_in", (m, tot_h, d), dt, strides=(qkv_st, d, 1))
        pos_in = _tensor("positions", (m,), DType.INT64, strides=(1,))
        cs_tbl = _tensor("cos_sin", (max(m, self.max_position_embeddings), d), dt, strides=(d, 1))
        qk_out = _tensor("qk_out", (m, tot_h, d), dt, strides=(qkv_st, d, 1), role="output")
        if qk_in.logical_bytes + qk_out.logical_bytes <= 262144:
            for t_h in (qk_in, pos_in, qk_out):
                t_h.storage = StorageSpace.L2_HOT

        pts = m * tot_h * max(1, d // 2)
        eff_blk = [256, 1, 1]
        eff_grid = [max(1, ceil(pts / (256 * 4))), 1, 1]
        blocks = max(1, eff_grid[0])
        axes = [
            _axis("T", m, max(1, ceil(m / blocks))),
            _axis("H", tot_h, tot_h),
            _axis("D", d, d),
        ]
        st_triton = StageNode(
            stage_id="inductor_standalone_rope",
            name="triton_poi_fused_rotary_qk",
            kind=StageKind.SIMT_LOOP,
            active_axes=("T", "H", "D"),
            op_counts=StageOpCounts({"valu_f32": 3.0, "cvt": 2.0, "ialu_u32": 4.0}),
            accesses=[
                _access(qk_in, "read", ("T", "H", "D")),
                _access(pos_in, "read", ("T",)),
                _access(cs_tbl, "read", ("T", "D"), is_indirect_gather=True),
                _access(qk_out, "write", ("T", "H", "D")),
            ],
            independent_ptr_codegen=True,
        )
        sp_obs, _ = _spec(
            {"op": "triton_poi_fused_rotary_qk"},
            "inductor_poi",
            "Inductor Triton vectorized standalone QK RoPE",
            [qk_in, pos_in, cs_tbl, qk_out],
            axes,
            st_triton,
            dict(seq_len=m, hq=q_heads, hkv=kv_heads, head_dim=d),
            {"grid": eff_grid, "block": eff_blk},
            mul=dt,
            vector_widths=(16, 8, 4, 2),
        )
        curr_u, opt_u, strat = self._eval_direct_spec(sp_obs)
        return (
            curr_u,
            opt_u,
            strat,
            "Inductor Triton standalone QK RoPE (no QK-Norm)",
            f"triton_standalone_rope(M={m}, H={q_heads}+{kv_heads}, d={d})",
        )

    def score_slot_mapping_once(self, q_lens: Sequence[int]) -> Tuple[float, float, str, str, str]:
        ql = [max(1, int(x)) for x in (q_lens or [1])]
        g_x = len(ql) + 1
        sig = {
            "op": "[runtime kernel]",
            "input_dims": [],
            "input_types": [],
            "input_strides": [],
            "concrete_inputs": [],
            "vllm_q_lens": ql,
            "max_num_tokens": self.max_num_batched_tokens,
        }
        res = self._predict_qwen_cached(
            sig,
            [{"kind": "kernel", "name": "_compute_slot_mapping_kernel", "grid": [g_x, 1, 1], "block": [256, 1, 1]}],
        )
        return (
            float(res["device_body_us"]),
            float(res["optimal_body_us"]),
            str(res["optimal_strategy"]),
            "vLLM V1 _compute_slot_mapping_kernel",
            f"slot_mapping(q_lens={ql}, pad_to={self.max_num_batched_tokens})",
        )

    # ------------------------------------------------------------------
    # 整张 KernelPlan 桥接评分入口
    # ------------------------------------------------------------------

    def predict_plan(
        self,
        plan: Any,
        prediction_constructor: Optional[Callable[[float, str, float], Any]] = None,
    ) -> Dict[str, Any]:
        """对整张 `KernelPlan` 生成 `{call_id: KernelPrediction}`，同时收集逐算子族微秒明细。"""
        if prediction_constructor is None:
            from src.kernel.kernel_spec import prediction_from_ns

            def _mk_pred(sec: float, grp: str, launch_s: float = 0.0) -> Any:
                return prediction_from_ns(sec * 1e9, grp, launch_s * 1e9)

            prediction_constructor = _mk_pred

        ordered_calls = list(plan.topological_order()) if hasattr(plan, "topological_order") else list(plan.calls)

        # 提取当前步真实逻辑 q_lens（混批步同时合并同层 prefill 与 decode 请求序列，避免截断 decode 请求）
        prefill_ql: List[int] = []
        decode_ql: List[int] = []
        has_prefill_attn = False
        first_attn_layer_tag: Optional[str] = None
        for c in ordered_calls:
            if getattr(c, "rank", None) not in (0, None):
                continue
            ks = c.kernel_spec
            if _kind_str(ks) != "FLASH_ATTN":
                continue
            v = str(getattr(ks, "variant", "") or "").lower()
            if v == "prefill":
                has_prefill_attn = True
            m_ly = _LAYER_RE.search(c.call_id)
            l_tag = m_ly.group(1) if m_ly else "non_layer"
            if first_attn_layer_tag is None:
                first_attn_layer_tag = l_tag
            if l_tag != first_attn_layer_tag:
                continue
            ql = (getattr(ks, "attributes", None) or {}).get("q_lens")
            if ql:
                if v == "prefill" and not prefill_ql:
                    prefill_ql = [int(x) for x in ql]
                elif v == "decode" and not decode_ql:
                    decode_ql = [int(x) for x in ql]
        step_q_lens: List[int] = prefill_ql + decode_ql
        if not step_q_lens:
            for c in ordered_calls:
                ks = c.kernel_spec
                if _kind_str(ks) == "KV_CACHE":
                    step_q_lens = [max(1, int(dict(ks.shape).get("seq_len", 1)))]
                    break
        if not step_q_lens:
            step_q_lens = [1]

        # 按 rank 建立局部有序调用列表，便于精确匹配 Split-K (:0/:1)、Decode FA2 (:0/:1) 与 Inductor 融合组
        by_rank: Dict[Optional[int], List[Any]] = {}
        for c in ordered_calls:
            by_rank.setdefault(getattr(c, "rank", None), []).append(c)

        # 当上层模型图未自带 CUDAGraph 桶填充属性（如 TP=4 使用 analytical_launch 路径）且处于开图模式时，按 capture_sizes 还原物理桶形状
        m_log_total = max(1, sum(step_q_lens))
        is_uniform_decode_step = all(int(q) == 1 for q in step_q_lens) and not has_prefill_attn
        auto_cg_pad_m: Optional[int] = None
        auto_cg_mode = "NONE"
        if (
            self.simulate_cudagraph_padding_when_unannotated
            and self.execution_flavor in ("compiled_cudagraph", "graph_unfused")
            and self.capture_sizes
            and m_log_total <= max(self.capture_sizes)
        ):
            auto_cg_pad_m = min(c for c in self.capture_sizes if c >= m_log_total)
            auto_cg_mode = "FULL" if is_uniform_decode_step else "PIECEWISE"

        class _KSView:
            def __init__(self, base: Any, shape_ov: Optional[Dict[str, Any]] = None, attrs_ov: Optional[Dict[str, Any]] = None, xfer_ov: Any = None) -> None:
                self._base = base
                self.kind = getattr(base, "kind", None)
                self.variant = getattr(base, "variant", None)
                self.dtype = getattr(base, "dtype", "bf16")
                self.shape = shape_ov if shape_ov is not None else getattr(base, "shape", {})
                self.launch = getattr(base, "launch", None)
                self.transfer = xfer_ov if xfer_ov is not None else getattr(base, "transfer", None)
                self.attributes = attrs_ov if attrs_ov is not None else getattr(base, "attributes", {})

        def _eff_ks(ks: Any, call_id_str: str) -> Any:
            if auto_cg_pad_m is None:
                return ks
            attrs = dict(getattr(ks, "attributes", None) or {})
            if str(attrs.get("graph_runtime_mode", "NONE") or "NONE").upper() in ("FULL", "PIECEWISE"):
                return ks
            k_s = _kind_str(ks)
            if k_s == "COMMUNICATION":
                xfer = getattr(ks, "transfer", None)
                if xfer is not None:
                    op_lo = str(getattr(xfer, "operation", "") or "").lower()
                    raw_b = int(getattr(xfer, "bytes", 0) or 0)
                    new_b = raw_b
                    if auto_cg_pad_m > m_log_total:
                        if op_lo == "all_reduce" and raw_b > 0 and raw_b % m_log_total == 0:
                            new_b = (raw_b // m_log_total) * auto_cg_pad_m
                        elif op_lo == "all_gather" and auto_cg_mode == "FULL" and raw_b > 0 and raw_b % m_log_total == 0:
                            new_b = (raw_b // m_log_total) * auto_cg_pad_m
                    attrs_new = {**attrs, "graph_runtime_mode": auto_cg_mode}
                    xfer_new = replace(xfer, bytes=new_b) if (new_b != raw_b and hasattr(xfer, "__dataclass_fields__")) else xfer
                    return _KSView(ks, attrs_ov=attrs_new, xfer_ov=xfer_new)
                return ks
            if k_s == "KV_CACHE":
                if auto_cg_mode != "FULL" or auto_cg_pad_m <= m_log_total:
                    return ks
                shp = dict(getattr(ks, "shape", None) or {})
                m_shp = {**shp, "seq_len": auto_cg_pad_m}
                return _KSView(ks, attrs_ov={**attrs, "graph_runtime_mode": "FULL", "model_input_shape": m_shp})
            if k_s == "FLASH_ATTN":
                if auto_cg_mode != "FULL":
                    return ks
                ql = list(attrs.get("q_lens") or (1,) * m_log_total)
                kvl = list(attrs.get("kv_lens") or (1,) * m_log_total)
                pad_extra = max(0, auto_cg_pad_m - len(ql))
                shp = dict(getattr(ks, "shape", None) or {})
                m_shp = {**shp, "batch": auto_cg_pad_m}
                attrs_new = {
                    **attrs,
                    "graph_runtime_mode": "FULL",
                    "model_input_shape": m_shp,
                    "model_input_q_lens": tuple(ql) + (1,) * pad_extra,
                    "model_input_kv_lens": tuple(kvl) + (1,) * pad_extra,
                }
                return _KSView(ks, attrs_ov=attrs_new)
            if auto_cg_pad_m <= m_log_total:
                return _KSView(ks, attrs_ov={**attrs, "graph_runtime_mode": auto_cg_mode})
            # 在 PIECEWISE 预填充模式下，logits-boundary-gather 之后仅保留请求数 rows (len(step_q_lens))，不随 token 桶填充
            if auto_cg_mode == "PIECEWISE" and any(
                t in call_id_str for t in ("lm-head", "target-sampler", "logits-boundary-gather")
            ):
                return ks
            shp = dict(getattr(ks, "shape", None) or {})
            m_shp = dict(shp)
            scale_num = auto_cg_pad_m
            if "m" in m_shp and int(m_shp["m"]) == m_log_total:
                m_shp["m"] = scale_num
            if "rows" in m_shp and int(m_shp["rows"]) > 0 and int(m_shp["rows"]) % m_log_total == 0:
                m_shp["rows"] = (int(m_shp["rows"]) // m_log_total) * scale_num
            if "seq_len" in m_shp and int(m_shp["seq_len"]) == m_log_total:
                m_shp["seq_len"] = scale_num
            if "tok" in m_shp and int(m_shp["tok"]) > 0 and int(m_shp["tok"]) % m_log_total == 0:
                m_shp["tok"] = (int(m_shp["tok"]) // m_log_total) * scale_num
            if "tokens" in m_shp and int(m_shp["tokens"]) == m_log_total:
                m_shp["tokens"] = scale_num
            if "elements" in m_shp and int(m_shp["elements"]) > 0 and int(m_shp["elements"]) % m_log_total == 0:
                m_shp["elements"] = (int(m_shp["elements"]) // m_log_total) * scale_num
            return _KSView(ks, attrs_ov={**attrs, "graph_runtime_mode": auto_cg_mode, "model_input_shape": m_shp})

        scored: Dict[str, Tuple[float, float, str, str, str, bool]] = {}

        # 1) 先处理跨卡集合通信调用 (rank is None)，在服务执行计划内按纯设备核口径评估
        has_tp_embed_ar = any("embedding" in c.call_id and _kind_str(c.kernel_spec) == "COMMUNICATION" for c in by_rank.get(None, ()))
        for c in by_rank.get(None, ()):
            ks = _eff_ks(c.kernel_spec, c.call_id)
            k_str = _kind_str(ks)
            if k_str == "COMMUNICATION":
                curr_u, opt_u, strat, path, s_desc = self.score_communication(ks, execution_scope="device_kernel")
            elif k_str == "MEMCPY":
                curr_u, opt_u, strat, path, s_desc = self.score_memcpy(ks)
            else:
                curr_u, opt_u, strat, path, s_desc = self.score_vector_unfused(ks, c.call_id)
            scored[c.call_id] = (curr_u, opt_u, strat, path, s_desc, False)

        # 2) 按每个 GPU rank 处理设备端计算与搬运调用
        for r_id, r_calls in sorted(by_rank.items(), key=lambda kv: (-1 if kv[0] is None else int(kv[0]))):
            if r_id is None:
                continue

            # 预扫描单卡 TP=1 首层词嵌入与 Layer 0 input-norm 融合配对，以及 Llama 复合 RoPE 算子组
            tp1_emb_gather_cid: Optional[str] = None
            tp1_l0_inorm_cid: Optional[str] = None
            has_id_widen = any(str(getattr(rc.kernel_spec, "variant", "") or "").lower() == "vllm_embedding_id_widen" for rc in r_calls)
            has_masked_emb = any(str(getattr(rc.kernel_spec, "variant", "") or "").lower() == "vllm_masked_embedding" for rc in r_calls)
            if self.execution_flavor == "compiled_cudagraph" and not has_tp_embed_ar and not has_masked_emb:
                for rc in r_calls:
                    rc_v = str(getattr(rc.kernel_spec, "variant", "") or "").lower()
                    if tp1_emb_gather_cid is None and "embedding" in rc.call_id and rc_v == "gather":
                        tp1_emb_gather_cid = rc.call_id
                    elif tp1_l0_inorm_cid is None and ":layer-0:input-norm" in rc.call_id and rc_v == "rmsnorm":
                        tp1_l0_inorm_cid = rc.call_id

            composite_rope_primary_by_layer: Dict[int, str] = {}
            composite_rope_m_by_layer: Dict[int, int] = {}
            if self.execution_flavor == "compiled_cudagraph":
                for rc in r_calls:
                    m_lr = _LAYER_RE.search(rc.call_id)
                    if not m_lr:
                        continue
                    l_no = int(m_lr.group(1))
                    tail_r = m_lr.group(2)
                    if not tail_r.startswith("rotary:"):
                        continue
                    ks_rc = _eff_ks(rc.kernel_spec, rc.call_id)
                    shp_rc = _physical_shape(ks_rc)
                    if tail_r == "rotary:cos-sin" and "rows" in shp_rc:
                        composite_rope_m_by_layer[l_no] = max(1, int(shp_rc["rows"]))
                    if l_no not in composite_rope_primary_by_layer or tail_r == "rotary:mul":
                        if composite_rope_primary_by_layer.get(l_no, "").endswith(":rotary:mul"):
                            pass
                        else:
                            composite_rope_primary_by_layer[l_no] = rc.call_id

            slot_charged = False
            idx = 0
            n_c = len(r_calls)
            while idx < n_c:
                call = r_calls[idx]
                ks = _eff_ks(call.kernel_spec, call.call_id)
                cid = call.call_id
                k_str = _kind_str(ks)
                v_str = str(getattr(ks, "variant", "") or "").lower()

                # vLLM V1 每步执行一次 _compute_slot_mapping_kernel：
                # 路径 A (TP>=2 vllm_masked_embedding)：
                if (
                    v_str == "vllm_masked_embedding"
                    and str((getattr(ks, "attributes", None) or {}).get("stage", "")) == "mask_ids"
                    and not slot_charged
                ):
                    slot_charged = True
                    sm_curr, sm_opt, sm_strat, sm_path, sm_desc = self.score_slot_mapping_once(step_q_lens)
                    if self.execution_flavor == "compiled_cudagraph":
                        scored[cid] = (sm_curr, sm_opt, sm_strat, sm_path, sm_desc, False)
                    else:
                        mk_curr, mk_opt, mk_strat, _mk_path, mk_desc = self.score_vector_unfused(ks, cid)
                        scored[cid] = (
                            round(sm_curr + mk_curr, 3),
                            round(sm_opt + mk_opt, 3),
                            f"{sm_strat} + {mk_strat}",
                            "vLLM V1 slot_mapping + TP mask_ids",
                            f"{sm_desc} + {mk_desc}",
                            False,
                        )
                    idx += 1
                    continue

                if (
                    self.execution_flavor == "compiled_cudagraph"
                    and v_str == "vllm_masked_embedding"
                    and str((getattr(ks, "attributes", None) or {}).get("stage", "")) == "mask_output"
                ):
                    scored[cid] = (0.0, 0.0, "fused_into_embedding_triton", "Inductor fused masked embedding", "fused", True)
                    idx += 1
                    continue

                # 路径 B (TP=1 vllm_embedding_id_widen + embedding gather + layer-0:input-norm)：
                if v_str == "vllm_embedding_id_widen":
                    if not slot_charged:
                        slot_charged = True
                        sm_curr, sm_opt, sm_strat, sm_path, sm_desc = self.score_slot_mapping_once(step_q_lens)
                        if self.execution_flavor == "compiled_cudagraph":
                            scored[cid] = (sm_curr, sm_opt, sm_strat, sm_path, sm_desc, False)
                        else:
                            wid_c, wid_o, wid_s, _wid_p, wid_d = self.score_vector_unfused(ks, cid)
                            scored[cid] = (
                                round(sm_curr + wid_c, 3),
                                round(sm_opt + wid_o, 3),
                                f"{sm_strat} + {wid_s}",
                                "vLLM V1 slot_mapping + TP1 embed_id_widen",
                                f"{sm_desc} + {wid_d}",
                                False,
                            )
                    else:
                        scored[cid] = (0.0, 0.0, "fused_into_embedding_rmsnorm_triton", "Inductor fused embedding", "fused", True)
                    idx += 1
                    continue

                if (
                    tp1_emb_gather_cid is not None
                    and tp1_l0_inorm_cid is not None
                    and cid == tp1_emb_gather_cid
                ):
                    er_c, er_o, er_st, er_p, er_d = self.score_inductor_embedding_rmsnorm(ks)
                    if not slot_charged and not has_id_widen:
                        slot_charged = True
                        sm_curr, sm_opt, sm_strat, _sm_p, sm_desc = self.score_slot_mapping_once(step_q_lens)
                        scored[cid] = (
                            round(er_c + sm_curr, 3),
                            round(er_o + sm_opt, 3),
                            f"{er_st} + {sm_strat}",
                            er_p,
                            f"{er_d} + {sm_desc}",
                            False,
                        )
                    else:
                        scored[cid] = (er_c, er_o, er_st, er_p, er_d, False)
                    idx += 1
                    continue

                if (
                    tp1_emb_gather_cid is not None
                    and tp1_l0_inorm_cid is not None
                    and cid == tp1_l0_inorm_cid
                ):
                    scored[cid] = (
                        0.0,
                        0.0,
                        "fused_into_embedding_rmsnorm_triton",
                        "Inductor fused embedding + L0 RMSNorm",
                        "fused",
                        True,
                    )
                    idx += 1
                    continue

                # Compiled 模式下：层内 {k-norm, q-norm} (任意先后顺序) + rotary 融合为 4 核 Triton QK-Norm+RoPE 组
                if self.execution_flavor == "compiled_cudagraph" and idx + 2 < n_c:
                    c1_id = r_calls[idx + 1].call_id
                    c2_id = r_calls[idx + 2].call_id
                    is_k0_q1 = (":k-norm" in cid and ":q-norm" in c1_id)
                    is_q0_k1 = (":q-norm" in cid and ":k-norm" in c1_id)
                    if (is_k0_q1 or is_q0_k1) and c2_id.endswith(":rotary"):
                        ks_rot = _eff_ks(r_calls[idx + 2].kernel_spec, c2_id)
                        m_graph = max(1, int(_physical_shape(ks_rot).get("seq_len", 1)))
                        k_res, q_res, rot_res = self.score_inductor_qk_norm_rope_group(m_graph)
                        if is_k0_q1:
                            scored[cid] = (*k_res, False)
                            scored[c1_id] = (*q_res, False)
                        else:
                            scored[cid] = (*q_res, False)
                            scored[c1_id] = (*k_res, False)
                        scored[c2_id] = (*rot_res, False)
                        idx += 3
                        continue

                # Compiled 模式下：无 QK-Norm 的 Llama3 复合 RoPE 子图 (:layer-L:rotary:*) 或独立 :rotary 核映射至 Inductor Triton RoPE
                if self.execution_flavor == "compiled_cudagraph":
                    m_lr_cur = _LAYER_RE.search(cid)
                    if m_lr_cur and m_lr_cur.group(2).startswith("rotary:"):
                        l_cur = int(m_lr_cur.group(1))
                        if composite_rope_primary_by_layer.get(l_cur) == cid:
                            m_rot_c = composite_rope_m_by_layer.get(
                                l_cur, auto_cg_pad_m if auto_cg_pad_m is not None else m_log_total
                            )
                            sr_res = self.score_inductor_standalone_rope(m_rot_c)
                            scored[cid] = (*sr_res, False)
                        else:
                            scored[cid] = (
                                0.0,
                                0.0,
                                "fused_into_inductor_rope_triton",
                                "Inductor fused Llama3 RoPE",
                                "fused",
                                True,
                            )
                        idx += 1
                        continue
                    if v_str in ("rotary", "rope") and not self.has_qk_norm:
                        shp_r = _physical_shape(ks)
                        m_rot_s = max(1, int(shp_r.get("seq_len", m_log_total)))
                        sr_res = self.score_inductor_standalone_rope(
                            m_rot_s,
                            hq=int(shp_r.get("num_query_heads", self.model_num_q_heads)),
                            hkv=int(shp_r.get("num_kv_heads", self.model_num_kv_heads)),
                            d_head=int(shp_r.get("head_dim", self.model_head_dim)),
                        )
                        scored[cid] = (*sr_res, False)
                        idx += 1
                        continue

                # 稀疏专家分组矩阵乘 FUSED_MOE (w1 / w2)
                if k_str == "FUSED_MOE":
                    moe_res = self.score_fused_moe(ks)
                    scored[cid] = (*moe_res, False)
                    idx += 1
                    continue

                # Split-K GEMM (:0 GEMM + :1 VECTOR/gemm_reduce) 成对评分，消除重复计费
                if k_str == "GEMM":
                    nxt_call = r_calls[idx + 1] if idx + 1 < n_c else None
                    nxt_is_red = (
                        nxt_call is not None
                        and _kind_str(nxt_call.kernel_spec) == "VECTOR"
                        and str(getattr(nxt_call.kernel_spec, "variant", "") or "").lower() == "gemm_reduce"
                    )
                    g_res, red_res = self.score_gemm_or_splitk_pair(
                        ks,
                        _eff_ks(nxt_call.kernel_spec, nxt_call.call_id) if nxt_is_red and nxt_call is not None else None,
                    )
                    scored[cid] = (*g_res, False)
                    if nxt_is_red and red_res is not None and nxt_call is not None:
                        scored[nxt_call.call_id] = (*red_res, False)
                        idx += 2
                        continue
                    idx += 1
                    continue

                # FlashAttention (含 Decode + Combine 成对评分)
                if k_str == "FLASH_ATTN":
                    nxt_call = r_calls[idx + 1] if idx + 1 < n_c else None
                    nxt_is_comb = (
                        nxt_call is not None
                        and _kind_str(nxt_call.kernel_spec) == "FLASH_ATTN"
                        and str(getattr(nxt_call.kernel_spec, "variant", "") or "").lower() == "combine"
                    )
                    fa_res, comb_res = self.score_flash_attn(
                        ks,
                        _eff_ks(nxt_call.kernel_spec, nxt_call.call_id) if nxt_is_comb and nxt_call is not None else None,
                    )
                    scored[cid] = (*fa_res, False)
                    if nxt_is_comb and comb_res is not None and nxt_call is not None:
                        scored[nxt_call.call_id] = (*comb_res, False)
                        idx += 2
                        continue
                    idx += 1
                    continue

                if k_str == "KV_CACHE":
                    kv_res = self.score_kv_cache_write(ks, is_prefill_or_mixed=has_prefill_attn)
                    scored[cid] = (*kv_res, False)
                    idx += 1
                    continue

                if k_str == "MEMCPY":
                    mc_res = self.score_memcpy(ks)
                    scored[cid] = (*mc_res, False)
                    idx += 1
                    continue

                if k_str == "COMMUNICATION":
                    cm_res = self.score_communication(ks, execution_scope="device_kernel")
                    scored[cid] = (*cm_res, False)
                    idx += 1
                    continue

                vec_res = self.score_vector_unfused(ks, cid)
                scored[cid] = (*vec_res, False)
                idx += 1

        # 构造返回给 Uni3Sim ExecutionResourceCalendar 的 KernelPrediction 字典与遥测快照
        predictions: Dict[str, Any] = {}
        trace_records: List[BridgedCallRecord] = []

        # 检查是否存在 block_repeats（若层被折叠，按 repeat_count 展开记入统计）
        repeat_mult_by_call: Dict[str, int] = {}
        for rep in getattr(plan, "block_repeats", ()) or ():
            r_cnt = max(1, int(getattr(rep, "repeat_count", 1)))
            for rep_cid in getattr(rep, "call_ids", ()):
                repeat_mult_by_call[str(rep_cid)] = r_cnt

        for call in ordered_calls:
            cid = call.call_id
            curr_u, opt_u, strat, path, s_desc, absorbed = scored[cid]
            ks = call.kernel_spec
            k_str = _kind_str(ks)
            v_str = str(getattr(ks, "variant", "") or "")
            grp = "communication" if k_str == "COMMUNICATION" else ("memory" if k_str == "MEMCPY" else "compute")
            predictions[cid] = prediction_constructor(max(0.0, curr_u) * 1e-6, grp, 0.0)

            if self.record_step_traces and getattr(call, "rank", None) in (0, None):
                fam, _lidx, short_lbl = classify_uni3sim_call_family(cid, k_str, v_str)
                mult = repeat_mult_by_call.get(cid, 1)
                sub_x = round(curr_u / max(0.05, opt_u), 2) if (not absorbed and curr_u > 0.0) else 1.0
                rec = BridgedCallRecord(
                    call_id=cid,
                    rank=getattr(call, "rank", None),
                    kind=k_str,
                    variant=v_str,
                    family=fam,
                    op_label=short_lbl,
                    shape_summary=s_desc,
                    t_curr_us=round(curr_u, 3),
                    t_opt_us=round(opt_u, 3),
                    suboptimality_x=sub_x,
                    optimal_strategy=strat,
                    pathway=path,
                    absorbed_into_fused=absorbed,
                )
                for _ in range(mult):
                    trace_records.append(rec)

        if self.record_step_traces:
            self.step_traces.append(
                StepBridgeTrace(
                    execution_flavor=self.execution_flavor,
                    total_calls=len(ordered_calls),
                    rank0_and_comm_records=trace_records,
                )
            )
        return predictions


@contextmanager
def patch_uni3sim_kernel_predictor(
    predictor: Uni3SimC550Predictor,
    uni3sim_root: Optional[Path] = None,
):
    """在内存态非侵入式挂钩 Uni3Sim 的 `predict_kernel_plan`，退出上下文后完整恢复。"""
    _activate_uni3sim_path(uni3sim_root)
    import src.serving.execution as exec_mod
    import src.serving.kernel_lowering.kernel_predict as kp_mod

    orig_exec_fn = exec_mod.predict_kernel_plan
    orig_kp_fn = kp_mod.predict_kernel_plan

    def _hooked_predict_kernel_plan(plan, hardware_by_id, method="midlayer", memo=None):
        del hardware_by_id, method, memo
        return predictor.predict_plan(plan)

    exec_mod.predict_kernel_plan = _hooked_predict_kernel_plan
    kp_mod.predict_kernel_plan = _hooked_predict_kernel_plan
    try:
        yield predictor
    finally:
        exec_mod.predict_kernel_plan = orig_exec_fn
        kp_mod.predict_kernel_plan = orig_kp_fn


@contextmanager
def patch_uni3sim_naive_clock_scale(
    scale: float = NAIVE_CLOCK_SCALE_C500_TO_C550,
    uni3sim_root: Optional[Path] = None,
):
    """在内存态对原生 Uni3Sim C500 核级预测耗时施加恒定核心频比系数 (`1125/1371`)，保证开环泊松到达下虚拟时钟与排队状态因果一致。"""
    _activate_uni3sim_path(uni3sim_root)
    from src.kernel.kernel_spec import KernelPrediction
    import src.serving.execution as exec_mod
    import src.serving.kernel_lowering.kernel_predict as kp_mod

    orig_exec_fn = exec_mod.predict_kernel_plan
    orig_kp_fn = kp_mod.predict_kernel_plan
    s = float(scale)

    def _scaled_predict_kernel_plan(plan, hardware_by_id, method="midlayer", memo=None):
        raw_preds = orig_kp_fn(plan, hardware_by_id, method=method, memo=memo)
        return {
            cid: KernelPrediction(
                t_total_s=float(p.t_total_s) * s,
                t_per_group={k: float(v) * s for k, v in p.t_per_group.items()},
                t_launch_s=float(p.t_launch_s) * s,
                bottleneck_group=p.bottleneck_group,
                t_per_resource={k: float(v) * s for k, v in p.t_per_resource.items()},
            )
            for cid, p in raw_preds.items()
        }

    exec_mod.predict_kernel_plan = _scaled_predict_kernel_plan
    kp_mod.predict_kernel_plan = _scaled_predict_kernel_plan
    try:
        yield
    finally:
        exec_mod.predict_kernel_plan = orig_exec_fn
        kp_mod.predict_kernel_plan = orig_kp_fn


# ---------------------------------------------------------------------------
# 纯 CPU vLLM V1 连续批处理 + Chunked Prefill + Paged KV 确定性调度器后端
# ---------------------------------------------------------------------------


@dataclass
class _SharedPrefixGroupState:
    group_id: str
    shared_prefix_tokens: int
    allocated_blocks: int = 0
    computed_tokens: int = 0
    ref_count: int = 0
    last_touch_step: int = 0
    pioneer_req_id: Optional[str] = None


@dataclass
class _TrackedRequestState:
    request: Any
    admitted_at_s: float
    computed_tokens: int = 0
    emitted_tokens: int = 0
    allocated_blocks: int = 0
    high_watermark_tokens: int = 0
    resumed_from_preemption: bool = False
    ever_preempted: bool = False
    shared_group_id: Optional[str] = None
    shared_prefix_tokens: int = 0
    reused_shared_blocks: int = 0
    attached_shared_group: Optional[str] = None


class DeterministicVLLMV1Backend:
    """遵循 `uni3sim` `SchedulerBackend` 协议的纯 CPU 确定性 vLLM V1 调度器。

    完整实现：
    1. FCFS 连续批处理队列 (`waiting` + `running`) 与 `max_requests` 并发槽限制；
    2. `max_batched_tokens` (如 `8192`) 分块预填充 (Chunked Prefill) 与 Decode 混批调度；
    3. `block_size=16` Paged KV 物理块容量计数、按需追加分配、完成释放与显存不足抢占重算
       （含 Decode 中途抢占后完整重算 `prompt_tokens + emitted_tokens` 历史序列及多块分片重算水位线跟踪）；
    4. `enable_prefix_caching` 开关与同 `prefix_group` 共享前缀物理块引用计数复用及 LRU 无引用淘汰；
    5. 可选绑定 `SchedulerHostProfile` 提供 `scheduler_plan_cpu_s` 与 `scheduler_update_cpu_s`。
    """

    def __init__(
        self,
        config: Any,
        *,
        scheduler_host_profile: Optional[Any] = None,
        uni3sim_root: Optional[Path] = None,
        enable_prefix_caching: bool = True,
        shared_prefix_groups: Optional[Mapping[str, Tuple[str, int]]] = None,
        reserve_vllm_null_block: bool = False,
    ) -> None:
        self.config = config
        self.scheduler_host_profile = scheduler_host_profile
        self._uni3sim_root = uni3sim_root
        self.enable_prefix_caching = bool(enable_prefix_caching)
        self._shared_prefix_spec_by_req: Dict[str, Tuple[str, int]] = (
            {str(k): (str(v[0]), max(0, int(v[1]))) for k, v in shared_prefix_groups.items()}
            if shared_prefix_groups
            else {}
        )
        self._shared_groups: Dict[str, _SharedPrefixGroupState] = {}
        self.reserve_vllm_null_block = bool(reserve_vllm_null_block)
        self._reserved_null_blocks: int = 1 if (self.reserve_vllm_null_block and int(config.num_kv_blocks) > 1) else 0
        self._waiting: deque[_TrackedRequestState] = deque()
        self._running: List[_TrackedRequestState] = []
        self._in_flight_steps: int = 0
        self._in_flight_finished_states: List[_TrackedRequestState] = []
        self._in_flight_prefix_advances: List[Tuple[_TrackedRequestState, int]] = []
        self._step_counter: int = 0
        self._used_kv_blocks: int = self._reserved_null_blocks
        self.peak_used_kv_blocks: int = self._used_kv_blocks
        self._closed: bool = False
        self.preemption_count: int = 0

    @property
    def free_kv_blocks(self) -> int:
        return self.config.num_kv_blocks - self._used_kv_blocks

    @property
    def cached_prefix_kv_blocks(self) -> int:
        return sum(g.allocated_blocks for g in self._shared_groups.values())

    @property
    def unreferenced_cached_prefix_kv_blocks(self) -> int:
        return sum(g.allocated_blocks for g in self._shared_groups.values() if g.ref_count == 0)

    def _blocks_for_tokens(self, token_count: int) -> int:
        if token_count <= 0:
            return 0
        bs = self.config.kv_block_size_tokens
        return (int(token_count) + bs - 1) // bs

    def _detach_shared_group(self, st: _TrackedRequestState) -> None:
        if st.attached_shared_group is not None:
            grp = self._shared_groups.get(st.attached_shared_group)
            if grp is not None:
                grp.ref_count = max(0, grp.ref_count - 1)
            st.attached_shared_group = None

    def _free_request_blocks(self, st: _TrackedRequestState) -> None:
        if st.allocated_blocks > 0:
            self._used_kv_blocks -= st.allocated_blocks
            if self._used_kv_blocks < self._reserved_null_blocks:
                raise RuntimeError("KV block accounting underflow")
            st.allocated_blocks = 0
        self._detach_shared_group(st)

    def _evict_unreferenced_prefix_groups(self, needed_blocks: int, exclude_group: Optional[str] = None) -> None:
        if self.free_kv_blocks >= needed_blocks:
            return
        candidates = sorted(
            (g for g in self._shared_groups.values() if g.ref_count == 0 and g.allocated_blocks > 0 and g.group_id != exclude_group),
            key=lambda g: g.last_touch_step,
        )
        for grp in candidates:
            if self.free_kv_blocks >= needed_blocks:
                break
            self._used_kv_blocks -= grp.allocated_blocks
            grp.allocated_blocks = 0
            grp.computed_tokens = 0
            grp.pioneer_req_id = None

    def _shared_cap_blocks(self, st: _TrackedRequestState) -> int:
        if not self.enable_prefix_caching or st.shared_group_id is None or st.shared_prefix_tokens <= 0:
            return 0
        return max(0, int(st.reused_shared_blocks))

    def _try_ensure_blocks(self, st: _TrackedRequestState, target_tokens: int) -> bool:
        needed_total = self._blocks_for_tokens(target_tokens)
        cap_shared = self._shared_cap_blocks(st)
        if cap_shared > 0 and st.shared_group_id is not None:
            grp = self._shared_groups[st.shared_group_id]
            needed_shared = min(needed_total, cap_shared)
            needed_priv = max(0, needed_total - cap_shared)
            delta_shared = max(0, needed_shared - grp.allocated_blocks)
            delta_priv = max(0, needed_priv - st.allocated_blocks)
            total_delta = delta_shared + delta_priv
            if total_delta <= 0:
                if st.attached_shared_group is None and needed_shared > 0:
                    grp.ref_count += 1
                    st.attached_shared_group = grp.group_id
                grp.last_touch_step = self._step_counter
                return True
            if total_delta > self.free_kv_blocks:
                self._evict_unreferenced_prefix_groups(total_delta, exclude_group=grp.group_id)
            if total_delta <= self.free_kv_blocks:
                self._used_kv_blocks += total_delta
                self.peak_used_kv_blocks = max(self.peak_used_kv_blocks, self._used_kv_blocks)
                grp.allocated_blocks = max(grp.allocated_blocks, needed_shared)
                grp.last_touch_step = self._step_counter
                if st.attached_shared_group is None and needed_shared > 0:
                    grp.ref_count += 1
                    st.attached_shared_group = grp.group_id
                st.allocated_blocks = max(st.allocated_blocks, needed_priv)
                return True
            return False

        delta = needed_total - st.allocated_blocks
        if delta <= 0:
            return True
        if delta > self.free_kv_blocks:
            self._evict_unreferenced_prefix_groups(delta)
        if delta <= self.free_kv_blocks:
            self._used_kv_blocks += delta
            self.peak_used_kv_blocks = max(self.peak_used_kv_blocks, self._used_kv_blocks)
            st.allocated_blocks = needed_total
            return True
        return False

    def _advance_shared_group_computed(self, st: _TrackedRequestState, target_kv_tokens: int) -> None:
        cap_shared = self._shared_cap_blocks(st)
        if cap_shared <= 0 or st.shared_group_id is None:
            return
        bs = int(self.config.kv_block_size_tokens)
        grp = self._shared_groups[st.shared_group_id]
        aligned_done = min(cap_shared * bs, (int(target_kv_tokens) // bs) * bs)
        if aligned_done > grp.computed_tokens:
            grp.computed_tokens = aligned_done
            grp.last_touch_step = self._step_counter

    def _preempt_state(self, st: _TrackedRequestState, preempted_ids: List[str]) -> None:
        st.high_watermark_tokens = max(st.high_watermark_tokens, st.computed_tokens)
        self._free_request_blocks(st)
        if st.shared_group_id is not None and st.shared_group_id in self._shared_groups:
            grp = self._shared_groups[st.shared_group_id]
            if grp.pioneer_req_id == st.request.request_id and grp.ref_count == 0 and grp.computed_tokens < grp.shared_prefix_tokens:
                self._used_kv_blocks -= grp.allocated_blocks
                grp.allocated_blocks = 0
                grp.computed_tokens = 0
                grp.pioneer_req_id = None
        st.reused_shared_blocks = 0
        st.computed_tokens = 0
        st.resumed_from_preemption = True
        st.ever_preempted = True
        preempted_ids.append(st.request.request_id)
        self._waiting.appendleft(st)
        self.preemption_count += 1

    def add_request(self, request: Any) -> None:
        if self._closed:
            raise RuntimeError("Cannot add request to closed DeterministicVLLMV1Backend")
        rid = str(request.request_id)
        grp_id: Optional[str] = None
        grp_toks: int = 0
        if rid in self._shared_prefix_spec_by_req:
            grp_id, grp_toks = self._shared_prefix_spec_by_req[rid]
        else:
            attr_g = getattr(request, "shared_prefix_group", None)
            attr_t = int(getattr(request, "shared_prefix_tokens", 0) or 0)
            if attr_g is not None and attr_t > 0:
                grp_id, grp_toks = str(attr_g), attr_t
        if grp_id is not None and grp_toks > 0:
            bs = int(self.config.kv_block_size_tokens)
            aligned_shared = min(max(0, int(request.input_tokens)), grp_toks)
            aligned_shared = (aligned_shared // bs) * bs
            if aligned_shared > 0:
                grp = self._shared_groups.get(grp_id)
                if grp is None:
                    init_warm = 0
                    if self.enable_prefix_caching and int(getattr(request, "prefix_hit_tokens", 0) or 0) > 0:
                        init_warm = min(
                            aligned_shared,
                            (int(request.prefix_hit_tokens) // bs) * bs,
                        )
                    self._shared_groups[grp_id] = _SharedPrefixGroupState(
                        group_id=grp_id,
                        shared_prefix_tokens=aligned_shared,
                        computed_tokens=init_warm,
                    )
                else:
                    grp.shared_prefix_tokens = max(grp.shared_prefix_tokens, aligned_shared)
                grp_toks = aligned_shared
            else:
                grp_id = None
                grp_toks = 0

        st = _TrackedRequestState(
            request=request,
            admitted_at_s=float(request.arrival_time_s),
            shared_group_id=grp_id,
            shared_prefix_tokens=grp_toks,
        )
        self._waiting.append(st)

    def add_requests(self, requests: Tuple[Any, ...]) -> None:
        for req in requests:
            self.add_request(req)

    def has_work(self) -> bool:
        return bool(self._waiting or self._running)

    def scheduler_update_cpu_s(self, step: Any, timing_mode: str) -> float:
        if (
            timing_mode == "device_plus_launch_plus_scheduler"
            and self.scheduler_host_profile is not None
        ):
            return float(self.scheduler_host_profile.service_time_s(step.schedule, "update"))
        return 0.0

    def plan_step(self, virtual_time_s: float) -> Optional[Any]:
        del virtual_time_s
        if not self.has_work():
            return None
        if self._in_flight_steps >= self.config.scheduler_pipeline_depth:
            return None
        # 当 pipeline_depth > 1 且采用无状态步间推进时，保持单步在途以确保 KV 进度严格因果一致
        if self._in_flight_steps > 0:
            return None

        _activate_uni3sim_path(self._uni3sim_root)
        from src.serving.schedule.backend_protocol import scheduler_effective_prefix_hit_tokens
        from src.serving.schedule.schedule_step import BackendStep, ScheduleStep, ScheduledRequest

        budget = int(self.config.max_batched_tokens)
        bs = int(self.config.kv_block_size_tokens)
        scheduled_reqs: List[Any] = []
        generated_map: Dict[str, int] = {}
        finished_ids: List[str] = []
        finished_states: List[_TrackedRequestState] = []
        in_flight_prefix_advances: List[Tuple[_TrackedRequestState, int]] = []
        preempted_ids: List[str] = []

        # 1) 优先调度已在 running 列表中的请求（与 vLLM V1 Scheduler.schedule 一致）
        idx = 0
        next_running: List[_TrackedRequestState] = []
        while idx < len(self._running):
            st = self._running[idx]
            if budget <= 0:
                next_running.append(st)
                idx += 1
                continue

            req = st.request
            prompt_len = int(req.input_tokens)
            total_seq_tokens = prompt_len + st.emitted_tokens
            rem_seq = max(1, total_seq_tokens - st.computed_tokens)
            step_toks = min(rem_seq, budget)
            target_kv_tokens = st.computed_tokens + step_toks

            # 若追加 KV 块不足，按 vLLM V1 LIFO 规则从队尾抢占低优先级请求释放块
            preempted_self = False
            while not self._try_ensure_blocks(st, target_kv_tokens):
                if len(self._running) - 1 > idx:
                    victim = self._running.pop()
                    self._preempt_state(victim, preempted_ids)
                else:
                    self._preempt_state(st, preempted_ids)
                    preempted_self = True
                    break

            if preempted_self:
                idx += 1
                continue

            budget -= step_toks
            prev_computed = st.computed_tokens
            st.computed_tokens = target_kv_tokens
            if st.shared_group_id is not None and st.reused_shared_blocks > 0:
                in_flight_prefix_advances.append((st, target_kv_tokens))
            in_toks = max(0, min(prompt_len, target_kv_tokens) - prev_computed)
            out_toks = step_toks - in_toks
            phase = "prefill" if (in_toks > 0 or step_toks > 1) else "decode"
            recomp = max(0, min(st.high_watermark_tokens, target_kv_tokens) - prev_computed)
            reached_seq_end = target_kv_tokens >= total_seq_tokens
            raw_out = 1 if reached_seq_end else 0
            emit = 1 if (reached_seq_end and int(req.output_tokens) > st.emitted_tokens) else 0

            sr = ScheduledRequest(
                request_id=req.request_id,
                phase=phase,
                input_tokens=in_toks,
                output_tokens=out_toks,
                computed_tokens=prev_computed,
                recomputed_tokens=recomp,
                resumed_from_preemption=st.resumed_from_preemption,
                raw_model_output_tokens=raw_out,
            )
            st.resumed_from_preemption = False
            st.high_watermark_tokens = max(st.high_watermark_tokens, target_kv_tokens)
            st.emitted_tokens += emit
            scheduled_reqs.append(sr)
            generated_map[req.request_id] = emit

            if st.emitted_tokens >= int(req.output_tokens) and reached_seq_end:
                finished_ids.append(req.request_id)
                finished_states.append(st)
            else:
                next_running.append(st)
            idx += 1

        # 2) 仅在当前步未发生 running 抢占时，在剩余 token 预算与请求槽内按 FIFO 准入 waiting 队列
        if not preempted_ids:
            while (
                self._waiting
                and budget > 0
                and (len(next_running) + len(finished_ids)) < int(self.config.max_requests)
            ):
                cand = self._waiting[0]
                req = cand.request
                prompt_len = int(req.input_tokens)
                is_new_pioneer = False
                if not self.enable_prefix_caching or cand.ever_preempted:
                    eff_hit = 0
                    trace_hit = 0
                    cand.reused_shared_blocks = 0
                elif cand.shared_group_id is not None and cand.shared_group_id in self._shared_groups:
                    grp = self._shared_groups[cand.shared_group_id]
                    max_reusable = min(prompt_len - 1, cand.shared_prefix_tokens, grp.computed_tokens)
                    eff_hit = max(0, (max_reusable // bs) * bs)
                    trace_hit = max(int(req.prefix_hit_tokens), eff_hit) if eff_hit > 0 else 0
                    is_new_pioneer = grp.pioneer_req_id is None
                    cand.reused_shared_blocks = (
                        max(0, int(cand.shared_prefix_tokens) // bs) if is_new_pioneer else (eff_hit // bs)
                    )
                else:
                    eff_hit = scheduler_effective_prefix_hit_tokens(req, bs)
                    trace_hit = int(req.prefix_hit_tokens)
                    cand.reused_shared_blocks = 0

                base_computed = eff_hit if cand.computed_tokens == 0 else cand.computed_tokens
                total_seq_tokens = prompt_len + cand.emitted_tokens
                rem_seq = max(1, total_seq_tokens - base_computed)
                step_toks = min(rem_seq, budget)
                target_kv_tokens = base_computed + step_toks

                if not self._try_ensure_blocks(cand, target_kv_tokens):
                    cand.reused_shared_blocks = 0
                    # 当前 HBM 空闲块不足以容纳新请求首块，留待在跑请求释放后再准入
                    break

                if is_new_pioneer and cand.shared_group_id is not None:
                    self._shared_groups[cand.shared_group_id].pioneer_req_id = req.request_id

                self._waiting.popleft()
                budget -= step_toks
                cand.computed_tokens = target_kv_tokens
                if cand.shared_group_id is not None and cand.reused_shared_blocks > 0:
                    in_flight_prefix_advances.append((cand, target_kv_tokens))
                in_toks = max(0, min(prompt_len, target_kv_tokens) - base_computed)
                out_toks = step_toks - in_toks
                phase = "prefill" if (in_toks > 0 or step_toks > 1) else "decode"
                recomp = max(0, min(cand.high_watermark_tokens, target_kv_tokens) - base_computed)
                reached_seq_end = target_kv_tokens >= total_seq_tokens
                raw_out = 1 if reached_seq_end else 0
                emit = 1 if (reached_seq_end and int(req.output_tokens) > cand.emitted_tokens) else 0

                sr = ScheduledRequest(
                    request_id=req.request_id,
                    phase=phase,
                    input_tokens=in_toks,
                    output_tokens=out_toks,
                    computed_tokens=base_computed,
                    recomputed_tokens=recomp,
                    resumed_from_preemption=cand.resumed_from_preemption,
                    trace_prefix_hit_tokens=trace_hit,
                    scheduler_prefix_hit_tokens=eff_hit,
                    raw_model_output_tokens=raw_out,
                )
                cand.resumed_from_preemption = False
                cand.high_watermark_tokens = max(cand.high_watermark_tokens, target_kv_tokens)
                cand.emitted_tokens += emit
                scheduled_reqs.append(sr)
                generated_map[req.request_id] = emit

                if cand.emitted_tokens >= int(req.output_tokens) and reached_seq_end:
                    finished_ids.append(req.request_id)
                    finished_states.append(cand)
                else:
                    next_running.append(cand)

        if not scheduled_reqs:
            raise RuntimeError(
                f"Scheduler made no progress: waiting={len(self._waiting)}, "
                f"free_kv_blocks={self.free_kv_blocks}/{self.config.num_kv_blocks}"
            )

        self._running = next_running

        step_id = f"step-{self._step_counter:04d}"
        self._step_counter += 1
        sched = ScheduleStep(
            step_id=step_id,
            pool_name=self.config.pool_name,
            requests=tuple(scheduled_reqs),
            finished_request_ids=tuple(finished_ids),
            preempted_request_ids=tuple(preempted_ids),
            attention_kv_layout="paged_varlen",
        )
        plan_cpu_s = (
            float(self.scheduler_host_profile.service_time_s(sched, "plan"))
            if self.scheduler_host_profile is not None
            else 0.0
        )
        total_toks = sched.token_count
        b_step = BackendStep(
            schedule=sched,
            generated_tokens=generated_map,
            scheduler_plan_cpu_s=plan_cpu_s,
            embedding_token_ids=(1,) * total_toks,
            embedding_token_source="vllm_length_only_simulation",
        )
        self._in_flight_finished_states = finished_states
        self._in_flight_prefix_advances = in_flight_prefix_advances
        self._in_flight_steps += 1
        return b_step

    def complete_step(self, step: Any, virtual_time_s: float) -> float:
        del virtual_time_s
        if self._in_flight_steps <= 0:
            raise RuntimeError("complete_step called with no in-flight step")
        self._in_flight_steps -= 1
        if self._in_flight_prefix_advances:
            for st_adv, tgt_kv in self._in_flight_prefix_advances:
                if not st_adv.ever_preempted:
                    self._advance_shared_group_computed(st_adv, tgt_kv)
            self._in_flight_prefix_advances = []
        if self._in_flight_finished_states:
            for st_fin in self._in_flight_finished_states:
                self._free_request_blocks(st_fin)
            self._in_flight_finished_states = []
        if self.scheduler_host_profile is not None:
            return float(self.scheduler_host_profile.service_time_s(step.schedule, "update"))
        return 0.0

    def close(self) -> None:
        self._closed = True


class ReplayScheduleBackend:
    """严格复现已有 `ScheduleTrace` 调度步序列的回放后端，按真实请求到达因果门控弹出步骤以支持 `Simulation.run()` 全链路回放。"""

    def __init__(
        self,
        config: Any,
        steps: Sequence[Any],
        *,
        scheduler_host_profile: Optional[Any] = None,
    ) -> None:
        self.config = config
        self._steps: deque[Any] = deque(steps)
        self.scheduler_host_profile = scheduler_host_profile
        self._admitted_ids: set[str] = set()
        self._in_flight: int = 0

    def add_request(self, request: Any) -> None:
        self._admitted_ids.add(str(request.request_id))

    def add_requests(self, requests: Tuple[Any, ...]) -> None:
        for req in requests:
            self.add_request(req)

    def _next_step_ready(self) -> bool:
        if not self._steps:
            return False
        nxt = self._steps[0]
        return all(str(sr.request_id) in self._admitted_ids for sr in nxt.schedule.requests)

    def has_work(self) -> bool:
        return self._next_step_ready()

    def scheduler_update_cpu_s(self, step: Any, timing_mode: str) -> float:
        if (
            timing_mode == "device_plus_launch_plus_scheduler"
            and self.scheduler_host_profile is not None
        ):
            return float(self.scheduler_host_profile.service_time_s(step.schedule, "update"))
        return 0.0

    def plan_step(self, virtual_time_s: float) -> Optional[Any]:
        del virtual_time_s
        if not self._next_step_ready() or self._in_flight > 0:
            return None
        self._in_flight += 1
        return self._steps.popleft()

    def complete_step(self, step: Any, virtual_time_s: float) -> float:
        del virtual_time_s
        self._in_flight = max(0, self._in_flight - 1)
        if self.scheduler_host_profile is not None:
            return float(self.scheduler_host_profile.service_time_s(step.schedule, "update"))
        return 0.0

    def close(self) -> None:
        if self._steps:
            missing = sorted(
                {str(sr.request_id) for sr in self._steps[0].schedule.requests} - self._admitted_ids
            )
            raise RuntimeError(
                f"ReplayScheduleBackend closed with {len(self._steps)} unconsumed step(s); missing arrivals={missing}"
            )


# ---------------------------------------------------------------------------
# 纯 CPU KV 容量解析与 C550 1371 MHz HWSpec 构造助手
# ---------------------------------------------------------------------------


def resolve_qwen3_32b_tp2_kv_capacity(
    uni3sim_root: Optional[Path] = None,
    profile_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """不依赖本地 `vllm` Python 包，按 `uni3sim` `qwen3-32b.json` 运行时显存策略精确解析 TP=2 Paged KV 块数。

    同时给出 `gpu_memory_utilization=0.80`（`Uni3Sim` 运行时策略绑定值）与 `0.90`（`vLLM` CLI 默认值）
    在标称 `64 GiB` (`68.72 GB`) 及 `.110` C550 操作系统可见显存 (`67.58 GB` / `62.94 GiB`) 下的块容量。
    """
    import json

    root = _activate_uni3sim_path(uni3sim_root)
    from src.kernel.hardware_spec import HWSpec
    from src.serving.deployment.deployment_config import ParallelConfig
    from src.serving.kv_cache.kv_capacity import (
        load_runtime_memory_policy,
        resolve_debug_kv_capacity_plan,
    )
    from src.serving.kv_cache.model_residency import model_rank_residencies
    from src.serving.workload.model_config import load_model_config

    model = load_model_config(root / "configs/model/qwen3-32b.json")
    hw = HWSpec(root / "configs/hardware/metax_c500.yaml")
    policy_path = root / "configs/runtime_memory_policy/metax_c500/qwen3-32b.json"
    raw_policy_json = json.loads(policy_path.read_text(encoding="utf-8"))
    pool_json = raw_policy_json["scheduler_pools"][0]
    util_num = int(pool_json["gpu_memory_utilization"]["numerator"])
    util_den = int(pool_json["gpu_memory_utilization"]["denominator"])
    policy_util = float(util_num) / float(util_den)

    raw_policy = load_runtime_memory_policy(policy_path)
    policy = raw_policy.policy_for_pool("main") if hasattr(raw_policy, "policy_for_pool") else raw_policy
    binding = policy.binding
    kv_block_size_tokens = int(binding.kv_block_size_tokens)
    kv_bytes_per_tok_rank = model.kv_bytes_per_token_per_parallel_rank(2, 1)
    page_bytes = kv_bytes_per_tok_rank * kv_block_size_tokens

    residencies = model_rank_residencies(
        model,
        ParallelConfig(tensor_parallel_size=2),
        worker_role=binding.worker_role,
        include_mtp=False,
    )
    weight_b = int(residencies[0].weight_resident_bytes)
    reserve_b = int(policy.non_kv_reserve_bytes)

    c500_phys_bytes = int(hw.resource_by_role("dram").size_bytes)
    c500_util_bytes = int(policy.utilized_hbm_bytes(c500_phys_bytes))
    c500_avail_by_rank = [
        c500_util_bytes - int(res.weight_resident_bytes) - reserve_b
        for res in residencies
    ]
    c500_num_blocks = min(b // page_bytes for b in c500_avail_by_rank)
    plan_c500 = resolve_debug_kv_capacity_plan(
        policy.pool_name,
        kv_block_size_tokens=kv_block_size_tokens,
        kv_bytes_per_token=kv_bytes_per_tok_rank,
        num_kv_blocks=c500_num_blocks,
    )

    c550_nominal_64gib_bytes = 64 * (1024 ** 3)
    c550_64gib_util080_blocks = max(0, int(policy.utilized_hbm_bytes(c550_nominal_64gib_bytes)) - weight_b - reserve_b) // page_bytes
    c550_64gib_util090_blocks = max(0, int(c550_nominal_64gib_bytes * 9 // 10) - weight_b - reserve_b) // page_bytes

    prof_file = Path(profile_path or DEFAULT_PROFILE_PATH)
    prof_raw = json.loads(prof_file.read_text(encoding="utf-8"))
    c550_os_bytes = int(prof_raw.get("memory", {}).get("hbm_capacity_bytes", 67_581_310_402))
    c550_os_util080_blocks = max(0, (c550_os_bytes * util_num // util_den) - weight_b - reserve_b) // page_bytes
    c550_os_util090_blocks = max(0, (c550_os_bytes * 9 // 10) - weight_b - reserve_b) // page_bytes

    return {
        "policy_gpu_memory_utilization": round(policy_util, 4),
        "kv_bytes_per_token_per_rank": kv_bytes_per_tok_rank,
        "page_size_bytes_per_rank": page_bytes,
        "kv_block_size_tokens": kv_block_size_tokens,
        "uni3sim_c500_hbm_gib": round(c500_phys_bytes / (1024 ** 3), 2),
        "uni3sim_c500_num_kv_blocks": plan_c500.num_kv_blocks,
        "uni3sim_c500_max_kv_tokens": plan_c500.num_kv_blocks * kv_block_size_tokens,
        "c550_64gib_num_kv_blocks": c550_64gib_util080_blocks,
        "c550_64gib_max_kv_tokens": c550_64gib_util080_blocks * kv_block_size_tokens,
        "c550_64gib_util090_num_kv_blocks": c550_64gib_util090_blocks,
        "c550_os_visible_bytes": c550_os_bytes,
        "c550_os_visible_gib": round(c550_os_bytes / (1024 ** 3), 2),
        "c550_os_util080_num_kv_blocks": c550_os_util080_blocks,
        "c550_os_util080_max_kv_tokens": c550_os_util080_blocks * kv_block_size_tokens,
        "c550_os_util090_num_kv_blocks": c550_os_util090_blocks,
        "c550_os_util090_max_kv_tokens": c550_os_util090_blocks * kv_block_size_tokens,
        "weight_bytes_per_rank": weight_b,
        "non_kv_reserve_bytes_per_rank": reserve_b,
    }


def build_c550_1371mhz_hwspec(
    uni3sim_root: Optional[Path] = None,
    *,
    scratch_dir: Optional[Path] = None,
) -> Any:
    """构造仅提升核心频率 `sm: 1125 -> 1371 MHz`（保持 `dram: 1800 MHz` 物理显存带宽/延迟与 `metaxlink` 不变）的 `Uni3Sim` `HWSpec`。

    所有临时文件均写入工作区 `build/` 目录并在加载后立即删除，确保 `uni3sim/` 零写入。
    """
    root = _activate_uni3sim_path(uni3sim_root)
    import yaml
    from src.kernel.hardware_spec import HWSpec

    raw = yaml.safe_load((root / "configs/hardware/metax_c500.yaml").read_text(encoding="utf-8"))
    freq_ratio = float(C550_SM_CLOCK_HZ) / float(C500_SM_CLOCK_HZ)

    raw["clock_domains"]["sm"] = C550_SM_CLOCK_HZ

    cycle_bound_services = {
        "exp_dependency",
        "reciprocal_one_plus_dependency",
        "integer_div_u32_dependency",
        "integer_rem_u32_dependency",
        "integer_div_u64_dependency",
        "integer_rem_u64_dependency",
        "vector_alu_issue_slot_instruction",
        "bf16_roundtrip_pair_dependency",
        "address_multiply_add_u64_dependency",
    }

    def _patch_clock_derived_tree(node: Any) -> None:
        if isinstance(node, dict):
            rates = node.get("service_rates_per_unit_s")
            if isinstance(rates, dict):
                for k_rate in list(rates):
                    if k_rate.startswith("imcontinuous_vec4_reduce_topk") or k_rate in cycle_bound_services:
                        rates[k_rate] = float(rates[k_rate]) * freq_ratio
            setups = node.get("service_setup_time_s")
            if isinstance(setups, dict):
                for k_setup in list(setups):
                    if k_setup in cycle_bound_services:
                        setups[k_setup] = float(setups[k_setup]) / freq_ratio
            if "l2_latency_ns" in node and "dram_latency_ns" in node and "dram_miss_extra_cycles" in node:
                # L2 命中周期 (170 AP cycles) 随核心时钟域加速，而 HBM2e (dram=1800 MHz) 物理额外缺失延迟 (222.22 ns) 保持不变
                l2_cycles = float(node.get("l2_hit_latency_local_cycles", 170.0))
                orig_extra_cycles = float(node["dram_miss_extra_cycles"])
                fixed_dram_extra_ns = orig_extra_cycles / (C500_SM_CLOCK_HZ / 1e9)
                new_l2_ns = l2_cycles / (C550_SM_CLOCK_HZ / 1e9)
                node["l2_latency_ns"] = new_l2_ns
                node["dram_miss_extra_cycles"] = fixed_dram_extra_ns * (C550_SM_CLOCK_HZ / 1e9)
                node["dram_latency_ns"] = new_l2_ns + fixed_dram_extra_ns
            for v in node.values():
                _patch_clock_derived_tree(v)
        elif isinstance(node, list):
            for item in node:
                _patch_clock_derived_tree(item)

    _patch_clock_derived_tree(raw)

    out_dir = Path(scratch_dir or (Path(__file__).resolve().parents[2] / "build"))
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_yaml = out_dir / f"_tmp_metax_c550_1371mhz_{os.getpid()}.yaml"
    try:
        tmp_yaml.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        return HWSpec(tmp_yaml)
    finally:
        if tmp_yaml.exists():
            tmp_yaml.unlink()


def build_uni3sim_qwen3_32b_tp2_bundle(
    uni3sim_root: Optional[Path] = None,
    *,
    scratch_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """一键装载 Qwen3-32B TP=2 的模型配置、部署计划、Host 侧开销配置与双硬件规格 (`C500_1125` / `C550_1371`)。"""
    root = _activate_uni3sim_path(uni3sim_root)
    from src.kernel.hardware_spec import HWSpec
    from src.kernel.predictors.protobridge.adapter import development_profile_config_sha256
    from src.serving.deployment.colocated import build_colocated_plan
    from src.serving.deployment.deployment_config import (
        DeploymentConfig,
        ParallelConfig,
        WorkerPoolConfig,
    )
    from src.serving.host_timing import (
        load_host_launch_profile,
        load_host_request_path_profile,
        load_host_runtime_prepare_profile,
        load_scheduler_host_profile,
    )
    from src.serving.runtime_prepare import runtime_prepare_events
    from src.serving.workload.model_config import load_model_config
    from evaluation.serving.simulation.simulation_configuration import tensor_collective_configs

    model = load_model_config(root / "configs/model/qwen3-32b.json")
    ar_sha = development_profile_config_sha256("metax_c500", "all_reduce")
    ag_sha = development_profile_config_sha256("metax_c500", "all_gather")
    collectives = tensor_collective_configs("main", 2, "metax_c500", "protobridge", ar_sha, ag_sha)
    deployment = build_colocated_plan(
        DeploymentConfig(
            mode="colocated",
            worker_pools=(
                WorkerPoolConfig(
                    name="main",
                    role="colocated",
                    hardware_id="metax_c500",
                    parallelism=ParallelConfig(tensor_parallel_size=2),
                    ranks=(0, 1),
                    collectives=collectives,
                ),
            ),
        ),
        num_layers=model.num_hidden_layers,
        num_experts=model.num_experts,
    )
    hw_c500 = HWSpec(root / "configs/hardware/metax_c500.yaml")
    hw_c550_clock = build_c550_1371mhz_hwspec(root, scratch_dir=scratch_dir)

    hlp = load_host_launch_profile(root / "configs/host_timing/host_launch_profiles/metax_c500.json")
    hrpp = load_host_runtime_prepare_profile(
        root / "configs/host_timing/host_runtime_prepare_profiles/metax_c500_eager.json"
    )
    hrqp = load_host_request_path_profile(
        root / "configs/host_timing/host_request_path_profiles/metax_c500.json"
    )
    shp = load_scheduler_host_profile(
        root / "configs/host_timing/scheduler_host_profiles/metax_c500.json"
    )
    prepare_builder = partial(
        runtime_prepare_events,
        enabled_mechanisms=tuple(m for m, _ in hrpp.service_time_s_by_mechanism),
    )

    return {
        "uni3sim_root": root,
        "model": model,
        "deployment": deployment,
        "hw_c500": hw_c500,
        "hw_c550_clock": hw_c550_clock,
        "host_launch_profiles": {"metax_c500": hlp},
        "host_runtime_prepare_profiles": {"metax_c500": hrpp},
        "host_request_path_profiles": {"metax_c500": hrqp},
        "scheduler_host_profile": shp,
        "runtime_prepare_event_builder": prepare_builder,
    }


MODEL_CONFIG_ALIASES: Dict[str, Tuple[str, str]] = {
    "qwen3-4b": ("qwen3-4b.json", "qwen3-4b.json"),
    "qwen3-8b": ("qwen3-8b.json", "qwen3-8b.json"),
    "llama-3.1-8b-instruct": ("llama-3.1-8b-instruct.json", "llama-3.1-8b.json"),
    "llama-3.1-8b": ("llama-3.1-8b-instruct.json", "llama-3.1-8b.json"),
    "qwen3-32b": ("qwen3-32b.json", "qwen3-32b.json"),
    "qwen3-30b-a3b": ("qwen3-30b-a3b.json", "qwen3-30b-a3b.json"),
}


@contextmanager
def patch_uni3sim_c550_tp_scope(uni3sim_root: Optional[Path] = None):
    """在内存态非侵入式放开 `metax_c500` TP>=4 准入门控，并兼容混批子切片 Attention 内存绑定。"""
    _activate_uni3sim_path(uni3sim_root)
    import src.serving.deployment.validated_scope as vs_mod
    import src.serving.kernel_lowering.attention_memory_bindings as amb_mod
    from src.serving.workload.model_config import is_dense_parallel_model_scope

    orig_fn = vs_mod.is_dense_parallel_source_scope
    orig_bpa = amb_mod._bind_public_attention

    def _c550_dense_scope(
        pool: Any,
        model: Any,
        *,
        model_execution_version: Any,
        symbolic_forward_source: Any,
        graph_enabled: bool,
    ) -> bool:
        if orig_fn(
            pool,
            model,
            model_execution_version=model_execution_version,
            symbolic_forward_source=symbolic_forward_source,
            graph_enabled=graph_enabled,
        ):
            return True
        cfg = pool.parallel_plan.config
        return bool(
            model_execution_version == "vllm_0_30_0"
            and symbolic_forward_source == "cuda_eager_inplace"
            and not graph_enabled
            and pool.hardware_id == "metax_c500"
            and pool.role == "colocated"
            and cfg.is_rank_local
            and not cfg.enable_expert_parallel
            and len(pool.ranks) == cfg.worker_count
            and model.compute_dtype == model.weight_dtype == "bf16"
            and is_dense_parallel_model_scope(model, cfg.tensor_parallel_size, cfg.pipeline_parallel_size)
        )

    def _safe_bind_public_attention(call: Any, source: Any) -> Any:
        spec = call.kernel_spec
        attrs = getattr(spec, "attributes", None) or {}
        shp = getattr(spec, "shape", None) or {}
        if len(getattr(source, "inputs", ())) == 4 and "q_lens" in attrs and "num_query_heads" in shp and "head_dim" in shp:
            q_sub = sum(int(x) for x in attrs["q_lens"])
            expected_elems = q_sub * int(shp["num_query_heads"]) * int(shp["head_dim"])
            if prod(source.inputs[0].shape) != expected_elems:
                return None, "attention_mixed_batch_subslice_mapping_unavailable"
        return orig_bpa(call, source)

    vs_mod.is_dense_parallel_source_scope = _c550_dense_scope
    amb_mod._bind_public_attention = _safe_bind_public_attention
    try:
        yield
    finally:
        vs_mod.is_dense_parallel_source_scope = orig_fn
        amb_mod._bind_public_attention = orig_bpa


def resolve_c550_kv_capacity(
    model_id: str,
    tp_size: int = 1,
    ep_size: int = 1,
    *,
    uni3sim_root: Optional[Path] = None,
    profile_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """通用解析任意支持模型与 `(tp_size, ep_size)` 并行拓扑在 C500/C550 上的 Paged KV 物理块容量。"""
    import json

    key = str(model_id).strip().lower()
    if key not in MODEL_CONFIG_ALIASES:
        raise ValueError(f"Unsupported model_id for KV capacity resolution: {model_id!r}")
    model_file, policy_file = MODEL_CONFIG_ALIASES[key]
    tp = max(1, int(tp_size))
    ep = max(1, int(ep_size))

    root = _activate_uni3sim_path(uni3sim_root)
    from src.kernel.hardware_spec import HWSpec
    from src.serving.deployment.deployment_config import ParallelConfig
    from src.serving.kv_cache.kv_capacity import load_runtime_memory_policy
    from src.serving.kv_cache.model_residency import model_rank_residencies
    from src.serving.workload.model_config import load_model_config

    model = load_model_config(root / "configs/model" / model_file)
    hw = HWSpec(root / "configs/hardware/metax_c500.yaml")
    policy_path = root / "configs/runtime_memory_policy/metax_c500" / policy_file
    raw_policy_json = json.loads(policy_path.read_text(encoding="utf-8"))
    pool_json = raw_policy_json["scheduler_pools"][0]
    util_num = int(pool_json["gpu_memory_utilization"]["numerator"])
    util_den = int(pool_json["gpu_memory_utilization"]["denominator"])
    policy_util = float(util_num) / float(util_den)

    raw_policy = load_runtime_memory_policy(policy_path)
    policy = raw_policy.policy_for_pool("main") if hasattr(raw_policy, "policy_for_pool") else raw_policy
    kv_block_size_tokens = int(policy.binding.kv_block_size_tokens)
    kv_bytes_per_tok_rank = int(model.kv_bytes_per_token_per_parallel_rank(tp, 1))
    page_bytes = kv_bytes_per_tok_rank * kv_block_size_tokens

    residencies = model_rank_residencies(
        model,
        ParallelConfig(tensor_parallel_size=tp, enable_expert_parallel=(ep > 1)),
        worker_role=policy.binding.worker_role,
        include_mtp=False,
    )
    weight_b = max(int(r.weight_resident_bytes) for r in residencies)
    reserve_b = int(policy.non_kv_reserve_bytes)

    c500_phys_bytes = int(hw.resource_by_role("dram").size_bytes)
    c500_util_bytes = int(policy.utilized_hbm_bytes(c500_phys_bytes))
    c500_num_blocks = max(0, c500_util_bytes - weight_b - reserve_b) // page_bytes

    c550_nominal_64gib_bytes = 64 * (1024 ** 3)
    c550_64gib_util080_blocks = max(0, int(policy.utilized_hbm_bytes(c550_nominal_64gib_bytes)) - weight_b - reserve_b) // page_bytes
    c550_64gib_util090_blocks = max(0, int(c550_nominal_64gib_bytes * 9 // 10) - weight_b - reserve_b) // page_bytes

    prof_file = Path(profile_path or DEFAULT_PROFILE_PATH)
    prof_raw = json.loads(prof_file.read_text(encoding="utf-8"))
    c550_os_bytes = int(prof_raw.get("memory", {}).get("hbm_capacity_bytes", 67_581_310_402))
    c550_os_util080_blocks = max(0, (c550_os_bytes * util_num // util_den) - weight_b - reserve_b) // page_bytes
    c550_os_util090_blocks = max(0, (c550_os_bytes * 9 // 10) - weight_b - reserve_b) // page_bytes

    return {
        "model_id": key,
        "tp_size": tp,
        "ep_size": ep,
        "policy_gpu_memory_utilization": round(policy_util, 4),
        "kv_bytes_per_token_per_rank": kv_bytes_per_tok_rank,
        "page_size_bytes_per_rank": page_bytes,
        "kv_block_size_tokens": kv_block_size_tokens,
        "uni3sim_c500_num_kv_blocks": c500_num_blocks,
        "c550_64gib_num_kv_blocks": c550_64gib_util080_blocks,
        "c550_64gib_max_kv_tokens": c550_64gib_util080_blocks * kv_block_size_tokens,
        "c550_64gib_util090_num_kv_blocks": c550_64gib_util090_blocks,
        "c550_os_visible_bytes": c550_os_bytes,
        "c550_os_visible_gib": round(c550_os_bytes / (1024 ** 3), 2),
        "c550_os_util080_num_kv_blocks": c550_os_util080_blocks,
        "c550_os_util080_max_kv_tokens": c550_os_util080_blocks * kv_block_size_tokens,
        "c550_os_util090_num_kv_blocks": c550_os_util090_blocks,
        "c550_os_util090_max_kv_tokens": c550_os_util090_blocks * kv_block_size_tokens,
        "weight_bytes_per_rank": weight_b,
        "non_kv_reserve_bytes_per_rank": reserve_b,
    }


def build_uni3sim_c550_model_bundle(
    model_id: str,
    tp_size: int = 1,
    ep_size: int = 1,
    *,
    uni3sim_root: Optional[Path] = None,
    scratch_dir: Optional[Path] = None,
    profile_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """通用装载单卡 `TP=1`、双卡 `TP=2`、四卡 `TP=4` 与稀疏 MoE (`TP=2, EP=2`) 的 C550 联合仿真资产包。"""
    key = str(model_id).strip().lower()
    if key not in MODEL_CONFIG_ALIASES:
        raise ValueError(f"Unsupported model_id: {model_id!r}; supported={sorted(MODEL_CONFIG_ALIASES)}")
    model_file, _policy_file = MODEL_CONFIG_ALIASES[key]
    tp = max(1, int(tp_size))
    ep = max(1, int(ep_size))
    if ep > 1 and ep != tp:
        raise ValueError(f"Pinned vLLM MoE contract requires ep_size == tp_size when ep_size > 1, got tp={tp}, ep={ep}")

    root = _activate_uni3sim_path(uni3sim_root)
    from src.kernel.hardware_spec import HWSpec
    from src.kernel.predictors.protobridge.adapter import development_profile_config_sha256
    from src.serving.deployment.colocated import build_colocated_plan
    from src.serving.deployment.deployment_config import (
        DeploymentConfig,
        ParallelConfig,
        WorkerPoolConfig,
    )
    from src.serving.host_timing import (
        load_host_launch_profile,
        load_host_request_path_profile,
        load_host_runtime_prepare_profile,
        load_scheduler_host_profile,
    )
    from src.serving.runtime_prepare import runtime_prepare_events
    from src.serving.workload.model_config import load_model_config
    from src.serving.workload.runtime_inputs import (
        ExpertRoutingInput,
        GraphExecutionConfig,
        RuntimeInputs,
    )
    from src.serving.workload.traced_models import bind_ordinary_forward_source
    from evaluation.serving.simulation.simulation_configuration import tensor_collective_configs

    model = load_model_config(root / "configs/model" / model_file)
    is_moe = int(getattr(model, "num_experts", 0) or 0) > 0
    if ep > 1 and not is_moe:
        raise ValueError(f"Dense model {key!r} cannot enable expert_parallel (ep_size={ep})")

    if tp == 1:
        collectives = ()
        default_launch_policy = "injected_launch"
        supports_native_graph = True
    elif tp == 2:
        ar_sha = development_profile_config_sha256("metax_c500", "all_reduce")
        ag_sha = development_profile_config_sha256("metax_c500", "all_gather")
        collectives = tensor_collective_configs("main", 2, "metax_c500", "protobridge", ar_sha, ag_sha)
        default_launch_policy = "injected_launch"
        supports_native_graph = True
    elif tp == 4:
        collectives = tensor_collective_configs("main", 4, "metax_c500", "analytical_roofline_v1", None, None)
        default_launch_policy = "analytical_launch"
        supports_native_graph = False
    else:
        raise ValueError(f"Unsupported tp_size={tp} for C550 serving suite; expected 1, 2, or 4")

    deployment = build_colocated_plan(
        DeploymentConfig(
            mode="colocated",
            worker_pools=(
                WorkerPoolConfig(
                    name="main",
                    role="colocated",
                    hardware_id="metax_c500",
                    parallelism=ParallelConfig(
                        tensor_parallel_size=tp,
                        enable_expert_parallel=(ep > 1),
                    ),
                    ranks=tuple(range(tp)),
                    collectives=collectives,
                ),
            ),
        ),
        num_layers=model.num_hidden_layers,
        num_experts=model.num_experts,
    )
    hw_c500 = HWSpec(root / "configs/hardware/metax_c500.yaml")
    hw_c550_clock = build_c550_1371mhz_hwspec(root, scratch_dir=scratch_dir)

    hlp = load_host_launch_profile(root / "configs/host_timing/host_launch_profiles/metax_c500.json")
    hrpp = load_host_runtime_prepare_profile(
        root / "configs/host_timing/host_runtime_prepare_profiles/metax_c500_eager.json"
    )
    hrqp = load_host_request_path_profile(
        root / "configs/host_timing/host_request_path_profiles/metax_c500.json"
    )
    shp = load_scheduler_host_profile(
        root / "configs/host_timing/scheduler_host_profiles/metax_c500.json"
    )
    prepare_builder = partial(
        runtime_prepare_events,
        enabled_mechanisms=tuple(m for m, _ in hrpp.service_time_s_by_mechanism),
    )

    # 为不支持原生图捕获降维的拓扑 (如 TP=4) 构造开图等价的 HostLaunchProfile (使用实测 graph_node=0.73us 间隙，剔除 Eager 准备阻塞)
    g_node_gap = float(hlp.device_launch_gaps.gap_s["graph_node"]) if hlp.device_launch_gaps is not None else 0.73e-6
    hlp_graph_equiv = (
        replace(
            hlp,
            eager_enqueue_s=max(1e-8, float(hlp.graph_replay_enqueue_s) / 640.0),
            device_launch_gaps=replace(
                hlp.device_launch_gaps,
                gap_s={**dict(hlp.device_launch_gaps.gap_s), "eager": g_node_gap},
            ),
        )
        if hlp.device_launch_gaps is not None
        else hlp
    )

    expert_routing = (
        ExpertRoutingInput.seeded_assumption("c550_moe_blind_eval", 20261126)
        if is_moe
        else ExpertRoutingInput.not_applicable()
    )
    if supports_native_graph:
        ge_graph = GraphExecutionConfig(
            configured_mode="FULL_AND_PIECEWISE",
            piecewise_eager_workload_kinds=("flash_attn", "kv_update"),
            uniform_decode_query_len=1,
            capture_sizes=DEFAULT_QWEN3_32B_CAPTURE_SIZES,
        )
        with patch_uni3sim_c550_tp_scope(root):
            ri_graph = bind_ordinary_forward_source(
                model,
                deployment,
                RuntimeInputs(
                    expert_routing=expert_routing,
                    attention_kv_layout="paged_varlen",
                    attention_kv_distribution="uniform",
                    serving_framework="vllm",
                    model_execution_version="vllm_0_24_0",
                    target_sampling_source="vllm_0_24_plain_greedy_bf16",
                    graph_execution=ge_graph,
                ),
            )
            ri_eager = bind_ordinary_forward_source(
                model,
                deployment,
                RuntimeInputs(
                    expert_routing=expert_routing,
                    attention_kv_layout="paged_varlen",
                    attention_kv_distribution="uniform",
                    serving_framework="vllm",
                    model_execution_version="vllm_0_24_0",
                    target_sampling_source="vllm_0_24_plain_greedy_bf16",
                    graph_execution=GraphExecutionConfig.disabled(),
                ),
            )
    else:
        ri_tp4 = RuntimeInputs(
            expert_routing=expert_routing,
            attention_kv_layout="paged_varlen",
            attention_kv_distribution="uniform",
            serving_framework="vllm",
            model_execution_version="vllm_0_30_0",
            symbolic_forward_source="cuda_eager_inplace",
            target_sampling_source="vllm_0_30_plain_greedy_bf16",
            graph_execution=GraphExecutionConfig.disabled(),
        )
        ri_graph = ri_tp4
        ri_eager = ri_tp4

    head_dim = int(getattr(model, "head_dim", None) or (int(model.hidden_size) // int(model.num_attention_heads)))
    has_qk_norm = str(getattr(model, "model_type", "")).lower() in ("qwen3", "qwen3_moe")
    inter_per_rank = (
        int(getattr(model, "moe_intermediate_size", 768) or 768)
        if is_moe
        else (int(model.intermediate_size) // tp)
    )
    kv_capacity = resolve_c550_kv_capacity(
        key,
        tp,
        ep,
        uni3sim_root=root,
        profile_path=profile_path,
    )
    predictor_kwargs: Dict[str, Any] = {
        "model_compute_dtype": model.compute_dtype,
        "model_hidden_size": int(model.hidden_size),
        "model_intermediate_size": inter_per_rank,
        "model_num_q_heads_per_rank": max(1, int(model.num_attention_heads) // tp),
        "model_num_kv_heads_per_rank": max(1, int(model.num_key_value_heads) // tp),
        "model_head_dim": head_dim,
        "model_vocab_size": int(model.vocab_size),
        "model_vocab_shard_size": max(1, int(model.vocab_size) // tp),
        "tp_size": tp,
        "ep_size": ep,
        "has_qk_norm": has_qk_norm,
        "max_position_embeddings": int(getattr(model, "max_position_embeddings", 40960) or 40960),
        "simulate_cudagraph_padding_when_unannotated": (not supports_native_graph),
    }

    return {
        "model_id": key,
        "tp_size": tp,
        "ep_size": ep,
        "is_moe": is_moe,
        "uni3sim_root": root,
        "model": model,
        "deployment": deployment,
        "hw_c500": hw_c500,
        "hw_c550_clock": hw_c550_clock,
        "default_launch_policy": default_launch_policy,
        "supports_native_graph": supports_native_graph,
        "runtime_inputs_graph": ri_graph,
        "runtime_inputs_eager": ri_eager,
        "host_launch_profiles": {"metax_c500": hlp},
        "host_launch_profiles_graph_equiv": {"metax_c500": hlp_graph_equiv},
        "host_runtime_prepare_profiles": {"metax_c500": hrpp},
        "host_request_path_profiles": {"metax_c500": hrqp},
        "scheduler_host_profile": shp,
        "runtime_prepare_event_builder": prepare_builder,
        "kv_capacity": kv_capacity,
        "predictor_kwargs": predictor_kwargs,
    }


def build_predictor_for_bundle(
    bundle: Mapping[str, Any],
    *,
    execution_flavor: str = "compiled_cudagraph",
    max_num_batched_tokens: int = 8192,
    qwen_model: Optional[QwenInferenceModel] = None,
    record_step_traces: bool = False,
) -> Uni3SimC550Predictor:
    """根据通用 `bundle` 自动装配维度与并行拓扑完全对齐的 `Uni3SimC550Predictor`。"""
    kw = dict(bundle["predictor_kwargs"])
    return Uni3SimC550Predictor(
        qwen_model=qwen_model,
        execution_flavor=execution_flavor,
        max_num_batched_tokens=max_num_batched_tokens,
        record_step_traces=record_step_traces,
        **kw,
    )
