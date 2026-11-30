"""vLLM 编译态推理引擎评估适配器：图捕获期形状关联、融合核翻译与异步超前调度时间线仿真。

支持两条完备物理关联路径（严格零耗时真值输入）：
1. 进程内图捕获钩子 (GraphCaptureShapeRecorder)：在引擎预热捕获 CUDAGraph 期间挂载 TorchDispatchMode，
   按捕获批大小 B_cap 逐节点记录有序张量签名列表，供后续重放期 [runtime mcGraphLaunch] 直接一对一还原参数；
2. 轨迹内主干到图重放一对一拓扑关联 (correlate_vllm_graph_replay)：从同轨迹首步非图化编译主干序列提取
   36 层有序算子拓扑（含 TorchInductor 融合 Triton 核、FlashAttention、Paged KV 写缓存与线性投影），
   将首步 Token 维 T_prefill 按重放网格缩放为图捕获批大小 T_graph，并自动折叠 Split-KV 与 Split-K 合并子核对。
"""

from collections import defaultdict
from dataclasses import asdict, dataclass
import gzip
import importlib.util
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from ..core.host_device_timeline import (
    AsyncSchedulerStepSpec,
    HostDeviceKernelEvent,
    TimelineStepResult,
    simulate_async_visible_token_timeline,
)
from .qwen_inference_model import QwenInferenceModel, filter_mixed_attention_q_kv_lens


_NON_KERNEL_ATEN_BASES = frozenset(
    {
        "view", "_unsafe_view", "reshape", "t", "transpose", "permute",
        "slice", "select", "narrow", "unsqueeze", "squeeze", "expand",
        "as_strided", "alias", "detach", "empty", "empty_strided",
        "empty_like", "size", "stride", "sym_size", "sym_stride",
        "sym_numel", "is_contiguous",
    }
)


def _normalize_dispatch_op_name(func_or_name: Any) -> str:
    schema = getattr(func_or_name, "_schema", None)
    if schema is not None and getattr(schema, "name", None):
        s_name = str(schema.name)
        ov = str(getattr(func_or_name, "_overloadname", "") or getattr(schema, "overload_name", "") or "")
        if ov and ov != "default" and not s_name.endswith(f".{ov}"):
            return f"{s_name}.{ov}"
        return s_name
    raw = str(func_or_name).strip()
    if "::" in raw or raw.startswith(("triton_", "[runtime", "[device")):
        return raw
    for ns in ("aten.", "vllm.", "_C_cache_ops.", "prim.", "c10d."):
        if raw.startswith(ns):
            rest = raw[len(ns) :]
            if rest.endswith(".default"):
                rest = rest[: -len(".default")]
            return f"{ns[:-1]}::{rest}"
    return raw


@dataclass
class CapturedGraphNode:
    """图捕获期记录的单个逻辑算子张量契约节点。"""

    op: str
    input_dims: List[Any]
    input_types: List[str]
    input_strides: List[Any]
    concrete_inputs: List[str]
    tensor_list_inputs: Optional[Dict[str, Any]] = None

    def to_signature(self) -> Dict[str, Any]:
        sig_d: Dict[str, Any] = {
            "op": _normalize_dispatch_op_name(self.op),
            "input_dims": [list(d) for d in self.input_dims],
            "input_types": list(self.input_types),
            "input_strides": [list(s) for s in self.input_strides],
            "concrete_inputs": list(self.concrete_inputs),
        }
        if self.tensor_list_inputs is not None:
            sig_d["tensor_list_inputs"] = self.tensor_list_inputs
        return sig_d


_NON_KERNEL_CUSTOM_OPS = frozenset({"_C::weak_ref_tensor"})


class GraphCaptureShapeRecorder:
    """vLLM 图捕获期形状关联记录器（支持真机 TorchDispatchMode + Triton Autotuner/JIT 挂钩与离线导入导出）。"""

    def __init__(self) -> None:
        self.graphs_by_batch: Dict[int, List[CapturedGraphNode]] = {}
        self.triton_launches_by_batch: Dict[int, List[CapturedGraphNode]] = {}
        self.subgraphs_by_batch: Dict[int, List[List[CapturedGraphNode]]] = {}
        self.captures_by_id: Dict[str, List[CapturedGraphNode]] = {}
        self._active_batch: Optional[int] = None

    def begin_capture(self, batch_size: int) -> None:
        b = max(1, int(batch_size))
        self._active_batch = b
        self.graphs_by_batch[b] = []
        self.triton_launches_by_batch[b] = []

    def end_capture(self) -> None:
        self._active_batch = None

    def record_triton_launch(
        self,
        kernel_name: str,
        input_dims: Sequence[Any],
        input_types: Sequence[str],
        input_strides: Sequence[Any],
        concrete_inputs: Optional[Sequence[str]] = None,
        tensor_list_inputs: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self._active_batch is None:
            raise RuntimeError("begin_capture(batch_size) must be called before record_triton_launch")
        self.record_node(
            kernel_name,
            input_dims,
            input_types,
            input_strides,
            concrete_inputs=concrete_inputs,
            tensor_list_inputs=tensor_list_inputs,
        )
        if self.graphs_by_batch[self._active_batch]:
            self.triton_launches_by_batch[self._active_batch].append(
                self.graphs_by_batch[self._active_batch][-1]
            )

    def record_node(
        self,
        op: str,
        input_dims: Sequence[Any],
        input_types: Sequence[str],
        input_strides: Sequence[Any],
        concrete_inputs: Optional[Sequence[str]] = None,
        tensor_list_inputs: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self._active_batch is None:
            raise RuntimeError("begin_capture(batch_size) must be called before record_node")
        norm_op = _normalize_dispatch_op_name(op)
        base_op = norm_op.split("::")[-1].split(".")[0]
        if norm_op in _NON_KERNEL_CUSTOM_OPS or (
            norm_op.startswith("aten::") and base_op in _NON_KERNEL_ATEN_BASES
        ):
            return
        conc = list(concrete_inputs) if concrete_inputs is not None else [""] * len(input_dims)
        norm_dims = [
            [[int(v) for v in sub] for sub in d] if (d and isinstance(d[0], (list, tuple))) else [int(x) for x in d]
            for d in input_dims
        ]
        norm_sts = [
            [[int(v) for v in sub] for sub in st] if (st and isinstance(st[0], (list, tuple))) else [int(s) for s in st]
            for st in input_strides
        ]
        self.graphs_by_batch[self._active_batch].append(
            CapturedGraphNode(
                op=norm_op,
                input_dims=norm_dims,
                input_types=[str(t) for t in input_types],
                input_strides=norm_sts,
                concrete_inputs=[str(c) for c in conc],
                tensor_list_inputs=tensor_list_inputs,
            )
        )

    def capture_context(self, batch_size: int) -> Any:
        """返回在真机环境下自动挂载 TorchDispatchMode 与可选 Triton CachingAutotuner/JITFunction 挂钩的上下文管理器。"""
        recorder = self

        class _CaptureGuard:
            def __init__(self) -> None:
                self._mode: Any = None
                self._restores: List[Tuple[Any, str, Any]] = []

            def __enter__(self) -> "GraphCaptureShapeRecorder":
                recorder.begin_capture(batch_size)
                has_torch = ("torch" in sys.modules) or (importlib.util.find_spec("torch") is not None)
                if has_torch:
                    import torch
                    from torch.utils._python_dispatch import TorchDispatchMode

                    dtype_map = {
                        torch.bfloat16: "c10::BFloat16",
                        torch.float16: "c10::Half",
                        torch.float32: "float",
                        torch.float64: "double",
                        torch.int64: "long int",
                        torch.int32: "int",
                        torch.bool: "bool",
                        torch.uint8: "unsigned char",
                    }

                    def _extract_value_contract(vals: Sequence[Any]) -> Tuple[List[Any], List[str], List[Any], List[str], Optional[Dict[str, Any]]]:
                        dims_l: List[Any] = []
                        tps_l: List[str] = []
                        sts_l: List[Any] = []
                        concs_l: List[str] = []
                        tlist_m: Dict[str, Any] = {}
                        for pos_i, val in enumerate(vals):
                            if isinstance(val, torch.Tensor):
                                dims_l.append([int(x) for x in val.shape])
                                tps_l.append(dtype_map.get(val.dtype, str(val.dtype)))
                                sts_l.append([int(s) for s in val.stride()])
                                concs_l.append("")
                            elif isinstance(val, (list, tuple)) and val and all(isinstance(t, torch.Tensor) for t in val):
                                dims_l.append([[int(x) for x in t.shape] for t in val])
                                tps_l.append("TensorList")
                                sts_l.append([[int(s) for s in t.stride()] for t in val])
                                concs_l.append("")
                                tlist_m[str(pos_i)] = [
                                    {"shape": [int(x) for x in t.shape], "dtype": str(t.dtype)} for t in val
                                ]
                            else:
                                dims_l.append([])
                                tps_l.append("Scalar")
                                sts_l.append([])
                                concs_l.append(
                                    str(val)
                                    if isinstance(val, (int, float, bool, str))
                                    else ""
                                )
                        return dims_l, tps_l, sts_l, concs_l, (tlist_m or None)

                    class _Mode(TorchDispatchMode):
                        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
                            del types
                            kw = kwargs or {}
                            norm_op = _normalize_dispatch_op_name(func)
                            base_op = norm_op.split("::")[-1].split(".")[0]
                            if not (norm_op.startswith("aten::") and base_op in _NON_KERNEL_ATEN_BASES):
                                schema = getattr(func, "_schema", None)
                                s_args = getattr(schema, "arguments", None) if schema is not None else None
                                ordered_vals: List[Any] = list(args)
                                if s_args:
                                    for idx_a in range(len(args), len(s_args)):
                                        arg_sp = s_args[idx_a]
                                        a_nm = getattr(arg_sp, "name", "")
                                        if a_nm in kw:
                                            ordered_vals.append(kw[a_nm])
                                        elif hasattr(arg_sp, "default_value"):
                                            ordered_vals.append(arg_sp.default_value)
                                elif kw:
                                    ordered_vals.extend(kw.values())

                                dims, tps, sts, concs, tlist_meta = _extract_value_contract(ordered_vals)
                                recorder.record_node(
                                    norm_op, dims, tps, sts, concs, tensor_list_inputs=tlist_meta
                                )
                            return func(*args, **kw)

                    self._mode = _Mode()
                    self._mode.__enter__()

                    # 可选挂载 TorchInductor / Triton CachingAutotuner.run 与 JITFunction.run
                    in_autotuner = [0]
                    for heur_mod_name in (
                        "torch._inductor.runtime.triton_heuristics",
                        "triton.runtime.autotuner",
                    ):
                        heur_mod = sys.modules.get(heur_mod_name)
                        if heur_mod is None:
                            try:
                                if importlib.util.find_spec(heur_mod_name) is not None:
                                    heur_mod = importlib.import_module(heur_mod_name)
                            except (ImportError, ValueError, AttributeError):
                                heur_mod = None
                        autotuner_cls = getattr(heur_mod, "CachingAutotuner", None) if heur_mod is not None else None
                        if autotuner_cls is None or not hasattr(autotuner_cls, "run"):
                            continue
                        if any(obj_r is autotuner_cls and attr_r == "run" for obj_r, attr_r, _ in self._restores):
                            continue
                        orig_at_run = autotuner_cls.run

                        def _make_at_hook(orig_fn: Any) -> Any:
                            def _hooked_autotuner_run(tuner: Any, *t_args: Any, **t_kw: Any) -> Any:
                                if recorder._active_batch is not None and not bool(t_kw.get("warmup", False)):
                                    meta = getattr(tuner, "inductor_meta", {}) or {}
                                    fn_obj = getattr(tuner, "fn", None)
                                    k_name = str(
                                        meta.get("kernel_name")
                                        or getattr(fn_obj, "__name__", None)
                                        or type(fn_obj).__name__
                                    )
                                    dims_t, tps_t, sts_t, concs_t, tl_t = _extract_value_contract(t_args)
                                    recorder.record_triton_launch(
                                        k_name, dims_t, tps_t, sts_t, concs_t, tensor_list_inputs=tl_t
                                    )
                                in_autotuner[0] += 1
                                try:
                                    return orig_fn(tuner, *t_args, **t_kw)
                                finally:
                                    in_autotuner[0] -= 1

                            return _hooked_autotuner_run

                        setattr(autotuner_cls, "run", _make_at_hook(orig_at_run))
                        self._restores.append((autotuner_cls, "run", orig_at_run))

                    jit_mod_name = "triton.runtime.jit"
                    jit_mod = sys.modules.get(jit_mod_name)
                    if jit_mod is None:
                        try:
                            if importlib.util.find_spec(jit_mod_name) is not None:
                                jit_mod = importlib.import_module(jit_mod_name)
                        except (ImportError, ValueError, AttributeError):
                            jit_mod = None
                    jit_cls = getattr(jit_mod, "JITFunction", None) if jit_mod is not None else None
                    if jit_cls is not None and hasattr(jit_cls, "run"):
                        orig_jit_run = jit_cls.run
                        meta_kw_skip = frozenset(
                            {"grid", "warmup", "num_warps", "num_stages", "num_ctas", "stream", "enable_fp_fusion"}
                        )

                        def _hooked_jit_run(jit_fn: Any, *j_args: Any, **j_kw: Any) -> Any:
                            if (
                                recorder._active_batch is not None
                                and in_autotuner[0] == 0
                                and not bool(j_kw.get("warmup", False))
                            ):
                                inner_fn = getattr(jit_fn, "fn", None)
                                k_name = str(
                                    getattr(jit_fn, "__name__", None)
                                    or getattr(inner_fn, "__name__", None)
                                    or "triton_jit_kernel"
                                )
                                val_seq = list(j_args) + [
                                    v for k, v in j_kw.items() if k not in meta_kw_skip
                                ]
                                dims_j, tps_j, sts_j, concs_j, tl_j = _extract_value_contract(val_seq)
                                recorder.record_triton_launch(
                                    k_name, dims_j, tps_j, sts_j, concs_j, tensor_list_inputs=tl_j
                                )
                            return orig_jit_run(jit_fn, *j_args, **j_kw)

                        setattr(jit_cls, "run", _hooked_jit_run)
                        self._restores.append((jit_cls, "run", orig_jit_run))
                return recorder

            def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
                for obj_r, attr_r, orig_r in reversed(self._restores):
                    setattr(obj_r, attr_r, orig_r)
                self._restores.clear()
                if self._mode is not None:
                    self._mode.__exit__(exc_type, exc_val, exc_tb)
                recorder.end_capture()

        return _CaptureGuard()

    def to_dict(self) -> Dict[str, Any]:
        return {
            str(b): [asdict(n) for n in nodes]
            for b, nodes in sorted(self.graphs_by_batch.items())
        }

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GraphCaptureShapeRecorder":
        if "captures" in data and isinstance(data["captures"], list):
            return cls.from_graph_captures_doc(data)
        rec = cls()
        for k, nodes in data.items():
            rec.graphs_by_batch[int(k)] = [
                CapturedGraphNode(
                    op=_normalize_dispatch_op_name(n["op"]),
                    input_dims=n["input_dims"],
                    input_types=n["input_types"],
                    input_strides=n["input_strides"],
                    concrete_inputs=n.get("concrete_inputs", []),
                    tensor_list_inputs=n.get("tensor_list_inputs"),
                )
                for n in nodes
            ]
        return rec

    @classmethod
    def from_graph_captures_doc(cls, doc: Mapping[str, Any]) -> "GraphCaptureShapeRecorder":
        """从包含 dispatcher_nodes 与 triton_launches 的 graph-captures.json 文档加载整图与分段子图契约。"""
        rec = cls()
        uniform_batches: Set[int] = set()
        piecewise_chains: Dict[int, List[List[CapturedGraphNode]]] = defaultdict(list)
        piecewise_triton: Dict[int, List[List[CapturedGraphNode]]] = defaultdict(list)
        for cap in doc.get("captures", []):
            desc = cap.get("graph_descriptor") or {}
            b_tok = cap.get("batch_tokens")
            if b_tok is None:
                b_tok = desc.get("num_tokens")
            if b_tok is None:
                continue
            b_key = max(1, int(b_tok))
            merged = sorted(
                [*(cap.get("dispatcher_nodes") or []), *(cap.get("triton_launches") or [])],
                key=lambda item: int(item.get("seq", 0)),
            )
            c_nodes: List[CapturedGraphNode] = []
            t_nodes: List[CapturedGraphNode] = []
            for n in merged:
                op_norm = _normalize_dispatch_op_name(n["op"])
                base_n = op_norm.split("::")[-1].split(".")[0]
                if op_norm in _NON_KERNEL_CUSTOM_OPS or (
                    op_norm.startswith("aten::") and base_n in _NON_KERNEL_ATEN_BASES
                ):
                    continue
                cn = CapturedGraphNode(
                    op=op_norm,
                    input_dims=n.get("input_dims", []),
                    input_types=n.get("input_types", []),
                    input_strides=n.get("input_strides", []),
                    concrete_inputs=n.get("concrete_inputs", []),
                    tensor_list_inputs=n.get("tensor_list_inputs"),
                )
                c_nodes.append(cn)
                if op_norm.startswith("triton_") or n.get("source") == "CachingAutotuner.run":
                    t_nodes.append(cn)
            if cap.get("id") is not None:
                rec.captures_by_id[str(cap["id"])] = c_nodes
            is_uniform = bool(desc.get("uniform", False)) or len(c_nodes) >= 100
            if is_uniform:
                rec.graphs_by_batch[b_key] = c_nodes
                rec.triton_launches_by_batch[b_key] = t_nodes
                uniform_batches.add(b_key)
            elif c_nodes:
                if (
                    "embedding_rms_norm" in c_nodes[0].op
                    or (c_nodes[0].op.startswith("triton_") and "embedding" in c_nodes[0].op)
                ) and piecewise_chains[b_key]:
                    piecewise_chains[b_key] = [c_nodes]
                    piecewise_triton[b_key] = [t_nodes]
                else:
                    piecewise_chains[b_key].append(c_nodes)
                    piecewise_triton[b_key].append(t_nodes)
        for b_key, chain in piecewise_chains.items():
            rec.subgraphs_by_batch[b_key] = list(chain)
            if b_key not in uniform_batches:
                rec.graphs_by_batch[b_key] = [n for sub in chain for n in sub]
                rec.triton_launches_by_batch[b_key] = [
                    n for sub_t in piecewise_triton[b_key] for n in sub_t
                ]
        return rec


def _infer_graph_batch_tokens(graph_activities: Sequence[Dict[str, Any]]) -> int:
    for act in graph_activities:
        nm = (act.get("name") or "").lower()
        grid = act.get("grid") or [1, 1, 1]
        if "reshape_and_cache_flash" in nm:
            return max(1, int(grid[0]))
        if "embedding_rms_norm" in nm:
            return max(1, int(grid[0]))
        if "add_mean_mul_pow_rsqrt" in nm or "mean_mul_pow_rsqrt" in nm:
            return max(1, int(grid[0]))
    for act in graph_activities:
        nm = (act.get("name") or "").lower()
        if "combine_kernel" in nm:
            grid = act.get("grid") or [4, 1, 1]
            return max(1, int(grid[0]) // 4)
    return 1


def _semantic_graph_kind(name: str) -> Optional[str]:
    n = (name or "").lower()
    if n.startswith("triton_"):
        return n
    if "all_reduce" in n or "allreduce" in n:
        return "comm_allreduce"
    if "all_gather" in n or "allgather" in n:
        return "comm_allgather"
    if "reduce_scatter" in n or "reducescatter" in n:
        return "comm_reducescatter"
    if "flash_fwd_" in n or "unified_attention_with_output" in n or "flashattnvarlen" in n:
        return "flash"
    if "reshape_and_cache_flash" in n or "unified_kv_cache_update" in n:
        return "kv_write"
    if n in ("aten::mm", "aten::mm.out", "aten::addmm", "aten::bmm", "aten::matmul") or "gemm" in n or "gemv" in n:
        return "blas"
    if n == "aten::copy_" or n.startswith("memcpy"):
        return "copy"
    return None


def _align_groups_with_captured_nodes(
    grouped_acts: Sequence[List[Dict[str, Any]]],
    cap_nodes: Sequence[CapturedGraphNode],
    q_lens: Sequence[int],
    kv_lens: Sequence[int],
) -> Optional[List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]]:
    """按语义算子族与顺序单调性将物理子内核组与捕获节点对齐（自动兼容图内原生 D2D 拷贝节点）。"""
    if not grouped_acts or not cap_nodes:
        return None
    indexed: Dict[str, List[Tuple[CapturedGraphNode, int]]] = defaultdict(list)
    physical: Dict[str, List[int]] = defaultdict(list)
    for idx_g, acts in enumerate(grouped_acts):
        k_g = _semantic_graph_kind(acts[0].get("name") or "") if acts else None
        if k_g:
            physical[k_g].append(idx_g)
    for ord_n, node in enumerate(cap_nodes):
        k_n = _semantic_graph_kind(node.op)
        if k_n:
            indexed[k_n].append((node, ord_n))

    matches: Dict[int, Tuple[Dict[str, Any], int]] = {}
    for k, positions in physical.items():
        cands = indexed.get(k, [])
        if len(positions) == len(cands):
            for pos, (node, ord_n) in zip(positions, cands):
                matches[pos] = (node.to_signature(), ord_n)

    ordered_ords = [matches[p][1] for p in sorted(matches)]
    if ordered_ords != sorted(ordered_ords):
        return None

    aligned: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []
    for pos, acts in enumerate(grouped_acts):
        if pos in matches:
            sig_c = dict(matches[pos][0])
        elif all(a.get("kind") == "gpu_memcpy" and a.get("bytes") for a in acts):
            sig_c = {"op": "[device memcpy]"}
        else:
            return None
        if _semantic_graph_kind(acts[0].get("name") or "") == "flash":
            ql_c, kvl_c = filter_mixed_attention_q_kv_lens(sig_c, acts, q_lens, kv_lens)
            sig_c["vllm_q_lens"] = ql_c
            sig_c["vllm_kv_lens"] = kvl_c
        else:
            sig_c["vllm_q_lens"] = list(q_lens)
            sig_c["vllm_kv_lens"] = list(kv_lens)
        aligned.append((sig_c, list(acts)))
    return aligned


def _group_graph_physical_activities(graph_activities: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """将 mcGraphLaunch 内部的物理子内核序列按逻辑算子边界分组（折叠 Split-KV 合并核与 Split-K GEMM 合并核）。"""
    groups: List[List[Dict[str, Any]]] = []
    idx = 0
    n = len(graph_activities)
    while idx < n:
        cur = graph_activities[idx]
        nm_lo = (cur.get("name") or "").lower()
        if (
            idx + 1 < n
            and "flash_fwd_splitkv_kernel" in nm_lo
            and "combine_kernel" in (graph_activities[idx + 1].get("name") or "").lower()
        ):
            groups.append([cur, graph_activities[idx + 1]])
            idx += 2
            continue
        if (
            idx + 1 < n
            and "gemm_" in nm_lo
            and "devdstelementwiseadd" in (graph_activities[idx + 1].get("name") or "").lower()
        ):
            groups.append([cur, graph_activities[idx + 1]])
            idx += 2
            continue
        groups.append([cur])
        idx += 1
    return groups


def _scale_signature_tokens(
    sig: Mapping[str, Any],
    t_src: int,
    t_dst: int,
    *,
    q_lens: Optional[Sequence[int]] = None,
    kv_lens: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    out = {
        "op": sig["op"],
        "input_dims": None,
        "input_types": list(sig["input_types"]) if sig.get("input_types") is not None else None,
        "input_strides": [list(st) for st in sig["input_strides"]] if sig.get("input_strides") is not None else None,
        "concrete_inputs": list(sig["concrete_inputs"]) if sig.get("concrete_inputs") is not None else None,
        "tensor_list_inputs": sig.get("tensor_list_inputs"),
    }
    if sig.get("input_dims") is not None:
        base_op = (sig.get("op") or "").split("::")[-1].split(".")[0]
        weight_arg_idx = 2 if base_op == "addmm" else (1 if base_op in ("mm", "matmul", "linear") else -1)
        new_dims: List[List[int]] = []
        for arg_i, d_list in enumerate(sig["input_dims"]):
            if not d_list:
                new_dims.append([])
                continue
            copied = [int(x) for x in d_list]
            if arg_i != weight_arg_idx and t_src > 1 and copied[0] == t_src:
                copied[0] = t_dst
            new_dims.append(copied)
        out["input_dims"] = new_dims

    if out["concrete_inputs"] is not None and t_src > 1:
        scaled_conc: List[str] = []
        for val_s in out["concrete_inputs"]:
            if val_s.isdigit():
                iv = int(val_s)
                if iv == t_src:
                    scaled_conc.append(str(t_dst))
                elif iv > t_src and iv % t_src == 0 and (iv // t_src) >= 4 and (iv // t_src) % 4 == 0:
                    scaled_conc.append(str((iv // t_src) * t_dst))
                else:
                    scaled_conc.append(val_s)
            else:
                scaled_conc.append(val_s)
        out["concrete_inputs"] = scaled_conc

    if q_lens is not None:
        out["vllm_q_lens"] = [int(x) for x in q_lens]
    if kv_lens is not None:
        out["vllm_kv_lens"] = [int(x) for x in kv_lens]
    return out


def correlate_vllm_graph_replay(
    backbone_ops: Sequence[Tuple[Dict[str, Any], Sequence[Dict[str, Any]]]],
    graph_activities: Sequence[Dict[str, Any]],
    *,
    prefill_tokens: int,
    scheduled_q_lens: Optional[Sequence[int]] = None,
    scheduled_kv_lens: Optional[Sequence[int]] = None,
    recorder: Optional[GraphCaptureShapeRecorder] = None,
    capture_id: Optional[str] = None,
    subgraph_ordinal: Optional[int] = None,
) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    """将 [runtime mcGraphLaunch] 下的整图或分段子图物理子内核一对一关联回捕获期张量形状与层间依赖。"""
    t_graph = _infer_graph_batch_tokens(graph_activities)
    grouped_acts = _group_graph_physical_activities(graph_activities)
    if scheduled_q_lens is not None and t_graph == 1:
        sum_q_sched = max(1, sum(max(1, int(x)) for x in scheduled_q_lens))
        if sum_q_sched > 1 and not any(
            k in (a.get("name") or "").lower()
            for a in graph_activities
            for k in ("reshape_and_cache_flash", "embedding_rms_norm", "add_mean_mul_pow_rsqrt", "combine_kernel")
        ):
            t_graph = sum_q_sched
    if recorder is not None and t_graph not in recorder.graphs_by_batch:
        if scheduled_q_lens is not None:
            sum_q = max(1, sum(max(1, int(x)) for x in scheduled_q_lens))
            if sum_q in recorder.graphs_by_batch:
                t_graph = sum_q
        if t_graph not in recorder.graphs_by_batch and len(recorder.graphs_by_batch) == 1:
            t_graph = next(iter(recorder.graphs_by_batch.keys()))

    if scheduled_q_lens is not None:
        q_lens = [int(x) for x in scheduled_q_lens]
    else:
        q_lens = [1] * t_graph

    if scheduled_kv_lens is not None:
        kv_lens = [int(x) for x in scheduled_kv_lens]
    else:
        fa_grp = next((g for g in grouped_acts if "flash_fwd_splitkv_kernel" in (g[0].get("name") or "").lower()), None)
        if fa_grp is not None:
            gs = fa_grp[0].get("grid") or [1, 8, 1]
            n_sp = int(gs[2]) if len(gs) >= 3 else 1
            kv_lens = [max(1, n_sp * 88)] * len(q_lens)
        else:
            kv_lens = list(q_lens)

    if recorder is not None:
        cand_node_lists: List[Sequence[CapturedGraphNode]] = []
        if capture_id is not None and capture_id in recorder.captures_by_id:
            cand_node_lists.append(recorder.captures_by_id[capture_id])
        if (
            subgraph_ordinal is not None
            and t_graph in recorder.subgraphs_by_batch
            and 0 <= subgraph_ordinal < len(recorder.subgraphs_by_batch[t_graph])
        ):
            cand_node_lists.append(recorder.subgraphs_by_batch[t_graph][subgraph_ordinal])
        if t_graph in recorder.graphs_by_batch:
            cand_node_lists.append(recorder.graphs_by_batch[t_graph])
        if t_graph in recorder.subgraphs_by_batch and len(grouped_acts) < 100:
            cand_node_lists.extend(recorder.subgraphs_by_batch[t_graph])

        for cap_nodes in cand_node_lists:
            if len(cap_nodes) == len(grouped_acts):
                exact_sem = all(
                    _semantic_graph_kind(n.op) == _semantic_graph_kind(a[0].get("name") or "")
                    for n, a in zip(cap_nodes, grouped_acts)
                    if _semantic_graph_kind(n.op) is not None and _semantic_graph_kind(a[0].get("name") or "") is not None
                )
                if exact_sem:
                    out_rec: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []
                    for node, acts in zip(cap_nodes, grouped_acts):
                        sig_c = node.to_signature()
                        ql_c, kvl_c = filter_mixed_attention_q_kv_lens(sig_c, acts, q_lens, kv_lens)
                        sig_c["vllm_q_lens"] = ql_c
                        sig_c["vllm_kv_lens"] = kvl_c
                        out_rec.append((sig_c, list(acts)))
                    return out_rec
            sem_aligned = _align_groups_with_captured_nodes(grouped_acts, cap_nodes, q_lens, kv_lens)
            if sem_aligned is not None:
                return sem_aligned

    if len(backbone_ops) == len(grouped_acts):
        correlated: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []
        for (b_sig, _), acts in zip(backbone_ops, grouped_acts):
            ql_c, kvl_c = filter_mixed_attention_q_kv_lens(b_sig, acts, q_lens, kv_lens)
            scaled_sig = _scale_signature_tokens(
                b_sig,
                max(1, int(prefill_tokens)),
                t_graph,
                q_lens=ql_c,
                kv_lens=kvl_c,
            )
            correlated.append((scaled_sig, list(acts)))
        return correlated

    # 若局部层数不完全等长，优先从 recorder 节点池（或缺失 recorder 时的主干池）按语义算子族做同构签名匹配与物理回退
    by_kind_pool: Dict[str, List[Tuple[Dict[str, Any], int]]] = defaultdict(list)
    if recorder is not None and t_graph in recorder.graphs_by_batch:
        for c_node in recorder.graphs_by_batch[t_graph]:
            c_sig = c_node.to_signature()
            sem_k = _semantic_graph_kind(c_sig["op"]) or c_sig["op"]
            by_kind_pool[sem_k].append((c_sig, t_graph))
    if not by_kind_pool:
        for b_sig, _ in backbone_ops:
            sem_k = _semantic_graph_kind(b_sig["op"]) or b_sig["op"]
            by_kind_pool[sem_k].append((b_sig, max(1, int(prefill_tokens))))

    def _classify_group_pool_and_op(acts: Sequence[Dict[str, Any]]) -> Tuple[str, str]:
        nm0 = (acts[0].get("name") or "").lower()
        if acts[0].get("kind") == "gpu_memcpy":
            return "__device_memcpy__", "[device memcpy]"
        if "mcclkernel_allreduce" in nm0:
            return "comm_allreduce", "vllm::all_reduce"
        if "mcclkernel_allgather" in nm0:
            return "comm_allgather", "vllm::all_gather"
        if "mcclkernel_reducescatter" in nm0:
            return "comm_reducescatter", "c10d::reduce_scatter_"
        if "flash_fwd_" in nm0:
            has_comb = any("combine_kernel" in (a.get("name") or "").lower() for a in acts)
            return "flash", ("vllm::unified_attention_with_output" if has_comb else "FlashAttnVarlenFunc")
        if "reshape_and_cache_flash" in nm0:
            return "kv_write", "_C_cache_ops::reshape_and_cache_flash"
        if nm0.startswith("triton_"):
            return nm0, acts[0]["name"]
        if "gemv" in nm0 or "gemm" in nm0:
            return "blas", "aten::mm.out"
        return "[runtime mcGraphLaunch]", "[runtime mcGraphLaunch]"

    cursors: Dict[str, int] = defaultdict(int)
    fallback_correlated: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []
    for acts in grouped_acts:
        pool_key, default_op = _classify_group_pool_and_op(acts)
        pool = by_kind_pool.get(pool_key, [])
        if pool:
            c_idx = cursors[pool_key] % len(pool)
            cursors[pool_key] += 1
            src_sig, src_toks = pool[c_idx]
            ql_f, kvl_f = filter_mixed_attention_q_kv_lens(src_sig, acts, q_lens, kv_lens)
            scaled_sig = _scale_signature_tokens(
                src_sig,
                src_toks,
                t_graph,
                q_lens=ql_f,
                kv_lens=kvl_f,
            )
            fallback_correlated.append((scaled_sig, list(acts)))
        else:
            synth_base = {"op": default_op}
            ql_f, kvl_f = filter_mixed_attention_q_kv_lens(synth_base, acts, q_lens, kv_lens)
            synth_sig = {
                "op": default_op,
                "input_dims": None,
                "input_types": None,
                "input_strides": None,
                "concrete_inputs": None,
                "vllm_q_lens": ql_f,
                "vllm_kv_lens": kvl_f,
            }
            fallback_correlated.append((synth_sig, list(acts)))
    return fallback_correlated


def _position_index(stage_name: str) -> Optional[int]:
    if stage_name == "qwen/prefill":
        return 1
    m = re.search(r"qwen/decode/(\d+)$", stage_name)
    if m:
        return int(m.group(1)) + 1
    return None


def _extract_backbone_from_prefill(
    step0_items: Sequence[Tuple[Dict[str, Any], List[Dict[str, Any]]]],
) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    """提取 Prefill 主干（从融合词嵌入核至最后一层 post-MLP 归一化）。"""
    start_idx: Optional[int] = None
    end_idx: Optional[int] = None
    for i, (sig, acts) in enumerate(step0_items):
        if not acts:
            continue
        op = sig.get("op") or ""
        if start_idx is None and (
            "embedding_rms_norm" in op or (op.startswith("triton_") and "embedding" in op)
        ):
            start_idx = i
        if start_idx is not None and op.startswith("triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_2"):
            end_idx = i
    if start_idx is None or end_idx is None or end_idx < start_idx:
        return []
    return [
        (sig, acts)
        for sig, acts in step0_items[start_idx : end_idx + 1]
        if acts
    ]


def _extract_step_q_kv_lens(decision: Mapping[str, Any]) -> Tuple[List[int], List[int]]:
    sched_toks = decision.get("scheduled_tokens") or {}
    if not sched_toks:
        return [], []
    new_map = {
        r["request_id"]: int(r.get("num_computed_tokens", 0))
        for r in (decision.get("new_requests") or [])
    }
    cached_ids = decision.get("cached_request_ids") or []
    cached_comp = decision.get("cached_num_computed_tokens") or []
    cached_map = {rid: int(comp) for rid, comp in zip(cached_ids, cached_comp)}

    q_lens: List[int] = []
    kv_lens: List[int] = []
    for req_id, q_cnt in sched_toks.items():
        q_i = max(1, int(q_cnt))
        prior = new_map.get(req_id, cached_map.get(req_id, 0))
        q_lens.append(q_i)
        kv_lens.append(prior + q_i)
    return q_lens, kv_lens


def evaluate_vllm_trace_case(
    model: QwenInferenceModel,
    calls_doc: Mapping[str, Any],
    timeline_doc: Mapping[str, Any],
    *,
    steps_per_visible_token: Sequence[int] = (2, 1, 1, 1, 1, 1, 1, 1),
    scheduler_decisions: Optional[Sequence[Mapping[str, Any]]] = None,
    recorder: Optional[GraphCaptureShapeRecorder] = None,
    slot_contracts_by_step: Optional[Mapping[int, Sequence[Mapping[str, Any]]]] = None,
) -> Dict[str, Any]:
    """在不读取任何耗时字段的前提下，对单个 vLLM 请求轨迹完成全覆盖算子计价与异步时间线预测。"""
    call_cols = list(timeline_doc["call_columns"])
    dev_cols = list(timeline_doc["device_columns"])
    ic_row = call_cols.index("row_id")
    id_row = dev_cols.index("row_id")
    id_call = dev_cols.index("call_index")
    id_kid = dev_cols.index("kernel_id")

    sigs = calls_doc["signatures"]
    kerns = calls_doc["kernels"]
    rows = calls_doc["rows"]
    raw_calls = timeline_doc["calls"]
    raw_devs = timeline_doc["device_activities"]

    # 仅关联 call_index -> kernel_ids（严禁访问 duration_ns 或 start_ns 做耗时拟合）
    owned_kids_by_call: Dict[int, List[int]] = defaultdict(list)
    unowned_by_pos: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for dev_entry in raw_devs:
        c_idx = dev_entry[id_call]
        k_id = int(dev_entry[id_kid])
        if c_idx is not None:
            owned_kids_by_call[int(c_idx)].append(k_id)
        else:
            r_id = int(dev_entry[id_row])
            pos = _position_index(rows[r_id]["stage"])
            if pos is not None:
                unowned_by_pos[pos].append((r_id, k_id))

    # 按可见位置收集全部调用序列（非拥有设备活动的调用计入前置 c10::Dispatcher 元数据调用）
    pos_items: Dict[int, List[Tuple[Dict[str, Any], List[Dict[str, Any]], int, Any]]] = defaultdict(list)
    for c_idx, call_entry in enumerate(raw_calls):
        r_id = int(call_entry[ic_row])
        pos = _position_index(rows[r_id]["stage"])
        if pos is None:
            continue
        kids = owned_kids_by_call.get(c_idx, [])
        sig = {k: v for k, v in sigs[rows[r_id]["signature_id"]].items() if k != "id"}
        acts = [{k: v for k, v in kerns[kid].items() if k != "id"} for kid in kids]
        pos_items[pos].append((sig, acts, r_id, c_idx))

    for pos, u_list in unowned_by_pos.items():
        for j_idx, (r_id, kid) in enumerate(u_list):
            sig = {k: v for k, v in sigs[rows[r_id]["signature_id"]].items() if k != "id"}
            acts = [{k: v for k, v in kerns[kid].items() if k != "id"}]
            pos_items[pos].append((sig, acts, r_id, f"unowned_{pos}_{j_idx}"))

    # 将可见位置拆分为物理 scheduler_steps（支持 n_st >= 2 分块预填充 + 首步异步解码边界自动切分）
    raw_sched_steps: List[Tuple[int, List[Tuple[Dict[str, Any], List[Dict[str, Any]], int, Any]]]] = []
    for win_idx, n_st in enumerate(steps_per_visible_token):
        pos = win_idx + 1
        items = pos_items.get(pos, [])
        n_st_int = max(0, int(n_st))
        if n_st_int >= 2 and items:
            slot_starts = [
                idx
                for idx, (sg, ac, _, _) in enumerate(items)
                if len(ac) == 1 and "_compute_slot_mapping_kernel" in (ac[0].get("name") or "")
            ]
            if len(slot_starts) == n_st_int:
                cuts = [0]
                for s_i in range(1, len(slot_starts)):
                    cut = slot_starts[s_i]
                    while cut > cuts[-1] and not items[cut - 1][1]:
                        prev_op = items[cut - 1][0].get("op") or ""
                        if prev_op in ("aten::_local_scalar_dense", "aten::argmax"):
                            break
                        cut -= 1
                    cuts.append(cut)
                cuts.append(len(items))
                for seg_i in range(n_st_int):
                    raw_sched_steps.append((pos, items[cuts[seg_i] : cuts[seg_i + 1]]))
                continue

            first_argmax_idx = next(
                (idx for idx, (sg, ac, _, _) in enumerate(items) if ac and sg.get("op") == "aten::argmax"),
                None,
            )
            if first_argmax_idx is not None:
                split_pt = first_argmax_idx + 1
                while split_pt < len(items):
                    nxt_op = items[split_pt][0].get("op") or ""
                    nxt_acts = items[split_pt][1]
                    if (
                        nxt_op in ("aten::argmax", "[runtime mcGraphLaunch]")
                        or "embedding_rms_norm" in nxt_op
                        or (nxt_op.startswith("triton_") and "embedding" in nxt_op)
                        or "mcModuleLaunchKernel" in nxt_op
                    ):
                        break
                    if nxt_acts and nxt_op not in ("aten::copy_", "aten::_local_scalar_dense"):
                        break
                    split_pt += 1
                    if nxt_acts and nxt_op == "aten::copy_" and split_pt - first_argmax_idx >= 3:
                        break
                raw_sched_steps.append((pos, items[:split_pt]))
                raw_sched_steps.append((pos, items[split_pt:]))
                for _ in range(n_st_int - 2):
                    raw_sched_steps.append((pos, []))
            else:
                raw_sched_steps.append((pos, items))
                for _ in range(n_st_int - 1):
                    raw_sched_steps.append((pos, []))
        else:
            for s_sub in range(n_st_int):
                raw_sched_steps.append((pos, items if s_sub == 0 else []))

    step0_launching = [(sg, ac) for sg, ac, _, _ in (raw_sched_steps[0][1] if raw_sched_steps else []) if ac]
    backbone_ops = _extract_backbone_from_prefill(step0_launching)
    if scheduler_decisions and len(scheduler_decisions) > 0:
        prefill_q, _ = _extract_step_q_kv_lens(scheduler_decisions[0])
        prefill_tokens = sum(prefill_q) if prefill_q else 1
    else:
        emb_op = next(
            (
                sg
                for sg, _ in backbone_ops
                if "embedding_rms_norm" in (sg.get("op") or "")
                or ((sg.get("op") or "").startswith("triton_") and "embedding" in (sg.get("op") or ""))
            ),
            None,
        )
        prefill_tokens = int(emb_op["input_dims"][0][0]) if (emb_op and emb_op.get("input_dims")) else 1

    scheduler_step_specs: List[AsyncSchedulerStepSpec] = []
    priced_by_pos: Dict[int, Dict[str, Any]] = defaultdict(
        lambda: {"priced_calls": 0, "unpriced_calls": 0, "predicted_body_us": 0.0, "owner_preds": {}}
    )

    for step_idx, (origin_pos, step_items) in enumerate(raw_sched_steps):
        q_lens_s: Optional[List[int]] = None
        kv_lens_s: Optional[List[int]] = None
        eng_step = step_idx
        if scheduler_decisions is not None and step_idx < len(scheduler_decisions):
            dec_cur = scheduler_decisions[step_idx]
            eng_step = int(dec_cur.get("engine_step", step_idx))
            ql, kvl = _extract_step_q_kv_lens(dec_cur)
            if ql:
                q_lens_s, kv_lens_s = ql, kvl

        events: List[HostDeviceKernelEvent] = []
        pending_meta = 0
        slot_step_ord = 0
        subgraph_step_ord = 0

        for sig, acts, r_id, own_key in step_items:
            if not acts:
                pending_meta += 1
                continue

            op_nm = sig.get("op") or ""
            if op_nm == "[runtime mcGraphLaunch]" and len(acts) >= 1:
                corr_nodes = correlate_vllm_graph_replay(
                    backbone_ops,
                    acts,
                    prefill_tokens=prefill_tokens,
                    scheduled_q_lens=q_lens_s,
                    scheduled_kv_lens=kv_lens_s,
                    recorder=recorder,
                    subgraph_ordinal=subgraph_step_ord,
                )
                subgraph_step_ord += 1
                graph_body_sum = 0.0
                node_bodies: List[float] = []
                all_modeled = True
                for c_sig, c_acts in corr_nodes:
                    pred_c = model.predict(c_sig, activities=c_acts)
                    if pred_c["device_body_us"] is None:
                        all_modeled = False
                        continue
                    b_c = float(pred_c["device_body_us"])
                    graph_body_sum += b_c
                    subs = pred_c.get("sub_kernel_body_us") or [b_c]
                    if len(subs) == len(c_acts):
                        node_bodies.extend(float(x) for x in subs)
                    else:
                        node_bodies.extend([b_c / len(c_acts)] * len(c_acts))
                if node_bodies:
                    events.append(
                        HostDeviceKernelEvent(
                            node_bodies[0],
                            preceding_metadata_calls=pending_meta,
                            extra_host_us=model.timeline_config.driver_launch_host_us,
                            is_graph_replay=False,
                        )
                    )
                    events.extend(HostDeviceKernelEvent(b_v, is_graph_replay=True) for b_v in node_bodies[1:])
                    pending_meta = 0
                if all_modeled and node_bodies:
                    priced_by_pos[origin_pos]["priced_calls"] += 1
                    priced_by_pos[origin_pos]["predicted_body_us"] += graph_body_sum
                    priced_by_pos[origin_pos]["owner_preds"][(r_id, own_key)] = round(graph_body_sum, 3)
                else:
                    priced_by_pos[origin_pos]["unpriced_calls"] += 1
                continue

            call_sig = dict(sig)
            if op_nm in ("FlashAttnVarlenFunc", "vllm::unified_attention_with_output") or any(
                "flash_fwd_" in (a.get("name") or "").lower() for a in acts
            ):
                if q_lens_s is not None and kv_lens_s is not None:
                    ql_f, kvl_f = filter_mixed_attention_q_kv_lens(call_sig, acts, q_lens_s, kv_lens_s)
                    call_sig["vllm_q_lens"] = ql_f
                    call_sig["vllm_kv_lens"] = kvl_f
            elif len(acts) == 1 and "_compute_slot_mapping_kernel" in (acts[0].get("name") or ""):
                if q_lens_s is not None:
                    call_sig["vllm_q_lens"] = q_lens_s
                if slot_contracts_by_step is not None and eng_step in slot_contracts_by_step:
                    sc_list = slot_contracts_by_step[eng_step]
                    if slot_step_ord < len(sc_list):
                        ctrl_item = sc_list[slot_step_ord]
                        slot_step_ord += 1
                        ctrl_grid = ctrl_item.get("grid") or []
                        act_grid = acts[0].get("grid") or []
                        if list(ctrl_grid) == list(act_grid[: len(ctrl_grid)]):
                            call_sig["slot_contract"] = ctrl_item.get("arguments")
                            if ctrl_item.get("source_sha256"):
                                call_sig["slot_source_sha256"] = ctrl_item["source_sha256"]

            pred = model.predict(call_sig, activities=acts)
            if pred["device_body_us"] is None:
                pending_meta += 1
                priced_by_pos[origin_pos]["unpriced_calls"] += 1
                continue

            body_val = float(pred["device_body_us"])
            n_k = len(acts)
            sub_b = pred.get("sub_kernel_body_us") or []
            if len(sub_b) != n_k:
                sub_b = [body_val / n_k] * n_k
            extra_h = model.timeline_config.python_dispatch_per_launch_us if op_nm.startswith("triton_") else 0.0
            events.append(
                HostDeviceKernelEvent(
                    float(sub_b[0]),
                    preceding_metadata_calls=pending_meta,
                    extra_host_us=extra_h,
                )
            )
            events.extend(HostDeviceKernelEvent(float(x)) for x in sub_b[1:])
            pending_meta = 0
            priced_by_pos[origin_pos]["priced_calls"] += 1
            priced_by_pos[origin_pos]["predicted_body_us"] += body_val
            priced_by_pos[origin_pos]["owner_preds"][(r_id, own_key)] = body_val

        scheduler_step_specs.append(
            AsyncSchedulerStepSpec(
                events=tuple(events),
                trailing_metadata_calls=pending_meta,
                is_prefill_step=(step_idx == 0),
            )
        )

    vis_results: List[TimelineStepResult] = simulate_async_visible_token_timeline(
        scheduler_step_specs,
        steps_per_visible_token,
        model.timeline_config,
    )

    step_wall_us = [r.predicted_wall_us for r in vis_results]
    ttft_us = step_wall_us[0] if step_wall_us else 0.0
    itl_list = step_wall_us[1:] if len(step_wall_us) > 1 else []
    sorted_itl = sorted(itl_list)
    if not sorted_itl:
        median_itl_us = 0.0
    elif len(sorted_itl) % 2 == 1:
        median_itl_us = sorted_itl[len(sorted_itl) // 2]
    else:
        mid = len(sorted_itl) // 2
        median_itl_us = 0.5 * (sorted_itl[mid - 1] + sorted_itl[mid])
    e2e_us = round(sum(step_wall_us), 3)

    return {
        "ttft_us": round(ttft_us, 3),
        "median_itl_us": round(median_itl_us, 3),
        "e2e_us": e2e_us,
        "per_position_wall_us": [round(x, 3) for x in step_wall_us],
        "per_position_breakdown": [asdict(r) for r in vis_results],
        "priced_by_position": {
            pos: {
                "priced_calls": info["priced_calls"],
                "unpriced_calls": info["unpriced_calls"],
                "predicted_body_us": round(info["predicted_body_us"], 3),
                "owner_preds": info["owner_preds"],
            }
            for pos, info in sorted(priced_by_pos.items())
        },
    }


def load_gzip_json(path: Path) -> Dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as fp:
        return json.load(fp)
