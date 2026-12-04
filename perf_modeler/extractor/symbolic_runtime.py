"""零第三方依赖符号 torch / F / nn / dist 运行时与执行轨迹上下文。"""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
import importlib.util
import math
from pathlib import Path
import sys
import types
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)
from .collective_ops import install_collectives
from .grouped_mm import grouped_contract
from ..schemas.kernel_schema import DynamicStats, TensorContract
from ..schemas.types import DType, MemoryLayout
from .symbolic_tensor import (
    InputSpec,
    TracerTensor,
    _TracedOp,
    _broadcast_shapes,
    _dimension_index,
    _result_dtype,
    _row_contiguous_strides,
    parse_dtype,
    register_torch_op_dispatcher,
)


class _TraceContext:
    def __init__(self, deployment=None, default_world_size=8, default_group_source=None) -> None:
        self.deployment_world_size = (deployment or {}).get("world_size")
        self.default_world_size = default_world_size
        self.default_group_source = default_group_source or "profile.interconnect.ranks_per_node (assumed default group)"
        self.queried_default_group = False
        self.root_tensors: Dict[str, TensorContract] = {}
        self.input_storage_ids: Dict[str, Optional[int]] = {}
        self.sample_indices_by_root: Dict[str, Tuple[int, ...]] = {}
        self.ops: List[_TracedOp] = []
        self._tmp_counter = 0

    def add_input(self, name: str, spec: InputSpec) -> TracerTensor:
        self.input_storage_ids[name] = spec.storage_id
        sts = spec.resolved_strides()
        align_b = spec.resolved_alignment_bytes()
        varying = [int(s) for d, s in zip(spec.shape, sts) if int(d) > 1 and int(s) > 0]
        lane_st = next(reversed(varying), 1)
        col_major = len(spec.shape) >= 2 and len(sts) == len(spec.shape) and sts[-2] == 1 and sts[-1] > 1
        tc = TensorContract(
            name=name,
            shape=tuple(int(d) for d in spec.shape),
            dtype=spec.dtype,
            role=spec.role,
            storage=spec.storage,
            layout=MemoryLayout.COL_MAJOR if col_major else MemoryLayout.ROW_MAJOR,
            alignment_bytes=align_b,
            stride_elements=max(1, lane_st),
            physical_strides=sts,
        )
        self.root_tensors[name] = tc
        if spec.sample_indices is not None:
            self.sample_indices_by_root[name] = spec.sample_indices
        return TracerTensor(
            self,
            name=name,
            shape=tc.shape,
            dtype=tc.dtype,
            strides=sts,
            root_name=name,
            alignment_bytes=align_b,
            offset_bytes=0,
            sample_indices=spec.sample_indices,
        )

    def make_view(
        self,
        src: TracerTensor,
        new_shape: Tuple[int, ...],
        new_strides: Tuple[int, ...],
        new_offset_bytes: int,
    ) -> TracerTensor:
        base_tc = self.root_tensors.get(src.root_name)
        base_align = base_tc.alignment_bytes if base_tc is not None else src.alignment_bytes
        view = TracerTensor(
            self,
            name=src.name,
            shape=new_shape,
            dtype=src.dtype,
            strides=new_strides,
            root_name=src.root_name,
            alignment_bytes=base_align,
            offset_bytes=new_offset_bytes,
            producer_op_id=src.producer_op_id,
            sample_indices=src.sample_indices,
        )
        view.storage_origin = src.storage_origin
        return view

    def _new_tensor(
        self,
        prefix: str,
        shape: Tuple[int, ...],
        dtype: DType,
        op_id: Optional[int],
        strides: Optional[Tuple[int, ...]] = None,
    ) -> TracerTensor:
        self._tmp_counter += 1
        tname = f"{prefix}_{self._tmp_counter}"
        sts = strides if strides is not None else _row_contiguous_strides(shape)
        return TracerTensor(
            self,
            name=tname,
            shape=shape,
            dtype=dtype,
            strides=sts,
            root_name=tname,
            alignment_bytes=128,
            offset_bytes=0,
            producer_op_id=op_id,
        )

    def binary_pointwise(self, kind: str, lhs: Any, rhs: Any) -> TracerTensor:
        for operand in (lhs, rhs):
            if not isinstance(operand, (TracerTensor, int, float, bool)):
                raise TypeError(f"Unsupported operand type for {kind}: {type(operand)!r}")
        t_in = [x for x in (lhs, rhs) if isinstance(x, TracerTensor)]
        if not t_in:
            raise TypeError("Binary symbolic op requires at least one TracerTensor")
        out_dt = _result_dtype(lhs, rhs)
        if kind == "div" and not out_dt.is_floating:
            out_dt = DType.FP32
        unit = "valu_f32" if out_dt.is_floating else "ialu_u32"
        op_map: Dict[str, Dict[str, float]] = {
            "add": {unit: 1.0},
            "sub": {unit: 1.0},
            "mul": {unit: 1.0},
            "div": {"sfu_rcp": 1.0, "valu_f32": 1.0} if out_dt.is_floating else {"ialu_u32": 4.0},
        }
        result = self.record_pointwise(kind, t_in, op_map[kind], out_dtype=out_dt,
                                       native_pointwise_loop=all(t.dtype == out_dt for t in t_in))
        if len(t_in) == 2 and all(t.dtype == out_dt for t in t_in):
            self.ops[-1].attrs["binary_iterator"] = [
                {"shape": t.shape, "strides": t.strides, "alignment": t.alignment_bytes,
                 "elem_bytes": int(t.dtype.bytes_exact), "dtype": t.dtype.value} for t in (result, *t_in)]
        return result

    def binary_compare(self, kind: str, lhs: Any, rhs: Any) -> TracerTensor:
        for operand in (lhs, rhs):
            if not isinstance(operand, (TracerTensor, int, float, bool)):
                raise TypeError(f"Unsupported operand type for {kind}: {type(operand)!r}")
        t_in = [x for x in (lhs, rhs) if isinstance(x, TracerTensor)]
        if not t_in:
            raise TypeError("Comparison op requires at least one TracerTensor")
        result = self.record_pointwise(kind, t_in, {"ialu_u32": 1.0}, out_dtype=DType.BOOL)
        if len(t_in) == 1:
            self.ops[-1].attrs["scalar_compare"] = {
                "op": kind, "left_tensor": isinstance(lhs, TracerTensor),
                "scalar": rhs if isinstance(lhs, TracerTensor) else lhs,
            }
        return result

    def record_pointwise(
        self,
        op_name: str,
        inputs: List[TracerTensor],
        ops: Dict[str, float],
        *,
        out_dtype: Optional[DType] = None,
        logical_flops_per_iter: Optional[float] = None,
        native_pointwise_loop: bool = False,
    ) -> TracerTensor:
        out_shape = _broadcast_shapes([t.shape for t in inputs]) if inputs else ()
        dt = out_dtype or (inputs[0].dtype if inputs else DType.FP32)
        oid = len(self.ops)
        out = self._new_tensor("tmp_pw", out_shape, dt, oid)
        attrs = {"sub_op": op_name, "op_counts": dict(ops), "native_pointwise_loop": native_pointwise_loop}
        if logical_flops_per_iter is not None:
            attrs["logical_flops_per_iter"] = logical_flops_per_iter
        self.ops.append(_TracedOp(oid, "pointwise", inputs, [out], attrs))
        return out

    def record_matmul(self, a: TracerTensor, b: TracerTensor, bias: Optional[TracerTensor] = None) -> TracerTensor:
        if a.dtype != b.dtype or (bias is not None and bias.dtype != a.dtype):
            raise ValueError("matrix multiplication requires matching tensor dtypes")
        if a.ndim < 2 or b.ndim < 2:
            raise ValueError(f"matmul requires rank >= 2, got {a.shape} and {b.shape}")
        if a.shape[-1] != b.shape[-2]:
            raise ValueError(f"matmul contraction mismatch: {a.shape} @ {b.shape}")
        batch_shape = _broadcast_shapes([a.shape[:-2], b.shape[:-2]])
        out_shape = (*batch_shape, a.shape[-2], b.shape[-1])
        if bias is not None and _broadcast_shapes([out_shape, bias.shape]) != out_shape:
            raise ValueError(f"bias {bias.shape} cannot broadcast to matrix result {out_shape}")
        oid = len(self.ops)
        out = self._new_tensor("tmp_mm", out_shape, a.dtype, oid)
        ins = [a, b] + ([bias] if bias is not None else [])
        self.ops.append(_TracedOp(oid, "matmul", ins, [out], {"has_bias": bias is not None}))
        return out

    def record_reduction(
        self,
        red_kind: str,
        x: TracerTensor,
        *,
        dim: Optional[Union[int, Sequence[int]]],
        keepdim: bool,
        out_dtype: DType,
    ) -> TracerTensor:
        if dim is None or (isinstance(dim, (tuple, list)) and not dim):
            dims = tuple(range(x.ndim))
        elif isinstance(dim, (tuple, list)):
            dims = tuple(_dimension_index(d, x.ndim) for d in dim)
        else:
            dims = (_dimension_index(dim, x.ndim),)
        if len(set(dims)) != len(dims):
            raise ValueError(f"重复归约维度 {dim}")
        if keepdim:
            out_shape = tuple(1 if i in dims else s for i, s in enumerate(x.shape))
        else:
            out_shape = tuple(s for i, s in enumerate(x.shape) if i not in dims)
        oid = len(self.ops)
        out = self._new_tensor("tmp_red", out_shape, out_dtype, oid)
        unit = "valu_f32" if out_dtype.is_floating else "ialu_u32"
        op_counts: Dict[str, float] = {unit: 1.0}
        if red_kind == "argmax":
            op_counts = {"valu_f32": 1.0, "ialu_u32": 2.0}
        self.ops.append(
            _TracedOp(oid, "reduction", [x], [out], {"red_kind": red_kind, "dims": dims, "keepdim": keepdim, "op_counts": op_counts})
        )
        return out

    def record_softmax(self, x: TracerTensor, *, dim: int, out_dtype: DType) -> TracerTensor:
        d = _dimension_index(dim, x.ndim)
        if not out_dtype.is_floating:
            raise ValueError("softmax requires a floating input or a floating dtype")
        oid = len(self.ops)
        out = self._new_tensor("tmp_sm", x.shape, out_dtype, oid)
        self.ops.append(_TracedOp(oid, "softmax", [x], [out], {"dim": d}))
        return out

    def record_norm(
        self,
        norm_kind: str,
        x: TracerTensor,
        normalized_shape,
        weight: Optional[TracerTensor],
        bias: Optional[TracerTensor] = None,
    ) -> TracerTensor:
        suffix = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
        if not suffix or x.shape[-len(suffix):] != suffix:
            raise ValueError("normalized_shape must match the trailing input dimensions")
        if any(t.shape != suffix for t in (weight, bias) if t is not None):
            raise ValueError("normalization weight and bias must match normalized_shape")
        oid = len(self.ops)
        out = self._new_tensor("tmp_norm", x.shape, x.dtype, oid)
        ins = [x] + ([weight] if weight is not None else []) + ([bias] if bias is not None else [])
        self.ops.append(_TracedOp(oid, norm_kind, ins, [out], {
            "dims": tuple(range(x.ndim - len(suffix), x.ndim)),
            "affine_weight": weight is not None, "affine_bias": bias is not None,
        }))
        return out

    def record_cat(self, tensors: Sequence[TracerTensor], dim: int = 0) -> TracerTensor:
        if not tensors:
            raise ValueError("cat requires non-empty tensor list")
        # PyTorch accepts a one-dimensional empty placeholder among tensors of any rank.
        pieces = [t for t in tensors if t.shape != (0,)] or list(tensors)
        t0 = pieces[0]
        if not t0.ndim:
            raise ValueError("cat cannot concatenate scalar tensors")
        d = _dimension_index(dim, t0.ndim)
        if any(t.shape[:d] + t.shape[d+1:] != t0.shape[:d] + t0.shape[d+1:] for t in pieces):
            raise ValueError("cat input extents must agree outside the concatenation dimension")
        out_shape = list(t0.shape)
        extents = [t.shape[d] for t in pieces]
        out_shape[d] = sum(extents)
        oid = len(self.ops)
        out = self._new_tensor("tmp_cat", tuple(out_shape), _result_dtype(*tensors), oid)
        self.ops.append(_TracedOp(oid, "cat", pieces, [out], {
            "dim": d, "input_extents": extents,
            "input_offset_bytes": [t.offset_bytes for t in pieces],
        }))
        return out

    def record_gather(self, kind: str, table: TracerTensor, index: TracerTensor, dim: int = 0) -> TracerTensor:
        d = dim % max(1, table.ndim)
        if kind in {"embedding", "index_select", "masked_rows"} and d == 0:
            out_shape = (*index.shape, *table.shape[1:])
        else:
            out_shape = index.shape
        oid = len(self.ops)
        out = self._new_tensor("tmp_gat", out_shape, table.dtype, oid)
        self.ops.append(_TracedOp(oid, "gather", [table, index], [out], {"gather_kind": kind, "dim": d}))
        return out

    def record_atomic_scatter(
        self,
        kind: str,
        dst: TracerTensor,
        dim: int,
        index: TracerTensor,
        src: TracerTensor,
    ) -> TracerTensor:
        d = dim % max(1, dst.ndim)
        oid = len(self.ops)
        out = self._new_tensor("tmp_scat", dst.shape, dst.dtype, oid)
        if dst.root_name in self.root_tensors:
            self.root_tensors[dst.root_name].role = "inout"
        self.ops.append(_TracedOp(oid, "atomic_scatter", [dst, index, src], [out], {"scatter_kind": kind, "dim": d}))
        return out

    def record_collective(
        self,
        prim: str,
        tensor: TracerTensor,
        *,
        world_size: int = 8,
        group_source: str = "collective arguments",
        reduction: str = "sum",
        out_shape=None,
        group=None,
    ) -> TracerTensor:
        w = int(world_size)
        if w < 1:
            raise ValueError("A collective group must contain at least one rank")
        if out_shape is not None:
            out_shape = tuple(out_shape)
        elif prim == "allgather":
            out_shape = (tensor.shape[0] * w, *tensor.shape[1:]) if tensor.shape else (w,)
        elif prim == "reducescatter":
            out_shape = (max(1, tensor.shape[0] // w), *tensor.shape[1:]) if tensor.shape else (1,)
        else:
            out_shape = tensor.shape
        oid = len(self.ops)
        out = self._new_tensor("tmp_comm", out_shape, tensor.dtype, oid)
        options = {"primitive": prim, "world_size": w, "world_size_source": group_source,
                   "per_rank_bytes": int(tensor.numel() * tensor.dtype.bytes_exact), "reduction": reduction}
        if group is not None:
            options["ranks"] = list(group.ranks)
            if group.backend is not None and group.backend not in ("mccl", "nccl"):
                raise NotImplementedError(f"No device cost model for process group backend {group.backend}")
        # The API mutates its destination. Keep its input signature as it was at submission.
        self.ops.append(_TracedOp(oid, "collective", [copy(tensor)], [out], options))
        return out


_ACTIVE_CTX: ContextVar[Optional[_TraceContext]] = ContextVar("tracing_context", default=None)


def _record_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale=None, enable_gqa=False):
    """Trace SDPA as one primitive; PyTorch only rounds its returned tensor to the input dtype."""
    if dropout_p:
        raise NotImplementedError("SDPA with nonzero dropout requires random mask generation, which the extractor does not model")
    if not (query.dtype == key.dtype == value.dtype and query.dtype.is_floating):
        raise ValueError("SDPA requires matching floating query, key and value dtypes")
    if min(t.ndim for t in (query, key, value)) < 2:
        raise ValueError("SDPA inputs must include sequence and feature dimensions")
    q_len, width = query.shape[-2:]
    kv_len, v_width = value.shape[-2:]
    if key.shape[-2:] != (kv_len, width):
        raise ValueError("SDPA query/key widths and key/value lengths must agree")
    q_batch, k_batch, v_batch = (t.shape[:-2] for t in (query, key, value))
    groups = [1, 1]
    if enable_gqa and q_batch:
        q_heads = q_batch[-1]
        for i, kv_batch in enumerate((k_batch, v_batch)):
            h = kv_batch[-1] if kv_batch else 1
            if not h or q_heads % h:
                raise ValueError("the number of query heads must be divisible by each KV head count")
            groups[i] = q_heads // h
        k_batch = (*k_batch[:-1], q_heads)
        v_batch = (*v_batch[:-1], q_heads)
    batch = _broadcast_shapes([q_batch, k_batch, v_batch])
    inputs = [query, key, value]
    mask_kind = "causal_upper_left" if is_causal else "none"
    if attn_mask is not None:
        if is_causal:
            raise ValueError("SDPA takes either an explicit mask or is_causal=True")
        if attn_mask.dtype not in {DType.BOOL, query.dtype, DType.FP32}:
            raise ValueError("SDPA mask must be boolean, float32 or the query dtype")
        if _broadcast_shapes([(*batch, q_len, kv_len), attn_mask.shape]) != (*batch, q_len, kv_len):
            raise ValueError("SDPA mask must broadcast to the score matrix")
        inputs.append(attn_mask)
        mask_kind = "bool_true_keeps" if attn_mask.dtype == DType.BOOL else "additive"
    triangular_rows = min(q_len, kv_len)
    pairs = (triangular_rows * (triangular_rows + 1) // 2
             + (q_len - triangular_rows) * kv_len) if is_causal else q_len * kv_len
    ctx = query._ctx
    oid = len(ctx.ops)
    out = ctx._new_tensor("sdpa", (*batch, q_len, v_width), query.dtype, oid)
    ctx.ops.append(_TracedOp(oid, "sdpa", inputs, [out], {
        "scale": 1 / math.sqrt(width) if scale is None and width else (1.0 if scale is None else float(scale)),
        "mask_kind": mask_kind, "mask_tensor": attn_mask.root_name if attn_mask is not None else None,
        "enable_gqa": bool(enable_gqa), "kv_head_group_sizes": groups,
        **({"kv_view_offsets_bytes": [key.offset_bytes, value.offset_bytes]} if key.offset_bytes or value.offset_bytes else {}),
        "query_length": q_len, "kv_length": kv_len, "qk_width": width, "value_width": v_width,
        "valid_score_pairs_per_head": pairs if attn_mask is None else None,
        "all_masked_row": "zero", "accumulator_dtype": "fp64" if query.dtype == DType.FP64 else "fp32",
    }))
    return out


def _dispatch_symbolic_torch_op(fn_name: str, *args: Any, **kwargs: Any) -> Any:
    if fn_name in {"grouped_mm", "_grouped_mm"}:
        def grouped(mat_a, mat_b, offs=None, bias=None, out_dtype=None):
            out_dtype = mat_a.dtype if out_dtype is None else parse_dtype(out_dtype)
            shape, meta = grouped_contract(mat_a, mat_b, offs, bias, out_dtype)
            ctx = mat_a._ctx
            if meta["mode"] == "batched":
                result = ctx.record_matmul(mat_a, mat_b)
                ctx.ops[-1].attrs["grouped_mm"] = meta
                return result
            oid = len(ctx.ops)
            result = ctx._new_tensor("grouped_mm", shape, out_dtype, oid)
            ctx.ops.append(_TracedOp(oid, "ragged_grouped_mm", [mat_a,mat_b,offs], [result], {"grouped_mm":meta}))
            return result
        if fn_name == "grouped_mm" and len(args)>2:
            raise TypeError("F.grouped_mm accepts offsets, bias and out_dtype as keyword-only arguments")
        if fn_name == "_grouped_mm":
            def aten_grouped(input, mat2, offs=None, bias=None, out_dtype=None):
                return grouped(input, mat2, offs, bias, out_dtype)
            return aten_grouped(*args, **kwargs)
        return grouped(*args, **kwargs)
    if fn_name in ("matmul", "bmm", "mm"):
        result = getattr(args[0], fn_name)(args[1])
        dest = kwargs.get("out")
        if dest is None:
            return result
        if dest.shape != result.shape or dest.dtype != result.dtype:
            raise NotImplementedError("matrix out uses a resized destination or a different store dtype")
        if any(t.storage_origin == dest.storage_origin for t in args[:2]):
            return dest.copy_(result)
        operation = result._ctx.ops[-1]
        operation.outputs = [dest]
        operation.attrs["writes_destination"] = True
        if dest.root_name in result._ctx.root_tensors:
            result._ctx.root_tensors[dest.root_name].role = "inout"
        return dest
    if fn_name == "addmm":
        bias, m1, m2 = args[0], args[1], args[2]
        return m1._ctx.record_matmul(m1, m2, bias=bias)
    if fn_name == "linear":
        x, w = args[0], args[1]
        bias = args[2] if len(args) > 2 else kwargs.get("bias")
        return x._ctx.record_matmul(x, w.transpose(-2, -1), bias=bias)
    if fn_name == "einsum":
        eq = str(args[0]).replace(" ", "")
        a, b = args[1], args[2]
        lhs_rhs = eq.split("->")
        in_specs = lhs_rhs[0].split(",")
        if len(in_specs) == 2 and len(in_specs[0]) == a.ndim and len(in_specs[1]) == b.ndim:
            s0, s1 = in_specs[0], in_specs[1]
            out_spec = (
                lhs_rhs[1]
                if len(lhs_rhs) > 1
                else "".join(ch for ch in sorted(set(s0 + s1)) if (s0 + s1).count(ch) == 1)
            )
            batch_chs = [ch for ch in out_spec if ch in s0 and ch in s1]
            m_chs = [ch for ch in out_spec if ch in s0 and ch not in s1]
            n_chs = [ch for ch in out_spec if ch in s1 and ch not in s0]
            k_chs = [ch for ch in s0 if ch in s1 and ch not in out_spec]
            dim_sz: Dict[str, int] = {}
            for ch, sz in zip(s0, a.shape):
                dim_sz[ch] = sz
            for ch, sz in zip(s1, b.shape):
                dim_sz[ch] = max(dim_sz.get(ch, 1), sz)
            a_perm = a.permute(*(s0.index(ch) for ch in (*batch_chs, *m_chs, *k_chs)))
            b_perm = b.permute(*(s1.index(ch) for ch in (*batch_chs, *k_chs, *n_chs)))
            b_dims = [dim_sz[ch] for ch in batch_chs]
            m_vol = math.prod((dim_sz[ch] for ch in m_chs), start=1)
            n_vol = math.prod((dim_sz[ch] for ch in n_chs), start=1)
            k_vol = math.prod((dim_sz[ch] for ch in k_chs), start=1)
            a_3d = a_perm if (len(m_chs) == 1 and len(k_chs) == 1) else a_perm.reshape(*b_dims, m_vol, k_vol)
            b_3d = b_perm if (len(k_chs) == 1 and len(n_chs) == 1) else b_perm.reshape(*b_dims, k_vol, n_vol)
            mm_res = a_3d.matmul(b_3d)
            cur_chs = [*batch_chs, *m_chs, *n_chs]
            if len(m_chs) != 1 or len(n_chs) != 1:
                mm_res = mm_res.reshape(*(dim_sz[ch] for ch in cur_chs))
            if cur_chs != list(out_spec) and out_spec:
                mm_res = mm_res.permute(*(cur_chs.index(ch) for ch in out_spec))
            return mm_res
        raise NotImplementedError(f"符号提取尚未实现 einsum 的下标映射 {eq!r}")
    if fn_name in ("add", "sub", "mul", "div", "true_divide"):
        def arithmetic(input, other, *, alpha=1, rounding_mode=None):
            context = input._ctx if isinstance(input, TracerTensor) else other._ctx
            op = "div" if fn_name == "true_divide" else fn_name
            if rounding_mode is not None:
                raise NotImplementedError(f"符号提取尚未实现 torch.{fn_name} 的 rounding_mode={rounding_mode!r}")
            if alpha != 1:
                if op not in {"add", "sub"}:
                    raise TypeError(f"torch.{op} has no alpha argument")
                dtype = _result_dtype(input, other)
                if not dtype.is_floating and isinstance(alpha, float):
                    raise ValueError("integral tensor addition requires integral alpha")
                tensors = [x for x in (input, other) if isinstance(x, TracerTensor)]
                unit = "vfma_f32" if dtype.is_floating else "imad_u32"
                return context.record_pointwise(op, tensors, {unit: 1.0}, out_dtype=dtype,
                                                logical_flops_per_iter=2.0 if dtype.is_floating else 0.0)
            return context.binary_pointwise(op, input, other)
        return arithmetic(*args, **kwargs)
    if fn_name == "addcmul":
        def addcmul(input, tensor1, tensor2, *, value=1):
            dtype = _result_dtype(input, tensor1, tensor2)
            unit = "vfma_f32" if dtype.is_floating else "imad_u32"
            operations = {unit: 1.0}
            if value != 1:
                operations["valu_f32" if dtype.is_floating else "ialu_u32"] = 1.0
            logical_flops = (2.0 + (value != 1)) if dtype.is_floating else 0.0
            return input._ctx.record_pointwise("addcmul", [input, tensor1, tensor2], operations,
                                               out_dtype=dtype, logical_flops_per_iter=logical_flops)
        return addcmul(*args, **kwargs)
    if fn_name == "pow":
        if isinstance(args[0], TracerTensor):
            return args[0].pow(args[1])
        return args[1]._ctx.record_pointwise("pow", [args[1]], {"sfu_exp2": 2.0, "valu_f32": 2.0})
    if fn_name in ("lt", "le", "gt", "ge", "eq", "ne"):
        return args[0]._ctx.binary_compare(fn_name, args[0], args[1]) if isinstance(args[0], TracerTensor) else args[1]._ctx.binary_compare(fn_name, args[0], args[1])
    if fn_name == "masked_fill":
        return args[0].masked_fill(args[1], args[2])
    if fn_name == "tril":
        return args[0].tril(int(args[1]) if len(args) > 1 else int(kwargs.get("diagonal", 0)))
    if fn_name == "triu":
        return args[0].triu(int(args[1]) if len(args) > 1 else int(kwargs.get("diagonal", 0)))
    if fn_name == "arange":
        ctx = _ACTIVE_CTX.get()
        if ctx is None:
            raise RuntimeError("torch.arange must be called inside extract_kernel_spec")
        if len(args) == 1:
            start_v, end_v, step_v = 0.0, float(args[0]), 1.0
        elif len(args) == 2:
            start_v, end_v, step_v = float(args[0]), float(args[1]), 1.0
        else:
            start_v, end_v, step_v = float(args[0]), float(args[1]), float(args[2])
        n_el = max(1, math.ceil((end_v - start_v) / max(1e-9, abs(step_v))))
        dt_ar = parse_dtype(kwargs["dtype"]) if "dtype" in kwargs and kwargs["dtype"] is not None else DType.INT64
        oid_ar = len(ctx.ops)
        out_ar = ctx._new_tensor("tmp_ar", (n_el,), dt_ar, oid_ar)
        ctx.ops.append(_TracedOp(oid_ar, "pointwise", [], [out_ar], {"sub_op": "arange", "start": start_v, "step": step_v, "op_counts": {"imad_u32": 2.0}}))
        return out_ar
    if fn_name == "exp":
        return args[0].exp()
    if fn_name == "log":
        return args[0].log()
    if fn_name == "sqrt":
        return args[0].sqrt()
    if fn_name == "rsqrt":
        return args[0].rsqrt()
    if fn_name == "sin":
        return args[0].sin()
    if fn_name == "cos":
        return args[0].cos()
    if fn_name == "tanh":
        return args[0].tanh()
    if fn_name == "sigmoid":
        return args[0].sigmoid()
    if fn_name == "relu":
        return args[0].relu()
    if fn_name == "silu":
        x = args[0]
        return x._ctx.record_pointwise("silu", [x], {"sfu_exp2": 1.0, "sfu_rcp": 1.0, "valu_f32": 3.0})
    if fn_name == "gelu":
        x = args[0]
        return x._ctx.record_pointwise("gelu", [x], {"sfu_tanh": 1.0, "vfma_f32": 3.0, "valu_f32": 2.0})
    if fn_name == "where":
        t_ins = [x for x in args[:3] if isinstance(x, TracerTensor)]
        dt = _result_dtype(*args[1:3])
        needs_no_cast = all(not isinstance(t, TracerTensor) or t.dtype == dt for t in args[1:3])
        out = t_ins[0]._ctx.record_pointwise("where", t_ins, {"ialu_u32": 2.0}, out_dtype=dt,
                                             native_pointwise_loop=needs_no_cast)
        if isinstance(args[1], TracerTensor) and not isinstance(args[2], TracerTensor):
            out._ctx.ops[out.producer_op_id].attrs["false_scalar"] = args[2]
        return out
    if fn_name == "softmax":
        dim = args[1] if len(args) > 1 else kwargs.get("dim", -1)
        return args[0].softmax(dim=dim, dtype=kwargs.get("dtype"))
    if fn_name == "rms_norm":
        x = args[0]
        w = args[2] if len(args) > 2 else kwargs.get("weight")
        shape = args[1] if len(args) > 1 else kwargs["normalized_shape"]
        return x._ctx.record_norm("rms_norm", x, shape, w)
    if fn_name == "layer_norm":
        x = args[0]
        w = args[2] if len(args) > 2 else kwargs.get("weight")
        b = args[3] if len(args) > 3 else kwargs.get("bias")
        shape = args[1] if len(args) > 1 else kwargs["normalized_shape"]
        return x._ctx.record_norm("layer_norm", x, shape, w, b)
    if fn_name == "cumsum":
        def cumsum(input, dim, *, dtype=None, out=None):
            if out is not None:
                raise NotImplementedError("cumsum into a caller-owned buffer requires its alias and resize semantics")
            return input.cumsum(dim, dtype=dtype)
        return cumsum(*args, **kwargs)
    if fn_name == "sum":
        return args[0].sum(*args[1:], **kwargs)
    if fn_name == "mean":
        return args[0].mean(*args[1:], **kwargs)
    if fn_name == "amax":
        return args[0].amax(*args[1:], **kwargs)
    if fn_name == "max":
        dim = args[1] if len(args) > 1 else kwargs.get("dim")
        return args[0].max(dim=dim, keepdim=bool(kwargs.get("keepdim", False)))
    if fn_name == "argmax":
        dim = args[1] if len(args) > 1 else kwargs.get("dim")
        return args[0].argmax(dim=dim, keepdim=bool(kwargs.get("keepdim", False)))
    if fn_name == "topk":
        def topk(input, k, dim=None, largest=True, sorted=True, *, out=None):
            if out is not None:
                raise NotImplementedError("topk with caller-owned output buffers requires mutation and resize semantics")
            return input.topk(k, dim, largest, sorted)
        return topk(*args, **kwargs)
    if fn_name in ("cat", "concat"):
        def concatenate(tensors, dim=0):
            return _ACTIVE_CTX.get().record_cat(tensors, dim=dim)
        return concatenate(*args, **kwargs)
    if fn_name == "split":
        sec = args[1] if len(args) > 1 else kwargs.get("split_size_or_sections")
        dim = args[2] if len(args) > 2 else kwargs.get("dim", 0)
        return args[0].split(sec, dim=dim)
    if fn_name == "chunk":
        def chunk(input, chunks, dim=0):
            return input.chunk(chunks, dim)
        return chunk(*args, **kwargs)
    if fn_name == "unsqueeze":
        dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
        return args[0].unsqueeze(dim)
    if fn_name == "squeeze":
        dim = args[1] if len(args) > 1 else kwargs.get("dim")
        return args[0].squeeze(dim) if dim is not None else args[0].squeeze()
    if fn_name == "transpose":
        return args[0].transpose(int(args[1]), int(args[2]))
    if fn_name == "permute":
        dims = args[1] if (len(args) == 2 and isinstance(args[1], (tuple, list))) else args[1:]
        return args[0].permute(*dims)
    if fn_name == "reshape":
        shp = args[1] if (len(args) == 2 and isinstance(args[1], (tuple, list))) else args[1:]
        return args[0].reshape(*shp)
    if fn_name == "flatten":
        s_d = int(args[1]) if len(args) > 1 else int(kwargs.get("start_dim", 0))
        e_d = int(args[2]) if len(args) > 2 else int(kwargs.get("end_dim", -1))
        return args[0].flatten(start_dim=s_d, end_dim=e_d)
    if fn_name == "repeat_interleave":
        def repeat_interleave(input, repeats, dim=None, *, output_size=None):
            return input.repeat_interleave(repeats, dim, output_size=output_size)
        return repeat_interleave(*args, **kwargs)
    if fn_name == "abs":
        return args[0].abs()
    if fn_name == "clamp":
        return args[0].clamp(
            args[1] if len(args) > 1 else kwargs.get("min"),
            args[2] if len(args) > 2 else kwargs.get("max"),
        )
    if fn_name == "clone":
        return args[0].clone(**kwargs)
    if fn_name == "embedding":
        indices, weight = args[0], args[1]
        return weight._ctx.record_gather("embedding", weight, indices, dim=0)
    if fn_name == "index_select":
        table, dim, indices = args[0], int(args[1]), args[2]
        return table._ctx.record_gather("index_select", table, indices, dim=dim)
    if fn_name == "gather":
        table, dim, index = args[0], int(args[1]), args[2]
        return table._ctx.record_gather("gather", table, index, dim=dim)
    if fn_name == "index_add":
        return args[0].index_add(int(args[1]), args[2], args[3])
    if fn_name == "scatter_add":
        return args[0].scatter_add(int(args[1]), args[2], args[3])
    if fn_name == "scaled_dot_product_attention":
        return _record_sdpa(*args, **kwargs)
    if fn_name in {"empty","ones","zeros"}:
        shape = kwargs["size"] if "size" in kwargs else args[0] if len(args) == 1 and isinstance(args[0], (list, tuple)) else args
        allocated = _ACTIVE_CTX.get()._new_tensor("empty", tuple(shape), parse_dtype(kwargs.get("dtype") or DType.FP32), None)
        return allocated if fn_name == "empty" else allocated.fill_(int(fn_name == "ones"))
    if fn_name in ("zeros_like", "empty_like", "ones_like"):
        src = args[0]
        dt = parse_dtype(kwargs["dtype"]) if "dtype" in kwargs and kwargs["dtype"] is not None else src.dtype
        if fn_name == "empty_like":
            return src.new_empty(src.shape, dtype=dt)
        return src._ctx.record_pointwise(fn_name, [src], {}, out_dtype=dt)
    raise NotImplementedError(f"Unsupported symbolic PyTorch op: {fn_name}")


def _build_symbolic_torch_modules() -> Tuple[types.ModuleType, types.ModuleType, types.ModuleType, types.ModuleType]:
    torch_mod = types.ModuleType("torch")
    nn_mod = types.ModuleType("torch.nn")
    F_mod = types.ModuleType("torch.nn.functional")
    dist_mod = types.ModuleType("torch.distributed")

    torch_mod.Tensor = TracerTensor  # type: ignore[attr-defined]
    torch_mod.float16 = DType.FP16  # type: ignore[attr-defined]
    torch_mod.half = DType.FP16  # type: ignore[attr-defined]
    torch_mod.bfloat16 = DType.BF16  # type: ignore[attr-defined]
    torch_mod.float32 = DType.FP32  # type: ignore[attr-defined]
    torch_mod.float = DType.FP32  # type: ignore[attr-defined]
    torch_mod.float64 = DType.FP64  # type: ignore[attr-defined]
    torch_mod.int8 = DType.INT8  # type: ignore[attr-defined]
    torch_mod.uint8 = DType.UINT8  # type: ignore[attr-defined]
    torch_mod.bool = DType.BOOL  # type: ignore[attr-defined]
    torch_mod.int16 = DType.INT16  # type: ignore[attr-defined]
    torch_mod.int32 = DType.INT32  # type: ignore[attr-defined]
    torch_mod.int = DType.INT32  # type: ignore[attr-defined]
    torch_mod.int64 = DType.INT64  # type: ignore[attr-defined]
    torch_mod.long = DType.INT64  # type: ignore[attr-defined]
    torch_mod.contiguous_format = "contiguous_format"
    torch_mod.preserve_format = "preserve_format"

    for op_nm in (
        "matmul",
        "bmm",
        "mm",
        "addmm",
        "einsum",
        "add",
        "addcmul",
        "sub",
        "mul",
        "div",
        "pow",
        "lt",
        "le",
        "gt",
        "ge",
        "eq",
        "ne",
        "exp",
        "log",
        "sqrt",
        "rsqrt",
        "sin",
        "cos",
        "tanh",
        "sigmoid",
        "relu",
        "where",
        "softmax",
        "masked_fill",
        "tril",
        "triu",
        "arange",
        "sum",
        "cumsum",
        "mean",
        "amax",
        "max",
        "argmax",
        "topk",
        "_grouped_mm",
        "cat",
        "concat",
        "split",
        "chunk",
        "unsqueeze",
        "squeeze",
        "transpose",
        "permute",
        "reshape",
        "flatten",
        "repeat_interleave",
        "abs",
        "clamp",
        "clone",
        "index_select",
        "gather",
        "index_add",
        "scatter_add",
        "zeros_like",
        "zeros",
        "ones",
        "empty_like",
        "empty",
        "ones_like",
    ):
        setattr(torch_mod, op_nm, lambda *a, _n=op_nm, **kw: _dispatch_symbolic_torch_op(_n, *a, **kw))

    for f_nm in (
        "linear",
        "silu",
        "gelu",
        "relu",
        "softmax",
        "rms_norm",
        "layer_norm",
        "embedding",
        "scaled_dot_product_attention",
        "grouped_mm",
    ):
        setattr(F_mod, f_nm, lambda *a, _n=f_nm, **kw: _dispatch_symbolic_torch_op(_n, *a, **kw))

    def _bind_inplace_target(dst_obj: Any, res_t: TracerTensor) -> None:
        if isinstance(dst_obj, TracerTensor):
            dst_obj.name = res_t.name
            dst_obj.root_name = res_t.root_name
            if dst_obj.shape != res_t.shape:
                dst_obj.shape = res_t.shape
                dst_obj.strides = res_t.strides
            dst_obj.producer_op_id = res_t.producer_op_id

    def _reduce_scatter(*args: Any, world_size: int = 8, **_kw: Any) -> TracerTensor:
        if len(args) >= 2 and isinstance(args[1], TracerTensor):
            out_target, inp_t = args[0], args[1]
            res_t = inp_t._ctx.record_collective("reducescatter", inp_t, world_size=int(world_size))
            _bind_inplace_target(out_target, res_t)
            return res_t
        if len(args) >= 2 and isinstance(args[1], (list, tuple)) and args[1] and isinstance(args[1][0], TracerTensor):
            out_target = args[0]
            cat_in = args[1][0]._ctx.record_cat(args[1], dim=0)
            res_t = cat_in._ctx.record_collective("reducescatter", cat_in, world_size=max(2, len(args[1])))
            _bind_inplace_target(out_target, res_t)
            return res_t
        inp_t = args[0]
        w = int(args[1]) if len(args) >= 2 and isinstance(args[1], int) else int(world_size)
        return inp_t._ctx.record_collective("reducescatter", inp_t, world_size=w)

    def _all_to_all_single(*args: Any, world_size: int = 8, **_kw: Any) -> TracerTensor:
        if len(args) >= 2 and isinstance(args[1], TracerTensor):
            out_target, inp_t = args[0], args[1]
            res_t = inp_t._ctx.record_collective("alltoall", inp_t, world_size=int(world_size))
            _bind_inplace_target(out_target, res_t)
            return res_t
        inp_t = args[0]
        w = int(args[1]) if len(args) >= 2 and isinstance(args[1], int) else int(world_size)
        return inp_t._ctx.record_collective("alltoall", inp_t, world_size=w)

    install_collectives(dist_mod, _ACTIVE_CTX.get, _bind_inplace_target)
    dist_mod.reduce_scatter = _reduce_scatter  # type: ignore[attr-defined]
    dist_mod.reduce_scatter_tensor = _reduce_scatter  # type: ignore[attr-defined]
    dist_mod.all_to_all_single = _all_to_all_single  # type: ignore[attr-defined]

    nn_mod.functional = F_mod  # type: ignore[attr-defined]
    torch_mod.nn = nn_mod  # type: ignore[attr-defined]
    torch_mod.distributed = dist_mod  # type: ignore[attr-defined]
    from .routed_experts import OPS
    torch_mod.ops = OPS
    return torch_mod, nn_mod, F_mod, dist_mod


SYMBOLIC_TORCH, SYMBOLIC_NN, SYMBOLIC_F, SYMBOLIC_DIST = _build_symbolic_torch_modules()
register_torch_op_dispatcher(_dispatch_symbolic_torch_op)


@contextmanager
def _symbolic_torch_import_guard() -> Iterator[None]:
    """当宿主环境未安装 PyTorch 时，在加载用户参考脚本期间提供零依赖符号 torch 模块，退出后恢复 sys.modules。"""
    has_real_torch = importlib.util.find_spec("torch") is not None
    if has_real_torch:
        yield
        return
    saved = {k: sys.modules.get(k) for k in ("torch", "torch.nn", "torch.nn.functional", "torch.distributed")}
    sys.modules["torch"] = SYMBOLIC_TORCH
    sys.modules["torch.nn"] = SYMBOLIC_NN
    sys.modules["torch.nn.functional"] = SYMBOLIC_F
    sys.modules["torch.distributed"] = SYMBOLIC_DIST
    try:
        yield
    finally:
        for mod_name, prev in saved.items():
            if prev is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = prev


def load_pytorch_function_from_file(py_file: Union[str, Path], fn_name: str) -> Callable[..., Any]:
    path = Path(py_file).resolve()
    spec = importlib.util.spec_from_file_location(f"_user_ref_{path.stem}", str(path))
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load Python module from {path}")
    module = importlib.util.module_from_spec(spec)
    with _symbolic_torch_import_guard():
        spec.loader.exec_module(module)
    if not hasattr(module, fn_name):
        raise ValueError(f"Function {fn_name!r} not found in {path}")
    return getattr(module, fn_name)


def _infer_dynamic_stats_from_samples(ctx: _TraceContext) -> DynamicStats:
    dyn = DynamicStats()
    for op in ctx.ops:
        if op.op_type == "atomic_scatter":
            dst, index_t = op.inputs[0], op.inputs[1]
            total_buckets = max(1, dst.shape[int(op.attrs["dim"])])
            dyn.atomic_unique_buckets = min(total_buckets, max(1, index_t.numel()))
            samples = index_t.sample_indices or ctx.sample_indices_by_root.get(index_t.root_name)
            if samples:
                cnts = Counter(samples)
                u_cnt = max(1, len(cnts))
                dyn.atomic_unique_buckets = u_cnt
                n_tot = len(samples)
                avg = n_tot / float(u_cnt)
                hot_vals = [v for v in cnts.values() if v > max(2.0, avg * 2.5)]
                if hot_vals:
                    dyn.atomic_hot_buckets = len(hot_vals)
                    dyn.atomic_hot_collision_ratio = round(min(1.0, sum(hot_vals) / float(n_tot)), 4)
                else:
                    dyn.atomic_hot_buckets = 1
                    dyn.atomic_hot_collision_ratio = 0.0
        elif op.op_type == "gather":
            table, index_t = op.inputs[0], op.inputs[1]
            row_elems = math.prod(table.shape[1:], start=1) if table.ndim >= 2 else 1
            row_b = row_elems * table.dtype.bytes_exact
            samples = index_t.sample_indices or ctx.sample_indices_by_root.get(index_t.root_name)
            if samples:
                cnts = Counter(samples)
                freqs = sorted(cnts.values(), reverse=True)
                target = 0.90 * len(samples)
                acc = 0
                k_90 = 0
                for f in freqs:
                    acc += f
                    k_90 += 1
                    if acc >= target:
                        break
                dyn.working_set_hot_bytes = float(max(1, k_90) * row_b)

    for samples in ctx.sample_indices_by_root.values():
        if len(samples) >= 3 and samples[0] == 0 and all(b >= a for a, b in zip(samples[:-1], samples[1:])):
            segs = [b - a for a, b in zip(samples[:-1], samples[1:]) if b > a]
            if len(segs) >= 2:
                mean_seg = sum(segs) / float(len(segs))
                if mean_seg > 0:
                    dyn.sync_skew_ratio = round(max(dyn.sync_skew_ratio, max(segs) / mean_seg), 4)
    return dyn
