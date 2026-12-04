"""符号张量 TracerTensor、物理步幅/对齐代数与输入输出张量契约定义。"""

from collections import namedtuple
from copy import copy
from dataclasses import dataclass
import math
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)
from ..schemas.types import DType, StorageSpace


_TORCH_OP_DISPATCHER: Optional[Callable[..., Any]] = None


def register_torch_op_dispatcher(dispatcher: Callable[..., Any]) -> None:
    """Register the symbolic torch op dispatcher called by ``TracerTensor.__torch_function__``."""
    global _TORCH_OP_DISPATCHER
    _TORCH_OP_DISPATCHER = dispatcher


_DTYPE_ALIASES: Dict[str, DType] = {
    "fp16": DType.FP16,
    "float16": DType.FP16,
    "half": DType.FP16,
    "torch.float16": DType.FP16,
    "torch.half": DType.FP16,
    "bf16": DType.BF16,
    "bfloat16": DType.BF16,
    "torch.bfloat16": DType.BF16,
    "fp32": DType.FP32,
    "float32": DType.FP32,
    "float": DType.FP32,
    "torch.float32": DType.FP32,
    "torch.float": DType.FP32,
    "tf32": DType.TF32,
    "fp64": DType.FP64,
    "float64": DType.FP64,
    "double": DType.FP64,
    "torch.float64": DType.FP64,
    "torch.double": DType.FP64,
    "fp8_e4m3": DType.FP8_E4M3,
    "torch.float8_e4m3fn": DType.FP8_E4M3,
    "fp8_e5m2": DType.FP8_E5M2,
    "torch.float8_e5m2": DType.FP8_E5M2,
    "int8": DType.INT8,
    "torch.int8": DType.INT8,
    "uint8": DType.UINT8,
    "bool": DType.BOOL,
    "int16": DType.INT16,
    "torch.int16": DType.INT16,
    "torch.uint8": DType.UINT8,
    "torch.bool": DType.BOOL,
    "int4": DType.INT4,
    "int32": DType.INT32,
    "int": DType.INT32,
    "torch.int32": DType.INT32,
    "torch.int": DType.INT32,
    "uint32": DType.UINT32,
    "int64": DType.INT64,
    "long": DType.INT64,
    "torch.int64": DType.INT64,
    "torch.long": DType.INT64,
    "uint64": DType.UINT64,
}


def parse_dtype(val: Union[DType, str, Any]) -> DType:
    if isinstance(val, DType):
        return val
    key = str(val).strip().lower()
    if key in _DTYPE_ALIASES:
        return _DTYPE_ALIASES[key]
    return DType(key)


def _row_contiguous_strides(shape: Sequence[int]) -> Tuple[int, ...]:
    if not shape:
        return ()
    out = [1] * len(shape)
    acc = 1
    for idx in range(len(shape) - 1, -1, -1):
        out[idx] = acc
        acc *= max(1, int(shape[idx]))
    return tuple(out)


def _view_strides(shape, strides, target):
    """Refactor contiguous runs independently; a view cannot bridge a gap in storage."""
    if not shape or math.prod(shape)==0:
        return strides if shape==target else _row_contiguous_strides(target)
    result=[0]*len(target)
    out_axis=len(target)-1
    run_stride=strides[-1]
    old_count=new_count=1
    for axis in reversed(range(len(shape))):
        old_count*=shape[axis]
        if axis and (shape[axis-1]==1 or strides[axis-1]==old_count*run_stride):
            continue
        while out_axis>=0 and (new_count<old_count or target[out_axis]==1):
            result[out_axis]=new_count*run_stride
            new_count*=target[out_axis]
            out_axis-=1
        if new_count!=old_count:
            return None
        if axis:
            run_stride=strides[axis-1]
            old_count=new_count=1
    return tuple(result) if out_axis==-1 else None


def _dimension_index(dim: int, ndim: int) -> int:
    rank = max(1, ndim)
    if not -rank <= dim < rank:
        raise ValueError(f"dimension {dim} out of range for rank {ndim}")
    return dim % rank


def _result_dtype(*operands) -> DType:
    """ATen promotes by category, then by dimensioned / scalar tensor / Python scalar."""
    groups = {}
    for x in operands:
        if isinstance(x, TracerTensor):
            dtype, priority = x.dtype, 2 if x.ndim else 1
        else:
            dtype = {bool: DType.BOOL, int: DType.INT64, float: DType.FP32}[type(x)]
            priority = 0
        category = 2 if dtype.is_floating else int(dtype != DType.BOOL)
        groups.setdefault((category, priority), set()).add(dtype)
    dtypes = groups[max(groups)]
    if len(dtypes) == 1:
        return next(iter(dtypes))
    if dtypes <= {DType.FP16, DType.BF16}:
        return DType.FP32
    if dtypes <= {DType.INT8, DType.UINT8}:
        return DType.INT16
    if any(t in dtypes for t in (DType.UINT32, DType.UINT64, DType.FP8_E4M3, DType.FP8_E5M2)):
        raise ValueError(f"unsupported PyTorch dtype promotion: {', '.join(sorted(d.value for d in dtypes))}")
    return max(dtypes, key=lambda t: t.precision_rank)


def _compute_alignment_bytes(base_align: int, offset_bytes: int) -> int:
    b = max(1, min(128, int(base_align)))
    off = abs(int(offset_bytes))
    if off == 0:
        return b
    g = math.gcd(b, off)
    return max(1, g)


def _is_live_torch_tensor(obj: Any) -> bool:
    return (
        hasattr(obj, "shape")
        and hasattr(obj, "stride")
        and hasattr(obj, "dtype")
        and hasattr(obj, "storage_offset")
        and callable(getattr(obj, "stride", None))
    )


@dataclass
class InputSpec:
    """单个参考函数输入参数契约（支持形状、物理步幅、首地址字节偏移与样本索引值）。"""

    shape: Tuple[int, ...]
    dtype: DType = DType.BF16
    strides: Optional[Tuple[int, ...]] = None
    storage_offset_bytes: int = 0
    alignment_bytes: Optional[int] = None
    role: str = "input"
    storage: StorageSpace = StorageSpace.HBM_DEFAULT
    sample_indices: Optional[Tuple[int, ...]] = None
    storage_id: Optional[int] = None

    def resolved_strides(self) -> Tuple[int, ...]:
        if self.strides is not None:
            return tuple(int(s) for s in self.strides)
        return _row_contiguous_strides(self.shape)

    def resolved_alignment_bytes(self) -> int:
        base = 128 if self.alignment_bytes is None else int(self.alignment_bytes)
        return _compute_alignment_bytes(base, self.storage_offset_bytes)

    @classmethod
    def from_any(cls, obj: Any) -> "InputSpec":
        if isinstance(obj, cls):
            return obj
        if _is_live_torch_tensor(obj):
            dt = parse_dtype(str(obj.dtype))
            shp = tuple(int(d) for d in obj.shape)
            sts = tuple(int(s) for s in obj.stride())
            elem_b = max(1, int(round(dt.bytes_exact)))
            off_b = int(obj.storage_offset()) * elem_b
            align_b: Optional[int] = None
            if hasattr(obj, "data_ptr") and callable(obj.data_ptr):
                ptr = int(obj.data_ptr())
                if ptr > 0:
                    align_b = max(1, math.gcd(128, ptr))
                    off_b = 0
            sampled: Optional[Tuple[int, ...]] = None
            if dt in {DType.INT32, DType.INT64} and hasattr(obj, "numel"):
                n_el = int(obj.numel())
                if 0 < n_el <= 1_000_000 and hasattr(obj, "detach"):
                    flat = obj.detach().cpu().reshape(-1).tolist()
                    sampled = tuple(int(v) for v in flat)
            return cls(
                shape=shp,
                dtype=dt,
                strides=sts,
                storage_offset_bytes=off_b,
                alignment_bytes=align_b,
                sample_indices=sampled,
                storage_id=(obj.untyped_storage().data_ptr() if hasattr(obj, "untyped_storage")
                            and obj.device.type != "meta" else None),
            )
        if isinstance(obj, Mapping):
            shp = tuple(int(d) for d in obj["shape"])
            dt = parse_dtype(obj.get("dtype", "bf16"))
            sts_raw = obj.get("strides")
            sts = tuple(int(s) for s in sts_raw) if sts_raw is not None else None
            off_b = int(obj.get("storage_offset_bytes", 0))
            if "offset_elements" in obj and off_b == 0:
                off_b = int(obj["offset_elements"]) * max(1, int(round(dt.bytes_exact)))
            align_raw = obj.get("alignment_bytes")
            align_b = int(align_raw) if align_raw is not None else None
            role = str(obj.get("role", "input"))
            storage = StorageSpace(obj.get("storage", StorageSpace.HBM_DEFAULT.value))
            samp_raw = obj.get("sample_indices")
            if "values" in obj and dt in {DType.INT32, DType.INT64} and len(shp) == 1:
                samp_raw = obj["values"]
                if len(samp_raw) != shp[0]:
                    raise ValueError("integer input values must describe the full vector")
            sampled = tuple(int(v) for v in samp_raw) if samp_raw is not None else None
            return cls(
                shape=shp,
                dtype=dt,
                strides=sts,
                storage_offset_bytes=off_b,
                alignment_bytes=align_b,
                role=role,
                storage=storage,
                sample_indices=sampled,
                storage_id=obj.get("alias"),
            )
        raise TypeError(f"Unsupported input specification type: {type(obj)!r}")


_TorchMaxReturn = namedtuple("_TorchMaxReturn", ["values", "indices"])
_TorchTopKReturn = namedtuple("_TorchTopKReturn", ["values", "indices"])


@dataclass
class _TracedOp:
    op_id: int
    op_type: str
    inputs: List["TracerTensor"]
    outputs: List["TracerTensor"]
    attrs: Dict[str, Any]


@dataclass
class _HostScalar:
    payload: "TracerTensor"

    def __bool__(self):
        raise NotImplementedError("A data-dependent host branch requires the scalar value")


class TracerTensor:
    """携带多维形状、物理步幅、根存储契约与对齐模数的零内存分配符号张量。"""

    def __init__(
        self,
        ctx: "_TraceContext",
        name: str,
        shape: Tuple[int, ...],
        dtype: DType,
        strides: Optional[Tuple[int, ...]] = None,
        *,
        root_name: Optional[str] = None,
        alignment_bytes: int = 128,
        offset_bytes: int = 0,
        producer_op_id: Optional[int] = None,
        sample_indices: Optional[Tuple[int, ...]] = None,
    ) -> None:
        self._ctx = ctx
        self.name = name
        self.shape = tuple(int(d) for d in shape)
        self.dtype = parse_dtype(dtype)
        self.strides = tuple(int(s) for s in strides) if strides is not None else _row_contiguous_strides(self.shape)
        self.root_name = root_name or name
        self.storage_origin = self.root_name
        self.offset_bytes = int(offset_bytes)
        self.alignment_bytes = _compute_alignment_bytes(alignment_bytes, self.offset_bytes)
        self.producer_op_id = producer_op_id
        self.sample_indices = sample_indices

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def dim(self) -> int:
        return len(self.shape)

    def size(self, dim: Optional[int] = None) -> Union[Tuple[int, ...], int]:
        if dim is None:
            return self.shape
        return self.shape[dim % max(1, len(self.shape))]

    def stride(self, dim: Optional[int] = None) -> Union[Tuple[int, ...], int]:
        if dim is None:
            return self.strides
        return self.strides[dim % max(1, len(self.strides))]

    def numel(self) -> int:
        return math.prod(self.shape, start=1)

    def is_contiguous(self) -> bool:
        if not self.shape or 0 in self.shape:
            return True
        expected = _row_contiguous_strides(self.shape)
        return all(
            int(ext) <= 1 or int(st) == int(exp)
            for ext, st, exp in zip(self.shape, self.strides, expected)
        )

    @property
    def T(self) -> "TracerTensor":
        if self.ndim < 2:
            return self
        return self.permute(*reversed(range(self.ndim)))

    @property
    def mT(self) -> "TracerTensor":
        return self.transpose(-2, -1)

    def transpose(self, dim0: int, dim1: int) -> "TracerTensor":
        if self.ndim == 0:
            return self
        d0 = dim0 % self.ndim
        d1 = dim1 % self.ndim
        perm = list(range(self.ndim))
        perm[d0], perm[d1] = perm[d1], perm[d0]
        return self.permute(*perm)

    def permute(self, *dims: Union[int, Sequence[int]]) -> "TracerTensor":
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            order = [int(x) % self.ndim for x in dims[0]]
        else:
            order = [int(x) % self.ndim for x in dims]
        new_shape = tuple(self.shape[i] for i in order)
        new_strides = tuple(self.strides[i] for i in order)
        return self._ctx.make_view(self, new_shape, new_strides, self.offset_bytes)

    def unsqueeze(self, dim: int) -> "TracerTensor":
        nd = self.ndim + 1
        d = dim % nd
        shp = list(self.shape)
        sts = list(self.strides)
        fill_st = (shp[d] * sts[d]) if d < len(shp) else 1
        shp.insert(d, 1)
        sts.insert(d, fill_st)
        return self._ctx.make_view(self, tuple(shp), tuple(sts), self.offset_bytes)

    def squeeze(self, dim: Optional[int] = None) -> "TracerTensor":
        if dim is None:
            pairs = [(s, st) for s, st in zip(self.shape, self.strides) if s != 1]
        else:
            d = dim % max(1, self.ndim)
            pairs = [(s, st) for idx, (s, st) in enumerate(zip(self.shape, self.strides)) if not (idx == d and s == 1)]
        if not pairs:
            return self._ctx.make_view(self, (), (), self.offset_bytes)
        new_s, new_st = zip(*pairs)
        return self._ctx.make_view(self, tuple(new_s), tuple(new_st), self.offset_bytes)

    def expand(self, *sizes: Union[int, Sequence[int]]) -> "TracerTensor":
        raw = list(sizes[0]) if (len(sizes) == 1 and isinstance(sizes[0], (tuple, list))) else [int(x) for x in sizes]
        pad = len(raw) - self.ndim
        src_s = (1,) * max(0, pad) + self.shape
        src_st = (0,) * max(0, pad) + self.strides
        out_s: List[int] = []
        out_st: List[int] = []
        for req, cur_s, cur_st in zip(raw, src_s, src_st):
            target = cur_s if req == -1 else int(req)
            if cur_s == target:
                out_s.append(cur_s)
                out_st.append(cur_st)
            elif cur_s == 1:
                out_s.append(target)
                out_st.append(0)
            else:
                raise ValueError(f"Cannot expand size {cur_s} to {target}")
        return self._ctx.make_view(self, tuple(out_s), tuple(out_st), self.offset_bytes)

    def repeat_interleave(self, repeats: int, dim: Optional[int] = None, *, output_size=None) -> "TracerTensor":
        if not isinstance(repeats, int):
            raise NotImplementedError("repeat_interleave with variable repeat counts needs the repeat values")
        if repeats < 0:
            raise ValueError("repeat_interleave requires nonnegative repeats")
        source = self.reshape(-1) if dim is None or not self.ndim else self
        axis = 0 if dim is None else _dimension_index(dim, source.ndim)
        shape = list(source.shape)
        shape[axis] *= repeats
        if output_size is not None and output_size != shape[axis]:
            raise ValueError("repeat_interleave output_size differs from the repeated extent")
        ctx = self._ctx
        oid = len(ctx.ops) if math.prod(shape) else None
        out = ctx._new_tensor("repeat", tuple(shape), self.dtype, oid)
        if oid is not None:
            ctx.ops.append(_TracedOp(oid, "repeat_interleave", [source], [out],
                                     {"dim": axis, "repeats": repeats}))
        return out

    def _resolve_reshape_shape(self, raw_dims: Sequence[int]) -> Tuple[int, ...]:
        total = self.numel()
        dims = [int(x) for x in raw_dims]
        if -1 in dims:
            known = math.prod((x for x in dims if x != -1), start=1)
            if dims.count(-1)!=1 or known<=0:
                raise ValueError("Ambiguous reshape with an inferred dimension")
            dims[dims.index(-1)] = total // known
        if any(n<0 for n in dims) or math.prod(dims)!=total:
            raise ValueError(f"Cannot reshape {self.shape} to {tuple(raw_dims)}")
        return tuple(dims)

    def view(self, *shape: Union[int, Sequence[int]]) -> "TracerTensor":
        raw = list(shape[0]) if (len(shape) == 1 and isinstance(shape[0], (tuple, list))) else [int(x) for x in shape]
        new_shape = self._resolve_reshape_shape(raw)
        strides=_view_strides(self.shape,self.strides,new_shape)
        if strides is None:
            raise ValueError(f"view cannot combine discontiguous dimensions of {self.shape}; use reshape")
        return self._ctx.make_view(self,new_shape,strides,self.offset_bytes)

    def reshape(self, *shape: Union[int, Sequence[int]]) -> "TracerTensor":
        raw = list(shape[0]) if (len(shape) == 1 and isinstance(shape[0], (tuple, list))) else [int(x) for x in shape]
        new_shape = self._resolve_reshape_shape(raw)
        strides=_view_strides(self.shape,self.strides,new_shape)
        if strides is not None:
            return self._ctx.make_view(self,new_shape,strides,self.offset_bytes)
        return self.contiguous().view(*new_shape)

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> "TracerTensor":
        if self.ndim == 0:
            return self.reshape(1)
        s = start_dim % self.ndim
        e = end_dim % self.ndim
        merged = math.prod(self.shape[s : e + 1], start=1)
        return self.reshape(*(list(self.shape[:s]) + [merged] + list(self.shape[e + 1 :])))

    def contiguous(self) -> "TracerTensor":
        if self.is_contiguous():
            return self
        return self._ctx.record_pointwise("contiguous", [self], {}, out_dtype=self.dtype)

    def clone(self, *, memory_format=None) -> "TracerTensor":
        result = self._ctx.record_pointwise("clone", [self], {}, out_dtype=self.dtype)
        if memory_format is None or str(memory_format).endswith("preserve_format"):
            extent = 1
            for stride, size in sorted((st,n) for st,n in zip(self.strides,self.shape) if n>1):
                if stride != extent:
                    break
                extent *= size
            else:
                result.strides = self.strides
        elif not str(memory_format).endswith("contiguous_format"):
            raise NotImplementedError(f"Unsupported clone memory format: {memory_format}")
        return result

    def item(self):
        if self.numel() != 1:
            raise ValueError("Tensor.item() requires exactly one element")
        op_id = len(self._ctx.ops)
        payload = self._ctx._new_tensor("host_scalar", (), self.dtype, op_id)
        self._ctx.ops.append(_TracedOp(op_id, "device_copy", [self], [payload],
                                      {"sub_op":"item", "primitive":"d2h"}))
        return _HostScalar(payload)

    @property
    def device(self):
        return "cuda"

    def new_empty(self, size, *, dtype=None, device=None):
        return self._ctx._new_tensor("empty", tuple(size), parse_dtype(dtype) if dtype else self.dtype, None)

    def new_ones(self, size, *, dtype=None, device=None):
        return self.new_empty(size, dtype=dtype, device=device).fill_(1)

    def fill_(self, value):
        if isinstance(value, TracerTensor) and value.ndim:
            raise ValueError("fill_ expects a scalar value")
        ctx = self._ctx
        if self.numel() == 0:
            return self
        idx = len(ctx.ops)
        dest = copy(self)
        dest.producer_op_id = idx
        if self.root_name in ctx.root_tensors:
            ctx.root_tensors[self.root_name].role = "inout"
        reads = [value] if isinstance(value, TracerTensor) else []
        ctx.ops.append(_TracedOp(idx, "pointwise", reads, [dest], {
            "sub_op":"fill_", "writes_destination":True, "op_counts":{},
        }))
        return dest

    def zero_(self):
        return self.fill_(0)

    def copy_(self, src, non_blocking=False):
        """Preserve the destination tensor and model the transfer on its device stream."""
        if isinstance(src, TracerTensor):
            if _broadcast_shapes([src.shape, self.shape]) != self.shape:
                raise ValueError(f"Cannot broadcast {src.shape} into the copy destination {self.shape}")
            if (src.root_name, src.shape, src.strides, src.offset_bytes) == (
                    self.root_name, self.shape, self.strides, self.offset_bytes):
                return self
            direct = (src.dtype == self.dtype and src.shape == self.shape
                      and src.is_contiguous() and self.is_contiguous())
            inputs = [src]
            ops = {} if src.dtype == self.dtype else {"cvt": 1.0}
        elif isinstance(src, (bool, int, float)):
            direct, inputs, ops = False, [], {}
        else:
            raise TypeError("copy_ requires a tensor or a scalar source")
        if self.root_name in self._ctx.root_tensors:
            self._ctx.root_tensors[self.root_name].role = "inout"
        kind = "device_copy" if direct else "pointwise"
        self._ctx.ops.append(_TracedOp(len(self._ctx.ops), kind, inputs, [self],
                                       {"sub_op": "copy_", "op_counts": ops}))
        return self

    def __getitem__(self, item: Any) -> "TracerTensor":
        if isinstance(item, TracerTensor) and item.dtype == DType.BOOL:
            if item.shape != self.shape[:1]:
                raise NotImplementedError("Boolean row selection requires one mask value per row")
            # The number of live rows is data-dependent. Its capacity is used for
            # traffic estimates unless source and dest can fuse the predicate.
            return self._ctx.record_gather("masked_rows", self, item, dim=0)
        specs = item if isinstance(item, tuple) else (item,)
        expanded_specs: List[Any] = []
        ellipsis_used = False
        explicit_axes = sum(1 for s in specs if s is not None and s is not Ellipsis)
        for s in specs:
            if s is Ellipsis:
                if not ellipsis_used:
                    missing = max(0, self.ndim - explicit_axes)
                    expanded_specs.extend([slice(None)] * missing)
                    ellipsis_used = True
            else:
                expanded_specs.append(s)
        while len(expanded_specs) < self.ndim:
            expanded_specs.append(slice(None))

        src_idx = 0
        new_shape: List[int] = []
        new_strides: List[int] = []
        extra_elems = 0
        tensor_idx_arg: Optional[TracerTensor] = None
        tensor_idx_axis = 0

        for sp in expanded_specs:
            if sp is None:
                fill_st = (self.shape[src_idx] * self.strides[src_idx]) if src_idx < self.ndim else 1
                new_shape.append(1)
                new_strides.append(fill_st)
                continue
            if isinstance(sp, TracerTensor):
                tensor_idx_arg = sp
                tensor_idx_axis = src_idx
                src_idx += 1
                continue
            ext = self.shape[src_idx]
            st = self.strides[src_idx]
            if isinstance(sp, int):
                pos = sp if sp >= 0 else ext + sp
                extra_elems += max(0, pos) * st
            elif isinstance(sp, slice):
                start, stop, step = sp.indices(ext)
                cnt = max(0, (stop - start + (step - 1 if step > 0 else step + 1)) // step)
                extra_elems += start * st
                new_shape.append(cnt)
                new_strides.append(st * step)
            src_idx += 1

        if tensor_idx_arg is not None and tensor_idx_axis == 0:
            sliced = self if extra_elems == 0 and len(new_shape) == self.ndim - 1 else self
            return self._ctx.record_gather("index_select", sliced, tensor_idx_arg, dim=0)

        elem_b = max(1, int(round(self.dtype.bytes_exact)))
        return self._ctx.make_view(
            self,
            tuple(new_shape),
            tuple(new_strides),
            self.offset_bytes + extra_elems * elem_b,
        )

    def chunk(self, chunks: int, dim: int = 0) -> Tuple["TracerTensor", ...]:
        if not isinstance(chunks, int) or chunks <= 0:
            raise ValueError("chunk requires a positive integer chunk count")
        if not self.ndim:
            raise ValueError("chunk requires a tensor with at least one dimension")
        d = _dimension_index(dim, self.ndim)
        ext = self.shape[d]
        if not ext:
            return tuple(self._ctx.make_view(self, self.shape, self.strides, self.offset_bytes) for _ in range(chunks))
        step = math.ceil(ext / chunks)
        out: List[TracerTensor] = []
        for start in range(0, ext, step):
            stop = min(ext, start + step)
            sl = [slice(None)] * self.ndim
            sl[d] = slice(start, stop)
            out.append(self[tuple(sl)])
        return tuple(out)

    def split(self, split_size_or_sections: Union[int, Sequence[int]], dim: int = 0) -> Tuple["TracerTensor", ...]:
        d = dim % max(1, self.ndim)
        ext = self.shape[d]
        if isinstance(split_size_or_sections, int):
            sizes = []
            rem = ext
            while rem > 0:
                cur = min(rem, int(split_size_or_sections))
                sizes.append(cur)
                rem -= cur
        else:
            sizes = [int(x) for x in split_size_or_sections]
        out: List[TracerTensor] = []
        pos = 0
        for sz in sizes:
            sl = [slice(None)] * self.ndim
            sl[d] = slice(pos, pos + sz)
            out.append(self[tuple(sl)])
            pos += sz
        return tuple(out)

    def to(self, dtype: Any = None, **kwargs: Any) -> "TracerTensor":
        target_raw = kwargs.get("dtype", dtype)
        if target_raw is None:
            return self
        try:
            dt = parse_dtype(target_raw)
        except ValueError:
            return self
        if dt == self.dtype:
            return self
        return self._ctx.record_pointwise("cast", [self], {"cvt": 1.0}, out_dtype=dt)

    def float(self) -> "TracerTensor":
        return self.to(DType.FP32)

    def half(self) -> "TracerTensor":
        return self.to(DType.FP16)

    def bfloat16(self) -> "TracerTensor":
        return self.to(DType.BF16)

    def int(self) -> "TracerTensor":
        return self.to(DType.INT32)

    def long(self) -> "TracerTensor":
        return self.to(DType.INT64)

    # 算术与逐元素操作
    def __add__(self, other: Any) -> "TracerTensor":
        return self._ctx.binary_pointwise("add", self, other)

    def __radd__(self, other: Any) -> "TracerTensor":
        return self._ctx.binary_pointwise("add", other, self)

    def __sub__(self, other: Any) -> "TracerTensor":
        return self._ctx.binary_pointwise("sub", self, other)

    def __rsub__(self, other: Any) -> "TracerTensor":
        return self._ctx.binary_pointwise("sub", other, self)

    def __mul__(self, other: Any) -> "TracerTensor":
        return self._ctx.binary_pointwise("mul", self, other)

    def __rmul__(self, other: Any) -> "TracerTensor":
        return self._ctx.binary_pointwise("mul", other, self)

    def __truediv__(self, other: Any) -> "TracerTensor":
        return self._ctx.binary_pointwise("div", self, other)

    def __rtruediv__(self, other: Any) -> "TracerTensor":
        return self._ctx.binary_pointwise("div", other, self)

    def __neg__(self) -> "TracerTensor":
        unit = "valu_f32" if self.dtype.is_floating else "ialu_u32"
        return self._ctx.record_pointwise("neg", [self], {unit: 1.0})

    def __pow__(self, exponent: Any) -> "TracerTensor":
        return self.pow(exponent)

    def pow(self, exponent: Any) -> "TracerTensor":
        if isinstance(exponent, (int, float)) and float(exponent) == 2.0:
            return self._ctx.record_pointwise("pow2", [self], {"vfma_f32": 1.0})
        return self._ctx.record_pointwise("pow", [self], {"sfu_exp2": 2.0, "valu_f32": 2.0})

    def __matmul__(self, other: "TracerTensor") -> "TracerTensor":
        return self._ctx.record_matmul(self, other)

    def matmul(self, other: "TracerTensor") -> "TracerTensor":
        return self._ctx.record_matmul(self, other)

    def bmm(self, other: "TracerTensor") -> "TracerTensor":
        if self.ndim != 3 or other.ndim != 3 or self.shape[0] != other.shape[0]:
            raise ValueError("torch.bmm requires rank-3 inputs with equal batch sizes")
        return self._ctx.record_matmul(self, other)

    def mm(self, other: "TracerTensor") -> "TracerTensor":
        if self.ndim != 2 or other.ndim != 2:
            raise ValueError("torch.mm requires two matrices")
        return self._ctx.record_matmul(self, other)

    def exp(self) -> "TracerTensor":
        return self._ctx.record_pointwise("exp", [self], {"sfu_exp2": 1.0, "valu_f32": 1.0})

    def log(self) -> "TracerTensor":
        return self._ctx.record_pointwise("log", [self], {"sfu_exp2": 1.0, "valu_f32": 2.0})

    def sqrt(self) -> "TracerTensor":
        return self._ctx.record_pointwise("sqrt", [self], {"sfu_rsqrt": 1.0, "valu_f32": 1.0})

    def rsqrt(self) -> "TracerTensor":
        return self._ctx.record_pointwise("rsqrt", [self], {"sfu_rsqrt": 1.0})

    def sin(self) -> "TracerTensor":
        return self._ctx.record_pointwise("sin", [self], {"sfu_trig": 1.0})

    def cos(self) -> "TracerTensor":
        return self._ctx.record_pointwise("cos", [self], {"sfu_trig": 1.0})

    def tanh(self) -> "TracerTensor":
        return self._ctx.record_pointwise("tanh", [self], {"sfu_tanh": 1.0})

    def sigmoid(self) -> "TracerTensor":
        return self._ctx.record_pointwise("sigmoid", [self], {"sfu_exp2": 1.0, "sfu_rcp": 1.0, "valu_f32": 2.0},
                                          out_dtype=self.dtype if self.dtype.is_floating else DType.FP32,
                                          native_pointwise_loop=self.dtype.is_floating)

    def relu(self) -> "TracerTensor":
        return self._ctx.record_pointwise("relu", [self], {"valu_f32": 1.0})

    def abs(self) -> "TracerTensor":
        return self._ctx.record_pointwise("abs", [self], {"valu_f32": 1.0})

    def clamp(self, min_val: Any = None, max_val: Any = None) -> "TracerTensor":
        del min_val, max_val
        return self._ctx.record_pointwise("clamp", [self], {"valu_f32": 2.0})

    def sum(self, dim: Optional[Union[int, Sequence[int]]] = None, keepdim: bool = False, dtype: Any = None) -> "TracerTensor":
        out_dt = parse_dtype(dtype) if dtype is not None else (self.dtype if self.dtype.is_floating else DType.INT64)
        return self._ctx.record_reduction("sum", self, dim=dim, keepdim=keepdim, out_dtype=out_dt)

    def cumsum(self, dim: int, *, dtype: Any = None) -> "TracerTensor":
        if type(dim) is not int:
            raise TypeError("cumsum dim must be an integer")
        axis = _dimension_index(dim, self.ndim)
        out_dtype = parse_dtype(dtype) if dtype is not None else (self.dtype if self.dtype.is_floating else DType.INT64)
        if out_dtype == DType.BOOL:
            raise NotImplementedError("cumsum with boolean accumulation is unsupported")
        oid = len(self._ctx.ops)
        out = self._ctx._new_tensor("cumsum", self.shape, out_dtype, oid)
        attrs = {"dim": axis, "shape": list(self.shape), "input_strides": list(self.strides),
                 "output_strides": list(out.strides), "input_dtype": self.dtype.value, "output_dtype": out_dtype.value}
        self._ctx.ops.append(_TracedOp(oid, "cumsum", [self], [out], attrs))
        return out

    def mean(self, dim: Optional[Union[int, Sequence[int]]] = None, keepdim: bool = False, dtype: Any = None) -> "TracerTensor":
        out_dt = parse_dtype(dtype) if dtype is not None else self.dtype
        if not out_dt.is_floating:
            raise ValueError("torch.mean requires a floating input or a floating dtype")
        return self._ctx.record_reduction("mean", self, dim=dim, keepdim=keepdim, out_dtype=out_dt)

    def amax(self, dim: Optional[Union[int, Sequence[int]]] = None, keepdim: bool = False) -> "TracerTensor":
        return self._ctx.record_reduction("amax", self, dim=dim, keepdim=keepdim, out_dtype=self.dtype)

    def __lt__(self, other: Any) -> "TracerTensor":
        return self._ctx.binary_compare("lt", self, other)

    def __le__(self, other: Any) -> "TracerTensor":
        return self._ctx.binary_compare("le", self, other)

    def __gt__(self, other: Any) -> "TracerTensor":
        return self._ctx.binary_compare("gt", self, other)

    def __ge__(self, other: Any) -> "TracerTensor":
        return self._ctx.binary_compare("ge", self, other)

    def eq(self, other: Any) -> "TracerTensor":
        return self._ctx.binary_compare("eq", self, other)

    def ne(self, other: Any) -> "TracerTensor":
        return self._ctx.binary_compare("ne", self, other)

    __eq__ = eq
    __ne__ = ne

    def __bool__(self):
        raise ValueError("无法从张量签名确定张量值控制的分支")

    def masked_fill(self, mask: "TracerTensor", value: Any) -> "TracerTensor":
        del value
        t_ins = [x for x in (mask, self) if isinstance(x, TracerTensor)]
        return self._ctx.record_pointwise("masked_fill", t_ins, {"ialu_u32": 2.0}, out_dtype=self.dtype)

    def masked_fill_(self, mask: "TracerTensor", value: Any) -> "TracerTensor":
        return self.masked_fill(mask, value)

    def tril(self, diagonal: int = 0) -> "TracerTensor":
        del diagonal
        return self._ctx.record_pointwise("tril", [self], {"ialu_u32": 2.0}, out_dtype=self.dtype)

    def triu(self, diagonal: int = 0) -> "TracerTensor":
        del diagonal
        return self._ctx.record_pointwise("triu", [self], {"ialu_u32": 2.0}, out_dtype=self.dtype)

    def max(self, dim: Optional[int] = None, keepdim: bool = False) -> Any:
        res = self._ctx.record_reduction("amax", self, dim=dim, keepdim=keepdim, out_dtype=self.dtype)
        if dim is None:
            return res
        idx = self._ctx.record_reduction("argmax", self, dim=dim, keepdim=keepdim, out_dtype=DType.INT64)
        return _TorchMaxReturn(res, idx)

    def argmax(self, dim: Optional[int] = None, keepdim: bool = False) -> "TracerTensor":
        return self._ctx.record_reduction("argmax", self, dim=dim, keepdim=keepdim, out_dtype=DType.INT64)

    def topk(self, k, dim=None, largest=True, sorted=True):
        if not isinstance(k, int) or isinstance(k, bool):
            raise TypeError("topk k must be an integer")
        dim = _dimension_index(-1 if dim is None else dim, self.ndim)
        width = self.shape[dim] if self.ndim else 1
        if not 0 <= k <= width:
            raise ValueError("selected index k out of range")
        if self.dtype == DType.BOOL:
            raise NotImplementedError("torch.topk does not support a boolean input")
        if not isinstance(largest, bool) or not isinstance(sorted, bool):
            raise TypeError("topk largest and sorted must be booleans")
        shape = (*self.shape[:dim], k, *self.shape[dim+1:]) if self.ndim else ()
        ctx = self._ctx
        oid = len(ctx.ops)
        values = ctx._new_tensor("topk_values", shape, self.dtype, oid)
        indices = ctx._new_tensor("topk_indices", shape, DType.INT64, oid)
        ctx.ops.append(_TracedOp(oid, "topk", [self], [values, indices], {
            "dim": dim, "k": k, "largest": largest, "sorted": sorted,
            "input_shape": self.shape, "input_strides": self.strides, "input_dtype": self.dtype.value,
            "input_alignment_bytes": self.alignment_bytes,
            "equal_key_indices": "unspecified", "candidate_tie_break": "smaller_original_index",
            "nan_order": "above_all_numbers" if self.dtype.is_floating else None,
        }))
        return _TorchTopKReturn(values, indices)

    def softmax(self, dim: int = -1, dtype: Any = None) -> "TracerTensor":
        out_dt = parse_dtype(dtype) if dtype is not None else self.dtype
        return self._ctx.record_softmax(self, dim=dim, out_dtype=out_dt)

    def index_copy_(self, dim: int, index: "TracerTensor", source: "TracerTensor") -> "TracerTensor":
        """Overwrite indexed slices in the original storage, including through a view."""
        axis = _dimension_index(dim, self.ndim)
        if index.dtype != DType.INT64 or index.ndim > 1:
            raise ValueError("index_copy_ requires a scalar or vector of int64 indices")
        return self._indexed_write(axis, index, source, "index_copy_")

    def __setitem__(self, index, source):
        if (not isinstance(index, TracerTensor) or index.ndim != 1
                or index.dtype not in (DType.INT32, DType.INT64) or not isinstance(source, TracerTensor)):
            raise NotImplementedError("Indexed assignment requires a vector of integer row addresses and tensor source")
        shape = (index.numel(), *self.shape[1:])
        # Tensor assignment drops extra leading singleton axes, then broadcasts
        # to the indexed slice. index_copy_ has its own stricter shape contract.
        while source.ndim > len(shape) and source.shape[0] == 1:
            source = source.squeeze(0)
        if source.shape != shape:
            if source.ndim > len(shape):
                raise ValueError(f"Cannot broadcast source {source.shape} to indexed rows {shape}")
            source = source.expand(shape)
        self._indexed_write(0, index, source, "indexed_assignment")

    def _indexed_write(self, axis, index, source, name):
        extents = list(self.shape)
        extents[axis] = index.numel()
        if source.shape != tuple(extents) or source.dtype != self.dtype:
            raise ValueError("Indexed source slices must match the destination shape and dtype")
        context = self._ctx
        if self.root_name in context.root_tensors:
            context.root_tensors[self.root_name].role = "inout"
        op_id = len(context.ops)
        context.ops.append(_TracedOp(op_id, "index_copy", [self, index, source], [self],
                                     {"sub_op": name, "dim": axis}))
        return self

    def index_add_(self, dim: int, index: "TracerTensor", source: "TracerTensor", *, alpha: float = 1.0) -> "TracerTensor":
        del alpha
        out = self._ctx.record_atomic_scatter("index_add", self, dim, index, source)
        self.name = out.name
        self.producer_op_id = out.producer_op_id
        return out

    def index_add(self, dim: int, index: "TracerTensor", source: "TracerTensor", *, alpha: float = 1.0) -> "TracerTensor":
        del alpha
        return self._ctx.record_atomic_scatter("index_add", self, dim, index, source)

    def scatter_add_(self, dim: int, index: "TracerTensor", src: "TracerTensor") -> "TracerTensor":
        out = self._ctx.record_atomic_scatter("scatter_add", self, dim, index, src)
        self.name = out.name
        self.producer_op_id = out.producer_op_id
        return out

    def scatter_add(self, dim: int, index: "TracerTensor", src: "TracerTensor") -> "TracerTensor":
        return self._ctx.record_atomic_scatter("scatter_add", self, dim, index, src)

    @classmethod
    def __torch_function__(
        cls,
        func: Callable[..., Any],
        types_tuple: Tuple[type, ...],
        args: Tuple[Any, ...] = (),
        kwargs: Optional[Dict[str, Any]] = None,
    ) -> Any:
        del types_tuple
        kw = kwargs or {}
        fn_name = getattr(func, "__name__", "")
        assert _TORCH_OP_DISPATCHER is not None, 'symbolic_runtime not initialized'
        return _TORCH_OP_DISPATCHER(fn_name, *args, **kw)


def _broadcast_shapes(shapes: Sequence[Tuple[int, ...]]) -> Tuple[int, ...]:
    max_r = max((len(s) for s in shapes), default=0)
    out: List[int] = []
    for offset in range(1, max_r + 1):
        dims = {int(s[-offset]) for s in shapes if len(s) >= offset and int(s[-offset]) != 1}
        if len(dims) > 1:
            raise ValueError(f"Incompatible broadcast shapes: {shapes}")
        out.append(next(iter(dims), 1))
    return tuple(reversed(out))
