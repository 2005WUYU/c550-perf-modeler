"""90 算子 P-HTDG 保真度、双口径预测不变量、模块化物理子系统与 C550 真机执行闭包全覆盖测试套件。"""

import glob
import math
import os
import random
import unittest
from typing import Any, List, Optional, Sequence, Tuple, Union

from perf_modeler.c550_harness.distributed_benchmark_runner import (
    _build_skewed_indices,
    _execute_reference_on_c550_gpu,
    build_reference_closure,
    merge_shard_reports,
    run_benchmark_harness,
)
from perf_modeler.calibration import build_c550_calibrated_profile
from perf_modeler.catalog import (
    generate_operator_configs,
    list_catalog_operators,
)
from perf_modeler.core import (
    PerfModelingPlatform,
    check_constraints_and_occupancy,
    count_swizzled_unique_2d,
    estimate_comm_ideal_lb_us,
    estimate_comm_stage_us,
    evaluate_atomic_duration_us,
    lookup_comp_comm_stretch,
)
from perf_modeler.schemas import (
    DType,
    DynamicStats,
    ReductionPolicy,
    StageKind,
    StageNode,
    StrategyPoint,
)


def _broadcast_shapes(s1: Tuple[int, ...], s2: Tuple[int, ...]) -> Tuple[int, ...]:
    r1 = list(reversed(s1))
    r2 = list(reversed(s2))
    out = []
    for i in range(max(len(r1), len(r2))):
        d1 = r1[i] if i < len(r1) else 1
        d2 = r2[i] if i < len(r2) else 1
        if d1 != d2 and d1 != 1 and d2 != 1:
            raise AssertionError(f"Broadcast shape mismatch: {s1} vs {s2}")
        out.append(max(d1, d2))
    return tuple(reversed(out))


class _MockDType:
    def __init__(self, name: str, is_floating_point: bool) -> None:
        self.name = name
        self.is_floating_point = is_floating_point

    def __repr__(self) -> str:
        return f"mock.{self.name}"


class _MockTensor:
    """带严格张量维度、广播、矩阵内积、卷积通道与索引边界校验的轻量级 MockTensor。"""

    def __init__(
        self,
        shape: Sequence[int],
        dtype: _MockDType,
        backend: "ShapeValidatingMockTorch",
        int_data: Optional[List[int]] = None,
    ) -> None:
        self.shape: Tuple[int, ...] = tuple(max(1, int(d)) for d in shape)
        self.dtype = dtype
        self._b = backend
        self._int_data = int_data

    def numel(self) -> int:
        return math.prod(self.shape, start=1)

    def _bin(self, other: Union["_MockTensor", int, float], op_name: str, force_bool: bool = False) -> "_MockTensor":
        self._b.op_log.append(op_name)
        dt = self._b.bool if force_bool else self.dtype
        if isinstance(other, _MockTensor):
            return _MockTensor(_broadcast_shapes(self.shape, other.shape), dt, self._b)
        return _MockTensor(self.shape, dt, self._b)

    def __add__(self, other: Any) -> "_MockTensor":
        return self._bin(other, "add")

    def __radd__(self, other: Any) -> "_MockTensor":
        return self._bin(other, "add")

    def __sub__(self, other: Any) -> "_MockTensor":
        return self._bin(other, "sub")

    def __rsub__(self, other: Any) -> "_MockTensor":
        return self._bin(other, "sub")

    def __mul__(self, other: Any) -> "_MockTensor":
        return self._bin(other, "mul")

    def __rmul__(self, other: Any) -> "_MockTensor":
        return self._bin(other, "mul")

    def __truediv__(self, other: Any) -> "_MockTensor":
        return self._bin(other, "div")

    def __and__(self, other: Any) -> "_MockTensor":
        return self._bin(other, "bit_and")

    def __xor__(self, other: Any) -> "_MockTensor":
        return self._bin(other, "bit_xor")

    def __rshift__(self, other: Any) -> "_MockTensor":
        return self._bin(other, "rshift")

    def __mod__(self, other: Any) -> "_MockTensor":
        return self._bin(other, "mod")

    def __ge__(self, other: Any) -> "_MockTensor":
        return self._bin(other, "ge", force_bool=True)

    def __lt__(self, other: Any) -> "_MockTensor":
        return self._bin(other, "lt", force_bool=True)

    def __le__(self, other: Any) -> "_MockTensor":
        return self._bin(other, "le", force_bool=True)

    def __getitem__(self, idx: Any) -> "_MockTensor":
        self._b.op_log.append("getitem")
        if not isinstance(idx, tuple):
            idx = (idx,)
        cur = list(self.shape)
        out_dims: List[int] = []
        pos = 0
        tensor_indexed_len: Optional[int] = None
        for item in idx:
            if item is Ellipsis:
                rem_explicit = sum(1 for x in idx if x is not Ellipsis)
                skip = len(cur) - rem_explicit
                out_dims.extend(cur[pos : pos + skip])
                pos += skip
            elif isinstance(item, int):
                pos += 1
            elif isinstance(item, slice):
                d = cur[pos]
                start, stop, step = item.indices(d)
                out_dims.append(max(1, (stop - start + (step - 1)) // step))
                pos += 1
            elif isinstance(item, _MockTensor):
                if tensor_indexed_len is None:
                    tensor_indexed_len = item.shape[-1]
                    out_dims.append(tensor_indexed_len)
                pos += 1
        out_dims.extend(cur[pos:])
        return _MockTensor(tuple(out_dims), self.dtype, self._b)

    def __setitem__(self, idx: Any, val: Any) -> None:
        self._b.op_log.append("setitem")

    def to(self, dtype: _MockDType) -> "_MockTensor":
        self._b.op_log.append(f"cast_{dtype.name}")
        return _MockTensor(self.shape, dtype, self._b, self._int_data)

    def contiguous(self, memory_format: Any = None) -> "_MockTensor":
        return self

    def zero_(self) -> "_MockTensor":
        self._b.op_log.append("zero_")
        return self

    def add_(self, val: Any, alpha: float = 1.0) -> "_MockTensor":
        self._b.op_log.append("add_")
        return self

    def mul_(self, val: Any) -> "_MockTensor":
        self._b.op_log.append("mul_")
        return self

    def sqrt(self) -> "_MockTensor":
        return _MockTensor(self.shape, self.dtype, self._b)

    def addcmul_(self, t1: "_MockTensor", t2: "_MockTensor", value: float = 1.0) -> "_MockTensor":
        assert self.shape == t1.shape == t2.shape
        self._b.op_log.append("addcmul_")
        return self

    def addcdiv_(self, t1: "_MockTensor", t2: "_MockTensor", value: float = 1.0) -> "_MockTensor":
        assert self.shape == t1.shape == t2.shape
        self._b.op_log.append("addcdiv_")
        return self

    def abs(self) -> "_MockTensor":
        return _MockTensor(self.shape, self.dtype, self._b)

    def pow(self, exp: float) -> "_MockTensor":
        return _MockTensor(self.shape, self.dtype, self._b)

    def round(self) -> "_MockTensor":
        return _MockTensor(self.shape, self.dtype, self._b)

    def clamp(self, min: Optional[float] = None, max: Optional[float] = None) -> "_MockTensor":
        return _MockTensor(self.shape, self.dtype, self._b)

    def remainder(self, mod: int) -> "_MockTensor":
        self._b.op_log.append("remainder")
        return _MockTensor(self.shape, self.dtype, self._b)

    def _reduce_dim(self, dim: int, keepdim: bool) -> "_MockTensor":
        nd = len(self.shape)
        d = dim if dim >= 0 else nd + dim
        assert 0 <= d < nd, f"Invalid reduction dim {dim} for {self.shape}"
        out = list(self.shape)
        if keepdim:
            out[d] = 1
        else:
            out.pop(d)
        return _MockTensor(tuple(out) if out else (1,), self.dtype, self._b)

    def mean(self, dim: int = -1, keepdim: bool = False) -> "_MockTensor":
        self._b.op_log.append("mean")
        return self._reduce_dim(dim, keepdim)

    def sum(self, dim: int = -1, keepdim: bool = False) -> "_MockTensor":
        self._b.op_log.append("sum")
        return self._reduce_dim(dim, keepdim)

    def amax(self, dim: int = -1, keepdim: bool = False) -> "_MockTensor":
        self._b.op_log.append("amax")
        return self._reduce_dim(dim, keepdim)

    def unsqueeze(self, dim: int) -> "_MockTensor":
        nd = len(self.shape) + 1
        d = dim if dim >= 0 else nd + dim
        out = list(self.shape)
        out.insert(d, 1)
        return _MockTensor(tuple(out), self.dtype, self._b)

    def squeeze(self, dim: int = -1) -> "_MockTensor":
        nd = len(self.shape)
        d = dim if dim >= 0 else nd + dim
        out = list(self.shape)
        if 0 <= d < nd and out[d] == 1 and len(out) > 1:
            out.pop(d)
        return _MockTensor(tuple(out), self.dtype, self._b)

    def reshape(self, *new_shape: int) -> "_MockTensor":
        if len(new_shape) == 1 and isinstance(new_shape[0], (tuple, list)):
            new_shape = tuple(new_shape[0])
        neg_idx = -1
        known_prod = 1
        resolved = list(new_shape)
        for i, v in enumerate(resolved):
            if v == -1:
                neg_idx = i
            else:
                known_prod *= v
        total = self.numel()
        if neg_idx >= 0:
            assert total % known_prod == 0, f"Cannot reshape {self.shape} into {new_shape}"
            resolved[neg_idx] = total // known_prod
        assert math.prod(resolved, start=1) == total, f"Reshape numel mismatch: {self.shape} vs {resolved}"
        return _MockTensor(tuple(resolved), self.dtype, self._b, self._int_data)

    def reshape_as(self, other: "_MockTensor") -> "_MockTensor":
        return self.reshape(*other.shape)

    def transpose(self, d0: int, d1: int) -> "_MockTensor":
        nd = len(self.shape)
        a = d0 if d0 >= 0 else nd + d0
        b = d1 if d1 >= 0 else nd + d1
        out = list(self.shape)
        out[a], out[b] = out[b], out[a]
        return _MockTensor(tuple(out), self.dtype, self._b)

    def flip(self, dim: int) -> "_MockTensor":
        return _MockTensor(self.shape, self.dtype, self._b)

    def chunk(self, chunks: int, dim: int = -1) -> List["_MockTensor"]:
        nd = len(self.shape)
        d = dim if dim >= 0 else nd + dim
        assert self.shape[d] % chunks == 0, f"Cannot chunk dim {d} of {self.shape} into {chunks}"
        sub = list(self.shape)
        sub[d] //= chunks
        return [_MockTensor(tuple(sub), self.dtype, self._b) for _ in range(chunks)]

    def expand(self, *sizes: int) -> "_MockTensor":
        assert len(sizes) == len(self.shape)
        for cur, tgt in zip(self.shape, sizes):
            assert cur == tgt or cur == 1, f"Invalid expand {self.shape} -> {sizes}"
        return _MockTensor(tuple(sizes), self.dtype, self._b)

    def repeat_interleave(self, repeats: int, dim: int) -> "_MockTensor":
        nd = len(self.shape)
        d = dim if dim >= 0 else nd + dim
        out = list(self.shape)
        out[d] *= repeats
        return _MockTensor(tuple(out), self.dtype, self._b)

    def index_select(self, dim: int, index: "_MockTensor") -> "_MockTensor":
        self._b.op_log.append("index_select")
        assert len(index.shape) == 1, f"index_select expects 1D index, got {index.shape}"
        out = list(self.shape)
        out[dim] = index.shape[0]
        new_data: Optional[List[int]] = None
        if self._int_data is not None and index._int_data is not None and len(self.shape) == 1:
            new_data = [self._int_data[i] for i in index._int_data]
        return _MockTensor(tuple(out), self.dtype, self._b, new_data)

    def index_add_(self, dim: int, index: "_MockTensor", source: "_MockTensor") -> "_MockTensor":
        self._b.op_log.append("index_add_")
        assert len(index.shape) == 1
        assert source.shape[dim] == index.shape[0], f"index_add_ len mismatch: {source.shape} vs {index.shape}"
        assert source.shape[1:] == self.shape[1:], f"index_add_ row shape mismatch: {source.shape} vs {self.shape}"
        return self

    def index_copy_(self, dim: int, index: "_MockTensor", source: "_MockTensor") -> "_MockTensor":
        self._b.op_log.append("index_copy_")
        assert len(index.shape) == 1
        assert source.shape[dim] == index.shape[0]
        assert source.shape[1:] == self.shape[1:]
        return self

    def scatter_add_(self, dim: int, index: "_MockTensor", src: "_MockTensor") -> "_MockTensor":
        self._b.op_log.append("scatter_add_")
        assert index.shape == src.shape
        return self

    def gather(self, dim: int, index: "_MockTensor") -> "_MockTensor":
        self._b.op_log.append("gather")
        return _MockTensor(index.shape, self.dtype, self._b)


class _MockFunctional:
    def __init__(self, backend: "ShapeValidatingMockTorch") -> None:
        self._b = backend

    def silu(self, x: _MockTensor) -> _MockTensor:
        self._b.op_log.append("F.silu")
        return _MockTensor(x.shape, x.dtype, self._b)

    def relu(self, x: _MockTensor) -> _MockTensor:
        self._b.op_log.append("F.relu")
        return _MockTensor(x.shape, x.dtype, self._b)

    def gelu(self, x: _MockTensor, approximate: str = "none") -> _MockTensor:
        self._b.op_log.append("F.gelu")
        return _MockTensor(x.shape, x.dtype, self._b)

    def log_softmax(self, x: _MockTensor, dim: int = -1) -> _MockTensor:
        self._b.op_log.append("F.log_softmax")
        return _MockTensor(x.shape, x.dtype, self._b)

    def layer_norm(
        self,
        x: _MockTensor,
        normalized_shape: Tuple[int, ...],
        weight: Optional[_MockTensor] = None,
        bias: Optional[_MockTensor] = None,
    ) -> _MockTensor:
        self._b.op_log.append("F.layer_norm")
        assert x.shape[-len(normalized_shape) :] == tuple(normalized_shape)
        return _MockTensor(x.shape, x.dtype, self._b)

    def group_norm(
        self,
        x: _MockTensor,
        num_groups: int,
        weight: Optional[_MockTensor] = None,
        bias: Optional[_MockTensor] = None,
    ) -> _MockTensor:
        self._b.op_log.append("F.group_norm")
        assert len(x.shape) >= 3 and x.shape[1] % num_groups == 0, f"Invalid group_norm: {x.shape}, G={num_groups}"
        return _MockTensor(x.shape, x.dtype, self._b)

    def scaled_dot_product_attention(
        self,
        q: _MockTensor,
        k: _MockTensor,
        v: _MockTensor,
        attn_mask: Optional[_MockTensor] = None,
        is_causal: bool = False,
    ) -> _MockTensor:
        self._b.op_log.append("F.sdpa")
        assert len(q.shape) == 4 == len(k.shape) == len(v.shape)
        assert q.shape[0] == k.shape[0] and q.shape[1] == k.shape[1], f"SDPA head mismatch: {q.shape} vs {k.shape}"
        assert q.shape[3] == k.shape[3] and k.shape[2] == v.shape[2], f"SDPA dim mismatch: {q.shape}, {k.shape}, {v.shape}"
        return _MockTensor((q.shape[0], q.shape[1], q.shape[2], v.shape[3]), q.dtype, self._b)

    def conv2d(
        self,
        x: _MockTensor,
        w: _MockTensor,
        bias: Optional[_MockTensor] = None,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
    ) -> _MockTensor:
        self._b.op_log.append("F.conv2d")
        assert len(x.shape) == 4 == len(w.shape)
        assert x.shape[1] == w.shape[1] * groups, f"Conv2d channel mismatch: x={x.shape}, w={w.shape}, g={groups}"
        h_o = (x.shape[2] + 2 * padding - w.shape[2]) // stride + 1
        w_o = (x.shape[3] + 2 * padding - w.shape[3]) // stride + 1
        return _MockTensor((x.shape[0], w.shape[0], max(1, h_o), max(1, w_o)), x.dtype, self._b)

    def conv3d(
        self,
        x: _MockTensor,
        w: _MockTensor,
        bias: Optional[_MockTensor] = None,
        stride: int = 1,
        padding: int = 0,
    ) -> _MockTensor:
        self._b.op_log.append("F.conv3d")
        assert len(x.shape) == 5 == len(w.shape)
        assert x.shape[1] == w.shape[1], f"Conv3d channel mismatch: x={x.shape}, w={w.shape}"
        d_o = (x.shape[2] + 2 * padding - w.shape[2]) // stride + 1
        h_o = (x.shape[3] + 2 * padding - w.shape[3]) // stride + 1
        w_o = (x.shape[4] + 2 * padding - w.shape[4]) // stride + 1
        return _MockTensor((x.shape[0], w.shape[0], max(1, d_o), max(1, h_o), max(1, w_o)), x.dtype, self._b)

    def interpolate(
        self,
        x: _MockTensor,
        size: Optional[Tuple[int, ...]] = None,
        scale_factor: Optional[Tuple[int, ...]] = None,
        mode: str = "nearest",
        align_corners: Optional[bool] = None,
    ) -> _MockTensor:
        self._b.op_log.append(f"F.interpolate_{mode}")
        if size is not None:
            return _MockTensor(x.shape[:2] + tuple(size), x.dtype, self._b)
        assert scale_factor is not None
        scaled = tuple(d * s for d, s in zip(x.shape[2:], scale_factor))
        return _MockTensor(x.shape[:2] + scaled, x.dtype, self._b)

    def avg_pool2d(self, x: _MockTensor, kernel_size: int = 2, stride: int = 2) -> _MockTensor:
        self._b.op_log.append("F.avg_pool2d")
        assert len(x.shape) == 4
        return _MockTensor((x.shape[0], x.shape[1], max(1, x.shape[2] // stride), max(1, x.shape[3] // stride)), x.dtype, self._b)

    def pixel_shuffle(self, x: _MockTensor, upscale_factor: int) -> _MockTensor:
        self._b.op_log.append("F.pixel_shuffle")
        r2 = upscale_factor * upscale_factor
        assert len(x.shape) == 4 and x.shape[1] % r2 == 0
        return _MockTensor((x.shape[0], x.shape[1] // r2, x.shape[2] * upscale_factor, x.shape[3] * upscale_factor), x.dtype, self._b)

    def pad(self, x: _MockTensor, pad_spec: Tuple[int, int]) -> _MockTensor:
        out = list(x.shape)
        out[-1] += pad_spec[0] + pad_spec[1]
        return _MockTensor(tuple(out), x.dtype, self._b)

    def cosine_similarity(self, x1: _MockTensor, x2: _MockTensor, dim: int = -1) -> _MockTensor:
        self._b.op_log.append("F.cosine_similarity")
        assert x1.shape == x2.shape
        return x1._reduce_dim(dim, keepdim=False)

    def binary_cross_entropy_with_logits(
        self, x: _MockTensor, y: _MockTensor, reduction: str = "none"
    ) -> _MockTensor:
        self._b.op_log.append("F.bce_with_logits")
        assert x.shape == y.shape
        return _MockTensor(x.shape, x.dtype, self._b)

    def grid_sample(
        self,
        vol: _MockTensor,
        grid: _MockTensor,
        mode: str = "bilinear",
        padding_mode: str = "zeros",
        align_corners: bool = False,
    ) -> _MockTensor:
        self._b.op_log.append("F.grid_sample")
        assert len(vol.shape) in {4, 5} and len(grid.shape) == len(vol.shape)
        assert vol.shape[0] == grid.shape[0] and grid.shape[-1] == len(vol.shape) - 2
        return _MockTensor((vol.shape[0], vol.shape[1]) + grid.shape[1:-1], vol.dtype, self._b)


class _MockGroup:
    def __init__(self, ranks: Sequence[int]) -> None:
        self.ranks = tuple(ranks)


class _MockDist:
    def __init__(
        self,
        backend: "ShapeValidatingMockTorch",
        enabled: bool = True,
        world_size: int = 8,
        rank: int = 0,
    ) -> None:
        self._b = backend
        self._enabled = enabled
        self._ws = world_size
        self._rank = rank
        self.isend = "isend"
        self.irecv = "irecv"

    def is_available(self) -> bool:
        return True

    def is_initialized(self) -> bool:
        return self._enabled

    def init_process_group(self, backend: str = "nccl") -> None:
        self._enabled = True
        self._b.op_log.append(f"dist.init_pg_{backend}")

    def destroy_process_group(self) -> None:
        self._enabled = False
        self._b.op_log.append("dist.destroy_pg")

    def barrier(self) -> None:
        self._b.op_log.append("dist.barrier")

    def new_group(self, ranks: Sequence[int]) -> _MockGroup:
        self._b.op_log.append(f"dist.new_group_{len(ranks)}")
        return _MockGroup(ranks)

    def get_world_size(self) -> int:
        return self._ws

    def get_rank(self) -> int:
        return self._rank

    def _grp_ws(self, group: Optional[_MockGroup]) -> int:
        return len(group.ranks) if group is not None else self._ws

    def all_reduce(self, tensor: _MockTensor, group: Optional[_MockGroup] = None) -> None:
        self._b.op_log.append("dist.all_reduce")

    def reduce_scatter_tensor(
        self, out_t: _MockTensor, in_t: _MockTensor, group: Optional[_MockGroup] = None
    ) -> None:
        g_ws = self._grp_ws(group)
        assert in_t.numel() == out_t.numel() * g_ws, f"reduce_scatter mismatch: {in_t.numel()} vs {out_t.numel()} * {g_ws}"
        self._b.op_log.append("dist.reduce_scatter_tensor")

    def all_gather_into_tensor(
        self, out_t: _MockTensor, in_t: _MockTensor, group: Optional[_MockGroup] = None
    ) -> None:
        g_ws = self._grp_ws(group)
        assert out_t.numel() == in_t.numel() * g_ws
        self._b.op_log.append("dist.all_gather_into_tensor")

    def all_to_all_single(
        self, out_t: _MockTensor, in_t: _MockTensor, group: Optional[_MockGroup] = None
    ) -> None:
        g_ws = self._grp_ws(group)
        assert in_t.numel() == out_t.numel() and in_t.numel() % g_ws == 0
        self._b.op_log.append("dist.all_to_all_single")

    class P2POp:
        def __init__(self, op: str, tensor: _MockTensor, peer: int) -> None:
            self.op = op
            self.tensor = tensor
            self.peer = peer

    class _Req:
        def wait(self) -> None:
            return None

    def batch_isend_irecv(self, ops: List[Any]) -> List["_Req"]:
        assert len(ops) >= 2
        self._b.op_log.append("dist.batch_isend_irecv")
        return [self._Req() for _ in ops]


class _MockCuda:
    def __init__(self, backend: "ShapeValidatingMockTorch", fail_graph: bool = False) -> None:
        self._b = backend
        self._fail_graph = fail_graph

    def is_available(self) -> bool:
        return True

    def device_count(self) -> int:
        return 8

    def set_device(self, dev: Any) -> None:
        return None

    def synchronize(self, dev: Any = None) -> None:
        self._b.op_log.append("cuda.synchronize")

    def empty_cache(self) -> None:
        return None

    class Stream:
        def __init__(self, device: Any = None) -> None:
            self.device = device

        def wait_stream(self, other: Any) -> None:
            return None

    def current_stream(self, device: Any = None) -> "Stream":
        return self.Stream(device)

    class _Ctx:
        def __enter__(self) -> "_MockCuda._Ctx":
            return self

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            return None

    def stream(self, s: Any) -> "_Ctx":
        self._b.op_log.append("cuda.stream_ctx")
        return self._Ctx()

    class Event:
        def __init__(self, enable_timing: bool = True) -> None:
            self.enable_timing = enable_timing

        def record(self) -> None:
            return None

        def elapsed_time(self, end_ev: Any) -> float:
            return 0.042

    class CUDAGraph:
        def __init__(self) -> None:
            self._captured_fn: Optional[Any] = None

        def replay(self) -> None:
            return None

    def graph(self, g: Any, stream: Any = None) -> "_Ctx":
        if self._fail_graph:
            raise RuntimeError("Mock graph capture unsupported")
        self._b.op_log.append("cuda.graph_capture")
        return self._Ctx()


class ShapeValidatingMockTorch:
    """无需本机安装 PyTorch 即可严格校验全部 90 个算子执行闭包形状、原语调用与热点索引统计的测试后端。"""

    def __init__(
        self,
        dist_enabled: bool = True,
        world_size: int = 8,
        materialize_1d_int: bool = False,
        fail_graph: bool = False,
    ) -> None:
        self.float16 = _MockDType("float16", True)
        self.bfloat16 = _MockDType("bfloat16", True)
        self.float32 = _MockDType("float32", True)
        self.float64 = _MockDType("float64", True)
        self.int8 = _MockDType("int8", False)
        self.uint8 = _MockDType("uint8", False)
        self.int32 = _MockDType("int32", False)
        self.int64 = _MockDType("int64", False)
        self.long = self.int64
        self.bool = _MockDType("bool", False)
        self.channels_last = "channels_last"

        self.op_log: List[str] = []
        self.materialize_1d_int = materialize_1d_int
        self._rng = random.Random(2026)

        class _NN:
            pass

        self.nn = _NN()
        self.nn.functional = _MockFunctional(self)  # type: ignore[attr-defined]
        self.distributed = _MockDist(self, enabled=dist_enabled, world_size=world_size)
        self.cuda = _MockCuda(self, fail_graph=fail_graph)

    def device(self, name: str) -> str:
        return name

    def randn(self, shape: Sequence[int], device: Any = None, dtype: Optional[_MockDType] = None) -> _MockTensor:
        return _MockTensor(shape, dtype or self.float32, self)

    def rand(self, shape: Sequence[int], device: Any = None, dtype: Optional[_MockDType] = None) -> _MockTensor:
        return _MockTensor(shape, dtype or self.float32, self)

    def zeros(self, shape: Sequence[int], device: Any = None, dtype: Optional[_MockDType] = None) -> _MockTensor:
        return _MockTensor(shape, dtype or self.float32, self)

    def ones(self, shape: Sequence[int], device: Any = None, dtype: Optional[_MockDType] = None) -> _MockTensor:
        return _MockTensor(shape, dtype or self.float32, self)

    def empty(self, shape: Sequence[int], device: Any = None, dtype: Optional[_MockDType] = None) -> _MockTensor:
        return _MockTensor(shape, dtype or self.float32, self)

    def randn_like(self, x: _MockTensor) -> _MockTensor:
        return _MockTensor(x.shape, x.dtype, self)

    def zeros_like(self, x: _MockTensor) -> _MockTensor:
        return _MockTensor(x.shape, x.dtype, self)

    def ones_like(self, x: _MockTensor) -> _MockTensor:
        return _MockTensor(x.shape, x.dtype, self)

    def empty_like(self, x: _MockTensor) -> _MockTensor:
        return _MockTensor(x.shape, x.dtype, self)

    def linspace(self, start: float, end: float, steps: int, device: Any = None, dtype: Optional[_MockDType] = None) -> _MockTensor:
        return _MockTensor((steps,), dtype or self.float32, self)

    def arange(self, end: int, device: Any = None, dtype: Optional[_MockDType] = None) -> _MockTensor:
        data = list(range(end)) if (self.materialize_1d_int and end <= 131072) else None
        return _MockTensor((end,), dtype or self.int64, self, data)

    def randperm(self, n: int, device: Any = None) -> _MockTensor:
        data: Optional[List[int]] = None
        if self.materialize_1d_int and n <= 131072:
            data = list(range(n))
            self._rng.shuffle(data)
        return _MockTensor((n,), self.int64, self, data)

    def randint(self, low: int, high: int, shape: Sequence[int], device: Any = None, dtype: Optional[_MockDType] = None) -> _MockTensor:
        assert high > low, f"Invalid randint range [{low}, {high})"
        data: Optional[List[int]] = None
        if self.materialize_1d_int and len(shape) == 1 and shape[0] <= 131072:
            data = [self._rng.randrange(low, high) for _ in range(shape[0])]
        return _MockTensor(shape, dtype or self.int64, self, data)

    def tril_indices(self, row: int, col: int, device: Any = None) -> _MockTensor:
        cnt = (row * (row + 1)) // 2 if row == col else min(row, col)
        return _MockTensor((2, cnt), self.int64, self)

    def matmul(self, a: _MockTensor, b: _MockTensor) -> _MockTensor:
        self.op_log.append("matmul")
        assert len(a.shape) >= 2 and len(b.shape) >= 2
        assert a.shape[-1] == b.shape[-2], f"matmul K mismatch: {a.shape} vs {b.shape}"
        batch_p = _broadcast_shapes(a.shape[:-2], b.shape[:-2])
        return _MockTensor(batch_p + (a.shape[-2], b.shape[-1]), a.dtype, self)

    def bmm(self, a: _MockTensor, b: _MockTensor) -> _MockTensor:
        self.op_log.append("bmm")
        assert len(a.shape) == 3 == len(b.shape), f"bmm expects 3D tensors: {a.shape} vs {b.shape}"
        assert a.shape[0] == b.shape[0] and a.shape[2] == b.shape[1], f"bmm mismatch: {a.shape} vs {b.shape}"
        return _MockTensor((a.shape[0], a.shape[1], b.shape[2]), a.dtype, self)

    def softmax(self, x: _MockTensor, dim: int = -1) -> _MockTensor:
        self.op_log.append("softmax")
        return _MockTensor(x.shape, x.dtype, self)

    def topk(self, x: _MockTensor, k: int, dim: int = -1) -> Tuple[_MockTensor, _MockTensor]:
        self.op_log.append("topk")
        nd = len(x.shape)
        d = dim if dim >= 0 else nd + dim
        assert 1 <= k <= x.shape[d], f"Invalid topk k={k} on {x.shape}"
        out = list(x.shape)
        out[d] = k
        return _MockTensor(tuple(out), x.dtype, self), _MockTensor(tuple(out), self.int64, self)

    def cumsum(self, x: _MockTensor, dim: int = -1) -> _MockTensor:
        self.op_log.append("cumsum")
        return _MockTensor(x.shape, x.dtype, self)

    def multinomial(self, x: _MockTensor, num_samples: int = 1) -> _MockTensor:
        self.op_log.append("multinomial")
        return _MockTensor((x.shape[0], num_samples), self.int64, self)

    def bucketize(self, x: _MockTensor, boundaries: _MockTensor, out_int32: bool = False) -> _MockTensor:
        self.op_log.append("bucketize")
        return _MockTensor(x.shape, self.int32 if out_int32 else self.int64, self)

    def where(self, cond: _MockTensor, x: _MockTensor, y: _MockTensor) -> _MockTensor:
        self.op_log.append("where")
        return _MockTensor(_broadcast_shapes(x.shape, y.shape), x.dtype, self)

    def cat(self, tensors: Sequence[_MockTensor], dim: int = 0) -> _MockTensor:
        self.op_log.append("cat")
        assert len(tensors) >= 1
        nd = len(tensors[0].shape)
        d = dim if dim >= 0 else nd + dim
        total_d = 0
        for t in tensors:
            assert len(t.shape) == nd
            for ax_i in range(nd):
                if ax_i != d:
                    assert t.shape[ax_i] == tensors[0].shape[ax_i], f"cat shape mismatch: {t.shape} vs {tensors[0].shape}"
            total_d += t.shape[d]
        out = list(tensors[0].shape)
        out[d] = total_d
        merged_data: Optional[List[int]] = None
        if nd == 1 and all(t._int_data is not None for t in tensors):
            merged_data = []
            for t in tensors:
                merged_data.extend(t._int_data or [])
        return _MockTensor(tuple(out), tensors[0].dtype, self, merged_data)

    def stack(self, tensors: Sequence[_MockTensor], dim: int = 0) -> _MockTensor:
        self.op_log.append("stack")
        assert len(tensors) >= 1
        for t in tensors[1:]:
            assert t.shape == tensors[0].shape
        nd = len(tensors[0].shape) + 1
        d = dim if dim >= 0 else nd + dim
        out = list(tensors[0].shape)
        out.insert(d, len(tensors))
        return _MockTensor(tuple(out), tensors[0].dtype, self)

    def rsqrt(self, x: _MockTensor) -> _MockTensor:
        self.op_log.append("rsqrt")
        return _MockTensor(x.shape, x.dtype, self)

    def sigmoid(self, x: _MockTensor) -> _MockTensor:
        self.op_log.append("sigmoid")
        return _MockTensor(x.shape, x.dtype, self)

    def tanh(self, x: _MockTensor) -> _MockTensor:
        self.op_log.append("tanh")
        return _MockTensor(x.shape, x.dtype, self)

    def exp(self, x: _MockTensor) -> _MockTensor:
        self.op_log.append("exp")
        return _MockTensor(x.shape, x.dtype, self)

    def log(self, x: _MockTensor) -> _MockTensor:
        self.op_log.append("log")
        return _MockTensor(x.shape, x.dtype, self)

    def log1p(self, x: _MockTensor) -> _MockTensor:
        self.op_log.append("log1p")
        return _MockTensor(x.shape, x.dtype, self)

    def sign(self, x: _MockTensor) -> _MockTensor:
        return _MockTensor(x.shape, x.dtype, self)

    def cos(self, x: _MockTensor) -> _MockTensor:
        return _MockTensor(x.shape, x.dtype, self)

    def sin(self, x: _MockTensor) -> _MockTensor:
        return _MockTensor(x.shape, x.dtype, self)

    def clamp(self, x: _MockTensor, min_v: float, max_v: float) -> _MockTensor:
        return _MockTensor(x.shape, x.dtype, self)


class TestC550ReferenceRunnerAnd90OpFidelity(unittest.TestCase):
    """验证真机参考执行器全 90 算子无漏实现、热点偏斜准确、分布式通信真实调用及升级目录物理保真度。"""

    def setUp(self) -> None:
        self.profile = build_c550_calibrated_profile()
        self.platform = PerfModelingPlatform(self.profile, max_candidates_per_dag=240)

    def test_all_90_operators_build_and_execute_valid_reference_closures(self) -> None:
        entries = list_catalog_operators()
        self.assertEqual(len(entries), 90)

        expected_conv_spatial = {
            "aigc_s04_conv2d_k1_pointwise": "F.conv2d",
            "aigc_s05_upsample2d_bilinear_align": "F.interpolate_bilinear",
            "aigc_s06_downsample2d_avg_max_pool": "F.avg_pool2d",
            "aigc_m01_conv2d_3x3_im2col_vs_implicit": "F.conv2d",
            "aigc_m02_depthwise_conv2d_k3_k7": "F.conv2d",
            "aigc_m03_conv3d_k3_causal_video_vae": "F.conv3d",
            "aigc_c10_video_vae_tiled_overlap_decode": "F.conv3d",
        }
        expected_dist_ops = {
            "llm_m10_tp_allreduce_rmsnorm": "dist.all_reduce",
            "llm_c03_moe_ep_hybrid_dispatch_combine": "dist.all_to_all_single",
            "llm_c08_tp_gemm_reducescatter_overlap": "dist.reduce_scatter_tensor",
            "llm_c10_ring_context_parallel_flash_attn": "dist.batch_isend_irecv",
            "rec_c06_sharded_emb_alltoall_jagged_permute": "dist.all_to_all_single",
            "aigc_c06_ulysses_sp_alltoall_video_attn": "dist.all_to_all_single",
            "aigc_c07_usp_hybrid_ring_ulysses_dit_attn": "dist.batch_isend_irecv",
        }

        # 对全部 90 个算子的全部 20 组变体 (90 × 20 = 1800 例) 逐一构建并执行真机参考闭包做严格形状校验
        executed_count = 0
        for entry in entries:
            configs = generate_operator_configs(entry.op_id)
            for cfg_idx in range(20):
                sp = configs[cfg_idx]
                mock_torch = ShapeValidatingMockTorch(dist_enabled=True, world_size=8)
                fn, tag = build_reference_closure(mock_torch, sp, "cuda:0")
                self.assertIsNotNone(fn, f"Closure unexpectedly None on {sp.op_id}:{sp.config_id} (tag={tag})")
                self.assertNotIn("skipped", tag)
                mock_torch.op_log.clear()
                assert fn is not None
                fn()
                self.assertGreater(len(mock_torch.op_log), 0, f"No ops executed for {sp.op_id}:{sp.config_id}")
                executed_count += 1

                if entry.op_id in expected_conv_spatial and cfg_idx == 0:
                    req_op = expected_conv_spatial[entry.op_id]
                    self.assertIn(
                        req_op,
                        mock_torch.op_log,
                        f"Spatial op {entry.op_id} missed expected kernel {req_op}; got {mock_torch.op_log}",
                    )
                if entry.op_id in expected_dist_ops and cfg_idx == 0:
                    req_dist = expected_dist_ops[entry.op_id]
                    self.assertIn(
                        req_dist,
                        mock_torch.op_log,
                        f"Dist op {entry.op_id} missed {req_dist}; got {mock_torch.op_log}",
                    )
                    # 同时验证开启多流通信重叠闭包同样无误执行，且未初始化分布式进程组时优雅跳过
                    mock_ov = ShapeValidatingMockTorch(dist_enabled=True, world_size=8)
                    fn_ov, tag_ov = build_reference_closure(mock_ov, sp, "cuda:0", overlap_comm_streams=True)
                    self.assertIsNotNone(fn_ov)
                    self.assertTrue(tag_ov.endswith("_overlapped"))
                    assert fn_ov is not None
                    fn_ov()
                    self.assertIn("cuda.stream_ctx", mock_ov.op_log)

                    mock_no_dist = ShapeValidatingMockTorch(dist_enabled=False)
                    fn_nd, tag_nd = build_reference_closure(mock_no_dist, sp, "cuda:0")
                    self.assertIsNone(fn_nd)
                    self.assertEqual(tag_nd, "skipped_dist_uninitialized")

        self.assertEqual(executed_count, 1800)

    def test_skewed_hotspot_index_generator_matches_dynamic_stats(self) -> None:
        mock_t = ShapeValidatingMockTorch(materialize_1d_int=True)
        q_cnt = 10000
        n_rows = 4096

        # 1. 单热点桶 C_hot = 0.25 -> 落在桶 0 的比例必须严格为 25%
        ds_hot25 = DynamicStats(atomic_hot_collision_ratio=0.25, atomic_hot_buckets=1, atomic_unique_buckets=n_rows)
        idx_25 = _build_skewed_indices(mock_t, q_cnt, n_rows, ds_hot25, "cuda:0")
        assert idx_25._int_data is not None
        hot0_cnt = sum(1 for v in idx_25._int_data if v == 0)
        self.assertEqual(hot0_cnt, 2500)

        # 2. 16 热桶 C_hot = 0.65 -> 落在 [0, 16) 的比例必须严格为 65%
        ds_hot65 = DynamicStats(atomic_hot_collision_ratio=0.65, atomic_hot_buckets=16, atomic_unique_buckets=n_rows)
        idx_65 = _build_skewed_indices(mock_t, q_cnt, n_rows, ds_hot65, "cuda:0")
        assert idx_65._int_data is not None
        hot16_cnt = sum(1 for v in idx_65._int_data if 0 <= v < 16)
        self.assertEqual(hot16_cnt, 6500)

        # 3. 间接聚集热工作集集中度 (working_set_hot_bytes 覆盖前 64 行) -> 90% 访问落在 [0, 64)
        ds_ws = DynamicStats(working_set_hot_bytes=64.0 * 128.0, atomic_hot_collision_ratio=0.0)
        idx_ws = _build_skewed_indices(mock_t, q_cnt, n_rows, ds_ws, "cuda:0", row_bytes=128.0)
        assert idx_ws._int_data is not None
        ws_cnt = sum(1 for v in idx_ws._int_data if 0 <= v < 64)
        self.assertEqual(ws_cnt, 9000)

    def test_c550_gpu_harness_event_and_cudagraph_timing_paths(self) -> None:
        sp = generate_operator_configs("llm_m09_linear_bias_gelu_epilogue")[0]
        mock_ok = ShapeValidatingMockTorch(dist_enabled=False, fail_graph=False)
        flush_buf = mock_ok.zeros((1024,), dtype=mock_ok.int32)
        ev_us, gr_us, tag = _execute_reference_on_c550_gpu(
            mock_ok, sp, "cuda:0", flush_buf, warmup=2, iters=3, timing_backend="both"
        )
        self.assertEqual(ev_us, 42.0)
        self.assertEqual(gr_us, 42.0)
        self.assertEqual(tag, "gemm_with_epilogue")
        self.assertIn("cuda.graph_capture", mock_ok.op_log)

        # 当算子无法被 CUDAGraph 捕获时，graph 计时安全回退为 None 而不中断流程
        mock_fail_g = ShapeValidatingMockTorch(dist_enabled=False, fail_graph=True)
        ev_us2, gr_us2, _ = _execute_reference_on_c550_gpu(
            mock_fail_g, sp, "cuda:0", flush_buf, warmup=1, iters=2, timing_backend="both"
        )
        self.assertEqual(ev_us2, 42.0)
        self.assertIsNone(gr_us2)

    def test_upgraded_catalog_p_htdg_fidelity_and_constraints(self) -> None:
        # 1. rec_c04 (AUGRU): 具备串行门控依赖链，自动拦截非法 Split-K > 1，锁定单遍步进
        sp_augru = generate_operator_configs("rec_c04_dien_au_gru_sequential_scan")[4]
        dag_augru = sp_augru.candidate_dags[0]
        self.assertEqual(dag_augru.stages[0].op_counts.serial_dep_unit, "sfu_tanh")
        self.assertGreater(dag_augru.stages[0].op_counts.serial_dep_steps_per_iter, 0.0)
        rep_augru = self.platform.evaluate_kernel(sp_augru)
        self.assertEqual(rep_augru.optimal_strategy.strategy.split_k, 1)
        self.assertTrue(
            any(p.violation_code == "SERIAL_RECURRENCE_SPLIT_K_ILLEGAL" for p in rep_augru.pruned_samples)
        )

        # 2. llm_s10 (Absmax INT8 Quant): 输出张量严格为 1B INT8 + 4B FP32 Scale，含 CVT 指令
        sp_q8 = generate_operator_configs("llm_s10_per_token_absmax_quant_int8")[2]
        tmap_q8 = sp_q8.tensor_map()
        self.assertEqual(tmap_q8["OutQuant"].dtype, DType.INT8)
        self.assertEqual(tmap_q8["OutScale"].dtype, DType.FP32)
        self.assertNotIn("Gamma", tmap_q8)
        self.assertIn("cvt", sp_q8.candidate_dags[0].stages[1].op_counts.per_iter_ops)

        # 3. llm_c07 (Chunked Vocab LogProb & Entropy): 双 DAG 竞标锁定分块免物化 + 二阶段合并远优于全量物化
        sp_c07 = generate_operator_configs("llm_c07_chunked_vocab_logprob_entropy")[14]
        rep_c07 = self.platform.evaluate_kernel(sp_c07)
        self.assertEqual(rep_c07.optimal_strategy.strategy.dag_id, "chunked_vocab_online_lse_entropy")
        self.assertLess(
            rep_c07.best_per_dag_comparison["chunked_vocab_online_lse_entropy"],
            rep_c07.best_per_dag_comparison["materialized_full_logits_ce"],
        )
        self.assertGreater(rep_c07.unfused_reference_latency_us or 0.0, rep_c07.optimal_latency_us)

        # 4. llm_c05 (Mamba-2 SSD): 三阶段耦合且含跨块状态扫描串行依赖
        sp_ssd = generate_operator_configs("llm_c05_mamba2_ssd_chunk_scan")[5]
        self.assertEqual(len(sp_ssd.candidate_dags[0].stages), 3)
        self.assertEqual(sp_ssd.candidate_dags[0].stages[1].op_counts.serial_dep_unit, "vfma_f32")

        # 5. llm_m06 (MoE Router) & llm_m10 (TP AllReduce + RMSNorm) & rec_m08 (FP32 SpMM)
        sp_m06 = generate_operator_configs("llm_m06_moe_topk_softmax_gate")[5]
        self.assertEqual(len(sp_m06.candidate_dags[0].stages), 3)
        sp_m10 = generate_operator_configs("llm_m10_tp_allreduce_rmsnorm")[4]
        self.assertTrue(all(s.kind != StageKind.MMA_LOOP for s in sp_m10.candidate_dags[0].stages))
        sp_spmm = generate_operator_configs("rec_m08_csr_spmm_feature_graph")[1]
        self.assertEqual(sp_spmm.numerical_contract.min_mul_dtype, DType.FP32)

        # 6. aigc_s05 / aigc_s06 空间比率与 aigc_m09 两阶段 LoRA 及 aigc_c05 混合精度 SageAttention
        sp_up = generate_operator_configs("aigc_s05_upsample2d_bilinear_align")[1]
        self.assertEqual(sp_up.tensor_map()["Out"].shape[1], sp_up.tensor_map()["In"].shape[1] * 4)
        self.assertNotIn("Filter", sp_up.tensor_map())
        sp_lora = generate_operator_configs("aigc_m09_lora_multi_adapter_batched_gemm")[2]
        self.assertEqual(len(sp_lora.candidate_dags[0].stages), 2)
        sp_sage = generate_operator_configs("aigc_c05_sage_attn_int8_qk_fp16_pv")[0]
        sage_ops = sp_sage.candidate_dags[0].stages[0].op_counts.per_iter_ops
        self.assertIn("mma_i8", sage_ops)
        self.assertIn("mma_f16", sage_ops)

    def test_modular_subsystems_edge_cases_and_no_forbidden_analogies(self) -> None:
        # 1. memory_model 2D GROUP_M 唯一瓦片统计边界
        self.assertEqual(count_swizzled_unique_2d(1, 1, 104, 8), (1, 1))
        u_m1, u_n1 = count_swizzled_unique_2d(32, 32, 104, 1)
        u_m8, u_n8 = count_swizzled_unique_2d(32, 32, 104, 8)
        self.assertLess(u_n8, u_n1)
        self.assertGreater(u_m8, u_m1)

        # 2. comm_overlap_model 零载荷与多节点集合通信下界不变量
        for ws, prim in [(1, "allreduce"), (4, "allreduce"), (8, "reducescatter"), (24, "alltoall"), (16, "roce_write")]:
            st_c = StageNode("c0", "Comm", StageKind.COLLECTIVE_COMM, (), comm_primitive=prim, comm_world_size=ws, comm_Payload_bytes=16 * 1024 * 1024)
            t_c = estimate_comm_stage_us(st_c, st_c.comm_Payload_bytes, self.profile)
            lb_c = estimate_comm_ideal_lb_us(st_c, st_c.comm_Payload_bytes, self.profile)
            self.assertGreaterEqual(t_c + 1e-9, lb_c)
        gc, gm = lookup_comp_comm_stretch(self.profile, 0.0)
        self.assertAlmostEqual(gc, 1.0, places=4)
        self.assertAlmostEqual(gm, 1.0, places=4)

        # 3. atomic_spill_model 行独占无原子耗时恒等于 0
        sp_h = generate_operator_configs("rec_s10_weighted_scatter_histogram")[5]
        dag_h = sp_h.candidate_dags[0]
        pt_base = StrategyPoint(dag_h.dag_id, (("Q", 256), ("D", 1)), 256, mul_dtype=DType.UINT32, acc_dtype=DType.UINT32, reduction_policy=ReductionPolicy.ROW_EXCLUSIVE_GATHER)
        ok, _, _, occ_h = check_constraints_and_occupancy(sp_h, dag_h, pt_base, self.profile)
        self.assertTrue(ok and occ_h is not None)
        assert occ_h is not None
        self.assertEqual(
            evaluate_atomic_duration_us(
                spec=sp_h, strategy=pt_base, occ=occ_h, profile=self.profile,
                total_updates=65536.0, dtype=DType.UINT32, is_cas=False,
            ),
            0.0,
        )

        # 4. 校验已生成的 1800 用例全集报告满足双口径单调链: predicted_unfused_ref_us >= predicted_optimal_us >= naive_lower_bound_us
        ws_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        suite_p = os.path.join(ws_root, "build", "c550_1800_suite_predictions.json")
        if os.path.exists(suite_p):
            import json
            with open(suite_p, "r", encoding="utf-8") as sf:
                suite_data = json.load(sf)
            self.assertEqual(len(suite_data["records"]), 1800)
            for rec in suite_data["records"]:
                self.assertGreaterEqual(
                    rec["predicted_unfused_ref_us"] + 1e-6,
                    rec["predicted_optimal_us"],
                    f"Unfused < Optimal on {rec['op_id']}:{rec['config_id']}",
                )
                self.assertGreaterEqual(
                    rec["predicted_optimal_us"] + 1e-6,
                    rec["naive_lower_bound_us"],
                    f"Optimal < LB on {rec['op_id']}:{rec['config_id']}",
                )

        # 5. 扫描全部 Python 代码、补充探针、README.md 与 03 推导规范文档，严禁任何禁用比喻/类比词
        scan_files = (
            glob.glob(os.path.join(ws_root, "perf_modeler", "**", "*.py"), recursive=True)
            + [
                os.path.join(ws_root, "README.md"),
                os.path.join(ws_root, "docs", "03_C550性能建模与寻优平台架构与推导规范.md"),
                os.path.join(ws_root, "c550_supplement_probes", "c550_gap_probes.cu"),
            ]
        )
        forbidden_words = [
            "\u5c31\u50cf", "\u597d\u6bd4", "\u5b9b\u5982", "\u72b9\u5982",
            "\u6728\u6876", "\u6253\u6bd4\u65b9", "\u5982\u540c", "\u4eff\u4f5b", "\u597d\u4f3c",
        ]
        for fp in scan_files:
            if os.path.basename(fp) in {"test_platform_and_generalization.py", "test_catalog_fidelity_and_c550_runner.py"}:
                continue
            with open(fp, "r", encoding="utf-8") as f:
                content = f.read()
            for w in forbidden_words:
                self.assertNotIn(w, content, f"Forbidden analogy/simile word '{w}' found in {fp}")

    def test_regression_fixes_on_rope_mamba2_conv_attention_and_mmoe_ple(self) -> None:
        # 1. RoPE 3D / Interleaved: 位置编码表随序列流式推进，严禁按网格块数虚乘百 GB 级 HBM 读流量
        sp_rope = generate_operator_configs("aigc_s03_rope_3d_spatiotemporal")[10]
        rep_rope = self.platform.evaluate_kernel(sp_rope)
        rope_hbm = sum(sb.hbm_bytes for sb in rep_rope.optimal_strategy.stage_breakdowns)
        self.assertLess(rope_hbm, 500e6)
        self.assertLess(rep_rope.optimal_latency_us, 1000.0)

        # 2. Mamba-2 SSD 三阶段：异构阶段网格解耦且片上 SMEM_TILE 生命周期合法，耗时处于百微秒量级
        sp_ssd10 = generate_operator_configs("llm_c05_mamba2_ssd_chunk_scan")[10]
        rep_ssd10 = self.platform.evaluate_kernel(sp_ssd10)
        self.assertLess(rep_ssd10.optimal_latency_us, 1500.0)
        self.assertGreater(rep_ssd10.unfused_reference_latency_us or 0.0, rep_ssd10.optimal_latency_us)
        self.assertIn("smem_tile", rep_ssd10.optimal_strategy.strategy.short_summary())

        # 3. 隐式 GEMM 2D/3D 卷积与分块 VAE 解码：MMA_LOOP 主导单元必须为 Matrix Core (mma_*) 而非 SIMT ialu_u32
        for conv_op in [
            "aigc_s04_conv2d_k1_pointwise",
            "aigc_m01_conv2d_3x3_im2col_vs_implicit",
            "aigc_m03_conv3d_k3_causal_video_vae",
            "aigc_c10_video_vae_tiled_overlap_decode",
        ]:
            sp_cv = generate_operator_configs(conv_op)[10]
            rep_cv = self.platform.evaluate_kernel(sp_cv)
            for sb in rep_cv.optimal_strategy.stage_breakdowns:
                if "conv" in sb.stage_id:
                    self.assertTrue(
                        sb.dominant_compute_unit.startswith("mma_"),
                        f"{conv_op} stage {sb.stage_id} dominated by {sb.dominant_compute_unit}",
                    )

        # 4. 超长上下文多头在线 FlashAttention / Ring / Ulysses：单列维 (gn_cnt=1) 同头并发块共享 L2 流式 KV，严禁百 GB 假冷缺失
        for att_op, cfg_i in [
            ("aigc_c05_sage_attn_int8_qk_fp16_pv", 18),
            ("llm_c10_ring_context_parallel_flash_attn", 2),
            ("aigc_c06_ulysses_sp_alltoall_video_attn", 16),
        ]:
            sp_at = generate_operator_configs(att_op)[cfg_i]
            rep_at = self.platform.evaluate_kernel(sp_at)
            at_hbm = sum(sb.hbm_bytes for sb in rep_at.optimal_strategy.stage_breakdowns)
            self.assertLess(at_hbm, 10e9, f"Excessive HBM {at_hbm/1e9:.2f}GB on {att_op}")
            self.assertEqual(rep_at.optimal_strategy.attribution.primary_bottleneck.value, "matrix_core")

        # 5. DLRM 对称自内积下三角压缩、MMoE/PLE 三阶段门控、Flux QK-RMSNorm (960维)、GridSample 与 GroupNorm 通道数
        sp_dlrm = generate_operator_configs("rec_m02_dlrm_dot_interaction_tril")[0]
        self.assertEqual(sp_dlrm.tensor_map()["C"].shape, (32, 136))
        self.assertNotIn("B", sp_dlrm.tensor_map())
        mock_dlrm = ShapeValidatingMockTorch(dist_enabled=False)
        fn_dlrm, _ = build_reference_closure(mock_dlrm, sp_dlrm, "cuda:0")
        assert fn_dlrm is not None
        out_dlrm = fn_dlrm()
        self.assertEqual(out_dlrm.shape, (32, 136))

        for mmoe_op in ["rec_m07_mmoe_multi_gate_expert_mix", "rec_c07_ple_cgc_hierarchical_experts"]:
            sp_mp = generate_operator_configs(mmoe_op)[4]
            self.assertEqual(len(sp_mp.candidate_dags[0].stages), 3)
            mock_mp = ShapeValidatingMockTorch(dist_enabled=False)
            fn_mp, _ = build_reference_closure(mock_mp, sp_mp, "cuda:0")
            assert fn_mp is not None
            out_mp = fn_mp()
            self.assertIn("softmax", mock_mp.op_log)
            self.assertEqual(out_mp.shape, sp_mp.tensor_map()["TaskOutputs"].shape)

        sp_flux = generate_operator_configs("aigc_m06_flux_mm_double_stream_qkv")[0]
        mock_flux = ShapeValidatingMockTorch(dist_enabled=False)
        fn_flux, _ = build_reference_closure(mock_flux, sp_flux, "cuda:0")
        assert fn_flux is not None
        fn_flux()
        self.assertIn("rsqrt", mock_flux.op_log)

        sp_gs = generate_operator_configs("aigc_m08_grid_sample_2d_3d_trilinear")[0]
        mock_gs = ShapeValidatingMockTorch(dist_enabled=False)
        fn_gs, _ = build_reference_closure(mock_gs, sp_gs, "cuda:0")
        assert fn_gs is not None
        fn_gs()
        self.assertIn("F.grid_sample", mock_gs.op_log)

        sp_gn = generate_operator_configs("aigc_s01_groupnorm_silu")[10]
        self.assertEqual(sp_gn.tensor_map()["Gamma"].shape, (2048,))

        # 6. is_framework_baseline 口径一致性：PyTorch F.sdpa 与 F.conv2d 单算子基线不虚构全物化中间矩阵
        sp_fa = generate_operator_configs("llm_m05_flash_attn_prefill_causal")[15]
        rep_fa = self.platform.evaluate_kernel(sp_fa)
        self.assertLess((rep_fa.unfused_reference_latency_us or 0.0) / rep_fa.optimal_latency_us, 1.5)

    def test_distributed_auto_init_subgroups_both_timing_and_shard_merge(self) -> None:
        import tempfile
        ws_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        prof_path = os.path.join(ws_root, "profiles", "c550_xcore1002_profile.json")
        if not os.path.exists(prof_path):
            self.profile.save_json(prof_path)

        with tempfile.TemporaryDirectory() as tmpd:
            # 1. 单卡分片对分布式通信算子优雅跳过 (actual_c550_us=None)
            mock_single = ShapeValidatingMockTorch(dist_enabled=False, world_size=1)
            s0_json = os.path.join(tmpd, "shard_single.json")
            s0_md = os.path.join(tmpd, "shard_single.md")
            old_ws = os.environ.pop("WORLD_SIZE", None)
            try:
                p_single = run_benchmark_harness(
                    profile_path=prof_path,
                    output_json_path=s0_json,
                    output_md_path=s0_md,
                    mode="c550-verify",
                    domain_filter="llm_inference",
                    difficulty_filter="complex",
                    shard_id=0,
                    num_shards=20,
                    max_candidates_per_dag=40,
                    timing_backend="both",
                    dist_only=True,
                    injected_torch_mod=mock_single,
                )
                self.assertEqual(p_single["measured_count"], 0)

                # 2. torchrun WORLD_SIZE=24 自动初始化进程组、创建 4/8/16 卡连续前缀子通信组、并以 Graph 重放为主计时口径
                os.environ["WORLD_SIZE"] = "24"
                mock_dist24 = ShapeValidatingMockTorch(dist_enabled=False, world_size=24)
                d_json = os.path.join(tmpd, "shard_dist.json")
                d_md = os.path.join(tmpd, "shard_dist.md")
                p_dist = run_benchmark_harness(
                    profile_path=prof_path,
                    output_json_path=d_json,
                    output_md_path=d_md,
                    mode="c550-verify",
                    domain_filter="llm_inference",
                    difficulty_filter="complex",
                    max_candidates_per_dag=40,
                    timing_backend="both",
                    dist_only=True,
                    injected_torch_mod=mock_dist24,
                )
                self.assertIn("dist.init_pg_nccl", mock_dist24.op_log)
                self.assertIn("dist.new_group_4", mock_dist24.op_log)
                self.assertIn("dist.new_group_8", mock_dist24.op_log)
                self.assertIn("dist.new_group_16", mock_dist24.op_log)
                self.assertIn("dist.destroy_pg", mock_dist24.op_log)
                self.assertEqual(p_dist["measured_count"], 60)
                self.assertEqual(p_dist["records"][0]["actual_c550_us"], p_dist["records"][0]["actual_c550_graph_us"])

                # 3. merge_shard_reports 优先保留有真机实测值的记录，绝不用未初始化跳过的空记录覆盖多卡实测记录
                m_json = os.path.join(tmpd, "merged.json")
                m_md = os.path.join(tmpd, "merged.md")
                merged = merge_shard_reports(f"{d_json},{s0_json}", m_json, m_md)
                self.assertEqual(merged["measured_count"], 60)
            finally:
                if old_ws is not None:
                    os.environ["WORLD_SIZE"] = old_ws
                else:
                    os.environ.pop("WORLD_SIZE", None)


if __name__ == "__main__":
    unittest.main()
