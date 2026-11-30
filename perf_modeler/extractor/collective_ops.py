"""Symbolic PyTorch process groups and in-place collective calls."""

from dataclasses import dataclass
from types import ModuleType


@dataclass(frozen=True)
class ProcessGroup:
    ranks: tuple
    backend: str | None = None

    def size(self):
        return len(self.ranks)


class Work:
    def wait(self):
        return True


def install_collectives(dist, current_context, bind_output):
    reduce_op = ModuleType("torch.distributed.ReduceOp")
    for name in ("SUM", "MAX", "MIN", "PRODUCT", "AVG", "BAND", "BOR", "BXOR"):
        setattr(reduce_op, name, name.lower())
    dist.ReduceOp = reduce_op
    dist.group = ModuleType("torch.distributed.group")
    dist.group.WORLD = None

    def group_info(group, inferred=None, source=None):
        ctx = current_context()
        if group is not None:
            world, origin = group.size(), "dist.new_group(ranks)"
        elif ctx.deployment_world_size is not None:
            world, origin = ctx.deployment_world_size, "deployment.world_size"
        elif inferred is not None and (not ctx.queried_default_group or inferred != ctx.default_world_size):
            world, origin = inferred, source
        else:
            world, origin = ctx.default_world_size, ctx.default_group_source
        if inferred is not None and inferred != world:
            raise ValueError(f"Collective output describes {inferred} ranks, process group has {world}")
        return world, origin

    def new_group(ranks=None, timeout=None, backend=None, **options):
        if ranks is None:
            ranks = range(group_info(None)[0])
        return ProcessGroup(tuple(ranks), backend)

    def get_world_size(group=None):
        if group is None:
            current_context().queried_default_group = True
        return group_info(group)[0]

    def all_reduce(tensor, op="sum", group=None, async_op=False):
        world, source = group_info(group)
        result = tensor._ctx.record_collective("allreduce", tensor, world_size=world,
                                               group_source=source, reduction=op, group=group)
        bind_output(tensor, result)
        return Work() if async_op else None

    def all_gather_into_tensor(output_tensor, input_tensor, group=None, async_op=False):
        src, dst = input_tensor, output_tensor
        if dst.dtype != src.dtype:
            raise ValueError("all_gather_into_tensor requires matching input and output dtypes")
        inferred = dst.numel() // src.numel() if src.numel() else None
        world, source = group_info(group, inferred, "all_gather_into_tensor output/input extent")
        stacked = (world, *src.shape)
        concatenated = (src.shape[0] * world, *src.shape[1:]) if src.ndim else (world,)
        if dst.shape not in (stacked, concatenated):
            raise ValueError("all_gather_into_tensor output must stack or concatenate the per-rank inputs")
        result = src._ctx.record_collective("allgather", src, world_size=world,
                                            group_source=source, out_shape=dst.shape, group=group)
        bind_output(dst, result)
        return Work() if async_op else None

    def all_gather(tensor_list, tensor, group=None, async_op=False):
        world, source = group_info(group, len(tensor_list), "all_gather output list length")
        if any(t.shape != tensor.shape or t.dtype != tensor.dtype for t in tensor_list):
            raise ValueError("Per-rank input signatures are needed to model an uneven all_gather")
        result = tensor._ctx.record_collective("allgather", tensor, world_size=world,
                                               group_source=source, out_shape=(world, *tensor.shape), group=group)
        for rank, output in enumerate(tensor_list):
            bind_output(output, result[rank])
        return Work() if async_op else None

    def functional_all_reduce(tensor, op="sum", group=None):
        world, source = group_info(group)
        return tensor._ctx.record_collective("allreduce", tensor, world_size=world,
                                             group_source=source, reduction=op, group=group)

    dist.nn = ModuleType("torch.distributed.nn")
    dist.nn.functional = ModuleType("torch.distributed.nn.functional")
    dist.nn.functional.all_reduce = functional_all_reduce
    dist.get_world_size = get_world_size
    dist.new_group = new_group
    dist.all_reduce = all_reduce
    dist.all_gather = all_gather
    dist.all_gather_into_tensor = all_gather_into_tensor
