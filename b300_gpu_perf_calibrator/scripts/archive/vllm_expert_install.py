"""Bind the source-selected routed-expert epilogues inside this vLLM worker."""

import ctypes
from functools import lru_cache
import os
from pathlib import Path


def install(worker):
    import torch
    from perf_modeler.operator_entry import evaluate_source
    from perf_modeler.schemas.profile_schema import HardwareProfile
    from vllm_fused_contracts import lower_fused
    from vllm import _custom_ops

    directory = Path(os.environ["VLLM_RMS_LIBDIR"])
    profile = HardwareProfile.load_json(str(directory / "profiles/c550_operator_profile.json"))
    lib = ctypes.CDLL(str(directory / "expert.so"))
    launch = lib.launch
    i, p = ctypes.c_int, ctypes.c_void_p
    launch.argtypes = [i, p, p, i, i, i, i, i, i, i, p]
    launch.restype = i
    silu_native, sum_native = torch.ops._C.silu_and_mul, torch.ops._moe_C.moe_sum

    @lru_cache(maxsize=None)
    def select(summing, shape, dest_shape, offsets, aliased):
        op = sum_native if summing else silu_native

        def spec(shape, offset, alias):
            step, strides = 1, []
            for dim in reversed(shape):
                strides.append(step)
                step *= dim
            return dict(
                shape=list(shape), stride=strides[::-1], offset=offset, alias=alias, dtype="torch.bfloat16"
            )

        x = spec(shape, offsets[0], 0)
        y = spec(dest_shape, offsets[1], int(not aliased))
        params = op.default._schema.arguments
        args = [x, y] if summing else [y, x]
        entry = {
            "schema": str(op.default._schema),
            "args": args,
            "kwargs": {},
            "writes": [a.name for a in params if a.alias_info and a.alias_info.is_write],
        }
        contract = lower_fused(entry)
        prediction = evaluate_source(**contract, profile=profile)
        chosen = prediction.get("selected") or {}
        if chosen.get("dag") not in {"fused_kernel", "direct_destination_store"}:
            return None
        policy = chosen["strategy"]
        if summing and policy["reduction_policy"] != "wave_shuffle":
            return None
        rows, cols = dest_shape
        tiles = dict(policy["tile_sizes"])
        return (
            chosen["dag"] == "direct_destination_store",
            tiles[f"P0_{rows}"],
            tiles[("P2_" if summing else "P1_") + str(cols)],
            policy["block_threads"],
            policy["vector_width_bytes"],
        )

    def execute(summing, x, out):
        if (
            x.dtype != torch.bfloat16
            or out.dtype != x.dtype
            or out.ndim != 2
            or not (x.is_contiguous() and out.is_contiguous())
            or not x.numel()
        ):
            return False
        if summing and (x.ndim != 3 or out.shape != (x.shape[0], x.shape[2])):
            return False
        if not summing and (x.ndim != 2 or x.shape != (out.shape[0], out.shape[1] * 2)):
            return False
        offsets = x.storage_offset(), out.storage_offset()
        aliases = x.untyped_storage().data_ptr() == out.untyped_storage().data_ptr()
        if aliases and offsets[0] < offsets[1] + out.numel() and offsets[1] < offsets[0] + x.numel():
            return False
        strategy = select(summing, tuple(x.shape), tuple(out.shape), offsets, aliases)
        if strategy is None:
            return False
        direct, *tile = strategy
        target = out if direct else torch.empty_like(out)
        rows, cols = out.shape
        code = launch(
            summing,
            x.data_ptr(),
            target.data_ptr(),
            rows,
            cols,
            x.shape[1] if summing else 1,
            *tile,
            torch.cuda.current_stream().cuda_stream,
        )
        if code:
            raise RuntimeError(f"expert epilogue launch returned {code}")
        if not direct:
            out.copy_(target)
        return True

    @torch.library.custom_op("c550_probe::silu_and_mul_out", mutates_args=("out",))
    def silu(out: torch.Tensor, input: torch.Tensor) -> None:
        if not execute(False, input, out):
            silu_native(out, input)

    @silu.register_fake
    def fake_silu(out, input):
        return None

    @torch.library.custom_op("c550_probe::sum_experts_out", mutates_args=("output",))
    def reduce(
        input: torch.Tensor,
        output: torch.Tensor,
        topk_ids: torch.Tensor | None = None,
        expert_map: torch.Tensor | None = None,
    ) -> None:
        if topk_ids is not None or expert_map is not None or not execute(True, input, output):
            sum_native(input, output, topk_ids, expert_map)

    @reduce.register_fake
    def fake_reduce(input, output, topk_ids=None, expert_map=None):
        return None

    torch.ops._C.silu_and_mul = torch.ops.c550_probe.silu_and_mul_out
    torch.ops._moe_C.moe_sum = torch.ops.c550_probe.sum_experts_out
    return lib, silu, reduce
