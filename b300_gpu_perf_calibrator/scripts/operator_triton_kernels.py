"""Single-launch x * scale + bias for contiguous 2-D inputs and row-broadcast weights."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _affine_kernel(x, scale, bias, out, size, width, BLOCK: tl.constexpr,
                   SEPARATE_ROUNDING: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < size
    col = index % width
    value = tl.load(x + index, valid, other=0.0)
    weight = tl.load(scale + col, valid, other=0.0)
    offset = tl.load(bias + col, valid, other=0.0)
    if SEPARATE_ROUNDING:
        # mcTriton can contract ordinary multiplication despite enable_fp_fusion=False.
        product = libdevice.mul_rn(value, weight)
    else:
        product = value * weight
    tl.store(out + index, product + offset, valid)


def affine_out(x, scale, bias, out, separate_rounding=True):
    block = 256
    _affine_kernel[(triton.cdiv(x.numel(), block),)](
        x, scale, bias, out, x.numel(), x.shape[-1], BLOCK=block,
        SEPARATE_ROUNDING=separate_rounding, enable_fp_fusion=False)
    return out


def affine(x, scale, bias):
    return affine_out(x, scale, bias, torch.empty_like(x))


def planned_affine_launcher(library, x, scale, bias, out, strategy, flat_groups=None):
    """Bind a row-tiled launch or the flat row-vector control to the same stream."""
    import ctypes

    if flat_groups is None and strategy.get("row_vector_elements"):
        flat_groups = strategy["block_threads"]
    if flat_groups is None:
        launcher = library.launch_planned_affine
        layout_args = tuple(extent for _, extent in strategy["tile_sizes"])
    else:
        launcher = library.launch_flat_affine
        layout_args = (flat_groups,)
    launcher.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * (4 + len(layout_args)) + [ctypes.c_void_p]
    launcher.restype = ctypes.c_int
    launch_args = (x.data_ptr(), scale.data_ptr(), bias.data_ptr(), out.data_ptr(),
                   *x.shape, *layout_args, strategy["block_threads"],
                   strategy["vector_width_bytes"], torch.cuda.current_stream().cuda_stream)

    def run():
        status = launcher(*launch_args)
        if status:
            raise RuntimeError(f"MACA affine launch returned {status}")
        return out
    return run
