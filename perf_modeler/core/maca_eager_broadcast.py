"""Default MACA ATen arity-2 broadcast launch, from CUDALoopsArity2.cuh and LoopsUtils.h."""
import math

from .tensor_iterator import TensorIteratorOperand, coalesce_tensor_iterator_dims, can_use_32bit_indexing_raw

TORCH_BUILD = "2.8.0+metax3.7.0.7"


def _grid_y_hint(grid_x, rows, compute_units, ratio=1):
    # LoopsUtils.h::getMaxGridSize. These constants belong to this ATen dispatcher.
    target = compute_units * 8 * 4 * ratio
    size = 1
    while 2 * size <= rows and 2 * size * grid_x <= target:
        size *= 2
    if rows // (2 * size) > 1 and abs(2 * size * grid_x - target) < abs(size * grid_x - target):
        size *= 2
    return size


def _vector_width(alignment, count, elem_bytes):
    if not count:
        return 1
    width = min(8 if elem_bytes == 2 else 4, count & -count)
    return width if alignment % (elem_bytes * width) == 0 else 1


def maca_broadcast_launch(operands, compute_units):
    """The equal-dtype branch for a binary TensorIterator. Output precedes the two inputs."""
    size = operands[0]["elem_bytes"]
    if size not in (2, 4) or any(op["elem_bytes"] != size for op in operands):
        return None
    args = [TensorIteratorOperand(tuple(op["shape"]), tuple(op["strides"]), size, op["alignment"])
            for op in operands]
    shape, strides = coalesce_tensor_iterator_dims(args[0].shape, args)
    if len(shape) != 2 or not can_use_32bit_indexing_raw(shape, strides):
        return None
    cols, rows = shape
    if cols < 64 or (size == 2 and cols % 4) or strides[0] != (size, cols * size):
        return None
    if not any(inner == size for inner, _ in strides[1:]):
        return None
    patterns = ((0, size), (size, 0))
    if not any(stride in patterns for stride in strides[1:]):
        return None
    # The implementation checks the second input with inner stride zero first, then
    # the first. This matters when two orthogonal broadcast operands meet.
    if any(inner == 0 for inner, _ in strides[1:]):
        kernel = "elementwise_kernel_2_2_broadcast_uncontiguous"
    else:
        kernel = "elementwise_kernel_2_2_broadcast"
    chunks = cols // 64
    width = min(_vector_width(op["alignment"], chunks, size) for op in operands)
    if operands[0]["dtype"] in ("fp16", "bf16"):
        for i, (inner, outer) in enumerate(strides):
            if i == 0 or (inner == 0 and outer != size) or (inner != 0 and outer != 0):
                width = min(width, _vector_width(operands[i]["alignment"], outer // size, size))
    gx = chunks // width
    rows_per_block = rows // _grid_y_hint(gx, rows, compute_units)
    if rows_per_block >= 32:
        rows_per_block = rows // _grid_y_hint(gx, rows, compute_units, 4)
    gy = math.ceil(rows / rows_per_block)
    return {
        "kernel": kernel, "torch": TORCH_BUILD, "grid": [gx, gy, 1], "block": [64, 1, 1],
        "vector_elements": width, "rows_per_block": rows_per_block,
        "last_block_rows": rows - (gy - 1) * rows_per_block,
        "tail_elements_per_row": cols % (64 * width),
    }


def price_dimension_read(launch, calibration):
    """Time exposed by builtin dimension reads versus supplying the same values as kernel arguments."""
    blocks = math.prod(launch["grid"])
    curve = calibration["threads_to_cta_curve"][str(launch["block"][0])]
    if blocks >= curve[-1][0]:
        amount = curve[-1][1]
    else:
        amount = curve[0][1]
        for (left, start), (right, end) in zip(curve, curve[1:]):
            if left <= blocks <= right:
                amount = start + (end - start) * (blocks - left) / (right - left)
                break
    return {**launch, "dimension_read_us": round(amount, 3),
            "calibration_device_uuid": calibration["calibration_device_uuid"],
            "dimension_probe_sha256": calibration["sha256"],
            "dimension_probe_cta_range": [curve[0][0], curve[-1][0]],
            "within_dimension_probe_range": curve[0][0] <= blocks <= curve[-1][0]}
