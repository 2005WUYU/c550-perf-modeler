"""PyTorch grouped GEMM contracts. Offsets are exclusive ends, including empty groups."""
from math import prod

from ..schemas.types import DType


def grouped_contract(a, b, offsets, bias, output_dtype):
    if a.dtype != b.dtype or a.dtype not in {DType.FP16, DType.BF16, DType.FP32}:
        raise ValueError("grouped_mm operands must have the same BF16, FP16 or FP32 dtype")
    if output_dtype != a.dtype:
        raise ValueError("grouped_mm output dtype must match the operands")
    if bias is not None:
        raise NotImplementedError("PyTorch grouped_mm currently does not implement the bias argument")
    if a.ndim not in (2, 3) or b.ndim not in (2, 3):
        raise ValueError("grouped_mm operands must have rank 2 or 3")
    if a.ndim == b.ndim == 3:
        if offsets is not None or a.shape[0] != b.shape[0] or a.shape[-1] != b.shape[-2]:
            raise ValueError("3D grouped_mm requires equal groups and contraction widths and no offsets")
        g, m, k = a.shape
        n = b.shape[-1]
        return (g, m, n), {"mode":"batched", "groups":g, "group_mnk":[m,n,k],
                              "logical_mma_flops":2*g*m*n*k}

    if offsets is None or offsets.ndim != 1 or offsets.dtype != DType.INT32:
        raise ValueError("ragged grouped_mm requires a vector of int32 exclusive end offsets")
    g = offsets.shape[0]
    if a.ndim == b.ndim == 2:
        mode, capacity = "jagged_k", min(a.shape[-1], b.shape[0])
        m, n = a.shape[0], b.shape[1]
        output = (g, m, n)
        matrix = (m, n, None)
    else:
        if a.shape[-1] != b.shape[-2]:
            raise ValueError("grouped_mm contraction dimensions differ")
        if a.ndim == 2:
            if g != b.shape[0]:
                raise ValueError("one end offset per right-hand matrix is required")
            mode, capacity = "jagged_m", a.shape[0]
            output, matrix = (capacity, b.shape[-1]), (None, b.shape[-1], a.shape[1])
        else:
            if g != a.shape[0]:
                raise ValueError("one end offset per left-hand matrix is required")
            mode, capacity = "jagged_n", b.shape[-1]
            output, matrix = (a.shape[1], capacity), (a.shape[1], None, a.shape[2])
    count = 2*prod(v for v in matrix if v is not None)
    meta = {"mode":mode, "groups":g, "group_mnk":list(matrix), "jagged_capacity":capacity,
            "input_dtype":a.dtype.value, "input_layouts":[
                {"strides":list(t.strides),"alignment_bytes":t.alignment_bytes} for t in (a,b)],
            "offsets_tensor":offsets.root_name, "logical_mma_flops_per_routed_element":count,
            "logical_mma_flops_range":[0, capacity*count if g else 0], "group_lengths":None,
            "offsets_scope":"runtime_tensor_values_unknown",
            "logical_mma_flops":None, "active_groups":None,
            "uncovered_output":"unspecified trailing allocation" if mode != "jagged_k" else "all groups returned"}
    ends = offsets.sample_indices
    if ends is not None and len(ends) == g:
        lengths = [end-start for end,start in zip(ends, (0,*ends))]
        if any(v<0 for v in lengths) or sum(lengths)>capacity:
            raise ValueError("grouped_mm offsets must be nondecreasing and within the sliced operands")
        meta.update(group_lengths=lengths, active_groups=sum(size>0 for size in lengths),
                    offsets_scope="complete_offsets_supplied", logical_mma_flops=count*sum(lengths),
                    logical_mma_flops_range=[count*sum(lengths)]*2)
    return output, meta


def independently_priced_groups(meta, evaluate, precision, profile):
    """Matrix bodies for known descriptors; dispatching a grouped kernel has a different critical path."""
    from math import gcd
    lengths = meta["group_lengths"]
    if lengths is None:
        return None
    mode, dtype = meta["mode"], meta["input_dtype"]
    a, b = meta["input_layouts"]
    sa, sb = a["strides"], b["strides"]
    elem = int(DType(dtype).bytes_exact)
    cache, groups = {}, []
    start = 0
    for group, length in enumerate(lengths):
        m,n,k = (length if v is None else v for v in meta["group_mnk"])
        if mode == "jagged_m":
            origin = (start*sa[-2], group*sb[0])
        elif mode == "jagged_n":
            origin = (group*sa[0], start*sb[-1])
        else:
            origin = (start*sa[-1], start*sb[-2])
        start += length
        key = {"group":group, "mnk":[m,n,k]}
        if m*n*k == 0:
            groups.append(dict(key, action="write_zeros" if m*n else "empty_output",
                               zero_output_bytes=m*n*elem, matrix_body_us=0.0))
            continue
        alignment = tuple(gcd(layout["alignment_bytes"], off*elem) for layout,off in zip((a,b), origin))
        signature = (m,n,k,*alignment)
        if signature not in cache:
            operands = {
                name:{"shape":shape, "dtype":dtype, "strides":layout["strides"][-2:], "alignment_bytes":aligned}
                for name,shape,layout,aligned in zip(("a","b"), ([m,k],[k,n]), (a,b), alignment)
            }
            r = evaluate("def expert(a,b):\n    return a @ b", operands,
                         outputs={"shape":[m,n],"dtype":dtype}, precision=precision, profile=profile)
            cache[signature] = r["device_body_us"], r["optimal_us"]
        body, stream = cache[signature]
        groups.append(dict(key, action="matmul", matrix_body_us=body, matrix_stream_us=stream))
    # A group with no strategy satisfying the precision contract has no timing.
    # Its subtotal is unknown, while the other group estimates remain available.
    def subtotal(field):
        values = [g.get(field, 0.0) for g in groups]
        return None if None in values else round(sum(values), 3)

    return {"scope":"独立矩阵乘的设备工作小计。组偏移发现、描述符调度和零填充单列。", "groups":groups,
            "matrix_body_subtotal_us":subtotal("matrix_body_us"),
            "matrix_stream_subtotal_us":subtotal("matrix_stream_us"),
            "zero_fill_bytes":sum(g.get("zero_output_bytes",0) for g in groups)}
